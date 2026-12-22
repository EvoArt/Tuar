//! Shared cell analysis and execution for native and WebAssembly Tuar notebooks.
mod analysis;
mod display;
pub mod export;
mod graph;
mod html;
mod math;
mod protocol;
mod source;

pub use analysis::{NamesUsed, analyze};
pub use display::Display;
pub use protocol::Document;
pub use source::{CellKind, CellSource, Slider, split_cells};

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use graph::{Graph, reachable};
use source::Cell;
use tuar_syntax::Expr;
use tuar_vm::Interp;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum Status {
    #[default]
    Pending,
    Ready,
    Stale,
    Error,
    Blocked,
}

#[derive(Default, Debug)]
pub struct Output {
    pub status: Status,
    pub printed: String,
    pub display: Option<Display>,
    pub error: Option<String>,
}

pub struct Notebook {
    cells: Vec<Cell>,
    graph: Graph,
    outputs: Vec<Output>,
    reactive: bool,
    file: String,
    new_interp: fn() -> Interp,
    interp: Option<Interp>,
    printed: Rc<RefCell<Vec<u8>>>,
    runtime_error: bool,
}

impl Notebook {
    pub fn new(source: &str, file: &str, new_interp: fn() -> Interp) -> Self {
        // long vectors are shortened to 24 lines, as in the REPL
        tuar_vm::value::DISPLAY_LIMIT.store(true, std::sync::atomic::Ordering::Relaxed);
        let cells: Vec<_> = split_cells(source).into_iter().map(Cell::parse).collect();
        let graph = Graph::new(&cells);
        let outputs = cells.iter().map(|_| Output::default()).collect();
        let mut notebook = Self {
            cells,
            graph,
            outputs,
            reactive: true,
            file: file.into(),
            new_interp,
            interp: None,
            printed: Rc::default(),
            runtime_error: false,
        };
        notebook.report_graph_errors();
        notebook
    }

    pub fn cells(&self) -> impl ExactSizeIterator<Item = (&CellSource, Option<&Slider>, &Output)> {
        self.cells
            .iter()
            .zip(&self.outputs)
            .map(|(cell, output)| (&cell.source, cell.slider.as_ref(), output))
    }

    pub fn reactive(&self) -> bool {
        self.reactive
    }

    pub fn set_reactive(&mut self, reactive: bool) {
        self.reactive = reactive;
    }

    pub fn replace_source(&mut self, source: &str) {
        let values: BTreeMap<_, _> = self
            .cells
            .iter()
            .filter_map(|cell| {
                cell.slider
                    .as_ref()
                    .map(|slider| (slider.name.as_str(), slider.value))
            })
            .collect();
        let mut next = Self::new(source, &self.file, self.new_interp);
        next.reactive = self.reactive;
        for slider in next
            .cells
            .iter_mut()
            .filter_map(|cell| cell.slider.as_mut())
        {
            if let Some(&value) = values.get(slider.name.as_str())
                && (slider.min..=slider.max).contains(&value)
            {
                slider.value = value;
            }
        }
        *self = next;
    }

    pub fn run_all(&mut self) {
        self.reset();
        self.execute(&(0..self.cells.len()).collect());
    }

    pub fn run_cell(&mut self, index: usize) -> Result<(), &'static str> {
        let cell = self.cells.get(index).ok_or("Unknown cell.")?;
        let reset = cell.slider.is_none()
            && cell.tree.is_some()
            && !cell.is_body_edit(cell)
            && !cell.names.writes.is_empty();
        self.run_changed(index, BTreeSet::new(), reset);
        Ok(())
    }

    pub fn set_slider(&mut self, index: usize, value: i64) -> Result<(), &'static str> {
        let slider = self
            .cells
            .get_mut(index)
            .and_then(|cell| cell.slider.as_mut())
            .ok_or("Unknown slider.")?;
        if !(slider.min..=slider.max).contains(&value) {
            return Err("Slider value is out of range.");
        }
        if slider.value != value || self.outputs[index].status != Status::Ready {
            slider.value = value;
            self.run_changed(index, BTreeSet::new(), false);
        }
        Ok(())
    }

    pub fn edit(&mut self, index: usize, source: String) -> Result<(), &'static str> {
        let old = self.cells.get(index).ok_or("Unknown cell.")?;
        if old.source.source == source {
            return self.run_cell(index);
        }
        let mut next = Cell::parse(CellSource {
            source,
            ..old.source.clone()
        });
        if let (Some(old), Some(new)) = (&old.slider, &mut next.slider)
            && old.name == new.name
            && (new.min..=new.max).contains(&old.value)
        {
            new.value = old.value;
        }
        let reset = old.source.kind == CellKind::Code && !old.is_body_edit(&next);
        let affected = reachable([index], &self.graph.children);
        self.cells[index] = next;
        let graph = Graph::new(&self.cells);
        let changed = (0..self.cells.len()).filter(|&i| self.graph.errors[i] != graph.errors[i]);
        let mut affected = affected;
        affected.extend(reachable(changed, &graph.children));
        self.graph = graph;
        self.run_changed(index, affected, reset);
        Ok(())
    }

    fn reset(&mut self) {
        self.interp = None;
        self.runtime_error = false;
    }

    fn run_changed(&mut self, index: usize, mut affected: BTreeSet<usize>, reset: bool) {
        affected.extend(reachable([index], &self.graph.children));
        let reset = reset || self.runtime_error;
        let mut targets = if self.reactive {
            affected.clone()
        } else {
            BTreeSet::from([index])
        };
        if reset {
            targets.extend(self.outputs.iter().enumerate().filter_map(|(i, out)| {
                (out.status == Status::Ready && !affected.contains(&i)).then_some(i)
            }));
            self.reset();
        }
        for i in affected {
            let output = &mut self.outputs[i];
            output.status = if output.status == Status::Pending {
                Status::Pending
            } else {
                Status::Stale
            };
            output.error = None;
        }
        self.report_graph_errors();

        let mut needed = targets.clone();
        let mut pending: Vec<_> = targets.into_iter().collect();
        while let Some(i) = pending.pop() {
            for &parent in &self.graph.parents[i] {
                if (reset || self.outputs[parent].status != Status::Ready) && needed.insert(parent)
                {
                    pending.push(parent);
                }
            }
        }
        self.execute(&needed);
    }

    fn report_graph_errors(&mut self) {
        for (output, error) in self.outputs.iter_mut().zip(&self.graph.errors) {
            if let Some(error) = error {
                *output = Output {
                    status: Status::Error,
                    error: Some(error.clone()),
                    ..Output::default()
                };
            }
        }
    }

    fn execute(&mut self, needed: &BTreeSet<usize>) {
        for &index in &self.graph.order {
            if !needed.contains(&index) || self.graph.errors[index].is_some() {
                continue;
            }
            self.outputs[index] = if let Some(parent) = self.graph.parents[index]
                .iter()
                .find(|&&parent| self.outputs[parent].status != Status::Ready)
            {
                Output {
                    status: Status::Blocked,
                    error: Some(format!("Waiting for cell {}.", parent + 1)),
                    ..Output::default()
                }
            } else {
                let output = execute_cell(
                    &self.cells[index],
                    self.interp.get_or_insert_with(|| {
                        let mut interp = (self.new_interp)();
                        interp.file.clone_from(&self.file);
                        let printed = self.printed.clone();
                        interp.out_sink = Some(Box::new(move |bytes| {
                            printed.borrow_mut().extend_from_slice(bytes)
                        }));
                        interp
                    }),
                    &self.printed,
                );
                self.runtime_error |= output.status == Status::Error;
                output
            };
        }
    }
}

fn execute_cell(cell: &Cell, interp: &mut Interp, printed: &RefCell<Vec<u8>>) -> Output {
    let Some(tree) = &cell.tree else {
        return Output {
            status: Status::Ready,
            display: Some(Display::Markdown(cell.source.source.clone())),
            ..Output::default()
        };
    };
    printed.borrow_mut().clear();
    let value = if let Some(slider) = &cell.slider {
        interp.run_toplevel(&Expr::node(
            "toplevel",
            vec![Expr::Line(cell.source.line), slider.assignment()],
        ))
    } else {
        interp.run_toplevel(tree)
    };
    let mut output = match value {
        Ok(value) => Output {
            status: Status::Ready,
            display: if cell.slider.is_none() && !tuar_vm::docshow::ends_with_semicolon(&cell.source.source) {
                display::render(interp, &value)
            } else {
                None
            },
            ..Output::default()
        },
        Err(error) => Output {
            status: Status::Error,
            error: Some(interp.format_error(&error)),
            ..Output::default()
        },
    };
    interp.flush_out();
    output.printed = String::from_utf8_lossy(&printed.borrow()).into_owned();
    output
}
