use crate::analysis::{NamesUsed, analyze, method_signature};
use tuar_syntax::{Expr, parse_toplevel_at};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CellKind {
    Code,
    Markdown,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CellSource {
    pub kind: CellKind,
    pub line: u32,
    pub source: String,
}

/// Cell markers are reserved standalone lines. A file without markers is one code cell.
pub fn split_cells(source: &str) -> Vec<CellSource> {
    let source = source.strip_prefix('\u{feff}').unwrap_or(source);
    let mut cells = Vec::new();
    let mut cell = CellSource {
        kind: CellKind::Code,
        line: 1,
        source: String::new(),
    };
    let mut marked = false;
    for (i, line) in source.split_inclusive('\n').enumerate() {
        let kind = match line.trim() {
            "# %%" => CellKind::Code,
            "# %% [markdown]" => CellKind::Markdown,
            _ => {
                cell.source.push_str(line);
                continue;
            }
        };
        if marked || !cell.source.trim().is_empty() {
            cells.push(cell);
        }
        cell = CellSource {
            kind,
            line: i as u32 + 2,
            source: String::new(),
        };
        marked = true;
    }
    cells.push(cell);
    cells
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Slider {
    pub name: String,
    pub min: i64,
    pub max: i64,
    pub value: i64,
}

impl Slider {
    fn parse(stmt: &Expr) -> Option<Self> {
        let [_, Expr::Sym(name), widget] = stmt.args() else {
            return None;
        };
        // `Slider(1:10)` or `Slider(1:10, 5)`, starting at 5
        let (slider, range, start) = match widget.args() {
            [Expr::Sym(slider), range] => (slider, range, None),
            [Expr::Sym(slider), range, Expr::Int(start)] => (slider, range, Some(*start)),
            _ => return None,
        };
        if !widget.is_head("call") || slider != "Slider" {
            return None;
        }
        let [Expr::Sym(colon), Expr::Int(min), Expr::Int(max)] = range.args() else {
            return None;
        };
        // The browser represents these bounds and values as exact JS integers.
        let max_safe = (1_i64 << 53) - 1;
        if !range.is_head("call")
            || colon != ":"
            || min > max
            || *min < -max_safe
            || *max > max_safe
            || start.is_some_and(|s| !(*min..=*max).contains(&s))
        {
            return None;
        }
        Some(Self {
            name: name.clone(),
            min: *min,
            max: *max,
            value: start.unwrap_or(*min),
        })
    }

    pub fn assignment(&self) -> Expr {
        Expr::node("=", vec![Expr::sym(&self.name), Expr::Int(self.value)])
    }
}

pub(crate) struct Cell {
    pub source: CellSource,
    pub tree: Option<Expr>,
    pub names: NamesUsed,
    pub slider: Option<Slider>,
    pub error: Option<String>,
}

impl Cell {
    pub fn parse(source: CellSource) -> Self {
        let mut cell = Self {
            source,
            tree: None,
            names: NamesUsed::default(),
            slider: None,
            error: None,
        };
        if cell.source.kind == CellKind::Markdown {
            return cell;
        }
        match parse_toplevel_at(&cell.source.source, cell.source.line) {
            Ok(tree) => {
                cell.names = analyze(&tree);
                let mut statements = tree.stmts();
                if let Some(first) = statements.next()
                    && first.is_head("macrocall")
                    && first.args().first().and_then(Expr::as_sym) == Some("@bind")
                {
                    if statements.next().is_none() {
                        cell.slider = Slider::parse(first);
                    }
                    if cell.slider.is_none() {
                        cell.error = Some(format!(
                            "Line {}: put @bind name Slider(min:max) in its own cell with ascending integer bounds",
                            cell.source.line
                        ));
                    }
                }
                drop(statements);
                cell.tree = Some(tree);
            }
            Err(error) => cell.error = Some(error.to_string()),
        }
        cell
    }

    pub fn is_body_edit(&self, next: &Self) -> bool {
        let (Some(before), Some(after)) = (&self.tree, &next.tree) else {
            return false;
        };
        let before: Vec<_> = before.stmts().collect();
        let after: Vec<_> = after.stmts().collect();
        self.names.writes == next.names.writes
            && !before.is_empty()
            && before.len() == after.len()
            && before.iter().zip(after).all(|(old, new)| {
                let (Some(old), Some(new)) = (method_signature(old), method_signature(new)) else {
                    return false;
                };
                // Limit reuse to ordinary definitions owned by this cell.
                old == new && named_method(old)
            })
    }
}

fn named_method(signature: &Expr) -> bool {
    match signature.head() {
        Some("where" | "::") => named_method(&signature.args()[0]),
        Some("call") => signature.args()[0].as_sym().is_some(),
        _ => false,
    }
}
