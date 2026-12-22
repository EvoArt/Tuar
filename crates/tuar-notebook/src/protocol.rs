use std::fmt::Write;

use crate::{CellKind, Display, Notebook, Status};
use tuar_vm::Interp;

/// A transport-neutral session for the local HTTP server and the browser worker.
/// Commands use a verb, an optional slash and index, then a newline and UTF-8 payload.
pub struct Document {
    notebook: Notebook,
    file: String,
    factory: fn() -> Interp,
}

impl Document {
    pub fn new(source: &str, file: &str, factory: fn() -> Interp) -> Self {
        Self {
            notebook: Notebook::new(source, file, factory),
            file: file.into(),
            factory,
        }
    }

    pub fn command(&mut self, message: &str) -> Result<(), &'static str> {
        let (command, payload) = message.split_once('\n').unwrap_or((message, ""));
        let (verb, arg) = command.split_once('/').unwrap_or((command, ""));
        let index = || arg.parse::<usize>().map_err(|_| "Invalid cell index.");
        match verb {
            "state" => {}
            "load" => {
                self.notebook.replace_source(payload);
                self.notebook.run_all();
            }
            "restore" => {
                self.notebook = Notebook::new(payload, &self.file, self.factory);
                self.notebook.set_reactive(arg != "manual");
            }
            "all" => self.notebook.run_all(),
            "run" => self.notebook.run_cell(index()?)?,
            "edit" => self.notebook.edit(index()?, payload.into())?,
            "slider" => self.notebook.set_slider(
                index()?,
                payload.parse().map_err(|_| "Invalid slider value.")?,
            )?,
            "reactive" => match payload {
                "true" => self.notebook.set_reactive(true),
                "false" => self.notebook.set_reactive(false),
                _ => return Err("Invalid execution mode."),
            },
            _ => return Err("Unknown notebook command."),
        }
        Ok(())
    }

    pub fn snapshot(&self) -> String {
        let mut json = format!("{{\"reactive\":{},\"cells\":[", self.notebook.reactive());
        for (i, (cell, slider, output)) in self.notebook.cells().enumerate() {
            if i != 0 {
                json.push(',');
            }
            let status = match output.status {
                Status::Pending => "pending",
                Status::Ready => "ready",
                Status::Stale => "stale",
                Status::Error => "error",
                Status::Blocked => "blocked",
            };
            let kind = if cell.kind == CellKind::Code {
                "code"
            } else {
                "markdown"
            };
            write!(
                json,
                "{{\"kind\":\"{kind}\",\"status\":\"{status}\",\"source\":"
            )
            .unwrap();
            string(&mut json, &cell.source);
            // (made here, from escaped text, for the page to insert as it is)
            json.push_str(",\"html\":");
            string(&mut json, &if cell.kind == CellKind::Code { crate::html::highlight(&cell.source) } else { crate::html::markdown(&cell.source) });
            if !output.printed.is_empty() {
                json.push_str(",\"printed\":");
                string(&mut json, &output.printed);
            }
            if let Some(error) = &output.error {
                json.push_str(",\"error\":");
                string(&mut json, error);
            }
            if let Some(slider) = slider {
                json.push_str(",\"slider\":{\"name\":");
                string(&mut json, &slider.name);
                write!(
                    json,
                    ",\"min\":{},\"max\":{},\"value\":{}}}",
                    slider.min, slider.max, slider.value
                )
                .unwrap();
            }
            if let Some(display) = &output.display {
                json.push_str(",\"display\":");
                encode_display(&mut json, display);
            }
            json.push('}');
        }
        json.push_str("]}");
        json
    }
}

fn encode_display(json: &mut String, display: &Display) {
    let (kind, text) = match display {
        Display::Text(text) => ("text", text),
        Display::Scalar(text) => ("scalar", text),
        Display::Svg(text) => ("svg", text),
        Display::Markdown(text) => ("markdown", text),
        Display::Table {
            columns,
            rows,
            total_rows,
            total_columns,
        } => {
            write!(json, "{{\"kind\":\"table\",\"totalRows\":{total_rows},\"totalColumns\":{total_columns},\"columns\":").unwrap();
            strings(json, columns);
            json.push_str(",\"rows\":[");
            for (i, row) in rows.iter().enumerate() {
                if i != 0 {
                    json.push(',');
                }
                strings(json, row);
            }
            json.push_str("]}");
            return;
        }
    };
    write!(json, "{{\"kind\":\"{kind}\",\"text\":").unwrap();
    string(json, text);
    json.push('}');
}

fn strings(json: &mut String, values: &[String]) {
    json.push('[');
    for (i, value) in values.iter().enumerate() {
        if i != 0 {
            json.push(',');
        }
        string(json, value);
    }
    json.push(']');
}

fn string(json: &mut String, value: &str) {
    json.push('"');
    for ch in value.chars() {
        match ch {
            '"' => json.push_str("\\\""),
            '\\' => json.push_str("\\\\"),
            '\n' => json.push_str("\\n"),
            '\r' => json.push_str("\\r"),
            '\t' => json.push_str("\\t"),
            ch if ch < ' ' => write!(json, "\\u{:04x}", ch as u32).unwrap(),
            ch => json.push(ch),
        }
    }
    json.push('"');
}
