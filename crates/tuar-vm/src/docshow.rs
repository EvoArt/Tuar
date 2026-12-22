//! Running chunks of code for a document (LaTeX, Typst) and showing their values: shared by
//! `tuar latex` (tuar-cli) and the Typst plugin (tuar-typst).
use crate::interp::{Ctrl, Interp};
use crate::plotdraw::Format;
use crate::value::Value;
use std::cell::RefCell;
use std::rc::Rc;

/// How a shown plot is written; anything else is shown as text.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum DisplayMode {
    Text,
    Svg,
    Tikz,
    Cetz,
    Unicode,
}

#[derive(Clone, Copy)]
pub struct PlotDisplay {
    pub mode: DisplayMode,
    pub viewer: Option<fn(&mut Interp, &str) -> Result<(), Ctrl>>,
}

impl DisplayMode {
    pub fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "text" => DisplayMode::Text,
            "svg" => DisplayMode::Svg,
            "tikz" => DisplayMode::Tikz,
            "cetz" => DisplayMode::Cetz,
            "unicode" => DisplayMode::Unicode,
            _ => return None,
        })
    }
    /// From `TUAR_DISPLAY`, or text.
    pub fn from_env() -> Self {
        std::env::var("TUAR_DISPLAY").ok().and_then(|s| Self::parse(&s)).unwrap_or(DisplayMode::Text)
    }
}

pub fn is_plot(it: &Interp, v: &Value) -> bool {
    matches!(v, Value::Struct(s) if matches!(it.types.structs[s.def as usize].name.as_ref(), "Plot" | "Plot3" | "PlotFigure"))
}

pub(crate) fn render_plot(it: &mut Interp, v: &Value, mode: DisplayMode) -> Result<String, Ctrl> {
    let format = match mode {
        DisplayMode::Text => return crate::builtins::display_string(it, v),
        DisplayMode::Svg => Format::Svg,
        DisplayMode::Tikz => Format::Tikz,
        DisplayMode::Cetz => Format::Cetz,
        DisplayMode::Unicode => Format::Unicode,
    };
    crate::plot::render(it, v, format, None)
}

/// A value as shown: `Ok(code)` for a plot in a graphics mode, `Err(text)` otherwise.
pub fn display(it: &mut Interp, v: &Value, mode: DisplayMode) -> Result<String, String> {
    if mode != DisplayMode::Text && is_plot(it, v)
        && let Ok(s) = render_plot(it, v, mode)
    {
        return Ok(s);
    }
    if mode == DisplayMode::Svg
        && let Ok(Some(s)) = crate::builtins::show_svg(it, v)
    {
        return Ok(s);
    }
    Err(crate::builtins::display_string(it, v).unwrap_or_else(|_| it.types.show(v)))
}

/// Whether code ends with `;`, a comment after it aside (the REPL's rule for hiding a value).
pub fn ends_with_semicolon(code: &str) -> bool {
    let Some(last) = code.lines().map(str::trim).rfind(|l| !l.is_empty() && !l.starts_with('#')) else {
        return false;
    };
    // drop a trailing comment: a # outside a string or character literal
    let (mut quote, mut escaped, mut end) = (None, false, last.len());
    for (i, ch) in last.char_indices() {
        match quote {
            Some(_) if escaped => escaped = false,
            Some(_) if ch == '\\' => escaped = true,
            Some(q) if ch == q => quote = None,
            Some(_) => {}
            None if ch == '"' || ch == '\'' && !last[..i].ends_with(|c: char| c.is_alphanumeric() || c == ')' || c == ']') => {
                quote = Some(ch)
            }
            None if ch == '#' => {
                end = i;
                break;
            }
            None => {}
        }
    }
    last[..end].trim_end().ends_with(';')
}

/// One piece of code from a document. An `inline` chunk is an expression whose value is set in
/// running text, so it is always shown, as text.
pub struct Chunk {
    pub id: String,
    pub inline: bool,
    pub code: String,
}

/// What running a chunk gave: printed text, the error if it failed, and the shown value as
/// graphics code or as text.
#[derive(Default, Debug)]
pub struct Outcome {
    pub printed: String,
    pub error: Option<String>,
    pub graphic: Option<String>,
    pub value: Option<String>,
}

/// Runs the chunks in order in `it` (one session), capturing what they print. After an error
/// the rest are not run.
pub fn run_chunks(it: &mut Interp, chunks: &[Chunk], mode: DisplayMode) -> Vec<Outcome> {
    let printed = Rc::new(RefCell::new(Vec::<u8>::new()));
    let sink = printed.clone();
    let old = it.out_sink.replace(Box::new(move |b: &[u8]| sink.borrow_mut().extend_from_slice(b)));
    let mut out = Vec::with_capacity(chunks.len());
    let mut failed = false;
    for c in chunks {
        if failed {
            out.push(Outcome { error: Some("not run: an earlier chunk failed".into()), ..Outcome::default() });
            continue;
        }
        printed.borrow_mut().clear();
        let mut o = Outcome::default();
        match it.run_source(&c.code) {
            Ok(v) => {
                let quiet = !c.inline && ends_with_semicolon(&c.code);
                if !quiet && !matches!(v, Value::Nothing) {
                    match display(it, &v, if c.inline { DisplayMode::Text } else { mode }) {
                        Ok(g) => o.graphic = Some(g),
                        Err(t) => o.value = Some(t),
                    }
                }
            }
            Err(e) => {
                o.error = Some(it.format_error(&e));
                failed = true;
            }
        }
        it.flush_out();
        o.printed = String::from_utf8_lossy(&printed.borrow()).into_owned();
        out.push(o);
    }
    it.out_sink = old;
    out
}

/// A JSON string literal.
pub fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl Outcome {
    /// `{"printed": ..., "error": ..., "graphic": ..., "value": ...}`, absent fields null.
    pub fn json(&self) -> String {
        let opt = |v: &Option<String>| v.as_deref().map_or("null".to_string(), json_str);
        format!(
            "{{\"printed\":{},\"error\":{},\"graphic\":{},\"value\":{}}}",
            json_str(&self.printed),
            opt(&self.error),
            opt(&self.graphic),
            opt(&self.value)
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_semicolon_before_a_comment_hides_the_value() {
        assert!(ends_with_semicolon("x = 1;  # 100% hidden\n"));
        assert!(ends_with_semicolon("x = 1;\n# a note\n\n"));
        assert!(!ends_with_semicolon("x = \"a;#b\""));
        assert!(!ends_with_semicolon("x'  # ;"));
        assert!(!ends_with_semicolon(""));
    }

    #[test]
    fn chunks_share_a_session_and_stop_at_an_error() {
        let mut it = Interp::new();
        let chunks = |v: &[&str]| v.iter().enumerate().map(|(i, c)| Chunk { id: i.to_string(), inline: false, code: c.to_string() }).collect::<Vec<_>>();
        let o = run_chunks(&mut it, &chunks(&["x = 2;", "println(x + 1); x * 10", "nope()", "1"]), DisplayMode::Cetz);
        assert_eq!((o[0].value.as_deref(), o[1].printed.as_str(), o[1].value.as_deref()), (None, "3\n", Some("20")));
        assert!(o[2].error.as_deref().is_some_and(|e| e.contains("nope")));
        assert!(o[3].error.as_deref().is_some_and(|e| e.contains("not run")));
        let o = run_chunks(&mut it, &chunks(&["scatter([1.0], [2.0])"]), DisplayMode::Cetz);
        assert!(o[0].graphic.as_deref().is_some_and(|g| g.contains("cetz.canvas")));
        assert_eq!(Outcome { value: Some("a\"b\n".into()), ..Outcome::default() }.json(), r#"{"printed":"","error":null,"graphic":null,"value":"a\"b\n"}"#);
    }
}
