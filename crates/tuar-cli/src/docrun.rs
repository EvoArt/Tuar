//! Running Tuar code from LaTeX documents: `tuar latex job.tuarcode` runs the chunks that
//! `tuar.sty` wrote to `job.tuarcode`, in one session with the JIT, and writes each chunk's
//! results to `job-tuar/`; a plot shown by a chunk is written as TikZ. (Typst runs Tuar as a
//! plugin instead: crates/tuar-typst.)
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use tuar_vm::Interp;

pub const STY: &str = include_str!("../../../tools/latex/tuar.sty");

pub use tuar_vm::docshow::{DisplayMode, display, is_plot};
use tuar_vm::docshow::{Chunk, Outcome};

/// Runs the chunks in one session with the JIT, as `tuar file.tuar` does.
fn run_chunks(file: &str, chunks: &[Chunk], mode: DisplayMode) -> Vec<Outcome> {
    let mut it = Interp::new();
    tuar_jit::install(&mut it);
    tuar_interop::install(&mut it);
    it.file = file.to_string();
    it.entry_file = file.to_string();
    let out = tuar_vm::docshow::run_chunks(&mut it, chunks, mode);
    drop(it);
    tuar_interop::shutdown();
    out
}

fn write_file(path: &Path, s: &str) -> Result<(), String> {
    std::fs::write(path, s).map_err(|e| format!("tuar: cannot write {}: {e}", path.display()))
}

/// pdfTeX may write bytes it considers unprintable as ^^xx; undo that.
fn untex(line: &str) -> String {
    let b = line.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'^' && i + 3 < b.len() && b[i + 1] == b'^' && b[i + 2].is_ascii_hexdigit() && b[i + 3].is_ascii_hexdigit() {
            if let Ok(v) = u8::from_str_radix(&line[i + 2..i + 4], 16) {
                out.push(v);
                i += 4;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The chunks of a `.tuarcode` file: each starts with a line `%%tuar chunk <n> <block|inline>`.
fn read_tuarcode(src: &str) -> Vec<Chunk> {
    let mut chunks: Vec<Chunk> = vec![];
    for line in src.lines() {
        if let Some(head) = line.strip_prefix("%%tuar chunk ") {
            let mut w = head.split_whitespace();
            let id = w.next().unwrap_or("0").to_string();
            let inline = w.next() == Some("inline");
            chunks.push(Chunk { id, inline, code: String::new() });
        } else if let Some(c) = chunks.last_mut() {
            c.code.push_str(&untex(line));
            c.code.push('\n');
        }
    }
    chunks
}

/// Text for LaTeX's running text (an inline value).
fn latex_text(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\textbackslash{}"),
            '{' | '}' | '$' | '&' | '#' | '_' | '%' => {
                out.push('\\');
                out.push(c);
            }
            '^' => out.push_str("\\textasciicircum{}"),
            '~' => out.push_str("\\textasciitilde{}"),
            '\n' => out.push(' '),
            _ => out.push(c),
        }
    }
    out
}

/// `tuar latex job.tuarcode`: runs the chunks and writes, for chunk n, into `job-tuar/`:
/// `n.code` (the code), `n.out` (printed text, the value as text, or the error; verbatim) and
/// `n.tex` (the plot as TikZ, or an inline value). Skips the run when the code is unchanged since the last one.
pub fn latex(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("--sty") => {
            return match write_file(Path::new("tuar.sty"), STY) {
                Ok(()) => {
                    println!("wrote tuar.sty");
                    0
                }
                Err(e) => {
                    eprintln!("{e}");
                    1
                }
            };
        }
        Some(p) if !p.starts_with('-') => {}
        _ => {
            eprintln!("usage: tuar latex job.tuarcode   (run by tuar.sty)\n       tuar latex --sty         (write tuar.sty here)");
            return 2;
        }
    }
    let path = PathBuf::from(&args[0]);
    let src = match std::fs::read(&path) {
        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
        Err(e) => {
            eprintln!("tuar: cannot read {}: {e}", path.display());
            return 1;
        }
    };
    let job = path.with_extension("");
    let dir = PathBuf::from(format!("{}-tuar", job.display()));
    let stamp = dir.join("code.tuar");
    if std::fs::read_to_string(&stamp).is_ok_and(|old| old == src) {
        return 0;
    }
    let chunks = read_tuarcode(&src);
    let outcomes = run_chunks(&path.display().to_string(), &chunks, DisplayMode::Tikz);
    let _ = std::fs::remove_dir_all(&dir);
    if let Err(e) = std::fs::create_dir_all(&dir) {
        eprintln!("tuar: cannot create {}: {e}", dir.display());
        return 1;
    }
    let mut failed = false;
    for (c, o) in chunks.iter().zip(&outcomes) {
        let mut text = o.printed.clone();
        let mut tex = String::new();
        if c.inline {
            if let Some(v) = &o.value {
                tex = latex_text(v);
            }
        } else if let Some(v) = &o.value {
            text.push_str(v);
            text.push('\n');
        }
        if let Some(g) = &o.graphic {
            tex = g.clone();
        }
        if let Some(e) = &o.error {
            if !failed {
                eprintln!("tuar: chunk {} failed:\n{e}", c.id);
            }
            failed = true;
            let _ = writeln!(text, "{e}");
            if c.inline {
                tex = "\\textbf{??}".into();
            }
        }
        let n = |ext: &str| dir.join(format!("{}.{ext}", c.id));
        let r = (if text.is_empty() { Ok(()) } else { write_file(&n("out"), &text) })
            .and_then(|_| if c.inline { Ok(()) } else { write_file(&n("code"), &c.code) })
            .and_then(|_| write_file(&n("tex"), &tex));
        if let Err(e) = r {
            eprintln!("{e}");
            return 1;
        }
    }
    // the stamp last, so a run that stopped part way is redone; a failed chunk is not rerun
    // until the code changes, and its error is shown in the document
    match write_file(&stamp, &src) {
        Ok(()) => i32::from(failed),
        Err(e) => {
            eprintln!("{e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tuarcode_splits_into_chunks_and_undoes_tex_escapes() {
        let c = read_tuarcode("%%tuar chunk 1 block\nx = 1\ny = \"^^c3^^a9\"\n%%tuar chunk 2 inline\nx + 1\n");
        assert_eq!(c.len(), 2);
        assert_eq!(c[0].code, "x = 1\ny = \"é\"\n");
        assert!(c[1].inline && c[1].id == "2");
    }

}
