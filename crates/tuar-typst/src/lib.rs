//! Tuar as a Typst plugin, built for wasm32-unknown-unknown (no WASI: Typst provides none) and
//! packaged by `tools/typst/build.sh`; `tools/typst/tuar.typ` is its Typst side.
//!
//! `run(earlier, code, kind)` runs `code` after the earlier chunks of the document and returns
//! what it gave as JSON (`docshow::Outcome`); plots come back as CeTZ code. `kind` is `block` or
//! `inline`; earlier chunks are separated by NUL bytes.
//!
//! Typst treats plugin calls as pure, but keeps the instance's memory between them. So the plugin
//! keeps one session, tagged with the code it has run (in the same NUL-joined form). When a call's
//! `earlier` equals the tag, as it does when Typst works through a document in order, only `code`
//! runs; otherwise (an edit, a call Typst answered from its cache, another order) a fresh session
//! replays `earlier` first. Results are the same either way.
use std::cell::RefCell;
use tuar_vm::Interp;
use tuar_vm::docshow::{Chunk, DisplayMode, Outcome, run_chunks};

#[cfg(target_arch = "wasm32")]
#[link(wasm_import_module = "typst_env")]
unsafe extern "C" {
    fn wasm_minimal_protocol_send_result_to_host(ptr: *const u8, len: usize);
    fn wasm_minimal_protocol_write_args_to_buffer(ptr: *mut u8);
}

/// The arguments of the current call, given their lengths.
#[cfg(target_arch = "wasm32")]
fn args(lens: &[usize]) -> Vec<Vec<u8>> {
    let mut buf = vec![0u8; lens.iter().sum()];
    unsafe { wasm_minimal_protocol_write_args_to_buffer(buf.as_mut_ptr()) };
    let mut out = Vec::with_capacity(lens.len());
    let mut at = 0;
    for &n in lens {
        out.push(buf[at..at + n].to_vec());
        at += n;
    }
    out
}

#[cfg(target_arch = "wasm32")]
fn reply(bytes: &[u8], status: i32) -> i32 {
    unsafe { wasm_minimal_protocol_send_result_to_host(bytes.as_ptr(), bytes.len()) };
    status
}

thread_local! {
    /// The session, and the code it has run.
    static SESSION: RefCell<Option<(String, Interp)>> = const { RefCell::new(None) };
    /// An interpreter with the standard library loaded, made by `init` when the module is
    /// pre-initialised (tools/typst/snapshot): the first fresh session takes it.
    static BASE: RefCell<Option<Interp>> = const { RefCell::new(None) };
}

/// An interpreter with every standard-library file loaded. User code sees the same as in a
/// fresh one, which loads the library lazily, name by name.
pub fn preloaded() -> Result<Interp, String> {
    let mut it = Interp::new();
    for i in 0..tuar_vm::interp::STDLIB.len() {
        it.load_stdlib(i).map_err(|e| e.msg)?;
    }
    Ok(it)
}

fn fresh_interp() -> Interp {
    BASE.with(|b| b.borrow_mut().take()).unwrap_or_else(Interp::new)
}

/// Run once by the snapshot tool (Wizer), which saves the memory it leaves behind into the
/// module: the plugin then starts with the standard library loaded.
#[cfg(target_arch = "wasm32")]
#[unsafe(export_name = "wizer.initialize")]
pub extern "C" fn init() {
    if let Ok(it) = preloaded() {
        BASE.with(|b| *b.borrow_mut() = Some(it));
    }
}

fn chunk(code: &str, inline: bool) -> Chunk {
    Chunk { id: String::new(), inline, code: code.to_string() }
}

/// Runs `code` after `earlier` (NUL-separated chunks); the outcome of `code` as JSON. An error in
/// an earlier chunk is reported as this chunk's error.
pub fn run(earlier: &str, code: &str, inline: bool) -> String {
    SESSION.with(|cell| {
        let mut session = cell.borrow_mut();
        if !matches!(&*session, Some((ran, _)) if ran == earlier) {
            *session = None;
            let mut it = fresh_interp();
            let before: Vec<Chunk> = earlier.split('\0').filter(|c| !c.trim().is_empty()).map(|c| chunk(c, false)).collect();
            if let Some(e) = run_chunks(&mut it, &before, DisplayMode::Cetz).into_iter().find_map(|o| o.error) {
                return Outcome { error: Some(format!("an earlier chunk failed:\n{e}")), ..Outcome::default() }.json();
            }
            *session = Some((earlier.to_string(), it));
        }
        let (ran, it) = session.as_mut().unwrap();
        let o = run_chunks(it, &[chunk(code, inline)], DisplayMode::Cetz).remove(0);
        if o.error.is_some() {
            *session = None;
        } else {
            if !ran.is_empty() {
                ran.push('\0');
            }
            ran.push_str(code);
        }
        o.json()
    })
}

#[cfg(target_arch = "wasm32")]
#[unsafe(no_mangle)]
pub extern "C" fn run_chunk(earlier: usize, code: usize, kind: usize) -> i32 {
    let a = args(&[earlier, code, kind]);
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let out = run(&text(&a[0]), &text(&a[1]), a[2] == b"inline");
    reply(out.as_bytes(), 0)
}

#[cfg(test)]
mod tests {
    use super::{preloaded, run};
    use tuar_vm::Interp;
    use tuar_vm::docshow::{Chunk, DisplayMode, run_chunks};

    /// The snapshot's interpreter, with the whole library loaded up front, behaves as one that
    /// loads it name by name: the same output for every runtime test program.
    #[test]
    fn a_preloaded_interpreter_gives_the_same_output() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/run");
        let mut files: Vec<_> = std::fs::read_dir(&dir).unwrap().map(|e| e.unwrap().path()).collect();
        files.extend(std::fs::read_dir(dir.join("tuar_only")).unwrap().map(|e| e.unwrap().path()));
        files.retain(|p| p.extension().is_some_and(|e| e == "tuar"));
        files.sort();
        assert!(files.len() > 40);
        let outcome = |mut it: Interp, code: &str| {
            let chunk = Chunk { id: String::new(), inline: false, code: code.to_string() };
            let o = run_chunks(&mut it, &[chunk], DisplayMode::Text).remove(0);
            (o.printed, o.error, o.value)
        };
        for f in files {
            let code = std::fs::read_to_string(&f).unwrap();
            let lazy = outcome(Interp::new(), &code);
            let eager = outcome(preloaded().unwrap(), &code);
            assert_eq!(lazy, eager, "{}", f.display());
        }
    }

    #[test]
    fn earlier_chunks_set_up_the_session() {
        let o = run("x = 2\0y = x + 1;", "println(y); y * 10", false);
        assert_eq!(o, r#"{"printed":"3\n","error":null,"graphic":null,"value":"30"}"#);
        assert!(run("nope()", "1", true).contains("an earlier chunk failed"));
        assert!(run("", "scatter([1.0], [2.0])", false).contains("cetz.canvas"));
    }

    #[test]
    fn the_session_is_reused_only_when_the_earlier_code_matches() {
        let value = |o: String| o.split("\"value\":").nth(1).unwrap().trim_end_matches('}').to_string();
        // in order, the session carries on: a reading of the clock is not taken again
        let t = value(run("", "t = time()", false));
        assert_eq!(value(run("t = time()", "t", false)), t);
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_ne!(value(run("t = time() ", "t", false)), t);
        assert_eq!(value(run("", "n = 0; k = 1;", false)), "null");
        assert_eq!(value(run("n = 0; k = 1;", "n += 1", false)), "\"1\"");
        assert_eq!(value(run("n = 0; k = 1;\0n += 1", "n += 10", false)), "\"11\"");
        // out of order, or after an edit: replayed from the start, with the same answers
        assert_eq!(value(run("n = 0; k = 1;", "n += 1", false)), "\"1\"");
        assert_eq!(value(run("n = 0; k = 2;\0n += 1", "n + k", false)), "\"3\"");
        // an error drops the session, and the next call replays
        assert_eq!(value(run("", "x = 5;", false)), "null");
        assert!(run("x = 5;", "error(\"boom\")", false).contains("boom"));
        assert_eq!(value(run("x = 5;", "x", false)), "\"5\"");
    }
}
