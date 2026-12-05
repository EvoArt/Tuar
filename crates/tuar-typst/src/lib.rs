//! Tuar as a Typst plugin, built for wasm32-unknown-unknown (no WASI: Typst provides none) and
//! packaged by `tools/typst/build.sh`; `tools/typst/tuar.typ` is its Typst side.
//!
//! Typst calls plugin functions as pure functions, so there is no session between calls:
//! `run(earlier, code, kind)` runs the earlier chunks of the document again (their output
//! discarded), then `code`, and returns what it gave as JSON (`docshow::Outcome`). Plots come
//! back as CeTZ code. `kind` is `block` or `inline`; earlier chunks are separated by NUL bytes.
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

/// Runs `earlier` (NUL-separated chunks) then `code`; the outcome of `code` as JSON. An error in
/// an earlier chunk is reported as this chunk's error.
pub fn run(earlier: &str, code: &str, inline: bool) -> String {
    let mut it = Interp::new();
    let chunk = |code: &str, inline| Chunk { id: String::new(), inline, code: code.to_string() };
    let before: Vec<Chunk> = earlier.split('\0').filter(|c| !c.trim().is_empty()).map(|c| chunk(c, false)).collect();
    if let Some(e) = run_chunks(&mut it, &before, DisplayMode::Cetz).into_iter().find_map(|o| o.error) {
        let o = Outcome { error: Some(format!("an earlier chunk failed:\n{e}")), ..Outcome::default() };
        return o.json();
    }
    run_chunks(&mut it, &[chunk(code, inline)], DisplayMode::Cetz).remove(0).json()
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
    #[test]
    fn earlier_chunks_set_up_the_session() {
        let o = super::run("x = 2\0y = x + 1;", "println(y); y * 10", false);
        assert_eq!(o, r#"{"printed":"3\n","error":null,"graphic":null,"value":"30"}"#);
        assert!(super::run("nope()", "1", true).contains("an earlier chunk failed"));
        assert!(super::run("", "scatter([1.0], [2.0])", false).contains("cetz.canvas"));
    }
}
