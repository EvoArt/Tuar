//! Tuar as a WebAssembly module: the T0 interpreter and the standard library, no JIT (Cranelift
//! cannot emit code into a wasm sandbox). Build with
//!     cargo build --release -p tuar-wasm --target wasm32-wasip1
//! and drive it from a host (see tools/wasm/run.mjs):
//!     p = tuar_alloc(n); write UTF-8 source at p; status = tuar_eval(p, n); tuar_free(p, n)
//!     read tuar_out_len() bytes at tuar_out_ptr()   (printed output, then the error if status != 0)
//! One interpreter persists across calls, so a host can run a REPL or a notebook.
use tuar_vm::Interp;
use std::cell::RefCell;
use std::rc::Rc;

thread_local! {
    static NOTEBOOK: RefCell<Option<tuar_notebook::Document>> = const { RefCell::new(None) };
    static STATE: RefCell<Option<Interp>> = const { RefCell::new(None) };
    static OUT: Rc<RefCell<Vec<u8>>> = Rc::new(RefCell::new(Vec::new()));
}

fn out() -> Rc<RefCell<Vec<u8>>> {
    OUT.with(|o| o.clone())
}

/// Runs `src` in the persistent interpreter; returns 0, or 1 on error. Output (and the formatted
/// error) is in the buffer at `tuar_out_ptr`.
pub fn eval(src: &str) -> i32 {
    let buf = out();
    buf.borrow_mut().clear();
    STATE.with(|s| {
        let mut s = s.borrow_mut();
        let it = s.get_or_insert_with(|| {
            let mut it = Interp::new();
            let sink = buf.clone();
            it.out_sink = Some(Box::new(move |b: &[u8]| sink.borrow_mut().extend_from_slice(b)));
            it
        });
        let r = it.run_source(src);
        it.flush_out();
        match r {
            Ok(_) => 0,
            Err(e) => {
                let msg = it.format_error(&e);
                let mut b = buf.borrow_mut();
                b.extend_from_slice(msg.as_bytes());
                b.push(b'\n');
                1
            }
        }
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn tuar_alloc(len: usize) -> *mut u8 {
    let mut v = Vec::<u8>::with_capacity(len.max(1));
    let p = v.as_mut_ptr();
    std::mem::forget(v);
    p
}

/// # Safety
/// `p` and `len` must come from one `tuar_alloc` call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tuar_free(p: *mut u8, len: usize) {
    drop(unsafe { Vec::from_raw_parts(p, 0, len.max(1)) });
}

/// # Safety
/// `p` must point to `len` readable bytes (UTF-8 source).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tuar_eval(p: *const u8, len: usize) -> i32 {
    let bytes = unsafe { std::slice::from_raw_parts(p, len) };
    match std::str::from_utf8(bytes) {
        Ok(src) => eval(src),
        Err(_) => {
            out().borrow_mut().clear();
            out().borrow_mut().extend_from_slice(b"ERROR: source is not valid UTF-8\n");
            1
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn tuar_out_ptr() -> *const u8 {
    OUT.with(|o| o.borrow().as_ptr())
}

#[unsafe(no_mangle)]
pub extern "C" fn tuar_out_len() -> usize {
    OUT.with(|o| o.borrow().len())
}

#[cfg(test)]
mod tests {
    #[test]
    fn persistent_state_output_and_errors() {
        assert_eq!(super::eval("x = 2; println(x + 1)"), 0);
        assert_eq!(super::out().borrow().as_slice(), b"3\n");
        assert_eq!(super::eval("println(x * 10)"), 0);
        assert_eq!(super::out().borrow().as_slice(), b"20\n");
        assert_eq!(super::eval("error(\"boom\")"), 1);
        assert!(String::from_utf8_lossy(&super::out().borrow()).contains("boom"));
    }
}

/// Run a notebook command and write its JSON snapshot to the output buffer.
///
/// # Safety
/// `p` must point to `len` readable bytes (UTF-8 command).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn tuar_notebook(p: *const u8, len: usize) -> i32 {
    let bytes = unsafe { std::slice::from_raw_parts(p, len) };
    let result = std::str::from_utf8(bytes).map_err(|_| "Command is not valid UTF-8.").and_then(|command| {
        NOTEBOOK.with(|state| {
            let mut state = state.borrow_mut();
            let notebook = state.get_or_insert_with(|| tuar_notebook::Document::new("", "notebook.tuar", Interp::new));
            notebook.command(command)?;
            Ok(notebook.snapshot())
        })
    });
    let (status, response) = match result {
        Ok(snapshot) => (0, snapshot),
        Err(error) => (1, error.to_string()),
    };
    *out().borrow_mut() = response.into_bytes();
    status
}
