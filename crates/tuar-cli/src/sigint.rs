//! Ctrl-C in the REPL. At the prompt it discards the input and shows a fresh prompt; while code
//! runs it asks the interpreter to stop (`tuar_vm::interp::INTERRUPT`, raised as
//! `InterruptException`). JIT-compiled loops do not poll that flag, so a second Ctrl-C while the
//! first is still pending exits. Ctrl-D (or `exit()`) quits. Outside the REPL Ctrl-C keeps its
//! default meaning.
use tuar_vm::interp::INTERRUPT;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

const IDLE: u8 = 0;
const READING: u8 = 1;
const RUNNING: u8 = 2;

static STATE: AtomicU8 = AtomicU8::new(IDLE);
/// Ctrl-C was pressed at the prompt: the REPL drops what it has read of the current input.
static DISCARD: AtomicBool = AtomicBool::new(false);
static PROMPT: OnceLock<Vec<u8>> = OnceLock::new();

pub fn install(prompt: &str) {
    let _ = PROMPT.set(format!("^C\n{prompt}").into_bytes());
    sys::install();
}

/// Waiting for a line of input.
pub fn reading() {
    INTERRUPT.store(false, Ordering::Relaxed);
    STATE.store(READING, Ordering::SeqCst);
}

/// Running the input.
pub fn running() {
    INTERRUPT.store(false, Ordering::Relaxed);
    STATE.store(RUNNING, Ordering::SeqCst);
}

/// Whether Ctrl-C was pressed since the last call.
pub fn take_discard() -> bool {
    DISCARD.swap(false, Ordering::SeqCst)
}

/// The handler body: only atomics and a raw write, so it is safe in a Unix signal handler.
fn on_ctrl_c() {
    match STATE.load(Ordering::SeqCst) {
        READING => {
            DISCARD.store(true, Ordering::SeqCst);
            if let Some(p) = PROMPT.get() {
                sys::write_stdout(p);
            }
        }
        _ => {
            if INTERRUPT.swap(true, Ordering::SeqCst) {
                sys::write_stdout(b"\nInterrupt not handled; exiting.\n");
                sys::exit(130);
            }
        }
    }
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    const CTRL_C_EVENT: u32 = 0;
    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(h: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
        fn GetStdHandle(n: u32) -> *mut c_void;
        fn WriteFile(h: *mut c_void, buf: *const u8, n: u32, written: *mut u32, ov: *mut c_void) -> i32;
        fn ExitProcess(code: u32) -> !;
    }

    // Runs on a thread of its own. Ctrl-C ends a cooked console read with nothing read and
    // ERROR_OPERATION_ABORTED, which Rust's stdin retries, so the REPL keeps waiting for a line.
    unsafe extern "system" fn handler(event: u32) -> i32 {
        if event != CTRL_C_EVENT {
            return 0;
        }
        super::on_ctrl_c();
        1
    }

    pub fn install() {
        unsafe {
            // a parent that ignored Ctrl-C (`SetConsoleCtrlHandler(NULL, TRUE)`) passes that on
            SetConsoleCtrlHandler(None, 0);
            SetConsoleCtrlHandler(Some(handler), 1);
        }
    }

    pub fn write_stdout(b: &[u8]) {
        let mut n = 0;
        unsafe { WriteFile(GetStdHandle(STD_OUTPUT_HANDLE), b.as_ptr(), b.len() as u32, &mut n, std::ptr::null_mut()) };
    }

    pub fn exit(code: u32) -> ! {
        unsafe { ExitProcess(code) }
    }
}

#[cfg(unix)]
mod sys {
    const SIGINT: i32 = 2;

    unsafe extern "C" {
        // glibc and the BSDs give `signal` restart semantics, so a pending `read` resumes
        fn signal(sig: i32, handler: extern "C" fn(i32)) -> usize;
        fn write(fd: i32, buf: *const u8, n: usize) -> isize;
        fn _exit(code: i32) -> !;
    }

    extern "C" fn handler(_: i32) {
        super::on_ctrl_c();
    }

    pub fn install() {
        unsafe { signal(SIGINT, handler) };
    }

    pub fn write_stdout(b: &[u8]) {
        unsafe { write(1, b.as_ptr(), b.len()) };
    }

    pub fn exit(code: u32) -> ! {
        unsafe { _exit(code as i32) }
    }
}

#[cfg(not(any(windows, unix)))]
mod sys {
    pub fn install() {}
    pub fn write_stdout(_: &[u8]) {}
    pub fn exit(code: u32) -> ! {
        std::process::exit(code as i32)
    }
}
