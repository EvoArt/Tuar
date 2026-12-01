//! `tuarembed`: Tuar as a shared library. A host program (Julia through TuarCall.jl, R through the TuarCall
//! package, or any C program) starts Tuar with [`tuarembed_init`], then exchanges messages in the
//! interop wire format (docs/interop.md) with it:
//!
//! - `tuarembed_send(msg, len, TUAREMBED_REQUEST)` asks Tuar to do something (eval, call, ...);
//! - `tuarembed_recv` then returns events until the reply arrives: `TUAREMBED_OUTPUT` (text Tuar printed,
//!   for the host to show), `TUAREMBED_CALLBACK` (Tuar asks the host to run something, e.g. call a host
//!   function passed to Tuar; answer with `tuarembed_send(reply, len, TUAREMBED_REPLY)`) and finally
//!   `TUAREMBED_DONE` with the reply.
//!
//! Tuar runs on its own thread with a large stack (its interpreter recurses deeply); everything Tuar
//! touches stays on that thread. Callbacks run on the host's own thread (the one waiting in
//! `tuarembed_recv`), so a host runtime that is not thread-safe (R) is only ever entered from its
//! own thread. Requests made while serving a callback nest properly.
use tuar_interop::{ops, wire, Peer};
use tuar_vm::interp::Interp;
use std::cell::RefCell;
use std::ffi::{c_char, c_int, CStr, CString};
use std::rc::Rc;
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::{Mutex, OnceLock};
use std::time::Duration;

#[global_allocator]
static ALLOC: tuar_vm::alloc::Counting = tuar_vm::alloc::Counting;

const STACK: usize = 1 << 30;

pub const TUAREMBED_REQUEST: c_int = 0;
pub const TUAREMBED_REPLY: c_int = 1;

pub const TUAREMBED_TIMEOUT: c_int = 0;
pub const TUAREMBED_DONE: c_int = 1;
pub const TUAREMBED_OUTPUT: c_int = 2;
pub const TUAREMBED_CALLBACK: c_int = 3;
pub const TUAREMBED_ERROR: c_int = -1;

enum ToJ {
    Request(Vec<u8>),
    Reply(Vec<u8>),
}

enum ToHost {
    Done(Vec<u8>),
    Output(Vec<u8>),
    Callback(Vec<u8>),
}

struct Shared {
    to_j: Mutex<Sender<ToJ>>,
    from_j: Mutex<Receiver<ToHost>>,
}

static SHARED: OnceLock<Shared> = OnceLock::new();
static INIT: Mutex<()> = Mutex::new(());

thread_local! {
    /// The Tuar thread's ends of the channels.
    static J_RX: RefCell<Option<Receiver<ToJ>>> = const { RefCell::new(None) };
    static J_TX: RefCell<Option<Sender<ToHost>>> = const { RefCell::new(None) };
}

fn to_host(m: ToHost) {
    J_TX.with(|t| {
        if let Some(t) = t.borrow().as_ref() {
            let _ = t.send(m);
        }
    });
}

fn from_host() -> Option<ToJ> {
    J_RX.with(|r| r.borrow().as_ref().and_then(|r| r.recv().ok()))
}

/// The host runtime as Tuar's peer: Tuar's requests go to the host as callbacks.
struct HostPeer {
    rt: u8,
}

impl Peer for HostPeer {
    fn request(&self, it: Option<&mut Interp>, msg: Vec<u8>) -> Result<Vec<u8>, String> {
        let mut it = it;
        to_host(ToHost::Callback(msg));
        loop {
            match from_host() {
                Some(ToJ::Reply(r)) => return Ok(r),
                // the host, serving our callback, asks Tuar something: serve it (nested)
                Some(ToJ::Request(m)) => {
                    let reply = match it.as_deref_mut() {
                        Some(it) => ops::handle(it, &m, self.rt),
                        None => wire::error_reply("Tuar is busy (printing) and cannot run Tuar code now"),
                    };
                    to_host(ToHost::Done(reply));
                }
                None => return Err("the host program stopped talking to Tuar".into()),
            }
        }
    }
}

struct Opts {
    host: Option<u8>,
    color: bool,
    width: usize,
}

fn parse_opts(s: &str) -> Result<Opts, String> {
    let mut o = Opts { host: None, color: false, width: 0 };
    for kv in s.split([';', ',']).map(str::trim).filter(|x| !x.is_empty()) {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        match k.trim() {
            "host" => {
                o.host = match v.trim() {
                    "julia" => Some(tuar_vm::foreign::RT_JULIA),
                    "r" | "R" => Some(tuar_vm::foreign::RT_R),
                    "" | "none" | "c" => None,
                    other => return Err(format!("tuarembed_init: unknown host `{other}` (julia, r or none)")),
                }
            }
            "color" => o.color = v.trim() == "1" || v.trim() == "true",
            "width" => o.width = v.trim().parse().map_err(|_| format!("tuarembed_init: bad width `{v}`"))?,
            other => return Err(format!("tuarembed_init: unknown option `{other}`")),
        }
    }
    Ok(o)
}

fn worker(opts: Opts, rx: Receiver<ToJ>, tx: Sender<ToHost>, ready: Sender<Result<(), String>>) {
    let host = opts.host.unwrap_or(tuar_vm::foreign::RT_J);
    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        tuar_jit::aot::install_image(tuar_image::OBJ, tuar_image::MANIFEST);
        let mut it = Interp::new();
        tuar_jit::install(&mut it);
        tuar_interop::install(&mut it);
        it
    }));
    let mut it = match made {
        Ok(it) => it,
        Err(_) => {
            let _ = ready.send(Err("Tuar failed to start (panic while loading the standard library)".into()));
            return;
        }
    };
    it.file = "none".into();
    let out = tx.clone();
    it.out_sink = Some(Box::new(move |b: &[u8]| {
        let _ = out.send(ToHost::Output(b.to_vec()));
    }));
    it.flush_lines = true;
    tuar_vm::value::DISPLAY_COLOR.store(opts.color, std::sync::atomic::Ordering::Relaxed);
    tuar_vm::value::DISPLAY_WIDTH.store(opts.width, std::sync::atomic::Ordering::Relaxed);
    if let Some(rt) = opts.host {
        tuar_interop::set_peer(rt, Rc::new(HostPeer { rt }));
    }
    J_RX.with(|r| *r.borrow_mut() = Some(rx));
    J_TX.with(|t| *t.borrow_mut() = Some(tx));
    let _ = ready.send(Ok(()));
    while let Some(m) = from_host() {
        match m {
            ToJ::Request(m) => {
                let reply = ops::handle(&mut it, &m, host);
                to_host(ToHost::Done(reply));
            }
            ToJ::Reply(_) => {} // a reply nobody waits for (cannot happen with a well-behaved host)
        }
    }
    tuar_interop::shutdown();
}

fn set_err(err: *mut *mut c_char, msg: &str) {
    if !err.is_null() {
        let c = CString::new(msg.replace('\0', " ")).unwrap_or_default();
        unsafe { *err = c.into_raw() };
    }
}

/// Start Tuar. `opts`: `;`-separated `key=value`: `host=julia|r` (the host is that runtime: Tuar's
/// `julia_eval` etc. go to it), `color=1` (ANSI colour in displays), `width=N` (display width).
/// Returns 0 on success (also when Tuar is already running), else -1 with `*err` set to a message
/// (free it with `tuarembed_free_str`).
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_init(opts: *const c_char, err: *mut *mut c_char) -> c_int {
    let _g = INIT.lock().unwrap_or_else(|e| e.into_inner());
    if SHARED.get().is_some() {
        return 0;
    }
    let s = if opts.is_null() { String::new() } else { unsafe { CStr::from_ptr(opts) }.to_string_lossy().into_owned() };
    let opts = match parse_opts(&s) {
        Ok(o) => o,
        Err(m) => {
            set_err(err, &m);
            return -1;
        }
    };
    let (to_j, rx) = channel();
    let (tx, from_j) = channel();
    let (rtx, rrx) = channel();
    let spawned = std::thread::Builder::new().name("tuar".into()).stack_size(STACK).spawn(move || worker(opts, rx, tx, rtx));
    if let Err(e) = spawned {
        set_err(err, &format!("cannot start the Tuar thread: {e}"));
        return -1;
    }
    match rrx.recv() {
        Ok(Ok(())) => {
            let _ = SHARED.set(Shared { to_j: Mutex::new(to_j), from_j: Mutex::new(from_j) });
            0
        }
        Ok(Err(m)) => {
            set_err(err, &m);
            -1
        }
        Err(_) => {
            set_err(err, "the Tuar thread exited while starting");
            -1
        }
    }
}

/// Send a message to Tuar: `kind` = `TUAREMBED_REQUEST` (0) or `TUAREMBED_REPLY` (1, the answer to a
/// `TUAREMBED_CALLBACK`). The bytes are copied. Returns 0, or -1 if Tuar is not running.
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_send(buf: *const u8, len: usize, kind: c_int) -> c_int {
    let Some(s) = SHARED.get() else { return -1 };
    let v = if len == 0 { Vec::new() } else { unsafe { std::slice::from_raw_parts(buf, len) }.to_vec() };
    let m = if kind == TUAREMBED_REPLY { ToJ::Reply(v) } else { ToJ::Request(v) };
    match s.to_j.lock().unwrap_or_else(|e| e.into_inner()).send(m) {
        Ok(()) => 0,
        Err(_) => -1,
    }
}

/// Wait up to `timeout_ms` (negative: forever) for the next event from Tuar. Returns
/// `TUAREMBED_TIMEOUT` (0), `TUAREMBED_DONE` (1), `TUAREMBED_OUTPUT` (2) or `TUAREMBED_CALLBACK` (3) with
/// `*buf`/`*len` set (free with `tuarembed_free(buf, len)`), or `TUAREMBED_ERROR` (-1).
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_recv(timeout_ms: c_int, buf: *mut *mut u8, len: *mut usize) -> c_int {
    let Some(s) = SHARED.get() else { return TUAREMBED_ERROR };
    let rx = s.from_j.lock().unwrap_or_else(|e| e.into_inner());
    let m = if timeout_ms < 0 {
        match rx.recv() {
            Ok(m) => m,
            Err(_) => return TUAREMBED_ERROR,
        }
    } else {
        match rx.recv_timeout(Duration::from_millis(timeout_ms as u64)) {
            Ok(m) => m,
            Err(RecvTimeoutError::Timeout) => return TUAREMBED_TIMEOUT,
            Err(RecvTimeoutError::Disconnected) => return TUAREMBED_ERROR,
        }
    };
    let (kind, v) = match m {
        ToHost::Done(v) => (TUAREMBED_DONE, v),
        ToHost::Output(v) => (TUAREMBED_OUTPUT, v),
        ToHost::Callback(v) => (TUAREMBED_CALLBACK, v),
    };
    let b = v.into_boxed_slice();
    unsafe {
        *len = b.len();
        *buf = Box::into_raw(b) as *mut u8;
    }
    kind
}

/// Free a buffer returned by `tuarembed_recv`.
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_free(buf: *mut u8, len: usize) {
    if !buf.is_null() {
        unsafe { drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(buf, len))) };
    }
}

/// Free an error message from `tuarembed_init`.
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_free_str(s: *mut c_char) {
    if !s.is_null() {
        unsafe { drop(CString::from_raw(s)) };
    }
}

/// Interrupt the Tuar computation in progress (it fails with `InterruptException`).
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_interrupt() {
    tuar_vm::interp::INTERRUPT.store(true, std::sync::atomic::Ordering::Relaxed);
}

/// Tuar's version, e.g. "0.1.0".
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_version() -> *const c_char {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr() as *const c_char
}

/// Version of the wire format (docs/interop.md).
#[unsafe(no_mangle)]
pub extern "C" fn tuarembed_wire_version() -> u32 {
    wire::VERSION
}
