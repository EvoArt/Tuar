//! Julia embedded in Tuar: load libjulia, start it on the interpreter's thread, load the bridge
//! (`interop/TuarCall.jl/src/bridge.jl`, the same code TuarCall.jl uses) and talk to it through two C
//! function pointers. All Julia-side work (GC rooting, conversion, exceptions) happens in Julia;
//! Rust only passes byte buffers.
use crate::dl::Lib;
use crate::{ops, wire, Peer};
use tuar_vm::foreign::RT_JULIA;
use tuar_vm::interp::Interp;
use std::cell::Cell;
use std::ffi::{c_char, c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// The Julia half of the bridge, shared with TuarCall.jl.
pub const BRIDGE_JL: &str = include_str!("../../../interop/TuarCall.jl/src/bridge.jl");

type ReqFn = unsafe extern "C" fn(*const u8, usize, *mut usize) -> *mut u8;
type FreeFn = unsafe extern "C" fn(*mut u8);

struct Started {
    request: ReqFn,
    free: FreeFn,
    atexit: Option<unsafe extern "C" fn(c_int)>,
}

// Julia can be started once per process; its functions are plain C entry points.
unsafe impl Send for Started {}
unsafe impl Sync for Started {}
static STARTED: OnceLock<Result<Started, String>> = OnceLock::new();

thread_local! {
    /// The interpreter serving Julia's callbacks during a request (null: Tuar is busy printing).
    static CUR_IT: Cell<*mut Interp> = const { Cell::new(std::ptr::null_mut()) };
}

pub struct EmbeddedJulia {
    request: ReqFn,
    free: FreeFn,
}

impl EmbeddedJulia {
    /// Start Julia (once per process) from `bindir` (the directory holding the `julia`
    /// executable); default: `JULIA_BINDIR`, `JULIA_HOME`, else ask the `julia` on the PATH.
    pub fn start(bindir: Option<String>) -> Result<EmbeddedJulia, String> {
        let s = STARTED.get_or_init(|| unsafe { start(bindir) });
        match s {
            Ok(s) => Ok(EmbeddedJulia { request: s.request, free: s.free }),
            Err(e) => Err(e.clone()),
        }
    }
}

impl Peer for EmbeddedJulia {
    fn request(&self, it: Option<&mut Interp>, msg: Vec<u8>) -> Result<Vec<u8>, String> {
        let p = it.map_or(std::ptr::null_mut(), |r| r as *mut Interp);
        let prev = CUR_IT.with(|c| c.replace(p));
        let mut n = 0usize;
        let out = unsafe { (self.request)(msg.as_ptr(), msg.len(), &mut n) };
        CUR_IT.with(|c| c.set(prev));
        if out.is_null() {
            return Err("Julia bridge returned no reply".into());
        }
        let reply = unsafe { std::slice::from_raw_parts(out, n) }.to_vec();
        unsafe { (self.free)(out) };
        Ok(reply)
    }
}

/// Julia calling Tuar (a Tuar closure passed to Julia, `TuarObject` property access, ...).
unsafe extern "C" fn j_request(ptr: *const u8, len: usize, outlen: *mut usize) -> *mut u8 {
    let msg = unsafe { std::slice::from_raw_parts(ptr, len) };
    let it = CUR_IT.with(|c| c.get());
    let reply = if it.is_null() {
        wire::error_reply("Tuar is busy (printing a Julia object) and cannot run Tuar code now")
    } else {
        ops::handle(unsafe { &mut *it }, msg, RT_JULIA)
    };
    unsafe { *outlen = reply.len() };
    let mut v = Vec::with_capacity(8 + reply.len());
    v.extend_from_slice(&(reply.len() as u64).to_le_bytes());
    v.extend_from_slice(&reply);
    let b = Box::into_raw(v.into_boxed_slice()) as *mut u8;
    unsafe { b.add(8) }
}

unsafe extern "C" fn j_free(p: *mut u8) {
    if p.is_null() {
        return;
    }
    unsafe {
        let base = p.sub(8);
        let n = u64::from_le_bytes(std::slice::from_raw_parts(base, 8).try_into().unwrap()) as usize;
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(base, n + 8)));
    }
}

fn find_bindir(bindir: Option<String>) -> Result<PathBuf, String> {
    if let Some(b) = bindir.or_else(|| std::env::var("JULIA_BINDIR").ok()).or_else(|| std::env::var("JULIA_HOME").ok()) {
        return Ok(PathBuf::from(b));
    }
    // works for juliaup's launcher too
    let out = std::process::Command::new("julia")
        .args(["--startup-file=no", "--history-file=no", "-e", "print(Sys.BINDIR)"])
        .output()
        .map_err(|e| format!("cannot find Julia: `julia` is not on the PATH ({e}); set JULIA_BINDIR or call julia_setup(bindir = ...)"))?;
    if !out.status.success() {
        return Err("cannot find Julia: `julia -e print(Sys.BINDIR)` failed; set JULIA_BINDIR".into());
    }
    Ok(PathBuf::from(String::from_utf8_lossy(&out.stdout).trim().to_string()))
}

fn libjulia(bindir: &Path) -> Result<PathBuf, String> {
    let cands: Vec<PathBuf> = if cfg!(windows) {
        vec![bindir.join("libjulia.dll")]
    } else if cfg!(target_os = "macos") {
        vec![bindir.join("../lib/libjulia.1.dylib"), bindir.join("../lib/libjulia.dylib")]
    } else {
        vec![bindir.join("../lib/libjulia.so.1"), bindir.join("../lib/libjulia.so")]
    };
    cands.iter().find(|p| p.exists()).cloned().ok_or_else(|| format!("libjulia not found next to {} (looked for {})", bindir.display(), cands[0].display()))
}

unsafe fn start(bindir: Option<String>) -> Result<Started, String> {
    let bindir = find_bindir(bindir)?;
    let path = libjulia(&bindir)?;
    let lib = Lib::open(&path)?;
    let sym = |n: &str| lib.sym(n).ok_or_else(|| format!("{} has no symbol {n}", path.display()));
    type InitFn = unsafe extern "C" fn(*const c_char, *const c_char);
    type EvalFn = unsafe extern "C" fn(*const c_char) -> *mut c_void;
    type ExcFn = unsafe extern "C" fn() -> *mut c_void;
    type U64Fn = unsafe extern "C" fn(*mut c_void) -> u64;
    type StrFn = unsafe extern "C" fn(*mut c_void) -> *const c_char;
    let init: InitFn = match lib.sym("jl_init_with_image_file").or_else(|| lib.sym("jl_init_with_image")) {
        Some(p) => unsafe { std::mem::transmute::<*mut c_void, InitFn>(p) },
        None => return Err(format!("{} has no jl_init_with_image", path.display())),
    };
    let eval: EvalFn = unsafe { std::mem::transmute::<*mut c_void, EvalFn>(sym("jl_eval_string")?) };
    let exc: ExcFn = unsafe { std::mem::transmute::<*mut c_void, ExcFn>(sym("jl_exception_occurred")?) };
    let unbox: U64Fn = unsafe { std::mem::transmute::<*mut c_void, U64Fn>(sym("jl_unbox_uint64")?) };
    let typeof_str: Option<StrFn> = lib.sym("jl_typeof_str").map(|p| unsafe { std::mem::transmute::<*mut c_void, StrFn>(p) });
    let atexit = lib.sym("jl_atexit_hook").map(|p| unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn(c_int)>(p) });
    let bindir_c = CString::new(bindir.to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
    unsafe { init(bindir_c.as_ptr(), std::ptr::null()) };
    std::mem::forget(lib);
    let run = |code: &str| -> Result<*mut c_void, String> {
        let c = CString::new(code).map_err(|e| e.to_string())?;
        let v = unsafe { eval(c.as_ptr()) };
        let e = unsafe { exc() };
        if v.is_null() || !e.is_null() {
            let t = match typeof_str {
                Some(f) if !e.is_null() => unsafe { std::ffi::CStr::from_ptr(f(e)) }.to_string_lossy().into_owned(),
                _ => "an exception".into(),
            };
            return Err(format!("starting Julia's side of the Tuar bridge failed with {t}"));
        }
        Ok(v)
    };
    let ptr = |expr: &str| -> Result<u64, String> { Ok(unsafe { unbox(run(expr)?) }) };
    // TuarCall.jl's copy of the bridge is precompiled (much faster first calls); else evaluate ours
    let probe = "UInt64(try; Base.find_package(\"TuarCall\") !== nothing && (Core.eval(Main, :(import TuarCall)); true) &&                  Main.TuarCall.TuarCallBridge.WIRE_VERSION == 1; catch; false; end)";
    if std::env::var_os("TUAR_JULIA_BRIDGE_SOURCE").is_none() && ptr(probe)? == 1 {
        run("const TuarCallBridge = TuarCall.TuarCallBridge")?;
    } else {
        run(BRIDGE_JL)?;
    }
    let request = ptr("UInt64(TuarCallBridge.c_request_ptr())")?;
    let free = ptr("UInt64(TuarCallBridge.c_free_ptr())")?;
    run(&format!("TuarCallBridge.set_c_peer(Ptr{{Cvoid}}(UInt({})), Ptr{{Cvoid}}(UInt({})))", j_request as usize, j_free as usize))?;
    Ok(Started {
        request: unsafe { std::mem::transmute::<usize, ReqFn>(request as usize) },
        free: unsafe { std::mem::transmute::<usize, FreeFn>(free as usize) },
        atexit,
    })
}

/// Run Julia's exit hooks (flush its streams, finalizers) if it was started. Call on the thread
/// that started it, before the process exits.
pub fn shutdown() {
    if let Some(Ok(s)) = STARTED.get() {
        if let Some(f) = s.atexit {
            unsafe { f(0) };
        }
    }
}
