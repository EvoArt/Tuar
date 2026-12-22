//! The parts of the operating system that std panics without on `wasm32-unknown-unknown` (a
//! Typst plugin, a browser without WASI), behind one door, as `crate::clock` is for time. On every
//! other target these are std's. File system calls need nothing here: they return errors. Under
//! WASI (`wasm32-wasip1`) there is no process id or standard temporary directory either.

/// An index or a size the program gave, as a `usize`. On a 32-bit target one that does not fit
/// becomes the largest `usize`, which fails the bounds check that follows; `as` would cut it to
/// its low 32 bits, some other element's index.
#[inline(always)]
pub fn uz(i: i64) -> usize {
    #[cfg(target_pointer_width = "64")]
    return i as usize;
    #[cfg(not(target_pointer_width = "64"))]
    return usize::try_from(i).unwrap_or(usize::MAX);
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
const NO_OS: bool = true;
#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
const NO_OS: bool = false;

/// The environment variables; none where there is no environment.
pub fn env_vars() -> Vec<(String, String)> {
    if NO_OS { Vec::new() } else { std::env::vars().collect() }
}

/// The temporary directory, if there is one.
pub fn temp_dir() -> Option<std::path::PathBuf> {
    if cfg!(target_os = "wasi") {
        // std panics; the host says where, and that it has given access to it
        return std::env::var_os("TMPDIR").map(Into::into);
    }
    if NO_OS { None } else { Some(std::env::temp_dir()) }
}

/// The process id; 0 where there is no process.
pub fn pid() -> u32 {
    if cfg!(target_family = "wasm") { 0 } else { std::process::id() }
}

/// Ends the process. Returns only where there is no process to end.
pub fn exit(code: i32) {
    if !NO_OS {
        std::process::exit(code)
    }
}
