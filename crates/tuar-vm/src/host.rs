//! The parts of the operating system that std panics without on `wasm32-unknown-unknown` (a
//! Typst plugin, a browser without WASI), behind one door, as `crate::clock` is for time. On every
//! other target these are std's. File system calls need nothing here: they return errors.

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
    if NO_OS { None } else { Some(std::env::temp_dir()) }
}

/// The process id; 0 where there is no process.
pub fn pid() -> u32 {
    if NO_OS { 0 } else { std::process::id() }
}

/// Ends the process. Returns only where there is no process to end.
pub fn exit(code: i32) {
    if !NO_OS {
        std::process::exit(code)
    }
}
