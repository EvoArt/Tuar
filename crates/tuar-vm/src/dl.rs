//! Minimal dynamic loading (dlopen / LoadLibrary): libjulia for `tuar-interop`, and the libraries
//! `ccall` and `Libdl` use (`ffi.rs`).
use std::ffi::c_void;

pub struct Lib(*mut c_void);

#[cfg(unix)]
mod sys {
    use std::ffi::{c_char, c_int, c_void};
    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *const c_char;
    }
    pub const RTLD_LAZY: c_int = 1;
    #[cfg(target_os = "macos")]
    pub const RTLD_GLOBAL: c_int = 8;
    #[cfg(not(target_os = "macos"))]
    pub const RTLD_GLOBAL: c_int = 0x100;
}

#[cfg(windows)]
mod sys {
    use std::ffi::{c_char, c_int, c_void};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        pub fn FreeLibrary(module: *mut c_void) -> c_int;
        pub fn GetLastError() -> u32;
    }
    pub const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
}

impl Lib {
    /// Load a shared library by path (its dependencies are found next to it) or by name.
    pub fn open(path: &std::path::Path) -> Result<Lib, String> {
        #[cfg(unix)]
        unsafe {
            use std::os::unix::ffi::OsStrExt;
            let c = std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
            let h = sys::dlopen(c.as_ptr(), sys::RTLD_LAZY | sys::RTLD_GLOBAL);
            if h.is_null() {
                let e = sys::dlerror();
                let msg = if e.is_null() { "unknown error".to_string() } else { std::ffi::CStr::from_ptr(e).to_string_lossy().into_owned() };
                return Err(format!("cannot load {}: {msg}", path.display()));
            }
            Ok(Lib(h))
        }
        #[cfg(windows)]
        unsafe {
            use std::os::windows::ffi::OsStrExt;
            let w: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
            // (the altered search path is only defined for absolute paths)
            let flags = if path.is_absolute() { sys::LOAD_WITH_ALTERED_SEARCH_PATH } else { 0 };
            let h = sys::LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), flags);
            if h.is_null() {
                let code = sys::GetLastError();
                let why = match code {
                    126 => ": it, or a library it needs, was not found".to_string(),
                    193 => ": it is for another processor architecture".to_string(),
                    c => format!(" (Windows error {c})"),
                };
                return Err(format!("cannot load {}{why}", path.display()));
            }
            Ok(Lib(h))
        }
        #[cfg(not(any(unix, windows)))]
        Err(format!("cannot load {}: no shared libraries on this platform", path.display()))
    }

    /// The operating system's handle.
    pub fn handle(&self) -> usize {
        self.0 as usize
    }

    /// The library `handle` (from [`Lib::handle`]) stands for.
    ///
    /// # Safety
    /// `handle` must be a library that is still loaded.
    pub unsafe fn from_handle(handle: usize) -> Lib {
        Lib(handle as *mut c_void)
    }

    /// Address of symbol `name`, if the library has it.
    pub fn sym(&self, name: &str) -> Option<*mut c_void> {
        #[cfg(any(unix, windows))]
        {
            let c = std::ffi::CString::new(name).ok()?;
            #[cfg(unix)]
            let p = unsafe { sys::dlsym(self.0, c.as_ptr()) };
            #[cfg(windows)]
            let p = unsafe { sys::GetProcAddress(self.0, c.as_ptr()) };
            if p.is_null() { None } else { Some(p) }
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = name;
            None
        }
    }

    /// Unload it (addresses of its symbols become invalid).
    pub fn close(self) {
        #[cfg(unix)]
        unsafe {
            sys::dlclose(self.0);
        }
        #[cfg(windows)]
        unsafe {
            sys::FreeLibrary(self.0);
        }
    }
}

/// A symbol of the running program or of the C library.
pub fn process_sym(name: &str) -> Option<*mut c_void> {
    #[cfg(unix)]
    unsafe {
        let c = std::ffi::CString::new(name).ok()?;
        let p = sys::dlsym(std::ptr::null_mut(), c.as_ptr());
        #[cfg(target_os = "macos")]
        let p = if p.is_null() { sys::dlsym(-2isize as *mut c_void, c.as_ptr()) } else { p };
        if p.is_null() { None } else { Some(p) }
    }
    #[cfg(windows)]
    {
        // Windows has no global symbol table: the C runtime, then the system libraries
        ["ucrtbase.dll", "msvcrt.dll", "kernel32.dll", "user32.dll", "advapi32.dll"].iter().find_map(|l| Lib::open(std::path::Path::new(l)).ok()?.sym(name))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = name;
        None
    }
}

/// The extension of shared libraries here (`Libdl.dlext`).
pub const DLEXT: &str = if cfg!(windows) {
    "dll"
} else if cfg!(target_os = "macos") {
    "dylib"
} else {
    "so"
};
