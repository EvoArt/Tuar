//! Minimal dynamic loading (dlopen / LoadLibrary), to load libjulia at run time.
use std::ffi::c_void;

pub struct Lib(*mut c_void);

#[cfg(unix)]
mod sys {
    use std::ffi::{c_char, c_int, c_void};
    #[cfg_attr(target_os = "linux", link(name = "dl"))]
    unsafe extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlerror() -> *const c_char;
    }
    pub const RTLD_NOW: c_int = 2;
    #[cfg(target_os = "macos")]
    pub const RTLD_GLOBAL: c_int = 8;
    #[cfg(not(target_os = "macos"))]
    pub const RTLD_GLOBAL: c_int = 0x100;
}

#[cfg(windows)]
mod sys {
    use std::ffi::{c_char, c_void};
    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
        pub fn GetLastError() -> u32;
    }
    pub const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x8;
}

impl Lib {
    /// Load a shared library by path (its dependencies are found next to it).
    pub fn open(path: &std::path::Path) -> Result<Lib, String> {
        #[cfg(unix)]
        unsafe {
            use std::os::unix::ffi::OsStrExt;
            let c = std::ffi::CString::new(path.as_os_str().as_bytes()).map_err(|e| e.to_string())?;
            let h = sys::dlopen(c.as_ptr(), sys::RTLD_NOW | sys::RTLD_GLOBAL);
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
            let h = sys::LoadLibraryExW(w.as_ptr(), std::ptr::null_mut(), sys::LOAD_WITH_ALTERED_SEARCH_PATH);
            if h.is_null() {
                return Err(format!("cannot load {} (Windows error {})", path.display(), sys::GetLastError()));
            }
            Ok(Lib(h))
        }
    }

    /// Address of symbol `name`, if the library has it.
    pub fn sym(&self, name: &str) -> Option<*mut c_void> {
        let c = std::ffi::CString::new(name).ok()?;
        #[cfg(unix)]
        let p = unsafe { sys::dlsym(self.0, c.as_ptr()) };
        #[cfg(windows)]
        let p = unsafe { sys::GetProcAddress(self.0, c.as_ptr()) };
        if p.is_null() { None } else { Some(p) }
    }
}
