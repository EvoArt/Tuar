//! What the terminal on stdout can show, for the rich display of statistical results: colour
//! (ANSI, xterm-256) and width.
//!
//! Colour is on when stdout is a terminal, unless `NO_COLOR` is set or `TERM=dumb`; `TUAR_COLOR=1`
//! (or `always`) forces it on, e.g. for `| less -R`, and `TUAR_COLOR=0` (or `never`) off. The width
//! is `COLUMNS` when set, else the terminal's; output that is not a terminal has no width limit.
use std::io::IsTerminal;
use std::sync::atomic::Ordering;

pub fn init() {
    let tty = std::io::stdout().is_terminal();
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let color = match env("TUAR_COLOR").as_deref() {
        Some("1" | "always" | "yes") => true,
        Some("0" | "never" | "no") => false,
        _ => tty && env("NO_COLOR").is_none() && env("TERM").as_deref() != Some("dumb"),
    };
    if color {
        enable_ansi();
    }
    let width = match env("COLUMNS").and_then(|c| c.parse::<usize>().ok()) {
        Some(w) => w,
        None if tty => terminal_width().unwrap_or(80),
        None => 0,
    };
    tuar_vm::value::DISPLAY_COLOR.store(color, Ordering::Relaxed);
    tuar_vm::value::DISPLAY_WIDTH.store(width, Ordering::Relaxed);
}

#[cfg(windows)]
mod sys {
    use std::ffi::c_void;
    const STD_OUTPUT_HANDLE: u32 = -11i32 as u32;
    const ENABLE_VIRTUAL_TERMINAL_PROCESSING: u32 = 0x0004;

    #[repr(C)]
    #[derive(Default)]
    struct Coord {
        x: i16,
        y: i16,
    }
    #[repr(C)]
    #[derive(Default)]
    struct SmallRect {
        left: i16,
        top: i16,
        right: i16,
        bottom: i16,
    }
    #[repr(C)]
    #[derive(Default)]
    struct ScreenBufferInfo {
        size: Coord,
        cursor: Coord,
        attributes: u16,
        window: SmallRect,
        max_window: Coord,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetStdHandle(n: u32) -> *mut c_void;
        fn GetConsoleMode(h: *mut c_void, mode: *mut u32) -> i32;
        fn SetConsoleMode(h: *mut c_void, mode: u32) -> i32;
        fn GetConsoleScreenBufferInfo(h: *mut c_void, info: *mut ScreenBufferInfo) -> i32;
    }

    /// Classic consoles (conhost) interpret escape codes only when asked to.
    pub fn enable_ansi() {
        unsafe {
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            let mut mode = 0;
            if GetConsoleMode(h, &mut mode) != 0 {
                SetConsoleMode(h, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
            }
        }
    }

    pub fn terminal_width() -> Option<usize> {
        unsafe {
            let mut info = ScreenBufferInfo::default();
            let h = GetStdHandle(STD_OUTPUT_HANDLE);
            if GetConsoleScreenBufferInfo(h, &mut info) == 0 {
                return None;
            }
            let w = info.window.right as i32 - info.window.left as i32 + 1;
            (w > 0).then_some(w as usize)
        }
    }
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod sys {
    #[repr(C)]
    #[derive(Default)]
    struct Winsize {
        rows: u16,
        cols: u16,
        xpixel: u16,
        ypixel: u16,
    }
    #[cfg(target_os = "linux")]
    const TIOCGWINSZ: std::ffi::c_ulong = 0x5413;
    #[cfg(target_os = "macos")]
    const TIOCGWINSZ: std::ffi::c_ulong = 0x4008_7468;

    unsafe extern "C" {
        fn ioctl(fd: i32, request: std::ffi::c_ulong, ...) -> i32;
    }

    pub fn enable_ansi() {}

    pub fn terminal_width() -> Option<usize> {
        let mut ws = Winsize::default();
        let ok = unsafe { ioctl(1, TIOCGWINSZ, &mut ws as *mut Winsize) } == 0;
        (ok && ws.cols > 0).then_some(ws.cols as usize)
    }
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
mod sys {
    pub fn enable_ansi() {}
    pub fn terminal_width() -> Option<usize> {
        None
    }
}

use sys::{enable_ansi, terminal_width};
