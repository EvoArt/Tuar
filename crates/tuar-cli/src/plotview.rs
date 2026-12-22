//! Preview an SVG in the desktop browser from the terminal.
use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};
use tuar_vm::{Interp, interp::Ctrl};

pub fn display(it: &mut Interp, svg: &str) -> Result<(), Ctrl> {
    let path = save(svg).map_err(|error| it.err(format!("Cannot save plot preview: {error}")))?;
    it.write_out(&format!("Plot preview: {}\n", path.display()));
    it.flush_out();
    if let Err(error) = open(&path) {
        it.write_out(&format!("Could not open the plot preview: {error}\n"));
    }
    Ok(())
}

fn save(svg: &str) -> io::Result<PathBuf> {
    static NEXT_PLOT: AtomicU64 = AtomicU64::new(0);
    let time = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let pid = std::process::id();
    let number = NEXT_PLOT.fetch_add(1, Ordering::Relaxed);
    let path = std::path::absolute(std::env::temp_dir())?
        .join(format!("tuar-plot-{pid}-{time}-{number}.html"));
    // Keep the preview available after the REPL exits so it can still be opened or reloaded.
    let mut file = File::create_new(&path)?;
    let result = write!(
        file,
        r#"<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; img-src data:; font-src data:">
<title>Tuar plot</title>
<style>svg {{ max-width: 100%; height: auto; }}</style>
</head>
<body>{svg}</body>
</html>
"#
    );
    if let Err(error) = result {
        drop(file);
        let _ = std::fs::remove_file(&path);
        return Err(error);
    }
    Ok(path)
}

#[cfg(windows)]
fn open(path: &Path) -> io::Result<()> {
    use std::ffi::c_void;
    use std::os::windows::ffi::OsStrExt;
    use std::ptr::{null, null_mut};

    #[link(name = "shell32")]
    unsafe extern "system" {
        fn ShellExecuteW(
            parent: *mut c_void,
            operation: *const u16,
            file: *const u16,
            parameters: *const u16,
            directory: *const u16,
            show: i32,
        ) -> *mut c_void;
    }
    #[link(name = "ole32")]
    unsafe extern "system" {
        fn CoInitializeEx(reserved: *mut c_void, model: u32) -> i32;
        fn CoUninitialize();
    }

    const COINIT_APARTMENTTHREADED: u32 = 2;
    const COINIT_DISABLE_OLE1DDE: u32 = 4;
    const SW_SHOWNORMAL: i32 = 1;
    let filename: Vec<u16> = path.as_os_str().encode_wide().chain([0]).collect();
    let result = unsafe {
        let initialized = CoInitializeEx(
            null_mut(),
            COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE,
        );
        let result = ShellExecuteW(
            null_mut(),
            null(),
            filename.as_ptr(),
            null(),
            null(),
            SW_SHOWNORMAL,
        ) as isize;
        if initialized >= 0 {
            CoUninitialize();
        }
        result
    };
    if result <= 32 {
        return Err(io::Error::other(format!("Windows shell error {result}")));
    }
    Ok(())
}

#[cfg(any(target_os = "linux", target_os = "macos"))]
fn open(path: &Path) -> io::Result<()> {
    use std::process::{Command, Stdio};

    #[cfg(target_os = "linux")]
    let opener = "xdg-open";
    #[cfg(target_os = "macos")]
    let opener = "open";

    let mut child = Command::new(opener)
        .arg(path)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    // The opener can stay alive as long as the browser does.
    std::thread::spawn(move || {
        let _ = child.wait();
    });
    Ok(())
}

#[cfg(not(any(windows, target_os = "linux", target_os = "macos")))]
fn open(_: &Path) -> io::Result<()> {
    Err(io::Error::new(
        io::ErrorKind::Unsupported,
        "no desktop opener on this platform",
    ))
}
