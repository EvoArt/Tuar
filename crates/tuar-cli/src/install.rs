//! Keep an installed `tuar` up to date with a development build.
//!
//! `tools/install.ps1` (Windows) copies `target/release/tuar.exe` into a directory on the user's
//! `PATH` and writes `tuar.source` beside it, holding the build's path. Each launch of the installed
//! copy compares itself with that build (size and modification time); when the build differs, the
//! copy replaces itself and runs the new binary in its place. The build itself is never run from
//! `PATH`, so `cargo build` can always overwrite it, even while a Tuar session is open. (Windows
//! locks a running executable against deletion but not against renaming, which is how a running
//! copy gets replaced.)
//!
//! Without `tuar.source` next to the executable (any ordinary install), this does nothing.
use std::path::{Path, PathBuf};
use std::time::SystemTime;

/// If this is an installed copy whose build has changed, update the copy and run the new binary
/// with the same arguments; its exit code is returned. `None`: carry on with this process.
pub fn refresh() -> Option<i32> {
    let me = std::env::current_exe().ok()?;
    let src = std::fs::read_to_string(me.with_file_name("tuar.source")).ok()?;
    let src = PathBuf::from(src.trim_start_matches('\u{feff}').trim());
    let (Ok(a), Ok(b)) = (std::fs::metadata(&src), std::fs::metadata(&me)) else { return None };
    if same(&a, &b) {
        return None;
    }
    // the first launch of a new executable can take a while (virus scanners inspect it first)
    if std::io::IsTerminal::is_terminal(&std::io::stderr()) {
        eprintln!("tuar: updating to the new build...");
    }
    let target = match replace(&me, &src, a.modified().ok()) {
        Ok(()) => me,
        Err(e) => {
            eprintln!("tuar: could not update {} from {}: {e}", me.display(), src.display());
            src // run the new build directly this time
        }
    };
    ignore_ctrl_c();
    let status = std::process::Command::new(&target).args(std::env::args_os().skip(1)).status().ok()?;
    Some(status.code().unwrap_or(1))
}

/// The build and the copy match: same size and modification time.
fn same(a: &std::fs::Metadata, b: &std::fs::Metadata) -> bool {
    a.len() == b.len() && a.modified().ok() == b.modified().ok()
}

fn replace(me: &Path, src: &Path, mtime: Option<SystemTime>) -> std::io::Result<()> {
    let dir = me.parent().unwrap_or(Path::new("."));
    let name = me.file_name().unwrap_or_default().to_string_lossy().into_owned();
    // copies left by earlier updates; ones still running cannot be deleted yet and stay for next time
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name().to_string_lossy().into_owned();
            if n.starts_with(&format!("{name}.old.")) || n.starts_with(&format!("{name}.new.")) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }
    let pid = std::process::id();
    let new = dir.join(format!("{name}.new.{pid}"));
    let old = dir.join(format!("{name}.old.{pid}"));
    // another `tuar` started at the same time may have done the update already
    if same(&std::fs::metadata(me)?, &std::fs::metadata(src)?) {
        return Ok(());
    }
    std::fs::copy(src, &new)?;
    // same timestamp as the build, so the next launch sees them as equal (`fs::copy` keeps it on
    // Windows but not elsewhere)
    if let Some(t) = mtime {
        std::fs::File::options().write(true).open(&new)?.set_modified(t)?;
    }
    if let Err(e) = std::fs::rename(me, &old) {
        let _ = std::fs::remove_file(&new);
        return Err(e);
    }
    if let Err(e) = std::fs::rename(&new, me) {
        let _ = std::fs::rename(&old, me);
        let _ = std::fs::remove_file(&new);
        return Err(e);
    }
    Ok(())
}

/// While the new binary runs as a child, Ctrl-C is its business: this process only waits.
#[cfg(windows)]
fn ignore_ctrl_c() {
    unsafe extern "system" fn handler(_: u32) -> i32 {
        1
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn SetConsoleCtrlHandler(h: Option<unsafe extern "system" fn(u32) -> i32>, add: i32) -> i32;
    }
    // a handler routine, not `SetConsoleCtrlHandler(NULL, TRUE)`: that flag would be inherited
    unsafe { SetConsoleCtrlHandler(Some(handler), 1) };
}

#[cfg(not(windows))]
fn ignore_ctrl_c() {}
