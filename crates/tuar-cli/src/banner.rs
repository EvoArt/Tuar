//! The REPL's start-up banner and prompt.
//!
//! On a terminal: a logo beside the version, how long ago this binary was built (so an installed
//! copy can be seen to be current) and a hint or two, in the xterm-256 palette of the rich
//! statistical display (`stdlib/display.tuar`). Redirected output gets one plain line.
use std::fmt::Write;
use std::io::IsTerminal;
use std::sync::atomic::Ordering;
use std::time::SystemTime;
use tuar_vm::value::{DISPLAY_COLOR, DISPLAY_WIDTH};

// The top edge of the ribbon, measured in half-rows from the top of the banner.
const WAVE_TOP: [usize; 19] = [5, 4, 3, 3, 3, 4, 4, 5, 5, 5, 4, 3, 2, 1, 0, 0, 0, 1, 2];
const WAVE_BANDS: [u8; 3] = [75, 231, 27]; // light blue, white, saturated blue
const INDENT: &str = "  ";
const LOGO_GAP: &str = "   ";
const ACCENT: u8 = 75;
const MUTED: u8 = 245;
const TAGLINE: &str = "Generalised statistical programming";

#[cfg(windows)]
const QUIT: &str = "exit() to quit";
#[cfg(not(windows))]
const QUIT: &str = "exit() or Ctrl-D to quit";

pub fn print() {
    let version = env!("CARGO_PKG_VERSION");
    if !std::io::stdout().is_terminal() {
        println!("Tuar {version} ({TAGLINE}). {QUIT}.");
        return;
    }
    let color = DISPLAY_COLOR.load(Ordering::Relaxed);
    let sty = |s: &str, c: u8, bold: bool| {
        if color && !s.is_empty() {
            format!("{}\x1b[38;5;{c}m{s}\x1b[0m", if bold { "\x1b[1m" } else { "" })
        } else {
            s.to_string()
        }
    };
    let title = format!("Tuar {version}");
    let built = built_ago()
        .map(|ago| format!("  built {ago}"))
        .unwrap_or_default();
    let hint = format!("{QUIT} · a trailing ; hides the result");
    let text = [
        format!("{}{}", sty(&title, ACCENT, true), sty(&built, MUTED, false)),
        sty(TAGLINE, MUTED, false),
        String::new(),
        sty(&hint, MUTED, false),
    ];
    let text_width = (title.chars().count() + built.chars().count())
        .max(TAGLINE.chars().count())
        .max(hint.chars().count());
    let width = DISPLAY_WIDTH.load(Ordering::Relaxed);
    let with_logo = width == 0
        || width >= INDENT.len() + WAVE_TOP.len() + LOGO_GAP.len() + text_width;

    println!();
    for (row, line) in text.iter().enumerate() {
        if with_logo {
            println!("{INDENT}{}{LOGO_GAP}{line}", wave_row(row, color));
        } else if !line.is_empty() {
            println!("{INDENT}{line}");
        }
    }
    println!();
}

fn wave_row(row: usize, color: bool) -> String {
    let mut line = String::new();
    for top in WAVE_TOP {
        let band = |half_row: usize| {
            half_row
                .checked_sub(top)
                .and_then(|offset| WAVE_BANDS.get(offset))
                .copied()
        };
        // A top half-block uses the foreground for its upper pixel and the
        // background for its lower pixel. With colour off, draw both as a full block.
        let upper = band(2 * row);
        let lower = band(2 * row + 1);
        match (upper, lower) {
            (Some(upper), Some(lower)) if color => {
                write!(line, "\x1b[38;5;{upper};48;5;{lower}m▀\x1b[0m").unwrap();
            }
            (Some(_), Some(_)) => line.push('█'),
            (Some(shade), None) | (None, Some(shade)) => {
                let glyph = if upper.is_some() { '▀' } else { '▄' };
                if color {
                    write!(line, "\x1b[38;5;{shade}m{glyph}\x1b[0m").unwrap();
                } else {
                    line.push(glyph);
                }
            }
            (None, None) => line.push(' '),
        }
    }
    line
}

pub fn prompt() -> String {
    if std::io::stdout().is_terminal() && DISPLAY_COLOR.load(Ordering::Relaxed) {
        format!("\x1b[1m\x1b[38;5;{ACCENT}mtuar>\x1b[0m ")
    } else {
        "tuar> ".to_string()
    }
}

/// How long ago this executable was written, e.g. "5 minutes ago" or "on 2026-11-02".
fn built_ago() -> Option<String> {
    let t = std::fs::metadata(std::env::current_exe().ok()?).ok()?.modified().ok()?;
    let secs = SystemTime::now().duration_since(t).map(|d| d.as_secs()).unwrap_or(0);
    let ago = |n: u64, unit: &str| format!("{n} {unit}{} ago", if n == 1 { "" } else { "s" });
    Some(match secs {
        0..60 => "just now".to_string(),
        60..3600 => ago(secs / 60, "minute"),
        3600..86400 => ago(secs / 3600, "hour"),
        86400..2_592_000 => ago(secs / 86400, "day"),
        _ => {
            let days = t.duration_since(SystemTime::UNIX_EPOCH).ok()?.as_secs() / 86400;
            let (y, m, d) = civil_from_days(days as i64);
            format!("on {y}-{m:02}-{d:02}")
        }
    })
}

/// Days since 1970-01-01 to a proleptic Gregorian (year, month, day): H. Hinnant's algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (yoe + era * 400 + i64::from(m <= 2), m, d)
}

#[cfg(test)]
mod tests {
    #[test]
    fn civil_dates() {
        assert_eq!(super::civil_from_days(0), (1970, 1, 1));
        assert_eq!(super::civil_from_days(20_419), (2025, 11, 27));
        assert_eq!(super::civil_from_days(-1), (1969, 12, 31));
        assert_eq!(super::civil_from_days(11_016), (2000, 2, 29));
    }
}
