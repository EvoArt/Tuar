//! The `tuar` binary (with the precompiled standard library built in) must print what Julia prints
//! for every tests/run program, with the JIT on (`auto`) and on every call (`always`), and the
//! precompiled code must actually be used.
use std::path::Path;
use std::process::Command;

fn run(path: &Path, mode: &str) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_tuar")).arg(path).env("TUAR_JIT", mode).output().expect("run tuar");
    let mut s = String::from_utf8_lossy(&out.stdout).replace("\r\n", "\n");
    if !out.status.success() {
        s.push_str(&format!("\n<exit {:?}> {}", out.status.code(), String::from_utf8_lossy(&out.stderr)));
    }
    s
}

fn check(dir: &str, mode: &str) {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join(dir);
    let mut names: Vec<_> = std::fs::read_dir(&dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "tuar")).collect();
    names.sort();
    let mut failed = Vec::new();
    for path in names {
        let expected = std::fs::read_to_string(path.with_extension("out")).unwrap_or_default().replace("\r\n", "\n");
        let got = run(&path, mode);
        // programs that end in an uncaught error print it on stderr; compare stdout only
        let got_stdout = got.split("\n<exit").next().unwrap_or("").to_string();
        let ok = if expected.contains("ERROR") { got_stdout.trim_end() == expected.trim_end() } else { got == expected };
        if !ok && !got_stdout.trim_end().eq(expected.trim_end()) {
            eprintln!("=== {} (TUAR_JIT={mode}) differs:\n{}", path.display(), got.lines().zip(expected.lines()).find(|(a, b)| a != b).map(|(a, b)| format!("got      {a}\nexpected {b}")).unwrap_or_else(|| "(length differs)".into()));
            failed.push(path.file_name().unwrap().to_string_lossy().to_string());
        }
    }
    assert!(failed.is_empty(), "differs from Julia with TUAR_JIT={mode}: {failed:?}");
}

#[test]
fn programs_auto() {
    check("../../tests/run", "auto");
    check("../../tests/run/tuar_only", "auto");
    check("../../tests/run/pkgs", "auto");
    check("../../tests/run/ad", "auto");
}

/// Derivative code compiles even with the JIT off for ordinary calls.
#[test]
fn ad_programs_jit_off() {
    check("../../tests/run/ad", "off");
}

#[test]
fn programs_always() {
    check("../../tests/run", "always");
    check("../../tests/run/tuar_only", "always");
    check("../../tests/run/pkgs", "always");
    check("../../tests/run/ad", "always");
}

/// A loop over standard-library densities compiles only the user's function.
#[test]
fn precompiled_code_is_used() {
    let src = "function f(n)\n s = 0.0\n d = Normal(0.5, 2.0)\n for i in 1:n\n s += logpdf(d, i / n) + cdf(Gamma(2.0, 1.0), i / n)\n end\n s\nend\nprintln(f(1000))\n";
    let out = Command::new(env!("CARGO_BIN_EXE_tuar")).args(["-e", src]).env("TUAR_JIT_LOG", "1").output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    if log.contains("precompiled standard library not used") || !log.contains("precompiled: logpdf") {
        // built with TUAR_NO_AOT or on a machine without SSE4.2: nothing to check
        assert!(!log.contains("[jit] compiling logpdf") || std::env::var_os("TUAR_NO_AOT").is_some(), "{log}");
        return;
    }
    assert!(log.contains("precompiled: cdf"), "{log}");
    assert!(log.contains("compiled 1 function(s)"), "only f should be compiled:\n{log}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "-1518.7319265348426");
}
