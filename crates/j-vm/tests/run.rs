//! Every program in tests/run/*.j must print exactly what Julia prints
//! (expected output recorded by tools/run/gen_expected.jl).
use j_vm::Interp;

fn run_capture(src: &str) -> String {
    let mut it = Interp::new();
    it.capture = true;
    let r = it.run_source(src);
    let mut out = String::from_utf8_lossy(&it.out).to_string();
    if let Err(e) = r {
        out.push_str(&format!("\n<J ERROR> {}", it.format_error(&e)));
    }
    out
}

#[test]
fn programs_match_julia() {
    check_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run"));
}

/// J-only semantics; expected output is hand-checked.
#[test]
fn j_only_programs() {
    check_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run/j_only"));
}

fn check_dir(dir: &str) {
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "j")).collect();
    names.sort();
    let mut failed = Vec::new();
    // the interpreter recurses deeply; run on a big stack
    for path in names {
        let src = std::fs::read_to_string(&path).unwrap();
        let expected = std::fs::read_to_string(path.with_extension("out")).unwrap_or_default();
        let got = std::thread::Builder::new().stack_size(256 << 20).spawn(move || run_capture(&src)).unwrap().join().unwrap();
        if got.replace("\r\n", "\n") != expected.replace("\r\n", "\n") {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            eprintln!("=== {name}: output differs from Julia");
            for (i, (a, b)) in expected.lines().zip(got.lines()).enumerate() {
                if a != b {
                    eprintln!("  line {}:\n    julia: {a}\n    j:     {b}", i + 1);
                }
            }
            let (ne, ng) = (expected.lines().count(), got.lines().count());
            if ne != ng {
                eprintln!("  julia printed {ne} lines, j printed {ng}");
                for l in got.lines().skip(ne.min(ng)).take(10) {
                    eprintln!("    j extra: {l}");
                }
                for l in expected.lines().skip(ne.min(ng)).take(10) {
                    eprintln!("    julia extra: {l}");
                }
            }
            failed.push(name);
        }
    }
    assert!(failed.is_empty(), "programs differing from Julia: {failed:?}");
}
