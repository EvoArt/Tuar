//! `j`: the J command-line interface.
//!
//!   j file.j            run a file
//!   j -e 'code'         run code
//!   j --profile file.j  run, then print a function-level profile to stderr
//!   j                   REPL
//!   j parse file.j      print the parsed S-expression (Julia-comparable)
//!   j parse-check cases.jl expected.txt [--summary]
use j_syntax::conformance;
use j_vm::{Interp, Value};
use std::io::{BufRead, Write};

mod banner;
mod install;
mod sigint;
mod term;

const STACK: usize = 1 << 30;

#[global_allocator]
static ALLOC: j_vm::alloc::Counting = j_vm::alloc::Counting;

/// The precompiled standard library (built by build.rs; empty with `J_NO_AOT=1`).
static STDLIB_OBJ: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/stdlib.o"));
static STDLIB_MANIFEST: &str = include_str!(concat!(env!("OUT_DIR"), "/stdlib.manifest"));

fn main() {
    if let Some(code) = install::refresh() {
        std::process::exit(code);
    }
    j_jit::aot::install_image(STDLIB_OBJ, STDLIB_MANIFEST);
    let args: Vec<String> = std::env::args().skip(1).collect();
    // run on a thread with a large stack: the tree-walking interpreter recurses deeply
    let child = std::thread::Builder::new().stack_size(STACK).spawn(move || real_main(args)).expect("spawn interpreter thread");
    let code = child.join().unwrap_or(1);
    std::process::exit(code);
}

fn real_main(mut args: Vec<String>) -> i32 {
    term::init();
    let profile = args.first().is_some_and(|a| a == "--profile");
    if profile {
        args.remove(0);
    }
    let run = |src: &str, file: &str, show_last: bool| run(src, file, show_last, profile);
    match args.first().map(|s| s.as_str()) {
        None => repl(),
        Some("-v") | Some("--version") => {
            println!("j version {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("-h") | Some("--help") => {
            println!("usage: j [--profile] [file.j | -e code] | j parse file | j parse-check cases expected [--summary]");
            println!("environment: J_JIT=off|auto|always, J_JIT_LOG=1|ir, J_COLOR=1|0 (NO_COLOR is honoured)");
            0
        }
        Some("-e") => {
            let Some(code) = args.get(1) else {
                eprintln!("j: -e needs an argument");
                return 2;
            };
            run(code, "none", true)
        }
        Some("parse") => {
            let Some(path) = args.get(1) else {
                eprintln!("j: parse needs a file");
                return 2;
            };
            let src = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("j: cannot read {path}: {e}");
                    return 1;
                }
            };
            match j_syntax::parse_toplevel(&src) {
                Ok(e) => {
                    println!("{}", j_syntax::sexpr::sexpr(&e));
                    0
                }
                Err(e) => {
                    eprintln!("{e}");
                    1
                }
            }
        }
        Some("parse-check") => parse_check(&args[1..]),
        Some(path) => {
            let src = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("ERROR: could not open file {path}: {e}");
                    return 1;
                }
            };
            run(&src, path, false)
        }
    }
}

fn run(src: &str, file: &str, show_last: bool, profile: bool) -> i32 {
    let mut it = Interp::new();
    j_jit::install(&mut it);
    it.file = file.to_string();
    if profile {
        it.prof = Some(Box::default());
    }
    let r = it.run_source(src);
    let code = match r {
        Ok(v) => {
            if show_last && !matches!(v, Value::Nothing) && !src.trim_end().ends_with(';') {
                if let Ok(s) = j_vm::builtins::display_string(&mut it, &v) {
                    it.write_out(&s);
                    it.write_out("\n");
                }
            }
            0
        }
        Err(e) => {
            it.flush_out();
            eprintln!("{}", it.format_error(&e));
            1
        }
    };
    it.flush_out();
    if let Some(p) = it.prof.take() {
        let passes = it.jit.as_ref().map(|j| j.pass_times()).unwrap_or_default();
        eprint!("{}", p.report(&passes));
    }
    code
}

fn repl() -> i32 {
    let mut it = Interp::new();
    j_jit::install(&mut it);
    it.file = "REPL".into();
    j_vm::value::DISPLAY_LIMIT.store(true, std::sync::atomic::Ordering::Relaxed);
    banner::print();
    let prompt = banner::prompt();
    sigint::install(&prompt);
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("{prompt}");
        let _ = std::io::stdout().flush();
        let mut buf = String::new();
        sigint::reading();
        sigint::take_discard();
        loop {
            // a Windows console or mintty passes Ctrl-D / Ctrl-Z on its own line as a character
            let Some(Ok(line)) = lines.next().filter(|l| !matches!(l, Ok(l) if l.trim() == "\u{4}" || l.trim() == "\u{1a}")) else {
                println!();
                return 0;
            };
            if sigint::take_discard() {
                // Ctrl-C at the prompt: what was typed before it is dropped
                buf.clear();
            }
            buf.push_str(&line);
            buf.push('\n');
            match j_syntax::parse_toplevel(&buf) {
                Err(e) if e.incomplete => {
                    print!("   ");
                    let _ = std::io::stdout().flush();
                    continue;
                }
                _ => break,
            }
        }
        if buf.trim().is_empty() {
            continue;
        }
        sigint::running();
        match it.run_source(&buf) {
            Ok(v) => {
                if !matches!(v, Value::Nothing) && !buf.trim_end().ends_with(';') {
                    match j_vm::builtins::display_string(&mut it, &v) {
                        Ok(s) => {
                            it.write_out(&s);
                            it.write_out("\n");
                        }
                        Err(_) => it.write_out("<error displaying value>\n"),
                    }
                }
                it.flush_out();
            }
            Err(e) => {
                it.flush_out();
                eprintln!("{}", it.format_error(&e));
            }
        }
        println!();
    }
}

fn parse_check(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("usage: j parse-check cases.jl expected.txt [--summary]");
        return 2;
    }
    let summary = args.iter().any(|a| a == "--summary");
    let cases = conformance::read_cases(&std::fs::read_to_string(&args[0]).unwrap_or_default());
    let expected = conformance::read_expected(&std::fs::read_to_string(&args[1]).unwrap_or_default());
    let r = conformance::check(&cases, &expected, &Default::default());
    if summary {
        // group failures by what Julia had at the first point of difference
        let mut groups: std::collections::BTreeMap<String, (usize, String)> = Default::default();
        for f in &r.failures {
            let key = if f.got == "ERROR" {
                let msg = j_syntax::parse_toplevel(&f.src).err().map(|e| e.msg).unwrap_or_default();
                format!("J parse error: {}", msg.chars().take(70).collect::<String>())
            } else {
                let k = first_diff(&f.expected, &f.got);
                let ctx: String = f.expected[k..].chars().take(40).collect();
                format!("differs at: {ctx}")
            };
            let e = groups.entry(key).or_insert((0, String::new()));
            e.0 += 1;
            if e.1.is_empty() {
                e.1 = f.src.lines().next().unwrap_or("").chars().take(90).collect();
            }
        }
        if let Some(pat) = args.iter().position(|a| a == "--examples").and_then(|i| args.get(i + 1)) {
            let mut ex: Vec<&conformance::Failure> = r
                .failures
                .iter()
                .filter(|f| {
                    let msg = j_syntax::parse_toplevel(&f.src).err().map(|e| e.msg).unwrap_or_default();
                    msg.contains(pat.as_str()) || f.expected.contains(pat.as_str())
                })
                .collect();
            ex.sort_by_key(|f| f.src.len());
            for f in ex.iter().take(6) {
                let err = j_syntax::parse_toplevel(&f.src).err().map(|e| format!("line {}: {}", e.line, e.msg)).unwrap_or_default();
                println!("--- {} [{err}]\n{}\n", f.name, f.src.chars().take(600).collect::<String>());
            }
            return 1;
        }
        let mut v: Vec<_> = groups.into_iter().collect();
        v.sort_by(|a, b| b.1 .0.cmp(&a.1 .0));
        for (k, (n, ex)) in v.iter().take(40) {
            println!("{n:6}  {k}\n        e.g. {ex}");
        }
    } else {
        for f in &r.failures {
            println!("--- {}\n{}\n  julia: {}\n  j:     {}", f.name, f.src, f.expected, f.got);
        }
    }
    let pct = if r.total > 0 { 100.0 * r.passed as f64 / r.total as f64 } else { 0.0 };
    println!("{}/{} statements parse identically to Julia ({pct:.1}%)", r.passed, r.total);
    if r.failures.is_empty() { 0 } else { 1 }
}

fn trunc(s: &str) -> String {
    if s.chars().count() > 200 {
        format!("{}…", s.chars().take(200).collect::<String>())
    } else {
        s.to_string()
    }
}

fn first_diff(a: &str, b: &str) -> usize {
    let mut k = 0;
    for ((i, x), y) in a.char_indices().zip(b.chars()) {
        if x != y {
            return i;
        }
        k = i + x.len_utf8();
    }
    // back up to the start of the token
    a[..k].rfind([' ', '(']).map(|p| p + 1).unwrap_or(k)
}
