//! `j`: the J command-line interface.
//!
//!   j file.j            run a file
//!   j -e 'code'         run code
//!   j                   REPL
//!   j parse file.j      print the parsed S-expression (Julia-comparable)
//!   j parse-check cases.jl expected.txt [--summary]
use j_syntax::conformance;
use j_vm::{Interp, Value};
use std::io::{BufRead, Write};

const STACK: usize = 1 << 30;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    // run on a thread with a large stack: the tree-walking interpreter recurses deeply
    let child = std::thread::Builder::new().stack_size(STACK).spawn(move || real_main(args)).expect("spawn interpreter thread");
    let code = child.join().unwrap_or(1);
    std::process::exit(code);
}

fn real_main(args: Vec<String>) -> i32 {
    match args.first().map(|s| s.as_str()) {
        None => repl(),
        Some("-v") | Some("--version") => {
            println!("j version {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("-h") | Some("--help") => {
            println!("usage: j [file.j | -e code | parse file | parse-check cases expected [--summary]]");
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

fn run(src: &str, file: &str, show_last: bool) -> i32 {
    let mut it = Interp::new();
    it.file = file.to_string();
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
    code
}

fn repl() -> i32 {
    let mut it = Interp::new();
    it.file = "REPL".into();
    println!("J {} (Julia syntax, stats built in). Ctrl-D to exit.", env!("CARGO_PKG_VERSION"));
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();
    loop {
        print!("j> ");
        let _ = std::io::stdout().flush();
        let mut buf = String::new();
        loop {
            let Some(Ok(line)) = lines.next() else {
                println!();
                return 0;
            };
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
        // group failures by the first differing head for a quick picture
        let mut shown = 0;
        for f in &r.failures {
            if shown >= 15 {
                break;
            }
            let first: String = f.src.lines().next().unwrap_or("").chars().take(100).collect();
            println!("--- {}: {first}\n  julia: {}\n  j:     {}", f.name, trunc(&f.expected), trunc(&f.got));
            shown += 1;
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
