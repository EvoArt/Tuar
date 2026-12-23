//! `tuar`: the Tuar command-line interface.
//!
//!   tuar file.tuar            run a file
//!   tuar -e 'code'         run code
//!   tuar --profile file.tuar  run, then print a function-level profile to stderr
//!   j                   REPL
//!   tuar parse file.tuar      print the parsed S-expression (Julia-comparable)
//!   tuar parse-check cases.jl expected.txt [--summary]
//!   tuar build ...         compile exported functions to C (`tuar build --help`)
use tuar_syntax::conformance;
use tuar_vm::{Interp, Value};
use std::io::{BufRead, IsTerminal, Write};

mod banner;
mod docrun;
mod install;
mod notebook;
mod plotview;
mod sigint;
mod term;

const STACK: usize = 1 << 30;

#[global_allocator]
static ALLOC: tuar_vm::alloc::Counting = tuar_vm::alloc::Counting;


fn main() {
    tuar_vm::alloc::tune();
    if let Some(code) = install::refresh() {
        std::process::exit(code);
    }
    tuar_jit::aot::install_image(tuar_image::OBJ, tuar_image::MANIFEST);
    let args: Vec<String> = std::env::args().skip(1).collect();
    // run on a thread with a large stack: the tree-walking interpreter recurses deeply
    let child = std::thread::Builder::new().stack_size(STACK).spawn(move || real_main(args)).expect("spawn interpreter thread");
    let code = child.join().unwrap_or(1);
    std::process::exit(code);
}

fn real_main(mut args: Vec<String>) -> i32 {
    let _ = tuar_vm::pkg::MANAGER.set(tuar_pkg::command);
    let _ = tuar_vm::pkg::FETCH.set(tuar_pkg::download);
    term::init();
    let profile = args.first().is_some_and(|a| a == "--profile");
    if profile {
        args.remove(0);
    }
    let mut display = std::env::var("TUAR_DISPLAY").ok().as_deref().and_then(PlotDisplay::parse);
    if let Some(mode) = args.first().and_then(|a| a.strip_prefix("--display=")) {
        display = PlotDisplay::parse(mode);
        if display.is_none() && mode != "auto" {
            eprintln!("tuar: --display must be auto, unicode, browser, tikz, cetz, svg or text");
            return 2;
        }
        args.remove(0);
    }
    let display = display.unwrap_or_else(PlotDisplay::automatic);
    let run = |src: &str, file: &str, show_last: bool, rest: &[String]| {
        run(src, file, show_last, profile, display, rest)
    };
    match args.first().map(|s| s.as_str()) {
        None => repl(display),
        Some("-v") | Some("--version") => {
            println!("tuar version {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some("-h") | Some("--help") => {
            println!("usage: tuar [--profile] [file.tuar | -e code] | tuar build ... (compile to C; tuar build --help) | tuar parse file | tuar parse-check cases expected [--summary]");
            println!("       tuar notebook|dashboard file.tuar [--wasm tuar_wasm.wasm]");
            println!("       tuar export file.tuar ... [-o dir]   (notebooks as web pages; tuar export --help)");
            println!("       tuar add|rm|update|status|instantiate|develop ...   (packages: a name, name@version, address or folder)
       tuar latex job.tuarcode | tuar latex --sty   (LaTeX documents; see tuar.sty)");
            println!("       tuar --display=auto|unicode|browser|tikz|cetz|svg|text [-e code]   (also TUAR_DISPLAY)");
            println!("Automatic plot display uses Unicode in plain terminals, browser previews in VS Code terminals, and text with redirected I/O.");
            println!("environment: TUAR_JIT=off|auto|always, TUAR_JIT_LOG=1|ir, TUAR_COLOR=1|0 (NO_COLOR is honoured)");
            0
        }
        Some("-e") => {
            let Some(code) = args.get(1) else {
                eprintln!("tuar: -e needs an argument");
                return 2;
            };
            run(code, "none", true, &args[2..])
        }
        Some("parse") => {
            let Some(path) = args.get(1) else {
                eprintln!("tuar: parse needs a file");
                return 2;
            };
            let src = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("tuar: cannot read {path}: {e}");
                    return 1;
                }
            };
            match tuar_syntax::parse_toplevel(&src) {
                Ok(e) => {
                    println!("{}", tuar_syntax::sexpr::sexpr(&e));
                    0
                }
                Err(e) => {
                    eprintln!("{e}");
                    1
                }
            }
        }
        Some("parse-check") => parse_check(&args[1..]),
        Some("build") => build(&args[1..]),
        Some("notebook" | "dashboard") => notebook::serve(&args),
        Some("export") => notebook::export(&args[1..]),
        Some(c @ ("add" | "rm" | "remove" | "update" | "up" | "instantiate" | "status" | "st" | "develop" | "dev")) if !std::path::Path::new(c).is_file() => {
            let here = std::env::current_dir().unwrap_or_default();
            match tuar_pkg::command(c, &args[1..], &here, &mut |l| println!("{l}")) {
                Ok(()) => 0,
                Err(e) => {
                    eprintln!("ERROR: {e}");
                    1
                }
            }
        }
        Some("latex") => docrun::latex(&args[1..]),
        Some(path) => {
            let src = match std::fs::read_to_string(path) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("ERROR: could not open file {path}: {e}");
                    return 1;
                }
            };
            run(&src, path, false, &args[1..])
        }
    }
}

#[derive(Clone, Copy)]
enum PlotDisplay {
    Browser,
    Format(docrun::DisplayMode),
}

impl PlotDisplay {
    const TEXT: Self = Self::Format(docrun::DisplayMode::Text);

    fn parse(mode: &str) -> Option<Self> {
        if mode == "browser" {
            Some(Self::Browser)
        } else {
            docrun::DisplayMode::parse(mode).map(Self::Format)
        }
    }

    fn automatic() -> Self {
        if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal()
            || std::env::var("TERM").as_deref() == Ok("dumb")
        {
            Self::TEXT
        } else if std::env::var("TERM_PROGRAM").as_deref() == Ok("vscode") {
            Self::Browser
        } else {
            Self::Format(docrun::DisplayMode::Unicode)
        }
    }

    fn setup(self, it: &mut Interp) {
        use tuar_vm::docshow::{DisplayMode, PlotDisplay};
        it.plot_display = match self {
            Self::Browser => Some(PlotDisplay {
                mode: DisplayMode::Svg,
                viewer: Some(plotview::display),
            }),
            Self::Format(DisplayMode::Text) => None,
            Self::Format(mode) => Some(PlotDisplay { mode, viewer: None }),
        };
    }
}

fn show_value(it: &mut Interp, value: &Value) {
    if let Err(error) = tuar_vm::builtins::display_value(it, value) {
        it.flush_out();
        match error {
            tuar_vm::interp::Ctrl::Err(error) => eprintln!("{}", it.format_error(&error)),
            _ => eprintln!("tuar: error displaying value"),
        }
    }
}

fn run(src: &str, file: &str, show_last: bool, profile: bool, display: PlotDisplay, script_args: &[String]) -> i32 {
    let mut it = Interp::new();
    tuar_jit::install(&mut it);
    tuar_interop::install(&mut it);
    display.setup(&mut it);
    it.file = file.to_string();
    it.entry_file = file.to_string();
    let args: Vec<Value> = script_args.iter().map(|a| Value::str(a)).collect();
    let n = args.len();
    it.set_global("ARGS", Value::arr(tuar_vm::value::Array::from_values(args, vec![n])));
    if profile {
        it.prof = Some(Box::default());
    }
    let r = it.run_source(src);
    let code = match r {
        Ok(v) => {
            if show_last && !matches!(v, Value::Nothing) && !tuar_vm::docshow::ends_with_semicolon(src) {
                show_value(&mut it, &v);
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
    tuar_vm::ffi::run_finalizers(&mut it, true);
    it.flush_out();
    drop(it);
    tuar_interop::shutdown();
    code
}

fn repl(display: PlotDisplay) -> i32 {
    let stdin = std::io::stdin();
    let mut it = Interp::new();
    tuar_jit::install(&mut it);
    tuar_interop::install(&mut it);
    display.setup(&mut it);
    it.file = "REPL".into();
    tuar_vm::value::DISPLAY_LIMIT.store(true, std::sync::atomic::Ordering::Relaxed);
    banner::print();
    let prompt = banner::prompt();
    sigint::install(&prompt);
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
                tuar_vm::ffi::run_finalizers(&mut it, true);
                it.flush_out();
                drop(it);
                tuar_interop::shutdown();
                return 0;
            };
            if sigint::take_discard() {
                // Ctrl-C at the prompt: what was typed before it is dropped
                buf.clear();
            }
            buf.push_str(&line);
            buf.push('\n');
            match tuar_syntax::parse_toplevel(&buf) {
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
                if !matches!(v, Value::Nothing) && !tuar_vm::docshow::ends_with_semicolon(&buf) {
                    show_value(&mut it, &v);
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

const BUILD_HELP: &str = "usage:
  tuar build --r <package dir> [files.tuar...]   compile the package's Tuar code (default: inst/tuar/*.tuar)
                                           into src/ (C) and R/tuar_exports.R (the R functions)
  tuar build -o <dir> [--name lib] files.tuar... a standalone C library (jrt.c, tuar_<lib>.c, tuar_<lib>.h)
  tuar build --check files.tuar...               only report what cannot be compiled ahead of time

Exported functions are marked `Base.@ccallable function f(x::Float64, ...)::Float64` and need
concrete argument and return types: Float64, Int, Bool, Vector{Float64}, Vector{Int},
Vector{Bool}, Matrix{Float64}, structs of Float64/Int/Bool fields, or tuples of these.";

/// `tuar build`: Tuar code to C (tuar-jit `cgen`, docs/aot-packages.md).
fn build(args: &[String]) -> i32 {
    let mut rpkg: Option<String> = None;
    let mut out: Option<String> = None;
    let mut name: Option<String> = None;
    let mut check = false;
    let mut files: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--r" | "-o" | "--name" if i + 1 >= args.len() => {
                eprintln!("tuar build: {} needs an argument", args[i]);
                return 2;
            }
            "--r" => {
                rpkg = Some(args[i + 1].clone());
                i += 1;
            }
            "-o" => {
                out = Some(args[i + 1].clone());
                i += 1;
            }
            "--name" => {
                name = Some(args[i + 1].clone());
                i += 1;
            }
            "--check" => check = true,
            "-h" | "--help" => {
                println!("{BUILD_HELP}");
                return 0;
            }
            f => files.push(f.to_string()),
        }
        i += 1;
    }
    let pkg_name = match &rpkg {
        Some(dir) => {
            let desc = std::fs::read_to_string(std::path::Path::new(dir).join("DESCRIPTION")).unwrap_or_default();
            match desc.lines().find_map(|l| l.strip_prefix("Package:")).map(|s| s.trim().to_string()) {
                Some(p) => Some(p),
                None => {
                    eprintln!("tuar build: {dir}/DESCRIPTION has no `Package:` field");
                    return 1;
                }
            }
        }
        None => None,
    };
    if files.is_empty() {
        if let Some(dir) = &rpkg {
            let jdir = std::path::Path::new(dir).join("inst").join("tuar");
            let mut fs: Vec<String> = std::fs::read_dir(&jdir)
                .map(|d| d.filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "tuar" || x == "jl")).map(|p| p.to_string_lossy().to_string()).collect())
                .unwrap_or_default();
            fs.sort();
            files = fs;
        }
    }
    if files.is_empty() {
        eprintln!("{BUILD_HELP}");
        return 2;
    }
    if rpkg.is_none() && out.is_none() && !check {
        eprintln!("tuar build: give --r <package dir>, -o <dir> or --check");
        return 2;
    }
    let mut srcs = Vec::new();
    for f in &files {
        match std::fs::read_to_string(f) {
            Ok(s) => srcs.push((f.clone(), s)),
            Err(e) => {
                eprintln!("tuar build: cannot read {f}: {e}");
                return 1;
            }
        }
    }
    let lib_name = tuar_jit::cgen::c_ident(&name.or(pkg_name.clone()).unwrap_or_else(|| {
        std::path::Path::new(&files[0]).file_stem().map(|s| s.to_string_lossy().to_string()).unwrap_or_else(|| "lib".into())
    }));
    let lib = match tuar_jit::cgen::build(&srcs, &lib_name) {
        Ok(l) => l,
        Err(errs) => {
            for e in &errs {
                eprintln!("{e}");
            }
            eprintln!("tuar build: {} problem(s); nothing written", errs.len());
            return 1;
        }
    };
    if check {
        println!("ok: {} exported function(s) compile ahead of time", lib.exports.len());
        return 0;
    }
    let dir = rpkg.clone().or(out).unwrap();
    for (path, text) in tuar_jit::cgen::files(&lib, pkg_name.as_deref()) {
        let p = std::path::Path::new(&dir).join(&path);
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Err(e) = std::fs::write(&p, text) {
            eprintln!("tuar build: cannot write {}: {e}", p.display());
            return 1;
        }
    }
    if let (Some(dir), Some(pkg)) = (&rpkg, &pkg_name) {
        let src = std::path::Path::new(dir).join("src");
        for mk in ["Makevars", "Makevars.win"] {
            let p = src.join(mk);
            match std::fs::read_to_string(&p) {
                Ok(t) if !t.contains("BLAS_LIBS") => eprintln!("tuar build: note: add `PKG_LIBS = $(BLAS_LIBS) $(FLIBS)` to src/{mk} (Tuar's matrix products call R's BLAS)"),
                Ok(_) => {}
                Err(_) => {
                    let _ = std::fs::write(&p, "# Tuar compiled code (tuar build) calls R's BLAS for matrix products
PKG_LIBS = $(BLAS_LIBS) $(FLIBS)
");
                }
            }
        }
        let ns = std::fs::read_to_string(std::path::Path::new(dir).join("NAMESPACE")).unwrap_or_default();
        if !ns.contains("useDynLib") {
            eprintln!("tuar build: note: NAMESPACE needs (or use roxygen with R/tuar_exports.R):
{}", tuar_jit::cgen::rglue::namespace(&lib, pkg));
        }
    }
    let names: Vec<&str> = lib.exports.iter().map(|e| e.name.as_str()).collect();
    println!("tuar build: {} exported function(s) ({}) written to {dir}", lib.exports.len(), names.join(", "));
    0
}

fn parse_check(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("usage: tuar parse-check cases.jl expected.txt [--summary]");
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
                let msg = tuar_syntax::parse_toplevel(&f.src).err().map(|e| e.msg).unwrap_or_default();
                format!("Tuar parse error: {}", msg.chars().take(70).collect::<String>())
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
                    let msg = tuar_syntax::parse_toplevel(&f.src).err().map(|e| e.msg).unwrap_or_default();
                    msg.contains(pat.as_str()) || f.expected.contains(pat.as_str())
                })
                .collect();
            ex.sort_by_key(|f| f.src.len());
            for f in ex.iter().take(6) {
                let err = tuar_syntax::parse_toplevel(&f.src).err().map(|e| format!("line {}: {}", e.line, e.msg)).unwrap_or_default();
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
