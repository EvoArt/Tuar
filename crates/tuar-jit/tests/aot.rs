//! Ahead-of-time C (`cgen`, `tuar build`): each file in tests/aot is compiled to C with its
//! `@ccallable` exports, every `# call: f(args...)` line is run through the compiled library (a
//! generated `main.c`, built with the system C compiler) and through the interpreter/JIT, and
//! the printed results (or error messages) must be identical.
//!
//! Needs a C compiler (`$CC`, else `cc`); skipped with a notice when there is none.
use tuar_jit::cgen::{self, Lib, c_float, c_str};
use tuar_vm::Interp;
use tuar_vm::tier::Kind;
use tuar_vm::value::{ArrData, Value};
use std::fmt::Write;
use std::path::{Path, PathBuf};
use std::process::Command;

fn cc() -> Option<String> {
    let cc = std::env::var("CC").unwrap_or_else(|_| "cc".into());
    Command::new(&cc).arg("--version").output().ok().filter(|o| o.status.success()).map(|_| cc)
}

/// C statements setting `dst` (of kind `k`) to the value `v`.
fn c_value(k: Kind, v: &Value, dst: &str, out: &mut String, n: &mut usize) {
    *n += 1;
    let id = *n;
    match (k, v) {
        (Kind::Float, Value::Float(x)) => {
            let _ = writeln!(out, "    {dst} = {};", c_float(*x));
        }
        (Kind::Float, Value::Int(i)) => {
            let _ = writeln!(out, "    {dst} = {i}.0;");
        }
        (Kind::Int, Value::Int(i)) => {
            let _ = writeln!(out, "    {dst} = INT64_C({i});");
        }
        (Kind::Bool, Value::Bool(b)) => {
            let _ = writeln!(out, "    {dst} = {};", *b as u8);
        }
        (Kind::VecF | Kind::MatF, Value::Arr(a)) => {
            let ArrData::F64(d) = &a.data else { panic!("expected Float64 array") };
            let items: Vec<String> = d.iter().map(|x| c_float(*x)).collect();
            let _ = writeln!(out, "    static double d{id}[] = {{{}}};", if items.is_empty() { "0".into() } else { items.join(", ") });
            let (d1, d2, nd) = if a.dims.len() == 2 { (a.dims[0], a.dims[1], 2) } else { (a.dims[0], 1, 1) };
            // borrowed, like an R vector
            let _ = writeln!(out, "    {dst} = jrt_view_f(d{id}, {d1}, {d2}, {nd});");
        }
        (Kind::VecI, Value::Arr(a)) => {
            let ArrData::I64(d) = &a.data else { panic!("expected Int64 array") };
            let _ = writeln!(out, "    {dst} = jrt_new_i({});", d.len());
            for (i, x) in d.iter().enumerate() {
                let _ = writeln!(out, "    JRT_I({dst})[{i}] = INT64_C({x});");
            }
        }
        (Kind::VecB, Value::Arr(a)) => {
            let ArrData::Bool(d) = &a.data else { panic!("expected Bool array") };
            let _ = writeln!(out, "    {dst} = jrt_new_b({});", d.len());
            for (i, x) in d.iter().enumerate() {
                let _ = writeln!(out, "    JRT_B({dst})[{i}] = {};", *x as u8);
            }
        }
        (Kind::Struct(def), Value::Struct(s)) => {
            let layout = tuar_vm::tier::struct_layout(def).unwrap();
            for (i, (fk, fv)) in layout.iter().zip(&s.fields).enumerate() {
                c_value(*fk, fv, &format!("{dst}.f{i}"), out, n);
            }
        }
        (Kind::Tuple(tid), Value::Tuple(t)) => {
            let elts = tuar_vm::tier::tuple_elts(tid);
            for (i, (ek, ev)) in elts.iter().zip(t.iter()).enumerate() {
                c_value(*ek, ev, &format!("{dst}.e{i}"), out, n);
            }
        }
        (k, v) => panic!("cannot pass {v:?} as {}", k.name()),
    }
}

/// C statements printing `e` (of kind `k`) as Julia's `print` does.
fn c_print(lib: &Lib, k: Kind, e: &str, out: &mut String) {
    match k {
        Kind::Nothing => out.push_str("    fputs(\"nothing\", stdout);\n"),
        Kind::Float => {
            let _ = writeln!(out, "    {{ char s[40]; jrt_fmt_float(s, sizeof s, {e}); fputs(s, stdout); }}");
        }
        Kind::Int => {
            let _ = writeln!(out, "    printf(\"%lld\", (long long)({e}));");
        }
        Kind::Bool => {
            let _ = writeln!(out, "    fputs(({e}) ? \"true\" : \"false\", stdout);");
        }
        Kind::VecF | Kind::VecI | Kind::VecB => {
            let (empty, open, elt) = match k {
                Kind::VecF => ("Float64[]", "[", "{ char s[40]; jrt_fmt_float(s, sizeof s, JRT_F(a)[i]); fputs(s, stdout); }"),
                Kind::VecI => ("Int64[]", "[", "printf(\"%lld\", (long long)JRT_I(a)[i]);"),
                _ => ("Bool[]", "Bool[", "printf(\"%d\", JRT_B(a)[i]);"),
            };
            let _ = writeln!(
                out,
                "    {{ jarr *a = {e}; if (a->d1 == 0) fputs(\"{empty}\", stdout); else {{ fputs(\"{open}\", stdout); for (int64_t i = 0; i < a->d1; i++) {{ if (i) fputs(\", \", stdout); {elt} }} fputs(\"]\", stdout); }} }}"
            );
        }
        Kind::MatF => {
            let _ = writeln!(
                out,
                "    {{ jarr *a = {e}; fputs(\"[\", stdout); for (int64_t i = 0; i < a->d1; i++) {{ if (i) fputs(\"; \", stdout); for (int64_t j = 0; j < a->d2; j++) {{ char s[40]; if (j) fputs(\" \", stdout); jrt_fmt_float(s, sizeof s, JRT_F(a)[i + j * a->d1]); fputs(s, stdout); }} }} fputs(\"]\", stdout); }}"
            );
        }
        Kind::Struct(def) => {
            let (name, _) = &lib.struct_fields[&def];
            let _ = writeln!(out, "    fputs({}, stdout); fputs(\"(\", stdout);", c_str(name));
            for (i, fk) in tuar_vm::tier::struct_layout(def).unwrap().iter().enumerate() {
                if i > 0 {
                    out.push_str("    fputs(\", \", stdout);\n");
                }
                c_print(lib, *fk, &format!("{e}.f{i}"), out);
            }
            out.push_str("    fputs(\")\", stdout);\n");
        }
        Kind::Tuple(id) => {
            let elts = tuar_vm::tier::tuple_elts(id);
            out.push_str("    fputs(\"(\", stdout);\n");
            for (i, ek) in elts.iter().enumerate() {
                if i > 0 {
                    out.push_str("    fputs(\", \", stdout);\n");
                }
                c_print(lib, *ek, &format!("{e}.e{i}"), out);
            }
            out.push_str(if elts.len() == 1 { "    fputs(\",)\", stdout);\n" } else { "    fputs(\")\", stdout);\n" });
        }
        // (fixed-size arrays, named tuples, integer matrices and structs with other fields are not exported: `aot::kind_ser`)
        Kind::Func(_) | Kind::Const(_) | Kind::Closure(_) | Kind::SArr(_) | Kind::NTuple(_) | Kind::MatI | Kind::Arr3F | Kind::Arr3I | Kind::VecG | Kind::MatG | Kind::IdxG | Kind::Rec(_) | Kind::MRef(_) => {}
    }
}

/// The message of a Tuar error (without "ERROR: " and the stack trace).
fn j_message(formatted: &str) -> String {
    let s = formatted.strip_prefix("ERROR: ").unwrap_or(formatted);
    s.split("\nStacktrace:").next().unwrap_or(s).trim_end().to_string()
}

fn check_file(path: &Path, cc: &str, tmp: &Path) -> Vec<String> {
    let src = std::fs::read_to_string(path).unwrap();
    let calls: Vec<String> = src.lines().filter_map(|l| l.trim().strip_prefix("# call:")).map(|c| c.trim().to_string()).collect();
    let fname = path.to_string_lossy().to_string();
    let lib = match cgen::build(&[(fname.clone(), src.clone())], "t") {
        Ok(l) => l,
        Err(es) => return vec![format!("{}: build failed:\n{}", path.display(), es.join("\n"))],
    };
    // the oracle: the interpreter with the JIT
    let mut it = Interp::new();
    it.capture = true;
    tuar_jit::install(&mut it);
    it.file = fname.clone();
    if let Err(e) = it.run_source(&src) {
        return vec![format!("{}: {}", path.display(), it.format_error(&e))];
    }
    let mut main = String::from(
        "#include \"tuar_t.h\"\n#include <stdio.h>\n#include <math.h>\n\n\
         static void pmsg(const char *m) {\n    for (; *m; m++) {\n        if (*m == '\\n') fputs(\"\\\\n\", stdout); else putchar(*m);\n    }\n}\n\n\
         int main(void) {\n    jctx c;\n    jrt_init(&c, (size_t)1 << 20);\n",
    );
    let mut expected = String::new();
    let mut n = 0usize;
    for call in &calls {
        let (fname, args) = call.split_once('(').unwrap();
        let args = args.strip_suffix(')').unwrap();
        let e = lib.exports.iter().find(|e| e.name == fname.trim()).unwrap_or_else(|| panic!("no export {fname}"));
        it.out.clear();
        let vals = match it.run_source(&format!("({args},)")) {
            Ok(Value::Tuple(t)) => t,
            other => panic!("arguments of {call}: {:?}", other.map(|_| ()).map_err(|e| e.msg)),
        };
        it.out.clear();
        match it.run_source(&format!("print({call})")) {
            Ok(_) => expected.push_str(&String::from_utf8_lossy(&it.out)),
            Err(err) => {
                // one line per call: newlines in messages escaped (the C side does the same)
                let _ = write!(expected, "ERROR: {}", j_message(&it.format_error(&err)).replace('\n', "\\n"));
            }
        }
        expected.push('\n');
        let _ = writeln!(main, "    {{");
        let mut names = Vec::new();
        for (i, ((_, k), v)) in e.params.iter().zip(vals.iter()).enumerate() {
            let t = match *k {
                Kind::Float => "double".to_string(),
                Kind::Int => "int64_t".into(),
                Kind::Bool | Kind::Nothing => "uint8_t".into(),
                k if k.is_array() => "jarr *".into(),
                Kind::Struct(d) => format!("js{d}"),
                Kind::Tuple(d) => format!("jt{d}"),
                _ => unreachable!(),
            };
            let _ = writeln!(main, "    {t} a{i};");
            c_value(*k, v, &format!("a{i}"), &mut main, &mut n);
            names.push(format!("a{i}"));
        }
        let rt = match e.ret {
            Kind::Float => "double".to_string(),
            Kind::Int => "int64_t".into(),
            Kind::Bool | Kind::Nothing => "uint8_t".into(),
            k if k.is_array() => "jarr *".into(),
            Kind::Struct(d) => format!("js{d}"),
            Kind::Tuple(d) => format!("jt{d}"),
            _ => unreachable!(),
        };
        let _ = writeln!(main, "    {rt} r;");
        let _ = writeln!(main, "    if (tuar_t_{}(&c{}{}, &r)) {{ fputs(\"ERROR: \", stdout); pmsg(c.msg); fputs(\"\\n\", stdout); }} else {{", e.cname, if names.is_empty() { "" } else { ", " }, names.join(", "));
        c_print(&lib, e.ret, "r", &mut main);
        main.push_str("    fputs(\"\\n\", stdout);\n");
        for p in ref_paths(e.ret) {
            let _ = writeln!(main, "    jrt_release(r{p});");
        }
        main.push_str("    }\n");
        for (i, (_, k)) in e.params.iter().enumerate() {
            if k.is_array() {
                let _ = writeln!(main, "    jrt_release(a{i});");
            }
        }
        main.push_str("    }\n");
    }
    main.push_str("    return 0;\n}\n");
    let dir = tmp.join(path.file_stem().unwrap());
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    for (p, text) in cgen::files(&lib, None) {
        std::fs::write(dir.join(p), text).unwrap();
    }
    std::fs::write(dir.join("main.c"), &main).unwrap();
    let mut errs = Vec::new();
    // twice: as built for this CPU, and with the software fma (CPUs without FMA)
    for (exe, extra) in [("t.exe", None), ("t_soft.exe", Some("-DJRT_FORCE_SOFT_FMA"))] {
        let exe = dir.join(exe);
        let out = Command::new(cc)
            .current_dir(&dir)
            .args(["-O2", "-std=gnu99", "-Wall", "-pedantic", "-Werror=implicit-function-declaration"])
            .args(extra)
            .arg("-o")
            .arg(&exe)
            .args(["jrt.c", "tuar_t.c", "main.c", "-lm"])
            .output()
            .expect("run the C compiler");
        let warn = String::from_utf8_lossy(&out.stderr).to_string();
        if !out.status.success() {
            return vec![format!("{}: C compile failed ({}):
{warn}", path.display(), dir.display())];
        }
        if !warn.trim().is_empty() {
            errs.push(format!("{}: C compiler warnings:
{warn}", path.display()));
        }
        let run = Command::new(&exe).output().expect("run the compiled test");
        let got = String::from_utf8_lossy(&run.stdout).to_string();
        let what = extra.unwrap_or("");
        for (i, (g, x)) in got.lines().zip(expected.lines()).enumerate() {
            if g != x {
                errs.push(format!("{} {what}: `{}`
  compiled: {g}
  Tuar:        {x}", path.display(), calls[i]));
            }
        }
        if got.lines().count() != expected.lines().count() {
            errs.push(format!("{} {what}: compiled program printed {} lines, Tuar {} (status {:?}):
{got}", path.display(), got.lines().count(), expected.lines().count(), run.status));
        }
    }
    errs
}

fn ref_paths(k: Kind) -> Vec<String> {
    match k {
        Kind::Tuple(id) => tuar_vm::tier::tuple_elts(id).iter().enumerate().flat_map(|(i, e)| ref_paths(*e).into_iter().map(move |p| format!(".e{i}{p}"))).collect(),
        k if k.is_array() => vec![String::new()],
        _ => vec![],
    }
}

/// What cannot be compiled ahead of time is a build error at the Tuar line, with the reason.
#[test]
fn aot_rejects_what_needs_the_interpreter() {
    let src = "struct Box2
    x::Vector{Float64}
end
               Base.@ccallable function bad1(x::Vector{Float64})::Float64
    println(x)
    sum(x)
end
               Base.@ccallable bad2(x::Float64)::Int = x
               Base.@ccallable function bad3(v::Vector{Float64})::Float64
    d = Dict(1 => 2.0)
    d[1]
end
               Base.@ccallable bad4(s::String)::Int = length(s)
               Base.@ccallable bad5(x)::Float64 = x
               Base.@ccallable bad6(x::Float64) = x
               Base.@ccallable bad7(x::Float64)::Float64 = loggamma(x)
";
    let errs = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || match cgen::build(&[("bad.tuar".into(), src.into())], "t") {
            Ok(_) => vec![],
            Err(e) => e,
        })
        .unwrap()
        .join()
        .unwrap();
    let all = errs.join("
");
    for want in [
        "bad.tuar:5: in `bad1`: `println`: compiled libraries cannot print",
        "`bad2` cannot be compiled ahead of time: Float64 where Int64 is required",
        "`bad3` cannot be compiled ahead of time",
        "argument `s` has type String",
        "every argument of an exported function needs a type",
        "`bad6` needs a declared return type",
        "`loggamma` is not available in compiled libraries yet",
    ] {
        assert!(all.contains(want), "missing {want:?} in:
{all}");
    }
}

#[test]
fn aot_programs_match_the_interpreter() {
    let Some(cc) = cc() else {
        eprintln!("aot: no C compiler (set CC); skipped");
        return;
    };
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/aot");
    let tmp = std::env::temp_dir().join(format!("j-aot-test-{}", std::process::id()));
    let mut files: Vec<PathBuf> = std::fs::read_dir(&root).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "tuar")).collect();
    files.sort();
    let errs: Vec<String> = std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || files.iter().flat_map(|f| check_file(f, &cc, &tmp)).collect())
        .unwrap()
        .join()
        .unwrap();
    assert!(errs.is_empty(), "{}", errs.join("\n\n"));
}
