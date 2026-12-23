//! Every program in tests/run/*.tuar must print exactly what Julia prints
//! (expected output recorded by tools/run/gen_expected.jl).
use tuar_vm::Interp;

fn run_capture(src: &str) -> String {
    let mut it = Interp::new();
    it.capture = true;
    let r = it.run_source(src);
    let mut out = String::from_utf8_lossy(&it.out).to_string();
    if let Err(e) = r {
        out.push_str(&format!("\n<Tuar ERROR> {}", it.format_error(&e)));
    }
    out
}

#[test]
fn programs_match_julia() {
    check_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run"));
}

/// Tuar-only semantics; expected output is hand-checked.
#[test]
fn tuar_only_programs() {
    check_dir(concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run/tuar_only"));
}

#[test]
fn data_loading_errors_include_input_context() {
    let cases: &[(&str, &[&str])] = &[
        (r#"read("data-loading-diagnostic-missing.txt", String)"#, &["read could not read", "data-loading-diagnostic-missing.txt", "Relative paths are resolved from"]),
        (r#"readlines(".")"#, &["readlines could not read", "The path is a directory"]),
        (r#"CSV.read(IOBuffer("x\n1\n"))"#, &["CSV.read(source, DataFrame)"]),
        (r#"CSV.File(IOBuffer("x;y\n1;2\n"); delimiter = ';')"#, &["CSV.File", "unknown keyword `delimiter`", "`delim`"]),
        (r#"CSV.File(IOBuffer("x,y\n1,2\n"); header = 2)"#, &["CSV.File", "header = true", "header = false"]),
        (r#"CSV.File(IOBuffer("x,y\n1,\"two\nthree"))"#, &["unterminated quoted field", "record 2", "IOBuffer"]),
        (r#"CSV.read(IOBuffer("1;2\n3;4;5\n"), DataFrame; delim = ';', header = false)"#, &["record 2", "3 fields", "Expected 2 from the first record", "delim = ';'"]),
    ];
    for (source, message) in cases {
        let out = run_capture(source);
        assert!(out.contains("<Tuar ERROR>"), "{source}\n{out}");
        for fragment in *message {
            assert!(out.contains(fragment), "expected {fragment:?} in {source}\n{out}");
        }
    }
}

#[test]
fn model_errors_include_input_context() {
    let cases: &[(&str, &[&str])] = &[
        (r#"lm(@formula(y ~ dose), DataFrame(y = [1, 2], Dose = [3, 4]))"#, &["lm: formula column", "dose", "Available columns", "Dose"]),
        (r#"lm(@formula(y ~ x), DataFrame(y = [nothing], x = [2]))"#, &["lm: no complete rows remain", "y", "x"]),
        (r#"lm(ones(3, 2), [1, 2])"#, &["3 rows", "2 values", "one response per row"]),
        (r#"lm(ones(3, 2), [1, 2, 3]; dropcollinear = false)"#, &["rank 1", "2 columns", "dropcollinear = true"]),
        (r#"lm(@formula(y ~ x), DataFrame(y = [1, 2], x = [3, 4]); weights = [1])"#, &["`weights` has 1 values for 2 data rows", "before filtering"]),
        (r#"glm(@formula(y ~ x), DataFrame(y = [nothing, 2, -3], x = [1, 2, 3]), Poisson())"#, &["glm: Poisson", "response y", "non-negative integer count", "Row 3 has -3"]),
        (r#"glm(ones(2, 1), [0, 0.5], Bernoulli())"#, &["glm: Bernoulli", "0 or 1", "Row 2 has 0.5"]),
        (r#"glm(@formula(y ~ x), DataFrame(y = [1, 2], x = [3, 4]), Poisson(); offset = [0])"#, &["`offset` has 1 values for 2 data rows"]),
        (r#"glm(@formula(y ~ x), DataFrame(y = [1, 2], x = [3, 4]), Poisson)"#, &["Pass a distribution instance such as Poisson()"]),
        (r#"brm(y ~ x, "data.csv")"#, &["data must be a DataFrame or a named tuple", "CSV.read(path, DataFrame)"]),
        (r#"brm(y ~ x, (y = [1, 2], x = [3, 4]); iter = 10, warmup = 8, thin = 3)"#, &["leaves no draws", "2 post-warmup iterations"]),
        (r#"brm(y ~ x, (y = ["no", "yes"], x = [3, 4]); family = bernoulli())"#, &["response y must be numeric or Bool", "Row 1 has", "no"]),
        (r#"brm(y | trials(n) ~ x, (y = [1, 3], x = [3, 4], n = [2, 2]); family = binomialfamily())"#, &["binomial response y", "Row 2 has 3.0 successes in 2.0 trials"]),
        (r#"prior("normal(z, 1)")"#, &["normal(z, 1)", "argument 1 must be a finite number"]),
        (r#"prior("lkj()"; class = :cor)"#, &["lkj expects 1 numeric arguments, got 0"]),
        (r#"brm(y ~ x, (y = [1, 2], x = [3, 4]); prior = prior("normal(0, 1)"; coef = "typo"))"#, &["no prior target matches", "typo", "Targets for this class", "x"]),
    ];
    let mut errors = Vec::new();
    for (source, message) in cases {
        let out = run_capture(source);
        for fragment in std::iter::once(&"<Tuar ERROR>").chain(*message) {
            if !out.contains(fragment) {
                errors.push(format!("expected {fragment:?} in {source}\n{out}"));
            }
        }
    }
    assert!(errors.is_empty(), "{}", errors.join("\n"));
}

/// `x[i] = v` rebinds `x` (arrays are values), so inside a closure it is an error when `x` is
/// captured (as `x = v` is), and inside a function a global needs `global x`; never a fresh local.
#[test]
fn indexed_assignment_targets() {
    let in_closure = run_capture("function f()\n g = zeros(3)\n h = (k, c) -> (g[k] = c)\n h(2, 5.0)\n g\nend\nf()\n");
    assert!(in_closure.contains("cannot assign into `g[...]` inside a closure"), "{in_closure}");
    let dot = run_capture("function f()\n g = zeros(3)\n h = () -> (g[1:2] .= 1.0)\n h()\nend\nf()\n");
    assert!(dot.contains("cannot assign into `g[...]` inside a closure"), "{dot}");
    // a name that is no local writes the global, as in Julia
    let global = run_capture("g = zeros(3)\nfunction f(k)\n g[k] = 1.0\nend\nf(2)\nprintln(g)\n");
    assert_eq!(global, "[0.0, 1.0, 0.0]\n");
    let undefined = run_capture("f() = push!(nothere, 1)\nf()\n");
    assert!(undefined.contains("UndefVarError: `nothere` not defined"), "{undefined}");
    let dot_all = run_capture("function f()\n g = zeros(3)\n h = () -> (g .= 1.0)\n h()\nend\nf()\n");
    assert!(dot_all.contains("inside a closure"), "{dot_all}");
    let declared = run_capture("g = zeros(3)\nfunction f(k)\n global g\n g[k] = 1.0\nend\nf(2)\nprintln(g)\n");
    assert_eq!(declared, "[0.0, 1.0, 0.0]\n");
    let local = run_capture("function f()\n h = k -> (v = zeros(2); v[k] = 1.0; v)\n h(2)\nend\nprintln(f())\nfor i in 1:2\n w = zeros(2)\n w[i] = i\n println(w)\nend\n");
    assert_eq!(local, "[0.0, 1.0]\n[1.0, 0.0]\n[0.0, 2.0]\n");
}

/// A closure's own variables are its locals even when an enclosing function has the same names:
/// destructured parameters, and assignments in a short-form local function.
#[test]
fn closure_locals() {
    let s = run_capture("function f()\n from = 1\n ys = map([(1, 2)]) do (from, to)\n from + to\n end\n (from, ys)\nend\nprintln(f())\n");
    assert_eq!(s, "(1, [3])\n");
    let s = run_capture("function f(v)\n idx(s) = (k = findfirst(==(s), v); k === nothing && error(\"no\"); k)\n idx(3)\nend\nprintln(f([1, 2, 3]))\n");
    assert_eq!(s, "3\n");
    // a name the enclosing function assigns only inside a loop body is local to that loop, so a
    // closure defined outside the loop has its own (Julia's scoping)
    let s = run_capture("function f(xs)\n w(x) = (a = 2x; a)\n s = 0\n for x in xs\n a = w(x)\n s += a\n end\n s\nend\nprintln(f([1, 2]))\n");
    assert_eq!(s, "6\n");
    let s = run_capture("function f()\n g = function (x)\n k = x + 1\n k\n end\n t = 0\n while t < 3\n k = g(t)\n t = k\n end\n t\nend\nprintln(f())\n");
    assert_eq!(s, "3\n");
    // ... but one defined inside the loop sees the loop's variable
    let s = run_capture("function f()\n for i in 1:2\n a = i\n g = () -> (a = 5)\n g()\n end\nend\nf()\n");
    assert!(s.contains("cannot assign to `a` inside a closure"), "{s}");
    // optional positional arguments of closures and local functions
    let s = run_capture("f = (a, b, r=false) -> r ? a - b : a + b\nprintln(f(5, 2), \" \", f(5, 2, true))\n");
    assert_eq!(s, "7 3\n");
    let s = run_capture("function g()\n h(x, y=10, z=y+1) = x + y + z\n (h(1), h(1, 2), h(1, 2, 3))\nend\nprintln(g())\n");
    assert_eq!(s, "(22, 6, 6)\n");
    let s = run_capture("function f()\n reverse = 3\n g = (a, reverse=false) -> reverse ? -a : a\n (g(2), g(2, true), reverse)\nend\nprintln(f())\n");
    assert_eq!(s, "(2, -2, 3)\n");
    let s = run_capture("f = (a, b=1) -> a\nf(1, 2, 3)\n");
    assert!(s.contains("MethodError"), "{s}");
    // `local x` in a closure is its own `x`
    let s = run_capture("function f()\n x = 1\n g = () -> (local x = 5; x)\n (g(), x)\nend\nprintln(f())\n");
    assert_eq!(s, "(5, 1)\n");
    // an enclosing variable is still captured by value, so assigning it stays an error
    let s = run_capture("function f()\n k = 0\n idx(s) = (k = s; k)\n idx(3)\nend\nf()\n");
    assert!(s.contains("cannot assign to `k` inside a closure"), "{s}");
}

/// Definition-time warnings about mutation the caller does not see (`warn.rs`).
#[test]
fn mutation_warnings() {
    let warnings = |src: &str| {
        let mut it = Interp::new();
        it.capture = true;
        it.run_source(src).unwrap();
        it.warnings.iter().map(|w| w.0.clone()).collect::<Vec<_>>()
    };
    let one = |src: &str, part: &str| {
        let w = warnings(src);
        assert!(w.len() == 1 && w[0].contains(part), "{src}: {w:?}");
    };
    one("function fill_it(a)\n a[1] = 99\n nothing\nend\n", "`fill_it` changes its argument `a`");
    one("f(a) = (a .= 0; nothing)\n", "Rename it `f!`");
    one("f(a::Vector{Float64}) = (push!(a, 1.0); 3)\n", "argument `a`");
    one("g(x) = foreach(v -> v[1] = 0, x)\n", "this function changes its argument `v`");
    one("function f(x)\n y = @view x[1:2]\n y[1] = 0\n x\nend\n", "`y` is a view");
    one("f(d::Dict) = (d[1] = 2; length(d))\n", "argument `d`");
    // writes through a view passed to a `!` function
    one("function fit(y, order)\n sort!(view(order, 1:2))\n y\nend\n", "`fit` changes its argument `order`");
    one("function fit(y, order)\n sort!(@view order[1:2])\n y\nend\n", "argument `order`");
    one("function fit(y, order)\n @views reverse!(order[2:end])\n y\nend\n", "argument `order`");
    one("function g(a)\n sort!(view(a, 1:2))\n nothing\nend\n", "Rename it `g!`");
    // writes through a field of a value that is not shared, seen when they happen
    one("struct D\n agg::NamedTuple\nend\nbump(rng, d) = (d.agg.n[1] += 1; nothing)\nbump(1, D((; n = [0, 0])))\n", "`d.agg.n` in place, but `d` is an immutable `D`");
    one("f(x, nt) = (nt.v[1] = 5; nothing)\nf(1, (; v = [1, 2]))\n", "`nt` is a NamedTuple");
    one("struct S\n v::Vector{Int}\nend\ng(x, s) = (push!(s.v, x); nothing)\ng(1, S([1]))\n", "`g` changes `s.v`");
    one("struct S\n v::Vector{Int}\nend\ng(x, s) = (s.v .= x; nothing)\ng(1, S([1]))\n", "Make `S` a `mutable struct`");
    for quiet in [
        "function f(a)\n a[1] = 99\n a\nend\n",
        "function f(a)\n a[1] = 99\n return (a, 1)\nend\n",
        "function f!(a, n)\n a[1] = n\nend\n",
        // a `!` function writes back every argument it changes
        "function f!(x, y)\n y[1] = x[1]\n x\nend\n",
        "function fit!(y, order)\n sort!(view(order, 1:2))\n y\nend\n",
        "mutable struct P\n n::Int\nend\nfunction step(p)\n p.n += 1\n nothing\nend\n",
        "function f(a)\n b = copy(a)\n b[1] = 0\n b\nend\n",
        "function f(a)\n a = copy(a)\n a[1] = 0\n sum(a)\nend\n",
        "f(r) = (r[] += 1; nothing)\n",
        "struct W\n v\nend\nfunction W(n::Int, v)\n v[1] = n\n W(v)\nend\n",
        "function f(x)\n y = @view x[1:2]\n sum(y)\nend\n",
        "function fit!(order, y)\n sort!(view(order, 1:2))\n order\nend\n",
        "function f(x)\n sum(view(x, 1:2))\nend\n",
        // the operator `!` is not an in-out `f!` function
        "f(s1, s2) = s1 && !s2\n",
        "function h(x)\n y = !x\n y\nend\n",
        "update!(m, x) = (m.a = x)\nf(m) = (update!(m, 1); nothing)\n",
        // a `Ref` is shared
        "f(x, r) = (r[][1] = 9; nothing)\nf(1, Ref([1, 1]))\n",
        // shared through a mutable struct, at the root or further down
        "mutable struct M\n n::Vector{Int}\nend\nbump(r, m) = (m.n[1] += 1; nothing)\nbump(1, M([0]))\n",
        "mutable struct M\n n::Vector{Int}\nend\nstruct W\n m::M\nend\nbump(r, w) = (w.m.n[1] += 1; nothing)\nbump(1, W(M([0])))\n",
        // returned, or written back as an in-out first argument
        "struct D\n v::Vector{Int}\nend\nf(x, d) = (d.v[1] = x; d)\nf(1, D([0]))\n",
        "struct D\n v::Vector{Int}\nend\nset!(d, x) = (d.v[1] = x; nothing)\nd = D([0])\nset!(d, 1)\n",
        // a struct that is never written through
        "struct D\n v::Vector{Int}\nend\nf(x, d) = (d.v[1] = x; nothing)\n",
    ] {
        let w = warnings(quiet);
        assert!(w.is_empty(), "{quiet}: {w:?}");
    }
    // in-out writes to a captured variable are an error, unless it is shared
    let s = run_capture("function f()\n v = Int[]\n foreach(x -> push!(v, x), 1:3)\n v\nend\nf()\n");
    assert!(s.contains("cannot modify `v` inside a closure"), "{s}");
    let s = run_capture("f() = begin\n [1][1].x[1] = 2\nend\nf()\n");
    assert!(s.contains("has no field x"), "{s}");
}

/// Julia's `Test` macros (`stdlib/test.tuar`): counts, failure reports, the summary (times masked)
/// and the exception a failing top-level test set throws.
#[test]
fn test_macros() {
    let src = r#"using Test
@test 1 + 1 == 2
@testset "outer" begin
    x = [1, 2, 3]
    @test length(x) == 3
    @test sum(x) ≈ 6.0001 atol = 0.01
    @test_throws ArgumentError throw(ArgumentError("no"))
    @test_throws DomainError sqrt(-1.0)
    @test_broken 1 == 2
    @test_skip 1 == 2
    @testset "inner $i" for i in 1:2
        @test i > 0
        @test iseven(i)
    end
    @test_throws BoundsError x[1]
    @test x[2] + 1
    @test error("boom")
    v = @inferred sum(x)
    @test v == 6
    @test_nowarn v + 1
end
"#;
    let out = run_capture(src);
    // the Time column: `0.0s` -> `Ts`
    let masked: String = out
        .lines()
        .map(|l| match l.rsplit_once("  ") {
            Some((a, t)) if t.trim().ends_with('s') && t.trim().trim_end_matches('s').parse::<f64>().is_ok() => format!("{a}  Ts"),
            _ => l.to_string(),
        })
        .collect::<Vec<_>>()
        .join("\n");
    for part in [
        "inner 1: Test Failed at none:13\n  Expression: iseven(i)\n",
        "outer: Test Failed at none:15\n  Expression: x[1]\n    Expected: BoundsError\n  No exception thrown",
        "outer: Error During Test at none:16\n  Expression evaluated to non-Boolean\n  Expression: x[2] + 1\n       Value: 3",
        "outer: Error During Test at none:17\n  Test threw exception\n  Expression: error(\"boom\")\n  boom",
        "outer         |    9     2      2       2     15  Ts\n  inner 1     |    1     1                     2  Ts\n  inner 2     |    2                           2  Ts",
        "Some tests did not pass: 9 passed, 2 failed, 2 errored, 2 broken.",
    ] {
        assert!(masked.contains(part), "missing:\n{part}\n--- in ---\n{masked}");
    }
    // a passing top-level set prints one row and throws nothing; a failing `@test` outside a set throws
    let ok = run_capture("using Test\n@testset \"a\" begin\n @test true\n @testset \"b\" begin\n @test 2 > 1\n end\nend\nprintln(\"after\")\n");
    assert!(ok.contains("a             |    2      2") && ok.contains("after") && !ok.contains("  b "), "{ok}");
    let bad = run_capture("using Test\n@test 1 == 2\nprintln(\"not reached\")\n");
    assert!(bad.contains("Test Failed at none:2") && bad.contains("Evaluated: 1 == 2") && !bad.contains("not reached"), "{bad}");
}

/// Frames of an included file name that file, and `include` gives the caller its line back.
#[test]
fn included_files_in_stack_traces() {
    let dir = std::env::temp_dir().join(format!("inc_trace_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("a.jl"), "x = 1\nfunction h(v)\n    v + undefined_thing\nend\n").unwrap();
    std::fs::write(dir.join("b.jl"), "\n\nerror(\"boom\")\n").unwrap();
    std::fs::write(dir.join("c.jl"), "\nf(x = \n").unwrap();
    let run = |src: &str| {
        let mut it = Interp::new();
        it.capture = true;
        it.file = dir.join("main.tuar").display().to_string();
        let e = it.run_source(src).unwrap_err();
        it.format_error(&e).replace(&format!("{}", dir.join("").display()), "")
    };
    let f = run("include(\"a.jl\")\n\nh(1)\n");
    assert!(f.ends_with("[1] h\n   @ a.jl:3\n [2] top-level scope\n   @ main.tuar:3"), "{f}");
    let top = run("\ninclude(\"b.jl\")\n");
    assert!(top.ends_with("[1] top-level scope\n   @ b.jl:3\n [2] top-level scope\n   @ main.tuar:2"), "{top}");
    let syntax = run("include(\"c.jl\")\n");
    assert!(syntax.contains("ERROR: syntax:") && syntax.contains("@ c.jl:") && syntax.ends_with("@ main.tuar:1"), "{syntax}");
    std::fs::remove_dir_all(&dir).unwrap();
}

/// `@warn` and friends go to stderr; only their effect on the program is checked here.
#[test]
fn logging_macros_return_nothing() {
    let s = run_capture("x = 3\nprintln(@info(\"a\"))\n@warn \"b\" x y = 2\n@debug error(\"not evaluated\")\nprintln(\"ok\")\n");
    assert_eq!(s, "nothing\nok\n");
}

fn check_dir(dir: &str) {
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "tuar")).collect();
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
