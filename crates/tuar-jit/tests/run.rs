//! The interpreter is the oracle: every program in tests/run must print the same with the JIT
//! forced on, and errors raised in compiled code must match T0's message and stack trace.
use tuar_vm::Interp;
use tuar_vm::tier::JitMode;

fn run(src: &str, mode: JitMode) -> String {
    run_with(src, mode, mode != JitMode::Off)
}

/// `jit`: install the JIT even with `mode` off (derivative code always compiles).
fn run_with(src: &str, mode: JitMode, jit: bool) -> String {
    let src = src.to_string();
    std::thread::Builder::new()
        .stack_size(256 << 20)
        .spawn(move || {
            let mut it = Interp::new();
            it.capture = true;
            it.jit_mode = mode;
            if jit {
                it.jit = Some(Box::new(tuar_jit::Jit::new()));
            }
            let r = it.run_source(&src);
            let mut out = String::from_utf8_lossy(&it.out).to_string();
            if let Err(e) = r {
                out.push_str(&format!("\n<Tuar ERROR> {}", it.format_error(&e)));
            }
            out
        })
        .unwrap()
        .join()
        .unwrap()
}

fn check_dir(dir: &str, mode: JitMode) {
    check_dir_with(dir, mode, mode != JitMode::Off)
}

fn check_dir_with(dir: &str, mode: JitMode, jit: bool) {
    let mut names: Vec<_> = std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "tuar")).collect();
    names.sort();
    // a few programs at a time: each has its own interpreter and thread
    let next = std::sync::atomic::AtomicUsize::new(0);
    let failed = std::sync::Mutex::new(Vec::new());
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get()).div_ceil(3).min(6);
    std::thread::scope(|sc| {
        for _ in 0..workers {
            sc.spawn(|| {
                while let Some(path) = names.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    let src = std::fs::read_to_string(path).unwrap();
                    let expected = std::fs::read_to_string(path.with_extension("out")).unwrap_or_default().replace("\r\n", "\n");
                    let got = run_with(&src, mode, jit).replace("\r\n", "\n");
                    if got != expected {
                        let name = path.file_name().unwrap().to_string_lossy().to_string();
                        eprintln!("=== {name} ({mode:?}): output differs");
                        for (i, (a, b)) in expected.lines().zip(got.lines()).enumerate() {
                            if a != b {
                                eprintln!("  line {}:\n    expected: {a}\n    got:      {b}", i + 1);
                            }
                        }
                        failed.lock().unwrap().push(name);
                    }
                }
            });
        }
    });
    let failed = failed.into_inner().unwrap();
    assert!(failed.is_empty(), "programs differing with JIT {mode:?}: {failed:?}");
}

const RUN: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run");
const TUAR_ONLY: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run/tuar_only");

const AD: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../tests/run/ad");

/// Automatic differentiation (derivative code is compiled whatever the JIT mode).
#[test]
fn ad_programs() {
    check_dir_with(AD, JitMode::Off, true);
    check_dir_with(AD, JitMode::Auto, true);
    check_dir_with(AD, JitMode::Always, true);
}

#[test]
fn programs_jit_always() {
    check_dir(RUN, JitMode::Always);
    check_dir(TUAR_ONLY, JitMode::Always);
}

#[test]
fn programs_jit_auto() {
    check_dir(RUN, JitMode::Auto);
    check_dir(TUAR_ONLY, JitMode::Auto);
}

/// Uncaught errors from compiled code: same message and stack trace as the interpreter.
#[test]
fn errors_match_interpreter() {
    let cases = [
        "g(v, i) = v[i]\nf(v, n) = g(v, n) + 1.0\nf([1.0, 2.0], 3)",
        "function f(A)\n    s = 0.0\n    for i in 1:3\n        s += A[i, 2]\n    end\n    s\nend\nf([1.0 2.0; 3.0 4.0])",
        "h(x) = sqrt(x)\nk(x) = h(x - 10.0)\nk(2.0)",
        "f(x) = log(x)\nf(-1.0)",
        "f(a, b) = a % b\nf(1, 0)",
        "f(a, b) = a ÷ b\nf(1, 0)",
        "f(a, b) = a ^ b\nf(2, -1)",
        "f(a, b) = a ^ b\nf(-2.0, 0.5)",
        "function f(v, n)\n    s = 0.0\n    for i in 1:2:n\n        s += v[i]\n    end\n    s\nend\nf([1.0, 2.0], 9)",
        "function f(a, s, b)\n    t = 0\n    for i in a:s:b\n        t += i\n    end\n    t\nend\nf(1, 0, 3)",
        "f(v) = size(v, 0)\nf([1, 2])",
        "f(n) = n == 0 ? 0 : 1 + f(n - 1)\nf(10_000_000)",
        "function f(v)\n    v[length(v) + 1] = 1\n    v\nend\nf([1, 2])",
        // arrays owned by compiled code when the error happens
        "function f(k)\n    t = zeros(3)\n    u = [i * 1.0 for i in 1:k]\n    t[k] + u[1]\nend\nf(5)",
        "function g!(v, k)\n    v[k] = 1.0\n    v\nend\nfunction h!(v, k)\n    w = zeros(2)\n    g!(w, 1)\n    g!(v, k)\n    v\nend\nh!(zeros(2), 7)",
        "function g!(v, k)\n    v[k] = 1.0\n    v\nend\nfunction h(k)\n    w = zeros(2)\n    g!(w, k)\n    w[1]\nend\nh(3)",
        // errors inside builtins called from compiled code, and in Tuar code they call back
        "f(v) = maximum(v) + 1.0\nf(Float64[])",
        "g(x) = sqrt(x)\nf(v) = sum(g.(v))\nf([1.0, -1.0])",
        "g(x) = sqrt(x)\nf(v) = sum(g, v)\nf([1.0, -1.0])",
        "function f(v, n)\n    w = zeros(2)\n    for i in 1:n\n        push!(v, i)\n    end\n    v[n + 2] + w[1]\nend\nf([0.5], 3)",
        // fused broadcasts and reductions (fuse.rs): errors inside the loop, shapes left to the
        // runtime
        "f(v) = sum(sqrt.(v) .* 2.0)\nf([4.0, -1.0])",
        "f(v) = log.(v .- 1.0) .+ 1.0\nf([2.0, 0.5])",
        "g(x) = sqrt(x)\nf(v) = sum(g.(v) .+ 1.0)\nf([1.0, -1.0])",
        "function f(v)\n    w = zeros(3)\n    u = exp.(v) .* 2.0\n    w[1] + sum(sqrt.(u .- 3.0))\nend\nf([0.0, 1.0])",
        "f(a, b) = sum(a .* b)\nf([1.0, 2.0], [1.0, 2.0, 3.0])",
        "f(a, b) = a .+ b .* 2.0\nf([1.0, 2.0], [1.0, 2.0, 3.0])",
        "f(a, b) = a + b * 2.0\nf([1.0, 2.0], [1.0, 2.0, 3.0])",
        "f(a, b) = dot(a, b)\nf([1.0, 2.0], [1.0])",
        "f(A, B) = A .* B .+ 1.0\nf([1.0 2.0; 3.0 4.0], [1.0 2.0 3.0; 4.0 5.0 6.0])",
        "f(k, m) = k .^ m .+ 1\nf([2, 3], [1, -1])",
        "f(x) = x .^ 0.5 .+ 1.0\nf([4.0, -1.0])",
    ];
    for src in cases {
        // recursion depth limits differ between the tiers (frames vs native stack)
        let norm = |s: String| s.split(" (repeats ").next().unwrap().to_string();
        let t0 = norm(run(src, JitMode::Off));
        let t1 = norm(run(src, JitMode::Always));
        assert_eq!(t0, t1, "T0 and JIT disagree on:\n{src}");
        assert!(t0.contains("<Tuar ERROR>"), "expected an error from:\n{src}");
    }
}

/// Every type of the standard library can be the first thing a program uses.
#[test]
fn types_load_first() {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let types = tuar_vm::interp::STDLIB_TYPES;
    std::thread::scope(|sc| {
        for _ in 0..4 {
            sc.spawn(|| {
                while let Some(t) = types.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed)) {
                    assert_eq!(run(&format!("{t}; println(1)"), JitMode::Auto), "1\n", "{t}");
                }
            });
        }
    });
}
