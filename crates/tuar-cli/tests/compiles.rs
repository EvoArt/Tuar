//! Programs whose speed depends on compile-time specialisation (docs/comptime.md): the functions
//! named must be compiled, not left to the interpreter. Output is checked by tests/run; a fallback
//! to T0 prints the same and is only seen as a slowdown, so it is checked here.
use std::process::Command;

/// Run `src` with the JIT on every call; the functions in `stays` may stay in T0, no other may.
fn check(src: &str, stays: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_tuar")).args(["-e", src]).env("TUAR_JIT", "always").env("TUAR_JIT_LOG", "1").output().unwrap();
    let log = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{log}");
    for line in log.lines().filter(|l| l.contains("stays in T0")) {
        let name = line.split("stays in T0: ").nth(1).and_then(|s| s.split('(').next()).unwrap_or("");
        assert!(stays.contains(&name), "{name} should compile:\n{log}");
    }
}

/// A loop whose state starts known: calls on it are evaluated while inferring, until the fuel runs
/// out (once, inference never converged: the cluster bench rwmh, 33 times slower).
#[test]
fn known_start_of_a_loop() {
    check("next(s) = (s * 48271) % 2147483647\nfunction chain(n)\n s = 12345\n acc = 0.0\n for i in 1:n\n s = next(s)\n acc += s / 2147483647\n end\n acc\nend\nprintln(chain(5000))", &[]);
}

#[test]
fn function_arguments_and_const_tables() {
    check(
        "integ(f, n) = (s = 0.0; for i in 1:n; s += f(i / n); end; s / n)\ng(x) = x * x\nconst T = [0.1, 0.2, 0.3]\nfunction look(n)\n s = 0.0\n for i in 1:n\n s += T[i % 3 + 1]\n end\n s\nend\nprintln(integ(g, 100), integ(x -> 2x, 100), look(100))",
        &[],
    );
}

#[test]
fn val_parameters() {
    check("function p(x, ::Val{N}) where N\n s = 0.0\n for v in x\n s += v * N\n end\n s\nend\nk(::Val{:a}) = 1\nk(::Val{N}) where N = N\nprintln(p([1.0, 2.0], Val(3)), k(Val(:a)), k(Val(5)))", &[]);
}

#[test]
fn unrolled_tuples() {
    check(
        "f1(x) = (t = ntuple(i -> x * i, Val(3)); t[1] + t[3])\nf2(x) = (t = map(v -> v + x, (1.0, 2.0)); t[2])\nfunction f3(x)\n s = 0.0\n for v in (x, 2x, 3x)\n s += v\n end\n s\nend\nprintln(f1(1.5), f2(1.5), f3(1.5))",
        &[],
    );
}
