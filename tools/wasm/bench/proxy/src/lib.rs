//! See Cargo.toml. Integers are i64 and wrap, array accesses are bounds-checked, as in Tuar.
use std::hint::black_box;
use tuar_vm::jmath::log;

#[unsafe(no_mangle)]
pub extern "C" fn k_scalar_loop(n: i32) -> f64 {
    let mut s = 0.0;
    for i in 1..=(n as i64) {
        let x = i as f64 * 1.0e-6;
        s += x.sqrt() * x.sin() - x * x / (1.0 + x);
    }
    s
}

fn logdens(x: f64, y: f64) -> f64 {
    let rho = 0.8;
    -(x * x - 2.0 * rho * x * y + y * y) / (2.0 * (1.0 - rho * rho))
}

#[unsafe(no_mangle)]
pub extern "C" fn k_rwmh(n: i32) -> f64 {
    let next = |s: i64| s.wrapping_mul(48271) % 2147483647;
    let uni = |s: i64| s as f64 / 2147483647.0;
    let (mut s, mut x, mut y, mut acc, mut sx) = (12345i64, 0.0, 0.0, 0i64, 0.0);
    let mut lp = logdens(x, y);
    for _ in 0..n {
        s = next(s);
        let px = x + 0.8 * (2.0 * uni(s) - 1.0);
        s = next(s);
        let py = y + 0.8 * (2.0 * uni(s) - 1.0);
        let lq = logdens(px, py);
        s = next(s);
        if log(uni(s)) < lq - lp {
            (x, y, lp) = (px, py, lq);
            acc += 1;
        }
        sx += x;
    }
    sx / n as f64 + acc as f64
}

#[unsafe(no_mangle)]
pub extern "C" fn k_array_loop(n: i32, reps: i32) -> f64 {
    let n = n as usize;
    let x: Vec<f64> = (1..=n).map(|i| i as f64 / n as f64).collect();
    let mut y = vec![0.0; n];
    let mut s = 0.0;
    for r in 1..=reps {
        let a = r as f64 * 0.5;
        for i in 0..black_box(x.len()) {
            y[i] = a * x[i] + 1.0;
        }
        let mut t = 0.0;
        for i in 0..black_box(x.len()) {
            t += x[i] * y[i];
        }
        s += t;
    }
    s
}

#[inline(never)]
fn fib(n: i64) -> i64 {
    if n < 2 { n } else { fib(n - 1).wrapping_add(fib(n - 2)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn k_fib(n: i32) -> f64 {
    fib(black_box(n as i64)) as f64
}
