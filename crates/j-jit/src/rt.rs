//! Runtime helpers called from native code (C ABI). Each mirrors the T0 interpreter exactly,
//! including error messages, so both tiers behave identically.
use j_syntax::fmt::fmt_float;
use j_vm::builtins::MATH1;
use j_vm::interp::pow_int;
use j_vm::tier::JitCtx;
use j_vm::value::{Array, Value};

fn ctx<'a>(c: *mut JitCtx) -> &'a mut JitCtx {
    // SAFETY: native code passes the context pointer it received from `Interp::call_native`.
    unsafe { &mut *c }
}

pub extern "C" fn jit_trace(c: *mut JitCtx, site: u64) {
    ctx(c).trace(site as u32);
}

pub extern "C" fn jit_raise_stack(c: *mut JitCtx, site: u64) {
    ctx(c).raise(site as u32, "StackOverflowError: recursion too deep".into());
}

pub extern "C" fn jit_raise_div(c: *mut JitCtx, site: u64) {
    ctx(c).raise(site as u32, "DivideError: integer division error".into());
}

pub extern "C" fn jit_raise_step0(c: *mut JitCtx, site: u64) {
    ctx(c).raise(site as u32, "ArgumentError: step cannot be zero".into());
}

pub extern "C" fn jit_raise_dim(c: *mut JitCtx, site: u64) {
    ctx(c).raise(site as u32, "ArgumentError: dimension out of range".into());
}

pub extern "C" fn jit_raise_domain(c: *mut JitCtx, site: u64, f: i64, x: f64) {
    let name = MATH1[f as usize].0;
    ctx(c).raise(site as u32, format!("DomainError with {}:\n{name} was called with an argument outside its real domain.", fmt_float(x)));
}

/// Out-of-bounds `a[i]` / `a[i, j]` (`n` indices).
pub extern "C" fn jit_raise_bounds(c: *mut JitCtx, site: u64, a: *const Array, n: i64, i: i64, j: i64) {
    // SAFETY: `a` is the array's `Rc` pointer, kept alive by the interpreter during the call.
    let arr = unsafe { &*a };
    let idx: Vec<Value> = if n == 1 { vec![Value::Int(i)] } else { vec![Value::Int(i), Value::Int(j)] };
    ctx(c).raise(site as u32, j_vm::index::bounds_err(arr, &idx));
}

pub extern "C" fn jit_powi(c: *mut JitCtx, site: u64, a: i64, b: i64) -> i64 {
    if b < 0 {
        if a == 1 {
            return 1;
        }
        if a == -1 {
            return if b % 2 == 0 { 1 } else { -1 };
        }
        ctx(c).raise(site as u32, format!("DomainError with {b}:\nCannot raise an integer x to a negative power {b}.\nConvert input to float."));
        return 0;
    }
    a.wrapping_pow(b as u32)
}

pub extern "C" fn jit_powf(c: *mut JitCtx, site: u64, a: f64, b: f64) -> f64 {
    if a < 0.0 && b.fract() != 0.0 && b.is_finite() {
        ctx(c).raise(site as u32, format!("DomainError with {}:\nExponentiation yielding a complex result requires a complex argument.", fmt_float(a)));
        return 0.0;
    }
    if b.fract() == 0.0 && b.abs() < 1024.0 { pow_int(a, b as i64) } else { a.powf(b) }
}

pub extern "C" fn jit_pow_fi(x: f64, n: i64) -> f64 {
    pow_int(x, n)
}

pub extern "C" fn jit_fmod(a: f64, b: f64) -> f64 {
    a % b
}

pub extern "C" fn jit_rem(c: *mut JitCtx, site: u64, a: i64, b: i64) -> i64 {
    if b == 0 {
        jit_raise_div(c, site);
        return 0;
    }
    a.wrapping_rem(b)
}

pub extern "C" fn jit_div(c: *mut JitCtx, site: u64, a: i64, b: i64) -> i64 {
    if b == 0 {
        jit_raise_div(c, site);
        return 0;
    }
    a.wrapping_div(b)
}

pub extern "C" fn jit_math1(f: i64, x: f64) -> f64 {
    (MATH1[f as usize].1)(x)
}

/// (symbol, address, params, returns) of every helper; `f` = F64, `i` = I64.
pub fn helpers() -> Vec<(&'static str, *const u8, &'static str, &'static str)> {
    vec![
        ("jit_trace", jit_trace as *const u8, "ii", ""),
        ("jit_raise_stack", jit_raise_stack as *const u8, "ii", ""),
        ("jit_raise_div", jit_raise_div as *const u8, "ii", ""),
        ("jit_raise_step0", jit_raise_step0 as *const u8, "ii", ""),
        ("jit_raise_dim", jit_raise_dim as *const u8, "ii", ""),
        ("jit_raise_domain", jit_raise_domain as *const u8, "iiif", ""),
        ("jit_raise_bounds", jit_raise_bounds as *const u8, "iiiiii", ""),
        ("jit_powi", jit_powi as *const u8, "iiii", "i"),
        ("jit_powf", jit_powf as *const u8, "iiff", "f"),
        ("jit_pow_fi", jit_pow_fi as *const u8, "fi", "f"),
        ("jit_fmod", jit_fmod as *const u8, "ff", "f"),
        ("jit_rem", jit_rem as *const u8, "iiii", "i"),
        ("jit_div", jit_div as *const u8, "iiii", "i"),
        ("jit_math1", jit_math1 as *const u8, "if", "f"),
    ]
}
