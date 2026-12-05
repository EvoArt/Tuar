//! Integers beyond `Int64`: `UInt8` ... `UInt64` (`Value::UInt`) and `BigInt` (`Value::BigInt`),
//! PLAN.md decision 3 as extended on 2026-12-04. They run in the interpreter; `Int64`, `Float64`
//! and `Bool` stay the compiled fast path. Promotion follows Julia: two unsigned types give the
//! wider one; an unsigned type narrower than 64 bits with `Int64` gives `Int64`, `UInt64` with
//! `Int64` gives `UInt64`; `BigInt` with any integer gives `BigInt`; any of them with `Float64`
//! gives `Float64`, except `BigInt`, which would give a `BigFloat` (not supported: an error).
use crate::builtins::no_method;
use crate::interp::{Ctrl, Interp, R};
use crate::lower::BinOp;
use crate::value::*;
use num_bigint::{BigInt, Sign};
use num_integer::Integer as _;
use num_traits::{One, Pow, Signed as _, ToPrimitive, Zero};
use std::rc::Rc;
use tuar_syntax::fmt::fmt_float;

pub fn is_ext(v: &Value) -> bool {
    matches!(v, Value::UInt(..) | Value::BigInt(_))
}

/// A `UInt` of width `w`, cut to that width (Julia's wrap-around).
pub fn uint(x: u64, w: UW) -> Value {
    Value::UInt(x & w.maxval(), w)
}

pub fn big(b: BigInt) -> Value {
    Value::BigInt(Rc::new(b))
}

/// The exact value of an integer (`Bool`, `Int64`, `UInt*`, `BigInt`).
pub fn to_big(v: &Value) -> Option<BigInt> {
    Some(match v {
        Value::Int(i) => BigInt::from(*i),
        Value::Bool(b) => BigInt::from(*b as i64),
        Value::UInt(u, _) => BigInt::from(*u),
        Value::BigInt(b) => (**b).clone(),
        _ => return None,
    })
}

/// The exact value of a fixed-size integer.
fn to_i128(v: &Value) -> Option<i128> {
    Some(match v {
        Value::Int(i) => *i as i128,
        Value::Bool(b) => *b as i128,
        Value::UInt(u, _) => *u as i128,
        _ => return None,
    })
}

/// An integer as an `i64` when it fits (indices, counts).
pub fn to_i64(v: &Value) -> Option<i64> {
    match v {
        Value::UInt(u, _) => i64::try_from(*u).ok(),
        Value::BigInt(b) => b.to_i64(),
        _ => None,
    }
}

/// `Float64(x)`
pub fn to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::UInt(u, _) => Some(*u as f64),
        Value::BigInt(b) => Some(b.to_f64().unwrap_or(if b.is_negative() { f64::NEG_INFINITY } else { f64::INFINITY })),
        _ => None,
    }
}

/// The type a pair of numbers promotes to.
#[derive(Clone, Copy, PartialEq, Debug)]
enum P {
    Int,
    UInt(UW),
    Big,
    Float,
    /// `BigInt` with `Float64`: Julia's `BigFloat`
    BigFloat,
}

fn kind(v: &Value) -> Option<P> {
    Some(match v {
        Value::Bool(_) => return None,
        Value::Int(_) => P::Int,
        Value::UInt(_, w) => P::UInt(*w),
        Value::BigInt(_) => P::Big,
        Value::Float(_) => P::Float,
        _ => return None,
    })
}

fn is_num(v: &Value) -> bool {
    matches!(v, Value::Bool(_) | Value::Int(_) | Value::UInt(..) | Value::BigInt(_) | Value::Float(_))
}

fn promote2(a: Option<P>, b: Option<P>) -> P {
    match (a, b) {
        (None, None) => P::Int,
        (Some(p), None) | (None, Some(p)) => p,
        (Some(p), Some(q)) => match (p, q) {
            (P::BigFloat, _) | (_, P::BigFloat) | (P::Big, P::Float) | (P::Float, P::Big) => P::BigFloat,
            (P::Float, _) | (_, P::Float) => P::Float,
            (P::Big, _) | (_, P::Big) => P::Big,
            (P::UInt(v), P::UInt(w)) => P::UInt(v.max(w)),
            (P::UInt(UW::U64), P::Int) | (P::Int, P::UInt(UW::U64)) => P::UInt(UW::U64),
            _ => P::Int,
        },
    }
}

fn bigfloat_err(it: &Interp) -> Ctrl {
    it.err("BigFloat is not supported in Tuar: convert the BigInt with Float64(x) first")
}

/// `x` converted to promotion type `p` (no range checks: wraps as Julia's promotion does).
fn to_p(v: &Value, p: P) -> Value {
    match p {
        P::Int => Value::Int(match v {
            Value::Int(i) => *i,
            Value::Bool(b) => *b as i64,
            Value::UInt(u, _) => *u as i64,
            _ => 0,
        }),
        P::UInt(w) => uint(
            match v {
                Value::Int(i) => *i as u64,
                Value::Bool(b) => *b as u64,
                Value::UInt(u, _) => *u,
                _ => 0,
            },
            w,
        ),
        P::Big => big(to_big(v).unwrap_or_default()),
        P::Float | P::BigFloat => Value::Float(match v {
            Value::Float(x) => *x,
            _ => v.as_f64().or_else(|| to_f64(v)).unwrap_or(f64::NAN),
        }),
    }
}

/// The type of `p`, for promoting arrays.
fn p_type(p: P) -> Type {
    match p {
        P::Int => Type::Int64,
        P::UInt(w) => Type::UInt(w),
        P::Big => Type::BigInt,
        P::Float | P::BigFloat => Type::Float64,
    }
}

/// The promoted element type of numbers, if any of them is a `UInt` or `BigInt` (array literals).
pub fn promote_all(vals: &[Value]) -> Option<Type> {
    if !vals.iter().any(is_ext) || !vals.iter().all(is_num) {
        return None;
    }
    let p = vals.iter().fold(None, |acc, v| Some(promote2(acc, kind(v))));
    match p {
        Some(P::BigFloat) | None => None,
        Some(p) => Some(p_type(p)),
    }
}

/// `x` as an element of an array of type `t` built by [`promote_all`].
pub fn promote_to(v: &Value, t: &Type) -> Value {
    match t {
        Type::Int64 => to_p(v, P::Int),
        Type::UInt(w) => to_p(v, P::UInt(*w)),
        Type::BigInt => to_p(v, P::Big),
        Type::Float64 => to_p(v, P::Float),
        _ => v.clone(),
    }
}

fn cmp_vals(x: &Value, y: &Value) -> Option<std::cmp::Ordering> {
    if let (Some(a), Some(b)) = (to_i128(x), to_i128(y)) {
        return Some(a.cmp(&b));
    }
    if let (Some(a), Some(b)) = (to_big(x), to_big(y)) {
        return Some(a.cmp(&b));
    }
    let f = |v: &Value| v.as_f64().or_else(|| to_f64(v));
    f(x)?.partial_cmp(&f(y)?)
}

/// `isless(x, y)` when either is a `UInt` or `BigInt`.
pub fn isless(x: &Value, y: &Value) -> Option<bool> {
    if !(is_ext(x) || is_ext(y)) || !is_num(x) || !is_num(y) {
        return None;
    }
    match (x, y) {
        (_, Value::Float(g)) if g.is_nan() => return Some(true),
        (Value::Float(f), _) if f.is_nan() => return Some(false),
        _ => {}
    }
    Some(cmp_vals(x, y) == Some(std::cmp::Ordering::Less))
}

/// `x == y` between numbers, one of them a `UInt` or `BigInt`.
pub fn num_eq(x: &Value, y: &Value) -> Option<bool> {
    if !(is_ext(x) || is_ext(y)) || !is_num(x) || !is_num(y) {
        return None;
    }
    Some(cmp_vals(x, y) == Some(std::cmp::Ordering::Equal))
}

fn div_zero(it: &Interp) -> Ctrl {
    it.err("DivideError: integer division error")
}

/// `x op y`, when either is a `UInt` or `BigInt` (or `y` is a type, for `x % T`).
pub fn binop(it: &mut Interp, op: BinOp, x: &Value, y: &Value) -> Option<R> {
    if op == BinOp::Rem {
        if let Value::Type(t) = y {
            return Some(rem_type(it, x, t));
        }
    }
    if !(is_ext(x) || is_ext(y)) || !is_num(x) || !is_num(y) {
        return None;
    }
    use BinOp::*;
    Some(match op {
        Lt | Le | Gt | Ge | Eq | Ne => {
            let o = cmp_vals(x, y);
            use std::cmp::Ordering::*;
            Ok(Value::Bool(match op {
                Lt => o == Some(Less),
                Le => matches!(o, Some(Less | Equal)),
                Gt => o == Some(Greater),
                Ge => matches!(o, Some(Greater | Equal)),
                Eq => o == Some(Equal),
                _ => o != Some(Equal),
            }))
        }
        Egal => Ok(Value::Bool(crate::builtins::egal(x, y))),
        NotEgal => Ok(Value::Bool(!crate::builtins::egal(x, y))),
        Pow => pow(it, x, y),
        Rem | IntDiv if !matches!(x, Value::Float(_)) && !matches!(y, Value::Float(_)) => int2(it, if op == Rem { "rem" } else { "div" }, x, y)?,
        _ => {
            let p = promote2(kind(x), kind(y));
            arith(it, op, p, &to_p(x, p), &to_p(y, p))
        }
    })
}

fn arith(it: &mut Interp, op: BinOp, p: P, x: &Value, y: &Value) -> R {
    use BinOp::*;
    match (p, x, y) {
        (P::BigFloat, ..) => Err(bigfloat_err(it)),
        (P::Int | P::Float, ..) => {
            let fid = it.builtin_fid(op.name());
            it.binop(op, fid, x.clone(), y.clone())
        }
        (P::UInt(w), Value::UInt(a, _), Value::UInt(b, _)) => {
            let (a, b) = (*a, *b);
            Ok(match op {
                Add => uint(a.wrapping_add(b), w),
                Sub => uint(a.wrapping_sub(b), w),
                Mul => uint(a.wrapping_mul(b), w),
                Div => Value::Float(a as f64 / b as f64),
                Rem | IntDiv if b == 0 => return Err(div_zero(it)),
                Rem => uint(a % b, w),
                IntDiv => uint(a / b, w),
                _ => return Err(no_method(it, op.name(), &[x.clone(), y.clone()])),
            })
        }
        (P::Big, Value::BigInt(a), Value::BigInt(b)) => Ok(match op {
            Add => big(&**a + &**b),
            Sub => big(&**a - &**b),
            Mul => big(&**a * &**b),
            Div => return Err(bigfloat_err(it)),
            Rem | IntDiv if b.is_zero() => return Err(div_zero(it)),
            Rem => big(&**a % &**b),
            IntDiv => big(&**a / &**b),
            _ => return Err(no_method(it, op.name(), &[x.clone(), y.clone()])),
        }),
        _ => Err(no_method(it, op.name(), &[x.clone(), y.clone()])),
    }
}

/// `x ^ y`: the result has the type of `x` (Julia's `power_by_squaring`).
fn pow(it: &mut Interp, x: &Value, y: &Value) -> R {
    if matches!(x, Value::Float(_)) || matches!(y, Value::Float(_)) {
        if matches!(x, Value::BigInt(_)) || matches!(y, Value::BigInt(_)) {
            return Err(bigfloat_err(it));
        }
        let fid = it.builtin_fid("^");
        return it.binop(BinOp::Pow, fid, to_p(x, P::Float), to_p(y, P::Float));
    }
    let e = to_big(y).unwrap();
    if e.is_negative() {
        if let Value::BigInt(_) = x {
            return Err(bigfloat_err(it));
        }
        let b = to_big(x).unwrap();
        if b.is_one() {
            return Ok(x.clone());
        }
        return Err(it.err(format!("DomainError with {e}:\nCannot raise an integer x to a negative power {e}.\nConvert input to float.")));
    }
    match x {
        Value::UInt(a, w) => {
            // wrap-around power by squaring
            let (mut base, mut r) = (*a, 1u64);
            let mut n = e;
            let two = BigInt::from(2);
            while !n.is_zero() {
                if n.is_odd() {
                    r = r.wrapping_mul(base);
                }
                base = base.wrapping_mul(base);
                n /= &two;
            }
            Ok(uint(r, *w))
        }
        Value::BigInt(a) => match e.to_u32() {
            Some(n) => Ok(big(Pow::pow(&**a, n))),
            None => Err(it.err("OverflowError: exponent too large for a BigInt")),
        },
        // Int or Bool base, unsigned or big exponent
        _ => {
            let fid = it.builtin_fid("^");
            let n = e.to_i64().unwrap_or(i64::MAX);
            let b = to_p(x, P::Int);
            it.binop(BinOp::Pow, fid, b, Value::Int(n))
        }
    }
}

/// `x % T`: `x` cut to the integer type `T` (wraps).
fn rem_type(it: &mut Interp, x: &Value, t: &Type) -> R {
    let low = |v: &Value| -> Option<u64> {
        Some(match v {
            Value::Int(i) => *i as u64,
            Value::Bool(b) => *b as u64,
            Value::UInt(u, _) => *u,
            Value::BigInt(b) => {
                let m = (**b).clone() & BigInt::from(u64::MAX);
                m.to_u64().unwrap()
            }
            _ => return None,
        })
    };
    let Some(u) = low(x) else {
        return Err(no_method(it, "rem", &[x.clone(), Value::Type(Rc::new(t.clone()))]));
    };
    Ok(match t {
        Type::UInt(w) => uint(u, *w),
        Type::Int64 => Value::Int(u as i64),
        Type::BigInt => big(to_big(x).unwrap()),
        Type::Bool => Value::Bool(u & 1 == 1),
        _ => return Err(no_method(it, "rem", &[x.clone(), Value::Type(Rc::new(t.clone()))])),
    })
}

/// `&`, `|`, `xor` (promoting), `<<`, `>>`, `>>>` (the type of `x`).
pub fn bitop(it: &mut Interp, name: &str, x: &Value, y: &Value) -> Option<R> {
    if !(is_ext(x) || is_ext(y)) || !is_num(x) || !is_num(y) || matches!(x, Value::Float(_)) || matches!(y, Value::Float(_)) {
        return None;
    }
    if matches!(name, "<<" | ">>" | ">>>") {
        let n = to_big(y).unwrap();
        // a negative count shifts the other way
        let (name, n) = if n.is_negative() { (if name == "<<" { ">>" } else { "<<" }, -n) } else { (name, n) };
        let n = n.to_u64().unwrap_or(u64::MAX);
        return Some(Ok(match x {
            Value::UInt(a, w) => {
                let b = w.bits() as u64;
                match name {
                    "<<" => uint(if n >= b { 0 } else { a << n }, *w),
                    _ => uint(if n >= b { 0 } else { a >> n }, *w),
                }
            }
            Value::BigInt(a) => {
                let n = n.min(u32::MAX as u64) as usize;
                match name {
                    "<<" => big(&**a << n),
                    ">>" => big(&**a >> n),
                    _ => return Some(Err(no_method(it, ">>>", &[x.clone(), y.clone()]))),
                }
            }
            Value::Int(a) => Value::Int(match name {
                "<<" => if n >= 64 { 0 } else { a << n },
                ">>" => if n >= 64 { if *a < 0 { -1 } else { 0 } } else { a >> n },
                _ => if n >= 64 { 0 } else { ((*a as u64) >> n) as i64 },
            }),
            Value::Bool(_) => return None,
            _ => return None,
        }));
    }
    let p = promote2(kind(x), kind(y));
    let (a, b) = (to_p(x, p), to_p(y, p));
    Some(Ok(match (a, b) {
        (Value::UInt(a, w), Value::UInt(b, _)) => uint(
            match name {
                "&" => a & b,
                "|" => a | b,
                _ => a ^ b,
            },
            w,
        ),
        (Value::Int(a), Value::Int(b)) => Value::Int(match name {
            "&" => a & b,
            "|" => a | b,
            _ => a ^ b,
        }),
        (Value::BigInt(a), Value::BigInt(b)) => big(match name {
            "&" => &*a & &*b,
            "|" => &*a | &*b,
            _ => &*a ^ &*b,
        }),
        _ => return Some(Err(no_method(it, name, &[x.clone(), y.clone()]))),
    }))
}

/// One-argument functions of a `UInt` or `BigInt` (`None`: not one, or not handled here).
pub fn unary(it: &mut Interp, name: &str, x: &Value) -> Option<R> {
    let r = match (name, x) {
        ("-", Value::UInt(u, w)) => uint(u.wrapping_neg(), *w),
        ("-", Value::BigInt(b)) => big(-&**b),
        ("~", Value::UInt(u, w)) => uint(!u, *w),
        ("~", Value::BigInt(b)) => big(-&**b - 1),
        ("abs", Value::UInt(..)) => x.clone(),
        ("abs", Value::BigInt(b)) => big(b.abs()),
        ("abs2", Value::UInt(u, w)) => uint(u.wrapping_mul(*u), *w),
        ("abs2", Value::BigInt(b)) => big(&**b * &**b),
        ("sign", Value::UInt(u, w)) => uint((*u != 0) as u64, *w),
        ("sign", Value::BigInt(b)) => big(b.signum()),
        ("iseven", Value::UInt(u, _)) => Value::Bool(u % 2 == 0),
        ("iseven", Value::BigInt(b)) => Value::Bool(b.is_even()),
        ("isodd", Value::UInt(u, _)) => Value::Bool(u % 2 == 1),
        ("isodd", Value::BigInt(b)) => Value::Bool(b.is_odd()),
        ("iszero", Value::UInt(u, _)) => Value::Bool(*u == 0),
        ("iszero", Value::BigInt(b)) => Value::Bool(b.is_zero()),
        ("isone", Value::UInt(u, _)) => Value::Bool(*u == 1),
        ("isone", Value::BigInt(b)) => Value::Bool(b.is_one()),
        ("zero", Value::UInt(_, w)) => Value::UInt(0, *w),
        ("zero", Value::BigInt(_)) => big(BigInt::zero()),
        ("one", Value::UInt(_, w)) => Value::UInt(1, *w),
        ("one", Value::BigInt(_)) => big(BigInt::one()),
        ("isinteger" | "isfinite" | "isreal", _) => Value::Bool(true),
        ("isnan" | "isinf", _) => Value::Bool(false),
        // (no `BigInt` methods in Julia)
        ("leading_zeros" | "leading_ones" | "count_zeros" | "trailing_ones" | "bitstring", Value::BigInt(_)) => return Some(Err(no_method(it, name, &[x.clone()]))),
        ("count_ones", Value::UInt(u, _)) => Value::Int(u.count_ones() as i64),
        ("count_ones", Value::BigInt(b)) if !b.is_negative() => Value::Int(b.iter_u64_digits().map(|d| d.count_ones() as i64).sum()),
        ("count_zeros", Value::UInt(u, w)) => Value::Int((w.bits() - u.count_ones()) as i64),
        ("leading_zeros", Value::UInt(u, w)) => Value::Int((u.leading_zeros() - (64 - w.bits())) as i64),
        ("leading_ones", Value::UInt(u, w)) => Value::Int(((u << (64 - w.bits())) | if w.bits() == 64 { 0 } else { u64::MAX >> w.bits() }).leading_ones().min(w.bits()) as i64),
        ("trailing_zeros", Value::UInt(u, w)) => Value::Int(u.trailing_zeros().min(w.bits()) as i64),
        ("trailing_zeros", Value::BigInt(b)) => Value::Int(b.trailing_zeros().map_or(-1, |n| n as i64)),
        ("trailing_ones", Value::UInt(u, _)) => Value::Int(u.trailing_ones() as i64),
        ("bitstring", Value::UInt(u, w)) => Value::str(&format!("{u:0width$b}", width = w.bits() as usize)),
        ("isqrt", Value::UInt(u, w)) => uint(u.isqrt(), *w),
        ("isqrt", Value::BigInt(b)) if !b.is_negative() => big(b.sqrt()),
        ("float", _) => return to_f64(x).map(|f| if matches!(x, Value::BigInt(_)) { Err(bigfloat_err(it)) } else { Ok(Value::Float(f)) }),
        ("unsigned", Value::UInt(..)) => x.clone(),
        ("signed", Value::UInt(u, _)) => Value::Int(*u as i64),
        ("signed", Value::BigInt(_)) => x.clone(),
        ("widen", Value::UInt(u, w)) => match w {
            UW::U8 => Value::UInt(*u, UW::U16),
            UW::U16 => Value::UInt(*u, UW::U32),
            UW::U32 => Value::UInt(*u, UW::U64),
            UW::U64 => big(BigInt::from(*u)),
        },
        ("widen", Value::BigInt(_)) => x.clone(),
        ("factorial", Value::BigInt(b)) => match b.to_u64() {
            Some(n) => big((1..=n).fold(BigInt::one(), |acc, k| acc * k)),
            None if b.is_negative() => return Some(Err(it.err(format!("DomainError with {b}:\n`n` must not be negative.")))),
            None => return Some(Err(it.err("OverflowError: factorial argument too large"))),
        },
        ("factorial", Value::UInt(u, w)) => {
            let mut r: u64 = 1;
            for k in 1..=*u {
                match r.checked_mul(k) {
                    Some(x) if x <= w.maxval() => r = x,
                    _ => return Some(Err(it.err(format!("OverflowError: {u} is too large to look up in the table; consider using `factorial(big({u}))` instead")))),
                }
            }
            uint(r, *w)
        }
        ("ndigits", Value::UInt(u, _)) => Value::Int(u.to_string().len() as i64),
        ("ndigits", Value::BigInt(b)) => Value::Int(b.abs().to_string().len() as i64),
        ("big", _) => big(to_big(x)?),
        ("string", Value::UInt(u, _)) => Value::str(&u.to_string()),
        ("string", Value::BigInt(b)) => Value::str(&b.to_string()),
        ("hash", _) => Value::UInt(crate::dict::hash(x, 0), UW::U64),
        _ => return None,
    };
    Some(Ok(r))
}

/// Two-argument integer functions (`div`, `rem`, `mod`, `fld`, `cld`, `gcd`, `lcm`, `binomial`,
/// `powermod`'s first two) when an argument is a `UInt` or `BigInt`.
pub fn int2(it: &mut Interp, name: &str, x: &Value, y: &Value) -> Option<R> {
    if !(is_ext(x) || is_ext(y)) {
        return None;
    }
    if matches!(x, Value::Float(_)) || matches!(y, Value::Float(_)) {
        return None;
    }
    // Julia's mixed-sign rules: `div(0x07, 2)` is a `UInt64`, `mod(0x07, 2)` an `Int64`,
    // `mod(7, 0x02)` a `UInt64`
    let p = match (kind(x), kind(y), name) {
        (Some(P::UInt(_)), Some(P::Int), "div" | "rem" | "fld" | "cld") => P::UInt(UW::U64),
        (Some(P::UInt(_)), Some(P::Int), "mod") => P::Int,
        (Some(P::Int), Some(P::UInt(_)), "mod") => P::UInt(UW::U64),
        (Some(P::Int), Some(P::UInt(_)), "div" | "rem" | "fld" | "cld") => P::Int,
        (p, q, _) => promote2(p, q),
    };
    let (a, b) = (to_big(x)?, to_big(y)?);
    if matches!(name, "div" | "rem" | "mod" | "fld" | "cld") && b.is_zero() {
        return Some(Err(div_zero(it)));
    }
    if name == "binomial" {
        // the type of `n`
        let r = binomial_big(&a, &b);
        return Some(Ok(match x {
            Value::BigInt(_) => big(r),
            _ => match r.to_i64() {
                Some(_) => back(&r, kind(x).unwrap_or(P::Int)),
                None => return Some(Err(it.err(format!("OverflowError: binomial({a}, {b}) overflows")))),
            },
        }));
    }
    let r = match name {
        "div" => &a / &b,
        "rem" => &a % &b,
        "mod" => a.mod_floor(&b),
        "fld" => a.div_floor(&b),
        "cld" => a.div_ceil(&b),
        "gcd" => a.gcd(&b),
        "lcm" => a.lcm(&b),
        _ => return None,
    };
    Some(Ok(back(&r, p)))
}

/// `r` as a value of promotion type `p` (wrapping).
fn back(r: &BigInt, p: P) -> Value {
    match p {
        P::Big | P::BigFloat | P::Float => big(r.clone()),
        P::Int => Value::Int(low64(r) as i64),
        P::UInt(w) => uint(low64(r), w),
    }
}

fn low64(r: &BigInt) -> u64 {
    let m = r.clone() & BigInt::from(u64::MAX);
    m.to_u64().unwrap_or(0)
}

fn binomial_big(n: &BigInt, k: &BigInt) -> BigInt {
    if k.is_negative() {
        return BigInt::zero();
    }
    let mut k = k.clone();
    let neg = n.is_negative();
    let mut n = n.clone();
    let mut sign = BigInt::one();
    if neg {
        // binomial(-n, k) = (-1)^k binomial(n + k - 1, k)
        n = -n + &k - 1;
        if k.is_odd() {
            sign = -sign;
        }
    }
    if k > n {
        return BigInt::zero();
    }
    if &k * 2 > n {
        k = &n - &k;
    }
    let mut r = BigInt::one();
    let mut i = BigInt::one();
    while i <= k {
        r = r * (&n - &k + &i) / &i;
        i += 1;
    }
    r * sign
}

/// `powermod(x, p, m)`
pub fn powermod(it: &mut Interp, x: &Value, p: &Value, m: &Value) -> Option<R> {
    if !(is_ext(x) || is_ext(p) || is_ext(m)) {
        return None;
    }
    let (a, e, n) = (to_big(x)?, to_big(p)?, to_big(m)?);
    if n.is_zero() {
        return Some(Err(div_zero(it)));
    }
    if e.is_negative() {
        return Some(Err(it.err("DomainError: powermod with a negative exponent is not supported")));
    }
    let r = a.modpow(&e, &n.abs());
    // Julia's result has the sign of `m` (like `mod`)
    let r = r.mod_floor(&n);
    Some(Ok(back(&r, promote2(Some(promote2(kind(x), kind(p))), kind(m)))))
}

// ------------------------------------------------------------------------------ conversions

/// `show` of a `UInt`, without the type registry.
fn show_u(u: u64, w: UW) -> String {
    format!("0x{u:0width$x}", width = (w.bits() / 4) as usize)
}

/// `UIntN(x)` / `convert(UIntN, x)` (`Err`: the message; `Ok(None)`: no such conversion).
pub fn to_uint_s(w: UW, v: &Value) -> Result<Option<Value>, String> {
    let max = w.maxval();
    let name = w.name();
    Ok(Some(match v {
        Value::UInt(u, w0) if *u <= max => {
            let _ = w0;
            Value::UInt(*u, w)
        }
        Value::UInt(u, w0) => return Err(format!("InexactError: trunc({name}, {})", show_u(*u, *w0))),
        Value::Int(i) if *i >= 0 && (*i as u64) <= max => Value::UInt(*i as u64, w),
        Value::Int(i) if w == UW::U64 => return Err(format!("InexactError: convert({name}, {i})")),
        Value::Int(i) => return Err(format!("InexactError: trunc({name}, {i})")),
        Value::Bool(b) => Value::UInt(*b as u64, w),
        Value::Char(c) if (*c as u64) <= max => Value::UInt(*c as u64, w),
        Value::Char(c) => return Err(format!("InexactError: trunc({name}, {})", *c as u64)),
        Value::Float(x) if x.fract() == 0.0 && *x >= 0.0 && *x <= max as f64 && !(*x == max as f64 && w == UW::U64) => Value::UInt(*x as u64, w),
        Value::Float(x) => return Err(format!("InexactError: {name}({})", fmt_float(*x))),
        Value::BigInt(b) => match b.to_u64() {
            Some(u) if u <= max => Value::UInt(u, w),
            Some(u) => return Err(format!("InexactError: trunc({name}, 0x{u:016x})")),
            None => return Err(format!("InexactError: UInt64({b})")),
        },
        _ => return Ok(None),
    }))
}

/// `UIntN(x)` / `convert(UIntN, x)`.
pub fn to_uint(it: &mut Interp, w: UW, v: &Value) -> R {
    match to_uint_s(w, v) {
        Ok(Some(x)) => Ok(x),
        Ok(None) => Err(no_method(it, w.name(), &[v.clone()])),
        Err(m) => Err(it.err(m)),
    }
}

/// `Int64(x)` of a `UInt` or `BigInt` (`None`: another value).
pub fn to_int_s(v: &Value) -> Option<Result<i64, String>> {
    Some(match v {
        Value::UInt(u, w) => i64::try_from(*u).map_err(|_| format!("InexactError: convert(Int64, {})", show_u(*u, *w))),
        Value::BigInt(b) => b.to_i64().ok_or_else(|| format!("InexactError: Int64({b})")),
        _ => return None,
    })
}

/// `Int64(x)` of a `UInt` or `BigInt`.
pub fn to_int(it: &mut Interp, v: &Value) -> Option<R> {
    to_int_s(v).map(|r| r.map(Value::Int).map_err(|m| it.err(m)))
}

/// `BigInt(x)` (`Ok(None)`: no such conversion).
pub fn to_bigint_s(v: &Value) -> Result<Option<Value>, String> {
    match v {
        Value::Float(x) if x.fract() == 0.0 && x.is_finite() => Ok(Some(big(float_to_big(*x)))),
        Value::Float(x) => Err(format!("InexactError: BigInt({})", fmt_float(*x))),
        _ => Ok(to_big(v).map(big)),
    }
}

/// `BigInt(x)` / `big(x)` / `convert(BigInt, x)`.
pub fn to_bigint(it: &mut Interp, v: &Value) -> R {
    match to_bigint_s(v) {
        Ok(Some(x)) => Ok(x),
        Ok(None) => Err(no_method(it, "BigInt", &[v.clone()])),
        Err(m) => Err(it.err(m)),
    }
}

/// An integral float as a `BigInt`, exactly.
fn float_to_big(x: f64) -> BigInt {
    if x.abs() < 9.0e15 {
        return BigInt::from(x as i64);
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i64 - 1075;
    let mant = (bits & ((1 << 52) - 1)) | (1 << 52);
    let m = BigInt::from(mant);
    let r = if exp >= 0 { m << exp as usize } else { m >> (-exp) as usize };
    if x < 0.0 {
        -r
    } else {
        r
    }
}

/// `trunc/round/floor/ceil(T, x)` for a float `x` already rounded to an integer value.
pub fn from_rounded(it: &mut Interp, t: &Type, x: f64) -> Option<R> {
    Some(match t {
        Type::UInt(w) => to_uint(it, *w, &Value::Float(x)),
        Type::BigInt => to_bigint(it, &Value::Float(x)),
        _ => return None,
    })
}

/// `parse(T, s; base)` for the unsigned types and `BigInt`.
pub fn parse(it: &mut Interp, t: &Type, s: &str, base: u32) -> Option<R> {
    let st = s.trim();
    let err_digit = |it: &Interp| it.err(format!("ArgumentError: invalid base {base} digit '{}' in \"{st}\"", st.chars().find(|c| !c.is_digit(base) && *c != '+' && *c != '-').unwrap_or(' ')));
    Some(match t {
        Type::UInt(w) => {
            let digits = st.strip_prefix('+').unwrap_or(st);
            let (digits, radix) = match digits.strip_prefix("0x") {
                Some(d) if base == 10 => (d, 16),
                _ => (digits, base),
            };
            if digits.is_empty() {
                return Some(Err(it.err(format!("ArgumentError: input string is empty or only contains whitespace"))));
            }
            if !digits.chars().all(|c| c.is_digit(radix)) {
                return Some(Err(err_digit(it)));
            }
            match u64::from_str_radix(digits, radix) {
                Ok(u) if u <= w.maxval() => Ok(Value::UInt(u, *w)),
                _ => Err(it.err(format!("OverflowError: overflow parsing \"{st}\""))),
            }
        }
        Type::BigInt => match BigInt::parse_bytes(st.strip_prefix('+').unwrap_or(st).as_bytes(), base) {
            Some(b) => Ok(big(b)),
            None => Err(err_digit(it)),
        },
        _ => return None,
    })
}

/// `string(x; base, pad)` of a `UInt` or `BigInt`.
pub fn string_base(x: &Value, base: u32, pad: usize) -> Option<String> {
    let (neg, digits) = match x {
        Value::UInt(u, _) => (false, BigInt::from(*u).to_str_radix(base)),
        Value::BigInt(b) => (b.sign() == Sign::Minus, b.abs().to_str_radix(base)),
        _ => return None,
    };
    let z = pad.saturating_sub(digits.len());
    Some(format!("{}{}{digits}", if neg { "-" } else { "" }, "0".repeat(z)))
}

/// `typemax(T)` / `typemin(T)`
pub fn type_extreme(t: &Type, max: bool) -> Option<Value> {
    match t {
        Type::UInt(w) => Some(Value::UInt(if max { w.maxval() } else { 0 }, *w)),
        _ => None,
    }
}

/// `zero(T)` / `one(T)`
pub fn type_unit(t: &Type, one: bool) -> Option<Value> {
    match t {
        Type::UInt(w) => Some(Value::UInt(one as u64, *w)),
        Type::BigInt => Some(big(BigInt::from(one as i64))),
        _ => None,
    }
}

/// Julia's `hash` of a `UInt` or `BigInt` (`None`: another value). Values that fit in 64 bits
/// hash as the equal `Int64`/`UInt64`, as in Julia; larger `BigInt`s hash consistently with
/// `isequal`, but not with Julia's numbers (Dict order differs for such keys).
pub fn hash(v: &Value) -> Option<Result<u64, BigInt>> {
    match v {
        Value::UInt(u, _) => Some(Ok(*u)),
        Value::BigInt(b) => Some(match (b.to_i64(), b.to_u64()) {
            (Some(i), _) => Ok(i as u64),
            (_, Some(u)) => Ok(u),
            _ => Err((**b).clone()),
        }),
        _ => None,
    }
}

/// The values of a range `a:s:b` of unsigned or big integers, as a vector (Tuar's ranges hold
/// `Int64` or `Float64`).
pub fn range(it: &mut Interp, a: &Value, s: Option<&Value>, b: &Value) -> Option<R> {
    if !(is_ext(a) || is_ext(b) || s.is_some_and(is_ext)) || !is_num(a) || !is_num(b) || matches!(a, Value::Float(_)) || matches!(b, Value::Float(_)) {
        return None;
    }
    let p = promote2(kind(a), kind(b));
    let (x, y) = (to_big(a)?, to_big(b)?);
    let step = match s {
        Some(v) => to_big(v)?,
        None => BigInt::one(),
    };
    if step.is_zero() {
        return Some(Err(it.err("ArgumentError: step cannot be zero")));
    }
    let mut out = Vec::new();
    let mut k = x;
    while (step.is_positive() && k <= y) || (step.is_negative() && k >= y) {
        out.push(back(&k, p));
        k += &step;
        if out.len() > 100_000_000 {
            return Some(Err(it.err("OutOfMemoryError: range too long")));
        }
    }
    let t = p_type(p);
    Some(Ok(Value::arr(Array { dims: vec![out.len()], data: ArrData::Any(AnyVec { v: out, t: Some(Rc::new(t)) }) })))
}

// ------------------------------------------------------------------------------ builtins

fn is_ext_type(t: &Type) -> bool {
    matches!(t, Type::UInt(_) | Type::BigInt)
}

/// Does a builtin call involve a `UInt` or `BigInt` (a value or the type)?
#[inline]
pub fn has_ext(args: &[Value]) -> bool {
    args.iter().any(|v| match v {
        Value::UInt(..) | Value::BigInt(_) => true,
        Value::Type(t) => is_ext_type(t),
        _ => false,
    })
}

fn kwarg<'a>(kw: &'a [(Sym, Value)], name: &str) -> Option<&'a Value> {
    kw.iter().find(|(k, _)| &**k == name).map(|(_, v)| v)
}

/// Builtins called with a `UInt` or `BigInt` argument (`None`: the ordinary builtin handles it).
pub fn builtin(it: &mut Interp, name: &str, a: &[Value], kw: &[(Sym, Value)]) -> Option<R> {
    match (name, a) {
        ("string", [x]) if !kw.is_empty() => {
            let base = match kwarg(kw, "base") {
                Some(b) => b.as_i64()? as u32,
                None => 10,
            };
            let pad = match kwarg(kw, "pad") {
                Some(p) => p.as_i64()? as usize,
                None => 1,
            };
            if !(2..=36).contains(&base) {
                return None;
            }
            string_base(x, base, pad).map(|s| Ok(Value::str(&s)))
        }
        (_, [x]) if kw.is_empty() && is_ext(x) => unary(it, name, x),
        ("zero" | "one", [Value::Type(t)]) => type_unit(t, name == "one").map(Ok),
        ("typemax" | "typemin", [Value::Type(t)]) => match type_extreme(t, name == "typemax") {
            Some(v) => Some(Ok(v)),
            None if **t == Type::BigInt => Some(Err(no_method(it, name, a))),
            None => None,
        },
        ("sizeof", [Value::Type(t)]) => match **t {
            Type::UInt(w) => Some(Ok(Value::Int(w.bits() as i64 / 8))),
            _ => None,
        },
        ("parse" | "tryparse", [Value::Type(t), Value::Str(s)]) => {
            let base = match kwarg(kw, "base") {
                Some(b) => b.as_i64()? as u32,
                None => 10,
            };
            let r = parse(it, t, s, base)?;
            Some(if name == "tryparse" { Ok(r.unwrap_or(Value::Nothing)) } else { r })
        }
        ("trunc" | "floor" | "ceil" | "round", [Value::Type(t), x]) if is_ext_type(t) => {
            if is_ext(x) || matches!(x, Value::Int(_) | Value::Bool(_)) {
                return Some(if **t == Type::BigInt { to_bigint(it, x) } else if let Type::UInt(w) = **t { to_uint(it, w, x) } else { unreachable!() });
            }
            let f = x.as_f64()?;
            let y = match name {
                "trunc" => f.trunc(),
                "floor" => f.floor(),
                "ceil" => f.ceil(),
                _ => {
                    let r = f.round();
                    if (f - f.trunc()).abs() == 0.5 { 2.0 * (f / 2.0).round() } else { r }
                }
            };
            from_rounded(it, t, y)
        }
        ("div" | "rem" | "mod" | "fld" | "cld" | "gcd" | "lcm" | "binomial", [x, y]) => int2(it, name, x, y),
        ("powermod", [x, p, m]) => powermod(it, x, p, m),
        ("min" | "max", [x, y]) if is_num(x) && is_num(y) && !matches!(x, Value::Float(_)) && !matches!(y, Value::Float(_)) => {
            let p = promote2(kind(x), kind(y));
            let (x, y) = (to_p(x, p), to_p(y, p));
            let less = cmp_vals(&y, &x) == Some(std::cmp::Ordering::Less);
            Some(Ok(if (name == "min") == less { y } else { x }))
        }
        ("hash", [x, h]) if is_ext(x) => {
            let h = match h {
                Value::UInt(u, _) => *u,
                Value::Int(i) => *i as u64,
                _ => return None,
            };
            Some(Ok(Value::UInt(crate::dict::hash(x, h), UW::U64)))
        }
        ("big", [Value::Type(t)]) if is_ext_type(t) => Some(Ok(Value::Type(Rc::new(Type::BigInt)))),
        _ => None,
    }
}

/// The width of an unsigned literal of `bits` bits.
pub fn uw_of_bits(bits: u8) -> UW {
    match bits {
        8 => UW::U8,
        16 => UW::U16,
        32 => UW::U32,
        _ => UW::U64,
    }
}

/// Julia's `add_sum`/`mul_prod` widening: `UInt8` ... `UInt32` are summed as `UInt64`.
pub fn widen_small(v: Value) -> Value {
    match v {
        Value::UInt(u, _) => Value::UInt(u, UW::U64),
        v => v,
    }
}

/// A number as `show` prints it, back as a value (for the fields of an `InexactError`): an
/// `Int64`, a `UInt` (`0x..`, its width from the digits), a `BigInt`, or a `Float64`.
pub fn parse_shown(s: &str) -> Option<Value> {
    if let Ok(i) = s.parse::<i64>() {
        return Some(Value::Int(i));
    }
    if let Some(h) = s.strip_prefix("0x") {
        let w = match h.len() {
            2 => UW::U8,
            4 => UW::U16,
            8 => UW::U32,
            _ => UW::U64,
        };
        return u64::from_str_radix(h, 16).ok().map(|u| Value::UInt(u, w));
    }
    if !s.is_empty() && s.trim_start_matches('-').chars().all(|c| c.is_ascii_digit()) {
        return BigInt::parse_bytes(s.as_bytes(), 10).map(big);
    }
    s.parse::<f64>().ok().map(Value::Float)
}

/// Integer functions Tuar had no builtin for, on `Int64`, `Bool` and `Float64` (a `UInt` or
/// `BigInt` argument is handled by [`builtin`] before this is reached).
pub fn misc(it: &mut Interp, name: &str, a: &[Value]) -> R {
    let bad = |it: &Interp| no_method(it, name, a);
    match (name, a) {
        ("invmod", [x, m]) => {
            let (Some(x), Some(m)) = (to_big(x), to_big(m)) else { return Err(bad(it)) };
            if m.is_zero() {
                return Err(it.err("DomainError with 0:\n`m` must not be 0."));
            }
            let g = x.extended_gcd(&m);
            if !g.gcd.is_one() {
                return Err(it.err(format!("DomainError with ({x}, {m}):\nGreatest common divisor is {}.", g.gcd)));
            }
            let r = g.x.mod_floor(&m);
            Ok(back(&r, promote2(kind(&a[0]), kind(&a[1]))))
        }
        (_, [x]) => Ok(match (name, x) {
            ("bitstring", Value::Int(i)) => Value::str(&format!("{:064b}", *i as u64)),
            ("bitstring", Value::Float(f)) => Value::str(&format!("{:064b}", f.to_bits())),
            ("bitstring", Value::Bool(b)) => Value::str(&format!("{:08b}", *b as u8)),
            ("count_zeros", Value::Int(i)) => Value::Int(i.count_zeros() as i64),
            ("leading_ones", Value::Int(i)) => Value::Int(i.leading_ones() as i64),
            ("trailing_ones", Value::Int(i)) => Value::Int(i.trailing_ones() as i64),
            ("isqrt", Value::Int(i)) if *i >= 0 => Value::Int((*i as u64).isqrt() as i64),
            ("isqrt", Value::Int(i)) => return Err(it.err(format!("DomainError with {i}:\nisqrt(x) is undefined for negative x."))),
            ("unsigned", Value::Int(i)) => Value::UInt(*i as u64, UW::U64),
            ("unsigned", Value::Bool(b)) => Value::Bool(*b),
            ("signed", Value::Int(_) | Value::Bool(_)) => x.clone(),
            // Julia's `widen(::Int64)` is an `Int128`, which Tuar does not have: a `BigInt` holds
            // the same values
            ("widen", Value::Int(i)) => big(BigInt::from(*i)),
            ("widen", Value::Bool(b)) => Value::Int(*b as i64),
            ("widen", Value::Float(_)) => return Err(bigfloat_err(it)),
            ("widen", Value::Type(t)) => match **t {
                Type::UInt(UW::U8) => Value::Type(Rc::new(Type::UInt(UW::U16))),
                Type::UInt(UW::U16) => Value::Type(Rc::new(Type::UInt(UW::U32))),
                Type::UInt(UW::U32) => Value::Type(Rc::new(Type::UInt(UW::U64))),
                Type::UInt(UW::U64) | Type::Int64 | Type::BigInt => Value::Type(Rc::new(Type::BigInt)),
                _ => return Err(bad(it)),
            },
            _ => return Err(bad(it)),
        }),
        _ => Err(bad(it)),
    }
}

/// `_intop(:name, args...)`: the Rust implementation of `name` for `UInt` and `BigInt` arguments,
/// for methods in the Tuar standard library (`trailing_zeros(x::Unsigned)`, ...).
pub fn intop(it: &mut Interp, a: &[Value]) -> R {
    let Some(Value::Sym(name)) = a.first() else {
        return Err(it.err("_intop: expected a function name"));
    };
    let name = name.clone();
    match builtin(it, &name, &a[1..], &[]) {
        Some(r) => r,
        None => Err(no_method(it, &name, &a[1..])),
    }
}
