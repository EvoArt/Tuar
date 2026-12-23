//! Numbers beyond `Int64`, `Float64` and `Bool` (PLAN.md decision 3 as extended on 2026-12-04/05):
//! the fixed-size integers `Int8` ... `Int128`, `UInt8` ... `UInt128` (`Value::Fix`), `BigInt`
//! (`Value::BigInt`) and `BigFloat` (`Value::BigFloat`, arithmetic in `bigfloat.rs`). They run in
//! the interpreter; `Int64`, `Float64` and `Bool` stay the compiled fast path.
//!
//! Promotion follows Julia: two integer types of the same signedness give the wider one; with
//! mixed signedness the signed type wins only when it is strictly wider (`Int32` with `UInt32` is
//! `UInt32`, `Int64` with `UInt32` is `Int64`); `BigInt` with any integer gives `BigInt`; any of
//! them with `Float64` gives `Float64`, except `BigInt`, which gives `BigFloat`. Fixed-size
//! arithmetic wraps, as in Julia.
use crate::bigfloat as bf;
use crate::builtins::no_method;
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R};
use crate::lower::BinOp;
use crate::value::*;
use num_bigint::{BigInt, Sign};
use num_integer::Integer as _;
use num_traits::{One, Pow, Signed as _, ToPrimitive, Zero};
use std::rc::Rc;
use tuar_syntax::fmt::fmt_float;

pub fn is_ext(v: &Value) -> bool {
    matches!(v, Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_))
}

/// A value of fixed-size type `w` from (at least) its low bits: Julia's wrap-around.
pub fn fix(x: u128, w: IW) -> Value {
    Value::Fix(Bits::new(x & w.mask()), w)
}

pub fn big(b: BigInt) -> Value {
    Value::BigInt(Rc::new(b))
}

/// The value of bits `b` of signed type `w` (sign-extended).
fn sval(b: u128, w: IW) -> i128 {
    let s = 128 - w.bits();
    ((b << s) as i128) >> s
}

/// The exact value of a fixed-size integer, when it fits in an `i128` (all but the top half of
/// `UInt128`).
fn to_i128(v: &Value) -> Option<i128> {
    Some(match v {
        Value::Int(i) => *i as i128,
        Value::Bool(b) => *b as i128,
        Value::Fix(b, w) if w.signed() => sval(b.get(), *w),
        Value::Fix(b, _) => i128::try_from(b.get()).ok()?,
        _ => return None,
    })
}

/// The two's-complement bits of an integer, sign-extended to 128 (for conversions that wrap).
fn bits128(v: &Value) -> Option<u128> {
    Some(match v {
        Value::Int(i) => *i as i128 as u128,
        Value::Bool(b) => *b as u128,
        Value::Fix(b, w) if w.signed() => sval(b.get(), *w) as u128,
        Value::Fix(b, _) => b.get(),
        Value::BigInt(b) => low128(b),
        _ => return None,
    })
}

/// The exact value of an integer (`Bool`, `Int64`, the fixed-size types, `BigInt`).
pub fn to_big(v: &Value) -> Option<BigInt> {
    Some(match v {
        Value::Int(i) => BigInt::from(*i),
        Value::Bool(b) => BigInt::from(*b as i64),
        Value::Fix(b, w) if w.signed() => BigInt::from(sval(b.get(), *w)),
        Value::Fix(b, _) => BigInt::from(b.get()),
        Value::BigInt(b) => (**b).clone(),
        _ => return None,
    })
}

/// An integer as an `i64` when it fits (indices, counts).
pub fn to_i64(v: &Value) -> Option<i64> {
    match v {
        Value::Fix(..) => to_i128(v).and_then(|i| i64::try_from(i).ok()),
        Value::BigInt(b) => b.to_i64(),
        Value::BigFloat(x) => bf::to_big_exact(x).and_then(|b| b.to_i64()),
        _ => None,
    }
}

/// `Float64(x)`
pub fn to_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Fix(b, w) if w.signed() => Some(sval(b.get(), *w) as f64),
        Value::Fix(b, _) => Some(b.get() as f64),
        Value::BigInt(b) => Some(b.to_f64().unwrap_or(if b.is_negative() { f64::NEG_INFINITY } else { f64::INFINITY })),
        Value::BigFloat(x) => Some(bf::to_f64(x)),
        _ => None,
    }
}

/// The decimal digits of a fixed-size integer (`print`, `string`).
pub fn decimal(v: &Value) -> String {
    match v {
        Value::Fix(b, w) if w.signed() => sval(b.get(), *w).to_string(),
        Value::Fix(b, _) => b.get().to_string(),
        _ => String::new(),
    }
}

/// `show` of a fixed-size integer, without the type registry.
fn show_fix(v: &Value) -> String {
    match v {
        Value::Fix(b, w) if !w.signed() => format!("0x{:0width$x}", b.get(), width = (w.bits() / 4) as usize),
        _ => decimal(v),
    }
}

/// The type a pair of numbers promotes to.
#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum P {
    Int,
    Fix(IW),
    Big,
    Float,
    BigFloat,
}

fn kind(v: &Value) -> Option<P> {
    Some(match v {
        Value::Bool(_) => return None,
        Value::Int(_) => P::Int,
        Value::Fix(_, w) => P::Fix(*w),
        Value::BigInt(_) => P::Big,
        Value::Float(_) => P::Float,
        Value::BigFloat(_) => P::BigFloat,
        _ => return None,
    })
}

fn is_num(v: &Value) -> bool {
    matches!(v, Value::Bool(_) | Value::Int(_) | Value::Fix(..) | Value::BigInt(_) | Value::Float(_) | Value::BigFloat(_))
}

fn is_float(v: &Value) -> bool {
    matches!(v, Value::Float(_) | Value::BigFloat(_))
}

/// Width and signedness of a fixed-size type (`Int64` included).
fn fixed(p: Option<P>) -> Option<(u32, bool)> {
    match p? {
        P::Int => Some((64, true)),
        P::Fix(w) => Some((w.bits(), w.signed())),
        _ => None,
    }
}

fn p_of(bits: u32, signed: bool) -> P {
    if bits == 64 && signed {
        P::Int
    } else {
        P::Fix(IW::of(bits, signed).unwrap())
    }
}

fn promote2(a: Option<P>, b: Option<P>) -> P {
    match (a, b) {
        (None, None) => P::Int,
        (Some(p), None) | (None, Some(p)) => p,
        (Some(p), Some(q)) => match (p, q) {
            (P::BigFloat, _) | (_, P::BigFloat) | (P::Big, P::Float) | (P::Float, P::Big) => P::BigFloat,
            (P::Float, _) | (_, P::Float) => P::Float,
            (P::Big, _) | (_, P::Big) => P::Big,
            _ => {
                let ((ba, sa), (bb, sb)) = (fixed(Some(p)).unwrap(), fixed(Some(q)).unwrap());
                if sa == sb {
                    p_of(ba.max(bb), sa)
                } else {
                    let ((bs, _), (bu, _)) = if sa { ((ba, sa), (bb, sb)) } else { ((bb, sb), (ba, sa)) };
                    if bs > bu {
                        p_of(bs, true)
                    } else {
                        p_of(bu, false)
                    }
                }
            }
        },
    }
}

/// `x` converted to promotion type `p` (no range checks: wraps as Julia's promotion does).
fn to_p(v: &Value, p: P) -> Value {
    match p {
        P::Int => Value::Int(bits128(v).unwrap_or(0) as i64),
        P::Fix(w) => fix(bits128(v).unwrap_or(0), w),
        P::Big => big(to_big(v).unwrap_or_default()),
        P::Float => Value::Float(match v {
            Value::Float(x) => *x,
            _ => v.as_f64().or_else(|| to_f64(v)).unwrap_or(f64::NAN),
        }),
        P::BigFloat => bf::of_value(v).map(bf::value).unwrap_or(Value::Nothing),
    }
}

/// The type of `p`, for promoting arrays.
fn p_type(p: P) -> Type {
    match p {
        P::Int => Type::Int64,
        P::Fix(w) => Type::Fix(w),
        P::Big => Type::BigInt,
        P::Float => Type::Float64,
        P::BigFloat => Type::BigFloat,
    }
}

/// The promoted element type of numbers, if any of them is one of this module's (array literals).
pub fn promote_all(vals: &[Value]) -> Option<Type> {
    if !vals.iter().any(is_ext) || !vals.iter().all(is_num) {
        return None;
    }
    vals.iter().fold(None, |acc, v| Some(promote2(acc, kind(v)))).map(p_type)
}

/// `x` as an element of an array of type `t` built by [`promote_all`].
pub fn promote_to(v: &Value, t: &Type) -> Value {
    match t {
        Type::Int64 => to_p(v, P::Int),
        Type::Fix(w) => to_p(v, P::Fix(*w)),
        Type::BigInt => to_p(v, P::Big),
        Type::Float64 => to_p(v, P::Float),
        Type::BigFloat => to_p(v, P::BigFloat),
        _ => v.clone(),
    }
}

fn cmp_vals(x: &Value, y: &Value) -> Option<std::cmp::Ordering> {
    if matches!(x, Value::BigFloat(_)) || matches!(y, Value::BigFloat(_)) {
        return bf::cmp(x, y);
    }
    if let (Some(a), Some(b)) = (to_i128(x), to_i128(y)) {
        return Some(a.cmp(&b));
    }
    if let (Some(a), Some(b)) = (to_big(x), to_big(y)) {
        return Some(a.cmp(&b));
    }
    // an integer against a float: exactly, as Julia
    match (x, y) {
        (Value::Float(f), _) => bf::cmp(&Value::Float(*f), y),
        (_, Value::Float(g)) => bf::cmp(x, &Value::Float(*g)),
        _ => None,
    }
}

/// `isless(x, y)` when either is one of this module's numbers.
pub fn isless(x: &Value, y: &Value) -> Option<bool> {
    if !(is_ext(x) || is_ext(y)) || !is_num(x) || !is_num(y) {
        return None;
    }
    let nan = |v: &Value| match v {
        Value::Float(f) => f.is_nan(),
        Value::BigFloat(b) => b.x.is_nan(),
        _ => false,
    };
    match (nan(x), nan(y)) {
        (_, true) => return Some(!nan(x)),
        (true, false) => return Some(false),
        _ => {}
    }
    Some(cmp_vals(x, y) == Some(std::cmp::Ordering::Less))
}

/// `x == y` between numbers, one of them one of this module's.
pub fn num_eq(x: &Value, y: &Value) -> Option<bool> {
    if !(is_ext(x) || is_ext(y)) || !is_num(x) || !is_num(y) {
        return None;
    }
    Some(cmp_vals(x, y) == Some(std::cmp::Ordering::Equal))
}

fn div_zero(it: &Interp) -> Ctrl {
    it.err("DivideError: integer division error")
}

/// `x op y`, when either is one of this module's numbers (or `y` is a type, for `x % T`).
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
        Rem | IntDiv if !is_float(x) && !is_float(y) => int2(it, if op == Rem { "rem" } else { "div" }, x, y)?,
        _ => {
            let p = promote2(kind(x), kind(y));
            arith(it, op, p, &to_p(x, p), &to_p(y, p))
        }
    })
}

fn arith(it: &mut Interp, op: BinOp, p: P, x: &Value, y: &Value) -> R {
    use BinOp::*;
    match (p, x, y) {
        (P::BigFloat, Value::BigFloat(a), Value::BigFloat(b)) => bf::arith(it, op, a, b),
        (P::Int | P::Float, ..) => {
            let fid = it.builtin_fid(op.name());
            it.binop(op, fid, x.clone(), y.clone())
        }
        (P::Fix(w), Value::Fix(a, _), Value::Fix(b, _)) => {
            let (a, b) = (a.get(), b.get());
            Ok(match op {
                Add => fix(a.wrapping_add(b), w),
                Sub => fix(a.wrapping_sub(b), w),
                Mul => fix(a.wrapping_mul(b), w),
                Div => Value::Float(to_f64(x).unwrap() / to_f64(y).unwrap()),
                Rem | IntDiv => return int2(it, if op == Rem { "rem" } else { "div" }, x, y).unwrap(),
                _ => return Err(no_method(it, op.name(), &[x.clone(), y.clone()])),
            })
        }
        (P::Big, Value::BigInt(a), Value::BigInt(b)) => Ok(match op {
            Add => big(&**a + &**b),
            Sub => big(&**a - &**b),
            Mul => big(&**a * &**b),
            Div => {
                let (a, b) = (bf::of_value(x).unwrap(), bf::of_value(y).unwrap());
                return bf::arith(it, op, &a, &b);
            }
            Rem | IntDiv if b.is_zero() => return Err(div_zero(it)),
            Rem => big(&**a % &**b),
            IntDiv => big(&**a / &**b),
            _ => return Err(no_method(it, op.name(), &[x.clone(), y.clone()])),
        }),
        _ => Err(no_method(it, op.name(), &[x.clone(), y.clone()])),
    }
}

/// `x ^ y`: for an integer power, the result has the type of `x` (Julia's `power_by_squaring`).
fn pow(it: &mut Interp, x: &Value, y: &Value) -> R {
    if is_float(x) || is_float(y) {
        if matches!(promote2(kind(x), kind(y)), P::BigFloat) {
            return bf::pow(it, x, y);
        }
        let fid = it.builtin_fid("^");
        return it.binop(BinOp::Pow, fid, to_p(x, P::Float), to_p(y, P::Float));
    }
    let e = to_big(y).unwrap();
    if e.is_negative() {
        if let Value::BigInt(_) = x {
            // `inv(x)^-y`, a `BigFloat`
            return bf::pow(it, x, y);
        }
        let b = to_big(x).unwrap();
        if b.is_one() {
            return Ok(x.clone());
        }
        return Err(it.err(format!("DomainError with {e}:\nCannot raise an integer x to a negative power {e}.\nConvert input to float.")));
    }
    match x {
        Value::Fix(a, w) => {
            // wrap-around power by squaring
            let (mut base, mut r) = (a.get(), 1u128);
            let mut n = e;
            let two = BigInt::from(2);
            while !n.is_zero() {
                if n.is_odd() {
                    r = r.wrapping_mul(base);
                }
                base = base.wrapping_mul(base);
                n /= &two;
            }
            Ok(fix(r, *w))
        }
        Value::BigInt(a) => match e.to_u32() {
            Some(n) => Ok(big(Pow::pow(&**a, n))),
            None => Err(it.err("OverflowError: exponent too large for a BigInt")),
        },
        // Int or Bool base, a fixed-size or big exponent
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
    let Some(u) = bits128(x) else {
        return Err(no_method(it, "rem", &[x.clone(), Value::Type(Rc::new(t.clone()))]));
    };
    Ok(match t {
        Type::Fix(w) => fix(u, *w),
        Type::Int64 => Value::Int(u as i64),
        Type::BigInt => big(to_big(x).unwrap()),
        Type::Bool => Value::Bool(u & 1 == 1),
        _ => return Err(no_method(it, "rem", &[x.clone(), Value::Type(Rc::new(t.clone()))])),
    })
}

/// `&`, `|`, `xor` (promoting), `<<`, `>>`, `>>>` (the type of `x`).
pub fn bitop(it: &mut Interp, name: &str, x: &Value, y: &Value) -> Option<R> {
    if !(is_ext(x) || is_ext(y)) || !is_num(x) || !is_num(y) || is_float(x) || is_float(y) {
        return None;
    }
    if matches!(name, "<<" | ">>" | ">>>") {
        let n = to_big(y).unwrap();
        // a negative count shifts the other way
        let (name, n) = if n.is_negative() { (if name == "<<" { ">>" } else { "<<" }, -n) } else { (name, n) };
        let n = n.to_u64().unwrap_or(u64::MAX);
        return Some(Ok(match x {
            Value::Fix(a, w) => {
                let (a, b) = (a.get(), w.bits() as u64);
                match name {
                    "<<" => fix(if n >= b { 0 } else { a << n }, *w),
                    ">>" if w.signed() => fix((sval(a, *w) >> n.min(127)) as u128, *w),
                    _ => fix(if n >= b { 0 } else { a >> n }, *w),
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
            _ => return None,
        }));
    }
    let p = promote2(kind(x), kind(y));
    let (a, b) = (to_p(x, p), to_p(y, p));
    Some(Ok(match (a, b) {
        (Value::Fix(a, w), Value::Fix(b, _)) => {
            let (a, b) = (a.get(), b.get());
            fix(
                match name {
                    "&" => a & b,
                    "|" => a | b,
                    _ => a ^ b,
                },
                w,
            )
        }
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

/// `factorial(n)` of a fixed-size `n`: `Int64` for types narrower than 64 bits, else `n`'s type.
fn factorial_fix(it: &Interp, x: &Value, w: IW) -> R {
    let n = to_i128(x).unwrap_or(i128::MAX);
    if n < 0 {
        return Err(it.err(format!("DomainError with {n}:\n`n` must not be negative.")));
    }
    let (limit, out) = match w.bits() {
        128 => (if w.signed() { 33 } else { 34 }, Some(w)),
        64 => (20, Some(w)),
        _ => (20, None),
    };
    if n > limit {
        return Err(it.err(format!("OverflowError: {n} is too large to look up in the table; consider using `factorial(big({n}))` instead")));
    }
    let r = (1..=n as u128).product::<u128>();
    Ok(match out {
        Some(w) => fix(r, w),
        None => Value::Int(r as i64),
    })
}

/// One-argument functions of one of this module's numbers (`None`: not handled here).
pub fn unary(it: &mut Interp, name: &str, x: &Value) -> Option<R> {
    if let Value::BigFloat(b) = x {
        return bf::unary(it, name, b);
    }
    if let Value::Fix(b, w) = x {
        return unary_fix(it, name, x, b.get(), *w);
    }
    let Value::BigInt(b) = x else { return None };
    let r = match name {
        "-" => big(-&**b),
        "~" => big(-&**b - 1),
        "abs" => big(b.abs()),
        "abs2" => big(&**b * &**b),
        "sign" => big(b.signum()),
        "iseven" => Value::Bool(b.is_even()),
        "isodd" => Value::Bool(b.is_odd()),
        "iszero" => Value::Bool(b.is_zero()),
        "isone" => Value::Bool(b.is_one()),
        "zero" => big(BigInt::zero()),
        "one" => big(BigInt::one()),
        "isinteger" | "isfinite" | "isreal" => Value::Bool(true),
        "isnan" | "isinf" => Value::Bool(false),
        // (no `BigInt` methods in Julia)
        "leading_zeros" | "leading_ones" | "count_zeros" | "trailing_ones" | "bitstring" => return Some(Err(no_method(it, name, &[x.clone()]))),
        "count_ones" if !b.is_negative() => Value::Int(b.iter_u64_digits().map(|d| d.count_ones() as i64).sum()),
        "trailing_zeros" => Value::Int(b.trailing_zeros().map_or(-1, |n| n as i64)),
        "isqrt" if !b.is_negative() => big(b.sqrt()),
        "float" => return bf::of_value(x).map(|f| Ok(bf::value(f))),
        "signed" | "widen" => x.clone(),
        "factorial" => match b.to_u64() {
            Some(n) => big((1..=n).fold(BigInt::one(), |acc, k| acc * k)),
            None if b.is_negative() => return Some(Err(it.err(format!("DomainError with {b}:\n`n` must not be negative.")))),
            None => return Some(Err(it.err("OverflowError: factorial argument too large"))),
        },
        "ndigits" => Value::Int(b.abs().to_string().len() as i64),
        "big" => x.clone(),
        "string" => Value::str(&b.to_string()),
        "hash" => fix(crate::dict::hash(x, 0) as u128, IW::U64),
        "sqrt" | "cbrt" | "exp" | "log" | "log2" | "log10" | "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "inv" => {
            // a `BigFloat` result, as Julia
            return bf::unary(it, name, &bf::of_value(x)?);
        }
        _ => return None,
    };
    Some(Ok(r))
}

fn unary_fix(it: &mut Interp, name: &str, x: &Value, b: u128, w: IW) -> Option<R> {
    let bits = w.bits();
    let r = match name {
        "-" => fix(b.wrapping_neg(), w),
        "~" => fix(!b, w),
        "abs" if w.signed() && sval(b, w) < 0 => fix(b.wrapping_neg(), w),
        "abs" => x.clone(),
        "abs2" => fix(b.wrapping_mul(b), w),
        "sign" if w.signed() => fix(sval(b, w).signum() as u128, w),
        "sign" => fix((b != 0) as u128, w),
        "iseven" => Value::Bool(b & 1 == 0),
        "isodd" => Value::Bool(b & 1 == 1),
        "iszero" => Value::Bool(b == 0),
        "isone" => Value::Bool(b == 1),
        "zero" => fix(0, w),
        "one" => fix(1, w),
        "isinteger" | "isfinite" | "isreal" => Value::Bool(true),
        "isnan" | "isinf" => Value::Bool(false),
        "count_ones" => Value::Int(b.count_ones() as i64),
        "count_zeros" => Value::Int((bits - b.count_ones()) as i64),
        "leading_zeros" => Value::Int((b.leading_zeros() - (128 - bits)) as i64),
        "leading_ones" => Value::Int((b << (128 - bits)).leading_ones().min(bits) as i64),
        "trailing_zeros" => Value::Int(b.trailing_zeros().min(bits) as i64),
        "trailing_ones" => Value::Int(b.trailing_ones() as i64),
        "bitstring" => Value::str(&format!("{b:0width$b}", width = bits as usize)),
        "isqrt" if w.signed() && sval(b, w) < 0 => {
            return Some(Err(it.err(format!(
                "DomainError with {}.0:\nsqrt was called with a negative real argument but will only return a complex result if called with a complex argument. Try sqrt(Complex(x)).",
                sval(b, w)
            ))))
        }
        "isqrt" => fix(b.isqrt(), w),
        "float" => Value::Float(to_f64(x)?),
        "unsigned" => fix(b, IW::of(bits, false).unwrap()),
        "signed" if w.signed() => x.clone(),
        "signed" if bits == 64 => Value::Int(b as i64),
        "signed" => fix(b, IW::of(bits, true).unwrap()),
        "widen" => match w {
            IW::I8 => fix(b, IW::I16),
            IW::I16 => fix(sval(b, w) as u128, IW::I32),
            IW::I32 => Value::Int(sval(b, w) as i64),
            IW::U8 => fix(b, IW::U16),
            IW::U16 => fix(b, IW::U32),
            IW::U32 => fix(b, IW::U64),
            IW::U64 => fix(b, IW::U128),
            IW::I128 | IW::U128 => big(to_big(x)?),
        },
        "factorial" => return Some(factorial_fix(it, x, w)),
        "ndigits" => Value::Int(to_big(x)?.abs().to_string().len() as i64),
        "big" => big(to_big(x)?),
        "string" => Value::str(&decimal(x)),
        "hash" => fix(crate::dict::hash(x, 0) as u128, IW::U64),
        _ => return None,
    };
    let _ = it;
    Some(Ok(r))
}

/// Does `r` fit in promotion type `p`?
fn fits(r: &BigInt, p: P) -> bool {
    match p {
        P::Int => r.to_i64().is_some(),
        P::Fix(w) if w.signed() => {
            let h = BigInt::one() << (w.bits() - 1);
            *r >= -h.clone() && *r < h
        }
        P::Fix(w) => !r.is_negative() && *r < BigInt::one() << w.bits(),
        _ => true,
    }
}

/// Two-argument integer functions (`div`, `rem`, `mod`, `fld`, `cld`, `gcd`, `lcm`, `binomial`)
/// when an argument is one of this module's integers.
pub fn int2(it: &mut Interp, name: &str, x: &Value, y: &Value) -> Option<R> {
    if !(is_ext(x) || is_ext(y)) {
        return None;
    }
    if is_float(x) || is_float(y) {
        if matches!(promote2(kind(x), kind(y)), P::BigFloat) {
            return bf::int2(it, name, x, y);
        }
        return None;
    }
    // Julia's mixed-sign rules: the width of the wider type, the signedness of `x` (of `y` for
    // `mod`): `div(0x07, 2)` is a `UInt64`, `mod(0x07, 2)` an `Int64`, `mod(7, 0x02)` a `UInt64`
    let p = match (fixed(kind(x)), fixed(kind(y))) {
        (Some((bx, sx)), Some((by, sy))) if sx != sy && matches!(name, "div" | "rem" | "fld" | "cld" | "mod") => p_of(bx.max(by), if name == "mod" { sy } else { sx }),
        _ => promote2(kind(x), kind(y)),
    };
    let (a, b) = (to_big(x)?, to_big(y)?);
    if matches!(name, "div" | "rem" | "mod" | "fld" | "cld") && b.is_zero() {
        return Some(Err(div_zero(it)));
    }
    if name == "binomial" {
        // the type of `n`
        let r = binomial_big(&a, &b);
        let p = kind(x).unwrap_or(P::Int);
        if !fits(&r, p) {
            return Some(Err(it.err(format!("OverflowError: binomial({a}, {b}) overflows"))));
        }
        return Some(Ok(back(&r, p)));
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
    let signed = |v: &Value| fixed(kind(v)).is_some_and(|(_, s)| s);
    if matches!(name, "div" | "fld" | "cld") && signed(x) && signed(y) && !fits(&r, p) {
        // `typemin(Int8) ÷ Int8(-1)` (with mixed signs, Julia wraps: `div(0x07, Int8(-2))` is `0xfd`)
        return Some(Err(div_zero(it)));
    }
    Some(Ok(back(&r, p)))
}

/// `r` as a value of promotion type `p` (wrapping).
fn back(r: &BigInt, p: P) -> Value {
    match p {
        P::Big | P::BigFloat | P::Float => big(r.clone()),
        P::Int => Value::Int(low128(r) as i64),
        P::Fix(w) => fix(low128(r), w),
    }
}

/// The low 128 bits of `r` in two's complement.
fn low128(r: &BigInt) -> u128 {
    let m = r.mod_floor(&(BigInt::one() << 128));
    m.to_u128().unwrap_or(0)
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

/// `powermod(x, p, m)`: the result has the type of `m`.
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
    Some(Ok(back(&r, kind(m).unwrap_or(P::Int))))
}

// ------------------------------------------------------------------------------ conversions

/// `T(x)` / `convert(T, x)` for a fixed-size `T` (`Err`: the message; `Ok(None)`: no such
/// conversion). The messages are Julia's: `trunc` between integer types of different sizes,
/// `convert` between types of the same size.
pub fn to_fix_s(w: IW, v: &Value) -> Result<Option<Value>, String> {
    let name = w.name();
    let verb = |bits: u32| if bits == w.bits() { "convert" } else { "trunc" };
    let ok = |r: &BigInt| fits(r, P::Fix(w));
    Ok(Some(match v {
        Value::Fix(_, w0) => {
            let r = to_big(v).unwrap();
            if !ok(&r) {
                return Err(format!("InexactError: {}({name}, {})", verb(w0.bits()), show_fix(v)));
            }
            fix(bits128(v).unwrap(), w)
        }
        Value::Int(i) if ok(&BigInt::from(*i)) => fix(*i as u128, w),
        Value::Int(i) => return Err(format!("InexactError: {}({name}, {i})", verb(64))),
        Value::Bool(b) => fix(*b as u128, w),
        Value::Char(c) if ok(&BigInt::from(*c as u32)) => fix(*c as u128, w),
        Value::Char(c) => return Err(format!("InexactError: trunc({name}, {})", *c as u32)),
        Value::Float(x) => {
            let half = 2f64.powi(w.bits() as i32 - 1);
            let (lo, hi) = if w.signed() { (-half, half) } else { (0.0, 2.0 * half) };
            if x.fract() != 0.0 || !(*x >= lo && *x < hi) {
                return Err(format!("InexactError: {name}({})", fmt_float(*x)));
            }
            fix(if *x < 0.0 { *x as i128 as u128 } else { *x as u128 }, w)
        }
        Value::BigInt(b) if w.bits() < 64 => {
            // via `Int64` / `UInt64`, as Julia
            let (wide, wname) = if w.signed() { (P::Int, "Int64") } else { (P::Fix(IW::U64), "UInt64") };
            if !fits(b, wide) {
                return Err(format!("InexactError: {wname}({b})"));
            }
            if !ok(b) {
                let shown = if w.signed() { b.to_string() } else { format!("0x{:016x}", b.to_u64().unwrap()) };
                return Err(format!("InexactError: trunc({name}, {shown})"));
            }
            fix(low128(b), w)
        }
        Value::BigInt(b) if ok(b) => fix(low128(b), w),
        Value::BigInt(b) => return Err(format!("InexactError: {name}({b})")),
        Value::BigFloat(x) => match bf::to_big_exact(x) {
            Some(r) if ok(&r) => fix(low128(&r), w),
            Some(_) => return Err(format!("InexactError: round({name}, {})", bf::show(x))),
            None => return Err(format!("InexactError: {name}({})", bf::show(x))),
        },
        _ => return Ok(None),
    }))
}

/// `T(x)` / `convert(T, x)` for a fixed-size `T`.
pub fn to_fix(it: &mut Interp, w: IW, v: &Value) -> R {
    match to_fix_s(w, v) {
        Ok(Some(x)) => Ok(x),
        Ok(None) => Err(no_method(it, w.name(), &[v.clone()])),
        Err(m) => Err(it.err(m)),
    }
}

/// `Int64(x)` of one of this module's numbers (`None`: another value).
pub fn to_int_s(v: &Value) -> Option<Result<i64, String>> {
    Some(match v {
        Value::Fix(_, w) => to_i64(v).ok_or_else(|| format!("InexactError: {}(Int64, {})", if w.bits() == 64 { "convert" } else { "trunc" }, show_fix(v))),
        Value::BigInt(b) => b.to_i64().ok_or_else(|| format!("InexactError: Int64({b})")),
        Value::BigFloat(x) => match bf::to_big_exact(x) {
            Some(r) => r.to_i64().ok_or_else(|| format!("InexactError: round(Int64, {})", bf::show(x))),
            None => Err(format!("InexactError: Int64({})", bf::show(x))),
        },
        _ => return None,
    })
}

/// `Int64(x)` of one of this module's numbers.
pub fn to_int(it: &mut Interp, v: &Value) -> Option<R> {
    to_int_s(v).map(|r| r.map(Value::Int).map_err(|m| it.err(m)))
}

/// `BigInt(x)` (`Ok(None)`: no such conversion).
pub fn to_bigint_s(v: &Value) -> Result<Option<Value>, String> {
    match v {
        Value::Float(x) if x.fract() == 0.0 && x.is_finite() => Ok(Some(big(float_to_big(*x)))),
        Value::Float(x) => Err(format!("InexactError: BigInt({})", fmt_float(*x))),
        Value::BigFloat(x) => match bf::to_big_exact(x) {
            Some(r) => Ok(Some(big(r))),
            None => Err(format!("InexactError: BigInt({})", bf::show(x))),
        },
        _ => Ok(to_big(v).map(big)),
    }
}

/// `BigInt(x)` / `convert(BigInt, x)`.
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

/// `T(x)` for any of this module's types (`convert`, constructors, array element types).
pub fn convert_s(t: &Type, v: &Value) -> Result<Option<Value>, String> {
    match t {
        Type::Fix(w) => to_fix_s(*w, v),
        Type::BigInt => to_bigint_s(v),
        Type::BigFloat => match v {
            Value::Str(s) => bf::parse(s).map(|x| Some(bf::value(x))).ok_or_else(|| format!("ArgumentError: cannot parse \"{s}\" as BigFloat")),
            _ => Ok(bf::of_value(v).map(bf::value)),
        },
        _ => Ok(None),
    }
}

/// `trunc/round/floor/ceil(T, x)` for a float `x` already rounded to an integer value.
pub fn from_rounded(it: &mut Interp, t: &Type, x: f64) -> Option<R> {
    Some(match t {
        Type::Fix(w) => to_fix(it, *w, &Value::Float(x)),
        Type::BigInt => to_bigint(it, &Value::Float(x)),
        _ => return None,
    })
}

/// `parse(T, s; base)` for this module's types.
pub fn parse(it: &mut Interp, t: &Type, s: &str, base: u32) -> Option<R> {
    let st = s.trim();
    let err_digit = |it: &Interp| it.err(format!("ArgumentError: invalid base {base} digit '{}' in \"{st}\"", st.chars().find(|c| !c.is_digit(base) && *c != '+').unwrap_or(' ')));
    Some(match t {
        Type::Fix(w) => {
            let (neg, digits) = match st.strip_prefix('-') {
                Some(d) if w.signed() => (true, d),
                _ => (false, st.strip_prefix('+').unwrap_or(st)),
            };
            let (digits, radix) = match digits.strip_prefix("0x") {
                Some(d) if base == 10 => (d, 16),
                _ => (digits, base),
            };
            if digits.is_empty() {
                return Some(Err(it.err("ArgumentError: input string is empty or only contains whitespace")));
            }
            if !digits.chars().all(|c| c.is_digit(radix)) {
                return Some(Err(err_digit(it)));
            }
            let r = BigInt::parse_bytes(digits.as_bytes(), radix).unwrap();
            let r = if neg { -r } else { r };
            if fits(&r, P::Fix(*w)) {
                Ok(fix(low128(&r), *w))
            } else {
                Err(it.err(format!("OverflowError: overflow parsing \"{st}\"")))
            }
        }
        Type::BigInt => match BigInt::parse_bytes(st.strip_prefix('+').unwrap_or(st).as_bytes(), base) {
            Some(b) => Ok(big(b)),
            None => Err(err_digit(it)),
        },
        Type::BigFloat => match bf::parse(st) {
            Some(x) => Ok(bf::value(x)),
            None => Err(it.err(format!("ArgumentError: cannot parse \"{st}\" as BigFloat"))),
        },
        _ => return None,
    })
}

/// `string(x; base, pad)` of an integer of this module.
pub fn string_base(x: &Value, base: u32, pad: usize) -> Option<String> {
    let b = match x {
        Value::Fix(..) | Value::BigInt(_) => to_big(x)?,
        Value::Int(i) => num_bigint::BigInt::from(*i),
        Value::Bool(b) => num_bigint::BigInt::from(*b as i64),
        _ => return None,
    };
    let (neg, digits) = (b.sign() == Sign::Minus, b.abs().to_str_radix(base));
    let z = pad.saturating_sub(digits.len());
    Some(format!("{}{}{digits}", if neg { "-" } else { "" }, "0".repeat(z)))
}

/// `typemax(T)` / `typemin(T)`
pub fn type_extreme(t: &Type, max: bool) -> Option<Value> {
    match t {
        Type::Fix(w) if w.signed() => Some(fix(if max { w.mask() >> 1 } else { 1 << (w.bits() - 1) }, *w)),
        Type::Fix(w) => Some(fix(if max { w.mask() } else { 0 }, *w)),
        Type::BigFloat => bf::of_value(&Value::Float(if max { f64::INFINITY } else { f64::NEG_INFINITY })).map(bf::value),
        _ => None,
    }
}

/// `zero(T)` / `one(T)`
pub fn type_unit(t: &Type, one: bool) -> Option<Value> {
    match t {
        Type::Fix(w) => Some(fix(one as u128, *w)),
        Type::BigInt => Some(big(BigInt::from(one as i64))),
        Type::BigFloat => bf::of_value(&Value::Int(one as i64)).map(bf::value),
        _ => None,
    }
}

/// Julia's `hash` of an integer of this module (`None`: another value). Values that fit in 64
/// bits hash as the equal `Int64`/`UInt64`, as in Julia; larger ones hash consistently with
/// `isequal`, but not with Julia's numbers (Dict order differs for such keys).
pub fn hash(v: &Value) -> Option<Result<u64, BigInt>> {
    match v {
        Value::Fix(..) => {
            let r = to_big(v).unwrap();
            Some(match (r.to_i64(), r.to_u64()) {
                (Some(i), _) => Ok(i as u64),
                (_, Some(u)) => Ok(u),
                _ => Err(r),
            })
        }
        Value::BigInt(b) => Some(match (b.to_i64(), b.to_u64()) {
            (Some(i), _) => Ok(i as u64),
            (_, Some(u)) => Ok(u),
            _ => Err((**b).clone()),
        }),
        _ => None,
    }
}

/// The values of a range `a:s:b` of this module's integers, as a vector (Tuar's ranges hold
/// `Int64` or `Float64`).
pub fn range(it: &mut Interp, a: &Value, s: Option<&Value>, b: &Value) -> Option<R> {
    if !(is_ext(a) || is_ext(b) || s.is_some_and(is_ext)) || !is_num(a) || !is_num(b) || is_float(a) || is_float(b) {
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

pub fn is_ext_type(t: &Type) -> bool {
    matches!(t, Type::Fix(_) | Type::BigInt | Type::BigFloat)
}

/// Does a builtin call involve one of this module's numbers (a value or the type)?
#[inline]
pub fn has_ext(args: &[Value]) -> bool {
    args.iter().any(|v| match v {
        Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_) => true,
        Value::Type(t) => is_ext_type(t),
        _ => false,
    })
}

fn kwarg<'a>(kw: &'a [(Sym, Value)], name: &str) -> Option<&'a Value> {
    kw.iter().find(|(k, _)| &**k == name).map(|(_, v)| v)
}

/// Builtins called with one of this module's numbers (`None`: the ordinary builtin handles it).
pub fn builtin(it: &mut Interp, name: &str, a: &[Value], kw: &[(Sym, Value)]) -> Option<R> {
    if let Some(r) = bf::builtin(it, name, a, kw) {
        return Some(r);
    }
    match (name, a) {
        ("string", [x]) if !kw.is_empty() => {
            let base = match kwarg(kw, "base") {
                Some(b) => b.as_i64()? as u32,
                None => 10,
            };
            let pad = match kwarg(kw, "pad") {
                Some(p) => uz(p.as_i64()?),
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
            Type::Fix(w) => Some(Ok(Value::Int(w.bits() as i64 / 8))),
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
        ("trunc" | "floor" | "ceil" | "round", [Value::Type(t), x]) if matches!(**t, Type::Fix(_) | Type::BigInt) => {
            if matches!(x, Value::Fix(..) | Value::BigInt(_) | Value::Int(_) | Value::Bool(_)) {
                return Some(match convert_s(t, x) {
                    Ok(Some(v)) => Ok(v),
                    Ok(None) => Err(no_method(it, name, a)),
                    Err(m) => Err(it.err(m)),
                });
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
        ("min" | "max", [x, y]) if is_num(x) && is_num(y) => {
            let p = promote2(kind(x), kind(y));
            if p == P::Float {
                return None;
            }
            let (x, y) = (to_p(x, p), to_p(y, p));
            let less = cmp_vals(&y, &x) == Some(std::cmp::Ordering::Less);
            Some(Ok(if (name == "min") == less { y } else { x }))
        }
        ("hash", [x, h]) if is_ext(x) => {
            let h = match h {
                Value::Fix(..) => bits128(h)? as u64,
                Value::Int(i) => *i as u64,
                _ => return None,
            };
            Some(Ok(Value::Int(crate::dict::hash(x, h) as i64)))
        }
        ("big", [Value::Type(t)]) if matches!(**t, Type::Fix(_) | Type::BigInt) => Some(Ok(Value::Type(Rc::new(Type::BigInt)))),
        _ => None,
    }
}

/// The value of a literal macro: `big"..."` (`@big_str`: a `BigInt`, or a `BigFloat` with a point
/// or an exponent), and Julia's `@int128_str` / `@uint128_str`, which the parser makes of integer
/// literals too large for `Int64` / `UInt64`.
pub fn literal(mac: &str, s: &str) -> Option<Value> {
    let (neg, t) = match s.strip_prefix('-') {
        Some(t) => (true, t),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let (digits, radix) = match t.get(..2) {
        Some("0x") => (&t[2..], 16),
        Some("0b") => (&t[2..], 2),
        Some("0o") => (&t[2..], 8),
        _ => (t, 10),
    };
    let int = (!digits.is_empty() && digits.chars().all(|c| c.is_digit(radix))).then(|| {
        let r = BigInt::parse_bytes(digits.as_bytes(), radix).unwrap();
        if neg {
            -r
        } else {
            r
        }
    });
    match (mac, int) {
        ("@int128_str", Some(r)) if fits(&r, P::Fix(IW::I128)) => Some(fix(low128(&r), IW::I128)),
        ("@uint128_str", Some(r)) if fits(&r, P::Fix(IW::U128)) => Some(fix(low128(&r), IW::U128)),
        ("@big_str", Some(r)) => Some(big(r)),
        ("@big_str", None) if radix == 10 => bf::parse(s).map(bf::value),
        _ => None,
    }
}

/// The type of an unsigned literal of `bits` bits.
pub fn uw_of_bits(bits: u8) -> IW {
    IW::of(bits as u32, false).unwrap_or(IW::U64)
}

/// Julia's `add_sum`/`mul_prod` widening: fixed-size integers narrower than 64 bits are summed
/// as `Int64` (signed) or `UInt64` (unsigned).
pub fn widen_small(v: Value) -> Value {
    match v {
        Value::Fix(_, w) if w.bits() < 64 && w.signed() => Value::Int(to_i128(&v).unwrap() as i64),
        Value::Fix(b, w) if w.bits() < 64 => fix(b.get(), IW::U64),
        v => v,
    }
}

/// A number as `show` prints it, back as a value (for the fields of an `InexactError`): an
/// `Int64`, an unsigned integer (`0x..`, its width from the digits), a `BigInt`, or a `Float64`.
pub fn parse_shown(s: &str) -> Option<Value> {
    if let Ok(i) = s.parse::<i64>() {
        return Some(Value::Int(i));
    }
    if let Some(h) = s.strip_prefix("0x") {
        let w = uw_of_bits((h.len() * 4).clamp(8, 128) as u8);
        return u128::from_str_radix(h, 16).ok().map(|u| fix(u, w));
    }
    if !s.is_empty() && s.trim_start_matches('-').chars().all(|c| c.is_ascii_digit()) {
        return BigInt::parse_bytes(s.as_bytes(), 10).map(big);
    }
    // a `BigFloat` (Julia prints `1.0e+20`, a `Float64` `1.0e20`; or more digits than a `Float64` has)
    if s.contains("e+") || s.chars().filter(|c| c.is_ascii_digit()).count() > 17 {
        if let Some(x) = bf::parse(s) {
            return Some(bf::value(x));
        }
    }
    s.parse::<f64>().ok().map(Value::Float)
}

/// Integer functions Tuar had no builtin for, on `Int64`, `Bool` and `Float64` (an argument of
/// this module's types is handled by [`builtin`] before this is reached).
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
            ("unsigned", Value::Int(i)) => fix(*i as u64 as u128, IW::U64),
            ("unsigned", Value::Bool(b)) => Value::Bool(*b),
            ("signed", Value::Int(_) | Value::Bool(_)) => x.clone(),
            ("signbit", Value::Float(f)) => Value::Bool(f.is_sign_negative()),
            ("signbit", Value::Int(i)) => Value::Bool(*i < 0),
            ("signbit", Value::Bool(_)) => Value::Bool(false),
            ("exponent", Value::Float(f)) if f.is_finite() && *f != 0.0 => {
                // the binary exponent of the leading bit (subnormals included)
                let a = f.abs();
                Value::Int(if a < f64::MIN_POSITIVE { (a * 2f64.powi(64)).log2().floor() as i64 - 64 } else { ((a.to_bits() >> 52) as i64) - 1023 })
            }
            ("exponent", Value::Float(f)) => return Err(it.err(format!("DomainError with {}:\nCannot be NaN, Inf or zero", fmt_float(*f)))),
            ("precision", Value::Float(_)) => Value::Int(53),
            ("precision", Value::Type(t)) if **t == Type::Float64 => Value::Int(53),
            ("widen", Value::Int(i)) => fix(*i as i128 as u128, IW::I128),
            ("widen", Value::Bool(b)) => Value::Int(*b as i64),
            ("widen", Value::Float(_)) => return bf::of_value(x).map(bf::value).ok_or_else(|| bad(it)),
            ("widen", Value::Type(t)) => Value::Type(Rc::new(match **t {
                Type::Fix(IW::I8) => Type::Fix(IW::I16),
                Type::Fix(IW::I16) => Type::Fix(IW::I32),
                Type::Fix(IW::I32) => Type::Int64,
                Type::Int64 => Type::Fix(IW::I128),
                Type::Fix(IW::U8) => Type::Fix(IW::U16),
                Type::Fix(IW::U16) => Type::Fix(IW::U32),
                Type::Fix(IW::U32) => Type::Fix(IW::U64),
                Type::Fix(IW::U64) => Type::Fix(IW::U128),
                Type::Fix(IW::I128 | IW::U128) | Type::BigInt => Type::BigInt,
                Type::Float64 | Type::BigFloat => Type::BigFloat,
                _ => return Err(bad(it)),
            })),
            _ => return Err(bad(it)),
        }),
        _ => Err(bad(it)),
    }
}

/// `_intop(:name, args...)`: the Rust implementation of `name` for this module's numbers, for
/// methods in the Tuar standard library (`trailing_zeros(x::Unsigned)`, ...).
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
