//! `BigFloat`: arbitrary-precision floats (PLAN.md decision 3, extended 2026-12-05), on the
//! pure-Rust `astro-float` crate. The precision is global, 256 bits by default, as in Julia
//! (`setprecision(BigFloat, n)`); each value remembers the precision it was made with, which sets
//! how many digits `show` prints. `astro-float` keeps precisions in whole 64-bit words, so a
//! precision that is not a multiple of 64 computes with a little more than Julia does. (On a
//! 32-bit target its words are 32-bit; `wp` keeps an even number of them, so results are the same.)
//!
//! The results are correct to the precision, but are not promised to be bit-identical to Julia's
//! MPFR for the elementary functions (user's decision, 2026-12-05). `+ - * / sqrt` round
//! correctly, as MPFR does, and `show` prints the same digits as Julia (MPFR's shortest form for
//! the precision, then Julia's layout). Not kept: the sign of `-0.0`.
use crate::builtins::no_method;
use crate::interp::{Interp, R};
use crate::lower::BinOp;
use crate::value::*;
use astro_float::{BigFloat as AF, Consts, RoundingMode, Sign as AS, WORD_BIT_SIZE, Word};
use num_bigint::{BigInt, BigUint};
use num_integer::Integer as _;
use num_traits::{One, Pow, Signed as _, ToPrimitive, Zero};
use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::rc::Rc;

const RM: RoundingMode = RoundingMode::ToEven;

thread_local! {
    static PREC: Cell<usize> = const { Cell::new(256) };
    static CC: RefCell<Consts> = RefCell::new(Consts::new().expect("astro-float constants"));
}

/// A `BigFloat`: the number and the precision (in bits) it was made with.
#[derive(Debug)]
pub struct BF {
    pub x: AF,
    pub prec: usize,
}

impl Clone for BF {
    fn clone(&self) -> BF {
        BF { x: self.x.clone(), prec: self.prec }
    }
}

/// The current precision (`precision(BigFloat)`).
pub fn precision() -> usize {
    PREC.with(|p| p.get())
}

/// The working precision for `astro-float`: whole words.
fn wp(p: usize) -> usize {
    p.max(1).div_ceil(64) * 64
}

/// The integer whose binary digits are a mantissa's words (lowest first).
fn mantissa(words: &[Word]) -> BigUint {
    BigUint::new(words.iter().flat_map(|w| (0..WORD_BIT_SIZE / 32).map(move |i| (*w as u64 >> (32 * i)) as u32)).collect())
}

/// `±0.m × 2^e`, for `m` in 64-bit words (lowest first, the top bit of the last one set or not).
fn from_words(m: &[u64], s: AS, e: i32) -> AF {
    let words: Vec<Word> = m.iter().flat_map(|w| (0..64 / WORD_BIT_SIZE).map(move |i| (*w >> (WORD_BIT_SIZE * i)) as Word)).collect();
    AF::from_words(&words, s, e)
}

fn cur(x: AF) -> BF {
    let p = precision();
    BF { x: fit(x, p), prec: p }
}

/// `x` rounded (to nearest, ties to even) to exactly `p` bits: `astro-float` computes in whole
/// words, Julia's MPFR in exactly the precision.
fn fit(x: AF, p: usize) -> AF {
    if p % 64 == 0 {
        return x;
    }
    let Some((words, _, s, e, _)) = x.as_raw_parts() else { return x };
    let total = WORD_BIT_SIZE * words.len();
    if total <= p {
        return x;
    }
    let drop = total - p;
    let m = mantissa(words);
    let mut q = &m >> drop;
    let rem = &m - (&q << drop);
    let half = BigUint::one() << (drop - 1);
    if rem > half || (rem == half && q.bit(0)) {
        q += 1u32;
    }
    if q.is_zero() {
        return x;
    }
    let q = q << drop;
    let w2 = q.to_u64_digits();
    from_words(&w2, s, e + (64 * w2.len()) as i32 - total as i32)
}

pub fn value(b: BF) -> Value {
    Value::BigFloat(Rc::new(b))
}

fn with_cc<T>(f: impl FnOnce(&mut Consts) -> T) -> T {
    CC.with(|c| f(&mut c.borrow_mut()))
}

/// An integer, exactly (its precision is its own size).
fn exact_int(b: &BigInt) -> AF {
    if b.is_zero() {
        return AF::from_f64(0.0, 64);
    }
    let words = b.magnitude().to_u64_digits();
    let s = if b.is_negative() { AS::Neg } else { AS::Pos };
    from_words(&words, s, (64 * words.len()) as i32)
}

/// A number, exactly (for comparisons).
fn exact(v: &Value) -> Option<AF> {
    Some(match v {
        Value::BigFloat(b) => b.x.clone(),
        Value::Float(f) => AF::from_f64(*f, 64),
        _ => exact_int(&crate::ints::to_big(v)?),
    })
}

fn rounded(mut x: AF, p: usize) -> AF {
    if x.precision().is_some_and(|q| q != wp(p)) {
        let _ = x.set_precision(wp(p), RM);
    }
    x
}

/// `BigFloat(x)` at the current precision (a `BigFloat` is kept as it is).
pub fn of_value(v: &Value) -> Option<BF> {
    if let Value::BigFloat(b) = v {
        return Some((**b).clone());
    }
    Some(cur(rounded(exact(v)?, precision())))
}

/// The sign, integer mantissa and binary exponent of a finite nonzero value: `±m × 2^k`.
fn parts(x: &AF) -> Option<(bool, BigInt, i64)> {
    let (words, _, s, e, _) = x.as_raw_parts()?;
    let m = BigInt::from(mantissa(words));
    if m.is_zero() {
        return None;
    }
    Some((s == AS::Neg, m, e as i64 - (WORD_BIT_SIZE * words.len()) as i64))
}

/// `Float64(x)`, rounded to nearest.
pub fn to_f64(b: &BF) -> f64 {
    let x = &b.x;
    if x.is_nan() {
        return f64::NAN;
    }
    if x.is_inf_pos() {
        return f64::INFINITY;
    }
    if x.is_inf_neg() {
        return f64::NEG_INFINITY;
    }
    let Some((words, _, s, e, _)) = x.as_raw_parts() else { return 0.0 };
    // the top 64 bits with a sticky bit for the rest round correctly to 53 bits
    let n = words.len();
    let k = (64 / WORD_BIT_SIZE).min(n);
    let mut top = 0u64;
    for (i, w) in words[n - k..].iter().enumerate() {
        top |= (*w as u64) << (64 - WORD_BIT_SIZE * (k - i));
    }
    if top == 0 {
        return 0.0;
    }
    let sticky = words[..n - k].iter().any(|w| *w != 0) as u64;
    let f = ldexp((top | sticky) as f64, e - 64);
    if s == AS::Neg {
        -f
    } else {
        f
    }
}

fn ldexp(mut f: f64, mut k: i32) -> f64 {
    while k > 1000 {
        f *= 2f64.powi(1000);
        k -= 1000;
    }
    while k < -1000 {
        f *= 2f64.powi(-1000);
        k += 1000;
    }
    f * 2f64.powi(k)
}

/// The value as a `BigInt`, if it is an integer.
pub fn to_big_exact(b: &BF) -> Option<BigInt> {
    if !b.x.is_int() && !b.x.is_zero() {
        return None;
    }
    let Some((neg, m, k)) = parts(&b.x) else {
        return if b.x.is_zero() { Some(BigInt::zero()) } else { None };
    };
    let r = if k >= 0 {
        m << k as usize
    } else {
        if m.trailing_zeros().unwrap_or(0) < (-k) as u64 {
            return None;
        }
        m >> (-k) as usize
    };
    Some(if neg { -r } else { r })
}

/// `round(num / den)`, ties to even (positive operands).
fn div_round(num: &BigInt, den: &BigInt) -> BigInt {
    let (q, r) = num.div_rem(den);
    match (&r * 2u32).cmp(den) {
        Ordering::Greater => q + 1,
        Ordering::Equal if q.is_odd() => q + 1,
        _ => q,
    }
}

/// Julia's `show` / `string`: MPFR's digits for the precision (`1 + ⌈p log10 2⌉` significant
/// digits, trailing zeros removed), laid out by Julia's `_prettify_bigfloat`.
pub fn show(b: &BF) -> String {
    let x = &b.x;
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_inf_pos() {
        return "Inf".into();
    }
    if x.is_inf_neg() {
        return "-Inf".into();
    }
    let Some((neg, m, k)) = parts(x) else { return "0.0".into() };
    let n = 1 + (b.prec as f64 * std::f64::consts::LOG10_2).ceil() as i64;
    let ten = BigInt::from(10);
    let e2 = m.bits() as i64 - 1 + k;
    let mut e10 = (e2 as f64 * std::f64::consts::LOG10_2).floor() as i64;
    let (lo, hi) = (Pow::pow(&ten, (n - 1) as u64), Pow::pow(&ten, n as u64));
    let digits = loop {
        let s = n - 1 - e10;
        let mut num = m.clone();
        let mut den = BigInt::one();
        if s >= 0 {
            num *= Pow::pow(&ten, s as u64);
        } else {
            den *= Pow::pow(&ten, (-s) as u64);
        }
        if k >= 0 {
            num <<= k as usize;
        } else {
            den <<= (-k) as usize;
        }
        let d = div_round(&num, &den);
        if d >= hi {
            e10 += 1;
        } else if d < lo {
            e10 -= 1;
        } else {
            break d.to_string();
        }
    };
    let digits = digits.trim_end_matches('0');
    let (int, frac) = digits.split_at(1);
    let frac = if frac.is_empty() { "0" } else { frac };
    let sign = if neg { "-" } else { "" };
    let body = if -5 < e10 && e10 < 6 {
        let e = e10 as usize;
        if e10 == 0 {
            format!("{int}.{frac}")
        } else if e10 > 0 {
            if e < frac.len() {
                format!("{int}{}.{}", &frac[..e], &frac[e..])
            } else {
                format!("{int}{frac}{}.0", "0".repeat(e - frac.len()))
            }
        } else {
            format!("0.{}{int}{}", "0".repeat((-e10 - 1) as usize), if frac == "0" { "" } else { frac })
        }
    } else {
        format!("{int}.{frac}e{}{:02}", if e10 < 0 { '-' } else { '+' }, e10.abs())
    };
    format!("{sign}{body}")
}

/// `parse(BigFloat, s)`: a decimal number, rounded once to the current precision.
pub fn parse(s: &str) -> Option<BF> {
    let s = s.trim();
    let (neg, t) = match s.strip_prefix('-') {
        Some(t) => (true, t),
        None => (false, s.strip_prefix('+').unwrap_or(s)),
    };
    let p = precision();
    let special = match t {
        "Inf" | "inf" | "Infinity" => Some(if neg { f64::NEG_INFINITY } else { f64::INFINITY }),
        "NaN" | "nan" => Some(f64::NAN),
        _ => None,
    };
    if let Some(f) = special {
        return Some(cur(AF::from_f64(f, wp(p))));
    }
    let (mant, exp) = match t.find(['e', 'E']) {
        Some(i) => (&t[..i], t[i + 1..].parse::<i64>().ok()?),
        None => (t, 0),
    };
    let (ip, fp) = mant.split_once('.').unwrap_or((mant, ""));
    if ip.is_empty() && fp.is_empty() || !ip.chars().chain(fp.chars()).all(|c| c.is_ascii_digit()) {
        return None;
    }
    let num = BigInt::parse_bytes(format!("{ip}{fp}").as_bytes(), 10).unwrap_or_default();
    let num = if neg { -num } else { num };
    let scale = exp - fp.len() as i64;
    let ten = BigInt::from(10);
    let x = if scale >= 0 {
        rounded(exact_int(&(num * Pow::pow(&ten, scale as u64))), p)
    } else {
        exact_int(&num).div(&exact_int(&Pow::pow(&ten, (-scale) as u64)), wp(p), RM)
    };
    Some(cur(x))
}

/// Compare two numbers exactly, one of them a `BigFloat` or a float against an integer (`None`:
/// a NaN).
pub fn cmp(x: &Value, y: &Value) -> Option<Ordering> {
    let (a, b) = (exact(x)?, exact(y)?);
    a.cmp(&b).map(|c| c.cmp(&0))
}

/// `x op y` for two `BigFloat`s, at the current precision.
pub fn arith(it: &mut Interp, op: BinOp, a: &BF, b: &BF) -> R {
    let p = wp(precision());
    use BinOp::*;
    let r = match op {
        Add => a.x.add(&b.x, p, RM),
        Sub => a.x.sub(&b.x, p, RM),
        Mul => a.x.mul(&b.x, p, RM),
        Div => a.x.div(&b.x, p, RM),
        Rem => a.x.rem(&b.x),
        IntDiv => a.x.div(&b.x, p, RM).int(),
        _ => return Err(no_method(it, op.name(), &[value(a.clone()), value(b.clone())])),
    };
    Ok(value(cur(r)))
}

/// `x ^ y` with a `BigFloat` result.
pub fn pow(it: &mut Interp, x: &Value, y: &Value) -> R {
    let p = wp(precision());
    let Some(base) = of_value(x) else { return Err(no_method(it, "^", &[x.clone(), y.clone()])) };
    if let Some(n) = crate::ints::to_big(y) {
        if let Some(k) = n.abs().to_usize() {
            let mut r = base.x.powi(k, p, RM);
            if n.is_negative() {
                r = r.reciprocal(p, RM);
            }
            return Ok(value(cur(r)));
        }
    }
    let Some(e) = of_value(y) else { return Err(no_method(it, "^", &[x.clone(), y.clone()])) };
    Ok(value(cur(with_cc(|cc| base.x.pow(&e.x, p, RM, cc)))))
}

/// `div`, `rem`, `mod`, `fld`, `cld` with a `BigFloat` result.
pub fn int2(it: &mut Interp, name: &str, x: &Value, y: &Value) -> Option<R> {
    let (a, b) = (of_value(x)?, of_value(y)?);
    let p = wp(precision());
    let q = || a.x.div(&b.x, p, RM);
    let r = match name {
        "div" => q().int(),
        "fld" => q().floor(),
        "cld" => q().ceil(),
        "rem" => a.x.rem(&b.x),
        "mod" => {
            let r = a.x.rem(&b.x);
            if !r.is_zero() && r.is_negative() != b.x.is_negative() {
                r.add(&b.x, p, RM)
            } else {
                r
            }
        }
        _ => return None,
    };
    let _ = it;
    Some(Ok(value(cur(r))))
}

fn domain(it: &Interp, b: &BF, msg: &str) -> R {
    Err(it.err(format!("DomainError with {}:\n{msg}", show(b))))
}

fn two_pow(e: i64) -> AF {
    // 1 is 0.1b × 2^1
    let mut r = AF::from_f64(1.0, 64);
    r.set_exponent((e + 1) as i32);
    r
}

/// One-argument functions of a `BigFloat` (`None`: not handled here).
pub fn unary(it: &mut Interp, name: &str, b: &BF) -> Option<R> {
    let p = wp(precision());
    let x = &b.x;
    let neg_arg = x.is_negative() && !x.is_zero();
    let r = match name {
        "-" => x.neg(),
        "abs" => x.abs(),
        "abs2" => x.mul(x, p, RM),
        "sign" => {
            if x.is_nan() || x.is_zero() {
                x.clone()
            } else {
                AF::from_f64(if x.is_negative() { -1.0 } else { 1.0 }, p)
            }
        }
        "inv" => x.reciprocal(p, RM),
        "sqrt" if neg_arg => return Some(domain(it, b, "NaN result for non-NaN input.")),
        "sqrt" => x.sqrt(p, RM),
        "cbrt" => x.cbrt(p, RM),
        "log" | "log2" | "log10" if neg_arg => {
            return Some(domain(it, b, &format!("{name} was called with a negative real argument but will only return a complex result if called with a complex argument. Try {name}(complex(x)).")))
        }
        "log" => with_cc(|cc| x.ln(p, RM, cc)),
        "log2" => with_cc(|cc| x.log2(p, RM, cc)),
        "log10" => with_cc(|cc| x.log10(p, RM, cc)),
        "exp" => with_cc(|cc| x.exp(p, RM, cc)),
        "sin" => with_cc(|cc| x.sin(p, RM, cc)),
        "cos" => with_cc(|cc| x.cos(p, RM, cc)),
        "tan" => with_cc(|cc| x.tan(p, RM, cc)),
        "asin" => with_cc(|cc| x.asin(p, RM, cc)),
        "acos" => with_cc(|cc| x.acos(p, RM, cc)),
        "atan" => with_cc(|cc| x.atan(p, RM, cc)),
        "sinh" => with_cc(|cc| x.sinh(p, RM, cc)),
        "cosh" => with_cc(|cc| x.cosh(p, RM, cc)),
        "tanh" => with_cc(|cc| x.tanh(p, RM, cc)),
        "asinh" => with_cc(|cc| x.asinh(p, RM, cc)),
        "acosh" => with_cc(|cc| x.acosh(p, RM, cc)),
        "atanh" => with_cc(|cc| x.atanh(p, RM, cc)),
        "trunc" => x.int(),
        "floor" => x.floor(),
        "ceil" => x.ceil(),
        "round" => x.round(0, RM),
        "zero" => AF::from_f64(0.0, p),
        "one" => AF::from_f64(1.0, p),
        "float" | "big" | "widen" => x.clone(),
        "eps" => {
            let Some((_, m, k)) = parts(x) else { return None };
            two_pow(m.bits() as i64 - 1 + k - b.prec as i64 + 1)
        }
        _ => {
            return Some(Ok(match name {
                "isnan" => Value::Bool(x.is_nan()),
                "isinf" => Value::Bool(x.is_inf()),
                "isfinite" => Value::Bool(!x.is_nan() && !x.is_inf()),
                "isinteger" => Value::Bool(to_big_exact(b).is_some()),
                "iszero" => Value::Bool(x.is_zero()),
                "isone" => Value::Bool(cmp(&value(b.clone()), &Value::Int(1)) == Some(Ordering::Equal)),
                "isreal" => Value::Bool(true),
                "signbit" => Value::Bool(x.is_negative()),
                "precision" => Value::Int(b.prec as i64),
                "string" => Value::str(&show(b)),
                "exponent" => match parts(x) {
                    Some((_, m, k)) => Value::Int(m.bits() as i64 - 1 + k),
                    None => return Some(Err(it.err(format!("DomainError with {}:\nCannot be NaN, Inf or zero", show(b))))),
                },
                "hash" => crate::ints::fix(crate::dict::hash(&value(b.clone()), 0) as u128, crate::value::IW::U64),
                _ => return None,
            }));
        }
    };
    Some(Ok(value(cur(r))))
}

/// The value a `BigFloat` hashes as: the equal `Float64` or integer when there is one (so that
/// `big(1.5)` and `1.5` are the same `Dict` key, as in Julia), else its digits.
pub fn hash_key(b: &BF) -> Value {
    let f = to_f64(b);
    if cmp(&value(b.clone()), &Value::Float(f)) == Some(Ordering::Equal) || b.x.is_nan() {
        return Value::Float(f);
    }
    match to_big_exact(b) {
        Some(r) => crate::ints::big(r),
        None => Value::str(&show(b)),
    }
}

/// `big(π)`, `big(ℯ)` at the current precision (`_bigconst(:pi)`, from lowering).
pub fn constant(name: &str) -> Option<Value> {
    let p = wp(precision());
    let x = with_cc(|cc| match name {
        "pi" | "π" => Some(cc.pi(p, RM)),
        "ℯ" | "e" => Some(cc.e(p, RM)),
        _ => None,
    })?;
    Some(value(cur(x)))
}

fn is_bf_type(v: &Value) -> bool {
    matches!(v, Value::Type(t) if **t == Type::BigFloat)
}

/// Builtins with a `BigFloat` argument or the type (`None`: not one of these).
pub fn builtin(it: &mut Interp, name: &str, a: &[Value], _kw: &[(Sym, Value)]) -> Option<R> {
    Some(match (name, a) {
        ("precision", [t]) if is_bf_type(t) => Ok(Value::Int(precision() as i64)),
        ("setprecision", [t, n]) if is_bf_type(t) => match n.as_i64() {
            Some(k) if k >= 1 => {
                PREC.with(|p| p.set(k as usize));
                Ok(Value::Int(k))
            }
            _ => Err(it.err(format!("DomainError with {}:\n`precision` cannot be less than 1.", it.types.show(n)))),
        },
        ("eps", [t]) if is_bf_type(t) => Ok(value(BF { x: two_pow(1 - precision() as i64), prec: precision() })),
        ("parse" | "tryparse", [t, Value::Str(s)]) if is_bf_type(t) => match parse(s) {
            Some(x) => Ok(value(x)),
            None => Err(it.err(format!("ArgumentError: cannot parse \"{s}\" as BigFloat"))),
        },
        ("trunc" | "floor" | "ceil" | "round", [Value::Type(t), Value::BigFloat(b)]) => {
            let Some(Ok(r)) = unary(it, name, b) else { return None };
            if **t == Type::BigFloat {
                return Some(Ok(r));
            }
            let Value::BigFloat(r) = &r else { return None };
            match &**t {
                Type::Int64 | Type::Integer | Type::Signed => match to_big_exact(r).and_then(|i| i.to_i64()) {
                    Some(i) => Ok(Value::Int(i)),
                    None => Err(it.err(format!("InexactError: round(Int64, {})", show(b)))),
                },
                Type::Fix(_) | Type::BigInt => match to_big_exact(r) {
                    Some(i) => match crate::ints::convert_s(t, &crate::ints::big(i)) {
                        Ok(Some(v)) => Ok(v),
                        _ => Err(it.err(format!("InexactError: round({}, {})", it.types.type_name(t), show(b)))),
                    },
                    None => Err(it.err(format!("InexactError: round({}, {})", it.types.type_name(t), show(b)))),
                },
                Type::Float64 => Ok(Value::Float(to_f64(r))),
                _ => return None,
            }
        }
        ("float", [Value::Type(t)]) if **t == Type::BigInt => Ok(Value::Type(Rc::new(Type::BigFloat))),
        ("big", [Value::Type(t)]) if **t == Type::BigFloat => Ok(a[0].clone()),
        ("atan", [y, x]) if matches!(y, Value::BigFloat(_)) || matches!(x, Value::BigFloat(_)) => {
            let (y, x) = (of_value(y)?, of_value(x)?);
            let p = wp(precision());
            // atan(y / x), placed in the quadrant
            let r = with_cc(|cc| y.x.div(&x.x, p, RM).atan(p, RM, cc));
            let r = if x.x.is_negative() {
                let pi = with_cc(|cc| cc.pi(p, RM));
                if y.x.is_negative() { r.sub(&pi, p, RM) } else { r.add(&pi, p, RM) }
            } else {
                r
            };
            Ok(value(cur(r)))
        }
        _ => return None,
    })
}

/// `_bigconst(:pi)`
pub fn b_bigconst(it: &mut Interp, a: &[Value]) -> R {
    match a {
        [Value::Sym(s)] => constant(s).ok_or_else(|| it.err(format!("no BigFloat constant {s}"))),
        _ => Err(no_method(it, "_bigconst", a)),
    }
}

/// `big(x)` of a `Float64`.
pub fn big_float(x: f64) -> Value {
    value(cur(rounded(AF::from_f64(x, 64), precision())))
}

