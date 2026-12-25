//! Statistics, special functions and random numbers (built in, R-style).
use crate::builtins::{f64s, kwarg, nargs, no_method, pairwise_sum, to_f64, to_i64, Kw};
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R};
use crate::value::*;
use crate::specfun as sf;
use std::rc::Rc;

fn arr(v: Vec<f64>, dims: Vec<usize>) -> Value {
    Value::arr(Array { dims, data: ArrData::F64(v) })
}

// ------------------------------------------------------------------------- special functions

fn f2(it: &mut Interp, name: &str, a: &[Value]) -> Result<(f64, f64), Ctrl> {
    nargs(it, name, a, 2, 2)?;
    Ok((to_f64(it, &a[0])?, to_f64(it, &a[1])?))
}

macro_rules! sf2 {
    ($fname:ident, $name:expr, $f:expr) => {
        fn $fname(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
            let (x, y) = f2(it, $name, a)?;
            Ok(Value::Float($f(x, y)))
        }
    };
}
sf2!(b_beta, "beta", |x, y| crate::jmath::exp(sf::logbeta(x, y)));
sf2!(b_logbeta, "logbeta", sf::logbeta);
// xlogy(x, y) = x * log(y) (Julia: a negative y raises log's DomainError, also when x == 0)
fn xlog_domain(it: &mut Interp, a: &[Value], name: &str, f: &str, bound: f64) -> R {
    let (x, y) = f2(it, name, a)?;
    if y < bound {
        return Err(it.err(format!("DomainError with {}:\n{f} was called with an argument outside its real domain.", tuar_syntax::fmt::fmt_float(y))));
    }
    Ok(Value::Float(if f == "log" { sf::xlogy(x, y) } else { sf::xlog1py(x, y) }))
}
fn b_xlogy(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    xlog_domain(it, a, "xlogy", "log", 0.0)
}
fn b_xlog1py(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    xlog_domain(it, a, "xlog1py", "log1p", -1.0)
}

fn pair(p: (f64, f64)) -> Value {
    Value::tuple(vec![Value::Float(p.0), Value::Float(p.1)])
}

/// `gamma_inc(a, x)` → (P, Q)
fn b_gamma_inc(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "gamma_inc", a, 2, 3)?;
    let (s, x) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?);
    Ok(pair(sf::gamma_inc(s, x)))
}

/// `gamma_inc_inv(a, p, q)` → x
fn b_gamma_inc_inv(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "gamma_inc_inv", a, 3, 3)?;
    let (s, p, q) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?, to_f64(it, &a[2])?);
    Ok(Value::Float(sf::gamma_inc_inv(s, p, q)))
}

/// `beta_inc(a, b, x)` → (I, 1 - I)
fn b_beta_inc(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "beta_inc", a, 3, 4)?;
    let (p, q, x) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?, to_f64(it, &a[2])?);
    Ok(pair(sf::beta_inc(p, q, x)))
}

/// `beta_inc_inv(a, b, p[, q])` → (x, 1 - x)
fn b_beta_inc_inv(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "beta_inc_inv", a, 3, 4)?;
    let (s, t, p) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?, to_f64(it, &a[2])?);
    let q = if a.len() == 4 { to_f64(it, &a[3])? } else { 1.0 - p };
    let x = sf::beta_inc_inv(s, t, p, q);
    Ok(pair((x, 1.0 - x)))
}

fn b_copysign(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "copysign", a, 2, 2)?;
    let neg = match &a[1] {
        Value::Float(y) => y.is_sign_negative(),
        v => to_i64(it, v)? < 0,
    };
    match &a[0] {
        Value::Int(x) => Ok(Value::Int(if neg { -x.abs() } else { x.abs() })),
        v => {
            let x = to_f64(it, v)?;
            Ok(Value::Float(if neg { -x.abs() } else { x.abs() }))
        }
    }
}

fn b_signbit(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "signbit", a, 1, 1)?;
    Ok(Value::Bool(match &a[0] {
        Value::Float(y) => y.is_sign_negative(),
        v => to_i64(it, v)? < 0,
    }))
}

fn b_ifelse(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "ifelse", a, 3, 3)?;
    match a[0] {
        Value::Bool(c) => Ok(if c { a[1].clone() } else { a[2].clone() }),
        _ => Err(no_method(it, "ifelse", a)),
    }
}

fn b_nextfloat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "nextfloat", a, 1, 1)?;
    let x = to_f64(it, &a[0])?;
    Ok(Value::Float(if x.is_nan() || x == f64::INFINITY { x } else if x == 0.0 { f64::from_bits(1) } else if x > 0.0 { f64::from_bits(x.to_bits() + 1) } else { f64::from_bits(x.to_bits() - 1) }))
}

fn b_prevfloat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "prevfloat", a, 1, 1)?;
    let x = to_f64(it, &a[0])?;
    Ok(Value::Float(if x.is_nan() || x == f64::NEG_INFINITY { x } else if x == 0.0 { -f64::from_bits(1) } else if x > 0.0 { f64::from_bits(x.to_bits() - 1) } else { f64::from_bits(x.to_bits() + 1) }))
}

fn b_floatmin(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Float(f64::MIN_POSITIVE))
}

fn b_floatmax(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Float(f64::MAX))
}

/// `oftype(x, y)`: y converted to the type of x
fn b_oftype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "oftype", a, 2, 2)?;
    let t = type_of_simple(&a[0]);
    crate::builtins::convert_to(it, &t, a[1].clone())
}

/// `_check_dom(cond, name, value, condition)`: Distributions' `@check_args` (DomainError).
fn b_check_dom(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_check_dom", a, 4, 4)?;
    if matches!(a[0], Value::Bool(true)) {
        return Ok(Value::Nothing);
    }
    let msg = format!("{}: the condition {} is not satisfied.", it.types.print_str(&a[1]), it.types.print_str(&a[3]));
    let def = struct_def(it, "DomainError");
    let v = Value::Struct(Rc::new(StructVal { def, fields: vec![a[2].clone(), Value::str(&msg)] }));
    throw_value(it, v)
}

/// `_check_arg(cond, name, condition)`: Distributions' `@check_args` (ArgumentError).
fn b_check_arg(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_check_arg", a, 3, 3)?;
    if matches!(a[0], Value::Bool(true)) {
        return Ok(Value::Nothing);
    }
    let msg = format!("{}: the condition {} is not satisfied.", it.types.print_str(&a[1]), it.types.print_str(&a[2]));
    let def = struct_def(it, "ArgumentError");
    let v = Value::Struct(Rc::new(StructVal { def, fields: vec![Value::str(&msg)] }));
    throw_value(it, v)
}

fn throw_value(it: &mut Interp, v: Value) -> R {
    let mut args = vec![v];
    let fid = it.builtin_fid("throw");
    it.call_fid(fid, &mut args, &[], None)
}

fn b_leading_zeros(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "leading_zeros", a, 1, 1)?;
    Ok(Value::Int(to_i64(it, &a[0])?.leading_zeros() as i64))
}

fn b_trailing_zeros(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "trailing_zeros", a, 1, 1)?;
    Ok(Value::Int(to_i64(it, &a[0])?.trailing_zeros() as i64))
}

fn b_logabsgamma(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "logabsgamma", a, 1, 1)?;
    let (y, s) = sf::logabsgamma(to_f64(it, &a[0])?);
    Ok(Value::tuple(vec![Value::Float(y), Value::Int(s as i64)]))
}

fn b_logsumexp(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "logsumexp", a, 1, 1)?;
    let x = f64s(it, &a[0])?;
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if m.is_infinite() {
        return Ok(Value::Float(m));
    }
    Ok(Value::Float(m + x.iter().map(|v| (v - m).exp()).sum::<f64>().ln()))
}

fn b_softmax(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "softmax", a, 1, 1)?;
    let x = f64s(it, &a[0])?;
    let m = x.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let e: Vec<f64> = x.iter().map(|v| (v - m).exp()).collect();
    let s: f64 = e.iter().sum();
    let n = e.len();
    Ok(arr(e.into_iter().map(|v| v / s).collect(), vec![n]))
}

// ------------------------------------------------------------------------------ statistics

fn b_mean(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "mean", a, 1, 2)?;
    if a.len() == 2 {
        let f = a[0].clone();
        let vals = crate::builtins::values_of(it, &a[1])?;
        let mut s = Vec::with_capacity(vals.len());
        for v in vals {
            let y = it.call1(&f, v)?;
            s.push(to_f64(it, &y)?);
        }
        return Ok(Value::Float(pairwise_sum(&s) / s.len() as f64));
    }
    if let Some(d) = kwarg(kw, "dims") {
        let d = uz(to_i64(it, d)?);
        return by_dims(it, &a[0].clone(), d, |x| pairwise_sum(x) / x.len() as f64);
    }
    let mean = |x: &[f64]| if x.is_empty() { f64::NAN } else { pairwise_sum(x) / x.len() as f64 };
    if let Some(x) = f64_slice(&a[0]) {
        return Ok(Value::Float(mean(x)));
    }
    if let Some(v) = elementwise(it, &a[0].clone(), mean)? {
        return Ok(v);
    }
    let x = f64s(it, &a[0])?;
    Ok(Value::Float(mean(&x)))
}

/// For an array whose elements are numeric arrays of one shape (draws of a vector parameter):
/// the values at each position across the elements, and that shape. Julia's `mean`, `var` and
/// `std` work elementwise on these.
fn nested_columns(it: &mut Interp, v: &Value) -> Result<Option<(Vec<Vec<f64>>, Vec<usize>)>, Ctrl> {
    let Value::Arr(a) = v else { return Ok(None) };
    let ArrData::Any(d) = &a.data else { return Ok(None) };
    let Some(Value::Arr(first)) = d.first() else { return Ok(None) };
    let dims = first.dims.clone();
    let n: usize = dims.iter().product();
    let mut cols = vec![Vec::with_capacity(d.len()); n];
    for x in d.iter() {
        match x {
            Value::Arr(e) if e.dims == dims => {
                for (c, y) in cols.iter_mut().zip(f64s(it, x)?) {
                    c.push(y);
                }
            }
            _ => return Ok(None),
        }
    }
    Ok(Some((cols, dims)))
}

/// `f` applied to each position of an array of arrays (see `nested_columns`), or None.
fn elementwise(it: &mut Interp, v: &Value, f: impl Fn(&[f64]) -> f64) -> Result<Option<Value>, Ctrl> {
    Ok(nested_columns(it, v)?.map(|(cols, dims)| arr(cols.iter().map(|c| f(c)).collect(), dims)))
}

/// The elements of a Float64 array, borrowed (no copy).
fn f64_slice(v: &Value) -> Option<&[f64]> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Some(d),
            _ => None,
        },
        _ => None,
    }
}

fn by_dims(it: &mut Interp, v: &Value, dim: usize, f: impl Fn(&[f64]) -> f64) -> R {
    let Value::Arr(a) = v else { return Err(it.err("dims keyword needs a matrix")) };
    if a.dims.len() != 2 {
        return Err(it.err("dims keyword is only supported for matrices"));
    }
    let x = f64s(it, v)?;
    let (m, n) = (a.dims[0], a.dims[1]);
    if dim == 1 {
        let out: Vec<f64> = (0..n).map(|j| f(&x[j * m..(j + 1) * m])).collect();
        Ok(arr(out, vec![1, n]))
    } else {
        let out: Vec<f64> = (0..m).map(|i| f(&(0..n).map(|j| x[i + j * m]).collect::<Vec<_>>())).collect();
        Ok(arr(out, vec![m, 1]))
    }
}

pub fn variance(x: &[f64], corrected: bool) -> f64 {
    let n = x.len() as f64;
    let m = pairwise_sum(x) / n;
    let ss: f64 = x.iter().map(|v| (v - m) * (v - m)).sum();
    ss / if corrected { n - 1.0 } else { n }
}

fn corrected(kw: Kw) -> bool {
    !matches!(kwarg(kw, "corrected"), Some(Value::Bool(false)))
}

fn b_var(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "var", a, 1, 1)?;
    if let Some(d) = kwarg(kw, "dims") {
        let d = uz(to_i64(it, d)?);
        let cor = corrected(kw);
        return by_dims(it, &a[0].clone(), d, |x| variance(x, cor));
    }
    if let Some(x) = f64_slice(&a[0]) {
        return Ok(Value::Float(variance(x, corrected(kw))));
    }
    let cor = corrected(kw);
    if let Some(v) = elementwise(it, &a[0].clone(), |c| variance(c, cor))? {
        return Ok(v);
    }
    let x = f64s(it, &a[0])?;
    Ok(Value::Float(variance(&x, corrected(kw))))
}

fn b_std(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "std", a, 1, 1)?;
    if let Some(d) = kwarg(kw, "dims") {
        let d = uz(to_i64(it, d)?);
        let cor = corrected(kw);
        return by_dims(it, &a[0].clone(), d, |x| variance(x, cor).sqrt());
    }
    if let Some(x) = f64_slice(&a[0]) {
        return Ok(Value::Float(variance(x, corrected(kw)).sqrt()));
    }
    let cor = corrected(kw);
    if let Some(v) = elementwise(it, &a[0].clone(), |c| variance(c, cor).sqrt())? {
        return Ok(v);
    }
    let x = f64s(it, &a[0])?;
    Ok(Value::Float(variance(&x, corrected(kw)).sqrt()))
}

fn sorted_f64(mut x: Vec<f64>) -> Vec<f64> {
    x.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    x
}

/// Julia's default quantile (type 7, as R's default).
/// Statistics' `_quantile` (type 7: alpha = beta = 1), operation for operation.
pub fn quantile_sorted(x: &[f64], p: f64) -> f64 {
    let n = x.len();
    if n == 1 {
        return x[0];
    }
    let m = 1.0 + p * (1.0 - 1.0 - 1.0);
    let aleph = n as f64 * p + m;
    let j = (aleph.trunc() as i64).clamp(1, n as i64 - 1) as usize;
    let g = (aleph - j as f64).clamp(0.0, 1.0);
    let (a, b) = (x[j - 1], x[j]);
    // a ≈ b (isapprox with rtol = sqrt(eps)): a + γ(b - a), else (1 - γ)a + γb
    let close = a == b || (a - b).abs() <= 1.4901161193847656e-8 * a.abs().max(b.abs());
    if a.is_finite() && b.is_finite() && close { a + g * (b - a) } else { (1.0 - g) * a + g * b }
}

fn b_median(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "median", a, 1, 1)?;
    if let Some(d) = kwarg(kw, "dims") {
        let d = uz(to_i64(it, d)?);
        return by_dims(it, &a[0].clone(), d, |x| median(x.to_vec()));
    }
    let x = f64s(it, &a[0])?;
    if x.is_empty() {
        return Err(it.err("ArgumentError: median of an empty array is undefined"));
    }
    Ok(Value::Float(median(x)))
}

fn median(mut x: Vec<f64>) -> f64 {
    if x.is_empty() || x.iter().any(|v| v.is_nan()) {
        return f64::NAN;
    }
    // the two middle order statistics by selection (O(n)), then `quantile_sorted`'s formula
    let n = x.len();
    let h = (n - 1) as f64 * 0.5;
    let lo = h.floor() as usize;
    let (_, &mut xlo, right) = x.select_nth_unstable_by(lo, crate::builtins::isless_f64);
    let xhi = right.iter().copied().min_by(crate::builtins::isless_f64).unwrap_or(xlo);
    xlo + (h - lo as f64) * (xhi - xlo)
}

fn b_quantile(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "quantile", a, 2, 2)?;
    let x = sorted_f64(f64s(it, &a[0])?);
    if x.is_empty() {
        return Err(it.err("ArgumentError: empty data vector"));
    }
    match &a[1] {
        Value::Arr(_) | Value::Range(_) | Value::Tuple(_) => {
            let ps = f64s(it, &a[1])?;
            let n = ps.len();
            Ok(arr(ps.into_iter().map(|p| quantile_sorted(&x, p)).collect(), vec![n]))
        }
        p => {
            let p = to_f64(it, p)?;
            if !(0.0..=1.0).contains(&p) {
                return Err(it.err("ArgumentError: quantiles must be in [0, 1]"));
            }
            Ok(Value::Float(quantile_sorted(&x, p)))
        }
    }
}

/// `dims = 2` for `cov`/`cor` of a matrix: the rows are the variables, so work on the transpose.
fn rows_as_columns(it: &mut Interp, name: &str, a: &mut [Value], kw: Kw) -> Result<(), Ctrl> {
    let Some(d) = kwarg(kw, "dims") else { return Ok(()) };
    match to_i64(it, d)? {
        1 => Ok(()),
        2 => {
            let Value::Arr(m) = &a[0] else { return Err(no_method(it, name, a)) };
            if m.dims.len() != 2 {
                return Ok(());
            }
            let (r, c) = (m.dims[0], m.dims[1]);
            let x = f64s(it, &a[0])?;
            let mut t = vec![0.0; r * c];
            for i in 0..r {
                for j in 0..c {
                    t[j + i * c] = x[i + j * r];
                }
            }
            a[0] = arr(t, vec![c, r]);
            Ok(())
        }
        k => Err(it.err(format!("ArgumentError: {name}: dims must be 1 or 2, got {k}"))),
    }
}

fn b_cov(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "cov", a, 1, 2)?;
    if a.len() == 1 {
        rows_as_columns(it, "cov", a, kw)?;
        // covariance matrix of the columns of a matrix
        let Value::Arr(m) = &a[0] else { return Err(no_method(it, "cov", a)) };
        if m.dims.len() == 1 {
            let x = f64s(it, &a[0])?;
            return Ok(Value::Float(variance(&x, true)));
        }
        let x = f64s(it, &a[0])?;
        let (r, c) = (m.dims[0], m.dims[1]);
        let means: Vec<f64> = (0..c).map(|j| pairwise_sum(&x[j * r..(j + 1) * r]) / r as f64).collect();
        let mut out = vec![0.0; c * c];
        for i in 0..c {
            for j in 0..c {
                let s: f64 = (0..r).map(|k| (x[k + i * r] - means[i]) * (x[k + j * r] - means[j])).sum();
                out[i + j * c] = s / (r as f64 - 1.0);
            }
        }
        return Ok(arr(out, vec![c, c]));
    }
    let x = f64s(it, &a[0])?;
    let y = f64s(it, &a[1])?;
    if x.len() != y.len() {
        return Err(it.err("DimensionMismatch: inputs to cov must have the same length"));
    }
    let n = x.len() as f64;
    let (mx, my) = (pairwise_sum(&x) / n, pairwise_sum(&y) / n);
    Ok(Value::Float(x.iter().zip(&y).map(|(p, q)| (p - mx) * (q - my)).sum::<f64>() / (n - 1.0)))
}

fn b_cor(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "cor", a, 1, 2)?;
    if a.len() == 1 {
        rows_as_columns(it, "cor", a, kw)?;
        let c = b_cov(it, a, &[])?;
        let Value::Arr(m) = &c else { return Ok(Value::Float(1.0)) };
        let k = m.dims[0];
        let x = f64s(it, &c)?;
        let mut out = vec![0.0; k * k];
        for i in 0..k {
            for j in 0..k {
                out[i + j * k] = if i == j { 1.0 } else { x[i + j * k] / (x[i + i * k] * x[j + j * k]).sqrt() };
            }
        }
        return Ok(arr(out, vec![k, k]));
    }
    let x = f64s(it, &a[0])?;
    let y = f64s(it, &a[1])?;
    let c = b_cov(it, a, &[])?.as_f64().unwrap();
    Ok(Value::Float(c / (variance(&x, true) * variance(&y, true)).sqrt()))
}

// ----------------------------------------------------------------------------------- random
//
// All draws go through `it.rng` (Julia 1.11's algorithms, see rng.rs). An explicit generator
// argument (`rand(rng, ...)`, `Xoshiro(seed)`) is swapped into `it.rng` for the call.

fn struct_def(it: &Interp, name: &str) -> u32 {
    match it.global_value(name) {
        Some(Value::Type(t)) => match **t {
            Type::Struct(id) => id,
            _ => u32::MAX,
        },
        _ => u32::MAX,
    }
}

fn xoshiro_state(m: &StructVal) -> crate::rng::Xoshiro {
    let w = |k: usize| match m.fields[k] {
        Value::Int(i) => i as u64,
        _ => 0,
    };
    crate::rng::Xoshiro { s: [w(0), w(1), w(2), w(3)] }
}

/// `rand(rng)`: the next Float64 in [0, 1) of the generator `m`.
pub fn xoshiro_f64(m: &std::cell::RefCell<StructVal>) -> f64 {
    let mut m = m.borrow_mut();
    let mut st = xoshiro_state(&m);
    let x = st.next_f64();
    for (f, s) in m.fields.iter_mut().zip(st.s) {
        *f = Value::Int(s as i64);
    }
    x
}

fn xoshiro_value(it: &Interp, r: &crate::rng::Xoshiro) -> Value {
    let def = struct_def(it, "Xoshiro");
    let fields = r.s.iter().map(|x| Value::Int(*x as i64)).collect();
    Value::MStruct(Rc::new(std::cell::RefCell::new(StructVal { def, fields })))
}

/// Run `f` with the generator given as the first argument (removed from `a`), if any.
fn with_rng(it: &mut Interp, a: &mut Vec<Value>, kw: Kw, f: fn(&mut Interp, &mut Vec<Value>, Kw) -> R) -> R {
    match a.first() {
        Some(Value::MStruct(m)) if m.borrow().def == struct_def(it, "Xoshiro") => {
            let m = m.clone();
            a.remove(0);
            let st = xoshiro_state(&m.borrow());
            let saved = std::mem::replace(&mut it.rng, st);
            let r = f(it, a, kw);
            let st = std::mem::replace(&mut it.rng, saved);
            m.borrow_mut().fields = st.s.iter().map(|x| Value::Int(*x as i64)).collect();
            r
        }
        Some(Value::Struct(s)) if s.def == struct_def(it, "TaskLocalRNG") => {
            a.remove(0);
            f(it, a, kw)
        }
        _ => f(it, a, kw),
    }
}

macro_rules! rng_builtin {
    ($name:ident, $imp:ident) => {
        fn $name(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
            with_rng(it, a, kw, $imp)
        }
    };
}
/// `seed!([rng, ]seed)`: the first argument stays what it is (the call is in-out: it is written back).
fn b_seed(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let first = a.first().cloned();
    let r = with_rng(it, a, kw, seed_impl)?;
    if let Some(v) = first {
        a.clear();
        a.push(v);
    }
    Ok(r)
}
rng_builtin!(b_rand, rand_impl);
rng_builtin!(b_randn, randn_impl);
rng_builtin!(b_randexp, randexp_impl);
rng_builtin!(b_randperm, randperm_impl);
rng_builtin!(b_shuffle, shuffle_impl);

fn random_seed(it: &Interp) -> i64 {
    let t = crate::clock::since_epoch().map(|d| d.as_nanos() as u64).unwrap_or(0);
    (t ^ (it.start.elapsed().as_nanos() as u64).rotate_left(32)) as i64 & i64::MAX
}

fn seed_impl(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "seed!", a, 0, 1)?;
    let s = match a.first() {
        Some(v) => to_i64(it, v)?,
        None => random_seed(it),
    };
    it.rng = crate::rng::Xoshiro::from_seed(s);
    Ok(Value::Nothing)
}

/// `Xoshiro(seed)` / `Xoshiro()`
fn b_xoshiro(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "Xoshiro", a, 0, 1)?;
    let s = match a.first() {
        // (an unsigned seed: its bits)
        Some(Value::Fix(b, _)) => b.get() as i64,
        Some(v) => to_i64(it, v)?,
        None => random_seed(it),
    };
    Ok(xoshiro_value(it, &crate::rng::Xoshiro::from_seed(s)))
}

fn b_task_local_rng(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "TaskLocalRNG", a, 0, 0)?;
    Ok(Value::Struct(Rc::new(StructVal { def: struct_def(it, "TaskLocalRNG"), fields: vec![] })))
}

fn b_copy_rng(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.first() {
        Some(Value::MStruct(m)) if m.borrow().def == struct_def(it, "Xoshiro") => {
            let st = xoshiro_state(&m.borrow());
            Ok(xoshiro_value(it, &st))
        }
        Some(Value::Struct(s)) if s.def == struct_def(it, "TaskLocalRNG") => Ok(xoshiro_value(it, &it.rng.clone())),
        _ => Err(no_method(it, "copy", a)),
    }
}

/// Shape of the result: `None` for a scalar.
fn rand_dims(it: &Interp, a: &[Value]) -> Result<Option<Vec<usize>>, Ctrl> {
    if a.is_empty() {
        return Ok(None);
    }
    Ok(Some(crate::builtins::dims_from(it, a)?))
}

fn draw_index(it: &mut Interp, n: usize) -> Result<usize, Ctrl> {
    Ok(draw_below(it, n as u64)? as usize)
}

fn draw_below(it: &mut Interp, n: u64) -> Result<u64, Ctrl> {
    if n == 0 {
        return Err(it.err("ArgumentError: collection must be non-empty"));
    }
    Ok(it.rng.below(n))
}

fn rand_impl(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let first = match a.first() {
        None => return Ok(Value::Float(it.rng.next_f64())),
        Some(v) => v.clone(),
    };
    match first {
        Value::Type(t) => {
            let dims = rand_dims(it, &a[1..])?;
            let n = dims.as_ref().map_or(1, |d| d.iter().product());
            let data = match *t {
                Type::Float64 => match dims {
                    None => return Ok(Value::Float(it.rng.next_f64())),
                    Some(_) => ArrData::F64(it.rng.fill_f64(n)),
                },
                Type::Bool => match dims {
                    None => return Ok(Value::Bool(it.rng.next_bool())),
                    Some(_) => ArrData::Bool(it.rng.fill_bool(n)),
                },
                Type::Int64 => match dims {
                    None => return Ok(Value::Int(it.rng.next_u64() as i64)),
                    Some(_) => {
                        let mut w = vec![0u64; n];
                        it.rng.fill_u64(&mut w);
                        ArrData::I64(w.into_iter().map(|x| x as i64).collect())
                    }
                },
                // `rand(UInt)`, `rand(Int8)`: uniform over the type's bits
                Type::Fix(w) if dims.is_none() => {
                    let x = ((it.rng.next_u64() as u128) << 64) | it.rng.next_u64() as u128;
                    return Ok(crate::ints::fix(x, w));
                }
                Type::Fix(w) => {
                    let mut vals = Vec::with_capacity(n);
                    for _ in 0..n {
                        let x = ((it.rng.next_u64() as u128) << 64) | it.rng.next_u64() as u128;
                        vals.push(crate::ints::fix(x, w));
                    }
                    return Ok(Value::arr(crate::builtins::typed_array(it, &t, vals, dims.unwrap())?));
                }
                _ => return Err(no_method(it, "rand", a)),
            };
            Ok(Value::arr(Array { dims: dims.unwrap(), data }))
        }
        Value::Int(_) => {
            let dims = crate::builtins::dims_from(it, a)?;
            let n = dims.iter().product();
            Ok(arr(it.rng.fill_f64(n), dims))
        }
        Value::Range(r) => {
            let dims = rand_dims(it, &a[1..])?;
            let len = r.count() as u64;
            let pick = |it: &mut Interp| -> R {
                Ok(match *r {
                    Range::Int { start, step, .. } => {
                        let k = draw_below(it, len)? as i64;
                        Value::Int(start.wrapping_add(step.wrapping_mul(k)))
                    }
                    _ => {
                        let k = draw_below(it, len)? as i64;
                        r.at(k)
                    }
                })
            };
            match dims {
                None => pick(it),
                Some(dims) => {
                    let n: usize = dims.iter().product();
                    let mut vals = Vec::with_capacity(n);
                    for _ in 0..n {
                        vals.push(pick(it)?);
                    }
                    let data = match r.as_ref() {
                        Range::Int { .. } => ArrData::I64(vals.iter().map(|v| v.as_i64().unwrap()).collect()),
                        _ => ArrData::F64(vals.iter().map(|v| v.as_f64().unwrap()).collect()),
                    };
                    Ok(Value::arr(Array { dims, data }))
                }
            }
        }
        Value::Str(s) => {
            // Julia picks a random code unit and retries until it starts a character
            let dims = rand_dims(it, &a[1..])?;
            let pick = |it: &mut Interp| -> R {
                loop {
                    let k = draw_index(it, s.len())?;
                    if s.is_char_boundary(k) {
                        return Ok(Value::Char(s[k..].chars().next().unwrap()));
                    }
                }
            };
            match dims {
                None => pick(it),
                Some(dims) => {
                    let n: usize = dims.iter().product();
                    let mut vals = Vec::with_capacity(n);
                    for _ in 0..n {
                        vals.push(pick(it)?);
                    }
                    Ok(Value::arr(Array { dims, data: ArrData::Any(vals.into()) }))
                }
            }
        }
        coll @ (Value::Arr(_) | Value::Tuple(_)) => {
            let dims = rand_dims(it, &a[1..])?;
            let pick = |it: &mut Interp, coll: &Value| -> R {
                match coll {
                    Value::Arr(x) => {
                        let k = draw_index(it, x.len())?;
                        Ok(x.get(k))
                    }
                    Value::Tuple(t) => {
                        let k = draw_index(it, t.len())?;
                        Ok(t[k].clone())
                    }
                    _ => unreachable!(),
                }
            };
            match dims {
                None => pick(it, &coll),
                Some(dims) => {
                    let n: usize = dims.iter().product();
                    let mut vals = Vec::with_capacity(n);
                    for _ in 0..n {
                        vals.push(pick(it, &coll)?);
                    }
                    let data = match &coll {
                        Value::Arr(x) => match &x.data {
                            ArrData::F64(_) => ArrData::F64(vals.iter().map(|v| v.as_f64().unwrap()).collect()),
                            ArrData::I64(_) => ArrData::I64(vals.iter().map(|v| v.as_i64().unwrap()).collect()),
                            ArrData::Bool(_) => ArrData::Bool(vals.iter().map(|v| matches!(v, Value::Bool(true))).collect()),
                            ArrData::Any(d) => ArrData::Any(d.with(vals)),
                            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
                        },
                        _ => return Ok(Value::arr(Array::from_values(vals, dims))),
                    };
                    Ok(Value::arr(Array { dims, data }))
                }
            }
        }
        _ => Err(no_method(it, "rand", a)),
    }
}

/// `randn([Float64,] dims...)` and `randexp(...)`
fn float_draws(it: &mut Interp, name: &str, a: &mut Vec<Value>, one: fn(&mut crate::rng::Xoshiro) -> f64, many: fn(&mut crate::rng::Xoshiro, usize) -> Vec<f64>) -> R {
    let rest = match a.first() {
        Some(Value::Type(t)) if **t == Type::Float64 => &a[1..],
        Some(Value::Type(_)) => return Err(no_method(it, name, a)),
        _ => &a[..],
    };
    match rand_dims(it, rest)? {
        None => Ok(Value::Float(one(&mut it.rng))),
        Some(dims) => {
            let n = dims.iter().product();
            Ok(arr(many(&mut it.rng, n), dims))
        }
    }
}

fn randn_impl(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    float_draws(it, "randn", a, crate::rng::Xoshiro::normal, crate::rng::Xoshiro::fill_normal)
}

fn randexp_impl(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    float_draws(it, "randexp", a, crate::rng::Xoshiro::exp, crate::rng::Xoshiro::fill_exp)
}

fn randperm_impl(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "randperm", a, 1, 1)?;
    let n = to_i64(it, &a[0])?;
    if n < 0 {
        return Err(it.err(format!("ArgumentError: invalid Array dimensions")));
    }
    Ok(Value::arr(Array::vec_i64(it.rng.randperm(uz(n)))))
}

fn shuffled(it: &mut Interp, v: &Value) -> R {
    match v {
        Value::Arr(x) => {
            let mut x = (**x).clone();
            match &mut x.data {
                ArrData::F64(d) => it.rng.shuffle(d),
                ArrData::I64(d) => it.rng.shuffle(d),
                ArrData::Bool(d) => it.rng.shuffle_bool(d),
                ArrData::Any(d) => it.rng.shuffle(d),
                ArrData::Gpu(_) => unreachable!("an array on the GPU"),
            }
            Ok(Value::arr(x))
        }
        Value::Range(r) => {
            let mut vals: Vec<Value> = (0..r.len()).map(|i| r.get(i)).collect();
            it.rng.shuffle(&mut vals);
            let n = vals.len();
            Ok(Value::arr(Array::from_values(vals, vec![n])))
        }
        _ => Err(no_method(it, "shuffle", std::slice::from_ref(v))),
    }
}

fn shuffle_impl(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "shuffle", a, 1, 1)?;
    shuffled(it, &a[0])
}

/// `shuffle!(v)`: in-out (the caller's variable gets the shuffled vector).
fn b_shuffle_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "shuffle!", a, 1, 1)?;
    if !matches!(a[0], Value::Arr(_)) {
        return Err(no_method(it, "shuffle!", a));
    }
    let r = shuffled(it, &a[0])?;
    a[0] = r.clone();
    Ok(r)
}

/// `rand!(A)`, `randn!(A)`, `randexp!(A)`: in-out, refill a Float64 array (or Bool/Int for rand!).
fn refill(it: &mut Interp, name: &str, a: &mut Vec<Value>, many: fn(&mut crate::rng::Xoshiro, usize) -> Vec<f64>) -> R {
    nargs(it, name, a, 1, 1)?;
    let Value::Arr(x) = &a[0] else { return Err(no_method(it, name, a)) };
    let dims = x.dims.clone();
    let n = x.len();
    let data = match (&x.data, name) {
        (ArrData::F64(_), _) => ArrData::F64(many(&mut it.rng, n)),
        (ArrData::Bool(_), "rand!") => ArrData::Bool(it.rng.fill_bool(n)),
        (ArrData::I64(_), "rand!") => {
            let mut w = vec![0u64; n];
            it.rng.fill_u64(&mut w);
            ArrData::I64(w.into_iter().map(|x| x as i64).collect())
        }
        _ => return Err(no_method(it, name, a)),
    };
    let r = Value::arr(Array { dims, data });
    a[0] = r.clone();
    Ok(r)
}

fn b_rand_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    refill(it, "rand!", a, crate::rng::Xoshiro::fill_f64)
}
fn b_randn_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    refill(it, "randn!", a, crate::rng::Xoshiro::fill_normal)
}
fn b_randexp_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    refill(it, "randexp!", a, crate::rng::Xoshiro::fill_exp)
}

/// `f!(rng, A)` with the array first (the lowering puts first the argument that changes).
fn array_first(it: &mut Interp, a: &mut Vec<Value>, kw: Kw, f: fn(&mut Interp, &mut Vec<Value>, Kw) -> R) -> R {
    a.swap(0, 1);
    let r = with_rng(it, a, kw, f)?;
    match a.first_mut() {
        Some(x) => *x = r.clone(),
        None => a.push(r.clone()),
    }
    Ok(r)
}
fn b_shuffle_first(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    array_first(it, a, kw, b_shuffle_inplace)
}
fn b_rand_first(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    array_first(it, a, kw, b_rand_inplace)
}
fn b_randn_first(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    array_first(it, a, kw, b_randn_inplace)
}
fn b_randexp_first(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    array_first(it, a, kw, b_randexp_inplace)
}

fn register_rng_types(it: &mut Interp) {
    let aid = it.types.abstracts.len() as u32;
    it.types.abstracts.push(AbstractDef { name: Rc::from("AbstractRNG"), supertype: None, ctor: None });
    it.set_global("AbstractRNG", Value::Type(Rc::new(Type::Abstract(aid))));
    let sid = it.types.structs.len() as u32;
    let ctor = it.def_builtin("Xoshiro", b_xoshiro);
    let fields = ["s0", "s1", "s2", "s3"].iter().map(|f| Rc::from(*f)).collect();
    it.types.structs.push(StructDef { name: Rc::from("Xoshiro"), fields, types: vec![Type::Int64; 4], mutable: true, supertype: Some(aid), ctor, newf: ctor });
    it.set_global("Xoshiro", Value::Type(Rc::new(Type::Struct(sid))));
    // Tuar has one seeded generator: code that asks for these gets it (other numbers than in Julia)
    it.set_global("MersenneTwister", Value::Type(Rc::new(Type::Struct(sid))));
    it.set_global("StableRNG", Value::Type(Rc::new(Type::Struct(sid))));
    let tid = it.types.structs.len() as u32;
    let tctor = it.def_builtin("TaskLocalRNG", b_task_local_rng);
    it.types.structs.push(StructDef { name: Rc::from("TaskLocalRNG"), fields: vec![], types: vec![], mutable: false, supertype: Some(aid), ctor: tctor, newf: tctor });
    // compiled code passes the (field-less) default generator around for free
    crate::tier::set_struct_layout(tid, Some(vec![]));
    it.set_global("TaskLocalRNG", Value::Type(Rc::new(Type::Struct(tid))));
    it.def_builtin("default_rng", b_task_local_rng);
    it.def_builtin("_copy_rng", b_copy_rng);
}

pub fn register(it: &mut Interp) {
    let table: &[(&str, crate::interp::Builtin)] = &[
        ("beta", b_beta),
        ("logbeta", b_logbeta),
        ("xlogy", b_xlogy),
        ("xlog1py", b_xlog1py),
        ("gamma_inc", b_gamma_inc),
        ("gamma_inc_inv", b_gamma_inc_inv),
        ("beta_inc", b_beta_inc),
        ("beta_inc_inv", b_beta_inc_inv),
        ("logabsgamma", b_logabsgamma),
        ("copysign", b_copysign),
        ("leading_zeros", b_leading_zeros),
        ("_check_dom", b_check_dom),
        ("_check_arg", b_check_arg),
        ("trailing_zeros", b_trailing_zeros),
        ("signbit", b_signbit),
        ("ifelse", b_ifelse),
        ("nextfloat", b_nextfloat),
        ("prevfloat", b_prevfloat),
        ("floatmin", b_floatmin),
        ("floatmax", b_floatmax),
        ("oftype", b_oftype),
        ("logsumexp", b_logsumexp),
        ("softmax", b_softmax),
        ("mean", b_mean),
        ("var", b_var),
        ("std", b_std),
        ("median", b_median),
        ("quantile", b_quantile),
        ("cov", b_cov),
        ("cor", b_cor),
        ("seed!", b_seed),
        ("rand", b_rand),
        ("randn", b_randn),
        ("randexp", b_randexp),
        ("randperm", b_randperm),
        ("shuffle", b_shuffle),
        ("shuffle!", b_shuffle_inplace),
        ("rand!", b_rand_inplace),
        ("randn!", b_randn_inplace),
        ("randexp!", b_randexp_inplace),
        ("#shuffle!", b_shuffle_first),
        ("#rand!", b_rand_first),
        ("#randn!", b_randn_first),
        ("#randexp!", b_randexp_first),
    ];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }
    register_rng_types(it);
    let _ = Rc::<str>::from("");
}
