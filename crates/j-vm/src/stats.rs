//! Statistics, special functions and random numbers (built in, R-style).
use crate::builtins::{f64s, kwarg, nargs, no_method, pairwise_sum, to_f64, to_i64, Kw};
use crate::interp::{Ctrl, Interp, R};
use crate::value::*;
use std::rc::Rc;

fn arr(v: Vec<f64>, dims: Vec<usize>) -> Value {
    Value::arr(Array { dims, data: ArrData::F64(v) })
}

// ------------------------------------------------------------------------- special functions

fn sf1(it: &mut Interp, name: &str, a: &[Value], f: fn(f64) -> f64) -> R {
    nargs(it, name, a, 1, 1)?;
    let x = to_f64(it, &a[0])?;
    Ok(Value::Float(f(x)))
}

macro_rules! sf {
    ($fname:ident, $name:expr, $f:expr) => {
        fn $fname(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
            sf1(it, $name, a, $f)
        }
    };
}
sf!(b_gamma, "gamma", libm::tgamma);
sf!(b_loggamma, "loggamma", |x| libm::lgamma(x));
sf!(b_erf, "erf", libm::erf);
sf!(b_erfc, "erfc", libm::erfc);
sf!(b_logistic, "logistic", |x| 1.0 / (1.0 + (-x).exp()));
sf!(b_logit, "logit", |p| (p / (1.0 - p)).ln());
sf!(b_log1pexp, "log1pexp", |x| if x > 33.3 { x } else { x.exp().ln_1p() });
sf!(b_erfinv, "erfinv", erfinv);

fn b_beta(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "beta", a, 2, 2)?;
    let (x, y) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?);
    Ok(Value::Float((libm::lgamma(x) + libm::lgamma(y) - libm::lgamma(x + y)).exp()))
}

fn b_logbeta(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "logbeta", a, 2, 2)?;
    let (x, y) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?);
    Ok(Value::Float(libm::lgamma(x) + libm::lgamma(y) - libm::lgamma(x + y)))
}

/// Inverse error function (Giles 2010, refined with two Newton steps).
pub fn erfinv(x: f64) -> f64 {
    if !(-1.0..=1.0).contains(&x) {
        return f64::NAN;
    }
    if x == 1.0 {
        return f64::INFINITY;
    }
    if x == -1.0 {
        return f64::NEG_INFINITY;
    }
    let w = -((1.0 - x) * (1.0 + x)).ln();
    let mut p;
    if w < 6.25 {
        let w = w - 3.125;
        p = -3.6444120640178196996e-21;
        for c in [
            -1.685059138182016589e-19, 1.2858480715256400167e-18, 1.115787767802518096e-17, -1.333171662854620906e-16,
            2.0972767875968561637e-17, 6.6376381343583238325e-15, -4.0545662729752068639e-14, -8.1519341976054721522e-14,
            2.6335093153082322977e-12, -1.2975133253453532498e-11, -5.4154120542946279317e-11, 1.051212273321532285e-09,
            -4.1126339803469836976e-09, -2.9070369957882005086e-08, 4.2347877827932403518e-07, -1.3654692000834678645e-06,
            -1.3882523362786468719e-05, 0.0001867342080340571352, -0.00074070253416626697512, -0.0060336708714301490533,
            0.24015818242558961693, 1.6536545626831027356,
        ] {
            p = c + p * w;
        }
    } else if w < 16.0 {
        let w = w.sqrt() - 3.25;
        p = 2.2137376921775787049e-09;
        for c in [
            9.0756561938885390979e-08, -2.7517406297064545428e-07, 1.8239629214389227755e-08, 1.5027403968909827627e-06,
            -4.013867526981545969e-06, 2.9234449089955446044e-06, 1.2475304481671778723e-05, -4.7318229009055733981e-05,
            6.8284851459573175448e-05, 2.4031110387097893999e-05, -0.0003550375203628474796, 0.00095328937973738049703,
            -0.0016882755560235047313, 0.0024914420961078508066, -0.0037512085075692412107, 0.005370914553590063617,
            1.0052589676941592334, 3.0838856104922207635,
        ] {
            p = c + p * w;
        }
    } else {
        let w = w.sqrt() - 5.0;
        p = -2.7109920616438573243e-11;
        for c in [
            -2.5556418169965252055e-10, 1.5076572693500548083e-09, -3.7894654401267369937e-09, 7.6157012080783393804e-09,
            -1.4960026627149240478e-08, 2.9147953450901080826e-08, -6.7711997758452339498e-08, 2.2900482228026654717e-07,
            -9.9298272942317002539e-07, 4.5260625972231537039e-06, -1.9681778105531670567e-05, 7.5995277030017761139e-05,
            -0.00021503011930044477347, -0.00013871931833623122026, 1.0103004648645343977, 4.8499064014085844221,
        ] {
            p = c + p * w;
        }
    }
    let mut y = p * x;
    // Newton refinement
    for _ in 0..2 {
        let err = libm::erf(y) - x;
        y -= err / (2.0 / std::f64::consts::PI.sqrt() * (-y * y).exp());
    }
    y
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
        let d = to_i64(it, d)? as usize;
        return by_dims(it, &a[0].clone(), d, |x| pairwise_sum(x) / x.len() as f64);
    }
    let mean = |x: &[f64]| if x.is_empty() { f64::NAN } else { pairwise_sum(x) / x.len() as f64 };
    if let Some(x) = f64_slice(&a[0]) {
        return Ok(Value::Float(mean(x)));
    }
    let x = f64s(it, &a[0])?;
    Ok(Value::Float(mean(&x)))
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

fn by_dims(it: &mut Interp, v: &Value, dim: usize, f: fn(&[f64]) -> f64) -> R {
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
        let d = to_i64(it, d)? as usize;
        return by_dims(it, &a[0].clone(), d, |x| variance(x, true));
    }
    if let Some(x) = f64_slice(&a[0]) {
        return Ok(Value::Float(variance(x, corrected(kw))));
    }
    let x = f64s(it, &a[0])?;
    Ok(Value::Float(variance(&x, corrected(kw))))
}

fn b_std(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "std", a, 1, 1)?;
    if let Some(d) = kwarg(kw, "dims") {
        let d = to_i64(it, d)? as usize;
        return by_dims(it, &a[0].clone(), d, |x| variance(x, true).sqrt());
    }
    if let Some(x) = f64_slice(&a[0]) {
        return Ok(Value::Float(variance(x, corrected(kw)).sqrt()));
    }
    let x = f64s(it, &a[0])?;
    Ok(Value::Float(variance(&x, corrected(kw)).sqrt()))
}

fn sorted_f64(mut x: Vec<f64>) -> Vec<f64> {
    x.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    x
}

/// Julia's default quantile (type 7, as R's default).
pub fn quantile_sorted(x: &[f64], p: f64) -> f64 {
    let n = x.len();
    if n == 1 {
        return x[0];
    }
    let h = (n - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    x[lo] + (h - lo as f64) * (x[hi] - x[lo])
}

fn b_median(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "median", a, 1, 1)?;
    let mut x = f64s(it, &a[0])?;
    if x.is_empty() {
        return Err(it.err("ArgumentError: median of an empty array is undefined"));
    }
    if x.iter().any(|v| v.is_nan()) {
        return Ok(Value::Float(f64::NAN));
    }
    // the two middle order statistics by selection (O(n)), then `quantile_sorted`'s formula
    let n = x.len();
    let h = (n - 1) as f64 * 0.5;
    let lo = h.floor() as usize;
    let (_, &mut xlo, right) = x.select_nth_unstable_by(lo, crate::builtins::isless_f64);
    let xhi = right.iter().copied().min_by(crate::builtins::isless_f64).unwrap_or(xlo);
    Ok(Value::Float(xlo + (h - lo as f64) * (xhi - xlo)))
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

fn b_cov(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "cov", a, 1, 2)?;
    if a.len() == 1 {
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

fn b_cor(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "cor", a, 1, 2)?;
    if a.len() == 1 {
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
rng_builtin!(b_seed, seed_impl);
rng_builtin!(b_rand, rand_impl);
rng_builtin!(b_randn, randn_impl);
rng_builtin!(b_randexp, randexp_impl);
rng_builtin!(b_randperm, randperm_impl);
rng_builtin!(b_shuffle, shuffle_impl);

fn random_seed(it: &Interp) -> i64 {
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0);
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
    if n == 0 {
        return Err(it.err("ArgumentError: collection must be non-empty"));
    }
    Ok(it.rng.below(n as u64) as usize)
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
            let len = r.len();
            let mut pick = |it: &mut Interp| -> R {
                Ok(match *r {
                    Range::Int { start, step, .. } => {
                        let k = draw_index(it, len)? as i64;
                        Value::Int(start.wrapping_add(step.wrapping_mul(k)))
                    }
                    _ => {
                        let k = draw_index(it, len)?;
                        r.get(k)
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
            let mut pick = |it: &mut Interp| -> R {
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
                    Ok(Value::arr(Array { dims, data: ArrData::Any(vals) }))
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
                            ArrData::Any(_) => ArrData::Any(vals),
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
    Ok(Value::arr(Array::vec_i64(it.rng.randperm(n as usize))))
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

fn register_rng_types(it: &mut Interp) {
    let aid = it.types.abstracts.len() as u32;
    it.types.abstracts.push(AbstractDef { name: Rc::from("AbstractRNG"), supertype: None });
    it.set_global("AbstractRNG", Value::Type(Rc::new(Type::Abstract(aid))));
    let sid = it.types.structs.len() as u32;
    let ctor = it.def_builtin("Xoshiro", b_xoshiro);
    let fields = ["s0", "s1", "s2", "s3"].iter().map(|f| Rc::from(*f)).collect();
    it.types.structs.push(StructDef { name: Rc::from("Xoshiro"), fields, types: vec![Type::Int64; 4], mutable: true, supertype: Some(aid), ctor });
    it.set_global("Xoshiro", Value::Type(Rc::new(Type::Struct(sid))));
    let tid = it.types.structs.len() as u32;
    let tctor = it.def_builtin("TaskLocalRNG", b_task_local_rng);
    it.types.structs.push(StructDef { name: Rc::from("TaskLocalRNG"), fields: vec![], types: vec![], mutable: false, supertype: Some(aid), ctor: tctor });
    it.set_global("TaskLocalRNG", Value::Type(Rc::new(Type::Struct(tid))));
    it.def_builtin("default_rng", b_task_local_rng);
    it.def_builtin("_copy_rng", b_copy_rng);
}

pub fn register(it: &mut Interp) {
    let table: &[(&str, crate::interp::Builtin)] = &[
        ("gamma", b_gamma),
        ("loggamma", b_loggamma),
        ("lgamma", b_loggamma),
        ("beta", b_beta),
        ("logbeta", b_logbeta),
        ("erf", b_erf),
        ("erfc", b_erfc),
        ("erfinv", b_erfinv),
        ("logistic", b_logistic),
        ("logit", b_logit),
        ("log1pexp", b_log1pexp),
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
    ];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }
    register_rng_types(it);
    let _ = Rc::<str>::from("");
}
