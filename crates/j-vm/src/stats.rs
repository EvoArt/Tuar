//! Statistics, special functions and random numbers (built in, R-style).
use crate::builtins::{f64s, kwarg, nargs, no_method, pairwise_sum, to_f64, to_i64, Kw};
use crate::interp::{Interp, R};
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

fn b_seed(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "seed!", a, 0, 1)?;
    let s = match a.first() {
        Some(v) => to_i64(it, v)? as u64,
        None => it.start.elapsed().as_nanos() as u64,
    };
    it.rng = crate::rng::Xoshiro::seed(s);
    Ok(Value::Nothing)
}

fn b_rand(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    // rand(), rand(n...), rand(Float64, n...), rand(collection[, n...])
    match a.first().cloned() {
        None => Ok(Value::Float(it.rng.next_f64())),
        Some(Value::Type(t)) if *t == Type::Float64 => {
            let dims = crate::builtins::dims_from(it, &a[1..])?;
            if dims.is_empty() {
                return Ok(Value::Float(it.rng.next_f64()));
            }
            let n: usize = dims.iter().product();
            let v: Vec<f64> = (0..n).map(|_| it.rng.next_f64()).collect();
            Ok(arr(v, dims))
        }
        Some(Value::Type(t)) if *t == Type::Bool => Ok(Value::Bool(it.rng.next_u64() & 1 == 1)),
        Some(Value::Int(_)) | Some(Value::Tuple(_)) => {
            let dims = crate::builtins::dims_from(it, a)?;
            let n: usize = dims.iter().product();
            let v: Vec<f64> = (0..n).map(|_| it.rng.next_f64()).collect();
            Ok(arr(v, dims))
        }
        Some(Value::Range(r)) => {
            let dims = crate::builtins::dims_from(it, &a[1..])?;
            let pick = |it: &mut Interp| -> Value {
                match *r {
                    Range::Int { start, step, .. } => {
                        let k = it.rng.range_i64(0, r.len() as i64 - 1);
                        Value::Int(start + step * k)
                    }
                    _ => r.get(it.rng.range_i64(0, r.len() as i64 - 1) as usize),
                }
            };
            if r.len() == 0 {
                return Err(it.err("ArgumentError: collection must be non-empty"));
            }
            if dims.is_empty() {
                return Ok(pick(it));
            }
            let n: usize = dims.iter().product();
            let vals: Vec<Value> = (0..n).map(|_| pick(it)).collect();
            Ok(Value::arr(Array::from_values(vals, dims)))
        }
        Some(coll @ (Value::Arr(_) | Value::Str(_))) => {
            let vals = crate::builtins::values_of(it, &coll)?;
            if vals.is_empty() {
                return Err(it.err("ArgumentError: collection must be non-empty"));
            }
            let dims = crate::builtins::dims_from(it, &a[1..])?;
            if dims.is_empty() {
                let k = it.rng.range_i64(0, vals.len() as i64 - 1) as usize;
                return Ok(vals[k].clone());
            }
            let n: usize = dims.iter().product();
            let out: Vec<Value> = (0..n).map(|_| vals[it.rng.range_i64(0, vals.len() as i64 - 1) as usize].clone()).collect();
            Ok(Value::arr(Array::from_values(out, dims)))
        }
        _ => Err(no_method(it, "rand", a)),
    }
}

fn b_randn(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let rest = match a.first() {
        Some(Value::Type(_)) => &a[1..],
        _ => &a[..],
    };
    let dims = crate::builtins::dims_from(it, rest)?;
    if dims.is_empty() {
        return Ok(Value::Float(it.rng.next_normal()));
    }
    let n: usize = dims.iter().product();
    let v: Vec<f64> = (0..n).map(|_| it.rng.next_normal()).collect();
    Ok(arr(v, dims))
}

fn b_randperm(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "randperm", a, 1, 1)?;
    let n = to_i64(it, &a[0])?;
    let mut v: Vec<i64> = (1..=n).collect();
    for i in (1..v.len()).rev() {
        let j = it.rng.range_i64(0, i as i64) as usize;
        v.swap(i, j);
    }
    Ok(Value::arr(Array::vec_i64(v)))
}

fn b_shuffle(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "shuffle", a, 1, 1)?;
    let mut vals = crate::builtins::values_of(it, &a[0])?;
    for i in (1..vals.len()).rev() {
        let j = it.rng.range_i64(0, i as i64) as usize;
        vals.swap(i, j);
    }
    let n = vals.len();
    Ok(Value::arr(Array::from_values(vals, vec![n])))
}

fn b_randexp(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let dims = crate::builtins::dims_from(it, a)?;
    let mut draw = |it: &mut Interp| -it.rng.next_f64().max(f64::MIN_POSITIVE).ln();
    if dims.is_empty() {
        return Ok(Value::Float(draw(it)));
    }
    let n: usize = dims.iter().product();
    let v: Vec<f64> = (0..n).map(|_| draw(it)).collect();
    Ok(arr(v, dims))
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
    ];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }
    let _ = Rc::<str>::from("");
}
