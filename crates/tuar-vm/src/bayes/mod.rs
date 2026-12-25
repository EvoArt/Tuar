//! Bayesian regression (brms-style `brm`) and NUTS: the compiled core.
//!
//! The front end is Tuar (`stdlib/brms.tuar`: formulas with group-level terms, design matrices, brms's
//! default priors, the fit object and its display). It hands this module a plain description of
//! the model (a NamedTuple of arrays, see `model_from`), and gets back the draws. Everything that
//! runs per gradient is here, compiled with Tuar itself, so a first `brm` call has no compile delay,
//! and chains run in parallel on OS threads (the interpreter is single-threaded; this code touches
//! no Tuar values while sampling).
//!
//! Builtins:
//! - `_brm_sample(spec)`: run the chains; returns (draws = S × P constrained, udraws = dim × S
//!   unconstrained, stats = S × 7, times = chains × 2, stepsize = per chain).
//! - `_brm_eval(spec, udraws, what)`: `:eta` or `:log_lik` per draw and observation (S × n), for
//!   predictions (also on new data: the spec then describes the new data) and LOO.
//! - `_brm_dims(spec)`: (dim, number of constrained values).
//! - `_nuts(f, x0; warmup, iter, seed, delta, max_depth, dense, unit, steps, jitter)`: NUTS on any Tuar function
//!   `f(x) -> (logdensity, gradient)`, one chain, in the calling thread.
//! - `_rhat(x)`, `_ess_bulk(x)`, `_ess_tail(x)`: diagnostics of an n × chains matrix.
pub mod density;
pub mod diag;
pub mod family;
pub mod gpu;
pub mod nuts;
pub mod prior;

use crate::builtins::{kwarg, Kw};
use crate::interp::{Ctrl, Interp, R};
use crate::rng::Xoshiro;
use crate::value::*;
use density::{Group, Model};
use family::Fam;
use prior::Prior;
use std::rc::Rc;

fn field<'a>(it: &Interp, nt: &'a Value, name: &str) -> Result<&'a Value, Ctrl> {
    if let Value::NamedTuple(t) = nt {
        if let Some(i) = t.0.iter().position(|k| &**k == name) {
            return Ok(&t.1[i]);
        }
    }
    Err(it.err(format!("_brm: the model spec has no field `{name}`")))
}

pub(crate) fn floats(it: &Interp, v: &Value, what: &str) -> Result<(Vec<f64>, Vec<usize>), Ctrl> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Ok((d.clone(), a.dims.clone())),
            ArrData::I64(d) => Ok((d.iter().map(|&x| x as f64).collect(), a.dims.clone())),
            ArrData::Bool(d) => Ok((d.iter().map(|&x| x as u8 as f64).collect(), a.dims.clone())),
            ArrData::Any(d) => Ok((d.iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect(), a.dims.clone())),
            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
        },
        _ => Err(it.err(format!("_brm: `{what}` must be an array"))),
    }
}

fn fvec(it: &Interp, nt: &Value, name: &str) -> Result<Vec<f64>, Ctrl> {
    Ok(floats(it, field(it, nt, name)?, name)?.0)
}

fn num(it: &Interp, nt: &Value, name: &str) -> Result<f64, Ctrl> {
    field(it, nt, name)?.as_f64().ok_or_else(|| it.err(format!("_brm: `{name}` must be a number")))
}

fn int(it: &Interp, nt: &Value, name: &str) -> Result<usize, Ctrl> {
    Ok(num(it, nt, name)?.max(0.0) as usize)
}

fn boolean(it: &Interp, nt: &Value, name: &str) -> Result<bool, Ctrl> {
    match field(it, nt, name)? {
        Value::Bool(b) => Ok(*b),
        v => Ok(v.as_f64().unwrap_or(0.0) != 0.0),
    }
}

fn string(it: &Interp, nt: &Value, name: &str) -> Result<String, Ctrl> {
    match field(it, nt, name)? {
        Value::Str(s) => Ok(s.to_string()),
        Value::Sym(s) => Ok(s.to_string()),
        _ => Err(it.err(format!("_brm: `{name}` must be a string"))),
    }
}

/// A matrix of priors, one row `[kind, a, b, c]` per parameter.
fn priors(it: &Interp, nt: &Value, name: &str, rows: usize) -> Result<Vec<Prior>, Ctrl> {
    let (d, dims) = floats(it, field(it, nt, name)?, name)?;
    let r = dims.first().copied().unwrap_or(0);
    if r != rows || (r > 0 && dims.get(1).copied().unwrap_or(1) != 4) {
        return Err(it.err(format!("_brm: `{name}` must be a {rows} × 4 matrix")));
    }
    (0..rows).map(|i| Prior::from_slice(&[d[i], d[i + r], d[i + 2 * r], d[i + 3 * r]]).map_err(|e| it.err(e))).collect()
}

fn items(v: &Value) -> Vec<Value> {
    match v {
        Value::Tuple(t) => t.to_vec(),
        Value::Arr(a) => match &a.data {
            ArrData::Any(d) => d.v.clone(),
            _ => vec![],
        },
        _ => vec![],
    }
}

/// The model a Tuar spec describes.
fn model_from(it: &Interp, spec: &Value) -> Result<Model, Ctrl> {
    let fname = string(it, spec, "family")?;
    let link = string(it, spec, "link")?;
    let fam = Fam::parse(&fname, &link).ok_or_else(|| it.err(format!("brm: family {fname} with link {link} is not supported yet")))?;
    let y = fvec(it, spec, "y")?;
    let n = y.len();
    let mut trials = fvec(it, spec, "trials")?;
    if trials.is_empty() {
        trials = vec![1.0; n];
    }
    let mut wts = fvec(it, spec, "weights")?;
    if wts.is_empty() {
        wts = vec![1.0; n];
    }
    let mut offset = fvec(it, spec, "offset")?;
    let has_offset = !offset.is_empty();
    if !has_offset {
        offset = vec![0.0; n];
    }
    let (xc, xd) = floats(it, field(it, spec, "X")?, "X")?;
    let k = if xd.len() == 2 { xd[1] } else { 0 };
    if k > 0 && xd[0] != n {
        return Err(it.err("_brm: X must have one row per observation"));
    }
    let means = fvec(it, spec, "means")?;
    let (x1, x2) = fam.xdata(&y, &trials);
    let mut groups = Vec::new();
    for gv in items(field(it, spec, "groups")?) {
        let idx: Vec<usize> = fvec(it, &gv, "idx")?.iter().map(|&j| (j as usize).saturating_sub(1)).collect();
        let nlev = int(it, &gv, "nlev")?;
        if idx.len() != n || idx.iter().any(|&j| j >= nlev) {
            return Err(it.err("_brm: group indices must be 1..nlev, one per observation"));
        }
        let (z, zd) = floats(it, field(it, &gv, "Z")?, "Z")?;
        let q = if zd.len() == 2 { zd[1] } else { 1 };
        let mut zt = vec![0.0; q * n];
        for i in 0..n {
            for kq in 0..q {
                zt[i * q + kq] = z[i + kq * n];
            }
        }
        let unit = q == 1 && zt.iter().all(|&v| v == 1.0);
        groups.push(Group {
            idx,
            nlev,
            q,
            zt,
            unit,
            correlated: boolean(it, &gv, "correlated")? && q > 1,
            sd_priors: priors(it, &gv, "sd_priors", q)?,
            lkj: num(it, &gv, "lkj")?,
            sd0: 0,
            corr0: 0,
            ncorr: 0,
            z0: 0,
        });
    }
    let mut m = Model {
        fam,
        n,
        y,
        x1,
        x2,
        trials,
        wts,
        weighted: false,
        offset,
        has_offset,
        intercept: boolean(it, spec, "intercept")?,
        int_prior: Prior::from_slice(&fvec(it, spec, "int_prior")?).map_err(|e| it.err(e))?,
        xc,
        k,
        means,
        b_priors: priors(it, spec, "b_priors", k)?,
        any_b_prior: false,
        groups,
        aux_priors: priors(it, spec, "aux_priors", fam.naux())?,
        prior_only: boolean(it, spec, "prior_only")?,
        gpu: field(it, spec, "gpu").is_ok_and(|v| matches!(v, Value::Bool(true))),
        b0: 0,
        aux0: 0,
        dim: 0,
    };
    if m.means.len() != k {
        m.means = vec![0.0; k];
    }
    m.layout();
    Ok(m)
}

fn matrix(data: Vec<f64>, rows: usize, cols: usize) -> Value {
    Value::arr(Array { dims: vec![rows, cols], data: ArrData::F64(data) })
}

fn named(fields: Vec<(&str, Value)>) -> Value {
    let (names, vals): (Vec<Sym>, Vec<Value>) = fields.into_iter().map(|(k, v)| (Rc::<str>::from(k), v)).unzip();
    Value::NamedTuple(Rc::new((names, vals)))
}

struct ChainResult {
    out: nuts::ChainOut,
    constrained: Vec<f64>, // P × nkeep
}

fn run_chain(m: &Model, c: usize, seed: i64, init_r: f64, s: &nuts::Settings) -> Result<ChainResult, String> {
    let mut rng = Xoshiro::from_seed(seed.wrapping_mul(1_000_003).wrapping_add(c as i64));
    let mut ws = m.work_dev()?;
    let mut g = vec![0.0; m.dim];
    // Stan's initialisation: uniform(-2, 2) on the unconstrained scale, retried until finite
    let mut x0 = vec![0.0; m.dim];
    let mut ok = false;
    for _ in 0..100 {
        for v in x0.iter_mut() {
            *v = init_r * (2.0 * rng.next_f64() - 1.0);
        }
        let lp = m.logdensity_grad(&mut ws, &x0, &mut g);
        if lp.is_finite() && g.iter().all(|v| v.is_finite()) {
            ok = true;
            break;
        }
    }
    let failed = |ws: &density::Work| ws.dev.as_ref().and_then(|d| d.failed.clone());
    if let Some(e) = failed(&ws) {
        return Err(e);
    }
    if !ok {
        return Err("could not find initial values with a finite log density in 100 attempts".into());
    }
    let mut f = |x: &[f64], g: &mut [f64]| m.logdensity_grad(&mut ws, x, g);
    let out = nuts::chain(&mut f, &x0, &mut rng, s)?;
    if let Some(e) = failed(&ws) {
        return Err(e);
    }
    let p = m.n_constrained();
    let mut ws = m.work();
    let mut constrained = Vec::with_capacity(p * s.nkeep);
    let mut buf = Vec::with_capacity(p);
    for k in 0..s.nkeep {
        m.constrain(&mut ws, &out.draws[k * m.dim..(k + 1) * m.dim], &mut buf);
        constrained.extend_from_slice(&buf);
    }
    Ok(ChainResult { out, constrained })
}

fn b_brm_sample(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let spec = a.first().cloned().ok_or_else(|| it.err("_brm_sample(spec)"))?;
    let m = model_from(it, &spec)?;
    let chains = int(it, &spec, "chains")?.max(1);
    let s = nuts::Settings {
        nwarm: int(it, &spec, "warmup")?,
        nkeep: int(it, &spec, "iter")?,
        thin: int(it, &spec, "thin")?.max(1),
        delta: num(it, &spec, "delta")?,
        max_depth: int(it, &spec, "max_depth")?,
        dense: boolean(it, &spec, "dense")?,
        unit: false,
        steps: 0,
        jitter: false,
    };
    let seed = num(it, &spec, "seed")? as i64;
    let init_r = num(it, &spec, "init")?;
    let cores = int(it, &spec, "cores")?.clamp(1, chains);
    let results: Vec<Result<ChainResult, String>> = if cores == 1 {
        (0..chains).map(|c| run_chain(&m, c, seed, init_r, &s)).collect()
    } else {
        let next = std::sync::atomic::AtomicUsize::new(0);
        let slots: std::sync::Mutex<Vec<Option<Result<ChainResult, String>>>> = std::sync::Mutex::new((0..chains).map(|_| None).collect());
        std::thread::scope(|sc| {
            for _ in 0..cores {
                sc.spawn(|| loop {
                    let c = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if c >= chains {
                        break;
                    }
                    let r = run_chain(&m, c, seed, init_r, &s);
                    slots.lock().unwrap()[c] = Some(r);
                });
            }
        });
        slots.into_inner().unwrap().into_iter().map(|r| r.unwrap_or_else(|| Err("chain did not run".into()))).collect()
    };
    let mut rs = Vec::with_capacity(chains);
    for (c, r) in results.into_iter().enumerate() {
        rs.push(r.map_err(|e| it.err(format!("brm: chain {}: {e}", c + 1)))?);
    }
    let (p, dim, nk) = (m.n_constrained(), m.dim, s.nkeep);
    let sn = chains * nk;
    let mut draws = vec![0.0; sn * p];
    let mut udraws = Vec::with_capacity(dim * sn);
    let mut stats = vec![0.0; sn * 7];
    let mut times = vec![0.0; chains * 2];
    let mut steps = Vec::with_capacity(chains);
    for (c, r) in rs.iter().enumerate() {
        for k in 0..nk {
            let row = c * nk + k;
            for j in 0..p {
                draws[row + j * sn] = r.constrained[k * p + j];
            }
            for j in 0..7 {
                stats[row + j * sn] = r.out.stats[k * 7 + j];
            }
        }
        udraws.extend_from_slice(&r.out.draws);
        times[c] = r.out.warmup_s;
        times[c + chains] = r.out.sample_s;
        steps.push(r.out.stepsize);
    }
    Ok(named(vec![
        ("draws", matrix(draws, sn, p)),
        ("udraws", matrix(udraws, dim, sn)),
        ("stats", matrix(stats, sn, 7)),
        ("times", matrix(times, chains, 2)),
        ("stepsize", Value::arr(Array { dims: vec![chains], data: ArrData::F64(steps) })),
    ]))
}

fn b_brm_dims(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let spec = a.first().cloned().ok_or_else(|| it.err("_brm_dims(spec)"))?;
    let m = model_from(it, &spec)?;
    Ok(Value::tuple(vec![Value::Int(m.dim as i64), Value::Int(m.n_constrained() as i64)]))
}

fn b_brm_eval(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() != 3 {
        return Err(it.err("_brm_eval(spec, udraws, what)"));
    }
    let m = model_from(it, &a[0])?;
    let (u, ud) = floats(it, &a[1], "udraws")?;
    let what = match &a[2] {
        Value::Sym(s) => s.to_string(),
        Value::Str(s) => s.to_string(),
        _ => String::new(),
    };
    if ud.len() != 2 || ud[0] != m.dim {
        return Err(it.err(format!("_brm_eval: udraws must be {} × S", m.dim)));
    }
    let (sn, n) = (ud[1], m.n);
    let mut out = vec![0.0; sn * n];
    let mut ws = m.work();
    let mut row = vec![0.0; n];
    for sidx in 0..sn {
        let th = &u[sidx * m.dim..(sidx + 1) * m.dim];
        match what.as_str() {
            "eta" => {
                m.eta(&mut ws, th);
                row.copy_from_slice(&ws.eta);
            }
            "log_lik" => m.loglik_obs(&mut ws, th, &mut row),
            "epred" => {
                m.eta(&mut ws, th);
                let aux = m.aux_values(th);
                for i in 0..n {
                    row[i] = family::mean(m.fam, ws.eta[i], &aux, m.trials[i]);
                }
            }
            "aux" => {
                // the natural auxiliary values (sigma, shape, ...) in the first columns
                row.fill(0.0);
                for (k, v) in m.aux_values(th).into_iter().enumerate().take(n) {
                    row[k] = v;
                }
            }
            _ => return Err(it.err("_brm_eval: what must be :eta, :epred, :log_lik or :aux")),
        }
        for i in 0..n {
            out[sidx + i * sn] = row[i];
        }
    }
    Ok(matrix(out, sn, n))
}

/// NUTS on a Tuar function `f(x) -> (logdensity, gradient)`: one chain, in this thread.
fn b_nuts(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if a.len() != 2 {
        return Err(it.err("_nuts(f, x0; warmup, iter, seed, delta, max_depth, dense, unit, steps, jitter)"));
    }
    let f = a[0].clone();
    let (x0, _) = floats(it, &a[1], "x0")?;
    let get = |name: &str, def: f64| kwarg(kw, name).and_then(|v| v.as_f64()).unwrap_or(def);
    let s = nuts::Settings {
        nwarm: get("warmup", 1000.0) as usize,
        nkeep: get("iter", 1000.0) as usize,
        thin: get("thin", 1.0).max(1.0) as usize,
        delta: get("delta", 0.8),
        max_depth: get("max_depth", 10.0) as usize,
        dense: matches!(kwarg(kw, "dense"), Some(Value::Bool(true))),
        unit: matches!(kwarg(kw, "unit"), Some(Value::Bool(true))),
        steps: get("steps", 0.0) as usize,
        jitter: matches!(kwarg(kw, "jitter"), Some(Value::Bool(true))),
    };
    let seed = match kwarg(kw, "seed").and_then(|v| v.as_f64()) {
        Some(v) => v as i64,
        None => (it.rng.next_u64() >> 1) as i64,
    };
    let mut rng = Xoshiro::from_seed(seed);
    let mut failure: Option<Ctrl> = None;
    let mut rejected: Option<Ctrl> = None;
    let d = x0.len();
    let out = {
        let mut call = density_caller(it, &f, d, &mut failure, &mut rejected);
        nuts::chain(&mut call, &x0, &mut rng, &s)
    };
    if let Some(e) = failure {
        return Err(e);
    }
    let out = out.map_err(|e| rejected.unwrap_or_else(|| it.err(format!("nuts: {e}"))))?;
    let nk = s.nkeep;
    let mut draws = vec![0.0; nk * d];
    let mut stats = vec![0.0; nk * 7];
    for k in 0..nk {
        for j in 0..d {
            draws[k + j * nk] = out.draws[k * d + j];
        }
        for j in 0..7 {
            stats[k + j * nk] = out.stats[k * 7 + j];
        }
    }
    Ok(named(vec![
        ("draws", matrix(draws, nk, d)),
        ("stats", matrix(stats, nk, 7)),
        ("times", Value::tuple(vec![Value::Float(out.warmup_s), Value::Float(out.sample_s)])),
        ("stepsize", Value::Float(out.stepsize)),
        ("inv_metric", Value::arr(Array { dims: vec![out.inv_metric.len()], data: ArrData::F64(out.inv_metric) })),
    ]))
}

/// `_nuts_state(d; warmup, delta, max_depth, dense, unit, steps, jitter)`: the starting state of a step-by-step NUTS
/// sampler (a Gibbs block), as a `Vector{Float64}` (`nuts::StepState`).
fn b_nuts_state(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let d = a.first().and_then(|v| v.as_f64()).ok_or_else(|| it.err("_nuts_state(d; warmup, delta, max_depth, dense, unit, steps, jitter)"))? as usize;
    let get = |name: &str, def: f64| kwarg(kw, name).and_then(|v| v.as_f64()).unwrap_or(def);
    let s = nuts::Settings {
        nwarm: get("warmup", 0.0) as usize,
        nkeep: 0,
        thin: 1,
        delta: get("delta", 0.8),
        max_depth: get("max_depth", 10.0) as usize,
        dense: matches!(kwarg(kw, "dense"), Some(Value::Bool(true))),
        unit: matches!(kwarg(kw, "unit"), Some(Value::Bool(true))),
        steps: get("steps", 0.0) as usize,
        jitter: matches!(kwarg(kw, "jitter"), Some(Value::Bool(true))),
    };
    let v = nuts::StepState::new(d, s).to_vec();
    Ok(Value::arr(Array { dims: vec![v.len()], data: ArrData::F64(v) }))
}

/// `_nuts_step(f, x, state, seed) -> (x_new, state_new, stats)`: one NUTS transition of `f(x) ->
/// (logdensity, gradient)` from `x`, adapting while warm-up lasts. `stats` holds Stan's
/// lp__, accept_stat__, stepsize__, treedepth__, n_leapfrog__, divergent__, energy__. A state made
/// with `steps > 0` is fixed-length HMC's.
fn b_nuts_step(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() != 4 {
        return Err(it.err("_nuts_step(f, x, state, seed)"));
    }
    let f = a[0].clone();
    let (x, _) = floats(it, &a[1], "x")?;
    let (sv, _) = floats(it, &a[2], "state")?;
    let mut ss = nuts::StepState::from_vec(&sv).ok_or_else(|| it.err("_nuts_step: invalid sampler state"))?;
    if sv[0] as usize != x.len() {
        return Err(it.err(format!("_nuts_step: the state is for {} parameters, x has {}", sv[0], x.len())));
    }
    let seed = a[3].as_f64().ok_or_else(|| it.err("_nuts_step: seed must be an integer"))? as i64;
    let mut rng = Xoshiro::from_seed(seed);
    let mut failure: Option<Ctrl> = None;
    let mut rejected: Option<Ctrl> = None;
    let res = {
        let mut call = density_caller(it, &f, x.len(), &mut failure, &mut rejected);
        nuts::step(&mut call, &x, &mut rng, &mut ss)
    };
    if let Some(e) = failure {
        return Err(e);
    }
    let (xn, stats) = res.map_err(|e| rejected.unwrap_or_else(|| it.err(format!("NUTS: {e}"))))?;
    let fv = |v: Vec<f64>| Value::arr(Array { dims: vec![v.len()], data: ArrData::F64(v) });
    Ok(Value::tuple(vec![fv(xn), fv(ss.to_vec()), fv(stats.to_vec())]))
}

/// Whether `e` is a `PosDefException` from a matrix that is symmetric but not positive definite.
fn not_posdef(it: &Interp, e: &Ctrl) -> bool {
    let (Ctrl::Err(e), Some(Value::Type(t))) = (e, it.global_value("PosDefException")) else { return false };
    let (Type::Struct(want), Some(Value::Struct(s))) = (&**t, &e.value) else { return false };
    s.def == *want && matches!(s.fields.first(), Some(Value::Int(k)) if *k > 0)
}

/// Whether `e` is a function such as `log` meeting a number outside its domain. (Not a distribution
/// with an impossible parameter, which is a mistake in the model.)
fn outside_domain(e: &Ctrl) -> bool {
    matches!(e, Ctrl::Err(e) if e.msg.starts_with("DomainError with ") && (e.msg.contains("outside its real domain") || e.msg.contains("yielding a complex result")))
}

/// The Rust view of a Tuar log density `f(x) -> (logdensity, gradient)`. An error inside `f` is
/// kept in `failure` and the point reads as -Inf. Two are not failures: a Cholesky factorisation
/// that does not exist and a function called outside its domain. Extreme parameters met in warm-up
/// make covariances numerically singular and solutions of equations stray, and the step is
/// rejected (Stan's rule). The first is kept in `rejected`, to report if no start works.
pub(crate) fn density_caller<'a>(it: &'a mut Interp, f: &'a Value, d: usize, failure: &'a mut Option<Ctrl>, rejected: &'a mut Option<Ctrl>) -> impl FnMut(&[f64], &mut [f64]) -> f64 + 'a {
    move |x: &[f64], g: &mut [f64]| -> f64 {
        if failure.is_some() {
            return f64::NAN;
        }
        let xv = Value::arr(Array { dims: vec![d], data: ArrData::F64(x.to_vec()) });
        match it.call_value(f, &mut vec![xv], &[]) {
            Ok(Value::Tuple(t)) if t.len() == 2 => {
                let lp = t[0].as_f64().unwrap_or(f64::NAN);
                match &t[1] {
                    Value::Arr(ga) => match &ga.data {
                        ArrData::F64(gd) if gd.len() == d => g.copy_from_slice(gd),
                        _ => return f64::NAN,
                    },
                    _ => return f64::NAN,
                }
                lp
            }
            Ok(_) => {
                *failure = Some(it.err("nuts: the log density function must return (logdensity, gradient::Vector{Float64})"));
                f64::NAN
            }
            Err(e) if not_posdef(it, &e) || outside_domain(&e) => {
                rejected.get_or_insert(e);
                f64::NEG_INFINITY
            }
            Err(e) => {
                *failure = Some(e);
                f64::NAN
            }
        }
    }
}

/// `_brm_grad_ns(spec, reps)`: nanoseconds per log density + gradient at a random point (the
/// fastest of 5 batches of `reps` evaluations), for benchmarks.
fn b_brm_grad_ns(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let m = model_from(it, &a[0])?;
    let reps = a.get(1).and_then(|v| v.as_f64()).unwrap_or(1000.0) as usize;
    let mut rng = Xoshiro::from_seed(1);
    let th: Vec<f64> = (0..m.dim).map(|_| rng.next_f64() - 0.5).collect();
    let mut ws = m.work_dev().map_err(|e| it.err(e))?;
    let mut g = vec![0.0; m.dim];
    let mut best = f64::INFINITY;
    let mut sink = 0.0;
    for _ in 0..5 {
        let t = crate::clock::Instant::now();
        for _ in 0..reps {
            sink += m.logdensity_grad(&mut ws, &th, &mut g);
        }
        best = best.min(t.elapsed().as_nanos() as f64 / reps as f64);
    }
    std::hint::black_box(sink);
    Ok(Value::tuple(vec![Value::Float(best), Value::Int(m.dim as i64)]))
}

/// `_brm_grad(spec, θ)`: the log density and its gradient, for tests.
fn b_brm_grad(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let m = model_from(it, &a[0])?;
    let (th, _) = floats(it, a.get(1).unwrap_or(&Value::Nothing), "θ")?;
    if th.len() != m.dim {
        return Err(it.err(format!("_brm_grad: θ must have {} elements", m.dim)));
    }
    let mut ws = m.work_dev().map_err(|e| it.err(e))?;
    let mut g = vec![0.0; m.dim];
    let lp = m.logdensity_grad(&mut ws, &th, &mut g);
    if let Some(e) = ws.dev.and_then(|d| d.failed) {
        return Err(it.err(e));
    }
    Ok(Value::tuple(vec![Value::Float(lp), Value::arr(Array::vec_f64(g))]))
}

/// `_brm_simd(on::Bool)`: use the AVX2/FMA copy of the gradient when the CPU has it (default), or
/// force the baseline copy (benchmarks).
fn b_brm_simd(_: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let on = !matches!(a.first(), Some(Value::Bool(false)));
    density::BASELINE.store(!on, std::sync::atomic::Ordering::Relaxed);
    Ok(Value::Nothing)
}

fn b_cpu_threads(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Int(std::thread::available_parallelism().map_or(1, |n| n.get()) as i64))
}

fn diag_arg(it: &Interp, a: &[Value], name: &str) -> Result<(Vec<f64>, usize, usize), Ctrl> {
    let (x, dims) = floats(it, a.first().ok_or_else(|| it.err(format!("{name}(x)")))?, "x")?;
    let n = dims[0];
    let m = if dims.len() > 1 { dims[1] } else { 1 };
    Ok((x, n, m))
}

fn b_rhat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (x, n, m) = diag_arg(it, a, "_rhat")?;
    Ok(Value::Float(diag::rhat(&x, n, m)))
}
fn b_ess_bulk(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (x, n, m) = diag_arg(it, a, "_ess_bulk")?;
    Ok(Value::Float(diag::ess_bulk(&x, n, m)))
}
fn b_ess_tail(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (x, n, m) = diag_arg(it, a, "_ess_tail")?;
    Ok(Value::Float(diag::ess_tail(&x, n, m)))
}

pub fn register(it: &mut Interp) {
    let table: &[(&str, crate::interp::Builtin)] = &[
        ("_brm_sample", b_brm_sample),
        ("_brm_dims", b_brm_dims),
        ("_brm_eval", b_brm_eval),
        ("_nuts", b_nuts),
        ("_nuts_state", b_nuts_state),
        ("_nuts_step", b_nuts_step),
        ("_rhat", b_rhat),
        ("_ess_bulk", b_ess_bulk),
        ("_ess_tail", b_ess_tail),
        ("_cpu_threads", b_cpu_threads),
        ("_brm_grad_ns", b_brm_grad_ns),
        ("_brm_grad", b_brm_grad),
        ("_brm_simd", b_brm_simd),
    ];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }
}
