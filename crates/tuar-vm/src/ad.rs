//! Automatic differentiation: the user-facing functions. The derivative code itself is a compiler
//! transform in the JIT (`tuar_jit::ad`, see docs/autodiff.md); these builtins select the method,
//! ask the JIT for compiled derivative code (cached per method and argument types) and call it.
//!
//! Every function differentiates `f(x, data...)` with respect to its first argument `x` (a
//! `Float64`, `Vector{Float64}` or `Matrix{Float64}`); the trailing arguments are fixed data.
//! `f` may be a generic function or a closure (its captured values are data too).
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R};
use crate::lower::Lambda;
use crate::tier::{AdForm, AdMode, Kind, NativeEntry, ad_kind};
use crate::value::*;
use std::rc::Rc;

type Kw<'a> = &'a [(Sym, Value)];

pub fn register(it: &mut Interp) {
    let table: &[(&str, crate::interp::Builtin)] = &[
        ("gradient", b_gradient),
        ("value_and_gradient", b_value_and_gradient),
        ("derivative", b_derivative),
        ("jvp", b_jvp),
        ("vjp", b_vjp),
        ("jacobian", b_jacobian),
        ("hessian", b_hessian),
        ("hvp", b_hvp),
        ("_outer", b_outer),
        ("_rowsum", b_rowsum),
        ("_unbcast", b_unbcast),
        ("_bcastto", b_bcastto),
        ("_bassign", b_bassign),
        ("_reshapeas", b_reshapeas),
        ("_diagadj", b_diagadj),
        ("_tpush", b_tpush),
        ("_tpopv", b_tpop),
        ("_tpopm", b_tpop),
        ("_aemptyv", b_aemptyv),
        ("_aemptym", b_aemptym),
        ("_accum", b_accum),
        ("_ensure", b_ensure),
    ];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }
    crate::adlinalg::register(it);
    crate::gpu::register(it);
}

/// The method `f(args...)` runs, and the arguments its derivative code takes after `x` and the
/// seed (data, then a closure's captured values).
fn target(it: &mut Interp, name: &str, f: &Value, args: &[Value]) -> Result<(Rc<Lambda>, bool, Vec<Value>), Ctrl> {
    match f {
        Value::Func(fid) => {
            let fid = *fid;
            if it.fns[fid as usize].methods.is_empty() {
                // a builtin: differentiate `(args...) -> f(args...)`
                return Ok((builtin_lambda(it, fid, args.len()), false, args.to_vec()));
            }
            let m = it.dispatch(fid, args);
            if m == crate::interp::NO_METHOD {
                return Err(it.method_error(fid, args));
            }
            Ok((it.fns[fid as usize].methods[m as usize].lambda.clone(), false, args.to_vec()))
        }
        Value::Closure(c) => {
            let c = c.clone();
            if c.lambda.nparams != args.len() {
                return Err(it.err(format!("MethodError: {} takes {} arguments, got {}", c.lambda.name, c.lambda.nparams, args.len())));
            }
            let mut all = args.to_vec();
            all.extend(c.captures.iter().cloned());
            Ok((c.lambda.clone(), true, all))
        }
        other => {
            let t = it.type_name_of(other);
            Err(it.err(format!("{name}: expected a function, got a value of type {t}")))
        }
    }
}

thread_local! {
    /// `(x...) -> f(x...)` for builtins `f` passed to `gradient` & co (by function and arity, so
    /// their derivative code is cached like a method's).
    static WRAPPERS: std::cell::RefCell<std::collections::HashMap<(u32, usize), Rc<Lambda>>> = Default::default();
}

fn builtin_lambda(it: &Interp, fid: u32, n: usize) -> Rc<Lambda> {
    use crate::lower::{Arg, CallCache, Node};
    WRAPPERS.with(|w| {
        w.borrow_mut()
            .entry((fid, n))
            .or_insert_with(|| {
                let args = (0..n).map(|i| Arg { node: Node::Local(i as u32), splat: false }).collect();
                Rc::new(Lambda {
                    name: it.fns[fid as usize].name.clone(),
                    nparams: n,
                    vararg: false,
                    capture_slots: vec![],
                    kwparams: vec![],
                    kwrest: None,
                    nslots: n,
                    body: Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args, kw: vec![], cache: CallCache::default() },
                    inout: false,
                    inout_own: 0,
                    inout_deps: Vec::new(),
                    inout_rebound: 0,
                    slot_names: (0..n).map(|i| Rc::from(format!("x{}", i + 1))).collect(),
                    line: 0,
                    file: Rc::from(""),
                    self_ref: false,
                    field_suspects: Vec::new(),
                    with: None,
                    tier: Default::default(),
                })
            })
            .clone()
    })
}

/// `x` must be differentiable: Float64 or an array of them.
fn check_x(it: &Interp, name: &str, x: &Value) -> Result<(), Ctrl> {
    match x {
        Value::Float(_) => Ok(()),
        Value::Arr(a) if matches!(a.data, ArrData::F64(_)) && a.dims.len() <= 2 => Ok(()),
        Value::Int(_) => Err(it.err(format!("{name}: cannot differentiate with respect to an Int64 (use a Float64, e.g. 2.0 instead of 2)"))),
        Value::Arr(a) if matches!(a.data, ArrData::I64(_)) => Err(it.err(format!("{name}: cannot differentiate with respect to a Vector{{Int64}} (use float.(x))"))),
        other => {
            let t = it.type_name_of(other);
            Err(it.err(format!("{name}: cannot differentiate with respect to a {t} (expected Float64, Vector{{Float64}} or Matrix{{Float64}})")))
        }
    }
}

/// A compiled derivative recently used, found again without method selection, the JIT's cache
/// or allocation (`lookup`): the same function (or closure body), mode and argument kinds,
/// in the same epoch (no method or type defined since), with globals of the same kinds.
struct Hit {
    mode: AdMode,
    key: usize,
    epoch: u32,
    /// Kinds of the primal arguments, then of a closure's captured values.
    kinds: Vec<Kind>,
    /// How its data is passed.
    refs: AdForm,
    ne: Rc<NativeEntry>,
    globals: Vec<u32>,
    gkinds: Vec<Kind>,
}

const HITS_MAX: usize = 16;

thread_local! {
    static HITS: std::cell::RefCell<Vec<Hit>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Identity of `f` for `Hit`: a generic function (its method follows from the argument kinds)
/// or a closure body.
fn fkey(f: &Value) -> Option<usize> {
    match f {
        Value::Func(fid) => Some(((*fid as usize) << 1) | 1),
        Value::Closure(c) => Some(Rc::as_ptr(&c.lambda) as usize),
        _ => None,
    }
}

/// The kind of data `v` passed whole.
fn kind_in(form: AdForm, v: &Value) -> Option<Kind> {
    if form == AdForm::Refs { Kind::of(v) } else { ad_kind(v) }
}

fn captures(f: &Value) -> &[Value] {
    match f {
        Value::Closure(c) => &c.captures,
        _ => &[],
    }
}

fn lookup(it: &Interp, mode: AdMode, f: &Value, primal: &[Value]) -> Option<(Rc<NativeEntry>, Vec<u32>)> {
    let key = fkey(f)?;
    let caps = captures(f);
    HITS.with(|h| {
        let h = h.borrow();
        let hit = h.iter().find(|h| {
            h.key == key
                && h.mode == mode
                && h.epoch == it.epoch
                && h.kinds.len() == primal.len() + caps.len()
                && primal.iter().chain(caps).zip(&h.kinds).all(|(a, k)| kind_in(h.refs, a) == Some(*k))
                && h.globals.iter().zip(&h.gkinds).all(|(g, k)| kind_in(h.refs, &it.globals[*g as usize]) == Some(*k))
        })?;
        Some((hit.ne.clone(), hit.globals.clone()))
    })
}

fn remember(it: &Interp, mode: AdMode, f: &Value, primal: &[Value], ne: &Rc<NativeEntry>, globals: &[u32]) {
    let Some(key) = fkey(f) else { return };
    let refs = ne.form.get();
    let of = |v: &Value| kind_in(refs, v);
    let kinds: Option<Vec<Kind>> = primal.iter().chain(captures(f)).map(of).collect();
    let gkinds: Option<Vec<Kind>> = globals.iter().map(|g| of(&it.globals[*g as usize])).collect();
    let (Some(kinds), Some(gkinds)) = (kinds, gkinds) else { return };
    HITS.with(|h| {
        let mut h = h.borrow_mut();
        h.retain(|x| x.epoch == it.epoch);
        if h.len() >= HITS_MAX {
            h.remove(0);
        }
        h.push(Hit { mode, key, epoch: it.epoch, kinds, refs, ne: ne.clone(), globals: globals.to_vec(), gkinds });
    });
}

/// Derivative code of `f` at `primal` (`x`, data...), called with `seed` after `x`: the common
/// path of the builtins, which finds code used before without recompiling anything.
fn call(it: &mut Interp, name: &str, mode: AdMode, f: &Value, primal: &[Value], seed: Option<Value>) -> R {
    let (ne, globals) = match lookup(it, mode, f, primal) {
        Some(hit) => hit,
        None => {
            check_x(it, name, &primal[0])?;
            let (lam, closure, all) = target(it, name, f, primal)?;
            let (ne, globals) = derive(it, name, mode, &lam, closure, &all)?;
            remember(it, mode, f, primal, &ne, &globals);
            (ne, globals)
        }
    };
    let caps = captures(f);
    let mut args = Vec::with_capacity(primal.len() + 1 + caps.len() + globals.len());
    args.push(primal[0].clone());
    args.extend(seed);
    let refs = ne.form.get();
    if primal.iter().chain(caps.iter()).all(passed_whole) {
        args.extend(primal[1..].iter().cloned());
        args.extend(caps.iter().cloned());
    } else {
        // structs given as data go field by field (`AdArgs`)
        let all: Vec<Value> = primal.iter().chain(caps.iter()).cloned().collect();
        let flat = crate::tier::AdArgs::of(&all, refs).map_err(|why| it.err(format!("{name}: {why}")))?;
        args.extend(flat.values.into_iter().skip(1));
    }
    args.extend(globals_data(it, name, &globals, refs)?);
    run_args(it, &ne, &mut args)
}

fn derive(it: &mut Interp, name: &str, mode: AdMode, lam: &Rc<Lambda>, closure: bool, all: &[Value]) -> Result<(Rc<NativeEntry>, Vec<u32>), Ctrl> {
    let mut r;
    let mut loads = 0;
    loop {
        let Some(mut jit) = it.jit.take() else { return Err(it.err(format!("{name}: automatic differentiation needs the JIT"))) };
        r = jit.derivative(it, lam, closure, mode, all);
        it.jit = Some(jit);
        // a standard-library function the code calls that T0 has not loaded yet (definitions load
        // on first use): load it and try again
        let Err(why) = &r else { break };
        let Some(g) = why.rsplit_once("global `").and_then(|(_, rest)| rest.split_once('`')).map(|(g, _)| g.to_string()) else { break };
        loads += 1;
        if loads > 200 || !it.load_stdlib_name(&g).map_err(|e| it.err(e.msg))? {
            break;
        }
    }
    r.map_err(|why| {
        let what = if lam.name.starts_with('#') { "the anonymous function".to_string() } else { format!("`{}`", lam.name) };
        it.err(format!("{name}: cannot differentiate {what}: {why}"))
    })
}

/// Compiled derivative code of `f` for these primal arguments (`x`, data...).
fn compile(it: &mut Interp, name: &str, mode: AdMode, f: &Value, primal: &[Value]) -> Result<(Rc<NativeEntry>, Vec<Value>), Ctrl> {
    check_x(it, name, &primal[0])?;
    let (lam, closure, mut all) = target(it, name, f, primal)?;
    let (ne, globals) = derive(it, name, mode, &lam, closure, &all)?;
    // structs given as data go field by field (`AdArgs`)
    let refs = ne.form.get();
    if !all.iter().all(passed_whole) {
        all = crate::tier::AdArgs::of(&all, refs).map_err(|why| it.err(format!("{name}: {why}")))?.values;
    }
    // non-constant globals the function reads: data, read now
    all.extend(globals_data(it, name, &globals, refs)?);
    Ok((ne, all))
}

/// Is this data one argument of derivative code (`AdArgs` takes named tuples apart as well)?
fn passed_whole(v: &Value) -> bool {
    ad_kind(v).is_some() && !matches!(v, Value::NamedTuple(_))
}

/// The values of the globals derivative code reads, structs field by field (`AdArgs`).
fn globals_data(it: &Interp, name: &str, globals: &[u32], refs: AdForm) -> Result<Vec<Value>, Ctrl> {
    let vs: Vec<Value> = globals.iter().map(|g| it.globals[*g as usize].clone()).collect();
    if vs.iter().all(passed_whole) {
        return Ok(vs);
    }
    Ok(crate::tier::AdArgs::data(&vs, refs).map_err(|why| it.err(format!("{name}: {why}")))?.values)
}

/// Call derivative code; `seed` (if any) goes after `x`.
fn run(it: &mut Interp, ne: &NativeEntry, all: &[Value], seed: Option<Value>) -> R {
    let mut args = Vec::with_capacity(all.len() + 1);
    args.push(all[0].clone());
    args.extend(seed);
    args.extend(all[1..].iter().cloned());
    run_args(it, ne, &mut args)
}

/// Call derivative code with its full argument list. The tapes are reset even if it raises.
fn run_args(it: &mut Interp, ne: &NativeEntry, args: &mut Vec<Value>) -> R {
    let (nf, ni) = (it.jit_ctx.tape_f.len(), it.jit_ctx.tape_i.len());
    let no = TAPE_O.with(|t| t.borrow().len());
    let r = it.call_native(ne, args);
    it.jit_ctx.tape_f.truncate(nf);
    it.jit_ctx.tape_i.truncate(ni);
    TAPE_O.with(|t| t.borrow_mut().truncate(no));
    r
}

thread_local! {
    /// The array tape of derivative code: arrays the reverse sweep needs that the forward sweep
    /// computed in a loop or a branch (`_tpush`, `_tpopv`, `_tpopm`; ad/rev.rs `prim`).
    static TAPE_O: std::cell::RefCell<Vec<Value>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A fresh copy of a Float64 array (the tape must not share a buffer that later code updates in
/// place).
fn copy_f64(it: &mut Interp, v: &Value) -> R {
    let Value::Arr(x) = v else {
        return Err(it.err("internal error: derivative code: expected an array"));
    };
    let dims = x.dims.clone();
    let d = crate::builtins::f64s(it, v)?;
    Ok(Value::arr(Array { dims, data: ArrData::F64(d) }))
}

fn b_tpush(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let c = copy_f64(it, &a[0])?;
    TAPE_O.with(|t| t.borrow_mut().push(c));
    Ok(Value::Nothing)
}

fn b_tpop(it: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    match TAPE_O.with(|t| t.borrow_mut().pop()) {
        Some(v) => Ok(v),
        None => Err(it.err("internal error: derivative code: the array tape is empty")),
    }
}

fn b_aemptyv(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::arr(Array { dims: vec![0], data: ArrData::F64(Vec::new()) }))
}

fn b_aemptym(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::arr(Array { dims: vec![0, 0], data: ArrData::F64(Vec::new()) }))
}

fn is_empty_arr(v: &Value) -> bool {
    matches!(v, Value::Arr(x) if x.dims.iter().any(|d| *d == 0))
}

/// `_accum(s, c)`: the shadow `s` of an array created in a loop or a branch plus the
/// contribution `c`; `s` is empty while it is zero (a copy of `c` then), and so may be `c`.
fn b_accum(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if is_empty_arr(&a[1]) {
        return Ok(a[0].clone());
    }
    if is_empty_arr(&a[0]) {
        return copy_f64(it, &a[1]);
    }
    let (Value::Arr(s), Value::Arr(c)) = (&a[0], &a[1]) else {
        return Err(it.err("internal error: _accum takes two arrays"));
    };
    if s.dims != c.dims {
        // (an array that grows in a loop: the shadow of its other sizes is still zero)
        let zero = |x: &Array| matches!(&x.data, ArrData::F64(d) if d.iter().all(|v| *v == 0.0));
        if zero(s) {
            return copy_f64(it, &a[1]);
        }
        if zero(c) {
            return Ok(a[0].clone());
        }
        return Err(it.err("derivative code: an array changes size in a loop in a way the reverse sweep cannot follow"));
    }
    let dims = s.dims.clone();
    let mut x = crate::builtins::f64s(it, &a[0])?;
    let y = crate::builtins::f64s(it, &a[1])?;
    for (p, q) in x.iter_mut().zip(&y) {
        *p += q;
    }
    Ok(Value::arr(Array { dims, data: ArrData::F64(x) }))
}

/// `_ensure(s, dims...)`: the shadow `s`, or zeros of dimensions `dims` when `s` is empty (zero).
fn b_ensure(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if !is_empty_arr(&a[0]) {
        return Ok(a[0].clone());
    }
    let mut dims = Vec::new();
    for d in &a[1..] {
        match d {
            Value::Int(n) if *n >= 0 => dims.push(uz(*n)),
            _ => return Err(it.err("internal error: _ensure takes dimensions")),
        }
    }
    let n = dims.iter().product();
    Ok(Value::arr(Array { dims, data: ArrData::F64(vec![0.0; n]) }))
}

fn pair(it: &Interp, v: Value) -> Result<(Value, Value), Ctrl> {
    match v {
        Value::Tuple(t) if t.len() == 2 => Ok((t[0].clone(), t[1].clone())),
        _ => Err(it.err("internal error: derivative code returned no pair")),
    }
}

fn split<'a>(it: &Interp, name: &str, a: &'a [Value], min: usize) -> Result<(&'a Value, &'a [Value]), Ctrl> {
    if a.len() < min {
        return Err(it.err(format!("MethodError: {name} needs at least {min} arguments")));
    }
    Ok((&a[0], &a[1..]))
}

/// `gradient(f, x, data...)`: ∇ₓ f(x, data...) for a Float64-valued `f`, shaped like `x`.
fn b_gradient(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (f, primal) = split(it, "gradient", a, 2)?;
    let r = call(it, "gradient", AdMode::Gradient, f, primal, None)?;
    Ok(pair(it, r)?.1)
}

/// `value_and_gradient(f, x, data...)`: `(f(x, data...), ∇ₓ f)` from one forward and one
/// reverse sweep.
fn b_value_and_gradient(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (f, primal) = split(it, "value_and_gradient", a, 2)?;
    call(it, "value_and_gradient", AdMode::Gradient, f, primal, None)
}

/// `derivative(f, x, data...)` for a Float64 `x`: d/dx f (forward mode; `f` may return a Float64
/// or an array).
fn b_derivative(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (f, primal) = split(it, "derivative", a, 2)?;
    if !matches!(primal[0], Value::Float(_)) {
        check_x(it, "derivative", &primal[0])?;
        return Err(it.err("derivative: x must be a Float64 (use gradient or jacobian for arrays)"));
    }
    let r = call(it, "derivative", AdMode::Jvp, f, primal, Some(Value::Float(1.0)))?;
    Ok(pair(it, r)?.1)
}

/// The seed must have the shape of `like`.
fn check_seed(it: &Interp, name: &str, what: &str, seed: &Value, like: &Value) -> Result<(), Ctrl> {
    let ok = match (seed, like) {
        (Value::Float(_), Value::Float(_)) => true,
        (Value::Arr(s), Value::Arr(x)) => matches!(s.data, ArrData::F64(_)) && s.dims == x.dims,
        _ => false,
    };
    if ok {
        return Ok(());
    }
    let (ts, tx) = (it.type_name_of(seed), it.type_name_of(like));
    Err(it.err(format!("{name}: the {what} must have the type and size of {} ({tx}), got {ts}", if what == "tangent" { "x" } else { "f's result" })))
}

/// `jvp(f, x, v, data...)`: `(f(x, data...), Tuar v)`, one forward-mode sweep.
fn b_jvp(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() < 3 {
        return Err(it.err("MethodError: jvp needs at least 3 arguments: jvp(f, x, v, data...)"));
    }
    let (f, x, v) = (a[0].clone(), a[1].clone(), a[2].clone());
    check_x(it, "jvp", &x)?;
    check_seed(it, "jvp", "tangent", &v, &x)?;
    let mut primal = vec![x];
    primal.extend(a[3..].iter().cloned());
    call(it, "jvp", AdMode::Jvp, &f, &primal, Some(v))
}

/// `vjp(f, x, w, data...)`: `(f(x, data...), J'w)`, one reverse-mode sweep seeded with `w`.
fn b_vjp(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() < 3 {
        return Err(it.err("MethodError: vjp needs at least 3 arguments: vjp(f, x, w, data...)"));
    }
    let (f, x, w) = (a[0].clone(), a[1].clone(), a[2].clone());
    let mut primal = vec![x];
    primal.extend(a[3..].iter().cloned());
    let (ne, all) = compile(it, "vjp", AdMode::Vjp, &f, &primal)?;
    let ok = match (&w, ne.ret) {
        (Value::Float(_), crate::tier::Kind::Tuple(_)) => true,
        (Value::Arr(s), _) => matches!(s.data, ArrData::F64(_)),
        _ => false,
    };
    if !ok {
        let t = it.type_name_of(&w);
        return Err(it.err(format!("vjp: the cotangent w must be shaped like f's result, got {t}")));
    }
    let r = run(it, &ne, &all, Some(w.clone()))?;
    let (y, _) = pair(it, r.clone())?;
    check_seed(it, "vjp", "cotangent", &w, &y)?;
    Ok(r)
}

/// Basis vector `e_j` shaped like `x` (column-major for matrices).
fn basis(x: &Array, j: usize) -> Value {
    let mut d = vec![0.0; x.dims.iter().product()];
    d[j] = 1.0;
    Value::arr(Array { dims: x.dims.clone(), data: ArrData::F64(d) })
}

fn floats(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::Float(x) => Some(vec![*x]),
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Some(d.clone()),
            _ => None,
        },
        _ => None,
    }
}

/// `jacobian(f, x, data...)` for array `x` and array-valued `f`: the `length(f(x))` × `length(x)`
/// matrix (both flattened column-major), one forward-mode sweep per column.
fn b_jacobian(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (f, primal) = split(it, "jacobian", a, 2)?;
    let (f, primal) = (f.clone(), primal.to_vec());
    let Value::Arr(x) = primal[0].clone() else {
        check_x(it, "jacobian", &primal[0])?;
        return Err(it.err("jacobian: x must be an array (use derivative for a Float64 x)"));
    };
    let (ne, all) = compile(it, "jacobian", AdMode::Jvp, &f, &primal)?;
    let n: usize = x.dims.iter().product();
    let mut cols: Vec<Vec<f64>> = Vec::with_capacity(n);
    for j in 0..n {
        let r = run(it, &ne, &all, Some(basis(&x, j)))?;
        let (y, dy) = pair(it, r)?;
        if matches!(y, Value::Float(_)) {
            return Err(it.err("jacobian: f returns a Float64; use gradient"));
        }
        cols.push(floats(&dy).ok_or_else(|| it.err("jacobian: f must return a Float64 array"))?);
    }
    let m = cols.first().map_or(0, |c| c.len());
    Ok(Value::arr(Array { dims: vec![m, n], data: ArrData::F64(cols.concat()) }))
}

/// `hvp(f, x, v, data...)`: the Hessian-vector product H v of a Float64-valued `f`, without
/// forming H (reverse mode over forward mode).
fn b_hvp(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() < 3 {
        return Err(it.err("MethodError: hvp needs at least 3 arguments: hvp(f, x, v, data...)"));
    }
    let (f, x, v) = (a[0].clone(), a[1].clone(), a[2].clone());
    check_x(it, "hvp", &x)?;
    check_seed(it, "hvp", "tangent", &v, &x)?;
    let mut primal = vec![x];
    primal.extend(a[3..].iter().cloned());
    let r = call(it, "hvp", AdMode::Hvp, &f, &primal, Some(v))?;
    Ok(pair(it, r)?.1)
}

/// `hessian(f, x, data...)`: the matrix of second derivatives of a Float64-valued `f` (a
/// Float64 for a Float64 `x`), one Hessian-vector product per column.
fn b_hessian(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (f, primal) = split(it, "hessian", a, 2)?;
    let (f, primal) = (f.clone(), primal.to_vec());
    check_x(it, "hessian", &primal[0])?;
    let (ne, all) = compile(it, "hessian", AdMode::Hvp, &f, &primal)?;
    let x = match &primal[0] {
        Value::Float(_) => {
            let r = run(it, &ne, &all, Some(Value::Float(1.0)))?;
            return Ok(pair(it, r)?.1);
        }
        Value::Arr(x) => x.clone(),
        _ => unreachable!(),
    };
    let n: usize = x.dims.iter().product();
    let mut h = Vec::with_capacity(n * n);
    for j in 0..n {
        let r = run(it, &ne, &all, Some(basis(&x, j)))?;
        let (_, hv) = pair(it, r)?;
        h.extend(floats(&hv).ok_or_else(|| it.err("internal error: Hessian column"))?);
    }
    Ok(Value::arr(Array { dims: vec![n, n], data: ArrData::F64(h) }))
}

/// `_rowsum(A)` = vec(sum(A; dims = 2)) (pullback of a vector broadcast across a matrix's columns).
fn b_rowsum(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some(Value::Arr(x)) = a.first() else {
        return Err(it.err("MethodError: _rowsum takes a matrix"));
    };
    let (m, n) = (x.dims[0], x.dims.get(1).copied().unwrap_or(1));
    let v = crate::builtins::f64s(it, &a[0])?;
    let mut r = vec![0.0; m];
    for j in 0..n {
        for i in 0..m {
            r[i] += v[i + j * m];
        }
    }
    Ok(Value::arr(Array { dims: vec![m], data: ArrData::F64(r) }))
}

/// The dimensions of a numeric array as (rows, columns); a vector is a column.
fn dims2(x: &Array) -> (usize, usize) {
    (x.dims[0], x.dims.get(1).copied().unwrap_or(1))
}

/// `_unbcast(c, v)`: the adjoint `c` of a broadcast's result summed down to the shape of its
/// argument `v` (dimensions where `v` has size 1 are summed over), as ChainRules' `unbroadcast`.
/// Returns `c` itself when the shapes agree. The fuser compiles the agreeing case inline.
fn b_unbcast(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (Some(Value::Arr(c)), Some(Value::Arr(v))) = (a.first(), a.get(1)) else {
        return Err(it.err("MethodError: _unbcast takes two arrays"));
    };
    if c.dims == v.dims {
        return Ok(a[0].clone());
    }
    let ((cm, cn), (vm, vn)) = (dims2(c), dims2(v));
    if (vm != 1 && vm != cm) || (vn != 1 && vn != cn) {
        return Err(it.err("internal error: _unbcast of incompatible shapes"));
    }
    let vdims = v.dims.clone();
    let cv = crate::builtins::f64s(it, &a[0])?;
    let mut r = vec![0.0; vm * vn];
    for j in 0..cn {
        for i in 0..cm {
            let (ri, rj) = (if vm == 1 { 0 } else { i }, if vn == 1 { 0 } else { j });
            r[ri + rj * vm] += cv[i + j * cm];
        }
    }
    Ok(Value::arr(Array { dims: vdims, data: ArrData::F64(r) }))
}

/// `_bassign(v, x)`: the value of `x` after `x .= v` (compiled code; the fuser writes the usual
/// case, equal shapes, as a loop).
fn b_bassign(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() != 2 {
        return Err(it.err("MethodError: _bassign takes 2 arguments"));
    }
    let mut x = a.pop().unwrap();
    crate::index::broadcast_assign(&mut x, a.pop().unwrap()).map_err(|m| it.err(m))?;
    Ok(x)
}

/// `_bcastto(t, d)`: `t` (a number or an array) broadcast to the shape of the array `d`. Returns
/// `t` itself when the shapes agree. The fuser compiles the agreeing case inline.
fn b_bcastto(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some(Value::Arr(d)) = a.get(1) else {
        return Err(it.err("MethodError: _bcastto takes an array as its second argument"));
    };
    let ddims = d.dims.clone();
    let (dm, dn) = dims2(d);
    let r = match a.first() {
        Some(Value::Arr(t)) => {
            if t.dims == ddims {
                return Ok(a[0].clone());
            }
            let (tm, tn) = dims2(t);
            if (tm != 1 && tm != dm) || (tn != 1 && tn != dn) {
                return Err(it.err("internal error: _bcastto of incompatible shapes"));
            }
            let tv = crate::builtins::f64s(it, &a[0])?;
            let mut r = Vec::with_capacity(dm * dn);
            for j in 0..dn {
                for i in 0..dm {
                    r.push(tv[if tm == 1 { 0 } else { i } + if tn == 1 { 0 } else { j } * tm]);
                }
            }
            r
        }
        Some(x) => {
            let x = crate::builtins::to_f64(it, x)?;
            vec![x; dm * dn]
        }
        None => return Err(it.err("MethodError: _bcastto takes 2 arguments")),
    };
    Ok(Value::arr(Array { dims: ddims, data: ArrData::F64(r) }))
}

/// `_reshapeas(a, like)`: the elements of `a` with the dimensions of `like` (pullback of `v'` for
/// a vector `v`, and of `vec(A)`).
fn b_reshapeas(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (Some(Value::Arr(x)), Some(Value::Arr(l))) = (a.first(), a.get(1)) else {
        return Err(it.err("MethodError: _reshapeas takes two arrays"));
    };
    let dims = l.dims.clone();
    if x.dims.iter().product::<usize>() != dims.iter().product::<usize>() {
        return Err(it.err("internal error: _reshapeas of different lengths"));
    }
    let v = crate::builtins::f64s(it, &a[0])?;
    Ok(Value::arr(Array { dims, data: ArrData::F64(v) }))
}

/// `_diagadj(s, A)`: a zero matrix shaped like `A` with `s` on its diagonal (pullback of `diag`;
/// of `tr` for a number `s`).
fn b_diagadj(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some(Value::Arr(l)) = a.get(1) else {
        return Err(it.err("MethodError: _diagadj takes a vector and a matrix"));
    };
    let (m, n) = dims2(l);
    // (a number: that times the identity, the pullback of `tr`)
    let s = match &a[0] {
        Value::Arr(_) => crate::builtins::f64s(it, &a[0])?,
        x => vec![crate::builtins::to_f64(it, x)?; m.min(n)],
    };
    let mut r = vec![0.0; m * n];
    for (i, x) in s.iter().enumerate().take(m.min(n)) {
        r[i + i * m] = *x;
    }
    Ok(Value::arr(Array { dims: vec![m, n], data: ArrData::F64(r) }))
}

/// `_outer(u, v)` = u * v' (pullback of a matrix-vector product with respect to the matrix).
fn b_outer(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() != 2 {
        return Err(it.err("MethodError: _outer takes 2 arguments"));
    }
    let u = crate::builtins::f64s(it, &a[0])?;
    let v = crate::builtins::f64s(it, &a[1])?;
    let mut d = Vec::with_capacity(u.len() * v.len());
    for vj in &v {
        d.extend(u.iter().map(|ui| ui * vj));
    }
    Ok(Value::arr(Array { dims: vec![u.len(), v.len()], data: ArrData::F64(d) }))
}
