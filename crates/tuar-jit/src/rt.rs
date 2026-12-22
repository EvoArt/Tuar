//! Runtime helpers called from native code (C ABI). Each mirrors the T0 interpreter exactly,
//! including error messages, so both tiers behave identically.
use tuar_syntax::fmt::fmt_float;
use tuar_vm::builtins::MATH1;
use tuar_vm::interp::Ctrl;
use tuar_vm::interp::pow_int;
use tuar_vm::lower::BinOp;
use tuar_vm::tier::{JitCtx, Kind, arr_data_ptr};
use tuar_vm::value::{ArrData, Array, Value};
use std::rc::Rc;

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

/// A broadcast over vectors whose lengths differ (and are not 1).
pub const BCAST_LEN_MSG: &str = "DimensionMismatch: arrays could not be broadcast to a common size";

pub extern "C" fn jit_raise_bcast(c: *mut JitCtx, site: u64) {
    ctx(c).raise(site as u32, BCAST_LEN_MSG.into());
}

pub extern "C" fn jit_raise_dim(c: *mut JitCtx, site: u64) {
    ctx(c).raise(site as u32, "ArgumentError: dimension out of range".into());
}

pub extern "C" fn jit_raise_domain(c: *mut JitCtx, site: u64, f: i64, x: f64) {
    let name = MATH1[f as usize].0;
    ctx(c).raise(site as u32, format!("DomainError with {}:\n{name} was called with an argument outside its real domain.", fmt_float(x)));
}

/// The error of `v[i]` for a fixed-size array of kind `k` (as `tuar_vm::index::getindex`'s).
pub fn fixed_bounds_msg(k: Kind, i: &str) -> String {
    let reg = tuar_vm::value::TypeRegistry::default();
    let ts: Vec<String> = k.elts().map_or(Vec::new(), |e| e.iter().map(|k| reg.type_name(&k.jtype())).collect());
    format!("BoundsError: attempt to access Tuple{{{}}} at index [{i}]", ts.join(", "))
}

pub extern "C" fn jit_raise_fixed(c: *mut JitCtx, site: u64, id: i64, i: i64) {
    ctx(c).raise(site as u32, fixed_bounds_msg(Kind::SArr(id as u32), &i.to_string()));
}

/// Out-of-bounds `a[i]` / `a[i, j]` (`n` indices).
pub extern "C" fn jit_raise_bounds(c: *mut JitCtx, site: u64, a: *const Array, n: i64, i: i64, j: i64) {
    // SAFETY: `a` is the array's `Rc` pointer, kept alive by the interpreter during the call.
    let arr = unsafe { &*a };
    let idx: Vec<Value> = if n == 1 { vec![Value::Int(i)] } else { vec![Value::Int(i), Value::Int(j)] };
    ctx(c).raise(site as u32, tuar_vm::index::bounds_err(arr, &idx));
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
    tuar_vm::jmath::pow(a, b)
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

/// Derivative code (`ad`): a tape is full; make room (pushes and pops are inline).
pub extern "C" fn jit_tape_grow_f(c: *mut JitCtx) {
    ctx(c).tape_f.grow();
}

pub extern "C" fn jit_tape_grow_i(c: *mut JitCtx) {
    ctx(c).tape_i.grow();
}

pub extern "C" fn jit_math1(f: i64, x: f64) -> f64 {
    (MATH1[f as usize].1)(x)
}

pub extern "C" fn jit_math2(f: i64, x: f64, y: f64) -> f64 {
    (tuar_vm::builtins::MATH2[f as usize].1)(x, y)
}

pub extern "C" fn jit_math3(f: i64, x: f64, y: f64, z: f64) -> f64 {
    (tuar_vm::builtins::MATH3[f as usize].1)(x, y, z)
}

// ----------------------------------------------------------------------------- arrays
// Arrays are `Rc<Array>`; native code holds the pointer `Rc::into_raw`/`Rc::as_ptr` returns.

/// Take a reference.
pub extern "C" fn jit_inc(a: *const Array) {
    // SAFETY: `a` is a live array pointer owned by native code or the interpreter.
    unsafe { Rc::increment_strong_count(a) }
}

/// Release a reference (frees the array when it was the last one).
pub extern "C" fn jit_dec(a: *const Array) {
    // SAFETY: native code owns one reference to `a`.
    unsafe { Rc::decrement_strong_count(a) }
}

/// Copy on write: `a` itself if unique, else a copy (and `a`'s reference is released).
pub extern "C" fn jit_unique(a: *const Array) -> *const Array {
    // SAFETY: native code owns one reference to `a`, which it hands over.
    let mut rc = unsafe { Rc::from_raw(a) };
    Rc::make_mut(&mut rc);
    Rc::into_raw(rc)
}

/// Address of the first element.
pub extern "C" fn jit_data(a: *const Array) -> u64 {
    // SAFETY: `a` is a live array pointer.
    arr_data_ptr(unsafe { &*a })
}

fn new_array(a: Array) -> *const Array {
    Rc::into_raw(Rc::new(a))
}

/// `fill(x, d1[, d2])` / `zeros` / `ones` of Float64 (negative dimensions count as 0, as T0's).
pub extern "C" fn jit_fill_f(ndims: i64, d1: i64, d2: i64, x: f64) -> *const Array {
    let dims: Vec<usize> = [d1, d2][..ndims as usize].iter().map(|d| (*d).max(0) as usize).collect();
    let n = dims.iter().product();
    new_array(Array { dims, data: ArrData::F64(vec![x; n]) })
}

/// `fill(x, n)` / `zeros(Int, n)` / `ones(Int, n)`.
pub extern "C" fn jit_fill_i(n: i64, x: i64) -> *const Array {
    let n = n.max(0) as usize;
    new_array(Array { dims: vec![n], data: ArrData::I64(vec![x; n]) })
}

/// `fill(x::Bool, n)` (fused broadcasts giving a `Vector{Bool}`).
pub extern "C" fn jit_fill_b(n: i64, x: i64) -> *const Array {
    let n = n.max(0) as usize;
    new_array(Array { dims: vec![n], data: ArrData::Bool(vec![x != 0; n]) })
}

/// A vector of `n` zeros to be filled (`float`: Float64, else Int64). T0 makes empty
/// comprehensions `Vector{Any}`, so `n <= 0` with `any_if_empty` gives `Any[]`.
pub extern "C" fn jit_newvec(float: i64, n: i64, any_if_empty: i64) -> *const Array {
    let n = n.max(0) as usize;
    let data = match (n, any_if_empty != 0, float != 0) {
        (0, true, _) => ArrData::Any(Vec::new().into()),
        (_, _, true) => ArrData::F64(vec![0.0; n]),
        (_, _, false) => ArrData::I64(vec![0; n]),
    };
    new_array(Array { dims: vec![n], data })
}

/// An in-out function raised: hand back its argument's final value (a reference).
pub extern "C" fn jit_set_final(c: *mut JitCtx, a: *const Array) {
    ctx(c).final_ = a as u64;
}

/// A callee in-out function raised, but its argument is a local of the caller: release it.
pub extern "C" fn jit_drop_final(c: *mut JitCtx) {
    let p = std::mem::replace(&mut ctx(c).final_, 0);
    if p != 0 {
        jit_dec(p as *const Array);
    }
}

// ----------------------------------------------------------------------------- runtime calls

/// What a runtime call computes.
pub enum RtFn {
    /// A builtin (generic function id).
    Builtin(u32),
    /// T0's broadcast of a function / operator.
    Broadcast(Value, Option<BinOp>),
}

/// A call site of a builtin from native code (leaked: lives as long as the code).
pub struct RtDesc {
    pub f: RtFn,
    pub args: Vec<Kind>,
    pub ret: Kind,
    /// `f!(x, ...)`: the first argument is owned (handed over); its final value comes back after
    /// the result.
    pub inout: bool,
    /// Precompiled code: the descriptor by name (`aot::desc_ser`), resolved on its first call.
    pub pending: Option<Box<str>>,
}

impl RtDesc {
    pub fn new(f: RtFn, args: Vec<Kind>, ret: Kind, inout: bool) -> RtDesc {
        RtDesc { f, args, ret, inout, pending: None }
    }
}

/// Write `v` (of kind `k`) as flattened words at `out`. Arrays come with a reference.
fn unbox(v: Value, k: Kind, out: *mut u64) -> Result<(), Value> {
    // SAFETY: native code reserved `k.words()` words at `out`.
    let put = |i: usize, w: u64| unsafe { *out.add(i) = w };
    match (k, v) {
        (Kind::Nothing, Value::Nothing) => {}
        (Kind::Struct(def), Value::Struct(st)) if st.def == def => {
            let mut ws = Vec::with_capacity(k.words());
            tuar_vm::tier::struct_words(&st, &mut ws);
            for (i, w) in ws.into_iter().enumerate() {
                put(i, w);
            }
        }
        (Kind::Tuple(id), Value::Tuple(t)) => {
            let elts = tuar_vm::tier::tuple_elts(id);
            if elts.len() != t.len() {
                return Err(Value::Tuple(t));
            }
            // check every element first, so an error leaks no references
            if elts.iter().zip(t.iter()).any(|(k, x)| !fits(*k, x)) {
                return Err(Value::Tuple(t));
            }
            let mut off = 0;
            for (k, x) in elts.iter().zip(t.iter()) {
                // SAFETY: the element's words lie within the tuple's
                unbox(x.clone(), *k, unsafe { out.add(off) })?;
                off += k.words();
            }
        }
        (Kind::NTuple(id), Value::NamedTuple(nt)) => {
            if !fits(k, &Value::NamedTuple(nt.clone())) {
                return Err(Value::NamedTuple(nt));
            }
            let mut off = 0;
            for (k, x) in tuar_vm::tier::ntuple_parts(id).1.iter().zip(nt.1.iter()) {
                // SAFETY: the element's words lie within the named tuple's
                unbox(x.clone(), *k, unsafe { out.add(off) })?;
                off += k.words();
            }
        }
        (Kind::SArr(_), Value::SArr(a)) if Kind::of(&Value::SArr(a.clone())) == Some(k) => {
            let mut ws = Vec::with_capacity(k.words());
            k.push_words(&Value::SArr(a), &mut ws);
            for (i, w) in ws.into_iter().enumerate() {
                put(i, w);
            }
        }
        (Kind::Bool, Value::Bool(b)) => put(0, b as u64),
        (Kind::Int, Value::Int(i)) => put(0, i as u64),
        (Kind::Float, Value::Float(x)) => put(0, x.to_bits()),
        (Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF, Value::Arr(mut a)) => {
            // T0 makes some empty results `Vector{Any}`; compiled code has a concrete type
            if a.len() == 0 && matches!(a.data, ArrData::Any(_)) {
                let data = match k {
                    Kind::VecI => ArrData::I64(Vec::new()),
                    Kind::VecB => ArrData::Bool(Vec::new()),
                    _ => ArrData::F64(Vec::new()),
                };
                a = Rc::new(Array { dims: a.dims.clone(), data });
            }
            if Kind::of(&Value::Arr(a.clone())) != Some(k) {
                return Err(Value::Arr(a));
            }
            put(1, arr_data_ptr(&a));
            for (i, d) in a.dims.iter().enumerate() {
                put(2 + i, *d as u64);
            }
            put(0, Rc::into_raw(a) as u64);
        }
        (_, v) => return Err(v),
    }
    Ok(())
}

/// Can `unbox` write `v` as kind `k`?
fn fits(k: Kind, v: &Value) -> bool {
    match (k, v) {
        (Kind::Tuple(id), Value::Tuple(t)) => {
            let elts = tuar_vm::tier::tuple_elts(id);
            elts.len() == t.len() && elts.iter().zip(t.iter()).all(|(k, x)| fits(*k, x))
        }
        (Kind::NTuple(id), Value::NamedTuple(nt)) => {
            let (ns, es) = tuar_vm::tier::ntuple_parts(id);
            *ns == nt.0[..] && es.iter().zip(nt.1.iter()).all(|(k, x)| fits(*k, x))
        }
        (Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF, Value::Arr(a)) => (a.len() == 0 && matches!(a.data, ArrData::Any(_))) || Kind::of(v) == Some(k),
        (Kind::Struct(def), Value::Struct(st)) => st.def == def,
        (Kind::SArr(_), Value::SArr(_)) => Kind::of(v) == Some(k),
        (Kind::Nothing, Value::Nothing) | (Kind::Bool, Value::Bool(_)) | (Kind::Int, Value::Int(_)) | (Kind::Float, Value::Float(_)) => true,
        _ => false,
    }
}

/// Call a builtin (or broadcast) from native code: box the flattened arguments at `words`, call
/// through the interpreter, unbox the result (and, in-out, the final first argument) to `ret`.
/// Errors are recorded in the context with this function's frame (the caller checks the flag).
pub extern "C" fn jit_call_rt(c: *mut JitCtx, site: u64, d: *const RtDesc, words: *const u64, ret: *mut u64) {
    // SAFETY: `d` is the descriptor compiled into the call site; `c` is the live context, whose
    // `interp` is the interpreter that entered native code (and is not otherwise in use while
    // native code runs).
    let (d, it) = unsafe { (&mut *(d as *mut RtDesc), &mut *(*c).interp) };
    if let Some(s) = d.pending.take() {
        if let Err(e) = crate::aot::resolve_desc(it, d, &s) {
            it.jit_ctx.raise(site as u32, format!("internal error in precompiled code: {e}"));
            return;
        }
    }
    let d = &*d;
    let mut args: Vec<Value> = Vec::with_capacity(d.args.len());
    let mut w = 0usize;
    for (i, k) in d.args.iter().enumerate() {
        // SAFETY: native code stored `k.words()` words per argument.
        let word = |j: usize| unsafe { *words.add(w + j) };
        let ws: Vec<u64> = (0..k.words()).map(word).collect();
        // SAFETY: native code stored a flattened value of kind `k` (live arrays); borrowed
        // arguments get references of their own, the in-out argument's reference is handed over
        args.push(unsafe { k.from_words(&ws, d.inout && i == 0) });
        w += k.words();
    }
    let r = match &d.f {
        RtFn::Builtin(fid) => it.call_fid(*fid, &mut args, &[], None),
        RtFn::Broadcast(f, op) => tuar_vm::broadcast::broadcast(it, f, *op, std::mem::take(&mut args)),
    };
    let fin = if d.inout && !args.is_empty() { Some(args.swap_remove(0)) } else { None };
    let err = match r {
        Ok(v) => match unbox(v, d.ret, ret) {
            Ok(()) => match fin {
                Some(x) => {
                    // SAFETY: native code reserved room for the final value after the result
                    let out = unsafe { ret.add(d.ret.words()) };
                    match unbox(x, d.args[0], out) {
                        Ok(()) => return,
                        Err(x) => format!("internal JIT error: in-out argument became {}, expected {}", it.type_name_of(&x), d.args[0].name()),
                    }
                }
                None => return,
            },
            Err(v) => format!("internal JIT error: builtin returned {}, expected {}", it.type_name_of(&v), d.ret.name()),
        },
        Err(Ctrl::Err(mut e)) => {
            // in-out: the caller keeps the partial update, as in T0
            if let Some(Value::Arr(a)) = fin {
                it.jit_ctx.final_ = Rc::into_raw(a) as u64;
            }
            let cx = &mut *it.jit_ctx;
            let (_, line, _) = cx.site_info(site as u32);
            if e.trace.is_empty() {
                e.line = line;
            }
            cx.error = Some(*e);
            cx.err = 1;
            cx.trace(site as u32);
            return;
        }
        Err(_) => "break/continue outside a loop".to_string(),
    };
    it.jit_ctx.raise(site as u32, err);
}

/// (symbol, address, params, returns) of every helper; `f` = F64, `i` = I64.
pub fn helpers() -> Vec<(&'static str, *const u8, &'static str, &'static str)> {
    vec![
        ("jit_trace", jit_trace as *const u8, "ii", ""),
        ("jit_raise_stack", jit_raise_stack as *const u8, "ii", ""),
        ("jit_raise_div", jit_raise_div as *const u8, "ii", ""),
        ("jit_raise_step0", jit_raise_step0 as *const u8, "ii", ""),
        ("jit_raise_bcast", jit_raise_bcast as *const u8, "ii", ""),
        ("jit_raise_dim", jit_raise_dim as *const u8, "ii", ""),
        ("jit_raise_domain", jit_raise_domain as *const u8, "iiif", ""),
        ("jit_raise_fixed", jit_raise_fixed as *const u8, "iiii", ""),
        ("jit_raise_bounds", jit_raise_bounds as *const u8, "iiiiii", ""),
        ("jit_powi", jit_powi as *const u8, "iiii", "i"),
        ("jit_powf", jit_powf as *const u8, "iiff", "f"),
        ("jit_pow_fi", jit_pow_fi as *const u8, "fi", "f"),
        ("jit_fmod", jit_fmod as *const u8, "ff", "f"),
        ("jit_rem", jit_rem as *const u8, "iiii", "i"),
        ("jit_div", jit_div as *const u8, "iiii", "i"),
        ("jit_math1", jit_math1 as *const u8, "if", "f"),
        ("jit_math2", jit_math2 as *const u8, "iff", "f"),
        ("jit_math3", jit_math3 as *const u8, "ifff", "f"),
        ("jit_inc", jit_inc as *const u8, "i", ""),
        ("jit_dec", jit_dec as *const u8, "i", ""),
        ("jit_unique", jit_unique as *const u8, "i", "i"),
        ("jit_data", jit_data as *const u8, "i", "i"),
        ("jit_fill_f", jit_fill_f as *const u8, "iiif", "i"),
        ("jit_fill_i", jit_fill_i as *const u8, "ii", "i"),
        ("jit_fill_b", jit_fill_b as *const u8, "ii", "i"),
        ("jit_newvec", jit_newvec as *const u8, "iii", "i"),
        ("jit_set_final", jit_set_final as *const u8, "ii", ""),
        ("jit_drop_final", jit_drop_final as *const u8, "i", ""),
        ("jit_call_rt", jit_call_rt as *const u8, "iiiii", ""),
        ("jit_tape_grow_f", jit_tape_grow_f as *const u8, "i", ""),
        ("jit_tape_grow_i", jit_tape_grow_i as *const u8, "i", ""),
    ]
}
