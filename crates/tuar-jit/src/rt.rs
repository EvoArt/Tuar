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
    let msg = if id < 0 { tuple_bounds_msg(-id as usize, &i.to_string()) } else { fixed_bounds_msg(Kind::SArr(id as u32), &i.to_string()) };
    ctx(c).raise(site as u32, msg);
}

pub(crate) fn tuple_bounds_msg(n: usize, i: &str) -> String {
    format!("BoundsError: attempt to access {n}-element tuple at index [{i}]")
}

/// Out-of-bounds `a[i]` / `a[i, j]` (`n` indices).
pub extern "C" fn jit_raise_bounds(c: *mut JitCtx, site: u64, a: *const Array, n: i64, i: i64, j: i64) {
    // SAFETY: `a` is the array's `Rc` pointer, kept alive by the interpreter during the call.
    let arr = unsafe { &*a };
    let idx: Vec<Value> = if n == 1 { vec![Value::Int(i)] } else { vec![Value::Int(i), Value::Int(j)] };
    ctx(c).raise(site as u32, tuar_vm::index::bounds_err(arr, &idx));
}

/// Out-of-bounds `a[i, j, k]`.
pub extern "C" fn jit_raise_bounds3(c: *mut JitCtx, site: u64, a: *const Array, i: i64, j: i64, k: i64) {
    // SAFETY: as `jit_raise_bounds`
    let arr = unsafe { &*a };
    ctx(c).raise(site as u32, tuar_vm::index::bounds_err(arr, &[Value::Int(i), Value::Int(j), Value::Int(k)]));
}

pub extern "C" fn jit_powi(c: *mut JitCtx, site: u64, a: i64, b: i64) -> i64 {
    if b < 0 {
        if a == 1 {
            return 1;
        }
        if a == -1 {
            return if b % 2 == 0 { 1 } else { -1 };
        }
        ctx(c).raise(site as u32, tuar_vm::interp::neg_pow_error(b));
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

/// How far back from an array pointer (`Rc::into_raw`) its strong count is, the weak count
/// following it, if `Rc`'s layout is the one native code's inline uniqueness check assumes
/// (checked once; `None`: always call `jit_unique`).
pub fn rc_count_offset() -> Option<i32> {
    static OFF: std::sync::OnceLock<Option<i32>> = std::sync::OnceLock::new();
    *OFF.get_or_init(|| {
        let a = Rc::new(Array { dims: vec![0], data: ArrData::F64(Vec::new()) });
        let p = Rc::as_ptr(&a) as *const usize;
        // SAFETY: reads within the `Rc` allocation's header, which precedes the value
        let at = |b: usize| unsafe { *p.sub(b) };
        let off = std::mem::size_of::<usize>();
        let ok1 = at(2) == 1 && at(1) == 1;
        let b = a.clone();
        let w = Rc::downgrade(&a);
        let ok2 = at(2) == 2 && at(1) == 2;
        drop((b, w));
        (ok1 && ok2 && std::mem::align_of::<Array>() <= off).then_some(2 * off as i32)
    })
}

/// `root.f.g[i...] = v` in place (`#mpath_set`) when every value on the path is held only there:
/// 1 if done, 0 if the runtime's general assignment must run (it copies on write, converts,
/// raises). `root` is a mutable struct; `path` packs the steps (`codegen::mpath_code`): their
/// count in bits 60..63, then 14 bits per step, a field index and (bits 12..13) what holds the
/// field (0: the mutable struct, 1: a struct, 2: a named tuple). `float`: `v` is a Float64's bits.
pub extern "C" fn jit_mpath_fast(root: u64, path: u64, v: u64, float: u64, nidx: u64, i1: i64, i2: i64) -> u64 {
    use tuar_vm::value::StructVal;
    // SAFETY: native code passes a live mutable struct's `RefCell` pointer
    let cell = unsafe { &*(root as *const std::cell::RefCell<StructVal>) };
    let Ok(b) = cell.try_borrow() else { return 0 };
    let n = (path >> 60) as usize;
    let step = |s: usize| ((path >> (14 * s)) & 0xfff) as usize;
    let Some(mut v_at) = b.fields.get(step(0)) else { return 0 };
    for s in 1..n {
        let holder = (path >> (14 * s + 12)) & 3;
        v_at = match (holder, v_at) {
            (1, Value::Struct(sv)) if Rc::strong_count(sv) == 1 => match sv.fields.get(step(s)) {
                Some(x) => x,
                None => return 0,
            },
            (2, Value::NamedTuple(nt)) if Rc::strong_count(nt) == 1 => match nt.1.get(step(s)) {
                Some(x) => x,
                None => return 0,
            },
            _ => return 0,
        };
    }
    let Value::Arr(a) = v_at else { return 0 };
    if Rc::strong_count(a) != 1 || Rc::weak_count(a) != 0 {
        return 0;
    }
    let lin = match (nidx, &a.dims[..]) {
        (1, [d]) if i1 >= 1 && i1 as usize <= *d => i1 as usize - 1,
        (2, [d1, d2]) if i1 >= 1 && i1 as usize <= *d1 && i2 >= 1 && i2 as usize <= *d2 => (i2 as usize - 1) * d1 + i1 as usize - 1,
        _ => return 0,
    };
    let p = arr_data_ptr(a);
    // SAFETY: `lin` is in bounds and the buffer is held only by this array, held only here
    // (native code writes unique buffers through their data pointer in the same way)
    match (&a.data, float != 0) {
        (ArrData::F64(_), true) => unsafe { *(p as *mut f64).add(lin) = f64::from_bits(v) },
        (ArrData::I64(_), false) => unsafe { *(p as *mut i64).add(lin) = v as i64 },
        _ => return 0,
    }
    1
}

/// Does the place `path` (as `jit_mpath_fast`'s, every step a field) inside mutable struct
/// `root` hold the value `#mfield_set` would write (the last of the call's arguments, as in
/// `jit_call_rt`)? 1: it does, so the assignment changes nothing.
pub extern "C" fn jit_mfield_same(root: u64, path: u64, d: *const RtDesc, words: *const u64) -> u64 {
    use tuar_vm::value::StructVal;
    thread_local!(static BUF: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) });
    // SAFETY: native code passes a live mutable struct's `RefCell` pointer, the call site's
    // descriptor and the words of its arguments
    let (cell, d) = unsafe { (&*(root as *const std::cell::RefCell<StructVal>), &*d) };
    if d.pending.is_some() || d.args.len() != 4 {
        return 0;
    }
    let Ok(b) = cell.try_borrow() else { return 0 };
    let n = (path >> 60) as usize;
    let step = |s: usize| ((path >> (14 * s)) & 0xfff) as usize;
    let Some(mut v_at) = b.fields.get(step(0)) else { return 0 };
    for s in 1..n {
        let holder = (path >> (14 * s + 12)) & 3;
        v_at = match (holder, v_at) {
            (1, Value::Struct(sv)) => match sv.fields.get(step(s)) {
                Some(x) => x,
                None => return 0,
            },
            (2, Value::NamedTuple(nt)) => match nt.1.get(step(s)) {
                Some(x) => x,
                None => return 0,
            },
            _ => return 0,
        };
    }
    let k = d.args[3];
    if !tuar_vm::tier::kinds_hold() && !fits(k, v_at) {
        return 0;
    }
    let off: usize = d.args[..3].iter().map(|k| k.words()).sum();
    BUF.with(|buf| {
        let mut buf = buf.borrow_mut();
        buf.clear();
        k.push_words(v_at, &mut buf);
        // SAFETY: native code stored `k.words()` words for the value after the other arguments
        let new = unsafe { std::slice::from_raw_parts(words.add(off), k.words()) };
        (buf.len() == new.len() && buf[..] == *new) as u64
    })
}

/// `fill!` of an array of Float64 or Int64 held only by the caller.
pub extern "C" fn jit_fill_words(p: *mut u64, n: u64, bits: u64) {
    if n > 0 {
        // SAFETY: the array's `n` elements, of one word each
        unsafe { std::slice::from_raw_parts_mut(p, n as usize) }.fill(bits);
    }
}

/// `maximum` (`max` 1) or `minimum` of `n > 0` Float64s: NaN if there is one; `-0.0 < 0.0`.
pub extern "C" fn jit_extreme_f(p: *const f64, n: u64, max: u64) -> f64 {
    // SAFETY: the array's elements
    let x = unsafe { std::slice::from_raw_parts(p, n as usize) };
    let mut best = x[0];
    for &v in x {
        if v.is_nan() {
            return v;
        }
        let o = v.total_cmp(&best);
        if (max != 0 && o.is_gt()) || (max == 0 && o.is_lt()) {
            best = v;
        }
    }
    best
}

/// `maximum` (`max` 1) or `minimum` of `n > 0` Int64s.
pub extern "C" fn jit_extreme_i(p: *const i64, n: u64, max: u64) -> i64 {
    // SAFETY: the array's elements
    let x = unsafe { std::slice::from_raw_parts(p, n as usize) };
    if max != 0 { x.iter().copied().max().unwrap_or(0) } else { x.iter().copied().min().unwrap_or(0) }
}

/// `rand(rng)` of a `Xoshiro`.
pub extern "C" fn jit_rand(p: u64) -> f64 {
    // SAFETY: a live mutable struct (its definition checked in inference)
    tuar_vm::stats::xoshiro_f64(unsafe { &*(p as *const std::cell::RefCell<tuar_vm::value::StructVal>) })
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

/// `fill(x, d1[, d2])` / `zeros(Int, ...)` / `ones(Int, ...)`.
pub extern "C" fn jit_fill_i(ndims: i64, d1: i64, d2: i64, x: i64) -> *const Array {
    let dims: Vec<usize> = [d1, d2][..ndims as usize].iter().map(|d| (*d).max(0) as usize).collect();
    let n = dims.iter().product();
    new_array(Array { dims, data: ArrData::I64(vec![x; n]) })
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
        (Kind::Func(_) | Kind::Const(_), v) => {
            if !fits(k, &v) {
                return Err(v);
            }
        }
        (Kind::Rec(_), v @ Value::Struct(_)) => {
            if !fits(k, &v) {
                return Err(v);
            }
            let Value::Struct(s) = &v else { unreachable!() };
            put(0, Rc::as_ptr(s) as u64);
            // (native code holds it unreferenced: keep it alive until the outermost call returns)
            tuar_vm::tier::pin(v);
        }
        (Kind::Closure(_), v @ Value::Closure(_)) => {
            if !fits(k, &v) {
                return Err(v);
            }
            let Value::Closure(c) = &v else { unreachable!() };
            let xs: Vec<Value> = c.captures.to_vec();
            let mut off = 0;
            for (k, x) in k.elts().unwrap().iter().zip(xs) {
                // SAFETY: the field's words lie within the value's
                unbox(x, *k, unsafe { out.add(off) })?;
                off += k.words();
            }
        }
        (Kind::MRef(_), v @ (Value::MStruct(_) | Value::Cell(_))) => {
            if !fits(k, &v) {
                return Err(v);
            }
            let (Value::MStruct(m) | Value::Cell(m)) = &v else { unreachable!() };
            put(0, Rc::as_ptr(m) as u64);
            // (native code holds it unreferenced: keep it alive until the outermost call returns)
            tuar_vm::tier::pin(v);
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
        (Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF | Kind::MatI | Kind::Arr3F | Kind::Arr3I, Value::Arr(mut a)) => {
            // T0 makes some empty results `Vector{Any}`; compiled code has a concrete type
            if a.len() == 0 && matches!(a.data, ArrData::Any(_)) {
                let data = match k {
                    Kind::VecI | Kind::MatI | Kind::Arr3I => ArrData::I64(Vec::new()),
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
        (k, Value::Gpu(a)) if fits(k, &Value::Gpu(a.clone())) => {
            put(1, 0);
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
        (Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF | Kind::MatI | Kind::Arr3F | Kind::Arr3I, Value::Arr(a)) => (a.len() == 0 && matches!(a.data, ArrData::Any(_))) || Kind::of(v) == Some(k),
        // (the element type does not matter to compiled code, which only passes these on)
        (_, Value::Gpu(a)) => matches!((k, a.dims.len()), (Kind::VecG | Kind::IdxG, 1) | (Kind::MatG, 2)),
        (Kind::Struct(def), Value::Struct(st)) => st.def == def,
        (Kind::Rec(id), Value::Struct(st)) => {
            let (def, fs) = tuar_vm::tier::rec_parts(id);
            st.def == def && fs.len() == st.fields.len() && fs.iter().zip(st.fields.iter()).all(|(k, x)| *k == tuar_vm::tier::DROPPED || fits(*k, x))
        }
        (Kind::SArr(_), Value::SArr(_)) | (Kind::MRef(_), Value::MStruct(_) | Value::Cell(_)) | (Kind::Closure(_), Value::Closure(_)) | (Kind::Const(_), _) => Kind::of(v) == Some(k),
        (Kind::Func(f), Value::Func(g)) => f == *g,
        (Kind::Nothing, Value::Nothing) | (Kind::Bool, Value::Bool(_)) | (Kind::Int, Value::Int(_)) | (Kind::Float, Value::Float(_)) => true,
        _ => false,
    }
}

/// How a field read writes a value of some kind as words, worked out when the read is compiled.
pub enum Plan {
    /// A known function, symbol, type or `nothing`: no words.
    Unit,
    Int,
    Float,
    Bool,
    /// An array of this many dimensions with elements of kind Float, Int or Bool.
    Arr(Kind, usize),
    Rec,
    MRef,
    /// The elements of a tuple, named tuple or closure (its captured values).
    Seq(Holder, Vec<Plan>),
}

#[derive(Clone, Copy, PartialEq)]
pub enum Holder {
    Tuple,
    Named,
    Closure,
}

pub fn holder(k: Kind) -> Option<Holder> {
    match k {
        Kind::Tuple(_) => Some(Holder::Tuple),
        Kind::NTuple(_) => Some(Holder::Named),
        Kind::Closure(_) => Some(Holder::Closure),
        _ => None,
    }
}

impl Plan {
    /// (`None`: left to `unbox`)
    fn of(k: Kind) -> Option<Plan> {
        Some(match k {
            Kind::Nothing | Kind::Func(_) | Kind::Const(_) => Plan::Unit,
            Kind::Int => Plan::Int,
            Kind::Float => Plan::Float,
            Kind::Bool => Plan::Bool,
            Kind::VecF => Plan::Arr(Kind::Float, 1),
            Kind::VecI => Plan::Arr(Kind::Int, 1),
            Kind::VecB => Plan::Arr(Kind::Bool, 1),
            Kind::MatF => Plan::Arr(Kind::Float, 2),
            Kind::MatI => Plan::Arr(Kind::Int, 2),
            Kind::Arr3F => Plan::Arr(Kind::Float, 3),
            Kind::Arr3I => Plan::Arr(Kind::Int, 3),
            Kind::Rec(_) => Plan::Rec,
            Kind::MRef(_) => Plan::MRef,
            Kind::VecG | Kind::MatG | Kind::IdxG => return None,
            Kind::Tuple(_) | Kind::NTuple(_) | Kind::Closure(_) => Plan::Seq(holder(k)?, k.elts()?.iter().map(|k| Plan::of(*k)).collect::<Option<_>>()?),
            Kind::Struct(_) | Kind::SArr(_) => return None,
        })
    }

    /// Is `v` laid out as this plan reads it? (That its kind is the expected one is known: what
    /// may still differ is an empty array of another element type, which `unbox` converts.)
    fn reads(&self, v: &Value) -> bool {
        match (self, v) {
            (Plan::Unit, _) | (Plan::Int, Value::Int(_)) | (Plan::Float, Value::Float(_)) | (Plan::Bool, Value::Bool(_)) | (Plan::Rec, Value::Struct(_)) | (Plan::MRef, Value::MStruct(_) | Value::Cell(_)) => true,
            (Plan::Arr(e, n), Value::Arr(a)) => a.dims.len() == *n && matches!((e, &a.data), (Kind::Float, ArrData::F64(_)) | (Kind::Int, ArrData::I64(_)) | (Kind::Bool, ArrData::Bool(_))),
            (Plan::Seq(_, ps), v) => parts_of(v).is_some_and(|xs| xs.len() == ps.len() && ps.iter().zip(xs).all(|(p, x)| p.reads(x))),
            _ => false,
        }
    }

    /// Write the words of `v` (`reads`) at `out`, with a reference to each array; how many.
    ///
    /// # Safety
    /// `out` has room for the words of the plan's kind.
    unsafe fn write(&self, v: &Value, out: *mut u64) -> usize {
        // SAFETY: (caller)
        unsafe {
            match (self, v) {
                (Plan::Int, Value::Int(i)) => *out = *i as u64,
                (Plan::Float, Value::Float(x)) => *out = x.to_bits(),
                (Plan::Bool, Value::Bool(b)) => *out = *b as u64,
                (Plan::Arr(_, n), Value::Arr(a)) => {
                    *out.add(1) = arr_data_ptr(a);
                    for (i, d) in a.dims.iter().enumerate() {
                        *out.add(2 + i) = *d as u64;
                    }
                    *out = Rc::into_raw(a.clone()) as u64;
                    return 2 + n;
                }
                // (native code holds these unreferenced: kept alive until the outermost call returns)
                (Plan::Rec, Value::Struct(s)) => {
                    *out = Rc::as_ptr(s) as u64;
                    tuar_vm::tier::pin(v.clone());
                }
                (Plan::MRef, Value::MStruct(m) | Value::Cell(m)) => {
                    *out = Rc::as_ptr(m) as u64;
                    tuar_vm::tier::pin(v.clone());
                }
                (Plan::Seq(_, ps), v) => {
                    let mut off = 0;
                    for (p, x) in ps.iter().zip(parts_of(v).unwrap_or(&[])) {
                        off += p.write(x, out.add(off));
                    }
                    return off;
                }
                _ => return 0,
            }
        }
        1
    }
}

/// The elements of a tuple or named tuple, a closure's captured values.
fn parts_of(v: &Value) -> Option<&[Value]> {
    match v {
        Value::Tuple(t) => Some(&t[..]),
        Value::NamedTuple(nt) => Some(&nt.1[..]),
        Value::Closure(c) => Some(&c.captures[..]),
        _ => None,
    }
}

/// A read of a field (or of one element of the tuple in it) of a struct held by reference.
pub struct FieldPlan {
    /// The struct is mutable (`Kind::MRef`), or not (`Kind::Rec`).
    pub mutable: bool,
    def: u32,
    pub field: usize,
    /// The field's kind.
    pub kind: Kind,
    pub part: Option<u32>,
    /// `None`: always by `unbox`.
    pub plan: Option<Plan>,
    /// The struct this read gave last and the pin count then (`tier::pin_gen_at`): while that is
    /// the count, it is still pinned.
    pub pinned: std::cell::Cell<[u64; 2]>,
}

impl FieldPlan {
    pub fn new(mutable: bool, def: u32, field: usize, kind: Kind, part: Option<u32>) -> FieldPlan {
        let k = match part {
            Some(j) => kind.elts().and_then(|es| es.get(j as usize).copied()),
            None => Some(kind),
        };
        FieldPlan { mutable, def, field, kind, part, plan: k.and_then(Plan::of), pinned: std::cell::Cell::new([0, 0]) }
    }
}

/// `x.f`, or element `part` of it, of a struct held by reference: its words at `out`, with a
/// reference to each array in it. Raises if the field no longer holds a value of the kind the code
/// was compiled for (an untyped field given a value of another type since).
pub extern "C" fn jit_field(c: *mut JitCtx, site: u64, p: u64, plan: *const FieldPlan, out: *mut u64) {
    use tuar_vm::value::StructVal;
    // SAFETY: the plan made for this read; `p` is a live struct (an argument, or pinned)
    let pl = unsafe { &*plan };
    let borrowed;
    let fields: &[Value] = if pl.mutable {
        match unsafe { &*(p as *const std::cell::RefCell<StructVal>) }.try_borrow() {
            Ok(s) => {
                borrowed = s;
                &borrowed.fields
            }
            Err(_) => {
                ctx(c).raise(site as u32, "a mutable struct is being changed while compiled code reads it".into());
                return;
            }
        }
    } else {
        unsafe { &(*(p as *const StructVal)).fields }
    };
    let whole = &fields[pl.field];
    if let (Some(plan), true) = (&pl.plan, tuar_vm::tier::kinds_hold()) {
        let v = match pl.part {
            Some(j) => parts_of(whole).and_then(|xs| xs.get(j as usize)),
            None => Some(whole),
        };
        if let Some(v) = v.filter(|v| plan.reads(v)) {
            // SAFETY: native code reserved the words of the kind the plan was made from
            unsafe { plan.write(v, out) };
            if let Plan::Rec | Plan::MRef = plan {
                pl.pinned.set(unsafe { [*out, *tuar_vm::tier::pin_gen_at()] });
            }
            return;
        }
    }
    let r = match pl.part {
        Some(j) if fits(pl.kind, whole) => {
            let k = pl.kind.elts().expect("tuple-like field")[j as usize];
            unbox(parts_of(whole).expect("tuple-like field")[j as usize].clone(), k, out)
        }
        Some(_) => Err(whole.clone()),
        None => unbox(whole.clone(), pl.kind, out),
    };
    if let Err(v) = r {
        // SAFETY: the context's interpreter is live while native code runs
        let it = unsafe { &*(*c).interp };
        let d = &it.types.structs[pl.def as usize];
        let msg = format!("field `{}` of a `{}` now holds a {}, not the {} compiled code was made for", d.fields[pl.field], d.name, it.type_name_of(&v), pl.kind.name());
        ctx(c).raise(site as u32, msg);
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
        ("jit_raise_bounds3", jit_raise_bounds3 as *const u8, "iiiiii", ""),
        ("jit_powi", jit_powi as *const u8, "iiii", "i"),
        ("jit_powf", jit_powf as *const u8, "iiff", "f"),
        ("jit_pow_fi", jit_pow_fi as *const u8, "fi", "f"),
        ("jit_fmod", jit_fmod as *const u8, "ff", "f"),
        ("jit_rem", jit_rem as *const u8, "iiii", "i"),
        ("jit_div", jit_div as *const u8, "iiii", "i"),
        ("jit_math1", jit_math1 as *const u8, "if", "f"),
        ("jit_math2", jit_math2 as *const u8, "iff", "f"),
        ("jit_math3", jit_math3 as *const u8, "ifff", "f"),
        ("jit_fill_words", jit_fill_words as *const u8, "iii", ""),
        ("jit_extreme_f", jit_extreme_f as *const u8, "iii", "f"),
        ("jit_extreme_i", jit_extreme_i as *const u8, "iii", "i"),
        ("jit_rand", jit_rand as *const u8, "i", "f"),
        ("jit_inc", jit_inc as *const u8, "i", ""),
        ("jit_dec", jit_dec as *const u8, "i", ""),
        ("jit_unique", jit_unique as *const u8, "i", "i"),
        ("jit_data", jit_data as *const u8, "i", "i"),
        ("jit_fill_f", jit_fill_f as *const u8, "iiif", "i"),
        ("jit_fill_i", jit_fill_i as *const u8, "iiii", "i"),
        ("jit_fill_b", jit_fill_b as *const u8, "ii", "i"),
        ("jit_newvec", jit_newvec as *const u8, "iii", "i"),
        ("jit_set_final", jit_set_final as *const u8, "ii", ""),
        ("jit_drop_final", jit_drop_final as *const u8, "i", ""),
        ("jit_call_rt", jit_call_rt as *const u8, "iiiii", ""),
        ("jit_mpath_fast", jit_mpath_fast as *const u8, "iiiiiii", "i"),
        ("jit_mfield_same", jit_mfield_same as *const u8, "iiii", "i"),
        ("jit_field", jit_field as *const u8, "iiiii", ""),
        ("jit_tape_grow_f", jit_tape_grow_f as *const u8, "i", ""),
        ("jit_tape_grow_i", jit_tape_grow_i as *const u8, "i", ""),
    ]
}
