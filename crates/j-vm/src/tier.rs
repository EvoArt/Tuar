//! Tiering between the T0 interpreter and native code (PLAN.md decision 5).
//!
//! The JIT itself lives in the `j-jit` crate and plugs in through [`JitBackend`]. This module owns
//! the interpreter side: per-(method, argument types) call counters, the policy for when to compile,
//! and the trampoline that passes unboxed arguments to native code.
//!
//! Native ABI: every argument is flattened into 64-bit words (see [`Kind::words`]). Arrays are
//! passed as `(Rc pointer, data pointer, dims...)`. An array parameter is either borrowed (the
//! caller keeps it alive) or owned (the caller hands over a unique reference). Arrays returned by
//! native code, including the final value of an in-out argument, come with a reference for the
//! caller. Native code never calls back into the interpreter; errors are reported through
//! [`JitCtx`].
use crate::interp::{Ctrl, Interp, JError, R};
use crate::lower::{Lambda, Node};
use crate::value::*;
use std::rc::Rc;

/// The value kinds native code works with unboxed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Nothing,
    Bool,
    Int,
    Float,
    /// `Vector{Float64}`
    VecF,
    /// `Vector{Int64}`
    VecI,
    /// `Vector{Bool}` (one byte per element)
    VecB,
    /// `Matrix{Float64}`
    MatF,
    /// A known function (a compile-time constant, no run-time representation). Only inside
    /// compiled code: arguments from the interpreter never have this kind.
    Func(u32),
    /// Another compile-time constant (e.g. a string), by index into the constant pool
    /// ([`const_value`]); only passed to builtins. Only inside compiled code.
    Const(u32),
    /// An immutable struct whose fields are all declared `Float64`, `Int64` or `Bool`
    /// ([`struct_layout`]): one word per field, in order.
    Struct(u32),
    /// A tuple of values of these kinds ([`tuple_elts`], interned by [`tuple_kind`]): its
    /// elements' words, in order. Arrays inside are held by reference like any array.
    Tuple(u32),
}

thread_local! {
    static LAYOUTS: std::cell::RefCell<Vec<Option<Rc<[Kind]>>>> = const { std::cell::RefCell::new(Vec::new()) };
    static TUPLES: std::cell::RefCell<(Vec<Rc<[Kind]>>, std::collections::HashMap<Vec<Kind>, u32>)> = std::cell::RefCell::new((Vec::new(), std::collections::HashMap::new()));
}

/// The kind of a tuple of values of kinds `elts` (interned: equal element kinds, equal kind).
pub fn tuple_kind(elts: &[Kind]) -> Kind {
    TUPLES.with(|t| {
        let mut t = t.borrow_mut();
        if let Some(id) = t.1.get(elts) {
            return Kind::Tuple(*id);
        }
        let id = t.0.len() as u32;
        t.0.push(Rc::from(elts));
        t.1.insert(elts.to_vec(), id);
        Kind::Tuple(id)
    })
}

/// Element kinds of tuple kind `id`.
pub fn tuple_elts(id: u32) -> Rc<[Kind]> {
    TUPLES.with(|t| t.borrow().0[id as usize].clone())
}

/// Field kinds of struct `def` if compiled code can hold it unboxed.
pub fn struct_layout(def: u32) -> Option<Rc<[Kind]>> {
    LAYOUTS.with(|l| l.borrow().get(def as usize).cloned().flatten())
}

/// Record the layout of a newly defined struct (`None`: not unboxable).
pub fn set_struct_layout(def: u32, fields: Option<Vec<Kind>>) {
    LAYOUTS.with(|l| {
        let mut l = l.borrow_mut();
        if l.len() <= def as usize {
            l.resize(def as usize + 1, None);
        }
        l[def as usize] = fields.map(Rc::from);
    })
}

/// Forget all layouts (a new interpreter numbers its structs from 0).
pub fn clear_struct_layouts() {
    LAYOUTS.with(|l| l.borrow_mut().clear())
}

/// One word per field of an unboxable struct.
pub fn struct_words(s: &StructVal, out: &mut Vec<u64>) {
    for f in &s.fields {
        out.push(match f {
            Value::Int(i) => *i as u64,
            Value::Float(x) => x.to_bits(),
            Value::Bool(b) => *b as u64,
            _ => unreachable!("unboxable struct with a non-scalar field"),
        });
    }
}

/// The struct `def` from one word per field.
pub fn struct_from_words(def: u32, words: &[u64]) -> Value {
    let layout = struct_layout(def).expect("struct layout");
    let fields = layout
        .iter()
        .zip(words)
        .map(|(k, w)| match k {
            Kind::Int => Value::Int(*w as i64),
            Kind::Float => Value::Float(f64::from_bits(*w)),
            _ => Value::Bool(*w & 0xff != 0),
        })
        .collect();
    Value::Struct(Rc::new(StructVal { def, fields }))
}

thread_local! {
    static CONSTS: std::cell::RefCell<Vec<Value>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Add a constant to the pool of compiled code (never freed, like compiled code).
pub fn const_id(v: &Value) -> u32 {
    CONSTS.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(i) = c.iter().position(|x| crate::builtins::egal(x, v)) {
            return i as u32;
        }
        c.push(v.clone());
        (c.len() - 1) as u32
    })
}

/// A pooled constant.
pub fn const_value(id: u32) -> Value {
    CONSTS.with(|c| c.borrow()[id as usize].clone())
}

impl Kind {
    pub fn of(v: &Value) -> Option<Kind> {
        Some(match v {
            Value::Nothing => Kind::Nothing,
            Value::Bool(_) => Kind::Bool,
            Value::Int(_) => Kind::Int,
            Value::Float(_) => Kind::Float,
            Value::Arr(a) => match (&a.data, a.dims.len()) {
                (ArrData::F64(_), 1) => Kind::VecF,
                (ArrData::I64(_), 1) => Kind::VecI,
                (ArrData::Bool(_), 1) => Kind::VecB,
                (ArrData::F64(_), 2) => Kind::MatF,
                _ => return None,
            },
            Value::Struct(st) if struct_layout(st.def).is_some() => Kind::Struct(st.def),
            Value::Tuple(t) => tuple_kind(&t.iter().map(Kind::of).collect::<Option<Vec<_>>>()?),
            _ => return None,
        })
    }
    /// Number of 64-bit words in the flattened representation.
    pub fn words(self) -> usize {
        match self {
            Kind::Nothing | Kind::Func(_) | Kind::Const(_) => 0,
            Kind::Bool | Kind::Int | Kind::Float => 1,
            Kind::VecF | Kind::VecI | Kind::VecB => 3,
            Kind::MatF => 4,
            Kind::Struct(def) => struct_layout(def).map_or(0, |l| l.len()),
            Kind::Tuple(id) => tuple_elts(id).iter().map(|k| k.words()).sum(),
        }
    }
    pub fn is_array(self) -> bool {
        matches!(self, Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF)
    }
    /// Does the flattened value hold array references (an array, or a tuple with one inside)?
    pub fn has_refs(self) -> bool {
        match self {
            Kind::Tuple(id) => tuple_elts(id).iter().any(|k| k.has_refs()),
            k => k.is_array(),
        }
    }
    /// Word offsets of the array references in the flattened value (each is an `Rc` pointer).
    pub fn ref_words(self) -> Vec<usize> {
        fn go(k: Kind, base: usize, out: &mut Vec<usize>) {
            match k {
                Kind::Tuple(id) => {
                    let mut off = base;
                    for e in tuple_elts(id).iter() {
                        go(*e, off, out);
                        off += e.words();
                    }
                }
                k if k.is_array() => out.push(base),
                _ => {}
            }
        }
        let mut out = Vec::new();
        go(self, 0, &mut out);
        out
    }
    /// The J type, for dispatch.
    pub fn jtype(self) -> Type {
        match self {
            Kind::Nothing => Type::Nothing,
            Kind::Bool => Type::Bool,
            Kind::Int => Type::Int64,
            Kind::Float => Type::Float64,
            Kind::VecF => Type::Array(Some(Box::new(Type::Float64)), Some(1)),
            Kind::VecI => Type::Array(Some(Box::new(Type::Int64)), Some(1)),
            Kind::VecB => Type::Array(Some(Box::new(Type::Bool)), Some(1)),
            Kind::MatF => Type::Array(Some(Box::new(Type::Float64)), Some(2)),
            Kind::Func(_) => Type::Function,
            Kind::Const(_) => Type::Any,
            Kind::Struct(def) => Type::Struct(def),
            Kind::Tuple(id) => Type::Tuple(Some(tuple_elts(id).iter().map(|k| k.jtype()).collect())),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Kind::Nothing => "Nothing",
            Kind::Bool => "Bool",
            Kind::Int => "Int64",
            Kind::Float => "Float64",
            Kind::VecF => "Vector{Float64}",
            Kind::VecI => "Vector{Int64}",
            Kind::VecB => "Vector{Bool}",
            Kind::MatF => "Matrix{Float64}",
            Kind::Func(_) => "Function",
            Kind::Const(_) => "constant",
            Kind::Struct(_) => "struct",
            Kind::Tuple(_) => "Tuple",
        }
    }

    /// Append the flattened words of `v` (of this kind). Arrays are borrowed: `v` keeps them
    /// alive (owned array arguments are handled by the caller).
    pub fn push_words(self, v: &Value, words: &mut Vec<u64>) {
        match (self, v) {
            (Kind::Int, Value::Int(x)) => words.push(*x as u64),
            (Kind::Float, Value::Float(x)) => words.push(x.to_bits()),
            (Kind::Bool, Value::Bool(b)) => words.push(*b as u64),
            (Kind::Nothing, Value::Nothing) => {}
            (Kind::Struct(_), Value::Struct(st)) => struct_words(st, words),
            (Kind::Tuple(id), Value::Tuple(t)) => {
                for (k, x) in tuple_elts(id).iter().zip(t.iter()) {
                    k.push_words(x, words);
                }
            }
            (k, Value::Arr(rc)) if k.is_array() => {
                words.push(Rc::as_ptr(rc) as u64);
                words.push(arr_data_ptr(rc));
                words.extend(rc.dims.iter().map(|d| *d as u64));
            }
            _ => unreachable!("native argument kind mismatch"),
        }
    }

    /// The value of this kind from its flattened words. Array references are taken over
    /// (`take`) or a new one is made (`!take`: the words stay valid).
    ///
    /// # Safety
    /// The words must be a valid flattened value of this kind (live array pointers).
    pub unsafe fn from_words(self, w: &[u64], take: bool) -> Value {
        match self {
            Kind::Nothing => Value::Nothing,
            Kind::Bool => Value::Bool(w[0] & 0xff != 0),
            Kind::Int => Value::Int(w[0] as i64),
            Kind::Float => Value::Float(f64::from_bits(w[0])),
            Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF => {
                let p = w[0] as *const Array;
                // SAFETY: (caller) a live array pointer holding a reference for us if `take`
                unsafe {
                    if !take {
                        Rc::increment_strong_count(p);
                    }
                    Value::Arr(Rc::from_raw(p))
                }
            }
            Kind::Struct(def) => struct_from_words(def, &w[..self.words()]),
            Kind::Tuple(id) => {
                let mut off = 0;
                let mut out = Vec::new();
                for k in tuple_elts(id).iter() {
                    // SAFETY: (caller) the element's words follow
                    out.push(unsafe { k.from_words(&w[off..], take) });
                    off += k.words();
                }
                Value::tuple(out)
            }
            Kind::Func(fid) => Value::Func(fid),
            Kind::Const(id) => const_value(id),
        }
    }
}

/// Entry point: `entry(ctx, args, ret)`; `args` holds the flattened arguments, `ret` receives the
/// flattened result followed (in-out functions) by the final value of the first argument.
pub type EntryFn = unsafe extern "C" fn(*mut JitCtx, *const u64, *mut u64);

/// A compiled specialisation of a method, callable from the interpreter.
pub struct NativeEntry {
    pub entry: EntryFn,
    pub params: Vec<Kind>,
    /// Owned array parameters (the function updates them): the caller passes a unique reference
    /// (copy-on-write, as T0 would before writing) and gives it up.
    pub owned: Vec<bool>,
    pub ret: Kind,
    /// `!` function: native code hands back the final value of the first argument (also when it
    /// raises), which the caller writes back to its variable.
    pub inout: bool,
    /// Signature, e.g. `f(::Float64)` (profiler, logs).
    pub name: String,
}

/// Shared state between the interpreter and native code. `err` must stay the first field: native
/// code tests it after calls.
#[repr(C)]
pub struct JitCtx {
    pub err: u64,
    /// Native code reports a stack overflow below this stack address.
    pub stack_limit: u64,
    /// After an error in an in-out function: the `Rc` pointer of the final value of its in-out
    /// argument (a reference owned by whoever reads it).
    pub final_: u64,
    /// Tapes of reverse-mode derivative code (`j_jit::ad`): primal values and branch tags the
    /// reverse sweep needs, pushed by the forward sweep and popped in reverse order. Native code
    /// pushes and pops inline (these fields are at fixed offsets: `TAPE_F`, `TAPE_I`) and calls
    /// a helper only to grow a full tape.
    pub tape_f: Tape<f64>,
    pub tape_i: Tape<i64>,
    pub error: Option<JError>,
    /// Error sites (function name, line), indexed by the site ids baked into native code.
    pub sites: Vec<(Sym, u32)>,
    /// Sites of the precompiled standard library (ids with the top bit set).
    pub aot_sites: Vec<(Sym, u32)>,
    /// The interpreter running the native code (set on every entry), for runtime calls of
    /// builtins from native code.
    pub interp: *mut Interp,
}

/// Byte offsets in `JitCtx` of the two tapes (each `ptr, len, cap` words).
pub const TAPE_F: i32 = 24;
pub const TAPE_I: i32 = 48;
const _: () = assert!(std::mem::offset_of!(JitCtx, tape_f) == TAPE_F as usize && std::mem::offset_of!(JitCtx, tape_i) == TAPE_I as usize);

/// A growable stack of words that native code pushes onto and pops from directly.
#[repr(C)]
pub struct Tape<T: Copy> {
    pub ptr: *mut T,
    pub len: usize,
    pub cap: usize,
}

impl<T: Copy> Tape<T> {
    pub const fn new() -> Tape<T> {
        Tape { ptr: std::ptr::NonNull::dangling().as_ptr(), len: 0, cap: 0 }
    }
    fn take_vec(&mut self) -> Vec<T> {
        // SAFETY: (ptr, len, cap) always describe a Vec<T>'s allocation (or the empty one)
        let v = unsafe { Vec::from_raw_parts(self.ptr, self.len, self.cap) };
        // field by field: assigning a whole `Tape` would drop the old one
        self.ptr = std::ptr::NonNull::dangling().as_ptr();
        self.len = 0;
        self.cap = 0;
        v
    }
    fn put_vec(&mut self, v: Vec<T>) {
        let mut v = std::mem::ManuallyDrop::new(v);
        self.ptr = v.as_mut_ptr();
        self.len = v.len();
        self.cap = v.capacity();
    }
    /// Make room for at least one more element.
    pub fn grow(&mut self) {
        let mut v = self.take_vec();
        v.reserve(v.len().max(1024));
        self.put_vec(v);
    }
    pub fn len(&self) -> usize {
        self.len
    }
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
    pub fn truncate(&mut self, n: usize) {
        self.len = self.len.min(n);
    }
}

impl<T: Copy> Default for Tape<T> {
    fn default() -> Self {
        Tape::new()
    }
}

impl<T: Copy> Drop for Tape<T> {
    fn drop(&mut self) {
        drop(self.take_vec());
    }
}

impl JitCtx {
    pub fn new() -> JitCtx {
        JitCtx { err: 0, stack_limit: 0, final_: 0, tape_f: Tape::new(), tape_i: Tape::new(), error: None, sites: Vec::new(), aot_sites: Vec::new(), interp: std::ptr::null_mut() }
    }
    /// (function name, line) of a site id baked into native code.
    pub fn site_info(&self, site: u32) -> (Sym, u32) {
        const AOT: u32 = 1 << 31;
        if site & AOT != 0 { self.aot_sites[(site & !AOT) as usize].clone() } else { self.sites[site as usize].clone() }
    }
    /// Record an error raised at `site` (sets the flag native code tests).
    pub fn raise(&mut self, site: u32, msg: String) {
        let (name, line) = self.site_info(site);
        let mut e = JError::new(msg, line);
        e.trace.push((name, line));
        self.error = Some(e);
        self.err = 1;
    }
    /// An error passed through the native frame `site` on its way out.
    pub fn trace(&mut self, site: u32) {
        let s = self.site_info(site);
        if let Some(e) = &mut self.error {
            e.trace.push(s);
        }
    }
    pub fn site(&mut self, name: Sym, line: u32) -> u32 {
        self.sites.push((name, line));
        (self.sites.len() - 1) as u32
    }
}

impl Default for JitCtx {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JitMode {
    /// T0 only.
    Off,
    /// Compile functions with loops or recursion on their first call, others after a few calls.
    Auto,
    /// Compile everything compilable on its first call (testing).
    Always,
}

impl JitMode {
    /// From the `J_JIT` environment variable (`off`, `auto`, `always`); default `auto`.
    pub fn from_env() -> JitMode {
        match std::env::var("J_JIT").as_deref() {
            Ok("off") | Ok("0") => JitMode::Off,
            Ok("always") => JitMode::Always,
            _ => JitMode::Auto,
        }
    }
}

/// Calls of a non-looping, non-recursive specialisation before it is compiled (`JitMode::Auto`).
pub const CALLS_BEFORE_COMPILE: u32 = 16;

pub trait JitBackend {
    /// Compile method `m` of function `fid` for the argument types of `args`.
    /// `Err(reason)` if it stays in the interpreter.
    fn compile(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value]) -> Result<Rc<NativeEntry>, String>;
    /// Human-readable listing of the compiled code for `@code_ir` / `@code_native`.
    fn describe(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value], native: bool) -> String;
    /// Cumulative compile time per pass, in seconds.
    fn pass_times(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
    /// Is native code for this call built into the binary (precompiled standard library)? Then
    /// it is used from the first call.
    fn precompiled(&self, _it: &Interp, _fid: u32, _m: u32, _args: &[Value]) -> bool {
        false
    }
    /// Compile derivative code (`j_jit::ad`, see [`AdMode`]) of `lam` for the primal arguments
    /// `args` (a closure's captured values come last, after its own arguments). The entry takes
    /// the arguments [`AdMode`] describes followed by the current values of the returned globals
    /// (non-constant globals the function reads, passed as data).
    fn derivative(&mut self, _it: &mut Interp, _lam: &Rc<Lambda>, _closure: bool, _mode: AdMode, _args: &[Value]) -> Result<(Rc<NativeEntry>, Vec<u32>), String> {
        Err("automatic differentiation needs the JIT".into())
    }
}

/// What derivative code computes for `f(x, data...)`, differentiated with respect to its first
/// argument `x` (`Float64`, `Vector{Float64}` or `Matrix{Float64}`); `data` is held fixed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AdMode {
    /// `(x, data...) -> (f, ∇f)` for a `Float64` result (reverse mode).
    Gradient,
    /// `(x, w, data...) -> (f, J'w)`, `w` shaped like the result (reverse mode).
    Vjp,
    /// `(x, v, data...) -> (f, J v)`, `v` shaped like `x` (forward mode).
    Jvp,
    /// `(x, v, data...) -> (∇f⋅v, H v)` for a `Float64` result (reverse over forward).
    Hvp,
}

#[derive(Clone)]
pub enum TierState {
    Interp { calls: u32, hot: bool },
    Failed,
    Native(Rc<NativeEntry>),
}

/// Per-(method, argument-type key) tier state, stored in the method.
#[derive(Clone)]
pub struct TierSlot {
    pub key: u64,
    pub epoch: u32,
    pub state: TierState,
}

/// Does the body loop or call function `fid` directly (recursion)? Such functions are compiled on
/// their first call.
pub fn is_hot(lam: &Lambda, fid: u32, it: &Interp) -> bool {
    fn walk(n: &Node, fid: u32, it: &Interp) -> bool {
        use Node::*;
        match n {
            While(..) | ForRange { .. } | ForIter { .. } | Comprehension { .. } => true,
            Call { f, args, .. } => {
                let direct = match &**f {
                    Const(Value::Func(g)) => *g == fid,
                    Global(g) => matches!(it.globals[*g as usize], Value::Func(h) if h == fid),
                    _ => false,
                };
                direct || walk(f, fid, it) || args.iter().any(|a| walk(&a.node, fid, it))
            }
            _ => {
                let mut hot = false;
                n.for_each_child(&mut |c| hot = hot || walk(c, fid, it));
                hot
            }
        }
    }
    walk(&lam.body, fid, it)
}

impl Interp {
    /// Tier-up hook, called by `call_fid` once method `m` has been selected. `None`: run in T0.
    pub(crate) fn tier_call(&mut self, fid: u32, m: u32, key: u64, args: &mut Vec<Value>) -> Option<R> {
        let epoch = self.epoch;
        let state = {
            let method = &self.fns[fid as usize].methods[m as usize];
            let mut tier = method.tier.borrow_mut();
            let pos = match tier.iter().position(|s| s.key == key) {
                Some(p) => p,
                None => {
                    let pre = self.jit.as_ref().is_some_and(|j| j.precompiled(self, fid, m, args));
                    tier.push(TierSlot { key, epoch, state: TierState::Interp { calls: 0, hot: pre || is_hot(&method.lambda, fid, self) } });
                    tier.len() - 1
                }
            };
            let slot = &mut tier[pos];
            if slot.epoch != epoch {
                slot.epoch = epoch;
                let pre = self.jit.as_ref().is_some_and(|j| j.precompiled(self, fid, m, args));
                slot.state = TierState::Interp { calls: 0, hot: pre || is_hot(&method.lambda, fid, self) };
            }
            match &mut slot.state {
                TierState::Interp { calls, hot } => {
                    *calls += 1;
                    let ready = self.jit_mode == JitMode::Always || *hot || *calls >= CALLS_BEFORE_COMPILE;
                    if !ready {
                        return None;
                    }
                    None
                }
                TierState::Failed => {
                    self.tier_failed = true;
                    return None;
                }
                s => Some(s.clone()),
            }
        };
        let ne = match state {
            Some(TierState::Native(ne)) => ne,
            Some(_) => return None,
            None => {
                self.preload_for_jit(fid, m);
                let mut jit = self.jit.take()?;
                if let Some(p) = &mut self.prof {
                    let name = self.fns[fid as usize].name.clone();
                    p.enter(crate::prof::Where::Compile, fid as usize, || name.to_string());
                }
                let t0 = std::time::Instant::now();
                let r = jit.compile(self, fid, m, args);
                self.compile_ns += t0.elapsed().as_nanos() as u64;
                self.jit = Some(jit);
                if self.prof.is_some() {
                    if let Err(why) = &r {
                        let sig = self.call_sig(fid, args);
                        self.prof.as_mut().unwrap().bail(sig, why.clone());
                    }
                    self.prof.as_mut().unwrap().exit();
                }
                if r.is_err() {
                    self.tier_failed = true;
                }
                let r = r.ok();
                let method = &self.fns[fid as usize].methods[m as usize];
                let mut tier = method.tier.borrow_mut();
                if let Some(slot) = tier.iter_mut().find(|s| s.key == key) {
                    slot.state = match &r {
                        Some(ne) => TierState::Native(ne.clone()),
                        None => TierState::Failed,
                    };
                }
                r?
            }
        };
        if let Some(p) = &mut self.prof {
            p.enter(crate::prof::Where::T1, Rc::as_ptr(&ne) as usize, || ne.name.clone());
            let r = self.call_native(&ne, args);
            self.prof.as_mut().unwrap().exit();
            return Some(r);
        }
        Some(self.call_native(&ne, args))
    }

    /// `f(::T1, ::T2)` for messages.
    pub fn call_sig(&self, fid: u32, args: &[Value]) -> String {
        let tys: Vec<String> = args.iter().map(|a| format!("::{}", self.type_name_of(a))).collect();
        format!("{}({})", self.fns[fid as usize].name, tys.join(", "))
    }

    /// Call native code with interpreter values.
    pub fn call_native(&mut self, ne: &NativeEntry, args: &mut Vec<Value>) -> R {
        let mut words: Vec<u64> = Vec::with_capacity(16);
        for (i, a) in args.iter_mut().enumerate() {
            let k = ne.params[i];
            match a {
                a @ Value::Arr(_) if k.is_array() && ne.owned[i] => {
                    // hand over a unique reference (T0 copies on write the same way)
                    let Value::Arr(mut rc) = std::mem::replace(a, Value::Nothing) else { unreachable!() };
                    Rc::make_mut(&mut rc);
                    let data = arr_data_ptr(&rc);
                    let dims = rc.dims.clone();
                    words.push(Rc::into_raw(rc) as u64);
                    words.push(data);
                    words.extend(dims.iter().map(|d| *d as u64));
                }
                a => k.push_words(a, &mut words),
            }
        }
        let nret = ne.ret.words() + if ne.inout { ne.params[0].words() } else { 0 };
        let mut small = [0u64; 16];
        let mut big = Vec::new();
        let ret: &mut [u64] = if nret <= small.len() {
            &mut small
        } else {
            big.resize(nret, 0);
            &mut big
        };
        let marker = 0u8;
        let sp = &marker as *const u8 as u64;
        // native code may call builtins that run J code that enters native code again
        let saved_limit = self.jit_ctx.stack_limit;
        self.jit_ctx.interp = self as *mut Interp;
        self.jit_ctx.stack_limit = sp.saturating_sub(self.native_stack_budget as u64);
        self.jit_ctx.err = 0;
        self.jit_ctx.final_ = 0;
        let ctx: *mut JitCtx = &mut *self.jit_ctx;
        // SAFETY: `ne.entry` was compiled for exactly these argument kinds; borrowed arrays stay
        // alive (owned by `args`) for the duration of the call, owned ones were handed over.
        unsafe { (ne.entry)(ctx, words.as_ptr(), ret.as_mut_ptr()) };
        self.jit_ctx.stack_limit = saved_limit;
        if self.jit_ctx.err != 0 {
            self.jit_ctx.err = 0;
            if ne.inout {
                let p = std::mem::replace(&mut self.jit_ctx.final_, 0) as *const Array;
                assert!(!p.is_null(), "in-out native function raised without handing back its argument");
                // SAFETY: native code handed over a reference to a live array.
                *args = vec![Value::Arr(unsafe { Rc::from_raw(p) })];
            }
            let e = self.jit_ctx.error.take().unwrap_or_else(|| JError::new("native code failed", self.line));
            return Err(Ctrl::Err(Box::new(e)));
        }
        // SAFETY: native code returns arrays with a reference for the caller.
        let take_arr = |p: u64| Value::Arr(unsafe { Rc::from_raw(p as *const Array) });
        // SAFETY: native code returned a flattened value of kind `ne.ret` (references for us)
        let v = unsafe { ne.ret.from_words(ret, true) };
        if ne.inout {
            *args = vec![take_arr(ret[ne.ret.words()])];
        }
        Ok(v)
    }
}

/// Address of an array's first element (dangling but non-null for empty or untyped arrays,
/// which native code never dereferences).
pub fn arr_data_ptr(a: &Array) -> u64 {
    match &a.data {
        ArrData::F64(v) => v.as_ptr() as u64,
        ArrData::I64(v) => v.as_ptr() as u64,
        ArrData::Bool(v) => v.as_ptr() as u64,
        ArrData::Any(v) => v.as_ptr() as u64,
    }
}

impl Node {
    /// Visit the direct children of a node.
    pub fn for_each_child(&self, f: &mut dyn FnMut(&Node)) {
        use Node::*;
        match self {
            Const(_) | Local(_) | Global(_) | Line(_) | Break | Continue | NewStruct(..) | TypeVal(_) => {}
            SetLocal(_, v) | SetGlobal(_, v) | Not(v) | Return(v) | Neg(_, v) | GetField(v, _, _) | TypeAssert(v, _) | Measure(_, v) | Assert(v, _) | Show(_, v) => f(v),
            BroadcastAssign { val, .. } | Destructure { val, .. } => f(val),
            Block(ns) | HCat(ns) | StrCat(ns) => ns.iter().for_each(|n| f(n)),
            If(a, b, c) => {
                f(a);
                f(b);
                f(c)
            }
            And(a, b) | Or(a, b) | While(a, b) | Bin(_, _, a, b) => {
                f(a);
                f(b)
            }
            ForRange { start, step, stop, body, .. } => {
                f(start);
                if let Some(s) = step {
                    f(s);
                }
                f(stop);
                f(body)
            }
            ForIter { iter, body, .. } => {
                f(iter);
                f(body)
            }
            Call { f: g, args, kw, .. } | CallInout { f: g, args, kw, .. } => {
                f(g);
                args.iter().for_each(|a| f(&a.node));
                kw.iter().for_each(|(_, n)| f(n));
            }
            Tuple(args) | Vect(args) => args.iter().for_each(|a| f(&a.node)),
            NamedTuple(_, vs) => vs.iter().for_each(|n| f(n)),
            VCat(rows) => rows.iter().flatten().for_each(|n| f(n)),
            TypedVect(t, es) => {
                f(t);
                es.iter().for_each(|n| f(n))
            }
            Comprehension { specs, filter, body, .. } => {
                specs.iter().for_each(|(_, n)| f(n));
                if let Some(x) = filter {
                    f(x);
                }
                f(body)
            }
            Index(b, idx) => {
                f(b);
                idx.iter().for_each(|n| f(n))
            }
            SetIndex { idx, val, .. } => {
                idx.iter().for_each(|n| f(n));
                f(val)
            }
            SetField { obj, val, .. } => {
                f(obj);
                f(val)
            }
            MakeClosure { captures, .. } => captures.iter().for_each(|n| f(n)),
            Bench { body, setup, opts, .. } => {
                f(body);
                if let Some(s) = setup {
                    f(s);
                }
                opts.iter().for_each(|(_, n)| f(n));
            }
            CodeIr { f: g, args, .. } => {
                f(g);
                args.iter().for_each(|a| f(&a.node));
            }
            Broadcast { f: g, args, kw, .. } => {
                f(g);
                args.iter().for_each(|n| f(n));
                kw.iter().for_each(|(_, n)| f(n));
            }
            Try { body, catch, finally, .. } => {
                f(body);
                f(catch);
                if let Some(x) = finally {
                    f(x);
                }
            }
        }
    }
}
