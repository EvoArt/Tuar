//! Tiering between the T0 interpreter and native code (PLAN.md decision 5).
//!
//! The JIT itself lives in the `tuar-jit` crate and plugs in through [`JitBackend`]. This module owns
//! the interpreter side: per-(method, argument types) call counters, the policy for when to compile,
//! and the trampoline that passes unboxed arguments to native code.
//!
//! Native ABI: every argument is flattened into 64-bit words (see [`Kind::words`]). Arrays are
//! passed as `(Rc pointer, data pointer, dims...)`. An array parameter is either borrowed (the
//! caller keeps it alive) or owned (the caller hands over a unique reference). Arrays returned by
//! native code, including the final value of an in-out argument, come with a reference for the
//! caller. Native code never calls back into the interpreter; errors are reported through
//! [`JitCtx`].
use crate::interp::{Ctrl, Frame, Interp, TuarError, R};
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
    /// `Matrix{Int64}`
    MatI,
    /// `Array{Float64, 3}`
    Arr3F,
    /// `Array{Int64, 3}`
    Arr3I,
    /// `GPUVector` and `GPUMatrix` of Float64 (`gpu.rs`): held as `VecF` and `MatF` are, with a data
    /// pointer of 0. Every operation on them is a call of the runtime.
    VecG,
    MatG,
    /// `GPUVector` of whole numbers or Bools (data and indices)
    IdxG,
    /// A known function (a compile-time constant, no run-time representation).
    Func(u32),
    /// Another compile-time constant (a type, a string, ...), by index into the constant pool
    /// ([`const_value`]). Arguments from the interpreter have this kind if they are types.
    Const(u32),
    /// A closure of known code ([`closure_parts`], interned by [`closure_kind`]): the words of
    /// its captured values, in order, as a tuple's.
    Closure(u32),
    /// An immutable struct whose fields are all declared `Float64`, `Int64` or `Bool`
    /// ([`struct_layout`]): one word per field, in order.
    Struct(u32),
    /// A tuple of values of these kinds ([`tuple_elts`], interned by [`tuple_kind`]): its
    /// elements' words, in order. Arrays inside are held by reference like any array.
    Tuple(u32),
    /// A fixed-size array of `Int`, `Float` or `Bool` ([`sarr_parts`], interned by [`sarr_kind`]):
    /// its elements' words, column-major, as a tuple's.
    SArr(u32),
    /// A named tuple: names and element kinds ([`ntuple_parts`], interned by [`ntuple_kind`]),
    /// held as a tuple of the elements. (In derivative code an element of kind
    /// [`DROPPED`] stands for data compiled code does not support: reading it is an error.)
    NTuple(u32),
    /// An immutable struct with fields of any kinds ([`rec_parts`], interned by [`rec_kind`], as
    /// [`Kind::MRef`]'s, [`DROPPED`] for a field compiled code does not read): one word, the
    /// `StructVal` pointer, borrowed or pinned as a `Kind::MRef`'s. (A struct of scalar fields
    /// declared as such is a [`Kind::Struct`], held unboxed.)
    Rec(u32),
    /// A `mutable struct` ([`mref_parts`], interned by [`mref_kind`]: its definition and the
    /// kinds its fields had, [`DROPPED`] for a field compiled code does not read): one word, the
    /// `RefCell<StructVal>` pointer, borrowed. Compiled code does not count references to it:
    /// the interpreter's argument vector keeps arguments alive, and every other one native code
    /// gets (a field read, a runtime call's result) is pinned in [`JitCtx::pins`] until the
    /// outermost native call returns.
    MRef(u32),
}

/// The element kind of a named tuple's field that holds data compiled code does not support
/// (derivative code only, `AdArgs`).
pub const DROPPED: Kind = Kind::Func(u32::MAX);

thread_local! {
    #[allow(clippy::type_complexity)]
    static NTUPLES: std::cell::RefCell<(Vec<(Rc<[Sym]>, Rc<[Kind]>)>, std::collections::HashMap<(Vec<Sym>, Vec<Kind>), u32>)> = std::cell::RefCell::new((Vec::new(), std::collections::HashMap::new()));
}

thread_local! {
    static RECS: std::cell::RefCell<(Vec<(u32, Rc<[Kind]>, Type)>, std::collections::HashMap<(u32, Vec<Kind>, Type), u32>)> = std::cell::RefCell::new((Vec::new(), std::collections::HashMap::new()));
    static MREFS: std::cell::RefCell<(Vec<(u32, Rc<[Kind]>, Type)>, std::collections::HashMap<(u32, Vec<Kind>, Type), u32>)> = std::cell::RefCell::new((Vec::new(), std::collections::HashMap::new()));
    /// Depth of nested mutable structs `Kind::of` is looking into (cycles: `next::Node`).
    static MREF_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

fn intern_def(t: &'static std::thread::LocalKey<std::cell::RefCell<(Vec<(u32, Rc<[Kind]>, Type)>, std::collections::HashMap<(u32, Vec<Kind>, Type), u32>)>>, def: u32, fields: &[Kind], ty: Type) -> u32 {
    t.with(|t| {
        let mut t = t.borrow_mut();
        let key = (def, fields.to_vec(), ty);
        if let Some(id) = t.1.get(&key) {
            return *id;
        }
        let id = t.0.len() as u32;
        t.0.push((def, Rc::from(fields), key.2.clone()));
        t.1.insert(key, id);
        id
    })
}

/// The kind of an immutable struct `def` of type `ty` (`P{Int64}`: dispatch sees it) with
/// fields of these kinds.
pub fn rec_kind(def: u32, fields: &[Kind], ty: Type) -> Kind {
    Kind::Rec(intern_def(&RECS, def, fields, ty))
}

/// Definition and field kinds of `Kind::Rec(id)`.
pub fn rec_parts(id: u32) -> (u32, Rc<[Kind]>) {
    RECS.with(|t| {
        let t = t.borrow();
        let e = &t.0[id as usize];
        (e.0, e.1.clone())
    })
}

/// The type of a `Kind::Rec` or `Kind::MRef` value.
fn def_type(t: &'static std::thread::LocalKey<std::cell::RefCell<(Vec<(u32, Rc<[Kind]>, Type)>, std::collections::HashMap<(u32, Vec<Kind>, Type), u32>)>>, id: u32) -> Type {
    t.with(|t| t.borrow().0[id as usize].2.clone())
}

/// The kind of a mutable struct `def` of type `ty` whose fields have these kinds.
pub fn mref_kind(def: u32, fields: &[Kind], ty: Type) -> Kind {
    Kind::MRef(intern_def(&MREFS, def, fields, ty))
}

/// Definition and field kinds of `Kind::MRef(id)`.
pub fn mref_parts(id: u32) -> (u32, Rc<[Kind]>) {
    MREFS.with(|t| {
        let t = t.borrow();
        let e = &t.0[id as usize];
        (e.0, e.1.clone())
    })
}

/// The kind of a named tuple with these names and element kinds.
pub fn ntuple_kind(names: &[Sym], elts: &[Kind]) -> Kind {
    NTUPLES.with(|t| {
        let mut t = t.borrow_mut();
        let key = (names.to_vec(), elts.to_vec());
        if let Some(id) = t.1.get(&key) {
            return Kind::NTuple(*id);
        }
        let id = t.0.len() as u32;
        t.0.push((Rc::from(names), Rc::from(elts)));
        t.1.insert(key, id);
        Kind::NTuple(id)
    })
}

/// Names and element kinds of named tuple kind `id`.
pub fn ntuple_parts(id: u32) -> (Rc<[Sym]>, Rc<[Kind]>) {
    NTUPLES.with(|t| t.borrow().0[id as usize].clone())
}

/// Largest fixed-size array compiled code holds unboxed.
pub const SARR_MAX: usize = 64;

thread_local! {
    static SARRS: std::cell::RefCell<(Vec<(Rc<[usize]>, Rc<[Kind]>)>, std::collections::HashMap<(Vec<usize>, Kind), u32>)> = std::cell::RefCell::new((Vec::new(), std::collections::HashMap::new()));
}

/// The kind of a fixed-size array with these dimensions and elements of kind `elt`.
pub fn sarr_kind(dims: &[usize], elt: Kind) -> Kind {
    SARRS.with(|t| {
        let mut t = t.borrow_mut();
        if let Some(id) = t.1.get(&(dims.to_vec(), elt)) {
            return Kind::SArr(*id);
        }
        let id = t.0.len() as u32;
        let n: usize = dims.iter().product();
        t.0.push((Rc::from(dims), Rc::from(vec![elt; n])));
        t.1.insert((dims.to_vec(), elt), id);
        Kind::SArr(id)
    })
}

/// Dimensions and element kinds (one per element) of fixed-size array kind `id`.
pub fn sarr_parts(id: u32) -> (Rc<[usize]>, Rc<[Kind]>) {
    SARRS.with(|t| t.borrow().0[id as usize].clone())
}

thread_local! {
    static LAYOUTS: std::cell::RefCell<Vec<Option<Rc<[Kind]>>>> = const { std::cell::RefCell::new(Vec::new()) };
    static AD_LAYOUTS: std::cell::RefCell<Vec<Option<Rc<[Kind]>>>> = const { std::cell::RefCell::new(Vec::new()) };
    static TUPLES: std::cell::RefCell<(Vec<Rc<[Kind]>>, FastMap<Vec<Kind>, u32>)> = std::cell::RefCell::new((Vec::new(), FastMap::default()));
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

/// Pseudo function ids of closure bodies (`CLOSURE_FID | k`, method 0): what `Target::User` and
/// specialisations name a closure's code by.
pub const CLOSURE_FID: u32 = 1 << 31;

#[derive(Default)]
struct Closures {
    /// Closure bodies, by `CLOSURE_FID` number (kept alive, as compiled code is).
    bodies: Vec<Rc<Lambda>>,
    body_ids: std::collections::HashMap<*const Lambda, u32>,
    kinds: Vec<(u32, Rc<[Kind]>)>,
    kind_ids: std::collections::HashMap<(u32, Vec<Kind>), u32>,
}

thread_local! {
    static CLOSURES: std::cell::RefCell<Closures> = Default::default();
}

/// The pseudo function id of a closure body.
pub fn closure_fid(lam: &Rc<Lambda>) -> u32 {
    CLOSURES.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(id) = c.body_ids.get(&Rc::as_ptr(lam)) {
            return *id;
        }
        let id = CLOSURE_FID | c.bodies.len() as u32;
        c.bodies.push(lam.clone());
        c.body_ids.insert(Rc::as_ptr(lam), id);
        id
    })
}

/// Closure code `lam` as the in-out function `Lambda::as_inout` makes of it: one per `mask`, so
/// that its specialisations are shared.
pub fn inout_closure(lam: &Rc<Lambda>, mask: u64) -> Option<Rc<Lambda>> {
    thread_local! {
        static MADE: std::cell::RefCell<std::collections::HashMap<(*const Lambda, u64), Rc<Lambda>>> = Default::default();
    }
    // (`lam` is kept alive by the entry, so its address stays its own)
    MADE.with(|m| {
        if let Some(l) = m.borrow().get(&(Rc::as_ptr(lam), mask)) {
            return Some(l.clone());
        }
        let l = Rc::new(Lambda::as_inout(lam, mask)?);
        m.borrow_mut().insert((Rc::as_ptr(lam), mask), l.clone());
        Some(l)
    })
}

/// The kind of a closure of code `lam` whose captured values have kinds `caps`.
pub fn closure_kind(lam: &Rc<Lambda>, caps: &[Kind]) -> Kind {
    let fid = closure_fid(lam);
    CLOSURES.with(|c| {
        let mut c = c.borrow_mut();
        if let Some(id) = c.kind_ids.get(&(fid, caps.to_vec())) {
            return Kind::Closure(*id);
        }
        let id = c.kinds.len() as u32;
        c.kinds.push((fid, Rc::from(caps)));
        c.kind_ids.insert((fid, caps.to_vec()), id);
        Kind::Closure(id)
    })
}

/// Code (pseudo function id) and captured kinds of closure kind `id`.
pub fn closure_parts(id: u32) -> (u32, Rc<[Kind]>) {
    CLOSURES.with(|c| c.borrow().kinds[id as usize].clone())
}

/// The body of a closure's pseudo function id.
pub fn closure_body(fid: u32) -> Rc<Lambda> {
    CLOSURES.with(|c| c.borrow().bodies[(fid & !CLOSURE_FID) as usize].clone())
}

/// The code of method `m` of `fid` (a closure body for a pseudo id).
pub fn lambda_of(it: &Interp, fid: u32, m: u32) -> Rc<Lambda> {
    if fid & CLOSURE_FID != 0 { closure_body(fid) } else { it.fns[fid as usize].methods[m as usize].lambda.clone() }
}

/// What a value of kind `k` calls, if it is callable: a function, a type, or a closure (its
/// captured values left out).
pub fn callable(k: Kind) -> Option<Value> {
    match k {
        Kind::Func(f) => Some(Value::Func(f)),
        Kind::Const(id) => match const_value(id) {
            v @ Value::Type(_) => Some(v),
            _ => None,
        },
        Kind::Closure(id) => Some(Value::Closure(Rc::new(Closure::new(closure_body(closure_parts(id).0), Vec::new())))),
        _ => None,
    }
}

thread_local! {
    static CODES: std::cell::RefCell<FastMap<Kind, u16>> = Default::default();
}

/// A 16-bit code of a function, type or closure, for `interp::arg_key` (0: none left).
pub fn kind_code(k: Kind) -> u16 {
    match k {
        Kind::Func(f) if f < 0x1000 => 0x6000 + f as u16,
        k => CODES.with(|c| {
            let mut c = c.borrow_mut();
            let n = c.len() as u16;
            match c.get(&k) {
                Some(x) => *x,
                None if n < 0x1000 => {
                    c.insert(k, 0x7000 + n);
                    0x7000 + n
                }
                None => 0,
            }
        }),
    }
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

/// Field kinds of struct `def` for automatic differentiation, which scalar-replaces structs
/// before code is generated and so also allows `Vector{Float64}`, `Vector{Int64}`,
/// `Vector{Bool}` and `Matrix{Float64}` fields (`MvNormal(μ, Σ)`). Such a struct must not
/// survive flattening.
pub fn struct_ad_layout(def: u32) -> Option<Rc<[Kind]>> {
    struct_layout(def)
        .or_else(|| AD_LAYOUTS.with(|l| l.borrow().get(def as usize).cloned().flatten()))
        .or_else(|| ARG_LAYOUTS.with(|l| l.borrow().get(&def).map(|(k, _)| k.clone())))
}

thread_local! {
    /// Layouts of the structs passed as data to the derivative being built (`AdArgs`), from their
    /// field values; and which fields were left out.
    static ARG_LAYOUTS: std::cell::RefCell<std::collections::HashMap<u32, (Rc<[Kind]>, Rc<[bool]>)>> = std::cell::RefCell::new(std::collections::HashMap::new());
}

/// Is field `i` of struct `def` one that derivative code was not given (`AdArgs`)?
pub fn ad_arg_dropped(def: u32, i: usize) -> bool {
    ARG_LAYOUTS.with(|l| l.borrow().get(&def).is_some_and(|(_, d)| d.get(i).copied().unwrap_or(false)))
}

/// Make the layouts of `a`'s structs those `struct_ad_layout` gives, until `clear_ad_arg_layouts`.
pub fn set_ad_arg_layouts(a: &AdArgs) {
    ARG_LAYOUTS.with(|l| {
        let mut l = l.borrow_mut();
        l.clear();
        for (def, (ks, dropped)) in &a.layouts {
            l.insert(*def, (Rc::from(&ks[..]), Rc::from(&dropped[..])));
        }
    })
}

/// Add the layouts of `a`'s structs (those of globals the derivative reads) to those set.
pub fn add_ad_arg_layouts(a: &AdArgs) -> Result<(), String> {
    ARG_LAYOUTS.with(|l| {
        let mut l = l.borrow_mut();
        for (def, (ks, dropped)) in &a.layouts {
            match l.get(def) {
                Some((k0, d0)) if **k0 != ks[..] || **d0 != dropped[..] => return Err("two values of one struct type with fields of different types".to_string()),
                _ => {
                    l.insert(*def, (Rc::from(&ks[..]), Rc::from(&dropped[..])));
                }
            }
        }
        Ok(())
    })
}

/// The layout of a struct that the derivative being built makes itself, from its fields' kinds.
pub fn add_ad_layout(def: u32, kinds: Vec<Kind>) -> Rc<[Kind]> {
    let l: Rc<[Kind]> = Rc::from(kinds);
    let none = vec![false; l.len()];
    ARG_LAYOUTS.with(|m| m.borrow_mut().insert(def, (l.clone(), Rc::from(none))));
    l
}

/// Type parameter `i` of a struct held as `Kind::Struct`, from its fields' kinds (as
/// `value::struct_type` finds it from their values).
pub fn struct_param(def: u32, i: usize) -> Option<Type> {
    use crate::value::ParamOf;
    let (field, how) = (*crate::value::struct_params(def)?.get(i)?)?;
    match (how, struct_ad_layout(def)?.get(field)?.jtype()) {
        (ParamOf::Type, t) => Some(t),
        (ParamOf::Elt, Type::Array(Some(e), _)) => Some(*e),
        _ => None,
    }
}

/// Does `P{ps...}(args...)` build the object from the arguments as they are?
pub fn param_args_fit(def: u32, ps: &[Option<Type>], args: &[Kind]) -> bool {
    use crate::value::ParamOf;
    crate::value::struct_conversions(def).iter().all(|(k, i, how)| match (ps.get(*k).cloned().flatten(), args.get(*i)) {
        (Some(t), Some(a)) => match (how, a.jtype()) {
            (ParamOf::Type, u) => t == u,
            (ParamOf::Elt, Type::Array(Some(e), _)) => *e == t,
            _ => true,
        },
        _ => true,
    })
}

pub fn clear_ad_arg_layouts() {
    ARG_LAYOUTS.with(|l| l.borrow_mut().clear())
}

/// A struct passed as data to derivative code (a captured value of the closure differentiated,
/// or an argument after `x`), given to it field by field.
#[derive(Clone, Debug)]
pub enum AdArg {
    /// A value of this kind, passed as it is.
    Leaf(Kind),
    /// A struct: its fields in order.
    Struct(u32, Vec<AdField>),
    /// A struct: its fields in order, then the struct itself, by reference (`AdForm::Whole`).
    Whole(u32, Vec<AdField>),
    /// A named tuple: its names, and its elements in order.
    Named(Rc<[Sym]>, Vec<AdField>),
}

#[derive(Clone, Debug)]
pub enum AdField {
    Leaf(Kind),
    Struct(u32, Vec<AdField>),
    Named(Rc<[Sym]>, Vec<AdField>),
    /// A value of a type compiled code does not support: reading it is an error.
    Dropped,
}

/// The arguments of derivative code: structs that compiled code cannot take whole are replaced
/// by their fields (depth first), which the derivative code builds the struct from again; the
/// AD's scalar replacement then turns the field reads into those parameters. A mutable struct's
/// fields are read on each call.
pub struct AdArgs {
    mixed: bool,
    pub args: Vec<AdArg>,
    /// The values passed, and their kinds.
    pub values: Vec<Value>,
    pub kinds: Vec<Kind>,
    /// Identifies `args`, for caching derivative code.
    pub key: Vec<Kind>,
    /// Field kinds of each struct (a dropped field: `Nothing`) and which were dropped.
    pub layouts: std::collections::HashMap<u32, (Vec<Kind>, Vec<bool>)>,
}

/// Data for derivative code in a form compiled code takes: a matrix of Int64 or Bool as Float64, a
/// range as a vector. `None`: as it is.
pub fn plain_numbers(v: &Value) -> Option<Value> {
    match v {
        Value::Arr(a) if a.dims.len() == 2 => {
            let data = match &a.data {
                ArrData::I64(x) => x.iter().map(|i| *i as f64).collect(),
                ArrData::Bool(x) => x.iter().map(|b| *b as u8 as f64).collect(),
                _ => return None,
            };
            Some(Value::arr(Array { dims: a.dims.clone(), data: ArrData::F64(data) }))
        }
        Value::Range(r) => {
            let n = r.len();
            let data = match **r {
                Range::Int { .. } => ArrData::I64((0..n).filter_map(|i| r.get(i).as_i64()).collect()),
                Range::Float { .. } => ArrData::F64((0..n).filter_map(|i| r.get(i).as_f64()).collect()),
            };
            Some(Value::arr(Array { dims: vec![n], data }))
        }
        _ => None,
    }
}

/// `Kind::of` for derivative code, which takes structs apart field by field (`AdArgs`) rather
/// than as `Kind::Rec` / `Kind::MRef` values, and integer matrices as Float64 (`plain_numbers`).
pub fn ad_kind(v: &Value) -> Option<Kind> {
    fn plain(k: Kind) -> bool {
        match k {
            Kind::Rec(_) | Kind::MRef(_) | Kind::MatI | Kind::Arr3F | Kind::Arr3I => false,
            k => k.elts().is_none_or(|es| es.iter().all(|e| plain(*e))),
        }
    }
    Kind::of(v).filter(|k| plain(*k))
}

/// Is `k` a kind that `ad_kind` never gives: a struct by reference or an integer matrix, or a
/// tuple or closure with one?
pub fn holds_ref(k: Kind) -> bool {
    matches!(k, Kind::Rec(_) | Kind::MRef(_) | Kind::MatI | Kind::Arr3F | Kind::Arr3I) || k.elts().is_some_and(|es| es.iter().any(|e| holds_ref(*e)))
}

/// How derivative code is given its data.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum AdForm {
    /// Structs field by field, read before the code runs: it cannot write to them.
    #[default]
    Fields,
    /// Mutable structs and `Ref`s by reference (so that writes to them are made), the others
    /// field by field.
    Mixed,
    /// As `Mixed`, and each struct also whole, by reference: for `ignore_derivatives`, whose
    /// function is called with the data as it is.
    Whole,
    /// All structs by reference, as compiled code takes them.
    Refs,
}

impl AdArgs {
    /// `x` first, as it is; then the data. An empty error: a value compiled code cannot take.
    pub fn of(args: &[Value], form: AdForm) -> Result<AdArgs, String> {
        Self::build(args, 1, form)
    }

    /// Data only (the globals derivative code reads).
    pub fn data(args: &[Value], form: AdForm) -> Result<AdArgs, String> {
        Self::build(args, 0, form)
    }

    fn build(args: &[Value], first_data: usize, form: AdForm) -> Result<AdArgs, String> {
        let refs = form == AdForm::Refs;
        let mut a = AdArgs { mixed: matches!(form, AdForm::Mixed | AdForm::Whole), args: Vec::new(), values: Vec::new(), kinds: Vec::new(), key: Vec::new(), layouts: std::collections::HashMap::new() };
        for (i, v) in args.iter().enumerate() {
            if refs && i >= first_data {
                let plain = if Kind::of(v).is_none() { plain_numbers(v) } else { None };
                let v = plain.as_ref().unwrap_or(v);
                let k = Kind::of(v).ok_or(String::new())?;
                a.args.push(AdArg::Leaf(k));
                a.values.push(v.clone());
                a.kinds.push(k);
                a.key.push(k);
                continue;
            }
            let plain = if i >= first_data { plain_numbers(v) } else { None };
            let v = plain.as_ref().unwrap_or(v);
            if let (Some(k), false) = (ad_kind(v), i >= first_data && matches!(v, Value::NamedTuple(_))) {
                a.args.push(AdArg::Leaf(k));
                a.values.push(v.clone());
                a.kinds.push(k);
                a.key.push(k);
                continue;
            }
            match (i >= first_data, a.field(v, 0)?) {
                (true, AdField::Struct(def, fs)) => match Kind::of(v).filter(|_| form == AdForm::Whole && matches!(v, Value::Struct(_))) {
                    Some(k) => {
                        a.values.push(v.clone());
                        a.kinds.push(k);
                        a.key.push(k);
                        a.args.push(AdArg::Whole(def, fs));
                    }
                    None => a.args.push(AdArg::Struct(def, fs)),
                },
                (true, AdField::Named(names, fs)) => a.args.push(AdArg::Named(names, fs)),
                (true, AdField::Leaf(k)) if a.mixed => a.args.push(AdArg::Leaf(k)),
                _ => return Err(String::new()),
            }
        }
        Ok(a)
    }

    // (the key marks a struct by `Const(u32::MAX - def)`, a named tuple by its kind with no
    // elements, a dropped field by `Func(u32::MAX)`)
    fn field(&mut self, v: &Value, depth: usize) -> Result<AdField, String> {
        // a named tuple is always taken apart: its elements are what the code reads
        if let Value::NamedTuple(nt) = v {
            if depth > 8 {
                return Err("data nested too deeply".into());
            }
            self.key.push(ntuple_kind(&nt.0, &[]));
            let mut fs = Vec::new();
            for x in nt.1.iter() {
                fs.push(self.field(x, depth + 1)?);
            }
            return Ok(AdField::Named(Rc::from(&nt.0[..]), fs));
        }
        let plain = plain_numbers(v);
        let v = plain.as_ref().unwrap_or(v);
        let by_ref = |k: &Kind| self.mixed && matches!(k, Kind::MRef(_) | Kind::Arr3F | Kind::Arr3I);
        if let Some(k) = ad_kind(v).or_else(|| Kind::of(v).filter(by_ref)) {
            self.values.push(v.clone());
            self.kinds.push(k);
            self.key.push(k);
            return Ok(AdField::Leaf(k));
        }
        if let Value::Cell(c) = v {
            if depth > 8 {
                return Err("data nested too deeply".into());
            }
            let at = self.key.len();
            self.key.push(Kind::Nothing);
            let (x, t) = (crate::value::cell_get(c), crate::value::cell_type(c));
            let x = self.field(&x, depth + 1)?;
            let t = Value::Type(Rc::new(t));
            let kt = Kind::Const(const_id(&t));
            self.values.push(t);
            self.kinds.push(kt);
            self.key.push(kt);
            let dropped = vec![matches!(x, AdField::Dropped), false];
            let ks = vec![if dropped[0] { Kind::Nothing } else { ad_field_kind(&x) }, kt];
            let def = ref_ad_def(&ks).ok_or("too many types of `Ref`")?;
            self.key[at] = Kind::Const(u32::MAX - def);
            match self.layouts.get(&def) {
                Some((k0, d0)) if *k0 != ks || *d0 != dropped => return Err("two values of one struct type with fields of different types".into()),
                _ => {
                    self.layouts.insert(def, (ks, dropped));
                }
            }
            return Ok(AdField::Struct(def, vec![x, AdField::Leaf(kt)]));
        }
        let st = match v {
            Value::Struct(s) => s.clone(),
            Value::MStruct(s) => Rc::new(StructVal { def: s.borrow().def, fields: s.borrow().fields.clone() }),
            _ => {
                if let Some((ks, cols)) = tuple_columns(v) {
                    let Some(i) = tuples_def(&ks) else { return Err("too many types of arrays of tuples".into()) };
                    let Some(def) = TUPLE_DEFS.with(|r| r.borrow()[i]) else { return Err(format!("derivative code needs the global `_Tuples{}`", i + 1)) };
                    return self.field(&Value::Struct(Rc::new(StructVal { def, fields: vec![cols] })), depth + 1);
                }
                if let Some((k, fields)) = ragged(v) {
                    // (the caller loads the named definition and tries again)
                    let Some(def) = RAGGED.with(|r| r.get())[k] else { return Err(format!("derivative code needs the global `{}`", RAGGED_NAMES[k])) };
                    return self.field(&Value::Struct(Rc::new(StructVal { def, fields: fields.into() })), depth + 1);
                }
                self.key.push(Kind::Func(u32::MAX));
                return Ok(AdField::Dropped);
            }
        };
        if depth > 8 {
            return Err("data nested too deeply".into());
        }
        self.key.push(Kind::Const(u32::MAX - st.def));
        let mut fs = Vec::new();
        for f in &st.fields {
            fs.push(self.field(f, depth + 1)?);
        }
        let ks: Vec<Kind> = fs
            .iter()
            .map(|f| match f {
                AdField::Leaf(k) => *k,
                AdField::Struct(d, _) => Kind::Struct(*d),
                AdField::Named(..) => named_kind(f),
                AdField::Dropped => Kind::Nothing,
            })
            .collect();
        let dropped: Vec<bool> = fs.iter().map(|f| matches!(f, AdField::Dropped)).collect();
        match self.layouts.get(&st.def) {
            Some((k0, d0)) if *k0 != ks || *d0 != dropped => return Err("two values of one struct type with fields of different types".into()),
            _ => {
                self.layouts.insert(st.def, (ks, dropped));
            }
        }
        Ok(AdField::Struct(st.def, fs))
    }
}

/// Derivative code has one layout for each struct definition: the definition that stands for a
/// `Ref` with a value of this kind and this type there. (`None`: all are taken.)
pub fn ref_ad_def(kinds: &[Kind]) -> Option<u32> {
    thread_local! {
        static DEFS: std::cell::RefCell<Vec<Vec<Kind>>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    DEFS.with(|d| {
        let mut d = d.borrow_mut();
        let i = d.iter().position(|k| k == kinds).unwrap_or_else(|| {
            d.push(kinds.to_vec());
            d.len() - 1
        });
        let def = REF_DEF + 1 + i as u32;
        (def < REF_DEFS).then_some(def)
    })
}

/// Is `def` one of `ref_ad_def`'s?
pub fn is_ref_def(def: u32) -> bool {
    def < REF_DEFS
}

/// The kind of a value given as data field by field (`AdArgs`).
pub fn ad_field_kind(f: &AdField) -> Kind {
    match f {
        AdField::Leaf(k) => *k,
        AdField::Struct(d, _) => Kind::Struct(*d),
        AdField::Named(..) => named_kind(f),
        AdField::Dropped => DROPPED,
    }
}

fn named_kind(f: &AdField) -> Kind {
    let AdField::Named(names, fs) = f else { unreachable!() };
    ntuple_kind(names, &fs.iter().map(ad_field_kind).collect::<Vec<_>>())
}

/// Record the AD layout of a newly defined struct whose fields are not all scalars.
pub fn set_struct_ad_layout(def: u32, fields: Option<Vec<Kind>>) {
    AD_LAYOUTS.with(|l| {
        let mut l = l.borrow_mut();
        if l.len() <= def as usize {
            l.resize(def as usize + 1, None);
        }
        l[def as usize] = fields.map(Rc::from);
    })
}

/// Forget all layouts (a new interpreter numbers its structs from 0).
pub fn clear_struct_layouts() {
    LAYOUTS.with(|l| l.borrow_mut().clear());
    AD_LAYOUTS.with(|l| l.borrow_mut().clear());
    RAGGED.with(|r| r.set([None; 4]));
    TUPLE_DEFS.with(|t| *t.borrow_mut() = [None; N_TUPLES]);
}

thread_local! {
    /// The structs `_RaggedF`, `_RaggedI`, `_RaggedB` and `_RaggedM` (stdlib/autodiff.tuar), once loaded.
    static RAGGED: std::cell::Cell<[Option<u32>; 4]> = const { std::cell::Cell::new([None; 4]) };
}

const RAGGED_NAMES: [&str; 4] = ["_RaggedF", "_RaggedI", "_RaggedB", "_RaggedM"];

pub fn set_ragged(name: &str, def: u32) {
    if let Some(k) = RAGGED_NAMES.iter().position(|n| *n == name) {
        RAGGED.with(|r| {
            let mut x = r.get();
            x[k] = Some(def);
            r.set(x);
        });
    }
}

const N_TUPLES: usize = 12;

thread_local! {
    /// The structs `_Tuples1` ... (stdlib/autodiff.tuar), once loaded: each stands for the vectors
    /// or matrices of one tuple type.
    static TUPLE_DEFS: std::cell::RefCell<[Option<u32>; N_TUPLES]> = const { std::cell::RefCell::new([None; N_TUPLES]) };
    static TUPLE_KINDS: std::cell::RefCell<Vec<Vec<Kind>>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub fn set_tuples(name: &str, def: u32) {
    if let Some(i) = name.strip_prefix("_Tuples").and_then(|n| n.parse::<usize>().ok()).filter(|i| (1..=N_TUPLES).contains(i)) {
        TUPLE_DEFS.with(|t| t.borrow_mut()[i - 1] = Some(def));
    }
}

fn tuples_def(ks: &[Kind]) -> Option<usize> {
    TUPLE_KINDS.with(|t| {
        let mut t = t.borrow_mut();
        let i = t.iter().position(|k| k == ks).unwrap_or_else(|| {
            t.push(ks.to_vec());
            t.len() - 1
        });
        (i < N_TUPLES).then_some(i)
    })
}

/// A vector or matrix of tuples of numbers, all of one type: the kinds of the columns, and the
/// columns, an array of each element's values. (Integers in a matrix as Float64, as
/// `plain_numbers`.)
fn tuple_columns(v: &Value) -> Option<(Vec<Kind>, Value)> {
    let Value::Arr(a) = v else { return None };
    let ArrData::Any(rows) = &a.data else { return None };
    let Value::Tuple(first) = rows.v.first()? else { return None };
    let kinds = first.iter().map(|x| Kind::of(x).filter(|k| matches!(k, Kind::Int | Kind::Float | Kind::Bool))).collect::<Option<Vec<_>>>()?;
    if a.dims.len() > 2 || kinds.is_empty() {
        return None;
    }
    let mut cols: Vec<Vec<Value>> = kinds.iter().map(|_| Vec::with_capacity(rows.v.len())).collect();
    for r in &rows.v {
        let Value::Tuple(t) = r else { return None };
        if t.len() != kinds.len() {
            return None;
        }
        for ((x, k), c) in t.iter().zip(&kinds).zip(&mut cols) {
            if Kind::of(x) != Some(*k) {
                return None;
            }
            c.push(x.clone());
        }
    }
    let cols: Vec<Value> = cols
        .into_iter()
        .map(|c| {
            let c = Value::arr(Array::from_values(c, a.dims.clone()));
            plain_numbers(&c).unwrap_or(c)
        })
        .collect();
    Some((cols.iter().map(ad_kind).collect::<Option<Vec<_>>>()?, Value::tuple(cols)))
}

/// Is `v` an array of tuples that derivative code takes?
pub fn is_tuples(v: &Value) -> bool {
    tuple_columns(v).is_some()
}

/// Is `v` a vector of vectors of numbers of one type, or of matrices?
pub fn is_ragged(v: &Value) -> bool {
    ragged(v).is_some()
}

/// A vector of vectors of numbers given as data: which of `RAGGED_NAMES`, the elements end to
/// end, where each vector starts (and where the last ends), and for matrices (their elements as
/// Float64, as `plain_numbers`) their numbers of rows.
fn ragged(v: &Value) -> Option<(usize, Vec<Value>)> {
    let Value::Arr(a) = v else { return None };
    let ArrData::Any(rows) = &a.data else { return None };
    if a.dims.len() != 1 || rows.v.is_empty() {
        return None;
    }
    let mut start = Vec::with_capacity(rows.v.len() + 1);
    start.push(1);
    let (mut fs, mut is, mut bs) = (Vec::new(), Vec::new(), Vec::new());
    let mut which = None;
    let mut nrow = Vec::new();
    for r in &rows.v {
        let Value::Arr(r) = r else { return None };
        if r.dims.len() == 2 {
            nrow.push(r.dims[0] as i64);
        } else if r.dims.len() != 1 {
            return None;
        }
        let k = match &r.data {
            ArrData::I64(x) if r.dims.len() == 2 => {
                fs.extend(x.iter().map(|i| *i as f64));
                3
            }
            ArrData::Bool(x) if r.dims.len() == 2 => {
                fs.extend(x.iter().map(|b| *b as u8 as f64));
                3
            }
            ArrData::F64(x) if r.dims.len() == 2 => {
                fs.extend_from_slice(x);
                3
            }
            ArrData::F64(x) => {
                fs.extend_from_slice(x);
                0
            }
            ArrData::I64(x) => {
                is.extend_from_slice(x);
                1
            }
            ArrData::Bool(x) => {
                bs.extend_from_slice(x);
                2
            }
            ArrData::Any(_) => return None,
            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
        };
        if *which.get_or_insert(k) != k {
            return None;
        }
        start.push(1 + (fs.len() + is.len() + bs.len()) as i64);
    }
    let k = which?;
    let data = match k {
        0 | 3 => ArrData::F64(fs),
        1 => ArrData::I64(is),
        _ => ArrData::Bool(bs),
    };
    let column = |data: ArrData, n: usize| Value::arr(Array { dims: vec![n], data });
    let n = start[start.len() - 1] as usize - 1;
    let m = start.len();
    let mut fields = vec![column(data, n), column(ArrData::I64(start), m)];
    if k == 3 {
        fields.push(column(ArrData::I64(nrow), m - 1));
    }
    Some((k, fields))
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
/// (Symbols and types, the common constants, are found by hashing; `egal` compares them by value.)
pub fn const_id(v: &Value) -> u32 {
    thread_local! {
        static SYMS: std::cell::RefCell<FastMap<crate::value::Sym, u32>> = Default::default();
        static TYPES: std::cell::RefCell<FastMap<Type, u32>> = Default::default();
    }
    let push = |v: &Value| {
        CONSTS.with(|c| {
            let mut c = c.borrow_mut();
            c.push(v.clone());
            (c.len() - 1) as u32
        })
    };
    match v {
        Value::Sym(s) => {
            if let Some(i) = SYMS.with(|m| m.borrow().get(s).copied()) {
                return i;
            }
            let i = push(v);
            SYMS.with(|m| m.borrow_mut().insert(s.clone(), i));
            i
        }
        Value::Type(t) => {
            if let Some(i) = TYPES.with(|m| m.borrow().get(&**t).copied()) {
                return i;
            }
            let i = push(v);
            TYPES.with(|m| m.borrow_mut().insert((**t).clone(), i));
            i
        }
        _ => {
            if let Some(i) = CONSTS.with(|c| c.borrow().iter().position(|x| !matches!(x, Value::Sym(_) | Value::Type(_)) && crate::builtins::egal(x, v))) {
                return i as u32;
            }
            push(v)
        }
    }
}

thread_local! {
    static ARRAYS: std::cell::RefCell<Vec<Rc<Array>>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Add an array to the pool of compiled code, which keeps it alive (and, values being copied on
/// write, unchanged) for good.
pub fn const_array_id(a: &Rc<Array>) -> u32 {
    ARRAYS.with(|p| {
        let mut p = p.borrow_mut();
        if let Some(i) = p.iter().position(|x| Rc::ptr_eq(x, a)) {
            return i as u32;
        }
        p.push(a.clone());
        (p.len() - 1) as u32
    })
}

/// A pooled array.
pub fn const_array(id: u32) -> Rc<Array> {
    ARRAYS.with(|p| p.borrow()[id as usize].clone())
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
                (ArrData::I64(_), 2) => Kind::MatI,
                (ArrData::F64(_), 3) => Kind::Arr3F,
                (ArrData::I64(_), 3) => Kind::Arr3I,
                _ => return None,
            },
            Value::Gpu(a) => match (&a.data, a.dims.len()) {
                (ArrData::Gpu(b), 1) if b.elt == crate::gpu::Elt::F => Kind::VecG,
                (ArrData::Gpu(b), 2) if b.elt == crate::gpu::Elt::F => Kind::MatG,
                (_, 1) => Kind::IdxG,
                (_, 2) => Kind::MatG,
                _ => return None,
            },
            Value::Struct(st) if struct_layout(st.def).is_some() => Kind::Struct(st.def),
            // (structs of other structs and arrays, named tuples: worked out once per object,
            // while no write changes what it holds)
            Value::Struct(_) | Value::MStruct(_) | Value::Cell(_) | Value::NamedTuple(_) if MREF_DEPTH.with(|c| c.get()) == 0 => {
                thread_local! {
                    static CACHE: std::cell::RefCell<ObjCache<Option<Kind>>> = Default::default();
                }
                if let Some(k) = CACHE.with(|c| c.borrow_mut().get(v)) {
                    return k;
                }
                let k = Kind::of_struct(v);
                CACHE.with(|c| c.borrow_mut().put(v, k));
                return k;
            }
            Value::Struct(_) | Value::MStruct(_) | Value::Cell(_) | Value::NamedTuple(_) => return Kind::of_struct(v),
            Value::Tuple(t) => tuple_kind(&t.iter().map(Kind::of).collect::<Option<Vec<_>>>()?),
            Value::Sym(_) => Kind::Const(const_id(v)),
            Value::SArr(a) if a.len() <= SARR_MAX => match &a.data {
                ArrData::F64(_) => sarr_kind(&a.dims, Kind::Float),
                ArrData::I64(_) => sarr_kind(&a.dims, Kind::Int),
                ArrData::Bool(_) => sarr_kind(&a.dims, Kind::Bool),
                ArrData::Any(_) => return None,
                ArrData::Gpu(_) => unreachable!("an array on the GPU"),
            },
            Value::Func(f) => Kind::Func(*f),
            Value::Type(_) | Value::Val(_) => Kind::Const(const_id(v)),
            Value::Closure(c) => c.kind()?,
            _ => return None,
        })
    }
    /// [`Kind::of`] for a struct without a scalar layout or a named tuple, computed (`MREF_DEPTH`
    /// counts nesting).
    fn of_struct(v: &Value) -> Option<Kind> {
        Some(match v {
            Value::Struct(st) => rec_kind(st.def, &st.fields.iter().map(|x| Kind::of(x).unwrap_or(DROPPED)).collect::<Vec<_>>(), struct_type(st.def, &st.fields)),
            Value::MStruct(m) | Value::Cell(m) => {
                let d = MREF_DEPTH.with(|c| c.get());
                if d >= 3 {
                    return None;
                }
                MREF_DEPTH.with(|c| c.set(d + 1));
                let s = m.borrow();
                let fs: Vec<Kind> = s.fields.iter().map(|x| Kind::of(x).unwrap_or(DROPPED)).collect();
                MREF_DEPTH.with(|c| c.set(d));
                mref_kind(s.def, &fs, type_of_simple(v))
            }
            Value::NamedTuple(nt) => ntuple_kind(&nt.0, &nt.1.iter().map(Kind::of).collect::<Option<Vec<_>>>()?),
            _ => return None,
        })
    }
    /// Is there a mutable struct in the value? (Its kind can change while the value stays the same.)
    pub fn holds_mref(self) -> bool {
        match self {
            Kind::MRef(_) => true,
            Kind::Rec(id) => rec_parts(id).1.iter().any(|k| *k != DROPPED && k.holds_mref()),
            k => k.elts().is_some_and(|es| es.iter().any(|k| *k != DROPPED && k.holds_mref())),
        }
    }
    /// Element kinds of a tuple, captured kinds of a closure.
    pub fn elts(self) -> Option<Rc<[Kind]>> {
        match self {
            Kind::Tuple(id) => Some(tuple_elts(id)),
            Kind::Closure(id) => Some(closure_parts(id).1),
            Kind::SArr(id) => Some(sarr_parts(id).1),
            Kind::NTuple(id) => Some(ntuple_parts(id).1),
            _ => None,
        }
    }
    /// Is the value itself known at compile time?
    pub fn is_known(self) -> bool {
        matches!(self, Kind::Func(_) | Kind::Const(_) | Kind::Nothing)
    }
    /// Does the kind say what a function (or a type, or other constant) is, so that code for it
    /// is particular to that value?
    pub fn is_comptime(self) -> bool {
        match self {
            Kind::Func(_) | Kind::Const(_) | Kind::Closure(_) => true,
            Kind::Tuple(id) => tuple_elts(id).iter().any(|k| k.is_comptime()),
            Kind::NTuple(id) => ntuple_parts(id).1.iter().any(|k| k.is_comptime()),
            Kind::Rec(id) => rec_parts(id).1.iter().any(|k| *k != DROPPED && k.is_comptime()),
            _ => false,
        }
    }
    /// Number of 64-bit words in the flattened representation.
    pub fn words(self) -> usize {
        match self {
            Kind::Nothing | Kind::Func(_) | Kind::Const(_) => 0,
            Kind::Bool | Kind::Int | Kind::Float => 1,
            Kind::VecF | Kind::VecI | Kind::VecB | Kind::VecG | Kind::IdxG => 3,
            Kind::MatF | Kind::MatI | Kind::MatG => 4,
            Kind::Arr3F | Kind::Arr3I => 5,
            Kind::Struct(def) => struct_layout(def).map_or(0, |l| l.len()),
            Kind::Tuple(_) | Kind::Closure(_) | Kind::SArr(_) | Kind::NTuple(_) => self.elts().unwrap().iter().map(|k| k.words()).sum(),
            Kind::Rec(_) | Kind::MRef(_) => 1,
        }
    }
    pub fn is_array(self) -> bool {
        matches!(self, Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF | Kind::MatI | Kind::Arr3F | Kind::Arr3I) || self.on_gpu()
    }
    pub fn on_gpu(self) -> bool {
        matches!(self, Kind::VecG | Kind::MatG | Kind::IdxG)
    }
    /// The kind of the same array fetched from the GPU; other kinds as they are.
    pub fn as_cpu(self) -> Kind {
        match self {
            Kind::VecG => Kind::VecF,
            Kind::MatG => Kind::MatF,
            Kind::IdxG => Kind::VecI,
            k => k,
        }
    }
    /// The kind of the same array on the GPU, if compiled code has one.
    pub fn as_gpu(self) -> Option<Kind> {
        match self {
            Kind::VecF | Kind::VecG => Some(Kind::VecG),
            Kind::MatF | Kind::MatG => Some(Kind::MatG),
            Kind::VecI | Kind::VecB | Kind::IdxG => Some(Kind::IdxG),
            _ => None,
        }
    }
    /// Does the flattened value hold array references (an array, or a tuple or closure with one
    /// inside)?
    pub fn has_refs(self) -> bool {
        match self.elts() {
            Some(es) => es.iter().any(|k| k.has_refs()),
            None => self.is_array(),
        }
    }
    /// Word offsets of the array references in the flattened value (each is an `Rc` pointer).
    pub fn ref_words(self) -> Vec<usize> {
        fn go(k: Kind, base: usize, out: &mut Vec<usize>) {
            if let Some(es) = k.elts() {
                let mut off = base;
                for e in es.iter() {
                    go(*e, off, out);
                    off += e.words();
                }
            } else if k.is_array() {
                out.push(base);
            }
        }
        let mut out = Vec::new();
        go(self, 0, &mut out);
        out
    }
    /// The Tuar type, for dispatch.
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
            Kind::MatI => Type::Array(Some(Box::new(Type::Int64)), Some(2)),
            Kind::Arr3F => Type::Array(Some(Box::new(Type::Float64)), Some(3)),
            Kind::Arr3I => Type::Array(Some(Box::new(Type::Int64)), Some(3)),
            Kind::VecG | Kind::IdxG => Type::Gpu(Some(1)),
            Kind::MatG => Type::Gpu(Some(2)),
            Kind::Func(f) => Type::FnOf(f),
            Kind::Closure(_) => Type::Function,
            Kind::Const(id) => match const_value(id) {
                Value::Type(t) => Type::TypeOf(Box::new((*t).clone())),
                v => type_of_simple(&v),
            },
            Kind::Struct(def) if is_ref_def(def) => {
                let t = struct_ad_layout(def).and_then(|l| match l[1] {
                    Kind::Const(t) => match const_value(t) {
                        Value::Type(t) => Some((*t).clone()),
                        _ => None,
                    },
                    _ => Some(l[0].jtype()),
                });
                Type::Param(crate::value::Gen::Ref, vec![t])
            }
            Kind::Struct(def) => Type::Struct(def),
            Kind::Tuple(id) => Type::Tuple(Some(tuple_elts(id).iter().map(|k| k.jtype()).collect())),
            Kind::NTuple(_) => Type::NamedTuple,
            Kind::Rec(id) => def_type(&RECS, id),
            Kind::MRef(id) => def_type(&MREFS, id),
            Kind::SArr(id) => {
                let (dims, elts) = sarr_parts(id);
                let e = elts.first().map_or(Type::Float64, |k| k.jtype());
                Type::SArr(Some(dims.len() as u8), Some(dims.to_vec()), Some(Box::new(e)))
            }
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
            Kind::MatI => "Matrix{Int64}",
            Kind::Arr3F => "Array{Float64, 3}",
            Kind::Arr3I => "Array{Int64, 3}",
            Kind::VecG | Kind::IdxG => "GPUVector",
            Kind::MatG => "GPUMatrix",
            Kind::Func(_) => "Function",
            Kind::Const(_) => "constant",
            Kind::Closure(_) => "closure",
            Kind::Struct(_) => "struct",
            Kind::Tuple(_) => "Tuple",
            Kind::NTuple(_) => "NamedTuple",
            Kind::Rec(_) => "struct",
            Kind::MRef(_) => "mutable struct",
            Kind::SArr(_) => "fixed-size array",
        }
    }

    /// Append the flattened words of `v` (of this kind). Arrays are borrowed: `v` keeps them
    /// alive (owned array arguments are handled by the caller).
    pub fn push_words(self, v: &Value, words: &mut Vec<u64>) {
        match (self, v) {
            (Kind::Int, Value::Int(x)) => words.push(*x as u64),
            (Kind::Float, Value::Float(x)) => words.push(x.to_bits()),
            (Kind::Bool, Value::Bool(b)) => words.push(*b as u64),
            (Kind::Nothing, Value::Nothing) | (Kind::Func(_), Value::Func(_)) | (Kind::Const(_), _) => {}
            (Kind::Closure(id), Value::Closure(c)) => {
                for (k, x) in closure_parts(id).1.iter().zip(&c.captures) {
                    k.push_words(x, words);
                }
            }
            (Kind::Struct(_), Value::Struct(st)) => struct_words(st, words),
            (Kind::Rec(_), Value::Struct(st)) => words.push(Rc::as_ptr(st) as u64),
            (Kind::MRef(_), Value::MStruct(m) | Value::Cell(m)) => words.push(Rc::as_ptr(m) as u64),
            (Kind::Tuple(id), Value::Tuple(t)) => {
                for (k, x) in tuple_elts(id).iter().zip(t.iter()) {
                    k.push_words(x, words);
                }
            }
            (Kind::NTuple(id), Value::NamedTuple(nt)) => {
                for (k, x) in ntuple_parts(id).1.iter().zip(nt.1.iter()) {
                    k.push_words(x, words);
                }
            }
            (Kind::SArr(_), Value::SArr(a)) => match &a.data {
                ArrData::F64(d) => words.extend(d.iter().map(|x| x.to_bits())),
                ArrData::I64(d) => words.extend(d.iter().map(|x| *x as u64)),
                ArrData::Bool(d) => words.extend(d.iter().map(|x| *x as u64)),
                ArrData::Any(_) => unreachable!("fixed-size array kind of an untyped array"),
                ArrData::Gpu(_) => unreachable!("an array on the GPU"),
            },
            (k, Value::Arr(rc) | Value::Gpu(rc)) if k.is_array() => {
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
            Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF | Kind::MatI | Kind::Arr3F | Kind::Arr3I | Kind::VecG | Kind::MatG | Kind::IdxG => {
                let p = w[0] as *const Array;
                // SAFETY: (caller) a live array pointer holding a reference for us if `take`
                unsafe {
                    if !take {
                        Rc::increment_strong_count(p);
                    }
                    if self.on_gpu() { Value::Gpu(Rc::from_raw(p)) } else { Value::Arr(Rc::from_raw(p)) }
                }
            }
            Kind::Struct(def) => struct_from_words(def, &w[..self.words()]),
            Kind::SArr(id) => {
                let (dims, elts) = sarr_parts(id);
                let n = elts.len();
                let data = match elts.first() {
                    Some(Kind::Int) => ArrData::I64(w[..n].iter().map(|x| *x as i64).collect()),
                    Some(Kind::Bool) => ArrData::Bool(w[..n].iter().map(|x| *x & 0xff != 0).collect()),
                    _ => ArrData::F64(w[..n].iter().map(|x| f64::from_bits(*x)).collect()),
                };
                Value::SArr(Rc::new(Array { dims: dims.to_vec(), data }))
            }
            Kind::MRef(id) => {
                // (borrowed: always a new reference)
                let p = w[0] as *const std::cell::RefCell<StructVal>;
                // SAFETY: (caller) a live mutable struct pointer (an argument or pinned)
                unsafe {
                    Rc::increment_strong_count(p);
                    let m = Rc::from_raw(p);
                    if mref_parts(id).0 == REF_DEF { Value::Cell(m) } else { Value::MStruct(m) }
                }
            }
            Kind::Rec(_) => {
                // (borrowed: always a new reference)
                let p = w[0] as *const StructVal;
                // SAFETY: (caller) a live struct pointer (an argument or pinned)
                unsafe {
                    Rc::increment_strong_count(p);
                    Value::Struct(Rc::from_raw(p))
                }
            }
            Kind::Tuple(_) | Kind::Closure(_) | Kind::NTuple(_) => {
                let mut off = 0;
                let mut out = Vec::new();
                for k in self.elts().unwrap().iter() {
                    // SAFETY: (caller) the element's words follow
                    out.push(unsafe { k.from_words(&w[off..], take) });
                    off += k.words();
                }
                match self {
                    Kind::Closure(id) => Value::Closure(Rc::new(Closure::new(closure_body(closure_parts(id).0), out))),
                    Kind::NTuple(id) => Value::NamedTuple(Rc::new((ntuple_parts(id).0.to_vec(), out))),
                    _ => Value::tuple(out),
                }
            }
            Kind::Func(fid) => Value::Func(fid),
            Kind::Const(id) => const_value(id),
        }
    }
}

thread_local! {
    /// Mutable structs native code got other than as arguments (`Kind::MRef`), kept alive until
    /// the outermost native call returns.
    static PINS: std::cell::RefCell<Vec<Value>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Counts the times `PINS` was emptied: what was pinned under another count is not any more.
    static PIN_GEN: std::cell::Cell<u64> = const { std::cell::Cell::new(1) };
    /// Native calls running (nested through runtime calls).
    static NATIVE_DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// Do the structs native code holds still have the field kinds it was compiled for? A native call
/// is chosen by the kinds its arguments have at that moment, and every write that changes a kind
/// starts a new shape epoch, so they do until one begins during the outermost call.
/// (Then a field read checks what it finds.)
#[inline]
pub fn kinds_hold() -> bool {
    // SAFETY: this thread's flag
    unsafe { *kinds_changed_at() == 0 }
}

/// Where this thread's `PIN_GEN` is: compiled code reads it.
pub fn pin_gen_at() -> *mut u64 {
    PIN_GEN.with(|k| k.as_ptr())
}

/// Keep struct `v` (`Kind::MRef`, `Kind::Rec`) alive while native code runs.
pub fn pin(v: Value) {
    PINS.with(|p| {
        let mut p = p.borrow_mut();
        // (the same object read again and again in a loop)
        let same = |x: &Value| match (x, &v) {
            (Value::MStruct(a), Value::MStruct(b)) | (Value::Cell(a), Value::Cell(b)) => Rc::ptr_eq(a, b),
            (Value::Struct(a), Value::Struct(b)) => Rc::ptr_eq(a, b),
            _ => false,
        };
        if p.iter().rev().take(8).any(same) {
            return;
        }
        p.push(v);
    })
}

/// Entry point: `entry(ctx, args, ret)`; `args` holds the flattened arguments, `ret` receives the
/// flattened result followed (in-out functions) by the final values of the in-out arguments.
pub type EntryFn = unsafe extern "C" fn(*mut JitCtx, *const u64, *mut u64);

/// A compiled specialisation of a method, callable from the interpreter.
pub struct NativeEntry {
    pub entry: EntryFn,
    pub params: Vec<Kind>,
    /// Owned array parameters (the function updates them): the caller passes a unique reference
    /// (copy-on-write, as T0 would before writing) and gives it up.
    pub owned: Vec<bool>,
    pub ret: Kind,
    /// `!` function: its in-out arguments (bit k: argument k, `Interp::inout_mask`). Native code
    /// hands back their final values, which the caller writes back to its variables; the first
    /// argument's also when it raises.
    pub inout: u64,
    /// Signature, e.g. `f(::Float64)` (profiler, logs).
    pub name: String,
    /// Derivative code: how its data is passed.
    pub form: std::cell::Cell<AdForm>,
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
    /// Tapes of reverse-mode derivative code (`tuar_jit::ad`): primal values and branch tags the
    /// reverse sweep needs, pushed by the forward sweep and popped in reverse order. Native code
    /// pushes and pops inline (these fields are at fixed offsets: `TAPE_F`, `TAPE_I`) and calls
    /// a helper only to grow a full tape.
    pub tape_f: Tape<f64>,
    pub tape_i: Tape<i64>,
    pub error: Option<TuarError>,
    /// Error sites (function name, line), indexed by the site ids baked into native code.
    pub sites: Vec<Frame>,
    /// Sites of the precompiled standard library (ids with the top bit set).
    pub aot_sites: Vec<Frame>,
    /// The interpreter running the native code (set on every entry), for runtime calls of
    /// builtins from native code.
    pub interp: *mut Interp,
}

/// Byte offsets in `JitCtx` of the two tapes (each `ptr, len, cap` words).
pub const TAPE_F: i32 = 24;
pub const TAPE_I: i32 = 48;
// Native code reads these offsets; a 32-bit target (wasm32) has no JIT and a different layout.
#[cfg(target_pointer_width = "64")]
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
    /// (function name, line, file) of a site id baked into native code.
    pub fn site_info(&self, site: u32) -> Frame {
        const AOT: u32 = 1 << 31;
        if site & AOT != 0 { self.aot_sites[(site & !AOT) as usize].clone() } else { self.sites[site as usize].clone() }
    }
    /// Record an error raised at `site` (sets the flag native code tests).
    pub fn raise(&mut self, site: u32, msg: String) {
        let s = self.site_info(site);
        let mut e = TuarError::new(msg, s.1);
        e.trace.push(s);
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
    /// From the `TUAR_JIT` environment variable (`off`, `auto`, `always`); default `auto`.
    pub fn from_env() -> JitMode {
        match std::env::var("TUAR_JIT").as_deref() {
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
    /// Makes another of these, for an interpreter on another thread (`workers.rs`).
    fn factory(&self) -> Option<fn() -> Box<dyn JitBackend>> {
        None
    }
    /// Cumulative compile time per pass, in seconds.
    fn pass_times(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }
    /// Is native code for this call built into the binary (precompiled standard library)? Then
    /// it is used from the first call.
    fn precompiled(&self, _it: &Interp, _fid: u32, _m: u32, _args: &[Value]) -> bool {
        false
    }
    /// Compile derivative code (`tuar_jit::ad`, see [`AdMode`]) of `lam` for the primal arguments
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
    /// `(x, v, data...) -> (f, Tuar v)`, `v` shaped like `x` (forward mode).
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
    /// Closures: the kind of the captured values (`Closure::kind_id`), else 0.
    pub caps: u32,
    pub epoch: u32,
    pub state: TierState,
}

/// Does the body loop or call function `fid` directly (recursion)? Such functions are compiled on
/// their first call.
pub fn is_hot(lam: &Lambda, fid: u32, it: &Interp) -> bool {
    /// Builtins that call their first argument for each element of the second.
    const MAPS: &[&str] = &["sum", "prod", "maximum", "minimum", "mean", "map", "count", "any", "all"];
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
                // `sum(x -> ..., v)` loops over `v`
                let maps = matches!(args.first(), Some(a) if matches!(a.node, MakeClosure { .. }))
                    && match &**f {
                        Const(Value::Func(g)) => MAPS.contains(&&*it.fns[*g as usize].name),
                        Global(g) => matches!(it.globals[*g as usize], Value::Func(h) if MAPS.contains(&&*it.fns[h as usize].name)),
                        _ => false,
                    };
                direct || maps || walk(f, fid, it) || args.iter().any(|a| walk(&a.node, fid, it))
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
    /// `out`: an in-out call's set (`call_native_out`).
    pub(crate) fn tier_call(&mut self, fid: u32, m: u32, key: u64, args: &mut Vec<Value>, out: u64) -> Option<R> {
        self.tier_call_lam(None, fid, m, key, 0, args, out)
    }

    /// `tier_call` of a closure (its captured values follow its arguments in `args`).
    pub(crate) fn tier_call_closure(&mut self, c: &Rc<Closure>, key: u64, caps: u32, args: &mut Vec<Value>) -> Option<R> {
        self.tier_call_lam(Some(c), closure_fid(&c.lambda), 0, key, caps, args, 0)
    }

    #[allow(clippy::too_many_arguments)]
    fn tier_call_lam(&mut self, clo: Option<&Rc<Closure>>, fid: u32, m: u32, key: u64, caps: u32, args: &mut Vec<Value>, out: u64) -> Option<R> {
        let epoch = self.epoch;
        // structs whose fields compiled code reads: a slot per kind of struct (`arg_key_fine`),
        // unless one of them already failed to compile (`coarse`)
        let nargs = match clo {
            Some(c) => c.lambda.nparams,
            None => args.len(),
        };
        let mut key = key;
        let mut coarse = None;
        if crate::interp::needs_fine_key(&args[..nargs]) {
            let lam: &Lambda = match clo {
                Some(c) => &c.lambda,
                None => &self.fns[fid as usize].methods[m as usize].lambda,
            };
            if lam.tier.borrow().iter().any(|s| s.key == key && s.caps == caps && s.epoch == epoch && matches!(s.state, TierState::Failed)) {
                self.tier_failed = true;
                return None;
            }
            coarse = Some(key);
            key = crate::interp::arg_key_fine(&args[..nargs]);
            if key == 0 {
                return None;
            }
        }
        let state = {
            let lam: &Lambda = match clo {
                Some(c) => &c.lambda,
                None => &self.fns[fid as usize].methods[m as usize].lambda,
            };
            let mut tier = lam.tier.borrow_mut();
            let pre = |it: &Interp, args: &[Value]| clo.is_none() && it.jit.as_ref().is_some_and(|j| j.precompiled(it, fid, m, args));
            let pos = match tier.iter().position(|s| s.key == key && s.caps == caps) {
                Some(p) => p,
                None => {
                    tier.push(TierSlot { key, caps, epoch, state: TierState::Interp { calls: 0, hot: pre(self, args) || is_hot(lam, fid, self) } });
                    tier.len() - 1
                }
            };
            let slot = &mut tier[pos];
            if slot.epoch != epoch {
                slot.epoch = epoch;
                slot.state = TierState::Interp { calls: 0, hot: pre(self, args) || is_hot(lam, fid, self) };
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
                for a in args.iter() {
                    self.preload_value(a);
                }
                let mut jit = self.jit.take()?;
                let name = lambda_of(self, fid, m).name.clone();
                if let Some(p) = &mut self.prof {
                    p.enter(crate::prof::Where::Compile, fid as usize, || name.to_string());
                }
                let t0 = crate::clock::Instant::now();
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
                let lam = lambda_of(self, fid, m);
                let mut tier = lam.tier.borrow_mut();
                if let Some(slot) = tier.iter_mut().find(|s| s.key == key && s.caps == caps) {
                    slot.state = match &r {
                        Some(ne) => TierState::Native(ne.clone()),
                        None => TierState::Failed,
                    };
                }
                // (a method that fails for one kind of struct fails for the others: stop looking)
                if let (None, Some(c)) = (&r, coarse) {
                    match tier.iter_mut().find(|s| s.key == c && s.caps == caps) {
                        Some(s) => {
                            s.epoch = epoch;
                            s.state = TierState::Failed;
                        }
                        None => tier.push(TierSlot { key: c, caps, epoch, state: TierState::Failed }),
                    }
                }
                r?
            }
        };
        if let Some(p) = &mut self.prof {
            p.enter(crate::prof::Where::T1, Rc::as_ptr(&ne) as usize, || ne.name.clone());
            let r = self.call_native_out(&ne, args, out);
            self.prof.as_mut().unwrap().exit();
            return Some(r);
        }
        Some(self.call_native_out(&ne, args, out))
    }

    /// `f(::T1, ::T2)` for messages.
    pub fn call_sig(&self, fid: u32, args: &[Value]) -> String {
        let tys: Vec<String> = args.iter().map(|a| format!("::{}", self.type_name_of(a))).collect();
        let name = if fid & CLOSURE_FID != 0 { closure_body(fid).name.clone() } else { self.fns[fid as usize].name.clone() };
        format!("{name}({})", tys.join(", "))
    }

    /// Call native code with interpreter values.
    pub fn call_native(&mut self, ne: &NativeEntry, args: &mut Vec<Value>) -> R {
        self.call_native_out(ne, args, 0)
    }

    /// `call_native` for an in-out call with set `out`: on return `args[k]` holds the new value
    /// of each argument `k` in it (as passed in, for one the function does not hand back).
    pub fn call_native_out(&mut self, ne: &NativeEntry, args: &mut Vec<Value>, out: u64) -> R {
        let mut words = std::mem::take(&mut self.native_words);
        words.clear();
        for (i, a) in args.iter_mut().enumerate() {
            let k = ne.params[i];
            match a {
                a @ Value::Arr(_) if k.is_array() && ne.owned[i] => {
                    // hand over a reference (the function copies on write, as T0 does); keep one
                    // that the caller wants back but the function does not hand back
                    let keep = i < 64 && out >> i & 1 != 0 && ne.inout >> i & 1 == 0;
                    let Value::Arr(rc) = (if keep { a.clone() } else { std::mem::replace(a, Value::Nothing) }) else { unreachable!() };
                    let data = arr_data_ptr(&rc);
                    let dims = rc.dims.clone();
                    words.push(Rc::into_raw(rc) as u64);
                    words.push(data);
                    words.extend(dims.iter().map(|d| *d as u64));
                }
                a => k.push_words(a, &mut words),
            }
        }
        let nret = ne.ret.words() + (0..ne.params.len().min(64)).filter(|k| ne.inout >> k & 1 != 0).map(|k| ne.params[k].words()).sum::<usize>();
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
        // native code may call builtins that run Tuar code that enters native code again
        let saved_limit = self.jit_ctx.stack_limit;
        self.jit_ctx.interp = self as *mut Interp;
        self.jit_ctx.stack_limit = sp.saturating_sub(self.native_stack_budget as u64);
        self.jit_ctx.err = 0;
        self.jit_ctx.final_ = 0;
        let ctx: *mut JitCtx = &mut *self.jit_ctx;
        let depth = NATIVE_DEPTH.with(|d| d.replace(d.get() + 1));
        if depth == 0 {
            // SAFETY: this thread's flag
            unsafe { *kinds_changed_at() = 0 };
        }
        // SAFETY: `ne.entry` was compiled for exactly these argument kinds; borrowed arrays stay
        // alive (owned by `args`) for the duration of the call, owned ones were handed over.
        unsafe { (ne.entry)(ctx, words.as_ptr(), ret.as_mut_ptr()) };
        NATIVE_DEPTH.with(|d| d.set(depth));
        // (after the results are boxed, which takes references of their own)
        let unpin = || {
            if depth == 0 {
                let pins = PINS.with(|p| std::mem::take(&mut *p.borrow_mut()));
                if !pins.is_empty() {
                    PIN_GEN.with(|g| g.set(g.get() + 1));
                }
                drop(pins);
            }
        };
        self.native_words = words;
        self.jit_ctx.stack_limit = saved_limit;
        if self.jit_ctx.err != 0 {
            self.jit_ctx.err = 0;
            if ne.inout & 1 != 0 && ne.params[0].is_array() {
                let p = std::mem::replace(&mut self.jit_ctx.final_, 0) as *const Array;
                assert!(!p.is_null(), "in-out native function raised without handing back its argument");
                // SAFETY: native code handed over a reference to a live array.
                args[0] = Value::Arr(unsafe { Rc::from_raw(p) });
            }
            let e = self.jit_ctx.error.take().unwrap_or_else(|| TuarError::new("native code failed", self.line));
            unpin();
            return Err(Ctrl::Err(Box::new(e)));
        }
        // SAFETY: native code returned a flattened value of kind `ne.ret`, then the final values of
        // the in-out arguments (references for us)
        let v = unsafe { ne.ret.from_words(ret, true) };
        let mut at = ne.ret.words();
        for k in 0..ne.params.len().min(64) {
            if ne.inout >> k & 1 != 0 {
                // SAFETY: as above
                args[k] = unsafe { ne.params[k].from_words(&ret[at..], true) };
                at += ne.params[k].words();
            }
        }
        unpin();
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
        ArrData::Gpu(_) => 0,
    }
}

impl Node {
    /// Visit the direct children of a node.
    pub fn for_each_child(&self, f: &mut dyn FnMut(&Node)) {
        use Node::*;
        match self {
            Const(_) | Local(_) | Global(_) | Line(_) | Break | Continue | NewStruct(..) | TypeVal(_) | SelfClosure | SiblingClosure(..) => {}
            SetLocal(_, v) | SetGlobal(_, v) | Not(v) | Return(v) | Neg(_, v) | GetField(v, _, _) | TypeAssert(v, ..) | Measure(_, v) | Assert(v, _) | Show(_, v) => f(v),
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
            Call { f: g, args, kw, .. } => {
                f(g);
                args.iter().for_each(|a| f(&a.node));
                kw.iter().for_each(|(_, n)| f(n));
            }
            CallInout { f: g, args, kw, after, .. } => {
                f(g);
                args.iter().for_each(|a| f(&a.node));
                kw.iter().for_each(|(_, n)| f(n));
                after.iter().for_each(|(_, n)| f(n));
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
            SetPath { root, steps, op } => {
                if let crate::lower::PathRoot::Value(n, _) = root {
                    f(n);
                }
                for s in steps {
                    if let crate::lower::PathStep::Index(xs) | crate::lower::PathStep::View(xs) = s {
                        xs.iter().for_each(|n| f(n));
                    }
                }
                op.for_each_child(f)
            }
            Release(_, x) => f(x),
            CCall(c) => {
                if let crate::ffi::CTarget::Library(_, n) | crate::ffi::CTarget::Pointer(n) = &c.target {
                    f(n);
                }
                c.args.iter().for_each(|n| f(n))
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
                if let Some(c) = catch {
                    f(c);
                }
                if let Some(x) = finally {
                    f(x);
                }
            }
        }
    }
}
