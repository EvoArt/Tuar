//! Runtime values. Everything is a value (copy-on-write via `Rc`); see PLAN.md, decision 4.
use tuar_syntax::fmt::{fmt_float, repr_char, repr_str};
use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

pub type Sym = Rc<str>;

/// A fixed-size integer type other than `Int64` (which is `Value::Int`): `Int8` ... `Int128`,
/// `UInt8` ... `UInt128` (`ints.rs`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IW {
    I8,
    I16,
    I32,
    I128,
    U8,
    U16,
    U32,
    U64,
    U128,
}

impl IW {
    pub const ALL: [IW; 9] = [IW::I8, IW::I16, IW::I32, IW::I128, IW::U8, IW::U16, IW::U32, IW::U64, IW::U128];
    pub fn bits(self) -> u32 {
        match self {
            IW::I8 | IW::U8 => 8,
            IW::I16 | IW::U16 => 16,
            IW::I32 | IW::U32 => 32,
            IW::U64 => 64,
            IW::I128 | IW::U128 => 128,
        }
    }
    pub fn signed(self) -> bool {
        matches!(self, IW::I8 | IW::I16 | IW::I32 | IW::I128)
    }
    /// The bits a value of this type keeps.
    pub fn mask(self) -> u128 {
        u128::MAX >> (128 - self.bits())
    }
    /// The type of `bits` bits and that signedness (`None`: `Int64`, or no such type).
    pub fn of(bits: u32, signed: bool) -> Option<IW> {
        IW::ALL.into_iter().find(|w| w.bits() == bits && w.signed() == signed)
    }
    pub fn name(self) -> &'static str {
        match self {
            IW::I8 => "Int8",
            IW::I16 => "Int16",
            IW::I32 => "Int32",
            IW::I128 => "Int128",
            IW::U8 => "UInt8",
            IW::U16 => "UInt16",
            IW::U32 => "UInt32",
            IW::U64 => "UInt64",
            IW::U128 => "UInt128",
        }
    }
    pub fn of_name(s: &str) -> Option<IW> {
        if s == "UInt" {
            return Some(IW::U64);
        }
        IW::ALL.into_iter().find(|w| w.name() == s)
    }
}

/// A 128-bit pattern held as two words, so that `Value` stays 24 bytes (`u128` is 16-byte aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Bits(u64, u64);

impl Bits {
    pub fn new(x: u128) -> Bits {
        Bits(x as u64, (x >> 64) as u64)
    }
    pub fn get(self) -> u128 {
        ((self.1 as u128) << 64) | self.0 as u128
    }
}

const _: () = assert!(std::mem::size_of::<Value>() == 24);

#[derive(Clone)]
pub enum Value {
    /// Unassigned local or global (reading it is an `UndefVarError`).
    Undef,
    Nothing,
    Missing,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// `Int8` ... `Int128`, `UInt8` ... `UInt128`: the value's bits, cut to its width (`ints::fix`).
    Fix(Bits, IW),
    /// `BigInt` (`ints.rs`)
    BigInt(Rc<num_bigint::BigInt>),
    /// `BigFloat` (`bigfloat.rs`)
    BigFloat(Rc<crate::bigfloat::BF>),
    Char(char),
    Str(Rc<str>),
    Sym(Sym),
    Arr(Rc<Array>),
    Tuple(Rc<Vec<Value>>),
    NamedTuple(Rc<(Vec<Sym>, Vec<Value>)>),
    Range(Rc<Range>),
    Pair(Rc<(Value, Value)>),
    /// `Dict` or `Set` (`dict.rs`): a value, as arrays are.
    Dict(Rc<crate::dict::Dict>),
    /// `Ptr{T}`, `Cstring` (`ffi.rs`)
    Ptr(Rc<crate::ffi::PtrVal>),
    /// `Ref(x)`: a shared cell.
    /// (Laid out as a mutable struct of definition [`REF_DEF`], so that compiled code takes it as one.)
    Cell(Rc<RefCell<StructVal>>),
    Struct(Rc<StructVal>),
    /// `mutable struct`: shared, reference semantics (opt-in).
    MStruct(Rc<RefCell<StructVal>>),
    Func(u32),
    Closure(Rc<Closure>),
    Type(Rc<Type>),
    /// An object owned by another runtime (Julia, R, a host program): see `foreign.rs`.
    Foreign(Rc<crate::foreign::Foreign>),
    /// `Val(x)`: a value carried in its type (`Val{3}()`), for dispatch and compile-time constants.
    Val(Rc<ValP>),
    /// A fixed-size array (`SVector`, `SMatrix`, StaticArrays' names): its size is part of its
    /// type and it cannot be written into. Builtins see it as an `Arr` (`Interp::call_builtin_static`).
    SArr(Rc<Array>),
    /// An array on the GPU (`gpu.rs`): its data is an `ArrData::Gpu`, and only its is.
    Gpu(Rc<Array>),
}

thread_local! {
    static SHAPE_EPOCH: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    /// Not 0: a new shape epoch began since the outermost native call did (`tier::kinds_hold`).
    static KINDS_CHANGED: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

/// Where this thread's `KINDS_CHANGED` is: compiled code reads it.
pub fn kinds_changed_at() -> *mut u64 {
    KINDS_CHANGED.with(|k| k.as_ptr())
}

/// Changes whenever a write into a struct (or into what it holds) may have changed its type or
/// kind: caches of either, keyed by object, hold only while it stays the same.
pub fn shape_epoch() -> u64 {
    SHAPE_EPOCH.with(|e| e.get())
}

/// A cheap summary of value `v`: two values with one shape give their container one type and one
/// kind. (Scalars and arrays by what they are; symbols and functions by which they are; other
/// objects by their address, which changes when they are replaced, not when written into.)
pub fn shape(v: &Value) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = FastHasher::default();
    std::mem::discriminant(v).hash(&mut h);
    match v {
        Value::Undef | Value::Nothing | Value::Missing | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Char(_) | Value::Str(_) | Value::BigInt(_) | Value::BigFloat(_) => {}
        Value::Fix(_, w) => w.hash(&mut h),
        Value::Sym(s) => s.hash(&mut h),
        Value::Func(f) => f.hash(&mut h),
        Value::Arr(a) => {
            std::mem::discriminant(&a.data).hash(&mut h);
            a.dims.len().hash(&mut h);
        }
        Value::SArr(a) => {
            std::mem::discriminant(&a.data).hash(&mut h);
            a.dims.hash(&mut h);
        }
        Value::Gpu(a) => a.dims.len().hash(&mut h),
        Value::Range(r) => std::mem::discriminant(&**r).hash(&mut h),
        Value::Tuple(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::NamedTuple(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::Pair(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::Dict(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::Cell(x) => (Rc::as_ptr(x) as *const u8 as usize).hash(&mut h),
        Value::Struct(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::MStruct(x) => (Rc::as_ptr(x) as *const u8 as usize).hash(&mut h),
        Value::Closure(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::Type(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::Foreign(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::Ptr(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
        Value::Val(x) => (Rc::as_ptr(x) as usize).hash(&mut h),
    }
    h.finish()
}

/// A write put `after` where a value of shape `before` was (see [`shape_epoch`]).
pub fn note_write(before: u64, after: &Value) {
    if shape(after) != before {
        SHAPE_EPOCH.with(|e| e.set(e.get() + 1));
        KINDS_CHANGED.with(|k| k.set(1));
    }
}

/// A fast hasher for the runtime's own small keys (addresses, codes, symbols): not for keys
/// a program chooses.
#[derive(Default, Clone, Copy)]
pub struct FastHasher(u64);

impl std::hash::Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(w));
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64);
    }
    fn write_u16(&mut self, x: u16) {
        self.write_u64(x as u64);
    }
    fn write_u8(&mut self, x: u8) {
        self.write_u64(x as u64);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64);
    }
    fn finish(&self) -> u64 {
        self.0
    }
}

pub type FastMap<K, V> = std::collections::HashMap<K, V, std::hash::BuildHasherDefault<FastHasher>>;

enum WeakObj {
    S(std::rc::Weak<StructVal>),
    M(std::rc::Weak<RefCell<StructVal>>),
    N(std::rc::Weak<(Vec<Sym>, Vec<Value>)>),
}

/// Something worked out from a struct or named tuple (its kind, its type), kept per object while
/// [`shape_epoch`] stays the same. (An entry holds the object weakly: its address is not reused
/// while the entry is there.)
pub struct ObjCache<T> {
    epoch: u64,
    map: FastMap<usize, (WeakObj, T)>,
}

impl<T: Clone> Default for ObjCache<T> {
    fn default() -> Self {
        ObjCache { epoch: 0, map: FastMap::default() }
    }
}

impl<T: Clone> ObjCache<T> {
    fn sync(&mut self) {
        let e = shape_epoch();
        if e != self.epoch || self.map.len() >= 4096 {
            self.map.clear();
            self.epoch = e;
        }
    }
    pub fn get(&mut self, v: &Value) -> Option<T> {
        self.sync();
        let a = match v {
            Value::Struct(s) => Rc::as_ptr(s) as usize,
            Value::MStruct(m) | Value::Cell(m) => Rc::as_ptr(m) as *const u8 as usize,
            Value::NamedTuple(t) => Rc::as_ptr(t) as usize,
            _ => return None,
        };
        self.map.get(&a).map(|(_, t)| t.clone())
    }
    pub fn put(&mut self, v: &Value, t: T) {
        self.sync();
        let (a, w) = match v {
            Value::Struct(s) => (Rc::as_ptr(s) as usize, WeakObj::S(Rc::downgrade(s))),
            Value::MStruct(m) | Value::Cell(m) => (Rc::as_ptr(m) as *const u8 as usize, WeakObj::M(Rc::downgrade(m))),
            Value::NamedTuple(t) => (Rc::as_ptr(t) as usize, WeakObj::N(Rc::downgrade(t))),
            _ => return,
        };
        self.map.insert(a, (w, t));
    }
}

/// The type of fixed-size array `a`.
pub fn sarr_type(a: &Array) -> Type {
    Type::SArr(Some(a.dims.len() as u8), Some(a.dims.clone()), Some(Box::new(a.eltype())))
}

/// A value that can be a type parameter (`Val{3}`, `Val{:a}`, `Val{Int64}`, `Val{(1, 2)}`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ValP {
    Nothing,
    Bool(bool),
    Int(i64),
    /// (by its bits, as `===` compares)
    Float(u64),
    Char(char),
    Sym(Sym),
    Type(Box<Type>),
    Tuple(Vec<ValP>),
}

impl ValP {
    /// `x` as a type parameter (`None`: Julia would raise a `TypeError`).
    pub fn of(v: &Value) -> Option<ValP> {
        Some(match v {
            Value::Nothing => ValP::Nothing,
            Value::Bool(b) => ValP::Bool(*b),
            Value::Int(i) => ValP::Int(*i),
            Value::Float(x) => ValP::Float(x.to_bits()),
            Value::Char(c) => ValP::Char(*c),
            Value::Sym(s) => ValP::Sym(s.clone()),
            Value::Type(t) => ValP::Type(Box::new((**t).clone())),
            Value::Tuple(t) => ValP::Tuple(t.iter().map(ValP::of).collect::<Option<_>>()?),
            _ => return None,
        })
    }

    pub fn value(&self) -> Value {
        match self {
            ValP::Nothing => Value::Nothing,
            ValP::Bool(b) => Value::Bool(*b),
            ValP::Int(i) => Value::Int(*i),
            ValP::Float(x) => Value::Float(f64::from_bits(*x)),
            ValP::Char(c) => Value::Char(*c),
            ValP::Sym(s) => Value::Sym(s.clone()),
            ValP::Type(t) => Value::Type(Rc::new((**t).clone())),
            ValP::Tuple(t) => Value::tuple(t.iter().map(ValP::value).collect()),
        }
    }
}

#[derive(Clone)]
pub struct StructVal {
    pub def: u32,
    pub fields: Vec<Value>,
}

pub struct Closure {
    pub lambda: Rc<crate::lower::Lambda>,
    pub captures: Vec<Value>,
    /// Cached `kind_id` (0: not computed).
    kind: std::cell::Cell<u32>,
}

impl Closure {
    pub fn new(lambda: Rc<crate::lower::Lambda>, captures: Vec<Value>) -> Closure {
        Closure { lambda, captures, kind: std::cell::Cell::new(0) }
    }

    /// Identifies the code and the kinds of the captured values: 1 if compiled code cannot hold
    /// some captured value, else the closure kind's number + 2. Kept, except when a mutable struct
    /// is captured: a write to one of its fields can change its kind.
    pub fn kind_id(&self) -> u32 {
        if self.kind.get() != 0 {
            return self.kind.get();
        }
        let ks: Option<Vec<_>> = self.captures.iter().map(crate::tier::Kind::of).collect();
        let keep = match &ks {
            Some(ks) => !ks.iter().any(|k| k.holds_mref()),
            None => !self.captures.iter().any(|v| matches!(v, Value::MStruct(_) | Value::Struct(_) | Value::Tuple(_) | Value::NamedTuple(_) | Value::Closure(_))),
        };
        let id = match ks.map(|ks| crate::tier::closure_kind(&self.lambda, &ks)) {
            Some(crate::tier::Kind::Closure(id)) => id + 2,
            _ => 1,
        };
        if keep {
            self.kind.set(id);
        }
        id
    }

    pub fn kind(&self) -> Option<crate::tier::Kind> {
        match self.kind_id() {
            1 => None,
            id => Some(crate::tier::Kind::Closure(id - 2)),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Range {
    /// start:step:stop (UnitRange when step == 1); `stop` is normalised to the last element.
    Int { start: i64, step: i64, stop: i64 },
    /// StepRangeLen of Float64
    Float { start: f64, step: f64, len: u64 },
}

impl Range {
    pub fn int(start: i64, step: i64, stop: i64) -> Range {
        // normalise stop to the last element actually reached
        let stop = if step == 0 {
            stop
        } else if (step > 0 && stop < start) || (step < 0 && stop > start) {
            start - step
        } else {
            start + (stop - start) / step * step
        };
        Range::Int { start, step, stop }
    }
    pub fn float(start: f64, step: f64, stop: f64) -> Range {
        let n = ((stop - start) / step + 1e-10).floor();
        let len = if n < 0.0 { 0 } else { n as u64 + 1 };
        Range::Float { start, step, len }
    }
    /// How many elements there are, as a size in memory (`count`, or the largest `usize`).
    pub fn len(&self) -> usize {
        crate::host::uz(self.count())
    }
    pub fn count(&self) -> i64 {
        match *self {
            Range::Int { start, step, stop } => {
                if step == 0 {
                    0
                } else {
                    let n = (stop - start) / step + 1;
                    n.max(0)
                }
            }
            Range::Float { len, .. } => len as i64,
        }
    }
    pub fn get(&self, i: usize) -> Value {
        self.at(i as i64)
    }
    /// The element at `i`, counted from 0.
    pub fn at(&self, i: i64) -> Value {
        match *self {
            Range::Int { start, step, .. } => Value::Int(start + step * i),
            Range::Float { start, step, .. } => Value::Float(start + step * i as f64),
        }
    }
}

// ------------------------------------------------------------------------------------------ arrays

#[derive(Clone, Debug)]
pub enum ArrData {
    F64(Vec<f64>),
    I64(Vec<i64>),
    Bool(Vec<bool>),
    Any(AnyVec),
    /// Only in a `Value::Gpu`, never in a `Value::Arr`.
    Gpu(crate::gpu::GpuBuf),
}

/// Elements of any type. `t`: the declared element type (`String[]`, `Vector{Shape}(undef, n)`);
/// without one it is inferred from the elements.
#[derive(Clone, Debug, Default)]
pub struct AnyVec {
    pub v: Vec<Value>,
    pub t: Option<Rc<Type>>,
}

impl AnyVec {
    pub fn typed(v: Vec<Value>, t: &Type) -> AnyVec {
        AnyVec { v, t: Some(Rc::new(t.clone())) }
    }
    /// The same element type, other elements.
    pub fn with(&self, v: Vec<Value>) -> AnyVec {
        AnyVec { v, t: self.t.clone() }
    }
}

impl From<Vec<Value>> for AnyVec {
    fn from(v: Vec<Value>) -> AnyVec {
        AnyVec { v, t: None }
    }
}

impl std::ops::Deref for AnyVec {
    type Target = Vec<Value>;
    fn deref(&self) -> &Vec<Value> {
        &self.v
    }
}

impl std::ops::DerefMut for AnyVec {
    fn deref_mut(&mut self) -> &mut Vec<Value> {
        &mut self.v
    }
}

impl<'a> IntoIterator for &'a AnyVec {
    type Item = &'a Value;
    type IntoIter = std::slice::Iter<'a, Value>;
    fn into_iter(self) -> Self::IntoIter {
        self.v.iter()
    }
}

#[derive(Clone)]
pub struct Array {
    pub dims: Vec<usize>,
    pub data: ArrData,
}

impl std::fmt::Debug for Value {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&repr_plain(self))
    }
}

impl Array {
    pub fn len(&self) -> usize {
        match &self.data {
            ArrData::F64(v) => v.len(),
            ArrData::I64(v) => v.len(),
            ArrData::Bool(v) => v.len(),
            ArrData::Any(v) => v.len(),
            ArrData::Gpu(_) => self.dims.iter().product(),
        }
    }
    pub fn get(&self, i: usize) -> Value {
        match &self.data {
            ArrData::F64(v) => Value::Float(v[i]),
            ArrData::I64(v) => Value::Int(v[i]),
            ArrData::Bool(v) => Value::Bool(v[i]),
            ArrData::Any(v) => v[i].clone(),
            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
        }
    }
    pub fn vec_f64(v: Vec<f64>) -> Array {
        Array { dims: vec![v.len()], data: ArrData::F64(v) }
    }
    pub fn vec_i64(v: Vec<i64>) -> Array {
        Array { dims: vec![v.len()], data: ArrData::I64(v) }
    }
    pub fn vec_any(v: Vec<Value>) -> Array {
        Array { dims: vec![v.len()], data: ArrData::Any(v.into()) }
    }
    /// Build a vector from values, choosing the tightest storage (like Julia's `[a, b, c]`).
    pub fn from_values(vals: Vec<Value>, dims: Vec<usize>) -> Array {
        let data = if !vals.is_empty() && vals.iter().all(|v| matches!(v, Value::Int(_))) {
            ArrData::I64(vals.iter().map(|v| if let Value::Int(i) = v { *i } else { 0 }).collect())
        } else if !vals.is_empty() && vals.iter().all(|v| matches!(v, Value::Int(_) | Value::Float(_))) {
            ArrData::F64(vals.iter().map(|v| v.as_f64().unwrap()).collect())
        } else if !vals.is_empty() && vals.iter().all(|v| matches!(v, Value::Bool(_))) {
            ArrData::Bool(vals.iter().map(|v| matches!(v, Value::Bool(true))).collect())
        } else {
            // numbers with a `UInt` or `BigInt` among them: promoted, as Julia does
            if let Some(t) = crate::ints::promote_all(&vals) {
                let v: Vec<Value> = vals.iter().map(|x| crate::ints::promote_to(x, &t)).collect();
                return Array::from_values_typed(v, dims, &t);
            }
            ArrData::Any(vals.into())
        };
        Array { dims, data }
    }
    /// The values a comprehension produced. Unlike a literal (`[1, 2.5]` is a `Vector{Float64}`),
    /// Julia widens the element type instead of converting: `Int64` and `Float64` values make a
    /// `Vector{Real}` holding both.
    pub fn from_collected(vals: Vec<Value>, dims: Vec<usize>) -> Array {
        let (mut ints, mut floats) = (false, false);
        for v in &vals {
            match v {
                Value::Int(_) => ints = true,
                Value::Float(_) => floats = true,
                _ => return Array::from_values(vals, dims),
            }
        }
        if ints && floats {
            return Array { dims, data: ArrData::Any(AnyVec::typed(vals, &Type::Real)) };
        }
        Array::from_values(vals, dims)
    }
    fn from_values_typed(vals: Vec<Value>, dims: Vec<usize>, t: &Type) -> Array {
        let data = match t {
            Type::Int64 => ArrData::I64(vals.iter().map(|v| v.as_i64().unwrap_or(0)).collect()),
            Type::Float64 => ArrData::F64(vals.iter().map(|v| v.as_f64().unwrap_or(f64::NAN)).collect()),
            _ => ArrData::Any(AnyVec::typed(vals, t)),
        };
        Array { dims, data }
    }
    pub fn eltype(&self) -> Type {
        match &self.data {
            ArrData::F64(_) => Type::Float64,
            ArrData::I64(_) => Type::Int64,
            ArrData::Bool(_) => Type::Bool,
            ArrData::Any(v) => {
                if let Some(t) = &v.t {
                    return (**t).clone();
                }
                // Julia would have inferred the element type of a literal
                let mut t: Option<Type> = None;
                for x in v {
                    let tx = type_of_simple(x);
                    match &t {
                        None => t = Some(tx),
                        Some(t0) if *t0 == tx => {}
                        Some(t0) => {
                            let j = typejoin(t0, &tx);
                            if j == Type::Any {
                                return j;
                            }
                            t = Some(j);
                        }
                    }
                }
                t.unwrap_or(Type::Any)
            }
            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
        }
    }
    pub fn to_values(&self) -> Vec<Value> {
        (0..self.len()).map(|i| self.get(i)).collect()
    }
}

impl Value {
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::Float(x) => Some(x),
            Value::Int(i) => Some(i as f64),
            Value::Fix(..) => crate::ints::to_f64(self),
            Value::Bool(b) => Some(b as i64 as f64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::Int(i) => Some(i),
            Value::Bool(b) => Some(b as i64),
            Value::Float(x) if x.fract() == 0.0 && x.abs() < 9.2e18 => Some(x as i64),
            _ => None,
        }
    }
    pub fn str(s: &str) -> Value {
        Value::Str(Rc::from(s))
    }
    pub fn arr(a: Array) -> Value {
        Value::Arr(Rc::new(a))
    }
    pub fn tuple(v: Vec<Value>) -> Value {
        Value::Tuple(Rc::new(v))
    }
    pub fn truthy(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

// ------------------------------------------------------------------------------------------- types

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    Any,
    Nothing,
    Missing,
    /// `Pair`, `Dict`, `Set`, `Ref` with their parameters (none, or `None`: unconstrained)
    Param(Gen, Vec<Option<Type>>),
    Bool,
    Int64,
    Float64,
    /// `Int8` ... `Int128`, `UInt8` ... `UInt128`
    Fix(IW),
    BigInt,
    BigFloat,
    /// the abstract `Signed` and `Unsigned` (subtypes of `Integer`)
    Signed,
    Unsigned,
    Char,
    String,
    Symbol,
    Number,
    Real,
    Integer,
    AbstractFloat,
    AbstractString,
    /// `Array{T,N}`; `None` = unconstrained (AbstractArray / Vector without eltype ...)
    Array(Option<Box<Type>>, Option<u8>),
    Tuple(Option<Vec<Type>>),
    NamedTuple,
    Range,
    Function,
    DataType,
    /// `Type{T}`: the type `T` itself (`f(::Type{Int})`)
    TypeOf(Box<Type>),
    /// `Type{<:T}`
    TypeSub(Box<Type>),
    /// `typeof(f)` of a function
    FnOf(u32),
    Struct(u32),
    /// A parametric struct with its parameters (`P{Int64}`; `None`: unconstrained), which a value's
    /// fields determine (see [`struct_type`]).
    StructP(u32, Vec<Option<Type>>),
    Abstract(u32),
    /// `Value::Foreign` (any runtime, any type there)
    Foreign,
    /// `Union{A, B, ...}`, for `isa`, `<:`, dispatch and element types: no member a subtype of
    /// another, in Julia's printing order (built by `TypeRegistry::union`); empty = `Union{}`.
    Union(Vec<Type>),
    /// `Val{x}` (`None`: `Val`, any parameter)
    Val(Option<ValP>),
    /// A fixed-size array type: dimensions (`None`: `StaticArray`), size, element type; `None`:
    /// unconstrained (`SVector`, `SVector{3}`, `SVector{3, Float64}`, `SMatrix{2, 2, Float64, 4}`).
    /// A subtype of `AbstractArray{T, N}` only without its element type: Tuar's `Vector{T}` is
    /// also Julia's `AbstractVector{T}`, which an `SVector` is not a `Vector`.
    SArr(Option<u8>, Option<Vec<usize>>, Option<Box<Type>>),
    /// `GPUArray` (`None`), `GPUVector`, `GPUMatrix`: a subtype of `AbstractArray`, as `SArr` is.
    Gpu(Option<u8>),
}

/// The built-in generic types of `dict.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Gen {
    Pair,
    Dict,
    Set,
    Ref,
    /// (`ffi.rs`)
    Ptr,
    /// (`ffi.rs`; no parameters)
    Cstring,
}

impl Gen {
    pub fn name(self) -> &'static str {
        match self {
            Gen::Pair => "Pair",
            Gen::Dict => "Dict",
            Gen::Set => "Set",
            Gen::Ref => "Base.RefValue",
            Gen::Ptr => "Ptr",
            Gen::Cstring => "Cstring",
        }
    }
}

thread_local! {
    /// Supertypes of the structs and abstract types of this thread's interpreter (for `typejoin`,
    /// which has no registry at hand).
    static SUPERS: RefCell<(Vec<Option<u32>>, Vec<Option<u32>>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

pub fn set_supertype(is_struct: bool, id: u32, sup: Option<u32>) {
    SUPERS.with(|s| {
        let mut s = s.borrow_mut();
        let v = if is_struct { &mut s.0 } else { &mut s.1 };
        if v.len() <= id as usize {
            v.resize(id as usize + 1, None);
        }
        v[id as usize] = sup;
    })
}

/// Where a struct's type parameter shows in its fields: the field, and how (its type, or its element,
/// key or value type).
pub type ParamSource = Option<(usize, ParamOf)>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamOf {
    Type,
    Elt,
    Key,
    Val,
    /// A field of another parametric struct (`S::SparseMatrixCSC{T, Int}`): its parameter of this number.
    Nth(usize),
}

thread_local! {
    /// Parameter sources by struct (empty: not parametric).
    static PARAMS: RefCell<Vec<Rc<Vec<ParamSource>>>> = const { RefCell::new(Vec::new()) };
}

pub fn set_struct_params(def: u32, ps: Vec<ParamSource>) {
    PARAMS.with(|p| {
        let mut p = p.borrow_mut();
        let n = p.len().max(def as usize + 1);
        p.resize(n, Rc::new(Vec::new()));
        p[def as usize] = Rc::new(ps);
    })
}

pub fn struct_params(def: u32) -> Option<Rc<Vec<ParamSource>>> {
    PARAMS.with(|p| p.borrow().get(def as usize).filter(|v| !v.is_empty()).cloned())
}

thread_local! {
    /// For each struct: (parameter, field it types, how), for converting constructors.
    static CONVS: RefCell<Vec<Rc<Vec<(usize, usize, ParamOf)>>>> = const { RefCell::new(Vec::new()) };
}

pub fn set_struct_conversions(def: u32, cs: Vec<(usize, usize, ParamOf)>) {
    CONVS.with(|p| {
        let mut p = p.borrow_mut();
        let n = p.len().max(def as usize + 1);
        p.resize(n, Rc::new(Vec::new()));
        p[def as usize] = Rc::new(cs);
    })
}

pub fn struct_conversions(def: u32) -> Rc<Vec<(usize, usize, ParamOf)>> {
    CONVS.with(|p| p.borrow().get(def as usize).cloned().unwrap_or_default())
}

/// The struct definition of a `Ref`: its value ([`REF_FIELD`]) and its element type.
pub const REF_DEF: u32 = 0;
/// Definitions like it, one for each type of `Ref` in one derivative (`tier::ref_ad_def`).
pub const REF_DEFS: u32 = 32;
/// The name of the field with a `Ref`'s value.
pub const REF_FIELD: &str = "#ref";

pub fn new_cell(t: Type, v: Value) -> Value {
    Value::Cell(Rc::new(RefCell::new(StructVal { def: REF_DEF, fields: vec![v, Value::Type(Rc::new(t))] })))
}

pub fn cell_get(c: &RefCell<StructVal>) -> Value {
    c.borrow().fields[0].clone()
}

pub fn cell_type(c: &RefCell<StructVal>) -> Type {
    match &c.borrow().fields[1] {
        Value::Type(t) => (**t).clone(),
        _ => Type::Any,
    }
}

/// `c[] = v`, `v` already of its type.
pub fn cell_put(c: &RefCell<StructVal>, v: Value) {
    let old = {
        let mut b = c.borrow_mut();
        note_write(shape(&b.fields[0]), &v);
        std::mem::replace(&mut b.fields[0], v)
    };
    drop(old);
}

/// Define the structs of `REF_DEF` (the first definitions).
pub fn define_refs(types: &mut TypeRegistry) {
    assert!(types.structs.is_empty());
    for _ in 0..REF_DEFS {
        types.structs.push(StructDef { name: Rc::from("Ref"), fields: vec![Rc::from(REF_FIELD), Rc::from("#type")], types: vec![Type::Any, Type::Any], mutable: true, supertype: None, ctor: 0, newf: 0 });
    }
}

/// The type of a struct with these fields (`P{Int64}` for `P(1)`).
pub fn struct_type(def: u32, fields: &[Value]) -> Type {
    let Some(ps) = struct_params(def) else { return Type::Struct(def) };
    let out: Vec<Option<Type>> = ps
        .iter()
        .map(|p| {
            let (i, how) = (*p)?;
            let v = fields.get(i)?;
            match (how, type_of_simple(v)) {
                (ParamOf::Type, t) => Some(t),
                (ParamOf::Elt, Type::Array(Some(e), _)) => Some(*e),
                (ParamOf::Elt | ParamOf::Key, Type::Param(_, ps)) => ps.first().cloned().flatten(),
                (ParamOf::Val, Type::Param(_, ps)) => ps.get(1).cloned().flatten(),
                (ParamOf::Nth(n), Type::StructP(_, ps)) => ps.get(n).cloned().flatten(),
                _ => None,
            }
        })
        .collect();
    if out.iter().all(|t| t.is_none()) { Type::Struct(def) } else { Type::StructP(def, out) }
}

/// The abstract types above `t`, nearest first (user-defined types).
fn abstract_chain(t: &Type) -> Vec<u32> {
    SUPERS.with(|s| {
        let s = s.borrow();
        let mut out = Vec::new();
        let mut next = match t {
            Type::Struct(i) | Type::StructP(i, _) => s.0.get(*i as usize).copied().flatten(),
            Type::Abstract(i) => Some(*i),
            _ => None,
        };
        while let Some(a) = next {
            out.push(a);
            next = s.1.get(a as usize).copied().flatten();
        }
        out
    })
}

/// Julia's `promote_typejoin`: the element type of a literal holding both types.
pub fn typejoin(a: &Type, b: &Type) -> Type {
    if a == b {
        return a.clone();
    }
    let single = |t: &Type| matches!(t, Type::Nothing | Type::Missing);
    // `nothing` and `missing` join as unions
    let parts = |t: &Type| -> (Vec<Type>, Vec<Type>) {
        match t {
            Type::Union(ts) => ts.iter().cloned().partition(|t| matches!(t, Type::Nothing | Type::Missing)),
            t if matches!(t, Type::Nothing | Type::Missing) => (vec![t.clone()], vec![]),
            t => (vec![], vec![t.clone()]),
        }
    };
    if single(a) || single(b) || matches!(a, Type::Union(_)) || matches!(b, Type::Union(_)) {
        let ((mut s, o1), (s2, o2)) = (parts(a), parts(b));
        s.extend(s2);
        s.sort_by_key(|t| matches!(t, Type::Nothing) as u8);
        s.dedup();
        let other = match (&o1[..], &o2[..]) {
            ([], []) => None,
            ([x], []) | ([], [x]) => Some(x.clone()),
            ([x], [y]) => Some(typejoin(x, y)),
            _ => Some(Type::Any),
        };
        return match other {
            Some(Type::Any) => Type::Any,
            Some(t) => {
                s.push(t);
                Type::Union(s)
            }
            None if s.len() == 1 => s.pop().unwrap(),
            None => Type::Union(s),
        };
    }
    let reg = TypeRegistry::default();
    match (a, b) {
        (Type::Struct(i) | Type::StructP(i, _), Type::Struct(j) | Type::StructP(j, _)) if i == j => Type::Struct(*i),
        (Type::Struct(_) | Type::StructP(..) | Type::Abstract(_), Type::Struct(_) | Type::StructP(..) | Type::Abstract(_)) => {
            let (x, y) = (abstract_chain(a), abstract_chain(b));
            match x.iter().find(|t| y.contains(t)) {
                Some(t) => Type::Abstract(*t),
                None => Type::Any,
            }
        }
        (Type::Tuple(Some(x)), Type::Tuple(Some(y))) if x.len() == y.len() => Type::Tuple(Some(x.iter().zip(y).map(|(p, q)| typejoin(p, q)).collect())),
        (Type::Param(g, x), Type::Param(h, y)) if g == h => {
            let ps: Vec<Option<Type>> = x.iter().zip(y).map(|(p, q)| if p == q { p.clone() } else { None }).collect();
            Type::Param(*g, if ps.iter().all(|p| p.is_none()) { vec![] } else { ps })
        }
        (Type::Array(_, n), Type::Array(_, m)) if n == m => Type::Any,
        (Type::Val(_), Type::Val(_)) => Type::Val(None),
        _ => [Type::Integer, Type::Real, Type::Number].into_iter().find(|t| reg.subtype(a, t) && reg.subtype(b, t)).unwrap_or(Type::Any),
    }
}

/// Types whose arrays Julia prints without an element type.
fn typeinfo_implicit(t: &Type) -> bool {
    match t {
        Type::Float64 | Type::Int64 | Type::Char | Type::String | Type::Symbol | Type::Nothing | Type::Missing => true,
        Type::Array(Some(e), Some(_)) => typeinfo_implicit(e),
        Type::Tuple(Some(ts)) => ts.iter().all(typeinfo_implicit),
        Type::Param(Gen::Pair | Gen::Dict, ps) => ps.len() == 2 && ps.iter().all(|p| p.as_ref().is_some_and(typeinfo_implicit)),
        _ => false,
    }
}

pub fn type_of_simple(v: &Value) -> Type {
    match v {
        Value::Nothing | Value::Undef => Type::Nothing,
        Value::Missing => Type::Missing,
        Value::Pair(p) => Type::Param(Gen::Pair, vec![Some(type_of_simple(&p.0)), Some(type_of_simple(&p.1))]),
        Value::Dict(d) => d.ty(),
        Value::Cell(c) => Type::Param(Gen::Ref, vec![Some(cell_type(c))]),
        Value::Ptr(p) => p.t.clone(),
        Value::Bool(_) => Type::Bool,
        Value::Int(_) => Type::Int64,
        Value::Float(_) => Type::Float64,
        Value::Fix(_, w) => Type::Fix(*w),
        Value::BigInt(_) => Type::BigInt,
        Value::BigFloat(_) => Type::BigFloat,
        Value::Char(_) => Type::Char,
        Value::Str(_) => Type::String,
        Value::Sym(_) => Type::Symbol,
        Value::Arr(a) => Type::Array(Some(Box::new(a.eltype())), Some(a.dims.len() as u8)),
        Value::Tuple(t) => Type::Tuple(Some(t.iter().map(type_of_simple).collect())),
        Value::NamedTuple(_) => Type::NamedTuple,
        Value::Range(_) => Type::Range,
        Value::Struct(s) => struct_type(s.def, &s.fields),
        Value::MStruct(s) => {
            let s = s.borrow();
            struct_type(s.def, &s.fields)
        }
        Value::Func(_) | Value::Closure(_) => Type::Function,
        Value::Type(_) => Type::DataType,
        Value::Foreign(_) => Type::Foreign,
        Value::Val(p) => Type::Val(Some((**p).clone())),
        Value::SArr(a) => sarr_type(a),
        Value::Gpu(a) => Type::Gpu(Some(a.dims.len() as u8)),
    }
}

/// Struct and abstract-type registry needed for printing and subtyping.
#[derive(Default)]
pub struct TypeRegistry {
    pub structs: Vec<StructDef>,
    pub abstracts: Vec<AbstractDef>,
    /// What to show for particular objects (by address), instead of the default form: structs with
    /// a `show` method, functions. Set by `builtins::show_string` while it shows a value.
    pub custom: RefCell<std::collections::HashMap<usize, String>>,
    /// Built-in abstract supertypes of user types (`struct S <: AbstractString`,
    /// `abstract type A <: Real`), by (is a struct, id).
    pub builtin_super: std::collections::HashMap<(bool, u32), Type>,
    /// Structs declared `S{..., T, ...} <: AbstractArray{T}`: which parameter is the element type.
    pub super_elt: std::collections::HashMap<u32, usize>,
    /// The function `:`, whose type is called `Colon`.
    pub colon: Option<u32>,
}

/// The identity of an object in `TypeRegistry::custom`.
pub fn object_key(v: &Value) -> Option<usize> {
    Some(match v {
        Value::Struct(s) => Rc::as_ptr(s) as usize,
        Value::MStruct(s) => Rc::as_ptr(s) as *const u8 as usize,
        // (small numbers are no addresses)
        Value::Func(f) => *f as usize + 1,
        _ => return None,
    })
}

pub struct StructDef {
    pub name: Sym,
    pub fields: Vec<Sym>,
    pub types: Vec<Type>,
    pub mutable: bool,
    pub supertype: Option<u32>,
    /// generic function holding the constructors
    pub ctor: u32,
    /// the fieldwise constructor (`new`)
    pub newf: u32,
}

pub struct AbstractDef {
    pub name: Sym,
    pub supertype: Option<u32>,
    /// methods for calling the type (`IteratorSize(x) = ...`), created by the first one
    pub ctor: Option<u32>,
}

impl TypeRegistry {
    pub fn type_name(&self, t: &Type) -> String {
        match t {
            Type::Any => "Any".into(),
            Type::Nothing => "Nothing".into(),
            Type::Missing => "Missing".into(),
            Type::Param(g, ps) => {
                let mut ps = &ps[..];
                while let [rest @ .., None] = ps {
                    ps = rest;
                }
                if ps.is_empty() {
                    return if *g == Gen::Ref { "Ref".into() } else { g.name().into() };
                }
                let names: Vec<String> = ps.iter().map(|p| p.as_ref().map_or("<:Any".into(), |t| self.type_name(t))).collect();
                format!("{}{{{}}}", g.name(), names.join(", "))
            }
            Type::Bool => "Bool".into(),
            Type::Int64 => "Int64".into(),
            Type::Fix(w) => w.name().into(),
            Type::BigInt => "BigInt".into(),
            Type::BigFloat => "BigFloat".into(),
            Type::Signed => "Signed".into(),
            Type::Unsigned => "Unsigned".into(),
            Type::Float64 => "Float64".into(),
            Type::Char => "Char".into(),
            Type::String => "String".into(),
            Type::Symbol => "Symbol".into(),
            Type::Number => "Number".into(),
            Type::Real => "Real".into(),
            Type::Integer => "Integer".into(),
            Type::AbstractFloat => "AbstractFloat".into(),
            Type::AbstractString => "AbstractString".into(),
            Type::Array(None, None) => "AbstractArray".into(),
            Type::Array(None, Some(1)) => "AbstractVector".into(),
            Type::Array(None, Some(2)) => "AbstractMatrix".into(),
            Type::Array(None, Some(n)) => format!("AbstractArray{{T, {n}}} where T"),
            Type::Array(Some(e), Some(1)) => format!("Vector{{{}}}", self.type_name(e)),
            Type::Array(Some(e), Some(2)) => format!("Matrix{{{}}}", self.type_name(e)),
            Type::Array(Some(e), Some(n)) => format!("Array{{{}, {n}}}", self.type_name(e)),
            Type::Array(Some(e), None) => format!("Array{{{}}}", self.type_name(e)),
            Type::Tuple(None) => "Tuple".into(),
            Type::Tuple(Some(ts)) => {
                format!("Tuple{{{}}}", ts.iter().map(|t| self.type_name(t)).collect::<Vec<_>>().join(", "))
            }
            Type::NamedTuple => "NamedTuple".into(),
            Type::Range => "AbstractRange".into(),
            Type::Function => "Function".into(),
            Type::DataType => "DataType".into(),
            Type::TypeOf(t) => format!("Type{{{}}}", self.type_name(t)),
            Type::TypeSub(t) => format!("Type{{<:{}}}", self.type_name(t)),
            Type::FnOf(f) if self.colon == Some(*f) => "Colon".into(),
            Type::FnOf(_) => "Function".into(),
            // (messages made without the program's types: `TypeRegistry::default()`)
            Type::Struct(i) | Type::StructP(i, _) if *i as usize >= self.structs.len() => "struct".into(),
            Type::Struct(i) => self.structs[*i as usize].name.to_string(),
            Type::StructP(i, ps) => {
                let ps: Vec<String> = ps.iter().map(|p| p.as_ref().map_or("Any".into(), |t| self.type_name(t))).collect();
                format!("{}{{{}}}", self.structs[*i as usize].name, ps.join(", "))
            }
            Type::Abstract(i) => self.abstracts[*i as usize].name.to_string(),
            Type::Foreign => "ForeignObject".into(),
            // (what a function called with a dot sees: `gpu.rs`)
            Type::Gpu(Some(0)) => "an element of a GPU array: use `ifelse(condition, x, y)`, not a branch".into(),
            Type::Gpu(Some(1)) => "GPUVector".into(),
            Type::Gpu(Some(2)) => "GPUMatrix".into(),
            Type::Gpu(_) => "GPUArray".into(),
            Type::Union(ts) => format!("Union{{{}}}", ts.iter().map(|t| self.type_name(t)).collect::<Vec<_>>().join(", ")),
            Type::Val(None) => "Val".into(),
            Type::Val(Some(p)) => format!("Val{{{}}}", self.show(&p.value())),
            Type::SArr(nd, dims, elt) => {
                let e = elt.as_ref().map(|t| self.type_name(t));
                match (nd, dims, e) {
                    (Some(1), Some(d), Some(e)) => format!("SVector{{{}, {e}}}", d[0]),
                    (Some(1), Some(d), None) => format!("SVector{{{}}}", d[0]),
                    (Some(1), None, Some(e)) => format!("SVector{{N, {e}}} where N"),
                    (Some(1), None, None) => "SVector".into(),
                    (Some(2), Some(d), Some(e)) => format!("SMatrix{{{}, {}, {e}, {}}}", d[0], d[1], d[0] * d[1]),
                    (Some(2), Some(d), None) => format!("SMatrix{{{}, {}}}", d[0], d[1]),
                    (Some(2), None, _) => "SMatrix".into(),
                    (Some(n), Some(d), e) => {
                        let s: Vec<String> = d.iter().map(|x| x.to_string()).collect();
                        format!("SArray{{Tuple{{{}}}, {}, {n}, {}}}", s.join(", "), e.unwrap_or_else(|| "T".into()), d.iter().product::<usize>())
                    }
                    _ => "StaticArray".into(),
                }
            }
        }
    }

    /// `Union{ts...}`: nested unions flattened, members covered by another dropped, ordered as
    /// Julia prints them (singletons, then bits types, then the rest, each by name).
    pub fn union(&self, ts: Vec<Type>) -> Type {
        let mut flat: Vec<Type> = Vec::new();
        for t in ts {
            match t {
                Type::Union(xs) => flat.extend(xs),
                t => flat.push(t),
            }
        }
        let mut out: Vec<Type> = Vec::new();
        for (i, t) in flat.iter().enumerate() {
            let covered = flat.iter().enumerate().any(|(j, u)| if u == t { j < i } else { self.subtype(t, u) });
            if !covered {
                out.push(t.clone());
            }
        }
        if out.len() == 1 {
            return out.pop().unwrap();
        }
        let rank = |t: &Type| match t {
            Type::Nothing | Type::Missing => 0,
            Type::Bool | Type::Char | Type::Int64 | Type::Float64 | Type::Fix(_) => 1,
            _ => 2,
        };
        out.sort_by_cached_key(|t| (rank(t), self.type_name(t)));
        Type::Union(out)
    }

    pub fn value_type_name(&self, v: &Value) -> String {
        match v {
            Value::Range(r) => match **r {
                Range::Int { step: 1, .. } => "UnitRange{Int64}".into(),
                Range::Int { .. } => "StepRange{Int64, Int64}".into(),
                Range::Float { .. } => "StepRangeLen{Float64, Base.TwicePrecision{Float64}, Base.TwicePrecision{Float64}, Int64}".into(),
            },
            Value::NamedTuple(nt) => {
                let names: Vec<String> = nt.0.iter().map(|s| format!(":{s}")).collect();
                let types: Vec<String> = nt.1.iter().map(|v| self.value_type_name(v)).collect();
                format!("@NamedTuple{{{}}}", names.iter().zip(types).map(|(n, t)| format!("{}::{t}", &n[1..])).collect::<Vec<_>>().join(", "))
            }
            Value::Func(_) => "Function".into(),
            Value::Closure(_) => "Function".into(),
            Value::Type(_) => "DataType".into(),
            Value::Foreign(f) => format!("{}Object", crate::foreign::runtime_name(f.rt)),
            _ => self.type_name(&type_of_simple(v)),
        }
    }

    /// Is `a <: b`?
    pub fn subtype(&self, a: &Type, b: &Type) -> bool {
        if a == b || *b == Type::Any {
            return true;
        }
        match (a, b) {
            (Type::Union(xs), _) => xs.iter().all(|x| self.subtype(x, b)),
            (_, Type::Union(ys)) => ys.iter().any(|y| self.subtype(a, y)),
            (Type::Int64 | Type::Bool | Type::Fix(_) | Type::BigInt | Type::Signed | Type::Unsigned, Type::Integer | Type::Real | Type::Number) => true,
            (Type::Int64 | Type::BigInt, Type::Signed) => true,
            (Type::Fix(w), Type::Signed) => w.signed(),
            (Type::Fix(w), Type::Unsigned) => !w.signed(),
            (Type::Float64 | Type::BigFloat, Type::AbstractFloat | Type::Real | Type::Number) => true,
            (Type::Integer | Type::AbstractFloat, Type::Real | Type::Number) => true,
            (Type::Real, Type::Number) => true,
            (Type::String, Type::AbstractString) => true,
            (Type::Range, Type::Array(None, None | Some(1))) => true,
            (Type::Range, Type::Array(Some(e), None | Some(1))) => matches!(&**e, Type::TypeSub(u) if self.subtype(&Type::Real, u)),
            (Type::Array(ea, na), Type::Array(eb, nb)) => {
                let e_ok = match (ea, eb) {
                    (_, None) => true,
                    (Some(x), Some(y)) => self.param_ok(x, y), // invariant, as Julia
                    (None, Some(_)) => false,
                };
                let n_ok = match (na, nb) {
                    (_, None) => true,
                    (Some(x), Some(y)) => x == y,
                    (None, Some(_)) => false,
                };
                e_ok && n_ok
            }
            (Type::Param(g, xs), Type::Param(h, ys)) => {
                g == h && ys.iter().enumerate().all(|(i, y)| y.as_ref().is_none_or(|y| xs.get(i).is_some_and(|x| x.as_ref().is_some_and(|x| self.param_ok(x, y)))))
            }
            (Type::TypeOf(_) | Type::TypeSub(_), Type::DataType) => true,
            (Type::FnOf(_), Type::Function) => true,
            (Type::TypeOf(x) | Type::TypeSub(x), Type::TypeSub(y)) => self.subtype(x, y),
            (Type::Tuple(_), Type::Tuple(None)) => true,
            (Type::Tuple(Some(xs)), Type::Tuple(Some(ys))) => {
                xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| self.subtype(x, y))
            }
            (Type::Val(Some(_)), Type::Val(None)) => true,
            (Type::SArr(na, da, ea), Type::SArr(nb, db, eb)) => {
                nb.is_none_or(|n| Some(n) == *na) && db.as_ref().is_none_or(|d| da.as_ref() == Some(d)) && eb.as_ref().is_none_or(|e| ea.as_ref() == Some(e))
            }
            (Type::SArr(na, ..), Type::Array(None, nb)) => nb.is_none_or(|n| Some(n) == *na),
            (Type::Gpu(na), Type::Gpu(nb) | Type::Array(None, nb)) => nb.is_none_or(|n| Some(n) == *na),
            (Type::StructP(i, _), Type::Struct(j)) => i == j,
            // parameters not recorded: a bound cannot be checked, so it does not exclude
            (Type::Struct(i), Type::StructP(j, ys)) if i == j => ys.iter().all(|y| matches!(y, None | Some(Type::TypeSub(_)))),
            (Type::StructP(i, xs), Type::StructP(j, ys)) => {
                i == j
                    && ys.iter().zip(xs).all(|(y, x)| match (x, y) {
                        (_, None) => true,
                        // `S{<:B}`
                        (Some(x), Some(Type::TypeSub(u))) => x == &**u || self.subtype(x, u),
                        _ => x == y,
                    })
            }
            (Type::Struct(i) | Type::StructP(i, _), Type::Abstract(_)) => {
                let mut s = self.structs[*i as usize].supertype;
                while let Some(id) = s {
                    if Type::Abstract(id) == *b {
                        return true;
                    }
                    s = self.abstracts[id as usize].supertype;
                }
                false
            }
            (Type::Abstract(i), Type::Abstract(_)) => {
                let mut s = self.abstracts[*i as usize].supertype;
                while let Some(id) = s {
                    if Type::Abstract(id) == *b {
                        return true;
                    }
                    s = self.abstracts[id as usize].supertype;
                }
                false
            }
            // a user type under a built-in abstract type
            // (`struct M{T} <: AbstractMatrix{T}`: with the element type, where it is known)
            (Type::Struct(i) | Type::StructP(i, _), Type::Array(Some(e), n)) if self.super_elt.contains_key(i) => {
                let elt = match a {
                    Type::StructP(_, ps) => ps.get(self.super_elt[i]).cloned().flatten(),
                    _ => None,
                };
                let Some(Type::Array(_, m)) = self.builtin_super_of(true, *i) else { return false };
                match elt {
                    Some(x) => self.subtype(&Type::Array(Some(Box::new(x)), m), b),
                    // not recorded: a bound does not exclude
                    None => matches!(**e, Type::TypeSub(_)) && self.subtype(&Type::Array(None, m), &Type::Array(None, *n)),
                }
            }
            (Type::Struct(i) | Type::StructP(i, _), _) if !self.builtin_super.is_empty() => self.builtin_super_of(true, *i).is_some_and(|t| self.subtype(&t, b)),
            (Type::Abstract(i), _) if !self.builtin_super.is_empty() => self.builtin_super_of(false, *i).is_some_and(|t| self.subtype(&t, b)),
            _ => false,
        }
    }

    /// The first built-in supertype above a user struct or abstract type.
    pub fn builtin_super_of(&self, is_struct: bool, id: u32) -> Option<Type> {
        if let Some(t) = self.builtin_super.get(&(is_struct, id)) {
            return Some(t.clone());
        }
        let mut s = if is_struct { self.structs[id as usize].supertype } else { self.abstracts[id as usize].supertype };
        while let Some(a) = s {
            if let Some(t) = self.builtin_super.get(&(false, a)) {
                return Some(t.clone());
            }
            s = self.abstracts[a as usize].supertype;
        }
        None
    }

    pub fn isa(&self, v: &Value, t: &Type) -> bool {
        match (v, t) {
            (_, Type::Any) => true,
            (Value::Struct(s), Type::Struct(i)) => s.def == *i,
            (Value::MStruct(s), Type::Struct(i)) => s.borrow().def == *i,
            (Value::Struct(s), Type::Abstract(_)) => self.subtype(&Type::Struct(s.def), t),
            (Value::MStruct(s), Type::Abstract(_)) => self.subtype(&Type::Struct(s.borrow().def), t),
            (_, Type::Union(ts)) => ts.iter().any(|t| self.isa(v, t)),
            (Value::Func(f), Type::FnOf(g)) => f == g,
            (Value::Type(t), Type::TypeOf(x)) => **t == **x,
            (Value::Type(t), Type::TypeSub(x)) => self.subtype(t, x),
            (Value::Range(_), Type::Array(e, n)) => {
                let r_e = match v {
                    Value::Range(r) => match **r {
                        Range::Int { .. } => Type::Int64,
                        Range::Float { .. } => Type::Float64,
                    },
                    _ => unreachable!(),
                };
                n.is_none_or(|n| n == 1) && match e.as_deref() {
                    None => true,
                    Some(Type::TypeSub(u)) => self.subtype(&r_e, u),
                    Some(_) => false,
                }
            }
            (Value::Arr(a), Type::Array(e, n)) => {
                n.is_none_or(|n| n as usize == a.dims.len()) && e.as_ref().is_none_or(|e| self.arr_eltype_matches(a, e))
            }
            _ => self.subtype(&type_of_simple(v), t),
        }
    }

    /// Does the type parameter `x` satisfy `y`: the same type, or below `y`'s bound (`<:B`)?
    fn param_ok(&self, x: &Type, y: &Type) -> bool {
        x == y || matches!(y, Type::TypeSub(u) if self.subtype(if let Type::TypeSub(v) = x { v } else { x }, u))
    }

    fn arr_eltype_matches(&self, a: &Array, e: &Type) -> bool {
        match (&a.data, e) {
            (ArrData::F64(_), Type::Float64) => true,
            (ArrData::I64(_), Type::Int64) => true,
            (ArrData::Bool(_), Type::Bool) => true,
            (ArrData::Any(_), Type::Any) => true,
            (_, Type::TypeSub(u)) => self.subtype(&a.eltype(), u),
            (ArrData::Any(_), t) => a.eltype() == *t,
            _ => false,
        }
    }

    // ------------------------------------------------------------------------------ printing

    /// Julia `print`: strings and chars raw, everything else as `show`.
    pub fn print_str(&self, v: &Value) -> String {
        match v {
            Value::Str(s) => s.to_string(),
            Value::Char(c) => c.to_string(),
            Value::Sym(s) => s.to_string(),
            Value::Fix(..) => crate::ints::decimal(v),
            _ => self.show(v),
        }
    }

    /// Julia `show` (the compact, single-line form; `repr`).
    pub fn show(&self, v: &Value) -> String {
        let mut s = String::new();
        self.show_into(v, &mut s, false);
        s
    }

    fn show_into(&self, v: &Value, out: &mut String, in_container: bool) {
        match v {
            Value::Nothing => out.push_str("nothing"),
            Value::Missing => out.push_str("missing"),
            Value::Pair(p) => self.show_pair(p, None, out),
            Value::Dict(d) => self.show_dict(d, true, out),
            Value::Cell(c) => {
                let t = cell_type(c);
                out.push_str(&self.type_name(&Type::Param(Gen::Ref, vec![Some(t.clone())])));
                out.push('(');
                self.show_ctx(&cell_get(c), Some(&t), out);
                out.push(')');
            }
            Value::Ptr(p) => {
                let _ = write!(out, "{}(0x{:016x})", self.type_name(&p.t), p.addr);
            }
            Value::Undef => out.push_str("#undef"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Value::Fix(b, w) if !w.signed() => {
                let _ = write!(out, "0x{:0width$x}", b.get(), width = (w.bits() / 4) as usize);
            }
            Value::Fix(..) => out.push_str(&crate::ints::decimal(v)),
            Value::BigFloat(x) => out.push_str(&crate::bigfloat::show(x)),
            Value::BigInt(b) => {
                let _ = write!(out, "{b}");
            }
            Value::Float(x) => out.push_str(&fmt_float(*x)),
            Value::Char(c) => out.push_str(&repr_char(*c)),
            Value::Str(s) => out.push_str(&repr_str(s)),
            Value::Sym(s) => {
                out.push(':');
                out.push_str(s)
            }
            Value::Arr(a) => self.show_array_inline(a, out),
            Value::Tuple(t) => {
                out.push('(');
                for (i, x) in t.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.show_into(x, out, true);
                }
                if t.len() == 1 {
                    out.push(',');
                }
                out.push(')');
            }
            Value::NamedTuple(nt) if nt.0.is_empty() => out.push_str("NamedTuple()"),
            Value::NamedTuple(nt) => {
                out.push('(');
                for (i, (k, x)) in nt.0.iter().zip(nt.1.iter()).enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(k);
                    out.push_str(" = ");
                    self.show_into(x, out, true);
                }
                if nt.0.len() == 1 {
                    out.push(',');
                }
                out.push(')');
            }
            Value::Range(r) => match **r {
                Range::Int { start, step: 1, stop } => {
                    let _ = write!(out, "{start}:{stop}");
                }
                Range::Int { start, step, stop } => {
                    let _ = write!(out, "{start}:{step}:{stop}");
                }
                Range::Float { start, step, len } => {
                    let stop = start + step * (len as f64 - 1.0);
                    let _ = write!(out, "{}:{}:{}", fmt_float(start), fmt_float(step), fmt_float(stop));
                }
            },
            Value::Struct(_) | Value::MStruct(_) | Value::Func(_) if object_key(v).is_some_and(|k| self.custom.borrow().contains_key(&k)) => {
                out.push_str(&self.custom.borrow()[&object_key(v).unwrap()]);
            }
            Value::Struct(s) => self.show_struct(s, out),
            Value::MStruct(s) => self.show_struct(&s.borrow(), out),
            Value::Func(_) | Value::Closure(_) => out.push_str("#<function>"),
            Value::Type(t) => out.push_str(&self.type_name(t)),
            Value::Foreign(f) => out.push_str(&crate::foreign::show(f, false)),
            Value::Val(p) => {
                out.push_str(&self.type_name(&Type::Val(Some((**p).clone()))));
                out.push_str("()");
            }
            Value::SArr(a) => self.show_array_inline(a, out),
            Value::Gpu(a) => match crate::gpu::host(a) {
                Ok(h) if !a.dims.is_empty() => {
                    out.push_str("gpu(");
                    self.show_array_inline(&h, out);
                    out.push(')');
                }
                _ => out.push_str("<an element of a GPU array>"),
            },
        }
        let _ = in_container;
    }

    /// Show `v` where its type is already known to be `ctx` (Julia's `:typeinfo`): `Bool`s as 1/0,
    /// collections without their type.
    fn show_ctx(&self, v: &Value, ctx: Option<&Type>, out: &mut String) {
        match (v, ctx) {
            (Value::Bool(b), Some(Type::Bool)) => out.push(if *b { '1' } else { '0' }),
            (Value::Arr(a), Some(t)) if type_of_simple(v) == *t => self.show_array_body(a, out),
            (Value::Pair(p), Some(Type::Param(Gen::Pair, ps))) if ps.len() == 2 => self.show_pair(p, Some((ps[0].as_ref(), ps[1].as_ref())), out),
            (Value::Dict(d), Some(t)) if d.ty() == *t => self.show_dict(d, false, out),
            (Value::Tuple(xs), Some(Type::Tuple(Some(ts)))) if xs.len() == ts.len() && xs.len() > 0 => {
                out.push('(');
                for (i, (x, t)) in xs.iter().zip(ts).enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.show_ctx(x, Some(t), out);
                }
                out.push_str(if xs.len() == 1 { ",)" } else { ")" });
            }
            _ => self.show_into(v, out, true),
        }
    }

    fn show_pair(&self, p: &(Value, Value), ctx: Option<(Option<&Type>, Option<&Type>)>, out: &mut String) {
        for (i, x) in [&p.0, &p.1].into_iter().enumerate() {
            if i == 1 {
                out.push_str(" => ");
            }
            let paren = matches!(x, Value::Pair(_));
            if paren {
                out.push('(');
            }
            let t = match ctx {
                Some((a, b)) => if i == 0 { a } else { b },
                None => None,
            };
            self.show_ctx(x, t, out);
            if paren {
                out.push(')');
            }
        }
    }

    /// `Dict("a" => 1)`, `Set([1, 2])`; `typed`: with the type when Julia shows it.
    fn show_dict(&self, d: &crate::dict::Dict, typed: bool, out: &mut String) {
        if d.set {
            if d.is_empty() {
                out.push_str(&if typed { self.type_name(&d.ty()) } else { "Set".into() });
                out.push_str("()");
                return;
            }
            out.push_str("Set(");
            let mut a = Array::vec_any(d.items());
            if let ArrData::Any(v) = &mut a.data {
                v.t = Some(Rc::new(d.kt.clone()));
            }
            self.show_array_inline(&a, out);
            out.push(')');
            return;
        }
        let implicit = typeinfo_implicit(&d.kt) && typeinfo_implicit(&d.vt);
        if typed && (d.is_empty() || !implicit) {
            out.push_str(&self.type_name(&d.ty()));
        } else {
            out.push_str("Dict");
        }
        out.push('(');
        for (i, (k, v)) in d.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            self.show_pair(&(k.clone(), v.clone()), Some((Some(&d.kt), Some(&d.vt))), out);
        }
        out.push(')');
    }

    /// Julia's text/plain form of a dictionary or set: a summary, then a line per element.
    fn display_dict(&self, d: &crate::dict::Dict) -> String {
        if d.is_empty() {
            return self.show(&Value::Dict(Rc::new(d.clone())));
        }
        let n = d.len();
        let what = match (d.set, n) {
            (true, 1) => "element",
            (true, _) => "elements",
            (false, 1) => "entry",
            (false, _) => "entries",
        };
        let mut out = format!("{} with {n} {what}:", self.type_name(&d.ty()));
        let limit = DISPLAY_LIMIT.load(std::sync::atomic::Ordering::Relaxed);
        let rows = if limit { displaysize().0.saturating_sub(4).max(1) } else { usize::MAX };
        let text = |v: &Value, t: &Type| {
            let mut s = String::new();
            self.show_ctx(v, Some(t), &mut s);
            s
        };
        let items: Vec<(String, String)> = d.iter().take(rows).map(|(k, v)| (text(k, &d.kt), if d.set { String::new() } else { text(v, &d.vt) })).collect();
        let w = if limit && !d.set { items.iter().map(|x| x.0.chars().count()).max().unwrap_or(0) } else { 0 };
        for (i, (k, v)) in items.iter().enumerate() {
            let more = i + 1 == rows && rows < n;
            let k = if more { "⋮" } else { k };
            out.push_str("\n  ");
            out.push_str(k);
            if !d.set {
                out.push_str(&" ".repeat(w.saturating_sub(k.chars().count())));
                out.push_str(" => ");
                out.push_str(if more { "⋮" } else { v });
            }
        }
        out
    }

    fn show_struct(&self, s: &StructVal, out: &mut String) {
        out.push_str(&self.type_name(&struct_type(s.def, &s.fields)));
        out.push('(');
        for (i, x) in s.fields.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            self.show_into(x, out, true);
        }
        out.push(')');
    }

    /// Julia omits the element type when it is implied by the elements (numbers, strings, ...).
    pub fn elt_prefix(&self, a: &Array) -> String {
        let t = a.eltype();
        // Bool arrays keep the prefix and show their elements as 1/0: Bool[1, 0]
        if a.len() > 0 && typeinfo_implicit(&t) { String::new() } else { self.type_name(&t) }
    }

    fn show_array_inline(&self, a: &Array, out: &mut String) {
        out.push_str(&self.elt_prefix(a));
        self.show_array_body(a, out);
    }

    fn show_array_body(&self, a: &Array, out: &mut String) {
        let t = a.eltype();
        if a.dims.len() == 2 {
            let (m, n) = (a.dims[0], a.dims[1]);
            out.push('[');
            for i in 0..m {
                if i > 0 {
                    out.push_str("; ");
                }
                for j in 0..n {
                    if j > 0 {
                        out.push(' ');
                    }
                    self.show_ctx(&a.get(i + j * m), Some(&t), out);
                }
            }
            out.push_str(if n == 1 { ";;]" } else { "]" });
            return;
        }
        out.push('[');
        for i in 0..a.len() {
            if i > 0 {
                out.push_str(", ");
            }
            self.show_ctx(&a.get(i), Some(&t), out);
        }
        out.push(']');
    }

    /// Julia REPL `display` (text/plain): multi-line for arrays.
    pub fn display(&self, v: &Value) -> String {
        match v {
            Value::Arr(a) => self.display_array(a),
            Value::SArr(a) => {
                let axes: Vec<String> = a.dims.iter().map(|d| format!("SOneTo({d})")).collect();
                let t = format!("{} with indices {}", self.type_name(&sarr_type(a)), axes.join("×"));
                self.display_matrix(a, None, Some(&t))
            }
            Value::Gpu(a) if !a.dims.is_empty() => match crate::gpu::host(a) {
                Ok(h) => {
                    self.display_matrix(&h, None, Some(&self.type_name(&type_of_simple(v))))
                }
                Err(e) => e,
            },
            Value::Dict(d) => self.display_dict(d),
            Value::Range(_) => self.show(v),
            Value::Func(_) | Value::Closure(_) => self.show(v),
            Value::Foreign(f) => crate::foreign::show(f, true),
            _ => self.show(v),
        }
    }

    fn display_array(&self, a: &Array) -> String {
        self.display_matrix(a, None, None)
    }

    /// Julia's `show(io, MIME"text/plain", X)` for vectors and matrices: summary line, then
    /// `print_matrix` (compact elements for matrices with more than one column, column
    /// alignment, truncation to the display size with ⋮ … ⋱). `zero_mask(i, j)` marks structural
    /// zeros shown as `⋅` (triangular matrices); `tname` replaces the type in the summary.
    pub fn display_matrix(&self, a: &Array, zero_mask: Option<&dyn Fn(usize, usize) -> bool>, tname: Option<&str>) -> String {
        let default_t = self.type_name(&Type::Array(Some(Box::new(a.eltype())), Some(a.dims.len() as u8)));
        let tname = tname.unwrap_or(&default_t);
        let dims = a.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("×");
        let mut out = if a.dims.len() == 1 { format!("{}-element {tname}", a.dims[0]) } else { format!("{dims} {tname}") };
        if a.len() == 0 {
            return out;
        }
        out.push(':');
        if a.dims.len() > 2 {
            out.push('\n');
            out.push_str(&self.show(&Value::Arr(Rc::new(a.clone()))));
            return out;
        }
        let (m, n) = (a.dims[0], if a.dims.len() == 2 { a.dims[1] } else { 1 });
        let compact = n > 1;
        let elt = a.eltype();
        let cell = |i: usize, j: usize| -> (String, (usize, usize)) {
            let k = i + j * m;
            let mut s = String::new();
            let num = match &a.data {
                ArrData::Bool(b) => {
                    s.push(if b[k] { '1' } else { '0' });
                    Some(true)
                }
                _ => match a.get(k) {
                    Value::Float(x) => {
                        s = if compact { tuar_syntax::fmt::fmt_float_compact(x) } else { fmt_float(x) };
                        Some(false)
                    }
                    Value::Int(_) | Value::Bool(_) => {
                        self.show_into(&a.get(k), &mut s, true);
                        Some(true)
                    }
                    v => {
                        self.show_ctx(&v, Some(&elt), &mut s);
                        None
                    }
                },
            };
            let w = s.chars().count();
            let al = match num {
                Some(true) => (w, 0),
                // Julia: match(r"^(.*?)((?:[\.eEfF].*)?)$", s)
                Some(false) => match s.find(['.', 'e', 'E', 'f', 'F']) {
                    Some(p) => (s[..p].chars().count(), s[p..].chars().count()),
                    None => (w, 0),
                },
                None => (0, w),
            };
            if zero_mask.is_some_and(|z| z(i, j)) {
                let mut d: Vec<char> = vec![' '; w];
                if w > 0 {
                    d[w.div_ceil(2) - 1] = '⋅';
                }
                s = d.into_iter().collect();
            }
            (s, al)
        };
        out.push('\n');
        out.push_str(&print_matrix(m, n, &cell));
        out
    }
}

/// Truncate displayed arrays to the screen (Julia's `:limit => true`; the REPL sets it, scripts
/// print everything, as Julia's `display` does).
pub static DISPLAY_LIMIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Rich `display` of statistical results (`_display_color()`, `_display_width()`): whether to
/// write ANSI colour, and the terminal width (0: unlimited). Set by the embedder (the CLI, from
/// the terminal it writes to); the defaults give plain text of any width, so output captured in
/// tests and files does not depend on the terminal.
pub static DISPLAY_COLOR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static DISPLAY_WIDTH: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Screen size for limited display: `LINES`/`COLUMNS`, else 24×80 (Julia's default).
fn displaysize() -> (usize, usize) {
    if !DISPLAY_LIMIT.load(std::sync::atomic::Ordering::Relaxed) {
        return (usize::MAX / 4, usize::MAX / 4);
    }
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    (env("LINES", 24), env("COLUMNS", 80))
}

/// Port of Julia's `Base._print_matrix` with pre = " ", sep = "  ", hdots = "  …  ",
/// vdots = "⋮", ddots = "  ⋱  ", hmod = vmod = 5, `:limit => true`.
fn print_matrix(m: usize, n: usize, cell: &dyn Fn(usize, usize) -> (String, (usize, usize))) -> String {
    const PRE: &str = " ";
    const SEP: &str = "  ";
    const HDOTS: &str = "  …  ";
    const VDOTS: &str = "⋮";
    const DDOTS: &str = "  ⋱  ";
    const HMOD: usize = 5;
    const VMOD: usize = 5;
    let (h, w) = displaysize();
    let screenheight = h.saturating_sub(4);
    let screenwidth = w as i64 - PRE.len() as i64;
    let sepsize = SEP.len() as i64;
    let halfheight = screenheight / 2;
    let rows: Vec<usize> = if m > screenheight { (0..halfheight).chain(m - (screenheight.saturating_sub(1)) / 2..m).collect() } else { (0..m).collect() };
    let maxcols = (screenwidth / (1 + sepsize)).max(0) as usize;
    let cols: Vec<usize> = if n > maxcols { (0..maxcols).chain(n - maxcols..n).collect() } else { (0..n).collect() };
    let width = |a: &[(usize, usize)]| a.iter().map(|x| (x.0 + x.1) as i64).sum::<i64>() + sepsize * a.len() as i64;
    let alignment = |cols: &mut dyn Iterator<Item = usize>, if_complete: i64, otherwise: i64| -> Vec<(usize, usize)> {
        let mut a: Vec<(usize, usize)> = Vec::new();
        for j in cols {
            let (mut l, mut r) = (0, 0);
            for &i in &rows {
                let (_, al) = cell(i, j);
                l = l.max(al.0);
                r = r.max(al.1);
            }
            a.push((l, r));
            if a.len() > 1 && width(&a) >= if_complete {
                a.pop();
                break;
            }
        }
        if 1 < a.len() && a.len() < n {
            while width(&a) >= otherwise {
                a.pop();
            }
        }
        a
    };
    let row = |out: &mut String, a: &[(usize, usize)], i: usize, cols: &mut dyn Iterator<Item = usize>| {
        for (k, j) in cols.enumerate() {
            if k >= a.len() {
                break;
            }
            let (s, al) = cell(i, j);
            out.push_str(&" ".repeat(a[k].0.saturating_sub(al.0)));
            out.push_str(&s);
            if j != n - 1 {
                out.push_str(&" ".repeat(a[k].1.saturating_sub(al.1)));
            }
            if k + 1 < a.len() {
                out.push_str(SEP);
            }
        }
    };
    let vdots_row = |out: &mut String, a: &[(usize, usize)], first: usize, pad_right: bool| {
        for k in 1..=a.len() {
            let w = a[k - 1].0 + a[k - 1].1;
            if k % VMOD == first {
                let l = a[k - 1].0.saturating_sub(1);
                out.push_str(&" ".repeat(l));
                out.push_str(VDOTS);
                if !(k == a.len() && !pad_right) {
                    out.push_str(&" ".repeat(w.saturating_sub(1 + l)));
                }
            } else if k != a.len() || pad_right {
                out.push_str(&" ".repeat(w));
            }
            if k < a.len() {
                out.push_str(SEP);
            }
        }
    };
    let a = alignment(&mut cols.iter().copied(), screenwidth, screenwidth);
    let fits_h = n <= a.len();
    let (lalign, ralign) = if fits_h {
        (a.clone(), Vec::new())
    } else {
        let hd = HDOTS.chars().count() as i64;
        let c = (screenwidth - hd + 1) / 2 + 1;
        let mut r = alignment(&mut cols.iter().rev().copied(), c, c);
        r.reverse();
        let c = screenwidth - r.iter().map(|x| (x.0 + x.1) as i64).sum::<i64>() - (r.len() as i64 - 1) * sepsize - hd;
        (alignment(&mut cols.iter().copied(), c, c), r)
    };
    let mut out = String::new();
    let last = *rows.last().unwrap();
    for (ri, &i) in rows.iter().enumerate() {
        out.push_str(PRE);
        if fits_h {
            row(&mut out, &lalign, i, &mut cols.iter().copied());
        } else {
            row(&mut out, &lalign, i, &mut (0..lalign.len()));
            out.push_str(if (i - rows[0]) % HMOD == 0 { HDOTS } else { "     " });
            row(&mut out, &ralign, i, &mut (n - ralign.len()..n));
        }
        let at_half = m > screenheight && ri + 1 == halfheight;
        if i != last || at_half {
            out.push('\n');
        }
        if at_half {
            out.push_str(PRE);
            if fits_h {
                vdots_row(&mut out, &lalign, 1, false);
            } else {
                vdots_row(&mut out, &lalign, 1, true);
                out.push_str(DDOTS);
                let r = (ralign.len() as i64 - n as i64 + 1).rem_euclid(VMOD as i64) as usize;
                vdots_row(&mut out, &ralign, r, false);
            }
            out.push('\n');
        }
    }
    out
}

/// Debug representation without a registry (for internal error messages).
pub fn repr_plain(v: &Value) -> String {
    let reg = TypeRegistry::default();
    match v {
        Value::Struct(_) | Value::MStruct(_) => "<struct>".into(),
        _ => reg.show(v),
    }
}
