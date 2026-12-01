//! Runtime values. Everything is a value (copy-on-write via `Rc`); see PLAN.md, decision 4.
use tuar_syntax::fmt::{fmt_float, repr_char, repr_str};
use std::cell::RefCell;
use std::fmt::Write as _;
use std::rc::Rc;

pub type Sym = Rc<str>;

#[derive(Clone)]
pub enum Value {
    /// Unassigned local or global (reading it is an `UndefVarError`).
    Undef,
    Nothing,
    Bool(bool),
    Int(i64),
    Float(f64),
    Char(char),
    Str(Rc<str>),
    Sym(Sym),
    Arr(Rc<Array>),
    Tuple(Rc<Vec<Value>>),
    NamedTuple(Rc<(Vec<Sym>, Vec<Value>)>),
    Range(Rc<Range>),
    Struct(Rc<StructVal>),
    /// `mutable struct`: shared, reference semantics (opt-in).
    MStruct(Rc<RefCell<StructVal>>),
    Func(u32),
    Closure(Rc<Closure>),
    Type(Rc<Type>),
    /// An object owned by another runtime (Julia, R, a host program): see `foreign.rs`.
    Foreign(Rc<crate::foreign::Foreign>),
}

#[derive(Clone)]
pub struct StructVal {
    pub def: u32,
    pub fields: Vec<Value>,
}

pub struct Closure {
    pub lambda: Rc<crate::lower::Lambda>,
    pub captures: Vec<Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Range {
    /// start:step:stop (UnitRange when step == 1); `stop` is normalised to the last element.
    Int { start: i64, step: i64, stop: i64 },
    /// StepRangeLen of Float64
    Float { start: f64, step: f64, len: usize },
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
        let len = if n < 0.0 { 0 } else { n as usize + 1 };
        Range::Float { start, step, len }
    }
    pub fn len(&self) -> usize {
        match *self {
            Range::Int { start, step, stop } => {
                if step == 0 {
                    0
                } else {
                    let n = (stop - start) / step + 1;
                    n.max(0) as usize
                }
            }
            Range::Float { len, .. } => len,
        }
    }
    pub fn get(&self, i: usize) -> Value {
        match *self {
            Range::Int { start, step, .. } => Value::Int(start + step * i as i64),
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
    Any(Vec<Value>),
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
        }
    }
    pub fn get(&self, i: usize) -> Value {
        match &self.data {
            ArrData::F64(v) => Value::Float(v[i]),
            ArrData::I64(v) => Value::Int(v[i]),
            ArrData::Bool(v) => Value::Bool(v[i]),
            ArrData::Any(v) => v[i].clone(),
        }
    }
    pub fn vec_f64(v: Vec<f64>) -> Array {
        Array { dims: vec![v.len()], data: ArrData::F64(v) }
    }
    pub fn vec_i64(v: Vec<i64>) -> Array {
        Array { dims: vec![v.len()], data: ArrData::I64(v) }
    }
    pub fn vec_any(v: Vec<Value>) -> Array {
        Array { dims: vec![v.len()], data: ArrData::Any(v) }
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
            ArrData::Any(vals)
        };
        Array { dims, data }
    }
    pub fn eltype(&self) -> Type {
        match &self.data {
            ArrData::F64(_) => Type::Float64,
            ArrData::I64(_) => Type::Int64,
            ArrData::Bool(_) => Type::Bool,
            ArrData::Any(v) => {
                // Julia would have inferred a concrete eltype for homogeneous literals
                let mut t: Option<Type> = None;
                for x in v {
                    let tx = type_of_simple(x);
                    match &t {
                        None => t = Some(tx),
                        Some(t0) if *t0 == tx => {}
                        _ => return Type::Any,
                    }
                }
                t.unwrap_or(Type::Any)
            }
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
    Bool,
    Int64,
    Float64,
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
    Struct(u32),
    Abstract(u32),
    /// `Value::Foreign` (any runtime, any type there)
    Foreign,
    /// `Union{A, B, ...}`, for `isa`, `<:` and dispatch: no member a subtype of another, in Julia's
    /// printing order (built by `TypeRegistry::union`); empty = `Union{}`. Element types, type
    /// parameters and struct fields treat unions as `Any`.
    Union(Vec<Type>),
}

pub fn type_of_simple(v: &Value) -> Type {
    match v {
        Value::Nothing | Value::Undef => Type::Nothing,
        Value::Bool(_) => Type::Bool,
        Value::Int(_) => Type::Int64,
        Value::Float(_) => Type::Float64,
        Value::Char(_) => Type::Char,
        Value::Str(_) => Type::String,
        Value::Sym(_) => Type::Symbol,
        Value::Arr(a) => Type::Array(Some(Box::new(a.eltype())), Some(a.dims.len() as u8)),
        Value::Tuple(t) => Type::Tuple(Some(t.iter().map(type_of_simple).collect())),
        Value::NamedTuple(_) => Type::NamedTuple,
        Value::Range(_) => Type::Range,
        Value::Struct(s) => Type::Struct(s.def),
        Value::MStruct(s) => Type::Struct(s.borrow().def),
        Value::Func(_) | Value::Closure(_) => Type::Function,
        Value::Type(_) => Type::DataType,
        Value::Foreign(_) => Type::Foreign,
    }
}

/// Struct and abstract-type registry needed for printing and subtyping.
#[derive(Default)]
pub struct TypeRegistry {
    pub structs: Vec<StructDef>,
    pub abstracts: Vec<AbstractDef>,
}

pub struct StructDef {
    pub name: Sym,
    pub fields: Vec<Sym>,
    pub types: Vec<Type>,
    pub mutable: bool,
    pub supertype: Option<u32>,
    /// generic function holding the constructors
    pub ctor: u32,
}

pub struct AbstractDef {
    pub name: Sym,
    pub supertype: Option<u32>,
}

impl TypeRegistry {
    pub fn type_name(&self, t: &Type) -> String {
        match t {
            Type::Any => "Any".into(),
            Type::Nothing => "Nothing".into(),
            Type::Bool => "Bool".into(),
            Type::Int64 => "Int64".into(),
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
            Type::Struct(i) => self.structs[*i as usize].name.to_string(),
            Type::Abstract(i) => self.abstracts[*i as usize].name.to_string(),
            Type::Foreign => "ForeignObject".into(),
            Type::Union(ts) => format!("Union{{{}}}", ts.iter().map(|t| self.type_name(t)).collect::<Vec<_>>().join(", ")),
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
            Type::Nothing => 0,
            Type::Bool | Type::Char | Type::Int64 | Type::Float64 => 1,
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
            (Type::Int64 | Type::Bool, Type::Integer | Type::Real | Type::Number) => true,
            (Type::Float64, Type::AbstractFloat | Type::Real | Type::Number) => true,
            (Type::Integer | Type::AbstractFloat, Type::Real | Type::Number) => true,
            (Type::Real, Type::Number) => true,
            (Type::String, Type::AbstractString) => true,
            (Type::Range, Type::Array(None, None | Some(1))) => true,
            (Type::Array(ea, na), Type::Array(eb, nb)) => {
                let e_ok = match (ea, eb) {
                    (_, None) => true,
                    (Some(x), Some(y)) => x == y, // invariant, as Julia
                    (None, Some(_)) => false,
                };
                let n_ok = match (na, nb) {
                    (_, None) => true,
                    (Some(x), Some(y)) => x == y,
                    (None, Some(_)) => false,
                };
                e_ok && n_ok
            }
            (Type::Tuple(_), Type::Tuple(None)) => true,
            (Type::Tuple(Some(xs)), Type::Tuple(Some(ys))) => {
                xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| self.subtype(x, y))
            }
            (Type::Struct(i), Type::Abstract(_)) => {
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
            _ => false,
        }
    }

    pub fn isa(&self, v: &Value, t: &Type) -> bool {
        match (v, t) {
            (_, Type::Any) => true,
            (_, Type::Union(ts)) => ts.iter().any(|t| self.isa(v, t)),
            (Value::Range(_), Type::Array(e, n)) => {
                let r_e = match v {
                    Value::Range(r) => match **r {
                        Range::Int { .. } => Type::Int64,
                        Range::Float { .. } => Type::Float64,
                    },
                    _ => unreachable!(),
                };
                n.is_none_or(|n| n == 1) && e.as_ref().is_none_or(|e| **e == r_e) && e.is_none()
            }
            (Value::Arr(a), Type::Array(e, n)) => {
                n.is_none_or(|n| n as usize == a.dims.len()) && e.as_ref().is_none_or(|e| self.arr_eltype_matches(a, e))
            }
            _ => self.subtype(&type_of_simple(v), t),
        }
    }

    fn arr_eltype_matches(&self, a: &Array, e: &Type) -> bool {
        match (&a.data, e) {
            (ArrData::F64(_), Type::Float64) => true,
            (ArrData::I64(_), Type::Int64) => true,
            (ArrData::Bool(_), Type::Bool) => true,
            (ArrData::Any(_), Type::Any) => true,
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
            Value::Undef => out.push_str("#undef"),
            Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Value::Int(i) => {
                let _ = write!(out, "{i}");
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
            Value::Struct(s) => self.show_struct(s, out),
            Value::MStruct(s) => self.show_struct(&s.borrow(), out),
            Value::Func(_) | Value::Closure(_) => out.push_str("#<function>"),
            Value::Type(t) => out.push_str(&self.type_name(t)),
            Value::Foreign(f) => out.push_str(&crate::foreign::show(f, false)),
        }
        let _ = in_container;
    }

    fn show_struct(&self, s: &StructVal, out: &mut String) {
        out.push_str(&self.structs[s.def as usize].name);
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
        let implicit = matches!(t, Type::Float64 | Type::Int64 | Type::String | Type::Char | Type::Symbol | Type::Nothing | Type::Tuple(_));
        if a.len() > 0 && implicit { String::new() } else { self.type_name(&t) }
    }

    /// An element as shown inside an array (Bool arrays show 1/0, as Julia).
    fn show_elt(&self, a: &Array, i: usize, out: &mut String) {
        match &a.data {
            ArrData::Bool(b) => out.push(if b[i] { '1' } else { '0' }),
            _ => self.show_into(&a.get(i), out, true),
        }
    }

    fn show_array_inline(&self, a: &Array, out: &mut String) {
        out.push_str(&self.elt_prefix(a));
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
                    self.show_elt(a, i + j * m, out);
                }
            }
            out.push(']');
            return;
        }
        out.push('[');
        for i in 0..a.len() {
            if i > 0 {
                out.push_str(", ");
            }
            self.show_elt(a, i, out);
        }
        out.push(']');
    }

    /// Julia REPL `display` (text/plain): multi-line for arrays.
    pub fn display(&self, v: &Value) -> String {
        match v {
            Value::Arr(a) => self.display_array(a),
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
                        self.show_into(&v, &mut s, true);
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
