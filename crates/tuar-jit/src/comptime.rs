//! Compile-time evaluation (the idea is Zig's `comptime`; design notes in docs/comptime.md).
//!
//! Inference (`infer.rs`) tracks, besides the kind of every SSA value, whether the value itself
//! is known: literals, constants, functions, types, and what follows from them. Conditions it
//! knows make one branch unreachable, and unreachable code is neither inferred nor compiled (sparse
//! conditional constant propagation, Wegman & Zadeck 1991). This module holds the pieces:
//!
//! - [`fold_bin`], [`fold_call`]: operations and builtins on known values, or on values whose
//!   kinds say enough (`typeof(x)`, `x isa T`, `x === nothing`);
//! - [`Eval`]: calls of functions on known arguments, run on their SSA with a step budget. Only
//!   scalar code without effects is evaluated (there is no way to write, print, draw random
//!   numbers or read changing globals), so a call it can finish is safe to replace by its result;
//! - [`specialise`]: the rewrite, after inference, that makes calls of parameters and closures
//!   direct, replaces known values by constants and removes unreachable blocks.
use crate::Jit;
use crate::infer::{self, Cst, IResult, Intr, Target, Ty, Typed, bail};
use crate::ir::*;
use std::collections::HashMap;
use std::rc::Rc;
use tuar_vm::interp::Interp;
use tuar_vm::lower::BinOp;
use tuar_vm::tier::{self, Kind};
use tuar_vm::value::{Type, ValP, Value};

/// SSA instructions evaluated for one call before giving up, and for all calls of one compile
/// request: folding must not cost more than compiling.
const FUEL: u32 = 2_000;
pub const TOTAL_FUEL: u32 = 10_000;
const DEPTH: u32 = 60;

pub fn lit_kind(l: Lit) -> Kind {
    match l {
        Lit::Nothing => Kind::Nothing,
        Lit::Bool(_) => Kind::Bool,
        Lit::Int(_) => Kind::Int,
        Lit::Float(_) => Kind::Float,
        Lit::Func(f) => Kind::Func(f),
        Lit::Const(c) => Kind::Const(c),
        Lit::Arr(a) => Kind::of(&Value::Arr(tier::const_array(a))).expect("pooled array"),
    }
}

/// The value of a kind that has only one.
pub fn kind_lit(k: Kind) -> Option<Lit> {
    match k {
        Kind::Nothing => Some(Lit::Nothing),
        Kind::Func(f) => Some(Lit::Func(f)),
        Kind::Const(c) => Some(Lit::Const(c)),
        _ => None,
    }
}

fn type_lit(t: Type) -> Lit {
    Lit::Const(tier::const_id(&Value::Type(Rc::new(t))))
}

/// `===`, `!==`, `==`, `!=` where the kinds decide: values known by their kinds, or kinds whose
/// values are never the same.
pub fn kinds_eq(op: BinOp, x: Kind, y: Kind) -> Option<bool> {
    let scalar = |k: Kind| matches!(k, Kind::Bool | Kind::Int | Kind::Float);
    let eq = match op {
        BinOp::Egal | BinOp::NotEgal => match (x.is_known(), y.is_known()) {
            (true, true) => x == y,
            (true, false) | (false, true) => false,
            _ if scalar(x) && scalar(y) && x != y => false,
            _ => return None,
        },
        BinOp::Eq | BinOp::Ne => match (x.is_known(), y.is_known()) {
            (true, true) => x == y,
            (true, false) if scalar(y) => false,
            (false, true) if scalar(x) => false,
            _ => return None,
        },
        _ => return None,
    };
    Some(eq == matches!(op, BinOp::Egal | BinOp::Eq))
}

/// A binary operator on known scalars, exactly as compiled code computes it. `None`: it raises,
/// gives NaN (whose bits may differ), or is not folded.
pub fn fold_bin(op: BinOp, a: Lit, b: Lit) -> Option<Lit> {
    use BinOp::*;
    if let Some(r) = kinds_eq(op, lit_kind(a), lit_kind(b)) {
        return Some(Lit::Bool(r));
    }
    let f = |x: f64| if x.is_nan() { None } else { Some(Lit::Float(x)) };
    Some(match (a, b) {
        (Lit::Int(x), Lit::Int(y)) => match op {
            Add => Lit::Int(x.wrapping_add(y)),
            Sub => Lit::Int(x.wrapping_sub(y)),
            Mul => Lit::Int(x.wrapping_mul(y)),
            Div => return f(x as f64 / y as f64),
            Pow if (0..=i64::from(u32::MAX)).contains(&y) => Lit::Int(x.wrapping_pow(y as u32)),
            Rem if y != 0 => Lit::Int(x.wrapping_rem(y)),
            IntDiv if y != 0 => Lit::Int(x.wrapping_div(y)),
            Lt => Lit::Bool(x < y),
            Le => Lit::Bool(x <= y),
            Gt => Lit::Bool(x > y),
            Ge => Lit::Bool(x >= y),
            Eq | Egal => Lit::Bool(x == y),
            Ne | NotEgal => Lit::Bool(x != y),
            _ => return None,
        },
        (Lit::Float(x), Lit::Float(y)) if matches!(op, Egal | NotEgal) => Lit::Bool((x.to_bits() == y.to_bits()) == (op == Egal)),
        (Lit::Int(_) | Lit::Float(_), Lit::Int(_) | Lit::Float(_)) => {
            let v = |l: Lit| match l {
                Lit::Int(i) => i as f64,
                Lit::Float(x) => x,
                _ => unreachable!(),
            };
            let (x, y) = (v(a), v(b));
            match op {
                Add => return f(x + y),
                Sub => return f(x - y),
                Mul => return f(x * y),
                Div => return f(x / y),
                Lt => Lit::Bool(x < y),
                Le => Lit::Bool(x <= y),
                Gt => Lit::Bool(x > y),
                Ge => Lit::Bool(x >= y),
                Eq => Lit::Bool(x == y),
                Ne => Lit::Bool(x != y),
                _ => return None,
            }
        }
        _ => return None,
    })
}

/// The value of a literal.
fn lit_value(l: Lit) -> Option<Value> {
    Some(match l {
        Lit::Nothing => Value::Nothing,
        Lit::Bool(b) => Value::Bool(b),
        Lit::Int(i) => Value::Int(i),
        Lit::Float(x) => Value::Float(x),
        Lit::Const(c) => tier::const_value(c),
        Lit::Func(_) | Lit::Arr(_) => return None,
    })
}

/// A value as a literal: scalars as themselves, types, symbols and `Val`s as pooled constants.
fn value_lit(v: Value) -> Option<Lit> {
    Some(match v {
        Value::Nothing => Lit::Nothing,
        Value::Bool(b) => Lit::Bool(b),
        Value::Int(i) => Lit::Int(i),
        Value::Float(x) => Lit::Float(x),
        Value::Type(_) | Value::Sym(_) | Value::Val(_) => Lit::Const(tier::const_id(&v)),
        _ => return None,
    })
}

/// A builtin whose result follows from the kinds of its arguments, or from their values.
pub fn fold_call(it: &Interp, f: &Value, ks: &[Kind], lits: &[Option<Lit>]) -> Option<Lit> {
    // `Val(x)` of a known `x`, `Val{x}()`
    if let Value::Type(t) = f {
        let p = match (&**t, lits) {
            (Type::Val(None), [Some(l)]) => ValP::of(&lit_value(*l)?)?,
            (Type::Val(Some(p)), []) => p.clone(),
            _ => return None,
        };
        return value_lit(Value::Val(Rc::new(p)));
    }
    let Value::Func(fid) = f else { return None };
    let func = it.fns.get(*fid as usize)?;
    func.builtin?;
    if !func.methods.is_empty() {
        let tys: Vec<Type> = ks.iter().map(|k| k.jtype()).collect();
        if it.dispatch_types(*fid, &tys).is_some() {
            return None;
        }
    }
    let ty_of = |k: Kind| -> Option<Type> {
        match k {
            Kind::Const(id) => match tier::const_value(id) {
                Value::Type(t) => Some((*t).clone()),
                _ => None,
            },
            _ => None,
        }
    };
    let float = |t: &Type| *t == Type::Float64;
    let int = |t: &Type| *t == Type::Int64;
    Some(match (&*func.name, ks) {
        ("typeof", [k]) => match k {
            Kind::Func(_) | Kind::Closure(_) => return None,
            // (the parameters of a parametric struct follow from its fields)
            Kind::Struct(d) if tuar_vm::value::struct_params(*d).is_some() => return None,
            Kind::Const(_) if ty_of(*k).is_some() => type_lit(Type::DataType),
            k => type_lit(k.jtype()),
        },
        // (a built-in may take what no method says)
        ("applicable", [Kind::Func(g), xs @ ..]) if it.fns[*g as usize].builtin.is_none() => {
            let tys: Vec<Type> = xs.iter().map(|k| k.jtype()).collect();
            Lit::Bool(it.dispatch_types(*g, &tys).is_some())
        }
        ("applicable", [Kind::Closure(id), xs @ ..]) => Lit::Bool(tier::closure_body(tier::closure_parts(*id).0).takes(xs.len())),
        ("isa", [k, t]) => {
            let t = ty_of(*t)?;
            Lit::Bool(match k {
                Kind::Const(id) => it.types.isa(&tier::const_value(*id), &t),
                k => it.types.subtype(&k.jtype(), &t),
            })
        }
        ("<:", [a, b]) => Lit::Bool(it.types.subtype(&ty_of(*a)?, &ty_of(*b)?)),
        ("eltype", [k]) if k.is_array() || matches!(k, Kind::SArr(_)) => match k.jtype() {
            Type::SArr(_, _, Some(e)) => type_lit(*e),
            Type::Array(Some(e), _) => type_lit(*e),
            _ => return None,
        },
        ("eltype", [k @ Kind::Tuple(_)]) => {
            let (e, es) = k.elts()?.split_first().map(|(e, es)| (*e, es.to_vec()))?;
            if e.is_comptime() || es.iter().any(|x| *x != e) {
                return None;
            }
            type_lit(e.jtype())
        }
        ("eltype", [k]) => match ty_of(*k)? {
            Type::Array(Some(e), _) => type_lit(*e),
            _ => return None,
        },
        ("promote_type", [k, ks @ ..]) => {
            let mut t = ty_of(*k)?;
            for k in ks {
                t = tuar_vm::dict::promote_type(&t, &ty_of(*k)?);
            }
            type_lit(t)
        }
        ("float", [k @ Kind::Const(_)]) => match ty_of(*k)? {
            Type::Float64 | Type::Int64 | Type::Bool => type_lit(Type::Float64),
            _ => return None,
        },
        ("ndims", [Kind::VecF | Kind::VecI | Kind::VecB]) => Lit::Int(1),
        ("ndims", [Kind::MatF | Kind::MatI]) => Lit::Int(2),
        ("ndims", [Kind::Arr3F | Kind::Arr3I]) => Lit::Int(3),
        ("length" | "lastindex", [Kind::Tuple(id)]) => Lit::Int(tier::tuple_elts(*id).len() as i64),
        ("length" | "lastindex", [Kind::SArr(id)]) => Lit::Int(tier::sarr_parts(*id).1.len() as i64),
        ("ndims", [Kind::SArr(id)]) => Lit::Int(tier::sarr_parts(*id).0.len() as i64),
        ("size", [Kind::SArr(id), Kind::Int]) => match lits.get(1).copied().flatten() {
            Some(Lit::Int(d)) if d >= 1 => Lit::Int(tier::sarr_parts(*id).0.get(d as usize - 1).copied().unwrap_or(1) as i64),
            _ => return None,
        },
        ("zero", [Kind::Float]) => Lit::Float(0.0),
        ("one", [Kind::Float]) => Lit::Float(1.0),
        ("zero", [Kind::Int]) => Lit::Int(0),
        ("one", [Kind::Int]) => Lit::Int(1),
        ("zero" | "one" | "typemax" | "typemin" | "eps", [k @ Kind::Const(_)]) => {
            let t = ty_of(*k)?;
            match &*func.name {
                "zero" if float(&t) => Lit::Float(0.0),
                "one" if float(&t) => Lit::Float(1.0),
                "zero" if int(&t) => Lit::Int(0),
                "one" if int(&t) => Lit::Int(1),
                "typemax" if float(&t) => Lit::Float(f64::INFINITY),
                "typemin" if float(&t) => Lit::Float(f64::NEG_INFINITY),
                "typemax" if int(&t) => Lit::Int(i64::MAX),
                "typemin" if int(&t) => Lit::Int(i64::MIN),
                "eps" if float(&t) => Lit::Float(f64::EPSILON),
                _ => return None,
            }
        }
        // `f(x::SVector{N, T}) where {N, T}`, `SMatrix{M, N, T, L}` (as `builtins::b_typeparam`)
        ("#typeparam", [Kind::SArr(id), Kind::Int]) => {
            let (dims, elts) = tier::sarr_parts(*id);
            let Some(Lit::Int(i)) = lits.get(1).copied().flatten() else { return None };
            match usize::try_from(i).ok()? {
                i if i < dims.len() => Lit::Int(dims[i] as i64),
                i if i == dims.len() => type_lit(elts.first()?.jtype()),
                _ => Lit::Int(elts.len() as i64),
            }
        }
        // `f(w::W{T}) where T` of a struct built in derivative code
        ("#typeparam", [Kind::Struct(d), Kind::Int]) => {
            let Some(Lit::Int(i)) = lits.get(1).copied().flatten() else { return None };
            type_lit(tier::struct_param(*d, usize::try_from(i).ok()?)?)
        }
        // `P{T}`, for a struct `P` and a known type `T` (as `builtins::b_apply_type`)
        ("#apply_type", [h, ps @ ..]) if matches!(ty_of(*h), Some(Type::Struct(_))) => {
            let Some(Type::Struct(id)) = ty_of(*h) else { unreachable!() };
            let ps: Vec<Option<Type>> = ps.iter().map(|k| ty_of(*k).map(Some)).collect::<Option<_>>()?;
            type_lit(if tuar_vm::value::struct_params(id).is_some() { Type::StructP(id, ps) } else { Type::Struct(id) })
        }
        // `f(::Val{N}) where N`
        ("#typeparam", [Kind::Const(c), _]) => match tier::const_value(*c) {
            Value::Val(p) => value_lit(p.value())?,
            _ => return None,
        },
        // `haskey(nt, :a)` of a named tuple: optional parameters
        ("haskey", [Kind::NTuple(id), Kind::Const(c)]) => match tier::const_value(*c) {
            Value::Sym(s) => Lit::Bool(tier::ntuple_parts(*id).0.iter().any(|n| *n == s)),
            _ => return None,
        },
        // (as `builtins::b_hasproperty`: the names of a named tuple, the fields of a struct)
        ("hasproperty", [k, Kind::Const(c)]) => {
            let Value::Sym(f) = tier::const_value(*c) else { return None };
            Lit::Bool(match k {
                Kind::NTuple(id) => tier::ntuple_parts(*id).0.contains(&f),
                Kind::Struct(def) => it.types.structs[*def as usize].fields.contains(&f),
                k => it.types.structs[infer::struct_parts(*k)?.0 as usize].fields.contains(&f),
            })
        }
        ("_empty_sum_ok", [Kind::Func(g)]) => Lit::Bool(tuar_vm::builtins::EMPTY_SUM_FNS.contains(&&*it.fns[*g as usize].name)),
        ("_empty_sum_ok", [Kind::Closure(_) | Kind::Const(_)]) => Lit::Bool(false),
        _ => {
            let _ = lits;
            return None;
        }
    })
}

/// Most calls an unrolled `ntuple` writes out.
const UNROLL: i64 = 32;

/// `ntuple` or `map` as builtins (not a user's own methods).
pub(crate) fn unrolled_name(it: &Interp, f: &Value) -> Option<&'static str> {
    let Value::Func(fid) = f else { return None };
    let func = it.fns.get(*fid as usize)?;
    if func.builtin.is_none() || !func.methods.is_empty() {
        return None;
    }
    match &*func.name {
        "ntuple" => Some("ntuple"),
        "map" => Some("map"),
        _ => None,
    }
}

/// `ntuple(f, Val(N))`, `ntuple(f, N)` with `N` known, and `map(f, t...)` of tuples of one length: calls of `f` that
/// [`specialise`] writes out one by one (Zig's `inline for`). The argument kinds of each call.
pub fn unroll_args(it: &Interp, f: &Value, ks: &[Kind], lits: &[Option<Lit>]) -> Option<Vec<Vec<Kind>>> {
    let name = unrolled_name(it, f)?;
    let (fk, xs) = ks.split_first()?;
    tier::callable(*fk)?;
    if name == "map" {
        let ts = xs.iter().map(|x| if matches!(x, Kind::Tuple(_)) { x.elts() } else { None }).collect::<Option<Vec<_>>>()?;
        let n = ts.first()?.len();
        return ts.iter().all(|t| t.len() == n).then(|| (0..n).map(|j| ts.iter().map(|t| t[j]).collect()).collect());
    }
    let [x] = xs else { return None };
    let n = match (x, lits.get(1).copied().flatten()) {
        (_, Some(Lit::Int(n))) => n,
        (Kind::Const(c), _) => match tier::const_value(*c) {
            Value::Val(p) => match *p {
                ValP::Int(n) => n,
                _ => return None,
            },
            _ => return None,
        },
        _ => return None,
    };
    (0..=UNROLL).contains(&n).then(|| vec![vec![Kind::Int]; n as usize])
}

/// A value of compile-time evaluation.
#[derive(Clone)]
enum Cv {
    L(Lit),
    Tuple(Rc<Vec<Cv>>),
    Struct(u32, Rc<Vec<Cv>>),
}

impl Cv {
    fn kind(&self) -> Kind {
        match self {
            Cv::L(l) => lit_kind(*l),
            Cv::Tuple(xs) => tier::tuple_kind(&xs.iter().map(|x| x.kind()).collect::<Vec<_>>()),
            Cv::Struct(def, _) => Kind::Struct(*def),
        }
    }
    fn lit(&self) -> Option<Lit> {
        match self {
            Cv::L(l) => Some(*l),
            _ => None,
        }
    }
    fn bool(&self) -> Option<bool> {
        match self {
            Cv::L(Lit::Bool(b)) => Some(*b),
            _ => None,
        }
    }
}

/// Runs the SSA of functions on known arguments.
struct Eval<'a> {
    jit: &'a mut Jit,
    it: &'a Interp,
    fuel: u32,
    /// Functions of the C library may differ in the last bit where the code will run.
    math: bool,
}

/// The result of calling method `m` of `fid` on known arguments, if the call can be evaluated
/// now.
pub fn eval_call(jit: &mut Jit, it: &Interp, fid: u32, m: u32, args: &[Lit]) -> Option<Lit> {
    if args.iter().any(|l| matches!(l, Lit::Arr(_))) {
        return None;
    }
    let key = (fid, m, args.iter().map(|l| format!("{l:?}")).collect::<Vec<_>>().join(","));
    if let Some(r) = jit.folded.get(&key) {
        return *r;
    }
    if jit.fuel == 0 {
        return None;
    }
    let math = !jit.c_only && !jit.is_aot();
    let start = jit.fuel.min(FUEL);
    let mut e = Eval { jit, it, fuel: start, math };
    let r = e.call(fid, m, args.iter().map(|l| Cv::L(*l)).collect(), 0).and_then(|v| v.lit());
    let used = start - e.fuel;
    jit.fuel = jit.fuel.saturating_sub(used);
    jit.folded.insert(key, r);
    r
}

impl Eval<'_> {
    fn call(&mut self, fid: u32, m: u32, args: Vec<Cv>, depth: u32) -> Option<Cv> {
        if depth > DEPTH {
            return None;
        }
        let lam = tier::lambda_of(self.it, fid, m);
        let f = self.jit.ir_of(self.it, &lam).ok()?;
        if f.inout || f.blocks[0].params.len() != args.len() {
            return None;
        }
        let mut vals: HashMap<V, Cv> = HashMap::new();
        let mut b: B = 0;
        let mut incoming = args;
        loop {
            let blk = &f.blocks[b as usize];
            for (p, a) in blk.params.iter().zip(incoming.drain(..)) {
                vals.insert(*p, a);
            }
            for inst in &blk.insts {
                self.fuel = self.fuel.checked_sub(1)?;
                if let Some(x) = self.inst(&inst.op, &vals, depth)? {
                    vals.insert(inst.dst, x);
                }
            }
            let e = match f.term(b) {
                Term::Unreachable => return None,
                Term::Ret(v, _) => return vals.get(v).cloned(),
                Term::Jump(e) => e,
                Term::Br(c, x, y) => {
                    if vals.get(c)?.bool()? { x } else { y }
                }
            };
            // (a variable unassigned on this path is never used)
            incoming = e.args.iter().map(|a| vals.get(a).cloned().unwrap_or(Cv::L(Lit::Nothing))).collect();
            b = e.to;
        }
    }

    /// `Some(None)`: no value (an undefined variable).
    fn inst(&mut self, op: &Op, vals: &HashMap<V, Cv>, depth: u32) -> Option<Option<Cv>> {
        let get = |v: &V| vals.get(v).cloned();
        let lit = |v: &V| vals.get(v).and_then(|x| x.lit());
        Some(Some(match op {
            Op::Undef => return Some(None),
            Op::Const(Lit::Arr(_)) => return None,
            Op::Const(l) => Cv::L(*l),
            Op::Bin(o, a, b) => Cv::L(fold_bin(*o, lit(a)?, lit(b)?)?),
            Op::Neg(a) => Cv::L(match lit(a)? {
                Lit::Int(i) => Lit::Int(i.wrapping_neg()),
                Lit::Float(x) if !x.is_nan() => Lit::Float(-x),
                _ => return None,
            }),
            Op::Not(a) => Cv::L(Lit::Bool(!get(a)?.bool()?)),
            Op::And(a, b) => Cv::L(Lit::Bool(get(a)?.bool()? & get(b)?.bool()?)),
            Op::Or(a, b) => Cv::L(Lit::Bool(get(a)?.bool()? | get(b)?.bool()?)),
            Op::Select(c, a, b) => {
                if get(c)?.bool()? {
                    get(a)?
                } else {
                    get(b)?
                }
            }
            Op::TypeAssert(a, t) => {
                let x = get(a)?;
                if !self.it.types.subtype(&x.kind().jtype(), t) {
                    return None;
                }
                x
            }
            Op::Check(Check::NotMatrix, _) => Cv::L(Lit::Nothing),
            Op::Check(Check::StepNonzero, a) => match lit(a)? {
                Lit::Int(0) => return None,
                _ => Cv::L(Lit::Nothing),
            },
            Op::Check(Check::FixedIndex(k), a) => match lit(a)? {
                Lit::Int(i) if i >= 1 && i as usize <= k.elts()?.len() => Cv::L(Lit::Nothing),
                _ => return None,
            },
            Op::Check(Check::BroadcastLen, a) => match lit(a)? {
                Lit::Bool(true) => Cv::L(Lit::Nothing),
                _ => return None,
            },
            Op::MkTuple(xs) => Cv::Tuple(Rc::new(xs.iter().map(get).collect::<Option<_>>()?)),
            Op::Part(t, i) => match get(t)? {
                Cv::Tuple(xs) => xs.get(*i as usize)?.clone(),
                _ => return None,
            },
            Op::Index(t, idx) if idx.len() == 1 => match (get(t)?, lit(&idx[0])?) {
                (Cv::Tuple(xs), Lit::Int(i)) if i >= 1 => xs.get(i as usize - 1)?.clone(),
                _ => return None,
            },
            Op::NewStruct(def, xs) => {
                let layout = tier::struct_layout(*def)?;
                let mut out = Vec::new();
                for (x, k) in xs.iter().zip(layout.iter()) {
                    out.push(match (get(x)?, k) {
                        (Cv::L(Lit::Int(i)), Kind::Float) => Cv::L(Lit::Float(i as f64)),
                        (x, k) if x.kind() == *k => x,
                        _ => return None,
                    });
                }
                Cv::Struct(*def, Rc::new(out))
            }
            Op::GetField(o, field) => match get(o)? {
                Cv::Struct(def, xs) => {
                    let i = self.it.types.structs[def as usize].fields.iter().position(|f| f == field)?;
                    xs.get(i)?.clone()
                }
                _ => return None,
            },
            Op::Call { f, args, inout: false, .. } => {
                let xs = args.iter().map(get).collect::<Option<Vec<_>>>()?;
                self.apply(f, xs, depth)?
            }
            Op::CallVal { f, args, inout: false, .. } => {
                let g = match get(f)?.kind() {
                    Kind::Closure(_) => return None,
                    k => tier::callable(k)?,
                };
                let xs = args.iter().map(get).collect::<Option<Vec<_>>>()?;
                self.apply(&g, xs, depth)?
            }
            _ => return None,
        }))
    }

    fn apply(&mut self, f: &Value, xs: Vec<Cv>, depth: u32) -> Option<Cv> {
        let ks: Vec<Kind> = xs.iter().map(|x| x.kind()).collect();
        let lits: Vec<Option<Lit>> = xs.iter().map(|x| x.lit()).collect();
        if let Some(l) = fold_call(self.it, f, &ks, &lits) {
            return Some(Cv::L(l));
        }
        match infer::resolve(self.it, f, &ks).ok()? {
            Target::User { fid, m } => self.call(fid, m, xs, depth + 1),
            Target::Intr(i) => Some(Cv::L(self.intr(i, &lits.into_iter().collect::<Option<Vec<_>>>()?)?)),
            Target::Rt(_) => None,
        }
    }

    fn intr(&self, i: Intr, xs: &[Lit]) -> Option<Lit> {
        let f = |l: Lit| match l {
            Lit::Int(i) => Some(i as f64),
            Lit::Float(x) => Some(x),
            _ => None,
        };
        let out = |x: f64| if x.is_nan() { None } else { Some(Lit::Float(x)) };
        Some(match (i, xs) {
            (Intr::Id, [x]) => *x,
            (Intr::ToFloat, [x]) => return out(f(*x)?),
            (Intr::Sqrt, [x]) if f(*x)? >= 0.0 => return out(f(*x)?.sqrt()),
            (Intr::Abs, [Lit::Int(i)]) => Lit::Int(i.wrapping_abs()),
            (Intr::Abs, [Lit::Float(x)]) => return out(x.abs()),
            (Intr::Abs2, [Lit::Int(i)]) => Lit::Int(i.wrapping_mul(*i)),
            (Intr::Abs2, [Lit::Float(x)]) => return out(x * x),
            (Intr::Bits(op), [Lit::Int(x), Lit::Int(y)]) => Lit::Int(match op {
                0 => x & y,
                1 => x | y,
                2 => x ^ y,
                // (other shifts: at run time)
                3 if (0..64).contains(y) => x << y,
                4 if (0..64).contains(y) => x >> y,
                5 if (0..64).contains(y) => ((*x as u64) >> y) as i64,
                _ => return None,
            }),
            (Intr::IsEven, [Lit::Int(i)]) => Lit::Bool(i & 1 == 0),
            (Intr::IsOdd, [Lit::Int(i)]) => Lit::Bool(i & 1 == 1),
            (Intr::MinMax(max), [Lit::Int(a), Lit::Int(b)]) => Lit::Int(if max { *a.max(b) } else { *a.min(b) }),
            (Intr::MinMax(max), [a, b]) => {
                let (x, y) = (f(*a)?, f(*b)?);
                // (equal or NaN: signs and bits matter)
                if x < y {
                    Lit::Float(if max { y } else { x })
                } else if y < x {
                    Lit::Float(if max { x } else { y })
                } else {
                    return None;
                }
            }
            (Intr::Math1(k), [x]) if self.math => return out((tuar_vm::builtins::MATH1[k].1)(f(*x)?)),
            _ => return None,
        })
    }
}

// -------------------------------------------------------------------------------- specialisation

/// Is the operation free of effects, so that a known result replaces it?
fn replaceable(op: &Op) -> bool {
    matches!(
        op,
        Op::Bin(..) | Op::Neg(_) | Op::Cut(_) | Op::Not(_) | Op::And(..) | Op::Or(..) | Op::Select(..) | Op::Len(_) | Op::InBounds(..) | Op::Elt(..) | Op::Index(..) | Op::TypeAssert(..) | Op::Part(..) | Op::GetField(..)
    )
}

/// What `specialise` gives: the function, its types and its call targets.
pub type Specialised = (Func, Vec<Ty>, Vec<Option<Target>>);

/// Rewrite `f` with what inference found out about this specialisation (see the module
/// documentation). `None`: nothing to do. `fold`: use known values (inference must be complete:
/// while the result of some call is still unknown, so are the values that depend on it).
pub fn specialise(it: &Interp, f: &Func, t: &Typed, fold: bool) -> IResult<Option<Specialised>> {
    let cst = |v: V| if fold { t.cst.get(v as usize).copied().unwrap_or_default() } else { Cst::Var };
    let known = |inst: &Inst| -> Option<Lit> {
        let Cst::Lit(l) = cst(inst.dst) else { return None };
        // (arrays stay where they are defined)
        let folded = match &inst.op {
            Op::Call { site, .. } | Op::CallVal { site, .. } => t.targets.get(*site as usize).copied().flatten().is_none(),
            op => replaceable(op),
        };
        (folded && !matches!(l, Lit::Arr(_))).then_some(l)
    };
    let cond = |c: &V| match cst(*c) {
        Cst::Lit(Lit::Bool(b)) => Some(b),
        _ => None,
    };
    let tuple = |v: V| matches!(t.tys.get(v as usize), Some(Ty::K(Kind::Tuple(_))));
    let unrolled = |i: &Inst| match &i.op {
        Op::Call { f: g, site, inout: false, .. } => unrolled_name(it, g).is_some() && t.targets.get(*site as usize).copied().flatten().is_none() && tuple(i.dst),
        _ => false,
    };
    let fixed = |v: V| matches!(t.tys.get(v as usize), Some(Ty::K(Kind::SArr(_))));
    // `nt.a` of a named tuple: an element; `merge` of named tuples and `NamedTuple{names}(t)`:
    // a new one from elements (`infer::named_plan`)
    let named = |i: &Inst| match &i.op {
        Op::GetField(o, _) => matches!(t.tys.get(*o as usize), Some(Ty::K(Kind::NTuple(_)))),
        // `nt[:a]`
        Op::Index(o, idx) => match (t.tys.get(*o as usize), &idx[..]) {
            (Some(Ty::K(Kind::NTuple(_))), [k]) => matches!(t.tys.get(*k as usize), Some(Ty::K(Kind::Const(_)))),
            _ => false,
        },
        Op::Call { f: g, args, site, inout: false, .. } => {
            t.targets.get(*site as usize).copied().flatten().is_none()
                && matches!(t.tys.get(i.dst as usize), Some(Ty::K(Kind::NTuple(_))))
                && args.iter().map(|a| match t.tys.get(*a as usize) {
                    Some(Ty::K(k)) => Some(*k),
                    _ => None,
                }).collect::<Option<Vec<_>>>().is_some_and(|ks| infer::named_plan(it, g, &ks).is_some())
        }
        _ => false,
    };
    // `sum(t)` of a tuple of numbers
    let tuple_sum = |i: &Inst| match &i.op {
        Op::Call { name, args, site, inout: false, .. } if matches!(&**name, "sum" | "prod") && matches!(t.targets.get(*site as usize).copied().flatten(), Some(Target::Rt(_))) => {
            matches!(&args[..], [a] if matches!(t.tys.get(*a as usize), Some(Ty::K(k)) if infer::uniform_scalar(*k).is_some()))
        }
        _ => false,
    };
    let tuple_eq = |i: &Inst| match &i.op {
        Op::Bin(op, a, b) => matches!((t.tys.get(*a as usize), t.tys.get(*b as usize)), (Some(Ty::K(x)), Some(Ty::K(y))) if infer::tuples_compare(*op, *x, *y)),
        _ => false,
    };
    let on_fixed = |i: &Inst| fixed(i.dst) || i.op.operands().into_iter().any(fixed) || tuple_sum(i) || tuple_eq(i);
    // `t[i]` of a tuple whose index is not known when the code is built (`free`, as opposed to an
    // index that may still turn out to be constant)
    let free = |i: &Inst| match &i.op {
        Op::Index(_, idx) => fold && idx.len() == 1 && !matches!(t.cst.get(idx[0] as usize), Some(Cst::Lit(_)) | None),
        _ => false,
    };
    // `x.name` meaning `getproperty(x, :name)` (`infer::derived_property`)
    // (needs only the object's type, so also while other values are still unknown)
    let derived = |i: &Inst| match &i.op {
        Op::GetField(o, fld) => match t.tys.get(*o as usize) {
            Some(Ty::K(Kind::Struct(def))) => infer::derived_property(it, *def, fld).is_some(),
            Some(Ty::K(k)) => infer::struct_parts(*k).is_some_and(|(def, _)| infer::derived_property(it, def, fld).is_some()),
            _ => false,
        },
        _ => false,
    };
    // `first(t)`, `Base.tail(t)`, `getfield(s, :f)`, ... (`infer::tuple_plan`)
    let planned = |i: &Inst| match &i.op {
        Op::Call { f: g, args, site, inout: false, .. } if t.targets.get(*site as usize).copied().flatten().is_none() => {
            let ks = args.iter().map(|a| match t.tys.get(*a as usize) {
                Some(Ty::K(k)) => Some(*k),
                _ => None,
            }).collect::<Option<Vec<_>>>()?;
            infer::tuple_plan(it, g, &ks)
        }
        _ => None,
    };
    let work = f.rpo.iter().any(|&b| {
        f.blocks[b as usize].insts.iter().any(|i| {
            matches!(i.op, Op::CallVal { .. } | Op::BcastVal { .. } | Op::MkClosure(..)) || known(i).is_some() || unrolled(i) || matches!(i.op, Op::Len(a) | Op::Elt(a, _) if tuple(a)) || matches!(i.op, Op::Index(a, _) if tuple(a)) && free(i) || on_fixed(i) || derived(i) || named(i) || planned(i).is_some()
        })
            || matches!(f.term(b), Term::Br(c, ..) if cond(c).is_some())
    });
    if !work {
        return Ok(None);
    }
    let mut s = Spec { it, f: f.clone(), tys: t.tys.clone(), targets: t.targets.clone(), closures: HashMap::new(), parts: HashMap::new(), entry: Vec::new() };
    // known branches
    let mut pruned = false;
    for &b in &f.rpo {
        if let Term::Br(c, x, y) = f.term(b) {
            if let Some(v) = cond(c) {
                s.f.blocks[b as usize].term = Some(Term::Jump(if v { x.clone() } else { y.clone() }));
                pruned = true;
            }
        }
    }
    s.f.compute_rpo();
    let live: std::collections::HashSet<B> = s.f.rpo.iter().copied().collect();
    for (b, blk) in s.f.blocks.iter_mut().enumerate() {
        if !live.contains(&(b as B)) {
            *blk = Block { params: vec![], insts: vec![], term: Some(Term::Unreachable) };
        }
    }
    // known values: operations become constants; block parameters, and results of calls that
    // have to run anyway, get one for their uses
    let scalar = |v: V| match cst(v) {
        Cst::Lit(l @ (Lit::Int(_) | Lit::Float(_) | Lit::Bool(_))) => Some(l),
        _ => None,
    };
    let used = uses(&s.f);
    let scalar = |v: V| if used[v as usize] { scalar(v) } else { None };
    let mut subst = HashMap::new();
    for &b in &s.f.rpo.clone() {
        let mut insts = std::mem::take(&mut s.f.blocks[b as usize].insts);
        let mut out = Vec::with_capacity(insts.len());
        for p in s.f.blocks[b as usize].params.clone() {
            if let (Some(l), true) = (scalar(p), b != 0) {
                let d = s.val(lit_kind(l));
                out.push(Inst { x0: insts.first().and_then(|i| i.x0), ..Inst::new(d, Op::Const(l), 0) });
                subst.insert(p, d);
            }
        }
        for mut inst in insts.drain(..) {
            let mut after = None;
            if let Some(l) = known(&inst) {
                inst.op = Op::Const(l);
            } else if let Op::MkClosure(_, xs) = &inst.op {
                s.closures.insert(inst.dst, xs.clone());
            } else if let (Op::Call { inout: false, .. } | Op::CallVal { .. }, Some(l)) = (&inst.op, scalar(inst.dst)) {
                let d = s.val(lit_kind(l));
                subst.insert(inst.dst, d);
                after = Some(Inst { x0: inst.x0, ..Inst::new(d, Op::Const(l), inst.line) });
            }
            out.push(inst);
            out.extend(after);
        }
        s.f.blocks[b as usize].insts = out;
    }
    crate::ad::apply_subst(&mut s.f, &subst);
    if pruned {
        crate::ad::remove_trivial_params(&mut s.f);
    }
    // direct calls
    let mut loops = Vec::new();
    // in-out calls of a value: arguments the callee does not hand back, and their finals
    let mut not_back: HashMap<(V, u32), V> = HashMap::new();
    let mut fin_subst: HashMap<V, V> = HashMap::new();
    for &b in &s.f.rpo.clone() {
        let insts = std::mem::take(&mut s.f.blocks[b as usize].insts);
        let mut out = Vec::with_capacity(insts.len());
        for inst in insts {
            match inst.op {
                Op::GetField(o, ref fld) if derived(&inst) => {
                    let ok = s.kind(o).expect("inferred");
                    let def = match ok {
                        Kind::Struct(def) => def,
                        k => infer::struct_parts(k).expect("struct").0,
                    };
                    let (g, sk) = infer::derived_property(it, def, fld).expect("derived");
                    let Kind::Const(id) = sk else { unreachable!() };
                    let sv = s.emit(&mut out, &inst, Op::Const(Lit::Const(id)), sk);
                    let target = infer::resolve(it, &g, &[ok, sk])?;
                    let site = s.f.ncalls;
                    s.f.ncalls += 1;
                    s.targets.push(Some(target));
                    let name = s.name(&g);
                    let mut i = inst.clone();
                    i.op = Op::Call { f: g, name, args: vec![o, sv], site, inout: false };
                    out.push(i);
                }
                Op::Index(o, ref idx) if named(&inst) => {
                    let (Some(Kind::NTuple(id)), Some(Kind::Const(c))) = (s.kind(o), s.kind(idx[0])) else { unreachable!() };
                    let Value::Sym(fld) = tier::const_value(c) else { unreachable!() };
                    let j = tier::ntuple_parts(id).0.iter().position(|n| *n == fld).expect("inferred field");
                    let mut i = inst.clone();
                    i.op = Op::Part(o, j as u32);
                    out.push(i);
                }
                Op::GetField(o, ref fld) if named(&inst) => {
                    let Some(Kind::NTuple(id)) = s.kind(o) else { unreachable!() };
                    let j = tier::ntuple_parts(id).0.iter().position(|n| n == fld).expect("inferred field");
                    let mut i = inst.clone();
                    i.op = Op::Part(o, j as u32);
                    out.push(i);
                }
                Op::Call { ref args, inout: false, site, .. } if t.targets.get(site as usize).copied().flatten().is_none() && planned(&inst).is_some() => {
                    let (plan, _) = planned(&inst).unwrap();
                    let mut i = inst.clone();
                    i.op = s.plan_op(&mut out, &inst, plan, args)?;
                    out.push(i);
                }
                Op::Call { f: ref g, ref args, .. } if named(&inst) => {
                    let ks: Vec<Kind> = args.iter().map(|a| s.kind(*a).expect("inferred")).collect();
                    let (names, from) = infer::named_plan(it, g, &ks).expect("named");
                    let mut xs = Vec::with_capacity(from.len());
                    for (a, j, k) in from {
                        xs.push(s.emit(&mut out, &inst, Op::Part(args[a], j), k));
                    }
                    let mut i = inst.clone();
                    i.op = Op::MkNamed(Rc::from(names), xs);
                    out.push(i);
                }
                // (code not reached by inference)
                Op::CallVal { f: g, .. } | Op::BcastVal { f: g, .. } if !fold && (s.kind(g).is_none() || !t.reach.get(b as usize).copied().unwrap_or(true)) => out.push(inst),
                // (inference is complete and gives the function no value: after a call that always
                // raises, so this does not run)
                Op::CallVal { f: g, .. } | Op::BcastVal { f: g, .. } if s.kind(g).is_none() => {
                    s.f.blocks[b as usize].term = Some(Term::Unreachable);
                    break;
                }
                // `(o::T)(x...)`: the call method (`#functor`), the object first
                Op::CallVal { f: g, ref args, .. } if matches!(s.kind(g), Some(Kind::Struct(_) | Kind::Rec(_) | Kind::MRef(_))) => {
                    let Some(fv @ Value::Func(_)) = it.global_value("#functor").cloned() else { return bail("call of a struct that has no call method") };
                    let name = s.name(&fv);
                    let Op::CallVal { site, .. } = inst.op else { unreachable!() };
                    let mut i = inst.clone();
                    i.op = Op::Call { f: fv, name, args: std::iter::once(g).chain(args.iter().copied()).collect(), site, inout: false };
                    out.push(i);
                }
                Op::CallVal { f: g, ref args, site, inout } => {
                    let (mut fv, mut xs) = (s.callee(g)?, args.clone());
                    // (`op(x, y)` with `op` an operator)
                    let ks = args.iter().map(|a| s.kind(*a)).collect::<Option<Vec<_>>>();
                    if let (false, Some((plan, _))) = (inout, ks.and_then(|ks| infer::tuple_plan(it, &fv, &ks))) {
                        let mut i = inst.clone();
                        i.op = s.plan_op(&mut out, &inst, plan, args)?;
                        out.push(i);
                        continue;
                    }
                    if inout {
                        fv = infer::inout_callee(it, fv)?;
                    }
                    // `p!(x, ...)`: the finals of the arguments the callee does not hand back are
                    // the arguments themselves
                    let mask = if inout { infer::callee_inout(it, &fv) } else { 0 };
                    if inout {
                        for (k, a) in args.iter().enumerate() {
                            if k >= 64 || mask >> k & 1 == 0 {
                                not_back.insert((inst.dst, k as u32), *a);
                            }
                        }
                    }
                    xs.extend(s.captured(g, &inst, &mut out));
                    let name = s.name(&fv);
                    let mut i = inst.clone();
                    i.op = Op::Call { f: fv, name, args: xs, site, inout: mask != 0 };
                    out.push(i);
                }
                Op::FinalAt(c, k) if not_back.contains_key(&(c, k)) => {
                    fin_subst.insert(inst.dst, not_back[&(c, k)]);
                }
                Op::BcastVal { f: g, ref args, .. } => {
                    let fv = s.callee(g)?;
                    let mut i = inst.clone();
                    if matches!(fv, Value::Closure(_)) {
                        let caps = s.captured(g, &inst, &mut out);
                        let name = s.name(&fv);
                        // a placeholder, expanded below
                        i.op = Op::Call { f: fv, name, args: args.iter().copied().chain(caps).collect(), site: u32::MAX, inout: false };
                        loops.push((b, i.dst, args.len()));
                    } else {
                        i.op = Op::Bcast { f: fv, op: None, args: args.clone() };
                    }
                    out.push(i);
                }
                // `ntuple`, `map` over a tuple: one call per element
                Op::Call { ref args, .. } if unrolled(&inst) && s.kind(args[0]).is_some() => {
                    let Op::Call { f: ref h, .. } = inst.op else { unreachable!() };
                    let is_map = unrolled_name(it, h) == Some("map");
                    let (g, srcs) = (args[0], args[1..].to_vec());
                    let rets = s.kind(inst.dst).and_then(Kind::elts).expect("tuple");
                    let fv = s.callee(g)?;
                    let caps = s.captured(g, &inst, &mut out);
                    let name = s.name(&fv);
                    let mut xs = Vec::with_capacity(rets.len());
                    for (j, rk) in rets.iter().enumerate() {
                        let mut cargs: Vec<V> = Vec::with_capacity(srcs.len() + caps.len());
                        if is_map {
                            for src in &srcs {
                                let ek = s.kind(*src).and_then(Kind::elts).expect("tuple")[j];
                                cargs.push(s.emit(&mut out, &inst, Op::Part(*src, j as u32), ek));
                            }
                        } else {
                            cargs.push(s.emit(&mut out, &inst, Op::Const(Lit::Int(j as i64 + 1)), Kind::Int));
                        }
                        cargs.extend(caps.iter().copied());
                        let cks: Vec<Kind> = cargs.iter().map(|a| s.kind(*a).expect("inferred")).collect();
                        if let Some((plan, _)) = infer::tuple_plan(it, &fv, &cks) {
                            let op = s.plan_op(&mut out, &inst, plan, &cargs)?;
                            xs.push(s.emit(&mut out, &inst, op, *rk));
                            continue;
                        }
                        let target = infer::resolve(it, &fv, &cks)?;
                        let site = s.f.ncalls;
                        s.f.ncalls += 1;
                        s.targets.push(Some(target));
                        xs.push(s.emit(&mut out, &inst, Op::Call { f: fv.clone(), name: name.clone(), args: cargs, site, inout: false }, *rk));
                    }
                    let mut i = inst.clone();
                    i.op = Op::MkTuple(xs);
                    out.push(i);
                }
                // a loop over a tuple
                Op::Len(a) if matches!(s.kind(a), Some(Kind::Tuple(_))) => {
                    let n = s.kind(a).and_then(Kind::elts).unwrap().len();
                    let mut i = inst.clone();
                    i.op = Op::Const(Lit::Int(n as i64));
                    out.push(i);
                }
                Op::Elt(a, ref idx) | Op::Index(a, ref idx) if matches!(s.kind(a), Some(Kind::Tuple(_))) && idx.len() == 1 && (matches!(inst.op, Op::Elt(..)) || free(&inst)) => {
                    let k = s.kind(a).unwrap();
                    let n = k.elts().unwrap().len() as u32;
                    let mut i = inst.clone();
                    match cst(idx[0]) {
                        Cst::Lit(Lit::Int(j)) if (1..=n as i64).contains(&j) => i.op = Op::Part(a, (j - 1) as u32),
                        _ => {
                            // in bounds: compare the index with 1, ..., n - 1
                            let Some(e) = infer::uniform_scalar(k) else { return bail("tuple index that is not a constant") };
                            if matches!(inst.op, Op::Index(..)) {
                                s.emit(&mut out, &inst, Op::Check(Check::FixedIndex(k), idx[0]), Kind::Nothing);
                            }
                            i.op = Op::Part(a, n - 1);
                            for j in (0..n - 1).rev() {
                                let acc = s.emit(&mut out, &inst, std::mem::replace(&mut i.op, Op::Undef), e);
                                let p = s.emit(&mut out, &inst, Op::Part(a, j), e);
                                let c = s.emit(&mut out, &inst, Op::Const(Lit::Int(j as i64 + 1)), Kind::Int);
                                let eq = s.emit(&mut out, &inst, Op::Bin(BinOp::Eq, idx[0], c), Kind::Bool);
                                i.op = Op::Select(eq, p, acc);
                            }
                        }
                    }
                    out.push(i);
                }
                // operations on fixed-size arrays: operations on their elements
                _ if on_fixed(&inst) && fold => match s.fixed_op(&mut out, &inst, &cst)? {
                    Some(op) => {
                        let mut i = inst.clone();
                        i.op = op;
                        out.push(i);
                    }
                    None => out.push(inst),
                },
                _ => out.push(inst),
            }
        }
        s.f.blocks[b as usize].insts = out;
    }
    crate::ad::apply_subst(&mut s.f, &fin_subst);
    let entry = std::mem::take(&mut s.entry);
    s.f.blocks[0].insts.splice(0..0, entry);
    for (b, dst, n) in loops.into_iter().rev() {
        s.broadcast_loop(b, dst, n)?;
    }
    s.f.compute_rpo();
    s.remove_unused();
    Ok(Some((s.f, s.tys, s.targets)))
}

/// Which values are used.
pub fn uses(f: &Func) -> Vec<bool> {
    let mut used = vec![false; f.nvals as usize];
    for &b in &f.rpo {
        for i in &f.blocks[b as usize].insts {
            for v in i.op.operands() {
                used[v as usize] = true;
            }
            if let Op::NewVec { like, .. } = i.op {
                used[like as usize] = true;
            }
            if let Some(x) = i.x0 {
                used[x as usize] = true;
            }
        }
        let t = f.term(b);
        for v in t.uses() {
            used[v as usize] = true;
        }
        for e in t.edges() {
            for v in &e.args {
                used[*v as usize] = true;
            }
        }
    }
    used
}

struct Spec<'a> {
    it: &'a Interp,
    f: Func,
    tys: Vec<Ty>,
    targets: Vec<Option<Target>>,
    /// Closures made here: their captured values.
    closures: HashMap<V, Vec<V>>,
    /// Captured values of closures passed as arguments, taken out once, at the start.
    parts: HashMap<V, Vec<V>>,
    entry: Vec<Inst>,
}

impl Spec<'_> {
    fn kind(&self, v: V) -> Option<Kind> {
        match self.tys.get(v as usize) {
            Some(Ty::K(k)) => Some(*k),
            _ => None,
        }
    }

    fn callee(&self, g: V) -> IResult<Value> {
        match self.kind(g).and_then(tier::callable) {
            Some(v) => Ok(v),
            None => bail(format!("call of a value that is not a function ({})", self.kind(g).map_or("not known".to_string(), |k| k.name().to_string()))),
        }
    }

    fn name(&self, f: &Value) -> tuar_vm::value::Sym {
        match f {
            Value::Func(fid) => self.it.fns[*fid as usize].name.clone(),
            Value::Closure(c) => c.lambda.name.clone(),
            Value::Type(t) => Rc::from(self.it.types.type_name(t)),
            _ => Rc::from("?"),
        }
    }

    fn val(&mut self, k: Kind) -> V {
        self.tys.push(Ty::K(k));
        self.f.new_val(None)
    }

    /// A new instruction before `at` (same line and in-out context).
    fn emit(&mut self, out: &mut Vec<Inst>, at: &Inst, op: Op, k: Kind) -> V {
        let d = self.val(k);
        let mut i = Inst::new(d, op, at.line);
        i.x0 = at.x0;
        out.push(i);
        d
    }

    /// The elements of fixed-size array (or tuple) `a`.
    fn elements(&mut self, out: &mut Vec<Inst>, at: &Inst, a: V) -> Vec<V> {
        let elts = self.kind(a).and_then(Kind::elts).expect("fixed-size array");
        (0..elts.len()).map(|j| self.emit(out, at, Op::Part(a, j as u32), elts[j])).collect()
    }

    fn int(&mut self, out: &mut Vec<Inst>, at: &Inst, i: i64) -> V {
        self.emit(out, at, Op::Const(Lit::Int(i)), Kind::Int)
    }

    /// The operation that carries out `plan` for a call at `at` with arguments `args`.
    fn plan_op(&mut self, out: &mut Vec<Inst>, at: &Inst, plan: infer::TuplePlan, args: &[V]) -> IResult<Op> {
        use infer::TuplePlan::*;
        Ok(match plan {
            Part(a, j) => Op::Part(args[a], j),
            Field(a, fld) => Op::GetField(args[a], fld),
            Sub(a, js) => {
                let es = self.kind(args[a]).expect("inferred").elts().expect("tuple");
                Op::MkTuple(js.iter().map(|j| self.emit(out, at, Op::Part(args[a], *j), es[*j as usize])).collect())
            }
            Bin(op) => Op::Bin(op, args[0], args[1]),
            // the remainder, moved to the sign of `y`
            Mod => {
                let r = self.bin(out, at, BinOp::Rem, args[0], args[1])?;
                let zero = self.int(out, at, 0);
                let some = self.bin(out, at, BinOp::Ne, r, zero)?;
                let rneg = self.bin(out, at, BinOp::Lt, r, zero)?;
                let yneg = self.bin(out, at, BinOp::Lt, args[1], zero)?;
                let differ = self.emit(out, at, Op::Select(rneg, yneg, rneg), Kind::Bool);
                let either = self.emit(out, at, Op::Or(rneg, yneg), Kind::Bool);
                let same = self.emit(out, at, Op::Not(differ), Kind::Bool);
                let off = self.emit(out, at, Op::And(either, same), Kind::Bool);
                let off = self.emit(out, at, Op::And(off, some), Kind::Bool);
                let moved = self.bin(out, at, BinOp::Add, r, args[1])?;
                Op::Select(off, moved, r)
            }
            Fill(one, k, from) => {
                let l = if k == Kind::Float { Lit::Float(one as i64 as f64) } else { Lit::Int(one as i64) };
                let v = self.emit(out, at, Op::Const(l), k);
                Op::Fill(v, args[from..].to_vec())
            }
        })
    }

    /// `a op b` on scalars.
    fn bin(&mut self, out: &mut Vec<Inst>, at: &Inst, op: BinOp, a: V, b: V) -> IResult<V> {
        let (x, y) = (self.kind(a).expect("inferred"), self.kind(b).expect("inferred"));
        let Some(k) = infer::bin_kind(op, x, y) else { return bail(format!("operator {} on {} and {}", op.name(), x.name(), y.name())) };
        Ok(self.emit(out, at, Op::Bin(op, a, b), k))
    }

    /// A call of `fv` resolved from the argument kinds (a new call site).
    fn call(&mut self, fv: &Value, args: Vec<V>) -> IResult<Op> {
        let ks: Vec<Kind> = args.iter().map(|a| self.kind(*a).expect("inferred")).collect();
        let target = infer::resolve(self.it, fv, &ks)?;
        let site = self.f.ncalls;
        self.f.ncalls += 1;
        self.targets.push(Some(target));
        Ok(Op::Call { f: fv.clone(), name: self.name(fv), args, site, inout: false })
    }

    /// An operation on fixed-size arrays (inferred: `infer::fixed_bin_kind` and others) as
    /// operations on their elements: the operation that replaces `at`'s, the others emitted
    /// before it. `None`: `at` stays (a call of a user function, the runtime's `norm` of integers).
    fn fixed_op(&mut self, out: &mut Vec<Inst>, at: &Inst, cst: &dyn Fn(V) -> Cst) -> IResult<Option<Op>> {
        let fx = |s: &Self, v: V| s.kind(v).and_then(infer::fixed);
        let id = match self.kind(at.dst) {
            Some(Kind::SArr(id)) => Some(id),
            _ => None,
        };
        // a scalar result `v` (the type assertion is the identity)
        let scalar = |s: &Self, v: V| Op::TypeAssert(v, s.kind(v).expect("inferred").jtype());
        Ok(Some(match &at.op {
            Op::Call { f, args, site, inout: false, .. } if self.targets.get(*site as usize).copied().flatten().is_none() => {
                if id.is_none() || !matches!(f, Value::Type(t) if matches!(**t, Type::SArr(..))) {
                    return Ok(None);
                }
                let xs = match &args[..] {
                    [t] if matches!(self.kind(*t), Some(Kind::Tuple(_))) => self.elements(out, at, *t),
                    _ => args.clone(),
                };
                Op::MkFixed(id.unwrap(), xs)
            }
            Op::Call { f: Value::Func(fid), args, site, inout: false, .. } if matches!(self.targets.get(*site as usize).copied().flatten(), Some(Target::Rt(_))) => {
                let name = self.it.fns[*fid as usize].name.clone();
                match (&*name, &args[..]) {
                    ("sum" | "prod", [a]) if fx(self, *a).is_some() || self.kind(*a).and_then(infer::uniform_scalar).is_some() => {
                        let op = if &*name == "sum" { BinOp::Add } else { BinOp::Mul };
                        let ps = self.elements(out, at, *a);
                        let mut acc = ps[0];
                        for p in &ps[1..] {
                            acc = self.bin(out, at, op, acc, *p)?;
                        }
                        scalar(self, acc)
                    }
                    ("dot", [a, b]) if fx(self, *a).is_some() && fx(self, *b).is_some() => {
                        let (ps, qs) = (self.elements(out, at, *a), self.elements(out, at, *b));
                        let mut acc = self.bin(out, at, BinOp::Mul, ps[0], qs[0])?;
                        for (p, q) in ps[1..].iter().zip(&qs[1..]) {
                            let m = self.bin(out, at, BinOp::Mul, *p, *q)?;
                            acc = self.bin(out, at, BinOp::Add, acc, m)?;
                        }
                        scalar(self, acc)
                    }
                    ("norm", [a]) if fx(self, *a).is_some_and(|(_, e)| e == Kind::Float) => {
                        let ps = self.elements(out, at, *a);
                        let mut acc = self.bin(out, at, BinOp::Mul, ps[0], ps[0])?;
                        for p in &ps[1..] {
                            let m = self.bin(out, at, BinOp::Mul, *p, *p)?;
                            acc = self.bin(out, at, BinOp::Add, acc, m)?;
                        }
                        let Some(sqrt) = self.it.builtin_id("sqrt") else { return Ok(None) };
                        self.call(&Value::Func(sqrt), vec![acc])?
                    }
                    _ => return Ok(None),
                }
            }
            Op::Bin(op, a, b) if id.is_some() => {
                let (fa, fb) = (fx(self, *a), fx(self, *b));
                let xs = match (fa, fb) {
                    (Some((d, _)), Some((d2, _))) if *op == BinOp::Mul => {
                        // (m, k) * (k) or (k, n), each element a sum in order
                        let (m, k) = (d[0], d[1]);
                        let n = if d2.len() == 1 { 1 } else { d2[1] };
                        let (ps, qs) = (self.elements(out, at, *a), self.elements(out, at, *b));
                        let mut xs = Vec::with_capacity(m * n);
                        for j in 0..n {
                            for i in 0..m {
                                let mut acc = self.bin(out, at, BinOp::Mul, ps[i], qs[j * k])?;
                                for l in 1..k {
                                    let p = self.bin(out, at, BinOp::Mul, ps[i + l * m], qs[l + j * k])?;
                                    acc = self.bin(out, at, BinOp::Add, acc, p)?;
                                }
                                xs.push(acc);
                            }
                        }
                        xs
                    }
                    (Some(_), Some(_)) => {
                        let (ps, qs) = (self.elements(out, at, *a), self.elements(out, at, *b));
                        ps.iter().zip(&qs).map(|(p, q)| self.bin(out, at, *op, *p, *q)).collect::<IResult<_>>()?
                    }
                    (None, Some(_)) => {
                        let qs = self.elements(out, at, *b);
                        qs.iter().map(|q| self.bin(out, at, *op, *a, *q)).collect::<IResult<_>>()?
                    }
                    (Some(_), None) => {
                        let ps = self.elements(out, at, *a);
                        ps.iter().map(|p| self.bin(out, at, *op, *p, *b)).collect::<IResult<_>>()?
                    }
                    (None, None) => return Ok(None),
                };
                Op::MkFixed(id.unwrap(), xs)
            }
            Op::Bin(op @ (BinOp::Eq | BinOp::Ne), a, b) if fx(self, *a).is_some() && fx(self, *b).is_some() || self.kind(*a).zip(self.kind(*b)).is_some_and(|(x, y)| infer::tuples_compare(*op, x, y)) => {
                let (ps, qs) = (self.elements(out, at, *a), self.elements(out, at, *b));
                let mut acc = self.bin(out, at, BinOp::Eq, ps[0], qs[0])?;
                for (p, q) in ps[1..].iter().zip(&qs[1..]) {
                    let e = self.bin(out, at, BinOp::Eq, *p, *q)?;
                    acc = self.emit(out, at, Op::And(acc, e), Kind::Bool);
                }
                if *op == BinOp::Ne { Op::Not(acc) } else { scalar(self, acc) }
            }
            Op::Neg(a) if id.is_some() => {
                let ps = self.elements(out, at, *a);
                let k = infer::fixed(self.kind(*a).unwrap()).unwrap().1;
                let xs = ps.iter().map(|p| self.emit(out, at, Op::Neg(*p), k)).collect();
                Op::MkFixed(id.unwrap(), xs)
            }
            Op::Bcast { f, op, args } if id.is_some() => {
                let n = self.kind(at.dst).and_then(Kind::elts).unwrap().len();
                let ek = infer::fixed(self.kind(at.dst).unwrap()).unwrap().1;
                let parts: Vec<Option<Vec<V>>> = args.iter().map(|a| fx(self, *a).is_some().then(|| self.elements(out, at, *a))).collect();
                let mut xs = Vec::with_capacity(n);
                for j in 0..n {
                    let ys: Vec<V> = args.iter().zip(&parts).map(|(a, p)| p.as_ref().map_or(*a, |p| p[j])).collect();
                    xs.push(match (op, &ys[..]) {
                        (Some(o), [x, y]) => self.bin(out, at, *o, *x, *y)?,
                        (Some(o), _) => return bail(format!("broadcast {} of {} arguments", o.name(), ys.len())),
                        (None, _) => {
                            let call = self.call(f, ys)?;
                            self.emit(out, at, call, ek)
                        }
                    });
                }
                Op::MkFixed(id.unwrap(), xs)
            }
            Op::Len(a) if fx(self, *a).is_some() => Op::Const(Lit::Int(self.kind(*a).and_then(Kind::elts).unwrap().len() as i64)),
            Op::Elt(a, idx) | Op::Index(a, idx) if fx(self, *a).is_some() => {
                let (d, e) = fx(self, *a).unwrap();
                let n = d.iter().product::<usize>() as i64;
                let lit = |v: V| match cst(v) {
                    Cst::Lit(Lit::Int(i)) => Some(i),
                    _ => None,
                };
                let j = match &idx[..] {
                    [i] => lit(*i),
                    [i, j] if d.len() == 2 => lit(*i).zip(lit(*j)).filter(|(i, _)| (1..=d[0] as i64).contains(i)).map(|(i, j)| i + (j - 1) * d[0] as i64),
                    _ => None,
                };
                match j {
                    Some(j) if (1..=n).contains(&j) => Op::Part(*a, (j - 1) as u32),
                    // (two indices that may be out of bounds: the runtime's error names both)
                    _ if matches!(at.op, Op::Elt(..)) || n > 0 && idx.len() == 1 && self.kind(idx[0]) == Some(Kind::Int) => {
                        if matches!(at.op, Op::Index(..)) {
                            let k = self.kind(*a).expect("inferred");
                            self.emit(out, at, Op::Check(Check::FixedIndex(k), idx[0]), Kind::Nothing);
                        }
                        // in bounds: compare the linear index with 1, ..., n - 1
                        let lin = match &idx[..] {
                            [i] => *i,
                            [i, j] => {
                                let one = self.int(out, at, 1);
                                let m = self.int(out, at, d[0] as i64);
                                let j1 = self.bin(out, at, BinOp::Sub, *j, one)?;
                                let jm = self.bin(out, at, BinOp::Mul, j1, m)?;
                                self.bin(out, at, BinOp::Add, *i, jm)?
                            }
                            _ => return bail("indexing a fixed-size array"),
                        };
                        let mut op = Op::Part(*a, n as u32 - 1);
                        for j in (0..n as u32 - 1).rev() {
                            let acc = self.emit(out, at, op, e);
                            let p = self.emit(out, at, Op::Part(*a, j), e);
                            let c = self.int(out, at, j as i64 + 1);
                            let eq = self.emit(out, at, Op::Bin(BinOp::Eq, lin, c), Kind::Bool);
                            op = Op::Select(eq, p, acc);
                        }
                        op
                    }
                    // the runtime checks the bounds
                    _ => {
                        let Some(g) = self.it.builtin_id("#getindex") else { return bail("#getindex") };
                        let mut args = vec![*a];
                        args.extend(idx.iter().copied());
                        self.call(&Value::Func(g), args)?
                    }
                }
            }
            Op::InBounds(a, rs) if fx(self, *a).is_some() => {
                let (d, _) = fx(self, *a).unwrap();
                let bounds: Vec<usize> = if rs.len() == 1 { vec![d.iter().product()] } else { d.to_vec() };
                if bounds.len() != rs.len() {
                    return bail("indexing a fixed-size array");
                }
                let one = self.int(out, at, 1);
                let mut ok: Option<V> = None;
                let mut last = None;
                for ((l, h), b) in rs.iter().zip(&bounds) {
                    let bv = self.int(out, at, *b as i64);
                    let c1 = self.bin(out, at, BinOp::Ge, *l, one)?;
                    let c2 = self.bin(out, at, BinOp::Le, *h, bv)?;
                    let c = self.emit(out, at, Op::And(c1, c2), Kind::Bool);
                    if let Some(p) = last.replace(c) {
                        ok = Some(match ok {
                            Some(o) => self.emit(out, at, Op::And(o, p), Kind::Bool),
                            None => p,
                        });
                    }
                }
                match ok {
                    Some(o) => Op::And(o, last.unwrap()),
                    None => scalar(self, last.unwrap()),
                }
            }
            _ => return Ok(None),
        }))
    }

    /// The values closure `g` captured (none if it is no closure).
    fn captured(&mut self, g: V, at: &Inst, out: &mut Vec<Inst>) -> Vec<V> {
        let Some(Kind::Closure(id)) = self.kind(g) else { return vec![] };
        if let Some(xs) = self.closures.get(&g) {
            return xs.clone();
        }
        if let Some(xs) = self.parts.get(&g) {
            return xs.clone();
        }
        let param = self.f.blocks[0].params.contains(&g);
        let ks = tier::closure_parts(id).1;
        let mut vs = Vec::with_capacity(ks.len());
        for (i, k) in ks.iter().enumerate() {
            let d = self.val(*k);
            let mut inst = Inst::new(d, Op::Part(g, i as u32), at.line);
            if param {
                inst.x0 = if self.f.inout { self.f.blocks[0].params.first().copied() } else { None };
                self.entry.push(inst);
            } else {
                inst.x0 = at.x0;
                out.push(inst);
            }
            vs.push(d);
        }
        if param {
            self.parts.insert(g, vs.clone());
        }
        vs
    }

    /// Expand the broadcast of a closure over one vector (the call `dst` in block `b`, whose
    /// first `n` arguments are broadcast, the rest captured values) into a loop.
    fn broadcast_loop(&mut self, b: B, dst: V, n: usize) -> IResult<()> {
        let k = self.f.blocks[b as usize].insts.iter().position(|i| i.dst == dst).expect("broadcast");
        let inst = self.f.blocks[b as usize].insts[k].clone();
        let Op::Call { f: fv, name, args, .. } = &inst.op else { unreachable!() };
        let pos = (0..n).find(|i| self.kind(args[*i]).is_some_and(|k| k.is_array()));
        let (Some(pos), Some(kd)) = (pos, self.kind(dst)) else { return bail("broadcast of a closure") };
        let ek = infer::elt_kind(self.kind(args[pos]).unwrap()).unwrap();
        let yk = infer::elt_kind(kd).unwrap();
        let tail = self.f.blocks[b as usize].insts.split_off(k + 1);
        self.f.blocks[b as usize].insts.pop();
        let term = self.f.blocks[b as usize].term.take();
        let nb = self.f.blocks.len() as B;
        let (h, body, exit) = (nb, nb + 1, nb + 2);
        self.f.blocks.extend([Block::default(), Block::default(), Block { params: vec![], insts: tail, term }]);
        let push = |s: &mut Self, blk: B, op: Op, k: Kind| {
            let d = s.val(k);
            let mut i = Inst::new(d, op, inst.line);
            i.x0 = inst.x0;
            s.f.blocks[blk as usize].insts.push(i);
            d
        };
        let arr = args[pos];
        let len = push(self, b, Op::Len(arr), Kind::Int);
        let one = push(self, b, Op::Const(Lit::Int(1)), Kind::Int);
        let y0 = push(self, b, Op::NewVec { len, like: len, any: false }, kd);
        self.f.blocks[b as usize].term = Some(Term::Jump(Edge { to: h, args: vec![one, y0] }));
        // the loop's array parameter stands for the result
        let i = self.val(Kind::Int);
        self.f.blocks[h as usize].params = vec![i, dst];
        let c = push(self, h, Op::Bin(BinOp::Le, i, len), Kind::Bool);
        self.f.blocks[h as usize].term = Some(Term::Br(c, Edge { to: body, args: vec![] }, Edge { to: exit, args: vec![] }));
        let e = push(self, body, Op::Elt(arr, vec![i]), ek);
        let cargs: Vec<V> = args.iter().enumerate().map(|(j, a)| if j == pos { e } else { *a }).collect();
        let cks: Vec<Kind> = cargs.iter().map(|a| self.kind(*a)).collect::<Option<_>>().unwrap_or_default();
        let target = infer::resolve(self.it, fv, &cks)?;
        let site = self.f.ncalls;
        self.f.ncalls += 1;
        self.targets.push(Some(target));
        let r = push(self, body, Op::Call { f: fv.clone(), name: name.clone(), args: cargs, site, inout: false }, yk);
        let y2 = push(self, body, Op::SetElt(dst, vec![i], r), kd);
        let one2 = push(self, body, Op::Const(Lit::Int(1)), Kind::Int);
        let i2 = push(self, body, Op::Bin(BinOp::Add, i, one2), Kind::Int);
        self.f.blocks[body as usize].term = Some(Term::Jump(Edge { to: h, args: vec![i2, y2] }));
        Ok(())
    }

    /// Drop closures, tuples and parts nothing uses any more.
    fn remove_unused(&mut self) {
        loop {
            let used = uses(&self.f);
            let mut changed = false;
            for &b in &self.f.rpo {
                let insts = &mut self.f.blocks[b as usize].insts;
                let n = insts.len();
                insts.retain(|i| used[i.dst as usize] || !matches!(i.op, Op::MkClosure(..) | Op::MkTuple(_) | Op::MkNamed(..) | Op::Part(..)));
                changed |= insts.len() != n;
            }
            if !changed {
                return;
            }
        }
    }
}
