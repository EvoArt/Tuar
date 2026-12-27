//! Type inference for one specialisation (a method plus concrete argument kinds), over the SSA IR
//! (`ir.rs`). Flow-sensitive by construction: every SSA value has one type, so a variable may hold
//! different types at different points as long as no block parameter joins two of them. Anything
//! outside the supported subset makes the whole specialisation stay in T0 ("bail").
use crate::ir::{Check, Func, Lit, Op, Term, V};
use crate::{Jit, SpecState, comptime};
use tuar_vm::builtins::MATH1;
use tuar_vm::interp::Interp;
use tuar_vm::lower::{BinOp, Node};
use tuar_vm::tier::Kind;
use tuar_vm::value::{Sym, Type, Value};
use std::collections::HashMap;
use std::rc::Rc;

/// Lattice: `Bottom` (no value yet / never returns) below the concrete kinds. Conflicts bail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Bottom,
    K(Kind),
}

/// What is known at compile time about a value.
#[derive(Clone, Copy, Debug)]
pub enum Cst {
    /// Nothing yet (no definition reached).
    Unk,
    Lit(Lit),
    /// Not a constant.
    Var,
}

impl PartialEq for Cst {
    fn eq(&self, o: &Cst) -> bool {
        match (self, o) {
            (Cst::Unk, Cst::Unk) | (Cst::Var, Cst::Var) => true,
            (Cst::Lit(a), Cst::Lit(b)) => a.same(*b),
            _ => false,
        }
    }
}

impl Cst {
    pub fn join(self, o: Cst) -> Cst {
        match (self, o) {
            (Cst::Unk, x) | (x, Cst::Unk) => x,
            (a, b) if a == b => a,
            _ => Cst::Var,
        }
    }
    pub fn lit(self) -> Option<Lit> {
        match self {
            Cst::Lit(l) => Some(l),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Bail(pub String);

pub type IResult<T> = Result<T, Bail>;

pub fn bail<T>(msg: impl Into<String>) -> IResult<T> {
    Err(Bail(msg.into()))
}

pub fn join(a: Ty, b: Ty) -> Option<Ty> {
    match (a, b) {
        (Ty::Bottom, x) | (x, Ty::Bottom) => Some(x),
        (Ty::K(x), Ty::K(y)) if x == y => Some(a),
        _ => None,
    }
}

/// Built-in functions compiled inline (or to a runtime call).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Intr {
    /// index into `MATH1`
    Math1(usize),
    Sqrt,
    Abs,
    Length,
    /// `size(a, d)`
    Size,
    ToFloat,
    /// The argument itself (`Int(x)` of an Int).
    Id,
    IsEven,
    IsOdd,
    Abs2,
    /// index into `MATH2`
    Math2(usize),
    /// index into `MATH3`
    Math3(usize),
    IsInteger,
    /// `iszero`, `isone`, `isnan`, `isinf`, `isfinite` (mode 0-4) of an Int or Float
    Pred(u8),
    /// `isempty(a)` of an array
    IsEmpty,
    /// `min(x, y)` / `max(x, y)` of two Int or Float scalars
    MinMax(bool),
    /// `eps(x)` of a Float64
    Eps,
    Clamp,
    /// `_check_dom` / `_check_arg` (builtin fid): a branch, the runtime is called only to raise
    Check(u32),
    /// `floor(Int, x)` and friends (mode: floor, ceil, round, trunc; builtin fid, called only to
    /// raise the InexactError)
    ToInt(u8, u32),
    /// `BITS`: bit operations of two Ints (the first three also of two Bools)
    Bits(u8),
}

/// The operators of `Intr::Bits`, by number.
pub const BITS: [&str; 7] = ["&", "|", "xor", "<<", ">>", ">>>", "⊻"];

/// The type a `Kind::Const` stands for, if it is one.
pub fn const_type(id: u32) -> Option<Type> {
    match tuar_vm::tier::const_value(id) {
        Value::Type(t) => Some((*t).clone()),
        _ => None,
    }
}

/// Kind of the values of a (constant) scalar type.
fn scalar_type_kind(id: u32) -> Option<Kind> {
    match const_type(id)? {
        Type::Int64 => Some(Kind::Int),
        Type::Float64 => Some(Kind::Float),
        Type::Bool => Some(Kind::Bool),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Target {
    User {
        fid: u32,
        m: u32,
    },
    Intr(Intr),
    /// A builtin called through the runtime (arguments boxed, result unboxed); the result kind
    /// comes from `rt_kind`.
    Rt(u32),
}

/// Builtins compiled code may call through the runtime (see `rt_kind` for their signatures).
const RT_NAMES: &[&str] = &[
    "#getindex",
    "sum",
    "prod",
    "maximum",
    "minimum",
    "mean",
    "var",
    "std",
    "median",
    "dot",
    "norm",
    "map",
    "count",
    "any",
    "all",
    "sort",
    "reverse",
    "copy",
    "cumsum",
    "cumprod",
    "sort!",
    "reverse!",
    "push!",
    "append!",
    "fill!",
    "rand",
    "randn",
    "min",
    "max",
    "round",
    "floor",
    "ceil",
    "trunc",
    "isnan",
    "isinf",
    "isfinite",
    "hypot",
    "atan",
    "print",
    "println",
    "xlogy",
    "xlog1py",
    "logbeta",
    "beta",
    "muladd",
    "fma",
    "iszero",
    "isone",
    "isinteger",
    "_check_dom",
    "_check_arg",
    "copysign",
    "ifelse",
    "default_rng",
    "randexp",
    "size",
    "extrema",
    "findmax",
    "findmin",
    "zero",
    "one",
    "typemax",
    "typemin",
    "eps",
    "factorial",
    "falses",
    "trues",
    "zeros",
    "ones",
    "error",
    "_tmul",
    "_outer",
    "_rowsum",
    "_unbcast",
    "_bcastto",
    "_bassign",
    "_reshapeas",
    "_diagadj",
    "\\",
    "inv",
    "det",
    "logdet",
    "tr",
    "tril",
    "triu",
    "_symmetric",
    "_cholL",
    "_lsolve",
    "_lsolvet",
    "_cholrev",
    "_kern",
    "_kernrev",
    "_kerntan",
    "gpu",
    "cpu",
    "_scatter",
    "_phi",
    "_sym",
    "_ltrilouter",
    "_symadj",
    "_cholcheck",
    "_tpush",
    "_tpopv",
    "_tpopm",
    "_aemptyv",
    "_aemptym",
    "_accum",
    "_ensure",
    "#ignore",
    "sign",
    "vec",
    "adjoint",
    "transpose",
    "diagm",
    "diag",
    "permutedims",
    "#matlit",
    // (derivative code only: `rt_kind`)
    "sortperm",
    "+",
    "-",
    "*",
    "/",
    "^",
    "unique",
    "oftype",
    "first",
    "last",
    "#mpath_set",
    "#mfield_set",
];

/// Function or type a callee node refers to, if it is a compile-time constant.
pub fn callee_value(it: &Interp, f: &Node) -> Option<Value> {
    match f {
        Node::Const(v @ (Value::Func(_) | Value::Type(_))) => Some(v.clone()),
        Node::Global(g) => match &it.globals[*g as usize] {
            v @ (Value::Func(_) | Value::Type(_)) => Some(v.clone()),
            _ => None,
        },
        Node::TypeVal(t) => Some(Value::Type(std::rc::Rc::new(t.clone()))),
        _ => None,
    }
}

/// Resolve a call statically from the argument kinds.
pub fn resolve(it: &Interp, fv: &Value, args: &[Kind]) -> IResult<Target> {
    resolve_call(it, fv, args, false)
}

/// `resolve` for a call that is in-out (`f!(...)`) or not: a `!` closure only in one that is
/// (it hands back its in-out arguments, which a plain call would drop).
pub fn resolve_call(it: &Interp, fv: &Value, args: &[Kind], inout: bool) -> IResult<Target> {
    let fid = match fv {
        Value::Func(fid) => *fid,
        Value::Type(t) => {
            return match (&**t, args) {
                (Type::Float64, [Kind::Int | Kind::Float]) => Ok(Target::Intr(Intr::ToFloat)),
                (Type::Int64, [Kind::Int]) | (Type::Bool, [Kind::Bool]) => Ok(Target::Intr(Intr::Id)),
                // structs with array fields are built only while flattening for AD (`NewStruct` bails otherwise)
                (Type::Struct(id), _) => {
                    // the method for these arguments (outer constructors such as `Normal(μ)`)
                    let ctor = it.types.structs[*id as usize].ctor;
                    let tys: Vec<Type> = args.iter().map(|k| k.jtype()).collect();
                    match it.dispatch_types(ctor, &tys) {
                        Some(m) => Ok(Target::User { fid: ctor, m }),
                        None => bail(format!("no constructor method {}({})", it.types.type_name(t), args.iter().map(|k| k.name()).collect::<Vec<_>>().join(", "))),
                    }
                }
                // `P{T}(xs...)`: one value per field makes the object (`builtins::new_param`)
                (Type::StructP(id, ps), _) if tuar_vm::tier::param_args_fit(*id, ps, args) => {
                    let d = &it.types.structs[*id as usize];
                    let f = if args.len() == d.fields.len() { d.newf } else { d.ctor };
                    let tys: Vec<Type> = args.iter().map(|k| k.jtype()).collect();
                    match it.dispatch_types(f, &tys) {
                        Some(m) => Ok(Target::User { fid: f, m }),
                        None => bail(format!("no constructor method {}({})", it.types.type_name(t), args.iter().map(|k| k.name()).collect::<Vec<_>>().join(", "))),
                    }
                }
                _ => bail(format!("constructor call {}", it.types.type_name(t))),
            };
        }
        // a closure: its captured values follow the arguments
        Value::Closure(c) => {
            let lam = &c.lambda;
            let n = lam.nparams + lam.capture_slots.len();
            let bang_ok = !lam.inout || inout;
            let ok = if lam.vararg { lam.nparams >= 1 && args.len() + 1 >= n && bang_ok } else { args.len() == n && bang_ok };
            if !ok {
                return bail("call of a closure with the wrong number of arguments");
            }
            return Ok(Target::User { fid: tuar_vm::tier::closure_fid(lam), m: 0 });
        }
        v => return bail(format!("call of a value of type {}", it.type_name_of(v))),
    };
    let func = &it.fns[fid as usize];
    if !func.methods.is_empty() {
        let tys: Vec<Type> = args.iter().map(|k| k.jtype()).collect();
        if let Some(m) = it.dispatch_types(fid, &tys) {
            return Ok(Target::User { fid, m });
        }
    }
    if func.builtin.is_none() {
        return bail(format!("no method for {}", func.name));
    }
    let name = &*func.name;
    let scalar = |k: Kind| matches!(k, Kind::Int | Kind::Float);
    let intr = match (name, args) {
        ("sqrt" | "√", [k]) if scalar(*k) => Intr::Sqrt,
        ("abs", [Kind::Int | Kind::Float]) => Intr::Abs,
        ("abs2", [Kind::Int | Kind::Float]) => Intr::Abs2,
        ("length" | "lastindex", [k]) if k.is_array() => Intr::Length,
        ("isempty", [k]) if k.is_array() => Intr::IsEmpty,
        ("min" | "max", [x, y]) if scalar(*x) && scalar(*y) => Intr::MinMax(name == "max"),
        ("eps", [Kind::Float]) => Intr::Eps,
        ("size" | "lastindex", [k, Kind::Int]) if k.is_array() => Intr::Size,
        ("float", [k]) if scalar(*k) => Intr::ToFloat,
        ("identity", [k]) if scalar(*k) => Intr::Id,
        ("iseven", [Kind::Int]) => Intr::IsEven,
        ("isodd", [Kind::Int]) => Intr::IsOdd,
        (_, [Kind::Int, Kind::Int] | [Kind::Bool, Kind::Bool]) if BITS.iter().position(|b| *b == name).is_some_and(|b| args[0] == Kind::Int || !(3..6).contains(&b)) => {
            let b = BITS.iter().position(|b| *b == name).unwrap();
            Intr::Bits(if b == 6 { 2 } else { b as u8 })
        }
        (_, [k]) if scalar(*k) && MATH1.iter().any(|m| m.0 == name) => Intr::Math1(MATH1.iter().position(|m| m.0 == name).unwrap()),
        (_, [x, y]) if scalar(*x) && scalar(*y) && tuar_vm::builtins::MATH2.iter().any(|m| m.0 == name) => {
            Intr::Math2(tuar_vm::builtins::MATH2.iter().position(|m| m.0 == name).unwrap())
        }
        (_, [x, y, z]) if scalar(*x) && scalar(*y) && scalar(*z) && tuar_vm::builtins::MATH3.iter().any(|m| m.0 == name) => {
            Intr::Math3(tuar_vm::builtins::MATH3.iter().position(|m| m.0 == name).unwrap())
        }
        ("isinteger", [k]) if scalar(*k) => Intr::IsInteger,
        ("iszero" | "isone" | "isnan" | "isinf" | "isfinite", [k]) if scalar(*k) => {
            Intr::Pred(["iszero", "isone", "isnan", "isinf", "isfinite"].iter().position(|n| *n == name).unwrap() as u8)
        }
        ("clamp", [x, l, h]) if scalar(*x) && scalar(*l) && scalar(*h) => Intr::Clamp,
        ("_check_dom", [Kind::Bool, Kind::Const(_), v, Kind::Const(_)]) if scalar(*v) => Intr::Check(fid),
        ("_check_arg", [Kind::Bool, Kind::Const(_), Kind::Const(_)]) => Intr::Check(fid),
        ("floor" | "ceil" | "round" | "trunc", [Kind::Const(c), x]) if scalar(*x) && scalar_type_kind(*c) == Some(Kind::Int) => {
            Intr::ToInt(["floor", "ceil", "round", "trunc"].iter().position(|n| *n == name).unwrap() as u8, fid)
        }
        _ if RT_NAMES.contains(&name) => return Ok(Target::Rt(fid)),
        ("getfield", [k, f]) => {
            let field = match f {
                Kind::Const(c) => match tuar_vm::tier::const_value(*c) {
                    Value::Sym(s) => format!("field `{s}`"),
                    _ => "not a name".to_string(),
                },
                _ => "a name that is not constant".to_string(),
            };
            return bail(format!("getfield of a {} ({field})", it.types.type_name(&k.jtype())));
        }
        ("ignore_derivatives", _) => return bail("`ignore_derivatives(f)` in derivative code needs the type of the result: `ignore_derivatives(f)::Vector{Float64}`"),
        _ => return bail(format!("builtin {name}")),
    };
    Ok(Target::Intr(intr))
}

pub fn intr_kind(i: Intr, args: &[Kind]) -> Kind {
    match i {
        Intr::Math1(_) | Intr::Sqrt | Intr::ToFloat | Intr::Eps => Kind::Float,
        Intr::Abs | Intr::Abs2 | Intr::Id | Intr::Bits(_) => args[0],
        Intr::Length | Intr::Size => Kind::Int,
        Intr::IsEven | Intr::IsOdd | Intr::IsInteger | Intr::Pred(_) | Intr::IsEmpty => Kind::Bool,
        Intr::Math2(_) | Intr::Math3(_) => Kind::Float,
        Intr::Clamp | Intr::MinMax(_) => {
            if args.iter().all(|k| *k == Kind::Int) {
                Kind::Int
            } else {
                Kind::Float
            }
        }
        Intr::Check(_) => Kind::Nothing,
        Intr::ToInt(..) => Kind::Int,
    }
}

/// Result kind of a built-in binary operator on unboxed operands.
pub fn bin_kind(op: BinOp, a: Kind, b: Kind) -> Option<Kind> {
    use BinOp::*;
    use Kind::*;
    let cmp = matches!(op, Lt | Le | Gt | Ge | Eq | Ne | Egal | NotEgal);
    // `n + (s == 3)`: a Bool in `+`, `-`, `*` counts as 0 or 1 (as Julia promotes it to Int)
    if matches!(op, Add | Sub | Mul) && (a == Bool || b == Bool) && matches!(a, Int | Float | Bool) && matches!(b, Int | Float | Bool) {
        let int = |k: Kind| if k == Bool { Int } else { k };
        return bin_kind(op, int(a), int(b));
    }
    match (a, b) {
        (Int, Int) => Some(if cmp {
            Bool
        } else if op == Div {
            Float
        } else {
            Int
        }),
        (Int | Float, Int | Float) => Some(if cmp { Bool } else { Float }),
        _ => None,
    }
}

/// `bin_kind` with Bools counting as 0 and 1 (derivative code: `ad::ad_ops`).
fn bool_bin_kind(op: BinOp, a: Kind, b: Kind) -> Option<Kind> {
    let int = |k: Kind| if k == Kind::Bool { Kind::Int } else { k };
    if matches!(op, BinOp::Egal | BinOp::NotEgal) || (a != Kind::Bool && b != Kind::Bool) { None } else { bin_kind(op, int(a), int(b)) }
}

/// Result kind of a built-in operator on arrays (computed by the runtime): linear algebra and
/// elementwise `+`/`-` of equal shapes, scaling by scalars.
pub fn arr_bin_kind(op: BinOp, a: Kind, b: Kind) -> Option<Kind> {
    use BinOp::*;
    use Kind::*;
    if a.on_gpu() || b.on_gpu() {
        return arr_bin_kind(op, a.as_cpu(), b.as_cpu()).and_then(|k| k.as_gpu());
    }
    let num = |k: Kind| matches!(k, Int | Float);
    Some(match (op, a, b) {
        (Mul, MatF, VecF) => VecF,
        (Mul, MatF, MatF) => MatF,
        // a vector times a 1 × m row: an outer product
        (Mul, VecF, MatF) => MatF,
        (Mul, s, VecF) | (Mul, VecF, s) if num(s) => VecF,
        (Mul, s, MatF) | (Mul, MatF, s) if num(s) => MatF,
        (Mul, Int, VecI) | (Mul, VecI, Int) => VecI,
        (Mul, Float, VecI) | (Mul, VecI, Float) => VecF,
        (Div, VecF | VecI, s) if num(s) => VecF,
        (Div, MatF, s) if num(s) => MatF,
        (Add | Sub, VecI, VecI) => VecI,
        (Add | Sub, VecF | VecI, VecF | VecI) => VecF,
        (Add | Sub, MatF, MatF) => MatF,
        _ => return None,
    })
}

/// Dimensions and element kind of a (non-empty) fixed-size array kind.
pub fn fixed(k: Kind) -> Option<(Rc<[usize]>, Kind)> {
    match k {
        Kind::SArr(id) => {
            let (dims, elts) = tuar_vm::tier::sarr_parts(id);
            Some((dims, *elts.first()?))
        }
        _ => None,
    }
}

/// `==` or `!=` of two tuples of scalars of one length: compared element by element
/// (`comptime::fixed_op`).
pub fn tuples_compare(op: BinOp, a: Kind, b: Kind) -> bool {
    let scalar = |k: &Kind| matches!(k, Kind::Int | Kind::Float | Kind::Bool);
    match (a, b) {
        (Kind::Tuple(x), Kind::Tuple(y)) if matches!(op, BinOp::Eq | BinOp::Ne) => {
            let (x, y) = (tuar_vm::tier::tuple_elts(x), tuar_vm::tier::tuple_elts(y));
            !x.is_empty() && x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| scalar(p) && scalar(q) && bin_kind(op, *p, *q).is_some())
        }
        _ => false,
    }
}

/// Result kind of an operator on fixed-size arrays (`comptime::specialise` expands it into
/// operations on the elements): `+`/`-` of equal shapes, scaling, matrix products.
pub fn fixed_bin_kind(op: BinOp, a: Kind, b: Kind) -> Option<Kind> {
    use BinOp::*;
    let num = |k: Kind| matches!(k, Kind::Int | Kind::Float);
    let arr = |k: Kind| fixed(k).filter(|(_, e)| num(*e));
    if tuples_compare(op, a, b) {
        return Some(Kind::Bool);
    }
    let k = match (op, arr(a), arr(b)) {
        (Add | Sub, Some((d, x)), Some((d2, y))) if d == d2 => tuar_vm::tier::sarr_kind(&d, bin_kind(op, x, y)?),
        (Eq | Ne, Some((d, _)), Some((d2, _))) if d == d2 => Kind::Bool,
        (Mul, None, Some((d, y))) if num(a) => tuar_vm::tier::sarr_kind(&d, bin_kind(op, a, y)?),
        (Mul | Div, Some((d, x)), None) if num(b) => tuar_vm::tier::sarr_kind(&d, bin_kind(op, x, b)?),
        (Mul, Some((d, x)), Some((d2, y))) if d.len() == 2 && d[1] == d2[0] && d2.len() <= 2 => {
            let dims: Vec<usize> = if d2.len() == 1 { vec![d[0]] } else { vec![d[0], d2[1]] };
            tuar_vm::tier::sarr_kind(&dims, bin_kind(op, x, y)?)
        }
        _ => return None,
    };
    Some(k)
}

/// `merge(a, b, ...)` of named tuples (the built-in), `NamedTuple{names}(t)` with the names known:
/// the names of the named tuple it gives, and where each element comes from (argument, element),
/// with its kind. `comptime::specialise` writes it out with `Op::Part` and `Op::MkNamed`.
#[allow(clippy::type_complexity)]
pub fn named_plan(it: &Interp, f: &Value, ks: &[Kind]) -> Option<(Vec<tuar_vm::value::Sym>, Vec<(usize, u32, Kind)>)> {
    use tuar_vm::tier::ntuple_parts;
    let Value::Func(fid) = f else { return None };
    let func = it.fns.get(*fid as usize)?;
    func.builtin?;
    match &*func.name {
        "merge" if !ks.is_empty() && ks.iter().all(|k| matches!(k, Kind::NTuple(_))) => {
            if !func.methods.is_empty() && !matches!(resolve(it, f, ks), Ok(Target::Rt(_))) {
                return None;
            }
            let mut names: Vec<tuar_vm::value::Sym> = Vec::new();
            let mut from = Vec::new();
            for (a, k) in ks.iter().enumerate() {
                let Kind::NTuple(id) = k else { unreachable!() };
                let (ns, es) = ntuple_parts(*id);
                for (j, (n, e)) in ns.iter().zip(es.iter()).enumerate() {
                    match names.iter().position(|x| x == n) {
                        Some(i) => from[i] = (a, j as u32, *e),
                        None => {
                            names.push(n.clone());
                            from.push((a, j as u32, *e));
                        }
                    }
                }
            }
            Some((names, from))
        }
        "#namedtuple" if ks.len() == 2 => {
            let names = const_names(ks[0])?;
            let from = match ks[1] {
                Kind::Tuple(id) => {
                    let es = tuar_vm::tier::tuple_elts(id);
                    if es.len() != names.len() {
                        return None;
                    }
                    es.iter().enumerate().map(|(j, e)| (1, j as u32, *e)).collect()
                }
                Kind::NTuple(id) => {
                    let (ns, es) = ntuple_parts(id);
                    names
                        .iter()
                        .map(|n| ns.iter().position(|x| x == n).map(|j| (1, j as u32, es[j])))
                        .collect::<Option<Vec<_>>>()?
                }
                _ => return None,
            };
            Some((names, from))
        }
        _ => None,
    }
}

/// A call that reads parts of a tuple, named tuple or struct: written out by
/// `comptime::specialise` as `Op::Part`s (`Op::GetField` for a mutable struct).
#[derive(Clone, Debug)]
pub enum TuplePlan {
    /// Element `j` of argument `a` (`first(t)`, `getfield(s, :f)`, `nt[:f]`).
    Part(usize, u32),
    /// A tuple of these elements of argument `a` (`Base.tail(t)`, `Base.front(t)`).
    Sub(usize, Vec<u32>),
    /// Field `f` of struct argument `a` held by reference (`getfield(m, :f)`).
    Field(usize, tuar_vm::value::Sym),
    /// An operator as a function value (`map(*, a, b)`), on two scalars.
    Bin(BinOp),
    /// `mod(x, y)` of two Ints.
    Mod,
    /// `zeros`, `ones` (true): an array of this scalar kind, its dimensions from argument `usize`.
    Fill(bool, Kind, usize),
}

/// `tuple_plan`'s result kind (of a `Part` or `Sub` plan).
fn tuple_plan_kind(p: &TuplePlan, ks: &[Kind]) -> Kind {
    match p {
        TuplePlan::Part(a, j) => ks[*a].elts().expect("tuple")[*j as usize],
        TuplePlan::Sub(a, js) => {
            let es = ks[*a].elts().expect("tuple");
            tuar_vm::tier::tuple_kind(&js.iter().map(|j| es[*j as usize]).collect::<Vec<_>>())
        }
        _ => unreachable!("the kind comes with the plan (`tuple_plan`)"),
    }
}

/// `first`, `last`, `Base.tail`, `Base.front` of a tuple; `getfield` of a struct or named tuple,
/// `getproperty` and `getindex` of a named tuple, with a constant field name: the plan and its
/// result kind.
pub fn tuple_plan(it: &Interp, f: &Value, ks: &[Kind]) -> Option<(TuplePlan, Kind)> {
    let Value::Func(fid) = f else { return None };
    let func = it.fns.get(*fid as usize)?;
    func.builtin?;
    // (a user method of the generic function for these arguments takes precedence)
    if !func.methods.is_empty() && it.dispatch_types(*fid, &ks.iter().map(|k| k.jtype()).collect::<Vec<_>>()).is_some() {
        return None;
    }
    let sym = |k: Kind| match k {
        Kind::Const(c) => match tuar_vm::tier::const_value(c) {
            Value::Sym(s) => Some(s),
            _ => None,
        },
        _ => None,
    };
    let plan = match (&*func.name, ks) {
        ("first", [Kind::Tuple(id)]) if !tuar_vm::tier::tuple_elts(*id).is_empty() => TuplePlan::Part(0, 0),
        ("last", [Kind::Tuple(id)]) if !tuar_vm::tier::tuple_elts(*id).is_empty() => TuplePlan::Part(0, tuar_vm::tier::tuple_elts(*id).len() as u32 - 1),
        ("tail", [Kind::Tuple(id)]) if !tuar_vm::tier::tuple_elts(*id).is_empty() => TuplePlan::Sub(0, (1..tuar_vm::tier::tuple_elts(*id).len() as u32).collect()),
        ("front", [Kind::Tuple(id)]) if !tuar_vm::tier::tuple_elts(*id).is_empty() => TuplePlan::Sub(0, (0..tuar_vm::tier::tuple_elts(*id).len() as u32 - 1).collect()),
        ("getfield" | "getproperty" | "getindex", [Kind::NTuple(id), k]) => {
            let s = sym(*k)?;
            let j = tuar_vm::tier::ntuple_parts(*id).0.iter().position(|n| *n == s)?;
            TuplePlan::Part(0, j as u32)
        }
        ("mod", [Kind::Int, Kind::Int]) => return Some((TuplePlan::Mod, Kind::Int)),
        ("zeros" | "ones", [k, dims @ ..]) => {
            let (e, dims, at) = match k {
                Kind::Const(c) => (scalar_type_kind(*c)?, dims, 1),
                _ => (Kind::Float, ks, 0),
            };
            let k = match (e, dims) {
                (Kind::Float, [Kind::Int]) => Kind::VecF,
                (Kind::Float, [Kind::Int, Kind::Int]) => Kind::MatF,
                (Kind::Int, [Kind::Int]) => Kind::VecI,
                (Kind::Int, [Kind::Int, Kind::Int]) => Kind::MatI,
                _ => return None,
            };
            return Some((TuplePlan::Fill(&*func.name == "ones", e, at), k));
        }
        (op, [x, y]) if matches!(x, Kind::Int | Kind::Float | Kind::Bool) && matches!(y, Kind::Int | Kind::Float | Kind::Bool) && BinOp::from_name(op).is_some() => {
            let op = BinOp::from_name(op).unwrap();
            return Some((TuplePlan::Bin(op), bin_kind(op, *x, *y)?));
        }
        ("getfield", [k0 @ (Kind::Rec(_) | Kind::MRef(_)), k]) => {
            let s = sym(*k)?;
            let (def, fs) = struct_parts(*k0)?;
            let j = it.types.structs[def as usize].fields.iter().position(|n| *n == s)?;
            if fs[j] == tuar_vm::tier::DROPPED {
                return None;
            }
            return Some((TuplePlan::Field(0, s), fs[j]));
        }
        ("getfield", [Kind::Struct(def), k]) => {
            let s = sym(*k)?;
            let fs = tuar_vm::tier::struct_ad_layout(*def)?;
            let j = it.types.structs[*def as usize].fields.iter().position(|n| *n == s)?;
            if tuar_vm::tier::ad_arg_dropped(*def, j) {
                return None;
            }
            return Some((TuplePlan::Field(0, s), fs[j]));
        }
        _ => return None,
    };
    let k = tuple_plan_kind(&plan, ks);
    Some((plan, k))
}

/// A fixed-size array built by calling type `f` (`SVector(1.0, 2.0)`, `SA[...]`) on scalars or
/// on one tuple of scalars: its kind.
pub fn fixed_ctor(f: &Value, ks: &[Kind]) -> Option<Kind> {
    let Value::Type(t) = f else { return None };
    let Type::SArr(nd, dims, elt) = &**t else { return None };
    let elts: Vec<Kind> = match ks {
        [k @ Kind::Tuple(_)] => k.elts()?.to_vec(),
        _ => ks.to_vec(),
    };
    let n = elts.len();
    if n == 0 || n > tuar_vm::tier::SARR_MAX {
        return None;
    }
    let dims = match (nd, dims) {
        (_, Some(d)) if d.iter().product::<usize>() == n => d.clone(),
        (None | Some(1), None) => vec![n],
        _ => return None,
    };
    let all = |k: Kind| elts.iter().all(|e| *e == k);
    let e = match elt.as_deref() {
        Some(Type::Float64) if elts.iter().all(|e| matches!(e, Kind::Int | Kind::Float)) => Kind::Float,
        Some(Type::Int64) if all(Kind::Int) => Kind::Int,
        Some(Type::Bool) if all(Kind::Bool) => Kind::Bool,
        Some(_) => return None,
        None if all(Kind::Int) => Kind::Int,
        None if all(Kind::Bool) => Kind::Bool,
        None if elts.iter().all(|e| matches!(e, Kind::Int | Kind::Float)) => Kind::Float,
        None => return None,
    };
    Some(tuar_vm::tier::sarr_kind(&dims, e))
}

/// Element kind of an array kind.
pub fn elt_kind(k: Kind) -> Option<Kind> {
    match k {
        Kind::VecF | Kind::MatF | Kind::Arr3F => Some(Kind::Float),
        Kind::MatI | Kind::Arr3I => Some(Kind::Int),
        Kind::VecI => Some(Kind::Int),
        Kind::VecB => Some(Kind::Bool),
        _ => None,
    }
}

/// Result type of calling the constant function `f` on scalars of kinds `elts` (the function a
/// broadcast, `map` or `sum(f, x)` applies to each element). A closure's captured kinds follow.
/// The tuple an unrolled `ntuple`/`map` gives (`comptime::unroll_args`): `fk` is the function's kind,
/// `per` the argument kinds of each call.
fn unrolled_ty(it: &Interp, jit: &mut Jit, fk: Kind, per: Vec<Vec<Kind>>) -> IResult<Ty> {
    let fv = tuar_vm::tier::callable(fk).expect("unroll_args checks");
    let caps: Vec<Kind> = fk.elts().map(|c| c.to_vec()).unwrap_or_default();
    let mut rets = Vec::with_capacity(per.len());
    for mut a in per {
        a.extend(caps.iter().copied());
        if let Some((_, k)) = tuple_plan(it, &fv, &a) {
            rets.push(k);
            continue;
        }
        match elt_call(it, jit, &fv, &a)? {
            Ty::K(k) => rets.push(k),
            Ty::Bottom => return Ok(Ty::Bottom),
        }
    }
    if jit.is_aot() && rets.iter().any(|k| k.is_comptime()) {
        return bail("tuple of functions or strings");
    }
    Ok(Ty::K(tuar_vm::tier::tuple_kind(&rets)))
}

/// The kind all elements of a tuple share, if they are all `Int`, all `Float` or all `Bool`:
/// such a tuple can be indexed with a value known only at run time.
pub fn uniform_scalar(k: Kind) -> Option<Kind> {
    let elts = k.elts()?;
    let e = *elts.first()?;
    (matches!(e, Kind::Int | Kind::Float | Kind::Bool) && elts.iter().all(|x| *x == e) && matches!(k, Kind::Tuple(_))).then_some(e)
}

/// `x.name` for a struct without that field: `getproperty(x, :name)` if a method other than the
/// generic one applies (Julia's derived properties, e.g. `cholesky(A).L`), as in the interpreter.
/// The function, and the kind of the symbol argument.
/// Definition and field kinds of a struct kind compiled code holds whole (`Rec`) or by reference
/// (`MRef`).
pub fn struct_parts(k: Kind) -> Option<(u32, Rc<[Kind]>)> {
    match k {
        Kind::Rec(id) => Some(tuar_vm::tier::rec_parts(id)),
        Kind::MRef(id) => Some(tuar_vm::tier::mref_parts(id)),
        _ => None,
    }
}

/// Kind of field `name` of a value of kind `k` (a struct or named tuple), if compiled code holds it.
pub(crate) fn field_kind(it: &Interp, k: Kind, name: &str) -> Option<Kind> {
    let (names, kinds): (Vec<Rc<str>>, Rc<[Kind]>) = match k {
        Kind::NTuple(id) => {
            let (ns, ks) = tuar_vm::tier::ntuple_parts(id);
            (ns.to_vec(), ks)
        }
        _ => {
            let (def, ks) = struct_parts(k)?;
            (it.types.structs[def as usize].fields.clone(), ks)
        }
    };
    let k = kinds[names.iter().position(|f| &**f == name)?];
    (k != tuar_vm::tier::DROPPED).then_some(k)
}

/// Kind of the place a `#mpath_set`/`#mfield_set` writes: the fields named by constant `path`
/// (a tuple of symbols) inside `root`, a mutable struct.
fn path_kind(it: &Interp, root: Kind, path: u32) -> Option<Kind> {
    let Kind::MRef(_) = root else { return None };
    let Value::Tuple(fs) = tuar_vm::tier::const_value(path) else { return None };
    let mut k = root;
    for f in fs.iter() {
        let Value::Sym(f) = f else { return None };
        k = field_kind(it, k, f)?;
    }
    Some(k)
}

pub fn derived_property(it: &Interp, def: u32, field: &str) -> Option<(Value, Kind)> {
    if it.types.structs[def as usize].fields.iter().any(|f| &**f == field) {
        return None;
    }
    let Some(Value::Func(fid)) = it.global_value("getproperty") else { return None };
    let m = it.dispatch_types(*fid, &[Type::Struct(def), Type::Symbol])?;
    if it.fns[*fid as usize].methods[m as usize].sig.first() == Some(&Type::Any) {
        return None;
    }
    Some((Value::Func(*fid), Kind::Const(tuar_vm::tier::const_id(&Value::Sym(Rc::from(field))))))
}

fn elt_call(it: &Interp, jit: &mut Jit, f: &Value, elts: &[Kind]) -> IResult<Ty> {
    match resolve(it, f, elts)? {
        Target::Intr(i) => Ok(Ty::K(intr_kind(i, elts))),
        Target::Rt(g) => rt_kind(it, jit, g, elts, false),
        Target::User { fid, m } => {
            let sid = jit.spec(it, fid, m, elts.to_vec())?;
            let sp = &jit.specs[sid];
            if let SpecState::Failed(why) = &sp.state {
                // while flattening for AD the call is inlined, and its body judged there
                if jit.ad_fusing {
                    return Ok(Ty::Bottom);
                }
                return bail(format!("callee {}: {why}", sp.name));
            }
            Ok(sp.t.ret)
        }
    }
}

/// Result kind of a builtin called through the runtime. Must agree with what the builtin
/// returns (the runtime checks, and raises an internal error if it does not).
fn rt_kind(it: &Interp, jit: &mut Jit, fid: u32, ks: &[Kind], inout: bool) -> IResult<Ty> {
    use Kind::*;
    let name = &*it.fns[fid as usize].name;
    if ks.iter().any(|k| k.on_gpu()) || name == "gpu" {
        return gpu_kind(it, jit, fid, ks, inout);
    }
    let num = |k: Kind| matches!(k, Int | Float);
    let arr = |k: Kind| elt_kind(k).is_some();
    let k = match (name, ks) {
        // (a struct built in derivative code: `ad::objects`)
        ("#mpath_set" | "#mfield_set", [Struct(_), ..]) if jit.ad_fusing => Nothing,
        ("#ignore", [Const(t), Func(_) | Closure(_)]) => match tuar_vm::tier::const_value(*t) {
            Value::Type(t) => match result_kind(&t) {
                Some(k) => k,
                None => return bail(format!("ignore_derivatives(f)::{}: only numbers, arrays of numbers and `Nothing`", it.types.type_name(&t))),
            },
            _ => return bail("ignore_derivatives: not a type"),
        },
        _ if inout != tuar_vm::lower::is_inout(name) => return bail(format!("in-out call of builtin {name}")),
        // Julia sums Bools with `+`, which gives an Int
        ("sum", [VecB]) => Int,
        ("sum" | "prod" | "maximum" | "minimum", [a]) if arr(*a) => elt_kind(*a).unwrap(),
        // fixed-size arrays (`comptime::specialise` expands these into operations on the elements)
        ("sum" | "prod", [a]) if fixed(*a).is_some_and(|(_, e)| num(e)) => fixed(*a).unwrap().1,
        ("sum" | "prod", [a]) if uniform_scalar(*a).is_some_and(num) => uniform_scalar(*a).unwrap(),
        ("norm", [a]) if fixed(*a).is_some_and(|(_, e)| num(e)) => Float,
        ("dot", [a, b]) if a.elts().map(|e| e.len()) == b.elts().map(|e| e.len()) && fixed(*a).is_some_and(|(_, e)| num(e)) && fixed(*b).is_some_and(|(_, e)| num(e)) => {
            bin_kind(BinOp::Mul, fixed(*a).unwrap().1, fixed(*b).unwrap().1).unwrap()
        }
        ("#getindex", [a, idx @ ..]) if fixed(*a).is_some() && idx.iter().all(|k| *k == Int) => fixed(*a).unwrap().1,
        // nested assignments through a mutable struct: an element of an array (converted to its
        // element type, so kinds stay), or a field given a value of the kind it holds
        ("#mpath_set", [r, Const(p), v, idx @ ..]) if path_kind(it, *r, *p).is_some_and(|a| match a {
            VecF | VecI | VecB => idx.len() == 1,
            MatF | MatI => idx.len() == 1 || idx.len() == 2,
            _ => false,
        }) && matches!(v, Int | Float | Bool) && idx.iter().all(|k| *k == Int) => Nothing,
        ("#mfield_set", [r, Const(p), Const(f), v]) if matches!(tuar_vm::tier::const_value(*f), Value::Sym(_)) => {
            let Value::Sym(f) = tuar_vm::tier::const_value(*f) else { unreachable!() };
            match path_kind(it, *r, *p) {
                Some(k @ MRef(_)) => {
                    if field_kind(it, k, &f) != Some(*v) {
                        return bail(format!("field `{f}` given a {} (compiled code holds what it held)", v.name()));
                    }
                    Nothing
                }
                _ => return bail("field assignment into a value that is not a mutable struct"),
            }
        }
        ("mean" | "var" | "std" | "median" | "norm", [a]) if arr(*a) => Float,
        ("dot", [a, b]) if arr(*a) && arr(*b) && *a != VecB && *b != VecB => {
            if elt_kind(*a) == Some(Int) && elt_kind(*b) == Some(Int) {
                Int
            } else {
                Float
            }
        }
        ("sum" | "prod" | "maximum" | "minimum" | "mean" | "map" | "count" | "any" | "all", [g @ (Func(_) | Closure(_)), a]) if arr(*a) => {
            let gv = tuar_vm::tier::callable(*g).unwrap();
            let mut elts = vec![elt_kind(*a).unwrap()];
            if let Closure(_) = g {
                elts.extend(g.elts().unwrap().iter().copied());
            }
            let y = match elt_call(it, jit, &gv, &elts)? {
                Ty::Bottom => return Ok(Ty::Bottom),
                Ty::K(y) => y,
            };
            match (name, y) {
                ("sum", Bool) => Int,
                ("sum" | "prod" | "maximum" | "minimum", Int | Float) => y,
                ("mean", Int | Float) => Float,
                ("map", Float) if matches!(a, MatF | MatI) => MatF,
                ("map", Int) if *a == MatI => MatI,
                ("map", Float) if matches!(a, VecF | VecI | VecB) => VecF,
                ("map", Int) if matches!(a, VecF | VecI | VecB) => VecI,
                ("count", Bool) => Int,
                ("any" | "all", Bool) => Bool,
                _ => return bail(format!("{name} of a function returning {}", y.name())),
            }
        }
        ("sortperm", [VecF | VecI]) => VecI,
        // an operator passed as a function (`ad::ad_ops`)
        ("+" | "-" | "*" | "/" | "^", [a, b]) if jit.ad_fusing && BinOp::from_name(name).and_then(|op| bin_kind(op, *a, *b)).is_some() => bin_kind(BinOp::from_name(name).unwrap(), *a, *b).unwrap(),
        ("sort" | "reverse" | "copy" | "cumsum" | "cumprod", [a @ (VecF | VecI)]) => *a,
        ("copy", [MatF]) => MatF,
        ("copy", [MatI]) => MatI,
        ("sort!" | "reverse!", [a @ (VecF | VecI)]) => *a,
        ("push!", [VecF, Int | Float]) | ("append!", [VecF, VecF | VecI]) => VecF,
        ("push!", [VecI, Int]) | ("append!", [VecI, VecI]) => VecI,
        ("fill!", [a @ (VecF | MatF), Int | Float]) => *a,
        ("fill!", [a @ (VecI | MatI), Int]) => *a,
        ("fill!", [VecI, Int]) => VecI,
        ("default_rng", []) => match it.global_value("TaskLocalRNG") {
            Some(Value::Type(t)) => match **t {
                tuar_vm::value::Type::Struct(def) => Struct(def),
                _ => return bail("TaskLocalRNG"),
            },
            _ => return bail("TaskLocalRNG"),
        },
        ("rand" | "randn" | "randexp", [MRef(id)]) if is_xoshiro(it, *id) => Float,
        ("rand" | "randn" | "randexp", [MRef(id), Int]) if is_xoshiro(it, *id) => VecF,
        ("rand", [MRef(id), Const(c)]) if is_xoshiro(it, *id) && scalar_type_kind(*c).is_some() => scalar_type_kind(*c).unwrap(),
        ("rand" | "randn" | "randexp", [Struct(def)]) if is_task_rng(it, *def) => Float,
        ("rand" | "randn" | "randexp", [Struct(def), Int]) if is_task_rng(it, *def) => VecF,
        ("rand", [Struct(def), Const(c)]) if is_task_rng(it, *def) && scalar_type_kind(*c).is_some() => scalar_type_kind(*c).unwrap(),
        ("rand", [Const(c)]) if scalar_type_kind(*c).is_some() => scalar_type_kind(*c).unwrap(),
        ("zero" | "one" | "typemax" | "typemin", [Const(c)]) if matches!(scalar_type_kind(*c), Some(Int | Float)) => scalar_type_kind(*c).unwrap(),
        ("zero" | "one", [x]) if num(*x) => *x,
        ("eps", [Const(c)]) if scalar_type_kind(*c) == Some(Float) => Float,
        ("eps", [Float]) => Float,
        ("rand" | "randn" | "randexp", []) => Float,
        ("randexp", [Int]) => VecF,
        ("rand" | "randn", [Int]) => VecF,
        ("rand" | "randn", [Int, Int]) => MatF,
        ("min" | "max", [Int, Int]) => Int,
        ("min" | "max", [x, y]) if num(*x) && num(*y) => Float,
        ("round" | "floor" | "ceil" | "trunc", [Float]) => Float,
        ("isnan" | "isinf" | "isfinite", [Float]) => Bool,
        ("hypot" | "atan" | "xlogy" | "xlog1py" | "logbeta" | "beta", [x, y]) if num(*x) && num(*y) => Float,
        ("muladd" | "fma", [x, y, z]) if num(*x) && num(*y) && num(*z) => Float,
        ("iszero" | "isone" | "isinteger", [x]) if num(*x) => Bool,
        ("copysign", [Float, y]) if num(*y) => Float,
        ("copysign", [Int, Int]) => Int,
        ("ifelse", [Bool, x, y]) if x == y && matches!(x, Int | Float | Bool) => *x,
        ("_check_dom", [Bool, Const(_), v, Const(_)]) if num(*v) => Nothing,
        ("_check_arg", [Bool, Const(_), Const(_)]) => Nothing,
        ("size", [VecF | VecI]) => tuar_vm::tier::tuple_kind(&[Int]),
        ("size", [MatF | MatI]) => tuar_vm::tier::tuple_kind(&[Int, Int]),
        ("size", [Arr3F | Arr3I]) => tuar_vm::tier::tuple_kind(&[Int; 3]),
        ("copy", [k @ (Arr3F | Arr3I)]) => *k,
        ("zeros" | "ones", [Int, Int, Int]) => Arr3F,
        ("fill!", [k @ Arr3F, Int | Float]) | ("fill!", [k @ Arr3I, Int]) => *k,
        ("extrema", [a @ (VecF | VecI)]) => tuar_vm::tier::tuple_kind(&[elt_kind(*a).unwrap(); 2]),
        ("findmax" | "findmin", [a @ (VecF | VecI)]) => tuar_vm::tier::tuple_kind(&[elt_kind(*a).unwrap(), Int]),
        ("_tmul", [VecF, VecF]) | ("_tmul", [VecF, MatF, VecF]) => Float,
        ("_tmul", [MatF, VecF]) => VecF,
        ("_tmul", [MatF | VecF, MatF]) => MatF,
        ("diagm", [VecF]) => MatF,
        // a matrix literal of numbers, at least one a Float64 (there is no Matrix{Int} kind)
        ("#matlit", [Int, Int, xs @ ..]) if !xs.is_empty() && xs.iter().all(|k| matches!(k, Int | Float)) && xs.contains(&Float) => MatF,
        ("diag", [MatF]) => VecF,
        ("unique", [a @ (VecF | VecI)]) => *a,
        ("oftype", [Float, Int | Float]) => Float,
        // (`ad::ad_ops`)
        ("first" | "last", [VecF | MatF]) if jit.ad_fusing => Float,
        ("first" | "last", [VecI]) if jit.ad_fusing => Int,
        ("permutedims" | "adjoint" | "transpose", [MatF]) => MatF,
        ("_outer", [VecF, VecF]) => MatF,
        ("_rowsum", [MatF]) => VecF,
        ("adjoint" | "transpose" | "permutedims", [VecF]) => MatF,
        ("_unbcast", [VecF | MatF, v @ (VecF | MatF)]) => *v,
        // `x .= v` as `_bassign(v, x)`: the element type stays, so an inexact conversion is left to T0
        ("_bassign", [Int | Float | Bool | VecF | VecI | VecB | MatF | MatI, d @ (VecF | MatF)]) => *d,
        ("_bassign", [Int | VecI | MatI, d @ (VecI | MatI)]) => *d,
        ("_bassign", [Bool | VecB, VecB]) => VecB,
        ("_bcastto", [Float | VecF | MatF, d @ (VecF | MatF)]) => *d,
        ("_reshapeas", [VecF | MatF, k @ (VecF | MatF)]) => *k,
        ("_diagadj", [VecF | Float, MatF]) => MatF,
        // dense linear algebra (runtime kernels; the AD's rules are in ad/rev.rs and ad/fwd.rs)
        ("\\", [MatF, b @ (VecF | MatF)]) => *b,
        ("inv" | "tril" | "triu" | "_cholL" | "_phi" | "_sym", [MatF]) => MatF,
        ("tril" | "triu", [MatF, Int]) => MatF,
        ("det" | "logdet" | "tr", [MatF]) => Float,
        ("_symmetric" | "_symadj", [MatF, Bool]) => MatF,
        ("_lsolve" | "_lsolvet", [MatF, b @ (VecF | MatF)]) => *b,
        ("_cholrev", [MatF, MatF]) => MatF,
        // covariances of Gaussian processes, for length scales in a vector
        ("_kern", [MatF, MatF, VecF, Int]) => MatF,
        ("_kernrev", [MatF, MatF, MatF, VecF, Int]) => VecF,
        ("_kerntan", [VecF, MatF, MatF, VecF, Int]) => MatF,
        ("_cholcheck", [MatF, MatF]) => Nothing,
        // derivative code: the array tape and shadows of arrays created in loops (ad/rev.rs)
        ("_tpush", [VecF | MatF]) => Nothing,
        ("_tpopv" | "_aemptyv", []) => VecF,
        ("_tpopm" | "_aemptym", []) => MatF,
        ("_accum", [k @ (VecF | MatF), l]) if k == l => *k,
        ("_ensure", [VecF, Int]) => VecF,
        ("_ensure", [MatF, Int, Int]) => MatF,
        ("_ltrilouter", [VecF | MatF, VecF | MatF]) => MatF,
        ("sign", [Float]) => Float,
        ("vec", [VecF | MatF]) => VecF,
        ("factorial", [Int]) => Int,
        ("falses" | "trues", [Int]) => VecB,
        // (with the element type first; others are `Op::Fill`, build.rs)
        ("zeros" | "ones", [Const(c), Int]) if scalar_type_kind(*c) == Some(Float) => VecF,
        ("zeros" | "ones", [Const(c), Int]) if scalar_type_kind(*c) == Some(Int) => VecI,
        ("zeros" | "ones", [Const(c), Int, Int]) if scalar_type_kind(*c) == Some(Float) => MatF,
        ("zeros" | "ones", [Const(c), Int, Int]) if scalar_type_kind(*c) == Some(Int) => MatI,
        // raises: the call never returns
        ("error", [Const(_)]) => return Ok(Ty::Bottom),
        ("print" | "println", _) => Nothing,
        _ => return bail(format!("builtin {name}({})", ks.iter().map(|k| k.name()).collect::<Vec<_>>().join(", "))),
    };
    Ok(Ty::K(k))
}

/// A `Xoshiro` (a mutable struct whose state the runtime's `rand` advances).
fn is_xoshiro(it: &Interp, id: u32) -> bool {
    let def = tuar_vm::tier::mref_parts(id).0;
    matches!(it.global_value("Xoshiro"), Some(Value::Type(t)) if **t == tuar_vm::value::Type::Struct(def))
}

fn is_task_rng(it: &Interp, def: u32) -> bool {
    matches!(it.global_value("TaskLocalRNG"), Some(Value::Type(t)) if **t == tuar_vm::value::Type::Struct(def))
}

/// Result kind of a builtin called with an array on the GPU: what it is for ordinary arrays, on the GPU.
fn gpu_kind(it: &Interp, jit: &mut Jit, fid: u32, ks: &[Kind], inout: bool) -> IResult<Ty> {
    let name = &*it.fns[fid as usize].name;
    let cpu: Vec<Kind> = ks.iter().map(|k| k.as_cpu()).collect();
    match (name, ks) {
        ("gpu", [k]) => return k.as_gpu().map(Ty::K).ok_or_else(|| Bail(format!("gpu of a {}", k.name()))),
        ("cpu" | "collect", [_]) => return Ok(Ty::K(cpu[0])),
        ("_scatter", [_, _, Kind::Int]) => return Ok(Ty::K(Kind::VecG)),
        // (a view of one array's values in another's shape: where that one is)
        ("_unbcast" | "_reshapeas" | "_bassign" | "_bcastto", [_, to]) if matches!(to, Kind::VecF | Kind::MatF | Kind::VecG | Kind::MatG) => return Ok(Ty::K(*to)),
        ("_kernrev", _) => return Ok(Ty::K(Kind::VecF)),
        ("#getindex", [a, i]) if matches!(i, Kind::IdxG | Kind::VecI) && matches!(a.as_cpu(), Kind::VecF | Kind::VecI) => return Ok(Ty::K(a.as_gpu().unwrap())),
        ("_accum", [a, b]) if a.as_cpu() != b.as_cpu() => return bail("adjoints of different kinds"),
        _ => {}
    }
    if name != "#getindex" && !tuar_vm::gpu::handles(name) {
        return bail(format!("`{name}` of an array on the GPU"));
    }
    Ok(match rt_kind(it, jit, fid, &cpu, inout)? {
        Ty::K(k) => Ty::K(if k.is_array() { k.as_gpu().ok_or_else(|| Bail(format!("`{name}` of an array on the GPU")))? } else { k }),
        t => t,
    })
}

/// Result type of a broadcast: elementwise over arrays (vectors and matrices), scalars repeat.
fn bcast_kind(it: &Interp, jit: &mut Jit, f: &Value, op: Option<BinOp>, ks: &[Kind]) -> IResult<Ty> {
    use Kind::*;
    if ks.iter().any(|k| k.on_gpu()) {
        let cpu: Vec<Kind> = ks.iter().map(|k| k.as_cpu()).collect();
        // conditions: numbers 0 and 1 there, in a matrix as well as in a vector
        let name = match (op, f) {
            (Some(op), _) => op.name(),
            (None, Value::Func(fid)) if it.fns[*fid as usize].methods.is_empty() => &*it.fns[*fid as usize].name,
            _ => "",
        };
        let two = cpu.iter().any(|k| matches!(k, MatF | MatI));
        if matches!(name, "<" | "<=" | ">" | ">=" | "==" | "!=" | "&" | "|" | "!" | "isnan" | "isfinite" | "isinf") {
            return Ok(Ty::K(if two { MatG } else { IdxG }));
        }
        if let ("ifelse", [_, x, y]) = (name, &cpu[..]) {
            let whole = |k: &Kind| matches!(k, VecI | VecB | MatI | Int | Bool);
            return Ok(Ty::K(if two { MatG } else if whole(x) && whole(y) { IdxG } else { VecG }));
        }
        return Ok(match bcast_kind(it, jit, f, op, &cpu)? {
            Ty::K(k) => Ty::K(k.as_gpu().ok_or_else(|| Bail("a broadcast over arrays on the GPU".into()))?),
            t => t,
        });
    }
    let mut nd = 0;
    let mut elts = Vec::with_capacity(ks.len());
    let mut shape: Option<Rc<[usize]>> = None;
    for k in ks {
        if let Some((d, e)) = fixed(*k) {
            // over fixed-size arrays of one shape (and scalars): a fixed-size array
            if shape.as_ref().is_some_and(|s| *s != d) || nd > 0 {
                return bail("broadcast over fixed-size arrays of different shapes, or with arrays");
            }
            shape = Some(d);
            elts.push(e);
            continue;
        }
        let (d, e) = match k {
            // a struct (a distribution) broadcasts as a scalar, as Distributions' `broadcastable` makes it
            Int | Float | Bool | Struct(_) => (0, *k),
            VecF => (1, Float),
            VecI => (1, Int),
            VecB => (1, Bool),
            MatF => (2, Float),
            MatI => (2, Int),
            _ => return bail(format!("broadcast over {}", k.name())),
        };
        nd = nd.max(d);
        if nd > 0 && shape.is_some() {
            return bail("broadcast over fixed-size arrays and arrays");
        }
        elts.push(e);
    }
    // arithmetic and comparisons promote Bool to Int (Julia: `true + true == 2`), except `^`
    let promoted: Vec<Kind> = elts.iter().map(|k| if *k == Bool { Int } else { *k }).collect();
    let y = match op {
        Some(BinOp::Pow) if elts.contains(&Bool) => return bail("broadcast ^ of Bool"),
        Some(op) if elts.len() == 2 => match bin_kind(op, promoted[0], promoted[1]) {
            Some(k) => k,
            None => return bail(format!("broadcast {} on {} and {}", op.name(), elts[0].name(), elts[1].name())),
        },
        _ => match elt_call(it, jit, f, &elts)? {
            Ty::Bottom => return Ok(Ty::Bottom),
            Ty::K(k) => k,
        },
    };
    if let Some(d) = shape {
        return match y {
            Int | Float | Bool => Ok(Ty::K(tuar_vm::tier::sarr_kind(&d, y))),
            k => bail(format!("broadcast giving a fixed-size array of {}", k.name())),
        };
    }
    Ok(Ty::K(match (nd, y) {
        (0, k) => k,
        (1, Float) => VecF,
        (1, Int) => VecI,
        (1, Bool) => VecB,
        (2, Float) => MatF,
        (2, Int) => MatI,
        // `Normal.(μ, σ)` inside `logpdf.(Normal.(μ, σ), y)`: fused by `ad::expand_broadcasts`
        (1, Struct(_)) if jit.ad_fusing => return Ok(Ty::Bottom),
        (_, k) => return bail(format!("broadcast giving an array of {}", k.name())),
    }))
}

/// Kind of a `TypeAssert` target, if it is a kind.
pub fn type_kind(t: &Type) -> Option<Kind> {
    Some(match t {
        Type::Int64 => Kind::Int,
        Type::Float64 => Kind::Float,
        Type::Bool => Kind::Bool,
        Type::Nothing => Kind::Nothing,
        _ => return None,
    })
}

/// The kind of a value of type `t`, a number or an array of numbers.
fn result_kind(t: &Type) -> Option<Kind> {
    type_kind(t).or_else(|| match t {
        Type::Array(Some(e), Some(n)) => Some(match (&**e, n) {
            (Type::Float64, 1) => Kind::VecF,
            (Type::Float64, 2) => Kind::MatF,
            (Type::Float64, 3) => Kind::Arr3F,
            (Type::Int64, 1) => Kind::VecI,
            (Type::Int64, 2) => Kind::MatI,
            (Type::Int64, 3) => Kind::Arr3I,
            (Type::Bool, 1) => Kind::VecB,
            _ => return None,
        }),
        _ => None,
    })
}

/// Is `iter` the call `eachindex(x)`? Returns the array node.
pub fn eachindex_arg<'n>(it: &Interp, iter: &'n Node) -> Option<&'n Node> {
    if let Node::Call { f, args, kw, .. } = iter {
        if kw.is_empty() && args.len() == 1 && !args[0].splat {
            if let Some(Value::Func(fid)) = callee_value(it, f) {
                let func = &it.fns[fid as usize];
                if &*func.name == "eachindex" && func.methods.is_empty() {
                    return Some(&args[0].node);
                }
            }
        }
    }
    None
}
/// Types, known values and call resolutions of one specialisation.
#[derive(Clone, PartialEq, Default)]
pub struct Typed {
    /// Type of every SSA value.
    pub tys: Vec<Ty>,
    pub ret: Ty,
    /// Resolution of every call site (`Op::Call::site`); `None` while an argument type is unknown,
    /// and for calls whose result is known (`comptime::fold_call`).
    pub targets: Vec<Option<Target>>,
    /// What is known about every SSA value, and about the result.
    pub cst: Vec<Cst>,
    pub ret_cst: Cst,
    /// Blocks that can be reached.
    pub reach: Vec<bool>,
}

impl Default for Ty {
    fn default() -> Ty {
        Ty::Bottom
    }
}

impl Default for Cst {
    fn default() -> Cst {
        Cst::Unk
    }
}

/// Is `v` the value of `param`, which holds arrays inside another value? It is if it only went
/// through merges and in-out calls of user functions: those are compiled only if they do not
/// change it either (`infer`).
fn unchanged(it: &Interp, f: &Func, param: V, v: V) -> bool {
    let mut seen = std::collections::HashSet::from([param]);
    let mut todo = vec![v];
    while let Some(v) = todo.pop() {
        if !seen.insert(v) {
            continue;
        }
        let mut found = false;
        for &b in &f.rpo {
            let block = &f.blocks[b as usize];
            if let Some(i) = block.params.iter().position(|p| *p == v) {
                if b == 0 {
                    return false;
                }
                found = true;
                for &from in &f.rpo {
                    todo.extend(f.term(from).edges().iter().filter(|e| e.to == b).map(|e| e.args[i]));
                }
                break;
            }
            let Some(inst) = block.insts.iter().find(|x| x.dst == v) else { continue };
            let (call, k) = match &inst.op {
                Op::Final(c) => (*c, 0),
                Op::FinalAt(c, k) => (*c, *k as usize),
                _ => return false,
            };
            let made = f.rpo.iter().flat_map(|b| &f.blocks[*b as usize].insts).find(|x| x.dst == call);
            match made.map(|x| &x.op) {
                Some(Op::Call { f: Value::Func(g), .. }) if it.fns[*g as usize].builtin.is_some() => return false,
                Some(Op::Call { args, inout: true, .. } | Op::CallVal { args, inout: true, .. }) => todo.push(args[k]),
                _ => return false,
            }
            found = true;
            break;
        }
        if !found {
            return false;
        }
    }
    true
}

/// Infer a type for every value of `f` given the parameter kinds: a forward dataflow over the
/// reachable blocks in reverse postorder, repeated to a fixpoint. Block parameters join the types
/// of their arguments; a conflict makes the specialisation stay in T0. Values known at compile
/// time are tracked along the way, and a branch they decide makes the other one unreachable. Calls to user functions create callee
/// specialisations; recursion is solved by the fixpoint in `lib.rs` (callees still being inferred
/// contribute their current return-type guess).
pub fn infer(it: &Interp, jit: &mut Jit, f: &Func, params: &[Kind]) -> IResult<Typed> {
    // `f!(x)` hands its final `x` back: an array updated in place, or a value compiled code
    // cannot change (a scalar, a closure, a mutable struct, which is changed through its
    // reference): that is the value passed in. A tuple that holds arrays is handed back only if
    // the function never changes it (after an error, the caller keeps the value it passed)
    let mask = f.inout_mask();
    for (k, p) in params.iter().enumerate().take(64) {
        if mask >> k & 1 == 0 || p.is_array() || !p.has_refs() {
            continue;
        }
        let at = (mask & ((1u64 << k) - 1)).count_ones() as usize;
        let param = f.blocks[0].params[k];
        if f.rpo.iter().any(|&b| matches!(f.term(b), Term::Ret(_, x) if !x.get(at).is_some_and(|x| unchanged(it, f, param, *x)))) {
            return bail("in-out function that changes an argument that holds arrays inside another value");
        }
    }
    let mut t = Typed { tys: vec![Ty::Bottom; f.nvals as usize], ret: Ty::Bottom, targets: vec![None; f.ncalls as usize], cst: vec![Cst::Unk; f.nvals as usize], ret_cst: Cst::Unk, reach: Vec::new() };
    for (p, k) in f.blocks[0].params.iter().zip(params) {
        t.tys[*p as usize] = Ty::K(*k);
        t.cst[*p as usize] = comptime::kind_lit(*k).map_or(Cst::Var, Cst::Lit);
    }
    // in-out calls: (call value, position) -> its in-out argument
    let mut finals = HashMap::new();
    for &b in &f.rpo {
        for inst in &f.blocks[b as usize].insts {
            if let Op::Call { args, inout: true, .. } | Op::CallVal { args, inout: true, .. } = &inst.op {
                for (k, a) in args.iter().enumerate() {
                    finals.insert((inst.dst, k as u32), *a);
                }
            }
        }
    }
    let mut reach = vec![false; f.blocks.len()];
    reach[0] = true;
    for _ in 0..200 {
        let mut changed = false;
        for &b in &f.rpo {
            if !reach[b as usize] {
                continue;
            }
            let blk = &f.blocks[b as usize];
            for inst in &blk.insts {
                let (ty, c) = op_ty(it, jit, &inst.op, &mut t, &finals)?;
                let d = inst.dst as usize;
                // (compare after joining: a call evaluated at compile time in one round can give
                // `Bottom` in the next, once the fuel is used up and its callee is still being inferred)
                let j = join(t.tys[d], ty).ok_or_else(|| Bail("expression changes type".into()))?;
                if j != t.tys[d] {
                    t.tys[d] = j;
                    changed = true;
                }
                let c = match (c, t.tys[d]) {
                    // a kind with one value
                    (_, Ty::K(k @ (Kind::Func(_) | Kind::Const(_)))) => comptime::kind_lit(k).map_or(Cst::Var, Cst::Lit),
                    (_, Ty::Bottom) => Cst::Unk,
                    (c, _) => c,
                };
                let c = t.cst[d].join(c);
                if c != t.cst[d] {
                    t.cst[d] = c;
                    changed = true;
                }
            }
            let mut skip: Option<usize> = None;
            match f.term(b) {
                Term::Br(c, ..) => match t.tys[*c as usize] {
                    // not known yet: neither side is reached (one may turn out never to be, and
                    // its code need not have types)
                    Ty::Bottom => continue,
                    // (nor is `a && b` of a call that is still to be inlined)
                    Ty::K(Kind::Bool) if jit.ad_fusing && t.cst[*c as usize] == Cst::Unk => continue,
                    Ty::K(Kind::Bool) => {
                        if let Cst::Lit(Lit::Bool(x)) = t.cst[*c as usize] {
                            skip = Some(x as usize);
                        }
                    }
                    Ty::K(k) => return bail(format!("non-boolean ({}) condition", k.name())),
                },
                Term::Ret(v, _) => {
                    t.ret = join(t.ret, t.tys[*v as usize]).ok_or_else(|| Bail("returns values of different types".into()))?;
                    t.ret_cst = t.ret_cst.join(t.cst[*v as usize]);
                    if jit.is_aot() && matches!(t.ret, Ty::K(k) if k.is_comptime()) {
                        return bail("returns a function or string constant");
                    }
                }
                _ => {}
            }
            for (ei, e) in f.term(b).edges().into_iter().enumerate() {
                if skip == Some(ei) {
                    continue;
                }
                if !reach[e.to as usize] {
                    reach[e.to as usize] = true;
                    changed = true;
                }
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    let (p, a) = (*p as usize, *a as usize);
                    let c = t.cst[p].join(t.cst[a]);
                    if c != t.cst[p] {
                        t.cst[p] = c;
                        changed = true;
                    }
                    match join(t.tys[p], t.tys[a]) {
                        Some(j) if j == t.tys[p] => {}
                        Some(j) => {
                            t.tys[p] = j;
                            changed = true;
                        }
                        None => {
                            // (`ad::joins`: the ways that bring `nothing` get a copy of the block)
                            if jit.ad_fusing && [t.tys[p], t.tys[a]].contains(&Ty::K(Kind::Nothing)) {
                                let at = f.blocks[e.to as usize].params.iter().position(|x| *x as usize == p).unwrap();
                                let mut from = Vec::new();
                                for &q in f.rpo.iter().filter(|q| reach[**q as usize]) {
                                    for (k, o) in f.term(q).edges().into_iter().enumerate() {
                                        if o.to == e.to && t.tys[o.args[at] as usize] == Ty::K(Kind::Nothing) {
                                            from.push((q, k));
                                        }
                                    }
                                }
                                jit.ad_nothing = Some((f as *const Func as usize, e.to, from));
                            }
                            return bail(match f.var[p].as_deref() {
                                Some(name) if !name.starts_with('#') => {
                                    format!("variable `{name}` changes type")
                                }
                                _ => "branches of different types".into(),
                            });
                        }
                    }
                }
            }
        }
        if !changed {
            t.reach = reach;
            for (v, want) in &f.asserts {
                if let Ty::K(k) = t.tys[*v as usize] {
                    let array = matches!(k, Kind::Int | Kind::Float | Kind::Bool | Kind::Nothing) || k.is_array();
                    if k.jtype() != *want && !(array && it.types.subtype(&k.jtype(), want)) {
                        return bail(format!("{} where {} is required", k.name(), it.types.type_name(want)));
                    }
                }
            }
            return Ok(t);
        }
    }
    bail("type inference did not converge")
}

fn kinds(t: &Typed, vs: &[V]) -> Option<Vec<Kind>> {
    vs.iter()
        .map(|v| match t.tys[*v as usize] {
            Ty::K(k) => Some(k),
            Ty::Bottom => None,
        })
        .collect()
}

/// Element `i` (0-based) of a tuple of kind `k`.
pub fn tuple_elt(k: Kind, i: i64) -> IResult<Kind> {
    let Some(elts) = k.elts() else { return bail(format!("destructuring or indexing {} as a tuple", k.name())) };
    match usize::try_from(i).ok().and_then(|i| elts.get(i)) {
        Some(e) => Ok(*e),
        // T0 raises the BoundsError
        None => bail("tuple index out of range"),
    }
}

/// Result type (and value, if known) of calling `fv` on values of kinds `ks` at call site `site`.
/// What `f!(...)` calls when `f!` is the value `fv`: a closure not written with a `!` is called as
/// the in-out function `Lambda::as_inout` makes of it, as T0 does.
pub fn inout_callee(it: &Interp, fv: Value) -> IResult<Value> {
    match &fv {
        Value::Closure(c) if !c.lambda.inout => match tuar_vm::tier::inout_closure(&c.lambda, it.closure_inout_mask_ro(&c.lambda)) {
            Some(l) => Ok(Value::Closure(std::rc::Rc::new(tuar_vm::value::Closure::new(l, Vec::new())))),
            None => bail("in-out call of a closure with varargs or that calls itself"),
        },
        _ => Ok(fv),
    }
}

/// The in-out set of calling `fv` (`inout_callee`) as `f!(...)` in compiled code (the callee
/// specialisation's `inout`).
pub fn callee_inout(it: &Interp, fv: &Value) -> u64 {
    match fv {
        Value::Func(fid) => it.inout_mask_ro(*fid),
        Value::Closure(c) if c.lambda.inout => {
            let n = c.lambda.nparams;
            it.inout_mask_of_lambda(&c.lambda) & if n >= 64 { u64::MAX } else { (1u64 << n) - 1 } | 1
        }
        _ => 0,
    }
}

fn call_ty(it: &Interp, jit: &mut Jit, fv: &Value, ks: Vec<Kind>, lits: &[Option<Lit>], site: u32, inout: bool, t: &mut Typed) -> IResult<(Ty, Cst)> {
    if !inout {
        if let Some(l) = comptime::fold_call(it, fv, &ks, lits) {
            t.targets[site as usize] = None;
            return Ok((Ty::K(comptime::lit_kind(l)), Cst::Lit(l)));
        }
    }
    let target = resolve_call(it, fv, &ks, inout)?;
    if inout && !matches!(target, Target::User { .. } | Target::Rt(_)) {
        return bail("in-out call of a built-in function");
    }
    if let (Target::User { fid, m }, false, Some(ls)) = (target, inout, lits.iter().copied().collect::<Option<Vec<Lit>>>()) {
        if let Some(l) = comptime::eval_call(jit, it, fid, m, &ls) {
            t.targets[site as usize] = None;
            return Ok((Ty::K(comptime::lit_kind(l)), Cst::Lit(l)));
        }
    }
    t.targets[site as usize] = Some(target);
    Ok(match target {
        Target::Intr(i) => (Ty::K(intr_kind(i, &ks)), Cst::Var),
        Target::Rt(fid) => (rt_kind(it, jit, fid, &ks, inout)?, Cst::Var),
        Target::User { fid, m } => {
            let sid = jit.spec(it, fid, m, ks)?;
            let sp = &jit.specs[sid];
            if let SpecState::Failed(why) = &sp.state {
                // while flattening for AD the call is inlined, and its body judged there
                if jit.ad_fusing {
                    return Ok((Ty::Bottom, Cst::Unk));
                }
                return bail(format!("callee {}: {why}", sp.name));
            }
            // (there, a test waits for its body too, which may decide the branch: `differentiating`)
            if jit.ad_fusing && sp.t.ret == Ty::K(Kind::Bool) && !matches!(sp.t.ret_cst, Cst::Lit(_)) {
                return Ok((Ty::Bottom, Cst::Unk));
            }
            (sp.t.ret, if sp.t.ret == Ty::Bottom { Cst::Unk } else if sp.t.cst.is_empty() { Cst::Var } else { sp.t.ret_cst })
        }
    })
}

fn call_name(op: &Op) -> &str {
    if let Op::Call { name, .. } = op { name } else { "" }
}

/// `NamedTuple{names}(v)` of a vector (derivative code): the names and the kind of each value.
pub fn named_of_vector(names: Kind, v: Kind) -> Option<(Vec<Sym>, Kind)> {
    match v {
        Kind::VecF | Kind::VecI => Some((const_names(names)?, elt_kind(v)?)),
        _ => None,
    }
}

/// The symbols of a tuple of constant symbols.
fn const_names(k: Kind) -> Option<Vec<Sym>> {
    let Kind::Tuple(id) = k else { return None };
    let sym = |k: &Kind| match k {
        Kind::Const(c) => match tuar_vm::tier::const_value(*c) {
            Value::Sym(s) => Some(s),
            _ => None,
        },
        _ => None,
    };
    tuar_vm::tier::tuple_elts(id).iter().map(sym).collect()
}

fn op_ty(it: &Interp, jit: &mut Jit, op: &Op, t: &mut Typed, finals: &HashMap<(V, u32), V>) -> IResult<(Ty, Cst)> {
    let lits = |t: &Typed, vs: &[V]| -> Vec<Option<Lit>> { vs.iter().map(|v| t.cst[*v as usize].lit()).collect() };
    match op {
        Op::Call { f, args, site, inout, .. } => {
            let Some(ks) = kinds(t, args) else { return Ok((Ty::Bottom, Cst::Unk)) };
            let ls = lits(t, args);
            if let (false, Some(k)) = (*inout, fixed_ctor(f, &ks)) {
                // (`comptime::specialise` makes it an `Op::MkFixed`)
                t.targets[*site as usize] = None;
                return Ok((Ty::K(k), Cst::Var));
            }
            if let (false, Some((_, k))) = (*inout, tuple_plan(it, f, &ks)) {
                // (`comptime::specialise` writes it out)
                t.targets[*site as usize] = None;
                return Ok((Ty::K(k), Cst::Var));
            }
            if let (false, Some((names, from))) = (*inout, named_plan(it, f, &ks)) {
                // (`comptime::specialise` writes it out)
                t.targets[*site as usize] = None;
                let es: Vec<Kind> = from.iter().map(|x| x.2).collect();
                return Ok((Ty::K(tuar_vm::tier::ntuple_kind(&names, &es)), Cst::Var));
            }
            // (`ad::ad_ops` writes it out)
            if let (true, "#namedtuple", [n, v]) = (jit.ad_fusing, call_name(op), &ks[..]) {
                if let Some((names, k)) = named_of_vector(*n, *v) {
                    t.targets[*site as usize] = None;
                    return Ok((Ty::K(tuar_vm::tier::ntuple_kind(&names, &vec![k; names.len()])), Cst::Var));
                }
            }
            // (`ad::ad_ops` writes it out)
            if jit.ad_fusing && !*inout && crate::ad::written_out(it, f, call_name(op), &ks)? {
                t.targets[*site as usize] = None;
                return Ok((Ty::Bottom, Cst::Unk));
            }
            if !*inout {
                if let Some(per) = comptime::unroll_args(it, f, &ks, &ls) {
                    let ty = unrolled_ty(it, jit, ks[0], per)?;
                    t.targets[*site as usize] = None;
                    return Ok((ty, Cst::Var));
                }
            }
            return call_ty(it, jit, f, ks, &ls, *site, *inout, t);
        }
        Op::CallVal { f, args, site, inout } => {
            let (Some(mut ks), Ty::K(fk)) = (kinds(t, args), t.tys[*f as usize]) else { return Ok((Ty::Bottom, Cst::Unk)) };
            if *inout && !matches!(fk, Kind::Closure(_) | Kind::Func(_)) {
                return bail(format!("in-out call of a value of type {}", fk.name()));
            }
            if let Kind::Struct(_) | Kind::Rec(_) | Kind::MRef(_) = fk {
                // `(o::T)(x...)`: a method of `#functor`, the object first (as T0)
                let Some(g @ Value::Func(_)) = it.global_value("#functor").cloned() else { return bail("call of a struct that has no call method") };
                let mut ls = lits(t, args);
                ks.insert(0, fk);
                ls.insert(0, None);
                return call_ty(it, jit, &g, ks, &ls, *site, false, t);
            }
            let Some(fv) = tuar_vm::tier::callable(fk) else { return bail(format!("call of a value of type {}", fk.name())) };
            // (an operator or `mod` passed as a function: `comptime::specialise` makes it the
            // operation)
            if let (false, Some((_, k))) = (*inout, tuple_plan(it, &fv, &ks)) {
                t.targets[*site as usize] = None;
                return Ok((Ty::K(k), Cst::Var));
            }
            // (`ad::ad_ops` makes it a direct call, and writes that out)
            if let (true, false, Value::Func(fid)) = (jit.ad_fusing, *inout, &fv) {
                if crate::ad::written_out(it, &fv, &it.fns[*fid as usize].name, &ks)? {
                    t.targets[*site as usize] = None;
                    return Ok((Ty::Bottom, Cst::Unk));
                }
            }
            let mut ls = lits(t, args);
            if let Kind::Closure(_) = fk {
                let caps = fk.elts().unwrap();
                ks.extend(caps.iter().copied());
                ls.extend(caps.iter().map(|k| comptime::kind_lit(*k)));
            }
            let fv = if *inout { inout_callee(it, fv)? } else { fv };
            return call_ty(it, jit, &fv, ks, &ls, *site, *inout && callee_inout(it, &fv) != 0, t);
        }
        _ => {}
    }
    let ty = plain_ty(it, jit, op, t, finals)?;
    let c = |v: &V| t.cst[*v as usize];
    let known2 = |a: &V, b: &V, f: &dyn Fn(Lit, Lit) -> Option<Lit>| match (c(a), c(b)) {
        (Cst::Unk, _) | (_, Cst::Unk) => Cst::Unk,
        (Cst::Lit(x), Cst::Lit(y)) => f(x, y).map_or(Cst::Var, Cst::Lit),
        _ => Cst::Var,
    };
    let cst = match op {
        Op::Undef => Cst::Unk,
        Op::Const(l) => Cst::Lit(*l),
        Op::Bin(o, a, b) => {
            let by_kind = match (t.tys[*a as usize], t.tys[*b as usize]) {
                (Ty::K(x), Ty::K(y)) => comptime::kinds_eq(*o, x, y),
                _ => None,
            };
            match by_kind {
                Some(r) => Cst::Lit(Lit::Bool(r)),
                None => known2(a, b, &|x, y| comptime::fold_bin(*o, x, y)),
            }
        }
        Op::And(a, b) => match (c(a), c(b)) {
            (Cst::Lit(Lit::Bool(false)), _) | (_, Cst::Lit(Lit::Bool(false))) => Cst::Lit(Lit::Bool(false)),
            _ => known2(a, b, &|x, y| match (x, y) {
                (Lit::Bool(x), Lit::Bool(y)) => Some(Lit::Bool(x & y)),
                _ => None,
            }),
        },
        Op::Or(a, b) => match (c(a), c(b)) {
            (Cst::Lit(Lit::Bool(true)), _) | (_, Cst::Lit(Lit::Bool(true))) => Cst::Lit(Lit::Bool(true)),
            _ => known2(a, b, &|x, y| match (x, y) {
                (Lit::Bool(x), Lit::Bool(y)) => Some(Lit::Bool(x | y)),
                _ => None,
            }),
        },
        Op::Cut(a) => match t.tys[*a as usize] {
            Ty::K(Kind::Int) => c(a),
            Ty::Bottom => Cst::Unk,
            _ => Cst::Lit(Lit::Int(crate::ir::NO_CUT)),
        },
        Op::Not(a) => match c(a) {
            Cst::Lit(Lit::Bool(x)) => Cst::Lit(Lit::Bool(!x)),
            Cst::Unk => Cst::Unk,
            _ => Cst::Var,
        },
        Op::Neg(a) => match c(a) {
            Cst::Lit(Lit::Int(x)) => Cst::Lit(Lit::Int(x.wrapping_neg())),
            Cst::Lit(Lit::Float(x)) if !x.is_nan() => Cst::Lit(Lit::Float(-x)),
            Cst::Unk => Cst::Unk,
            _ => Cst::Var,
        },
        Op::Select(s, a, b) => match c(s) {
            Cst::Lit(Lit::Bool(x)) => c(if x { a } else { b }),
            Cst::Unk => Cst::Unk,
            _ => c(a).join(c(b)),
        },
        Op::TypeAssert(a, _) => c(a),
        Op::InBounds(a, rs) => match (t.tys[*a as usize], rs.len()) {
            (Ty::Bottom, _) => Cst::Unk,
            (Ty::K(Kind::VecF | Kind::VecI | Kind::VecB), 1) | (Ty::K(Kind::MatF | Kind::MatI), 1 | 2) | (Ty::K(Kind::Arr3F | Kind::Arr3I), 1 | 3) => Cst::Var,
            (Ty::K(Kind::SArr(_)), _) => Cst::Var,
            _ => Cst::Lit(Lit::Bool(true)),
        },
        Op::Len(a) => match c(a) {
            _ if matches!(t.tys[*a as usize], Ty::K(Kind::Tuple(_) | Kind::SArr(_))) => match t.tys[*a as usize] {
                Ty::K(k) => Cst::Lit(Lit::Int(k.elts().unwrap().len() as i64)),
                _ => unreachable!(),
            },
            Cst::Lit(Lit::Arr(id)) => Cst::Lit(Lit::Int(tuar_vm::tier::const_array(id).len() as i64)),
            Cst::Unk => Cst::Unk,
            _ => Cst::Var,
        },
        Op::Elt(a, idx) | Op::Index(a, idx) => match (c(a), &idx[..]) {
            (Cst::Lit(Lit::Arr(id)), [i]) => match c(i) {
                Cst::Lit(Lit::Int(i)) => {
                    let arr = tuar_vm::tier::const_array(id);
                    match usize::try_from(i - 1).ok().filter(|i| *i < arr.len()).map(|i| arr.get(i)) {
                        Some(Value::Float(x)) => Cst::Lit(Lit::Float(x)),
                        Some(Value::Int(x)) => Cst::Lit(Lit::Int(x)),
                        Some(Value::Bool(x)) => Cst::Lit(Lit::Bool(x)),
                        _ => Cst::Var,
                    }
                }
                Cst::Unk => Cst::Unk,
                _ => Cst::Var,
            },
            (Cst::Unk, _) => Cst::Unk,
            _ => Cst::Var,
        },
        _ => Cst::Var,
    };
    Ok((ty, cst))
}

fn plain_ty(it: &Interp, jit: &mut Jit, op: &Op, t: &mut Typed, finals: &HashMap<(V, u32), V>) -> IResult<Ty> {
    let tys = &t.tys;
    let ty = |v: &V| tys[*v as usize];
    let need_bool = |x: Ty| match x {
        Ty::Bottom | Ty::K(Kind::Bool) => Ok(()),
        Ty::K(k) => bail(format!("non-boolean ({}) condition", k.name())),
    };
    let ints = |xs: &[V]| -> IResult<()> {
        match xs.iter().all(|x| matches!(ty(x), Ty::K(Kind::Int) | Ty::Bottom)) {
            true => Ok(()),
            false => bail("non-integer index"),
        }
    };
    Ok(match op {
        Op::Undef => Ty::Bottom,
        Op::Const(l) => Ty::K(match l {
            Lit::Nothing => Kind::Nothing,
            Lit::Bool(_) => Kind::Bool,
            Lit::Int(_) => Kind::Int,
            Lit::Float(_) => Kind::Float,
            Lit::Func(fid) => Kind::Func(*fid),
            Lit::Const(id) => Kind::Const(*id),
            Lit::Arr(_) if jit.is_aot() => return bail("constant array"),
            Lit::Arr(_) => comptime::lit_kind(*l),
        }),
        Op::Bail(why) => return bail(why.to_string()),
        Op::FieldPart(..) => unreachable!("made after inference (`ir::split_fields`)"),
        Op::Call { .. } | Op::CallVal { .. } => unreachable!("op_ty"),
        Op::MkClosure(lam, xs) => {
            if jit.is_aot() {
                return bail("closure");
            }
            match kinds(t, xs) {
                Some(ks) => Ty::K(tuar_vm::tier::closure_kind(lam, &ks)),
                None => Ty::Bottom,
            }
        }
        Op::BcastVal { f, args, site } => {
            let (Some(ks), Ty::K(fk)) = (kinds(t, args), ty(f)) else { return Ok(Ty::Bottom) };
            let Some(fv) = tuar_vm::tier::callable(fk) else { return bail(format!("broadcast of a value of type {}", fk.name())) };
            match fk {
                // (`ad::ad_ops`, `ad::expand_broadcasts`)
                Kind::Closure(_) if jit.ad_fusing && (ks.iter().any(|k| k.on_gpu()) || !ks.iter().any(|k| matches!(k, Kind::MatF | Kind::MatI))) => Ty::Bottom,
                Kind::Closure(_) => {
                    // a loop over one vector (`comptime::specialise`)
                    let vecs = ks.iter().filter(|k| k.is_array()).count();
                    if vecs != 1 || !ks.iter().all(|k| matches!(k, Kind::VecF | Kind::VecI | Kind::VecB | Kind::Float | Kind::Int | Kind::Bool)) {
                        return bail("broadcast of a closure over several arrays or a matrix");
                    }
                    let mut elts: Vec<Kind> = ks.iter().map(|k| elt_kind(*k).unwrap_or(*k)).collect();
                    elts.extend(fk.elts().unwrap().iter().copied());
                    t.targets[*site as usize] = Some(resolve(it, &fv, &elts)?);
                    match elt_call(it, jit, &fv, &elts)? {
                        Ty::Bottom => Ty::Bottom,
                        Ty::K(Kind::Float) => Ty::K(Kind::VecF),
                        Ty::K(Kind::Int) => Ty::K(Kind::VecI),
                        Ty::K(k) => return bail(format!("broadcast giving an array of {}", k.name())),
                    }
                }
                _ => bcast_kind(it, jit, &fv, None, &ks)?,
            }
        }
        Op::Bin(op, a, b) => match (ty(a), ty(b)) {
            (Ty::K(x), Ty::K(y)) if comptime::kinds_eq(*op, x, y).is_some() => Ty::K(Kind::Bool),
            (Ty::K(x), Ty::K(y)) => match bin_kind(*op, x, y).or_else(|| arr_bin_kind(*op, x, y)).or_else(|| fixed_bin_kind(*op, x, y)) {
                Some(k) => Ty::K(k),
                // (`ad::ad_ops` rewrites these)
                None if jit.ad_fusing && (matches!(x, Kind::Struct(_)) || matches!(y, Kind::Struct(_))) => Ty::Bottom,
                None if jit.ad_fusing && bool_bin_kind(*op, x, y).is_some() => Ty::K(bool_bin_kind(*op, x, y).unwrap()),
                None => {
                    return bail(format!("operator {} on {} and {}", op.name(), x.name(), y.name()));
                }
            },
            _ => Ty::Bottom,
        },
        Op::Neg(a) => match ty(a) {
            Ty::K(k @ (Kind::Int | Kind::Float)) => Ty::K(k),
            Ty::K(k) if fixed(k).is_some_and(|(_, e)| matches!(e, Kind::Int | Kind::Float)) => Ty::K(k),
            Ty::Bottom => Ty::Bottom,
            Ty::K(k @ (Kind::VecF | Kind::VecI | Kind::MatF)) if jit.ad_fusing => Ty::K(k),
            Ty::K(Kind::Struct(_)) if jit.ad_fusing => Ty::Bottom,
            Ty::K(k) => return bail(format!("negation of {}", k.name())),
        },
        Op::Cut(a) => match ty(a) {
            Ty::Bottom => Ty::Bottom,
            _ => Ty::K(Kind::Int),
        },
        Op::Not(a) => {
            need_bool(ty(a))?;
            Ty::K(Kind::Bool)
        }
        Op::And(a, b) | Op::Or(a, b) => {
            need_bool(ty(a))?;
            need_bool(ty(b))?;
            Ty::K(Kind::Bool)
        }
        Op::Final(c) => match (finals.get(&(*c, 0)), ty(c)) {
            (_, Ty::Bottom) => Ty::Bottom,
            (Some(a), _) => ty(a),
            (None, _) => return bail("final value of a non-in-out call"),
        },
        Op::FinalAt(c, k) => match (finals.get(&(*c, *k)), ty(c)) {
            (_, Ty::Bottom) => Ty::Bottom,
            (Some(a), _) => ty(a),
            (None, _) => return bail("final value of a non-in-out call"),
        },
        Op::Select(c, a, b) => {
            need_bool(ty(c))?;
            match join(ty(a), ty(b)) {
                Some(x) => x,
                None => return bail("select of different types"),
            }
        }
        Op::SetElt(a, idx, v) => {
            ints(idx)?;
            match (ty(a), idx.len(), ty(v)) {
                (Ty::Bottom, ..) | (_, _, Ty::Bottom) => ty(a),
                (Ty::K(Kind::VecF), 1, Ty::K(Kind::Float | Kind::Int))
                | (Ty::K(Kind::MatF), 1 | 2, Ty::K(Kind::Float | Kind::Int))
                | (Ty::K(Kind::VecI), 1, Ty::K(Kind::Int))
                | (Ty::K(Kind::MatI), 1 | 2, Ty::K(Kind::Int))
                | (Ty::K(Kind::Arr3F), 1 | 3, Ty::K(Kind::Float | Kind::Int))
                | (Ty::K(Kind::Arr3I), 1 | 3, Ty::K(Kind::Int))
                | (Ty::K(Kind::VecB), 1, Ty::K(Kind::Bool)) => ty(a),
                _ => return bail("unsupported indexed assignment"),
            }
        }
        Op::InBounds(a, rs) => {
            for (l, h) in rs {
                ints(&[*l, *h])?;
            }
            match (ty(a), rs.len()) {
                (Ty::Bottom, _) => Ty::Bottom,
                (Ty::K(Kind::VecF | Kind::VecI | Kind::VecB), 1) | (Ty::K(Kind::MatF | Kind::MatI), 1 | 2) | (Ty::K(Kind::Arr3F | Kind::Arr3I), 1 | 3) => Ty::K(Kind::Bool),
                // the accesses it guards are unreachable (or they bail)
                _ => Ty::K(Kind::Bool),
            }
        }
        Op::Fill(v, dims) => {
            for d in dims {
                match ty(d) {
                    Ty::K(Kind::Int) | Ty::Bottom => {}
                    _ => return bail("non-integer array dimension"),
                }
            }
            match (ty(v), dims.len()) {
                (Ty::Bottom, _) => Ty::Bottom,
                (Ty::K(Kind::Float), 1) => Ty::K(Kind::VecF),
                (Ty::K(Kind::Int), 1) => Ty::K(Kind::VecI),
                (Ty::K(Kind::Float), 2) => Ty::K(Kind::MatF),
                (Ty::K(Kind::Int), 2) => Ty::K(Kind::MatI),
                (Ty::K(k), n) => return bail(format!("{n}-d array of {}", k.name())),
            }
        }
        Op::NewVec { like, .. } => match ty(like) {
            Ty::Bottom => Ty::Bottom,
            Ty::K(Kind::Float) => Ty::K(Kind::VecF),
            Ty::K(Kind::Int) => Ty::K(Kind::VecI),
            Ty::K(k) => return bail(format!("comprehension of {}", k.name())),
        },
        Op::VecLit(xs) => {
            let mut all_int = true;
            for x in xs {
                match ty(x) {
                    Ty::Bottom => return Ok(Ty::Bottom),
                    Ty::K(Kind::Int) => {}
                    Ty::K(Kind::Float) => all_int = false,
                    Ty::K(k) => return bail(format!("vector literal of {}", k.name())),
                }
            }
            Ty::K(if all_int { Kind::VecI } else { Kind::VecF })
        }
        // a `Ref` made in derivative code: which definition stands for it depends on what it holds
        Op::NewStruct(tuar_vm::value::REF_DEF, xs) => {
            let (x, t) = match (ty(&xs[0]), ty(&xs[1])) {
                (Ty::K(x), Ty::K(t)) => (x, t),
                _ => return Ok(Ty::Bottom),
            };
            let of = match t {
                Kind::Const(c) => match tuar_vm::tier::const_value(c) {
                    Value::Type(t) => Some((*t).clone()),
                    _ => None,
                },
                _ => None,
            };
            let x = match (of, x) {
                (Some(Type::Float64), Kind::Int) => Kind::Float,
                (Some(t), _) if t != Type::Any && t != x.jtype() => return bail(format!("a `Ref` of another type than its value ({})", x.name())),
                _ => x,
            };
            let Some(def) = tuar_vm::tier::ref_ad_def(&[x, t]) else { return bail("too many types of `Ref`") };
            tuar_vm::tier::add_ad_layout(def, vec![x, t]);
            Ty::K(Kind::Struct(def))
        }
        Op::NewStruct(def, xs) => {
            let layout = if jit.ad_fusing { tuar_vm::tier::struct_ad_layout(*def) } else { tuar_vm::tier::struct_layout(*def) };
            let layout = match layout {
                // (one with other fields: as the values it is built from)
                None if jit.ad_fusing => {
                    let mut ks = Vec::with_capacity(xs.len());
                    for (x, ft) in xs.iter().zip(&it.types.structs[*def as usize].types) {
                        match ty(x) {
                            Ty::Bottom => return Ok(Ty::Bottom),
                            Ty::K(Kind::Int) if *ft == Type::Float64 => ks.push(Kind::Float),
                            Ty::K(k) => ks.push(k),
                        }
                    }
                    Some(tuar_vm::tier::add_ad_layout(*def, ks))
                }
                l => l,
            };
            let Some(layout) = layout else {
                return bail(format!("struct {} (fields must be declared Float64, Int64 or Bool, and immutable)", it.types.structs[*def as usize].name));
            };
            for (x, fk) in xs.iter().zip(layout.iter()) {
                match (ty(x), fk) {
                    (Ty::Bottom, _) => return Ok(Ty::Bottom),
                    (Ty::K(Kind::Int | Kind::Float), Kind::Float) | (Ty::K(Kind::Int), Kind::Int) | (Ty::K(Kind::Bool), Kind::Bool) => {}
                    (Ty::K(k), fk) if k == *fk && matches!(k, Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF | Kind::MatI | Kind::Arr3F | Kind::Arr3I) => {}
                    // (a struct given as data field by field, `ad::expand_struct_params`)
                    (Ty::K(k), fk) if jit.ad_fusing && k == *fk => {}
                    (Ty::K(k), _) => return bail(format!("struct field of type {} from {}", fk.name(), k.name())),
                }
            }
            Ty::K(Kind::Struct(*def))
        }
        Op::GetField(o, field) => match ty(o) {
            Ty::Bottom => Ty::Bottom,
            Ty::K(Kind::Struct(def)) => {
                if let Some((g, sym)) = derived_property(it, def, field) {
                    // (`comptime::specialise` makes it the call)
                    return elt_call(it, jit, &g, &[Kind::Struct(def), sym]);
                }
                let d = &it.types.structs[def as usize];
                let Some(i) = d.fields.iter().position(|f| f == field) else {
                    return bail(format!("type {} has no field {field}", d.name));
                };
                if jit.ad_fusing && tuar_vm::tier::ad_arg_dropped(def, i) {
                    return bail(format!("the field `{field}` of the `{}` given as data holds a value of a type compiled code does not support", d.name));
                }
                match tuar_vm::tier::struct_ad_layout(def) {
                    Some(l) if jit.ad_fusing || tuar_vm::tier::struct_layout(def).is_some() => Ty::K(l[i]),
                    _ => return bail(format!("struct {} with array fields", d.name)),
                }
            }
            Ty::K(k @ (Kind::Rec(_) | Kind::MRef(_))) => {
                let (def, fs) = struct_parts(k).unwrap();
                if let Some((g, sym)) = derived_property(it, def, field) {
                    // (`comptime::specialise` makes it the call)
                    return elt_call(it, jit, &g, &[k, sym]);
                }
                let d = &it.types.structs[def as usize];
                let Some(i) = d.fields.iter().position(|f| f == field) else {
                    return bail(format!("type {} has no field {field}", d.name));
                };
                if fs[i] == tuar_vm::tier::DROPPED {
                    return bail(format!("the field `{field}` of a {} holds a value of a type compiled code does not support", d.name));
                }
                Ty::K(fs[i])
            }
            Ty::K(Kind::NTuple(id)) => {
                let (ns, es) = tuar_vm::tier::ntuple_parts(id);
                match ns.iter().position(|n| n == field) {
                    Some(i) if es[i] == tuar_vm::tier::DROPPED => {
                        return bail(format!("the field `{field}` of the named tuple given as data holds a value of a type compiled code does not support"));
                    }
                    Some(i) => Ty::K(es[i]),
                    None => return bail(format!("the named tuple has no field {field}")),
                }
            }
            Ty::K(k) => return bail(format!("field access on {}", k.name())),
        },
        Op::Bcast { f, op, args } => {
            let Some(ks) = kinds(t, args) else {
                return Ok(Ty::Bottom);
            };
            bcast_kind(it, jit, f, *op, &ks)?
        }
        Op::MkTuple(xs) => {
            let Some(ks) = kinds(t, xs) else {
                return Ok(Ty::Bottom);
            };
            if jit.is_aot() && ks.iter().any(|k| k.is_comptime()) {
                return bail("tuple of functions or strings");
            }
            Ty::K(tuar_vm::tier::tuple_kind(&ks))
        }
        Op::MkNamed(names, xs) => {
            let Some(ks) = kinds(t, xs) else {
                return Ok(Ty::Bottom);
            };
            if jit.is_aot() && ks.iter().any(|k| k.is_comptime()) {
                return bail("named tuple of functions or strings");
            }
            Ty::K(tuar_vm::tier::ntuple_kind(names, &ks))
        }
        Op::MkFixed(id, xs) => match kinds(t, xs) {
            Some(_) => Ty::K(Kind::SArr(*id)),
            None => Ty::Bottom,
        },
        Op::Part(a, i) => match ty(a) {
            Ty::Bottom => Ty::Bottom,
            Ty::K(k) => Ty::K(tuple_elt(k, *i as i64)?),
        },
        Op::Inc(_) | Op::Dec(_) => Ty::K(Kind::Nothing),
        Op::Push(a) => match ty(a) {
            Ty::Bottom | Ty::K(Kind::Float | Kind::Int | Kind::Bool) => Ty::K(Kind::Nothing),
            Ty::K(k) => return bail(format!("tape push of {}", k.name())),
        },
        Op::Pop(k) => Ty::K(*k),
        Op::Unique(a) => ty(a),
        Op::Len(a) => match ty(a) {
            Ty::K(k) if k.is_array() => Ty::K(Kind::Int),
            // (a loop over a tuple: `comptime::specialise` puts in the length)
            Ty::K(Kind::Tuple(_) | Kind::SArr(_)) => Ty::K(Kind::Int),
            Ty::Bottom => Ty::Bottom,
            // (its `length` method: `ad::ad_ops`)
            Ty::K(Kind::Struct(_)) if jit.ad_fusing => Ty::Bottom,
            Ty::K(k) => return bail(format!("loop over {}", k.name())),
        },
        // `v[g]` with an Int vector `g`, while flattening for AD only: `ad::expand_gathers` turns
        // it into a loop of scalar reads (compiled code without AD leaves it to the runtime)
        // (an index not yet typed may still turn out to be a vector)
        Op::Index(_, idx) if jit.ad_fusing && idx.iter().any(|i| ty(i) == Ty::Bottom) => Ty::Bottom,
        // (a gather on the GPU: `ad::ad_ops`)
        Op::Index(a, idx) if jit.ad_fusing && idx.len() == 1 && matches!((ty(a), ty(&idx[0])), (Ty::K(k), Ty::K(i)) if (k.on_gpu() || i.on_gpu()) && matches!(k.as_cpu(), Kind::VecF | Kind::VecI) && i.as_cpu() == Kind::VecI) => {
            let Ty::K(k) = ty(a) else { unreachable!() };
            Ty::K(k.as_gpu().unwrap())
        }
        Op::Index(a, idx) if jit.ad_fusing && idx.len() == 1 && matches!(ty(&idx[0]), Ty::K(Kind::VecI | Kind::VecB)) && matches!(ty(a), Ty::K(Kind::VecF | Kind::VecI | Kind::VecB)) => ty(a),
        Op::Index(a, idx)
            if jit.ad_fusing
                && idx.len() == 2
                && ty(a) == Ty::K(Kind::MatF)
                && matches!((ty(&idx[0]), ty(&idx[1])), (Ty::K(Kind::VecI | Kind::VecB), Ty::K(Kind::Int)) | (Ty::K(Kind::Int), Ty::K(Kind::VecI | Kind::VecB))) =>
        {
            Ty::K(Kind::VecF)
        }
        // (while flattening, an array not yet typed may still turn out to be gathered from)
        // (a struct's `getindex` method: `ad::ad_ops`)
        Op::Index(a, _) if jit.ad_fusing && matches!(ty(a), Ty::Bottom | Ty::K(Kind::Struct(_))) => Ty::Bottom,
        Op::Elt(a, _) if jit.ad_fusing && matches!(ty(a), Ty::K(Kind::Struct(_))) => Ty::Bottom,
        Op::InBounds(a, _) if jit.ad_fusing && matches!(ty(a), Ty::K(Kind::Struct(_))) => Ty::K(Kind::Bool),
        // `nt[:a]`: an element (`comptime::specialise` makes it a `Part`)
        Op::Index(a, idx) if idx.len() == 1 && matches!(ty(a), Ty::K(Kind::NTuple(_))) && matches!(ty(&idx[0]), Ty::K(Kind::Const(_))) => {
            let (Ty::K(Kind::NTuple(id)), Ty::K(Kind::Const(c))) = (ty(a), ty(&idx[0])) else { unreachable!() };
            let Value::Sym(name) = tuar_vm::tier::const_value(c) else { return bail("named tuple indexed by a constant that is not a symbol") };
            let (names, ks) = tuar_vm::tier::ntuple_parts(id);
            match names.iter().position(|n| *n == name) {
                Some(j) => Ty::K(ks[j]),
                None => return bail(format!("named tuple has no field {name}")),
            }
        }
        Op::Index(a, idx) | Op::Elt(a, idx) => {
            ints(idx)?;
            match (ty(a), idx.len()) {
                (Ty::K(k @ Kind::Tuple(_)), 1) => match t.cst[idx[0] as usize] {
                    Cst::Lit(Lit::Int(i)) => Ty::K(tuple_elt(k, i - 1)?),
                    Cst::Unk => Ty::Bottom,
                    // a chain of selects (`comptime::specialise`)
                    _ if uniform_scalar(k).is_some() => Ty::K(uniform_scalar(k).unwrap()),
                    _ => return bail("tuple index that is not a constant"),
                },
                // (`comptime::specialise`: a part, a chain of selects, or the runtime's `getindex`)
                (Ty::K(k @ Kind::SArr(_)), n) if fixed(k).is_some_and(|(d, _)| n == 1 || n == d.len()) => Ty::K(fixed(k).unwrap().1),
                (Ty::K(Kind::VecF), 1) | (Ty::K(Kind::MatF), 1 | 2) | (Ty::K(Kind::Arr3F), 1 | 3) => Ty::K(Kind::Float),
                (Ty::K(Kind::VecI), 1) | (Ty::K(Kind::MatI), 1 | 2) | (Ty::K(Kind::Arr3I), 1 | 3) => Ty::K(Kind::Int),
                (Ty::K(Kind::VecB), 1) => Ty::K(Kind::Bool),
                (Ty::Bottom, _) => Ty::Bottom,
                (Ty::K(k), _) if k.on_gpu() => return bail("a GPU array read one element at a time, or in a way that has no derivative there: work on whole arrays, or use `cpu(x)`"),
                _ => return bail("unsupported indexing"),
            }
        }
        Op::SetIndex(a, idx, v) => {
            ints(idx)?;
            let ok = match (ty(a), idx.len(), ty(v)) {
                (Ty::Bottom, ..) | (_, _, Ty::Bottom) => true,
                (Ty::K(Kind::VecF), 1, Ty::K(Kind::Float | Kind::Int)) => true,
                (Ty::K(Kind::MatF), 1 | 2, Ty::K(Kind::Float | Kind::Int)) => true,
                (Ty::K(Kind::VecI), 1, Ty::K(Kind::Int)) => true,
                (Ty::K(Kind::MatI), 1 | 2, Ty::K(Kind::Int)) => true,
                (Ty::K(Kind::Arr3F), 1 | 3, Ty::K(Kind::Float | Kind::Int)) => true,
                (Ty::K(Kind::Arr3I), 1 | 3, Ty::K(Kind::Int)) => true,
                (Ty::K(Kind::VecB), 1, Ty::K(Kind::Bool)) => true,
                _ => false,
            };
            if !ok {
                return bail("unsupported indexed assignment");
            }
            ty(a)
        }
        Op::TypeAssert(a, want) => match (ty(a), type_kind(want)) {
            (Ty::Bottom, _) => Ty::Bottom,
            (Ty::K(k), Some(k2)) if k == k2 => Ty::K(k),
            (Ty::K(k), None) if it.types.subtype(&k.jtype(), want) => Ty::K(k),
            (Ty::K(k), _) => return bail(format!("{} where {want:?} is required", k.name())),
        },
        Op::Check(Check::NotMatrix, a) => match ty(a) {
            Ty::K(k) if it.types.subtype(&k.jtype(), &Type::Array(None, Some(2))) => return bail("comprehension over a matrix"),
            _ => Ty::K(Kind::Nothing),
        },
        Op::Check(Check::StepNonzero | Check::BroadcastLen | Check::FixedIndex(_), _) => Ty::K(Kind::Nothing),
    })
}

pub fn node_name(n: &Node) -> &'static str {
    use Node::*;
    match n {
        Const(_) => "constant",
        Local(_) | SetLocal(..) => "local",
        Global(_) | SetGlobal(..) => "global variable",
        Line(_) => "line",
        Block(_) => "block",
        If(..) => "if",
        And(..) | Or(..) | Not(_) => "boolean operator",
        While(..) | ForRange { .. } | ForIter { .. } => "loop",
        Return(_) | Break | Continue => "jump",
        Bin(..) | Neg(..) => "operator",
        Call { .. } => "call",
        CallInout { .. } => "in-out call",
        Tuple(_) => "tuple",
        NamedTuple(..) => "named tuple",
        Vect(_) | HCat(_) | VCat(_) | TypedVect(..) => "array literal",
        Comprehension { .. } => "comprehension",
        Index(..) => "indexing",
        SetIndex { .. } => "indexed assignment",
        GetField(..) | SetField { .. } => "field access",
        SetPath { .. } => "nested assignment",
        Release(..) => "block",
        MakeClosure { .. } => "closure",
        CCall(_) => "ccall",
        SelfClosure | SiblingClosure(..) => "recursive local function",
        StrCat(_) => "string interpolation",
        Broadcast { .. } | BroadcastAssign { .. } => "broadcast",
        Destructure { .. } => "destructuring",
        TypeAssert(..) => "type assertion",
        Try { .. } => "try",
        Measure(..) | Bench { .. } => "timing macro",
        CodeIr { .. } => "@code_ir",
        Assert(..) => "@assert",
        Show(..) => "@show",
        NewStruct(..) => "struct constructor",
        TypeVal(_) => "type",
    }
}
