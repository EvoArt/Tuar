//! Lowering: surface `Expr` → executable `Node` trees with resolved variables.
//!
//! Scoping (see PLAN.md): function bodies have one local scope plus nested scopes for `for`/`let`/
//! comprehension variables. At top level, assigned names are globals. Closures capture by value;
//! assigning to a captured variable is an error.
use crate::interp::{Interp, TuarError};
use crate::value::{Sym, Type, Value};
use tuar_syntax::Expr;
use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
    Rem,
    IntDiv,
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
    Egal,
    NotEgal,
}

impl BinOp {
    pub fn from_name(s: &str) -> Option<BinOp> {
        Some(match s {
            "+" => BinOp::Add,
            "-" => BinOp::Sub,
            "*" => BinOp::Mul,
            "/" => BinOp::Div,
            "^" => BinOp::Pow,
            "%" | "rem" => BinOp::Rem,
            "÷" | "div" => BinOp::IntDiv,
            "<" => BinOp::Lt,
            "<=" | "≤" => BinOp::Le,
            ">" => BinOp::Gt,
            ">=" | "≥" => BinOp::Ge,
            "==" => BinOp::Eq,
            "!=" | "≠" => BinOp::Ne,
            "===" | "≡" => BinOp::Egal,
            "!==" | "≢" => BinOp::NotEgal,
            _ => return None,
        })
    }
    pub fn name(self) -> &'static str {
        match self {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mul => "*",
            BinOp::Div => "/",
            BinOp::Pow => "^",
            BinOp::Rem => "%",
            BinOp::IntDiv => "÷",
            BinOp::Lt => "<",
            BinOp::Le => "<=",
            BinOp::Gt => ">",
            BinOp::Ge => ">=",
            BinOp::Eq => "==",
            BinOp::Ne => "!=",
            BinOp::Egal => "===",
            BinOp::NotEgal => "!==",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LValue {
    Local(u32),
    Global(u32),
}

pub enum Pattern {
    Slot(u32),
    Tuple(Vec<Pattern>),
}

pub struct Arg {
    pub node: Node,
    pub splat: bool,
}

/// Monomorphic inline cache for a call site: (epoch, function id, arg-type key) → method index.
#[derive(Default)]
pub struct CallCache {
    pub epoch: Cell<u32>,
    pub fid: Cell<u32>,
    pub key: Cell<u64>,
    pub method: Cell<u32>,
    /// The JIT declined this method for these argument types: skip the tier-up check.
    pub t0: Cell<bool>,
}

/// The lambdas of a group of local functions that call each other (`Node::SiblingClosure`), set
/// once the last of them is lowered. Every member has the same captures, in the same order.
#[derive(Default)]
pub struct SiblingGroup {
    pub lams: std::cell::OnceCell<Vec<Rc<Lambda>>>,
}

pub enum Node {
    Const(Value),
    Local(u32),
    SetLocal(u32, Box<Node>),
    Global(u32),
    SetGlobal(u32, Box<Node>),
    Line(u32),
    Block(Vec<Node>),
    If(Box<Node>, Box<Node>, Box<Node>),
    And(Box<Node>, Box<Node>),
    Or(Box<Node>, Box<Node>),
    Not(Box<Node>),
    While(Box<Node>, Box<Node>),
    ForRange { slot: u32, start: Box<Node>, step: Option<Box<Node>>, stop: Box<Node>, body: Box<Node> },
    ForIter { pat: Pattern, iter: Box<Node>, body: Box<Node> },
    Return(Box<Node>),
    Break,
    Continue,
    /// Built-in binary operator with numeric fast path; `fid` is the generic function fallback.
    Bin(BinOp, u32, Box<Node>, Box<Node>),
    Neg(u32, Box<Node>),
    Call { f: Box<Node>, args: Vec<Arg>, kw: Vec<(Sym, Node)>, cache: CallCache },
    /// `f!(x, ...)`: an in-out call (PLAN.md decision 4). `places` are the arguments that are
    /// variables; those the callee's in-out set (`Interp::inout_mask`) names are moved into the
    /// call and written back. `after` writes back other place arguments (`c.v`, `@view a[i]`),
    /// evaluated into temporaries that are among `places`, when the callee's set names them.
    CallInout { f: Box<Node>, args: Vec<Arg>, kw: Vec<(Sym, Node)>, places: Vec<InoutPlace>, after: Vec<(u32, Node)> },
    Tuple(Vec<Arg>),
    NamedTuple(Vec<Sym>, Vec<Node>),
    Vect(Vec<Arg>),
    HCat(Vec<Node>),
    VCat(Vec<Vec<Node>>),
    TypedVect(Box<Node>, Vec<Node>),
    /// `flatten`: nested `for`; each body value is a vector to concatenate
    Comprehension { specs: Vec<(Pattern, Node)>, filter: Option<Box<Node>>, body: Box<Node>, flatten: bool },
    Index(Box<Node>, Vec<Node>),
    SetIndex { target: LValue, idx: Vec<Node>, val: Box<Node>, broadcast: bool },
    /// `x.f`; the cell caches (struct def + 1) << 32 | field index.
    GetField(Box<Node>, Sym, Cell<u64>),
    /// `obj.field = val`; `target`: the variable `obj` is (a `setproperty!` method updates it in
    /// place, as an in-out call).
    SetField { obj: Box<Node>, field: Sym, val: Box<Node>, target: Option<LValue> },
    /// A nested place: `c.v[1] = x`, `a[1][2] .= x`, `push!(c.v, x)`, and writes to a captured
    /// variable. Read, modify, write back, moving each container out of its parent meanwhile (so
    /// that it stays unique and is updated in place).
    SetPath { root: PathRoot, steps: Vec<PathStep>, op: Box<PathOp> },
    /// `ccall` (`ffi.rs`)
    CCall(Box<crate::ffi::CCall>),
    /// Evaluate, then clear these (temporary) slots, so that they keep no reference alive.
    Release(Vec<u32>, Box<Node>),
    MakeClosure { lam: Rc<Lambda>, captures: Vec<Node> },
    /// The running closure, in the body of a local function that calls itself.
    SelfClosure,
    /// Local function `i` of the running closure's group (local functions that call each other,
    /// see `Lowerer::lower_block`): made from the running closure's captures, which all members share.
    SiblingClosure(Rc<SiblingGroup>, u32),
    StrCat(Vec<Node>),
    /// `f.(args...)` / `a .+ b`
    Broadcast { f: Box<Node>, op: Option<BinOp>, args: Vec<Node>, kw: Vec<(Sym, Node)> },
    BroadcastAssign { target: LValue, val: Box<Node> },
    Destructure { targets: Vec<LValue>, val: Box<Node> },
    /// `x::T`; convert instead of raising (`x::T = v`, a function's return type)?
    TypeAssert(Box<Node>, Type, bool),
    /// `catch: None`: `try ... finally ... end`, which rethrows after the `finally` block
    Try { body: Box<Node>, var: Option<LValue>, catch: Option<Box<Node>>, finally: Option<Box<Node>> },
    /// `@time`, `@elapsed`, `@allocated`, `@allocations`
    Measure(Measure, Box<Node>),
    /// `@btime` / `@belapsed` (BenchmarkTools): evaluate `body` repeatedly, `setup` before each
    /// sample; `opts` are `evals`, `samples`, `seconds`.
    Bench { elapsed: bool, body: Box<Node>, setup: Option<Box<Node>>, opts: Vec<(Sym, Node)> },
    /// `@code_ir f(args...)` (typed SSA) / `@code_native f(args...)` (Cranelift IR)
    CodeIr { native: bool, f: Box<Node>, args: Vec<Arg> },
    Assert(Box<Node>, String),
    Show(String, Box<Node>),
    NewStruct(u32, usize),
    /// Lower a value-level type expression lazily (e.g. `Vector{Float64}` used as a value).
    TypeVal(Type),
}

/// An argument of an in-out call that is a variable: the argument in position `pos` (counting
/// from 0) reads `lv`; `root` is the variable whose value the argument is part of (`lv` itself, or
/// for a temporary standing in for `c.v`, `c`), for the check that no two in-out arguments
/// overlap (`name`: its name, for the message).
#[derive(Clone)]
pub struct InoutPlace {
    pub pos: u32,
    pub lv: LValue,
    pub root: Option<LValue>,
    pub name: Sym,
    /// Which part of `root`'s value it is (empty: all of it).
    pub path: Rc<[PathKey]>,
}

/// A step of an in-out argument's path, as far as it is known without evaluating anything: enough
/// to tell `axs[1, 2]` from `axs[1, k]` when `k` is not 2 (`Interp::disjoint_places`).
pub enum PathKey {
    Field(Sym),
    Index(Vec<KeyIndex>),
    Unknown,
}

pub enum KeyIndex {
    Int(i64),
    Var(LValue),
    Unknown,
}

/// The function a parameter is passed to in an in-out call, at a position other than the first:
/// whether that changes the parameter depends on the callee's in-out set (`Interp::inout_mask`).
#[derive(Clone, Copy, Debug)]
pub enum DepCallee {
    Global(u32),
    Func(u32),
    /// A local closure or any other value: assumed to change it.
    Unknown,
}

#[derive(Clone, Copy, Debug)]
pub struct InoutDep {
    pub param: u32,
    pub callee: DepCallee,
    pub pos: u32,
}

pub enum PathRoot {
    Var(LValue),
    /// Not a variable that can be written (a captured one, by name, or any other expression: ""):
    /// the write must go through a mutable struct.
    Value(Box<Node>, Sym),
}

pub enum PathStep {
    Field(Sym),
    Index(Vec<Node>),
    /// `@view x[i...]`, or `x[i...]` under `@views`: a slice that is written back
    View(Vec<Node>),
}

pub enum PathOp {
    Index { idx: Vec<Node>, val: Node, broadcast: bool },
    Field { field: Sym, val: Node },
    Broadcast { val: Node },
    /// In-out call; the first argument is the place. `places` and `after` are those of
    /// `Node::CallInout` for the other arguments (`places` also lists the path's root at 0).
    Call { f: Node, rest: Vec<Arg>, kw: Vec<(Sym, Node)>, places: Vec<InoutPlace>, after: Vec<(u32, Node)> },
    /// Replace the value at the place (an in-out argument's write-back).
    Replace { val: Node },
}

impl PathOp {
    pub fn for_each_child(&self, g: &mut dyn FnMut(&Node)) {
        match self {
            PathOp::Index { idx, val, .. } => {
                idx.iter().for_each(|n| g(n));
                g(val)
            }
            PathOp::Field { val, .. } | PathOp::Broadcast { val } | PathOp::Replace { val } => g(val),
            PathOp::Call { f, rest, kw, after, .. } => {
                g(f);
                rest.iter().for_each(|a| g(&a.node));
                kw.iter().for_each(|(_, n)| g(n));
                after.iter().for_each(|(_, n)| g(n));
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Measure {
    Time,
    Elapsed,
    Allocated,
    Allocations,
}

pub struct KwParam {
    pub name: Sym,
    pub slot: u32,
    pub default: Option<Node>,
}

pub struct Lambda {
    pub name: Sym,
    pub nparams: usize,
    pub vararg: bool,
    pub capture_slots: Vec<u32>,
    pub kwparams: Vec<KwParam>,
    /// `kwargs...`: the slot receiving the other keyword arguments as a named tuple.
    pub kwrest: Option<u32>,
    pub nslots: usize,
    pub body: Node,
    /// A `!` function with parameters: its first parameter is in-out.
    pub inout: bool,
    /// In-out parameters found in the body (bit k: parameter k): the first of a `!` function, and
    /// the others that the body changes in place (`x[i] = v`, `x.f = v`, `x .= v`, `g!(x, ...)`,
    /// nested places rooted at `x`) and never reassigns. Only for `!` functions.
    pub inout_own: u64,
    /// Parameters (other than the first) passed to in-out calls at other positions: in-out if the
    /// callee's in-out set has that position (resolved by `Interp::inout_mask`).
    pub inout_deps: Vec<InoutDep>,
    /// Parameters other than the first that the body reassigns: an in-out call hands back the
    /// value passed in, not the parameter's final value.
    pub inout_rebound: u64,
    pub slot_names: Vec<Sym>,
    pub line: u32,
    /// The file it was defined in (empty in the standard library).
    pub file: Sym,
    /// A local function that calls itself by name: its name in its body is the running closure
    /// (`Node::SelfClosure`), not a capture (which would be undefined when the closure is made).
    pub self_ref: bool,
    /// Parameters (slots) the body writes into through a field (`p.a[i] = v`) and does not
    /// return: if one holds an immutable struct or NamedTuple, the caller will not see the write,
    /// which is warned about when it happens (`warn::lost_field_write`).
    pub field_suspects: Vec<u32>,
    /// This stands for a call of another function with these keyword arguments, whose values come
    /// after the others (derivative code only: `Lambda::with_keywords`).
    pub with: Option<(Rc<Lambda>, Vec<Sym>)>,
    /// Tier state per argument-type key (see `tier.rs`).
    pub tier: std::cell::RefCell<Vec<crate::tier::TierSlot>>,
}

impl Lambda {
    /// `lam` as a function that also takes the keyword arguments `names`, in that order, after its
    /// own; `None` if it does not have them all.
    pub fn with_keywords(lam: &Rc<Lambda>, names: &[Sym]) -> Option<Lambda> {
        let slots: Option<Vec<u32>> = names.iter().map(|n| lam.kwparams.iter().find(|p| p.name == *n).map(|p| p.slot)).collect();
        let slots = slots.filter(|_| lam.kwrest.is_none() && !lam.vararg && !lam.inout)?;
        Some(Lambda {
            name: lam.name.clone(),
            nparams: lam.nparams,
            vararg: false,
            capture_slots: slots,
            kwparams: Vec::new(),
            kwrest: None,
            nslots: lam.nslots,
            body: Node::Const(Value::Nothing),
            inout: false,
            inout_own: 0,
            inout_deps: Vec::new(),
            inout_rebound: 0,
            slot_names: lam.slot_names.clone(),
            line: lam.line,
            file: lam.file.clone(),
            self_ref: false,
            field_suspects: Vec::new(),
            with: Some((lam.clone(), names.to_vec())),
            tier: Default::default(),
        })
    }

    /// Can it be called with `n` positional arguments?
    pub fn takes(&self, n: usize) -> bool {
        n == self.nparams || self.vararg && n + 1 >= self.nparams
    }

    /// Closure code `lam` as an in-out function (`mask`: the arguments it hands back), as
    /// `f!(x, ...)` calls it whatever its own name. It shares `lam`'s body (`with`).
    pub fn as_inout(lam: &Rc<Lambda>, mask: u64) -> Option<Lambda> {
        if lam.with.is_some() || lam.vararg || lam.self_ref || lam.nparams == 0 {
            return None;
        }
        Some(Lambda {
            name: lam.name.clone(),
            nparams: lam.nparams,
            vararg: false,
            capture_slots: lam.capture_slots.clone(),
            kwparams: Vec::new(),
            kwrest: None,
            nslots: lam.nslots,
            body: Node::Const(Value::Nothing),
            inout: true,
            inout_own: mask,
            inout_deps: Vec::new(),
            inout_rebound: lam.inout_rebound,
            slot_names: lam.slot_names.clone(),
            line: lam.line,
            file: lam.file.clone(),
            self_ref: false,
            field_suspects: Vec::new(),
            with: Some((lam.clone(), Vec::new())),
            tier: Default::default(),
        })
    }
}

pub const KNOWN_MODULES: &[&str] = &[
    "Base", "Core", "Statistics", "LinearAlgebra", "Random", "Printf", "Main", "BenchmarkTools", "InteractiveUtils", "Distributions", "StatsFuns", "SpecialFunctions",
    "LogExpFunctions", "StatsBase", "CSV", "DataFrames", "GLM", "StatsModels", "StatsAPI", "PracticalBayesianRegression", "JuliaCall", "Threads", "Iterators", "Meta", "Sys", "StaticArrays",
    "Test", "Docs", "GC", "Libdl", "Dates", "Base64", "DelimitedFiles", "Pkg", "PPL", "PracticalBayes", "Turing", "Tables", "Logging", "PDMats", "StableRNGs", "Downloads", "p7zip_jll", "DataAPI", "SparseArrays", "CHOLMOD", "ForwardDiff",
];

thread_local! {
    /// Julia packages that Tuar's standard library stands in for in this run, because a
    /// `Project.toml` asked for it (`[tuar] replace = "stdlib"`, docs/packages.md).
    static REPLACED_MODULES: std::cell::RefCell<Vec<String>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Whether `s` names one of Tuar's standard-library modules (`using s` reads no package).
pub fn is_known_module(s: &str) -> bool {
    KNOWN_MODULES.contains(&s) || REPLACED_MODULES.with(|r| r.borrow().iter().any(|x| x == s))
}

/// From now on, `using s` is Tuar's standard library (a package replaced by it).
pub fn add_known_module(s: &str) {
    REPLACED_MODULES.with(|r| {
        let mut r = r.borrow_mut();
        if !r.iter().any(|x| x == s) {
            r.push(s.to_string());
        }
    })
}

/// Module-qualified names that are not the plain name in Tuar's flat namespace (`CSV.read` is not
/// Base's `read`).
pub fn qualified_name(module: &str, name: &str) -> Option<&'static str> {
    Some(match (module, name) {
        ("ForwardDiff", "gradient") => "_fd_gradient",
        ("ForwardDiff", "derivative") => "_fd_derivative",
        ("CHOLMOD", "Factor") => "_SparseFactor",
        ("CSV", "read") => "_CSV_read",
        ("CSV", "write") => "_CSV_write",
        ("CSV", "File") => "_CSV_File",
        ("Tables", "istable") => "_Tables_istable",
        ("Tables", "columntable") => "_Tables_columntable",
        ("Tables", "columns") => "_Tables_columntable",
        ("Tables", "rowtable") => "_Tables_rowtable",
        ("Tables", "rows") => "_Tables_rowtable",
        ("Tables", "columnnames") => "_Tables_columnnames",
        ("Tables", "getcolumn") => "_Tables_getcolumn",
        ("Tables", "rowcount") => "_Tables_rowcount",
        ("Tables", "columnaccess") => "_Tables_columnaccess",
        ("Tables", "rowaccess") => "_Tables_rowaccess",
        ("Printf", "Format") => "_PrintfFormat",
        ("Printf", "format") => "_printf_format",
        ("Downloads", "download") => "_download",
        ("p7zip_jll", "p7zip") => "_p7zip",
        ("Tables", "matrix") => "_Tables_matrix",
        ("Iterators", "take") => "_iter_take",
        ("Iterators", "drop") => "_iter_drop",
        ("Iterators", "product") => "_iter_product",
        ("Iterators", "flatten") => "_iter_flatten",
        ("Iterators", "partition") => "_iter_partition",
        ("Iterators", "repeated") => "_iter_repeated",
        ("Iterators", "cycle") => "_iter_cycle",
        ("Iterators", "countfrom") => "_iter_countfrom",
        ("Iterators", "takewhile") => "_iter_takewhile",
        ("Iterators", "dropwhile") => "_iter_dropwhile",
        ("Meta", "parse") => "_meta_parse",
        ("GC", "gc") => "_gc",
        ("Libdl", "dlext") => "_dlext",
        ("Pkg", "add") => "_Pkg_add",
        ("Pkg", "develop") => "_Pkg_develop",
        ("Pkg", "rm") => "_Pkg_rm",
        ("Pkg", "update") => "_Pkg_update",
        ("Pkg", "instantiate") => "_Pkg_instantiate",
        ("Pkg", "status") => "_Pkg_status",
        ("Dates", "format") => "_Dates_format",
        ("Dates", "value") => "_Dates_value",
        // Julia's hook for computed docstrings; its default (`nothing`), as Tuar keeps no docstrings
        ("Docs", "getdoc") => "_docs_getdoc",
        ("Meta", "isexpr") => "_meta_isexpr",
        ("Sys", "iswindows") => "_iswindows",
        ("Sys", "islinux") => "_islinux",
        ("Sys", "isapple") => "_isapple",
        ("Sys", "isunix") => "_isunix",
        ("Iterators", "reverse") => "reverse",
        ("Iterators", "accumulate") => "accumulate",
        _ => return None,
    })
}

/// The standard-library module an expression names: `Iterators`, `Base.Iterators`.
fn known_module(e: &Expr) -> Option<&str> {
    match e {
        Expr::Sym(s) if is_known_module(s) => Some(s),
        Expr::Node(h, a) if h == "." && a.len() == 2 && known_module(&a[0]).is_some() => match &a[1] {
            Expr::Node(ih, n) if ih == "inert" => n[0].as_sym().filter(|s| is_known_module(s)),
            _ => None,
        },
        // (`PkgName.StatsModels`: a module the package uses)
        Expr::Node(h, a) if h == "." && a.len() == 2 && dotted_name(&a[0]) => match &a[1] {
            Expr::Node(ih, n) if ih == "inert" => n[0].as_sym().filter(|s| *s != "Main" && *s != "Base" && is_known_module(s)),
            _ => None,
        },
        _ => None,
    }
}

/// Is `e` a name that looks like a module's (`A`, `A.B`)?
fn dotted_name(e: &Expr) -> bool {
    match e {
        Expr::Sym(s) => s.starts_with(|c: char| c.is_uppercase()),
        Expr::Node(h, a) => h == "." && a.len() == 2 && dotted_name(&a[0]),
        _ => false,
    }
}

/// `T = typeof(x)` for the type variables of a signature that its body uses (`f(x::T) where T`):
/// where their values come from at run time. Names unnamed `::Type{T}` parameters.
pub fn static_params(params: &mut [ParamSpec], where_vars: &[(String, Option<Expr>)], kwtypes: &[(String, Expr)], body: &Expr) -> Vec<Expr> {
    fn mentions(e: &Expr, v: &str) -> bool {
        match e {
            Expr::Sym(s) => s == v,
            Expr::Node(h, _) if h == "inert" => false,
            Expr::Node(_, a) => a.iter().any(|x| mentions(x, v)),
            _ => false,
        }
    }
    let mut out = Vec::new();
    for (v, _) in where_vars.iter().filter(|(v, _)| mentions(body, v)) {
        for (k, p) in params.iter_mut().enumerate() {
            let Some(t) = &p.ty else { continue };
            if p.vararg {
                continue;
            }
            let is_v = |e: &Expr| e.as_sym() == Some(v) || (e.is_head("<:") && e.args().len() == 1 && e.args()[0].as_sym() == Some(v));
            let get = match t {
                Expr::Sym(s) if s == v => Some("typeof"),
                Expr::Node(h, a) if h == "curly" => match a[0].as_sym() {
                    Some("Type") if a.len() == 2 && is_v(&a[1]) => Some("identity"),
                    Some("Vector" | "Matrix" | "Array" | "AbstractVector" | "AbstractMatrix" | "AbstractArray" | "Set" | "AbstractSet") if a.len() > 1 && is_v(&a[1]) => Some("eltype"),
                    // `NTuple{K,T}`: K is the length; `Array{T,N}`: N is the rank
                    Some("NTuple") if a.len() > 1 && is_v(&a[1]) => Some("length"),
                    Some("NTuple") if a.len() > 2 && is_v(&a[2]) => Some("eltype"),
                    Some("Array" | "AbstractArray") if a.len() > 2 && is_v(&a[2]) => Some("ndims"),
                    Some("Dict" | "AbstractDict") if a.len() > 1 && is_v(&a[1]) => Some("keytype"),
                    Some("Dict" | "AbstractDict") if a.len() > 2 && is_v(&a[2]) => Some("valtype"),
                    // a parametric struct's own parameter
                    Some(base) if !matches!(base, "Union" | "Tuple" | "Type") => match a[1..].iter().position(is_v) {
                        Some(i) => {
                            let name = p.name.get_or_insert_with(|| format!("#type{k}")).clone();
                            out.push(Expr::node("=", vec![Expr::Sym(v.clone()), Expr::call("#typeparam", vec![Expr::Sym(name), Expr::Int(i as i64)])]));
                            break;
                        }
                        None => None,
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some(f) = get {
                let name = p.name.get_or_insert_with(|| format!("#type{k}")).clone();
                let x = Expr::Sym(name);
                let rhs = if f == "identity" { x } else { Expr::call(f, vec![x]) };
                out.push(Expr::node("=", vec![Expr::Sym(v.clone()), rhs]));
                break;
            }
        }
        // `f(; mode::M = nothing) where M`, `f(; T::Type{A} = Int) where A`
        if !out.iter().any(|s| s.args().first().and_then(|x| x.as_sym()) == Some(v.as_str())) {
            for (name, t) in kwtypes {
                let rhs = match t {
                    Expr::Sym(s) if s == v => Expr::call("typeof", vec![Expr::sym(name)]),
                    Expr::Node(h, a) if h == "curly" && a.len() == 2 && a[0].as_sym() == Some("Type") && a[1].as_sym() == Some(v) => Expr::sym(name),
                    _ => continue,
                };
                out.push(Expr::node("=", vec![Expr::Sym(v.clone()), rhs]));
                break;
            }
        }
    }
    out
}

/// `body` after `stmts`.
pub fn with_prelude(stmts: Vec<Expr>, body: &Expr) -> Expr {
    if stmts.is_empty() {
        return body.clone();
    }
    let mut v = stmts;
    v.push(body.clone());
    Expr::node("block", v)
}

// ----------------------------------------------------------------------------- scope bookkeeping

struct FnScope {
    slot_names: Vec<Sym>,
    /// innermost last
    scopes: Vec<HashMap<Sym, u32>>,
    /// captured name → (slot in this fn, how to read it in the parent fn)
    captures: Vec<(Sym, u32)>,
    globals: HashSet<Sym>,
    toplevel: bool,
    /// The declared return type: `return` converts to it.
    ret: Option<Expr>,
    /// The `kwargs...` parameter, which iterates as pairs.
    kwrest: Option<String>,
    /// A local function's own name, and whether its body uses it (see `Lambda::self_ref`).
    self_name: Option<String>,
    self_used: bool,
    /// The names of the group of local functions this one belongs to (`Node::SiblingClosure`).
    group: Option<(Rc<SiblingGroup>, Rc<[String]>)>,
    /// Variables assigned only inside `for`/`while`/`let` bodies: in Julia each is local to
    /// its block, so a closure defined outside those blocks cannot see it.
    loop_only: HashSet<String>,
    /// How many such blocks the code being lowered is inside.
    hard_depth: u32,
}

impl FnScope {
    fn new(toplevel: bool) -> Self {
        FnScope {
            slot_names: Vec::new(),
            scopes: vec![HashMap::new()],
            captures: Vec::new(),
            globals: HashSet::new(),
            toplevel,
            ret: None,
            kwrest: None,
            self_name: None,
            self_used: false,
            loop_only: HashSet::new(),
            hard_depth: 0,
            group: None,
        }
    }
    fn new_slot(&mut self, name: &str) -> u32 {
        self.slot_names.push(Rc::from(name));
        (self.slot_names.len() - 1) as u32
    }
    fn declare(&mut self, name: &str) -> u32 {
        let s = self.new_slot(name);
        self.scopes.last_mut().unwrap().insert(Rc::from(name), s);
        s
    }
    fn declare_fn_level(&mut self, name: &str) -> u32 {
        if let Some(s) = self.scopes[0].get(name) {
            return *s;
        }
        let s = self.new_slot(name);
        self.scopes[0].insert(Rc::from(name), s);
        s
    }
    fn lookup(&self, name: &str) -> Option<u32> {
        for sc in self.scopes.iter().rev() {
            if let Some(s) = sc.get(name) {
                return Some(*s);
            }
        }
        self.captures.iter().find(|(n, _)| &**n == name).map(|(_, s)| *s)
    }
}

pub struct Lowerer<'a> {
    pub it: &'a mut Interp,
    fns: Vec<FnScope>,
    line: u32,
    /// Inside `@views`.
    views: bool,
    /// The name of the local function whose lambda is lowered next (`FnScope::self_name`).
    next_self: Option<String>,
    /// The group of the local function lowered next (`FnScope::group`).
    next_group: Option<(Rc<SiblingGroup>, Rc<[String]>)>,
    /// Global variables indexed by an expression with `end`: `#base<n>` -> global.
    base_globals: HashMap<String, u32>,
}

/// What `end` inside an index refers to.
enum EndBase<'e> {
    Node(Node),
    Expr(&'e Expr),
}

type LResult<T> = Result<T, TuarError>;

fn err<T>(line: u32, msg: impl Into<String>) -> LResult<T> {
    Err(TuarError::new(msg, line))
}

impl<'a> Lowerer<'a> {
    pub fn new(it: &'a mut Interp) -> Self {
        Lowerer { it, fns: Vec::new(), line: 0, views: false, next_self: None, next_group: None, base_globals: HashMap::new() }
    }

    fn cur(&mut self) -> &mut FnScope {
        self.fns.last_mut().unwrap()
    }

    /// Lower a top-level statement into a zero-argument thunk.
    pub fn lower_thunk(&mut self, e: &Expr, line: u32) -> LResult<Lambda> {
        self.line = line;
        self.fns.push(FnScope::new(true));
        let body = self.lower(e);
        let sc = self.fns.pop().unwrap();
        let body = body?;
        Ok(Lambda {
            name: Rc::from("top-level scope"),
            nparams: 0,
            vararg: false,
            capture_slots: vec![],
            kwparams: vec![],
            kwrest: None,
            nslots: sc.slot_names.len(),
            body,
            inout: false,
            inout_own: 0,
            inout_deps: Vec::new(),
            inout_rebound: 0,
            slot_names: sc.slot_names,
            line,
            file: self.it.file_sym(),
            self_ref: false,
            field_suspects: Vec::new(),
            with: None,
            tier: Default::default(),
        })
    }

    /// Lower a function body given its parameter list. Returns the lambda and, for closures, the
    /// list of captured names with how to read them in the enclosing function.
    pub fn lower_lambda(&mut self, name: &str, params: &[ParamSpec], kwparams: &[(Sym, Option<Expr>)], body: &Expr, line: u32) -> LResult<(Lambda, Vec<Node>)> {
        self.lower_lambda_ret(name, params, kwparams, body, None, line)
    }

    /// The same, for a function with a declared return type.
    pub fn lower_lambda_ret(&mut self, name: &str, params: &[ParamSpec], kwparams: &[(Sym, Option<Expr>)], body: &Expr, ret: Option<&Expr>, line: u32) -> LResult<(Lambda, Vec<Node>)> {
        let toplevel_parent = self.fns.is_empty();
        let mut sc = FnScope::new(false);
        sc.self_name = self.next_self.take();
        sc.group = self.next_group.take();
        sc.ret = ret.cloned();
        sc.kwrest = kwparams.iter().find_map(|(k, _)| k.strip_suffix("...").map(String::from));
        for p in params {
            match &p.name {
                Some(n) => {
                    sc.declare(n);
                }
                None => {
                    sc.new_slot("#unused");
                }
            }
        }
        let mut kw_slots = Vec::new();
        let mut kwrest = None;
        for (k, _) in kwparams {
            match k.strip_suffix("...") {
                Some(name) => kwrest = Some(sc.declare(name)),
                None => kw_slots.push(sc.declare(k)),
            }
        }
        let kwparams: Vec<(Sym, Option<Expr>)> = kwparams.iter().filter(|(k, _)| !k.ends_with("...")).cloned().collect();
        let kwparams = &kwparams[..];
        // destructured parameters `f((a, b), c)`: assignments before the body
        let with_patterns;
        let body = if params.iter().any(|p| p.pattern.is_some()) {
            let mut stmts: Vec<Expr> =
                params.iter().filter_map(|p| Some(Expr::node("=", vec![p.pattern.clone()?, Expr::Sym(p.name.clone()?)]))).collect();
            stmts.push(body.clone());
            with_patterns = Expr::node("block", stmts);
            &with_patterns
        } else {
            body
        };
        let field_suspects = if self.it.base_mode { Vec::new() } else { crate::warn::check_function(self.it, name, params, body, line) };
        // pre-scan assignments → function-level locals
        let mut assigned = Vec::new();
        let mut globals = HashSet::new();
        scan_assigned(body, &mut assigned, &mut globals);
        sc.globals = globals;
        let mut outside_blocks = Vec::new();
        scan_unscoped_assigned(body, &mut outside_blocks);
        sc.loop_only = assigned.iter().filter(|a| !outside_blocks.contains(a) && !params.iter().any(|p| p.name.as_deref() == Some(a.as_str()))).cloned().collect();
        // `local x` makes `x` the function's own, even if an enclosing function has an `x`
        let mut locals = Vec::new();
        scan_locals(body, &mut locals);
        for n in &locals {
            sc.declare_fn_level(n);
        }
        // the names a destructured parameter binds are the function's own locals, as in Julia
        // (`map(xs) do (from, to)` does not assign an enclosing `from`)
        for p in params {
            if let Some(pat) = &p.pattern {
                let mut names = Vec::new();
                collect_lhs(pat, &mut names);
                for n in names {
                    sc.declare_fn_level(&n);
                }
            }
        }
        // reject assignment to captured variables (closures capture by value)
        for a in &assigned {
            if sc.lookup(a).is_some() || sc.globals.contains(a.as_str()) {
                continue;
            }
            if !toplevel_parent && self.resolve_outer_assignable(a) {
                return err(line, format!("cannot assign to `{a}` inside a closure: Tuar closures capture variables by value (use a `Ref` or return the new value)"));
            }
            sc.declare_fn_level(a);
        }
        self.fns.push(sc);
        let saved_line = self.line;
        self.line = line;
        let mut kw = Vec::new();
        let mut res: LResult<()> = Ok(());
        for ((k, d), slot) in kwparams.iter().zip(kw_slots) {
            let default = match d {
                Some(d) => match self.lower(d) {
                    Ok(n) => Some(n),
                    Err(e) => {
                        res = Err(e);
                        None
                    }
                },
                None => None,
            };
            kw.push(KwParam { name: k.clone(), slot, default });
        }
        let body = if res.is_ok() { self.lower(body).and_then(|b| self.convert_return(b)) } else { Err(res.unwrap_err()) };
        self.line = saved_line;
        let sc = self.fns.pop().unwrap();
        let body = body?;
        // capture reads in the parent
        let mut cap_nodes = Vec::new();
        let mut cap_slots = Vec::new();
        for (n, slot) in &sc.captures {
            cap_slots.push(*slot);
            cap_nodes.push(self.read_var(n)?);
        }
        let vararg = params.last().is_some_and(|p| p.vararg);
        let (inout_own, inout_rebound, inout_deps) = if is_inout(name) && !params.is_empty() { inout_params(&body, params.len() as u32 - vararg as u32) } else { (0, 0, Vec::new()) };
        let lam = Lambda {
            name: Rc::from(name),
            nparams: params.len(),
            vararg: params.last().is_some_and(|p| p.vararg),
            capture_slots: cap_slots,
            kwparams: kw,
            kwrest,
            nslots: sc.slot_names.len(),
            body,
            // `f!(x, ...)` writes its first argument back (there is none in `f!()`)
            inout: is_inout(name) && !params.is_empty(),
            inout_own,
            inout_deps,
            inout_rebound,
            slot_names: sc.slot_names,
            line,
            file: self.it.file_sym(),
            self_ref: sc.self_used,
            field_suspects,
            with: None,
            tier: Default::default(),
        };
        Ok((lam, cap_nodes))
    }

    /// Is `name` a local somewhere in an enclosing (non-current) function?
    fn resolve_outer(&self, name: &str) -> Option<()> {
        for f in self.fns.iter().rev() {
            if f.toplevel {
                // top-level thunk locals (loop vars, temps) are capturable too
                if f.lookup(name).is_some() {
                    return Some(());
                }
                return None;
            }
            if f.lookup(name).is_some() {
                return Some(());
            }
        }
        None
    }

    /// Would assigning `name` in a closure being defined here assign a variable of an enclosing
    /// function? Not if that function assigns it only inside loop (or `let`) bodies and the
    /// closure is defined outside them: there the name is the closure's own, as in Julia.
    fn resolve_outer_assignable(&self, name: &str) -> bool {
        for f in self.fns.iter().rev() {
            if f.toplevel {
                return f.lookup(name).is_some();
            }
            if f.lookup(name).is_some() {
                if f.loop_only.contains(name) && f.hard_depth == 0 {
                    continue;
                }
                return true;
            }
        }
        false
    }

    /// Node reading variable `name` in the current function, adding captures as needed.
    fn read_var(&mut self, name: &str) -> LResult<Node> {
        let depth = self.fns.len();
        if depth == 0 {
            return Ok(Node::Global(self.it.global_ref(name)));
        }
        if let Some(s) = self.fns[depth - 1].lookup(name) {
            return Ok(Node::Local(s));
        }
        if self.fns[depth - 1].self_name.as_deref() == Some(name) {
            self.fns[depth - 1].self_used = true;
            return Ok(Node::SelfClosure);
        }
        if let Some((g, names)) = &self.fns[depth - 1].group {
            if let Some(i) = names.iter().position(|n| n == name) {
                let node = Node::SiblingClosure(g.clone(), i as u32);
                self.fns[depth - 1].self_used = true;
                return Ok(node);
            }
        }
        if let Some(g) = self.base_globals.get(name) {
            return Ok(Node::Global(*g));
        }
        if self.fns[depth - 1].globals.contains(name) || self.fns[depth - 1].toplevel {
            return Ok(Node::Global(self.it.global_ref(name)));
        }
        // search enclosing functions
        let mut found = None;
        for i in (0..depth - 1).rev() {
            if self.fns[i].lookup(name).is_some()
                || self.fns[i].self_name.as_deref() == Some(name)
                || self.fns[i].group.as_ref().is_some_and(|(_, names)| names.iter().any(|n| n == name))
            {
                found = Some(i);
                break;
            }
            if self.fns[i].toplevel {
                break;
            }
        }
        match found {
            None => Ok(Node::Global(self.it.global_ref(name))),
            Some(_) => {
                let slot = self.cur().new_slot(name);
                self.cur().captures.push((Rc::from(name), slot));
                Ok(Node::Local(slot))
            }
        }
    }

    fn lvalue(&mut self, name: &str) -> LResult<LValue> {
        let line = self.line;
        let f = self.cur();
        if f.globals.contains(name) {
            return Ok(LValue::Global(self.it.global_def(name)));
        }
        if let Some(s) = f.scopes.iter().rev().find_map(|sc| sc.get(name).copied()) {
            return Ok(LValue::Local(s));
        }
        if f.captures.iter().any(|(n, _)| &**n == name) {
            return err(line, format!("cannot assign to captured variable `{name}` (closures capture by value)"));
        }
        if f.toplevel {
            return Ok(LValue::Global(self.it.global_def(name)));
        }
        // not pre-declared (e.g. inside a nested construct): declare now
        let s = self.cur().declare_fn_level(name);
        Ok(LValue::Local(s))
    }

    /// The variable that `x[i] = v`, `x .= v`, `f!(x)` or `x.f = v` writes (Tuar arrays are values, so
    /// these rebind `x`). Unlike a plain assignment this never declares a new local: an `x` that is
    /// no local here or in an enclosing function is the global `x`, as if declared `global`.
    /// (Writes to a captured `x` are `SetPath`s: they only work through a mutable struct.)
    fn index_target(&mut self, name: &str) -> LResult<LValue> {
        if self.fns.is_empty() {
            return Ok(LValue::Global(self.it.global_ref(name)));
        }
        let f = self.cur();
        if !f.globals.contains(name) {
            if let Some(s) = f.scopes.iter().rev().find_map(|sc| sc.get(name).copied()) {
                return Ok(LValue::Local(s));
            }
        }
        let g = self.it.global_ref(name);
        self.note_write(g);
        Ok(LValue::Global(g))
    }

    /// A function writes into global `g`: compiled code must not treat its array as a constant.
    fn note_write(&mut self, g: u32) {
        if !self.fns.iter().all(|f| f.toplevel) {
            self.it.written_in_function(g);
        }
    }

    /// Is `name` a variable of an enclosing function (which a closure sees as its own copy)?
    fn is_captured(&self, name: &str) -> bool {
        let Some(f) = self.fns.last() else { return false };
        if f.globals.contains(name) || f.toplevel || f.scopes.iter().any(|sc| sc.contains_key(name)) {
            return false;
        }
        f.captures.iter().any(|(n, _)| &**n == name) || self.resolve_outer(name).is_some()
    }

    /// The place a nested assignment target names (`c.v`, `a[1].x`, a variable).
    fn lower_path(&mut self, e: &Expr) -> LResult<(PathRoot, Vec<PathStep>)> {
        match e {
            Expr::Sym(s) if self.is_captured(s) => Ok((PathRoot::Value(Box::new(self.read_var(s)?), Rc::from(s.as_str())), Vec::new())),
            Expr::Sym(s) => Ok((PathRoot::Var(self.index_target(s)?), Vec::new())),
            Expr::Node(h, a) if h == "." && a.len() == 2 && a[1].is_head("inert") => {
                if let Some(Node::Global(g)) = self.module_member(e) {
                    self.note_write(g);
                    return Ok((PathRoot::Var(LValue::Global(g)), Vec::new()));
                }
                if a[0].as_sym().is_some_and(|m| is_known_module(m) && self.fns.last().is_none_or(|sc| sc.lookup(m).is_none())) {
                    return Ok((PathRoot::Value(Box::new(self.lower(e)?), Rc::from("")), Vec::new()));
                }
                let field = a[1].args()[0].as_sym().unwrap_or("?").to_string();
                let (root, mut steps) = self.lower_path(&a[0])?;
                steps.push(PathStep::Field(Rc::from(field.as_str())));
                Ok((root, steps))
            }
            Expr::Node(h, a) if h == "ref" && !self.is_typed_literal(&a[0])? => {
                let (root, mut steps) = self.lower_path(&a[0])?;
                let idx = self.lower_path_indices(&a[0], &a[1..])?;
                steps.push(if self.views { PathStep::View(idx) } else { PathStep::Index(idx) });
                Ok((root, steps))
            }
            // `getproperty(x, :f)` is what `x.f` means (macros write it), so it names the same place
            Expr::Node(..) if member_call(e).is_some() => self.lower_path(&member_call(e).unwrap()),
            // `@view x[i]`, `view(x, i)`
            Expr::Node(..) if view_of(e).is_some() => {
                let a = view_of(e).unwrap();
                let (root, mut steps) = self.lower_path(&a[0])?;
                let idx = self.lower_path_indices(&a[0], &a[1..])?;
                steps.push(PathStep::View(idx));
                Ok((root, steps))
            }
            _ => Ok((PathRoot::Value(Box::new(self.lower(e)?), Rc::from("")), Vec::new())),
        }
    }

    fn lower_path_indices(&mut self, base: &Expr, idx: &[Expr]) -> LResult<Vec<Node>> {
        let base = match base {
            Expr::Sym(s) => EndBase::Node(self.read_var(s)?),
            e => EndBase::Expr(e),
        };
        self.lower_indices(idx, base)
    }

    fn set_path(root: PathRoot, steps: Vec<PathStep>, op: PathOp) -> Node {
        // a variable or module global itself: the plain nodes
        match (root, steps.is_empty(), op) {
            (PathRoot::Var(target), true, PathOp::Index { idx, val, broadcast }) => Node::SetIndex { target, idx, val: Box::new(val), broadcast },
            (PathRoot::Var(target), true, PathOp::Broadcast { val }) => Node::BroadcastAssign { target, val: Box::new(val) },
            (root, _, op) => Node::SetPath { root, steps, op: Box::new(op) },
        }
    }

    /// Is `a0[...]` a typed array literal (`Float64[...]`, `Vector{Int}[...]`)?
    fn is_typed_literal(&mut self, a0: &Expr) -> LResult<bool> {
        Ok(match a0 {
            Expr::Sym(s) => {
                if self.fns.last().is_some_and(|sc| sc.lookup(s).is_some()) {
                    return Ok(false);
                }
                if self.it.key_of(s) == *s && crate::interp::STDLIB_TYPES.contains(&s.as_str()) {
                    self.it.load_stdlib_name(s)?;
                }
                matches!(self.it.global_value_in(s), Some(Value::Type(_)))
            }
            Expr::Node(h, _) => h == "curly",
            _ => false,
        })
    }

    /// `x[i...] op= v` evaluates the indices (and `x`, if it is an expression) once: bind those that
    /// do more than read variables to temporaries.
    fn bind_indices(&mut self, e: &Expr, pre: &mut Vec<Node>, tmps: &mut Vec<u32>) -> LResult<Expr> {
        let member = |x: &Expr| x.is_head(".") && x.args().len() == 2 && x.args()[1].is_head("inert");
        let Expr::Node(h, a) = e else { return Ok(e.clone()) };
        if !(h == "ref" || member(e)) || (h == "." && self.module_member(e).is_some()) {
            return Ok(e.clone());
        }
        let base = match &a[0] {
            Expr::Sym(_) => a[0].clone(),
            x if member_call(x).is_some() => self.bind_indices(&member_call(x).unwrap(), pre, tmps)?,
            x if x.is_head("ref") || member(x) => self.bind_indices(x, pre, tmps)?,
            x if view_of(x).is_some() => x.clone(),
            x => self.bind(x, pre, tmps)?,
        };
        let mut out = vec![base];
        for x in &a[1..] {
            out.push(if h == "ref" && has_call(x) && !contains_end(x) { self.bind(x, pre, tmps)? } else { x.clone() });
        }
        Ok(Expr::Node(h.clone(), out))
    }

    /// Evaluate `x` into a temporary; the temporary, as an expression.
    fn bind(&mut self, x: &Expr, pre: &mut Vec<Node>, tmps: &mut Vec<u32>) -> LResult<Expr> {
        let v = self.lower(x)?;
        let (name, slot) = self.temp();
        pre.push(Node::SetLocal(slot, Box::new(v)));
        tmps.push(slot);
        Ok(Expr::Sym(name))
    }

    /// A fresh temporary variable (a name no program can write) and its slot.
    fn temp(&mut self) -> (String, u32) {
        let name = format!("#t{}", self.cur().slot_names.len());
        let slot = self.cur().declare(&name);
        (name, slot)
    }

    /// `(a, b[i], c.x, rest...) = rhs` and `(; a, b) = rhs`
    fn lower_destructure(&mut self, targets: &[Expr], rhs: &Expr) -> LResult<Node> {
        let line = self.line;
        if let [p] = targets
            && p.is_head("parameters")
        {
            let v = self.lower(rhs)?;
            let (tname, t) = self.temp();
            let mut out = vec![Node::SetLocal(t, Box::new(v))];
            for x in p.args() {
                let name = match x {
                    Expr::Sym(s) => s.clone(),
                    Expr::Node(h, b) if h == "::" && b[0].as_sym().is_some() => b[0].as_sym().unwrap().to_string(),
                    _ => return err(line, "invalid property destructuring"),
                };
                let get = Expr::node(".", vec![Expr::sym(&tname), Expr::node("inert", vec![Expr::Sym(name)])]);
                out.push(self.lower_assign(x, &get)?);
            }
            out.push(Node::Local(t));
            return Ok(Node::Release(vec![t], Box::new(Node::Block(out))));
        }
        if targets.iter().all(|t| matches!(t, Expr::Sym(_))) {
            let v = self.lower(rhs)?;
            let targets = targets.iter().map(|x| self.lvalue(x.as_sym().unwrap())).collect::<LResult<Vec<_>>>()?;
            return Ok(Node::Destructure { targets, val: Box::new(v) });
        }
        let slurp = targets.last().is_some_and(|t| t.is_head("..."));
        if targets[..targets.len() - 1].iter().any(|t| t.is_head("...")) {
            return err(line, "`...` is only supported on the last variable of a destructuring assignment");
        }
        let mut out = Vec::new();
        let mut tmps = Vec::new();
        let mut names = Vec::new();
        let literal = match rhs {
            Expr::Node(h, r) if h == "tuple" && !slurp && r.len() == targets.len() && !r.iter().any(|x| x.is_head("...") || x.is_head("parameters") || x.is_head("=")) => Some(r),
            _ => None,
        };
        let result = if let Some(r) = literal {
            for x in r {
                let v = self.lower(x)?;
                let (n, t) = self.temp();
                out.push(Node::SetLocal(t, Box::new(v)));
                tmps.push(t);
                names.push(n);
            }
            Node::Tuple(tmps.iter().map(|t| Arg { node: Node::Local(*t), splat: false }).collect())
        } else {
            let v = self.lower(rhs)?;
            let (_, tv) = self.temp();
            out.push(Node::SetLocal(tv, Box::new(v)));
            let n = targets.len() - slurp as usize;
            let mut lvs = Vec::new();
            for _ in 0..n {
                let (name, t) = self.temp();
                lvs.push(LValue::Local(t));
                tmps.push(t);
                names.push(name);
            }
            out.push(Node::Destructure { targets: lvs, val: Box::new(Node::Local(tv)) });
            if slurp {
                let (name, t) = self.temp();
                let fid = self.it.builtin_fid("#rest");
                let args = vec![Arg { node: Node::Local(tv), splat: false }, Arg { node: Node::Const(Value::Int(n as i64)), splat: false }];
                out.push(Node::SetLocal(t, Box::new(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args, kw: vec![], cache: CallCache::default() })));
                tmps.push(t);
                names.push(name);
            }
            tmps.push(tv);
            Node::Local(tv)
        };
        for (t, n) in targets.iter().zip(&names) {
            let lhs = if t.is_head("...") { &t.args()[0] } else { t };
            out.push(self.lower_assign(lhs, &Expr::sym(n))?);
        }
        out.push(result);
        Ok(Node::Release(tmps, Box::new(Node::Block(out))))
    }

    fn set(&mut self, lv: LValue, v: Node) -> Node {
        match lv {
            LValue::Local(s) => Node::SetLocal(s, Box::new(v)),
            LValue::Global(g) => Node::SetGlobal(g, Box::new(v)),
        }
    }

    fn read_lv(lv: LValue) -> Node {
        match lv {
            LValue::Local(s) => Node::Local(s),
            LValue::Global(g) => Node::Global(g),
        }
    }

    // ----------------------------------------------------------------------------- expressions

    pub fn lower(&mut self, e: &Expr) -> LResult<Node> {
        // R-style: a bare binary `y ~ terms` is a formula (Base Julia defines no binary `~`)
        if let Expr::Node(h, x) = e {
            if h == "call" && x.len() == 3 && x[0].as_sym() == Some("~") {
                return match formula_expr(e) {
                    Ok(f) => self.lower(&f),
                    Err(m) => err(self.line, m),
                };
            }
        }
        match e {
            Expr::Int(i) => Ok(Node::Const(Value::Int(*i))),
            Expr::UInt(u, bits) => Ok(Node::Const(crate::ints::fix(*u as u128, crate::ints::uw_of_bits(*bits)))),
            Expr::Float(x) => Ok(Node::Const(Value::Float(*x))),
            Expr::Bool(b) => Ok(Node::Const(Value::Bool(*b))),
            Expr::Str(s) => Ok(Node::Const(Value::str(s))),
            Expr::Char(c) => Ok(Node::Const(Value::Char(*c))),
            Expr::Nothing => Ok(Node::Const(Value::Nothing)),
            Expr::Line(l) => {
                self.line = *l;
                Ok(Node::Line(*l))
            }
            Expr::Sym(s) => {
                if s == "end" || s == "begin" {
                    return err(self.line, format!("`{s}` used outside of indexing"));
                }
                // a module as a value is its name
                if s.starts_with(char::is_uppercase) && (is_known_module(s) || self.it.find_module(s).is_some()) && !self.is_local(s) && self.it.global_value_in(s).is_none() {
                    let name = match self.it.find_module(s) {
                        Some(m) => self.it.module_name(m),
                        None => s.clone(),
                    };
                    return Ok(Node::Const(Value::Sym(Rc::from(name.as_str()))));
                }
                self.read_var(s)
            }
            Expr::Node(h, a) => self.lower_node(h, a, e),
        }
    }

    fn lower_block(&mut self, a: &[Expr]) -> LResult<Node> {
        let group = match self.fns.last() {
            Some(f) if !f.toplevel => local_fn_group(a),
            _ => None,
        };
        let mut out = Vec::with_capacity(a.len());
        match group {
            None => {
                for x in a {
                    out.push(self.lower(x)?);
                }
            }
            Some(members) => self.lower_fn_group(a, &members, &mut out)?,
        }
        if out.len() == 1 {
            return Ok(out.pop().unwrap());
        }
        Ok(Node::Block(out))
    }

    /// A block whose local functions call each other: `ev(k) = ... od(k - 1)`, then `od(k) = ...`.
    /// A closure captures by value when it is made, so `ev` cannot capture `od`, which does not
    /// exist yet. Instead the functions `members` (statement index, name) form a group: in a
    /// member's body, another member's name makes that closure from the running closure's
    /// captures (`Node::SiblingClosure`). So every member captures the union of what the members
    /// capture, in one order, and no closure holds another (no reference cycle). A captured
    /// variable assigned between the members is read when the first member is made, so it is an
    /// error there (as for any closure that captures a variable assigned later).
    fn lower_fn_group(&mut self, a: &[Expr], members: &[(usize, String)], out: &mut Vec<Node>) -> LResult<()> {
        let names: Rc<[String]> = members.iter().map(|(_, n)| n.clone()).collect();
        let group = Rc::new(SiblingGroup::default());
        let mut pending = Vec::new();
        for (i, x) in a.iter().enumerate() {
            if !members.iter().any(|(j, _)| *j == i) {
                out.push(self.lower(x)?);
                continue;
            }
            let (lhs, rhs) = local_fn_parts(x).expect("group member is a local function definition");
            let line = self.line;
            let mut sig = parse_signature(lhs, line)?;
            let name = sig.name.clone();
            let prelude = static_params(&mut sig.params, &sig.where_vars, &sig.kwtypes, rhs);
            let body = with_prelude(prelude, rhs);
            self.next_self = Some(name.to_string());
            self.next_group = Some((group.clone(), names.clone()));
            let (lam, _) = self.lower_lambda_ret(&name, &sig.params, &sig.kwparams, &body, sig.ret.as_ref(), line)?;
            let lv = self.lvalue(&name)?;
            pending.push((out.len(), lv, lam));
            out.push(Node::Const(Value::Nothing));
        }
        let mut union: Vec<Sym> = Vec::new();
        for (_, _, lam) in &pending {
            for s in &lam.capture_slots {
                let n = &lam.slot_names[*s as usize];
                if !union.contains(n) {
                    union.push(n.clone());
                }
            }
        }
        let mut lams = Vec::new();
        for (pos, lv, mut lam) in pending {
            let mut slots = Vec::with_capacity(union.len());
            for n in &union {
                let s = match lam.capture_slots.iter().find(|s| &lam.slot_names[**s as usize] == n) {
                    Some(s) => *s,
                    None => {
                        lam.slot_names.push(n.clone());
                        lam.nslots = lam.slot_names.len();
                        (lam.slot_names.len() - 1) as u32
                    }
                };
                slots.push(s);
            }
            lam.capture_slots = slots;
            let lam = Rc::new(lam);
            lams.push(lam.clone());
            let captures = union.iter().map(|n| self.read_var(n)).collect::<LResult<Vec<_>>>()?;
            out[pos] = self.set(lv, Node::MakeClosure { lam, captures });
        }
        let _ = group.lams.set(lams);
        Ok(())
    }

    fn lower_args(&mut self, a: &[Expr]) -> LResult<(Vec<Arg>, Vec<(Sym, Node)>)> {
        let mut args = Vec::new();
        let mut kw = Vec::new();
        for x in a {
            match x {
                Expr::Node(h, p) if h == "parameters" => {
                    for k in p {
                        match k {
                            // `f(; kw...)`
                            Expr::Node(h2, s) if h2 == "..." => kw.push((Rc::from("..."), self.lower(&s[0])?)),
                            // `f(; name => value)`: a keyword whose name is computed
                            _ if is_kw_pair(k) => kw.push((Rc::from("..."), self.lower(k)?)),
                            _ => self.lower_kw(k, &mut kw)?,
                        }
                    }
                }
                Expr::Node(h, _) if h == "kw" => self.lower_kw(x, &mut kw)?,
                Expr::Node(h, s) if h == "..." => args.push(Arg { node: self.lower(&s[0])?, splat: true }),
                _ => args.push(Arg { node: self.lower(x)?, splat: false }),
            }
        }
        Ok((args, kw))
    }

    /// A command literal: words split as a shell splits them, with `$x` and `$(...)` put in as they
    /// are (a vector gives several words). Lowered to `_cmd([[part, ...], ...])`.
    fn lower_cmd(&mut self, s: &str, line: u32) -> LResult<Node> {
        let cs: Vec<char> = s.chars().collect();
        let (mut words, mut word): (Vec<Expr>, Option<Vec<Expr>>) = (Vec::new(), None);
        let mut text = String::new();
        let (mut quote, mut i) = (None, 0);
        fn end(text: &mut String, word: &mut Option<Vec<Expr>>) {
            if !text.is_empty() {
                word.get_or_insert_with(Vec::new).push(Expr::Str(std::mem::take(text)));
            }
        }
        while i < cs.len() {
            let c = cs[i];
            i += 1;
            match (c, quote) {
                ('\'', Some('\'')) | ('"', Some('"')) => quote = None,
                ('\'' | '"', None) => {
                    quote = Some(c);
                    word.get_or_insert_with(Vec::new);
                }
                ('\\', q) if q != Some('\'') && i < cs.len() => {
                    text.push(cs[i]);
                    i += 1;
                }
                ('$', q) if q != Some('\'') => {
                    let from = i;
                    if cs.get(i) == Some(&'(') {
                        let mut depth = 0;
                        while i < cs.len() {
                            depth += (cs[i] == '(') as i32 - (cs[i] == ')') as i32;
                            i += 1;
                            if depth == 0 {
                                break;
                            }
                        }
                    } else {
                        while i < cs.len() && (cs[i].is_alphanumeric() || cs[i] == '_') {
                            i += 1;
                        }
                    }
                    let code: String = cs[from..i].iter().collect();
                    let e = tuar_syntax::parse_toplevel(&code).map_err(|e| TuarError::new(e.msg, line))?;
                    let Some(e) = e.args().iter().rev().find(|e| !matches!(e, Expr::Line(_))).cloned() else { return err(line, "invalid command literal") };
                    end(&mut text, &mut word);
                    word.get_or_insert_with(Vec::new).push(e);
                }
                (c, None) if c.is_whitespace() => {
                    end(&mut text, &mut word);
                    words.extend(word.take().map(|w| Expr::node("vect", w)));
                }
                (c, _) => text.push(c),
            }
        }
        if quote.is_some() {
            return err(line, "unterminated quote in a command literal");
        }
        end(&mut text, &mut word);
        words.extend(word.take().map(|w| Expr::node("vect", w)));
        self.lower(&Expr::node("call", vec![Expr::Sym("_cmd".into()), Expr::node("ref", std::iter::once(Expr::Sym("Any".into())).chain(words).collect())]))
    }

    fn lower_kw(&mut self, k: &Expr, kw: &mut Vec<(Sym, Node)>) -> LResult<()> {
        match k {
            Expr::Node(h, p) if h == "kw" || h == "=" => {
                let name = p[0].as_sym().ok_or_else(|| TuarError::new("invalid keyword argument", self.line))?;
                kw.push((Rc::from(name), self.lower(&p[1])?));
            }
            Expr::Sym(s) => kw.push((Rc::from(s.as_str()), self.read_var(s)?)),
            // `f(; p.width)` is `f(; width = p.width)`
            Expr::Node(h, p) if h == "." && p.len() == 2 => match &p[1] {
                Expr::Node(q, name) if q == "quote" || q == "inert" => match name[0].as_sym() {
                    Some(s) => kw.push((Rc::from(s), self.lower(k)?)),
                    None => return err(self.line, "invalid keyword argument syntax"),
                },
                _ => return err(self.line, "invalid keyword argument syntax"),
            },
            _ => return err(self.line, "invalid keyword argument syntax"),
        }
        Ok(())
    }

    fn lower_node(&mut self, h: &str, a: &[Expr], whole: &Expr) -> LResult<Node> {
        let line = self.line;
        match h {
            "block" | "toplevel" => self.lower_block(a),
            "call" => self.lower_call(a),
            "=" => self.lower_assign(&a[0], &a[1]),
            "+=" | "-=" | "*=" | "/=" | "^=" | "÷=" | "%=" | "|=" | "&=" | "//=" | "<<=" | ">>=" => {
                let op = &h[..h.len() - 1];
                let (mut pre, mut tmps) = (Vec::new(), Vec::new());
                let lhs = self.bind_indices(&a[0], &mut pre, &mut tmps)?;
                let rhs = Expr::call(op, vec![lhs.clone(), a[1].clone()]);
                let n = self.lower_assign(&lhs, &rhs)?;
                Ok(with_temps(pre, tmps, n))
            }
            ".+=" | ".-=" | ".*=" | "./=" | ".^=" => {
                let op = format!(".{}", &h[1..h.len() - 1]);
                let (mut pre, mut tmps) = (Vec::new(), Vec::new());
                let lhs = self.bind_indices(&a[0], &mut pre, &mut tmps)?;
                let rhs = Expr::call(&op, vec![lhs.clone(), a[1].clone()]);
                let n = self.lower_dot_assign(&lhs, &rhs)?;
                Ok(with_temps(pre, tmps, n))
            }
            ".=" => self.lower_dot_assign(&a[0], &a[1]),
            "if" | "elseif" => {
                let c = self.lower_cond(&a[0])?;
                let t = self.lower(&a[1])?;
                let e = if a.len() > 2 { self.lower(&a[2])? } else { Node::Const(Value::Nothing) };
                Ok(Node::If(Box::new(c), Box::new(t), Box::new(e)))
            }
            "&&" => Ok(Node::And(Box::new(self.lower(&a[0])?), Box::new(self.lower(&a[1])?))),
            "||" => Ok(Node::Or(Box::new(self.lower(&a[0])?), Box::new(self.lower(&a[1])?))),
            "comparison" => {
                // a < b <= c  →  (a < b) && (b <= c)   (operands evaluated once each)
                let mut parts = Vec::new();
                let mut i = 0;
                while i + 2 < a.len() {
                    let op = a[i + 1].as_sym().unwrap_or("==").to_string();
                    parts.push(Expr::call(&op, vec![a[i].clone(), a[i + 2].clone()]));
                    i += 2;
                }
                // `0 .<= v .<= 1` is `(0 .<= v) .& (v .<= 1)`
                if parts.iter().any(|p| p.args()[0].as_sym().is_some_and(|op| op.starts_with('.'))) {
                    let mut e = parts.remove(0);
                    for p in parts {
                        e = Expr::call(".&", vec![e, p]);
                    }
                    return self.lower(&e);
                }
                let mut node = self.lower(&parts.pop().unwrap())?;
                while let Some(p) = parts.pop() {
                    node = Node::And(Box::new(self.lower(&p)?), Box::new(node));
                }
                Ok(node)
            }
            "while" => {
                let c = self.lower_cond(&a[0])?;
                self.cur().hard_depth += 1;
                let b = self.lower(&a[1]);
                self.cur().hard_depth -= 1;
                let b = b?;
                Ok(Node::While(Box::new(c), Box::new(b)))
            }
            "for" => self.lower_for(&a[0], &a[1]),
            "let" => {
                self.cur().scopes.push(HashMap::new());
                self.cur().hard_depth += 1;
                let r = (|| -> LResult<Node> {
                    let mut out = Vec::new();
                    let binds: Vec<&Expr> = if a[0].is_head("block") { a[0].stmts().collect() } else { vec![&a[0]] };
                    for b in binds {
                        match b {
                            Expr::Node(h, p) if h == "=" && matches!(p[0], Expr::Sym(_)) => {
                                let v = self.lower(&p[1])?;
                                let name = p[0].as_sym().ok_or_else(|| TuarError::new("invalid let binding", line))?;
                                let s = self.cur().declare(name);
                                out.push(Node::SetLocal(s, Box::new(v)));
                            }
                            Expr::Node(h, p) if h == "=" => {
                                let function = p[0].is_head("call") || p[0].is_head("where");
                                let mut names = Vec::new();
                                collect_lhs(&p[0], &mut names);
                                if function {
                                    for n in &names {
                                        self.cur().declare(n);
                                    }
                                    out.push(self.lower_assign(&p[0], &p[1])?);
                                    continue;
                                }
                                // the right-hand side does not see the new variables
                                let v = self.lower(&p[1])?;
                                let (tname, t) = self.temp();
                                out.push(Node::SetLocal(t, Box::new(v)));
                                for n in &names {
                                    self.cur().declare(n);
                                }
                                out.push(self.lower_assign(&p[0], &Expr::Sym(tname))?);
                            }
                            Expr::Sym(s) => {
                                let slot = self.cur().declare(s);
                                out.push(Node::SetLocal(slot, Box::new(Node::Const(Value::Nothing))));
                            }
                            _ => return err(line, "invalid let binding"),
                        }
                    }
                    out.push(self.lower(&a[1])?);
                    Ok(Node::Block(out))
                })();
                self.cur().hard_depth -= 1;
                self.cur().scopes.pop();
                r
            }
            "return" => {
                let v = if a.is_empty() { Node::Const(Value::Nothing) } else { self.lower(&a[0])? };
                Ok(Node::Return(Box::new(self.convert_return(v)?)))
            }
            "break" => Ok(Node::Break),
            "continue" => Ok(Node::Continue),
            "tuple" => {
                if let Some(Expr::Node(ph, p)) = a.first() {
                    // `(; kw...)`, `(; a = 1, nt...)`: built from keyword arguments at run time
                    if ph == "parameters" && p.iter().any(|k| k.is_head("...") || is_kw_pair(k)) {
                        let (_, kw) = self.lower_args(&a[..1])?;
                        let fid = self.it.builtin_fid("#kwtuple");
                        return Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: vec![], kw, cache: CallCache::default() });
                    }
                    if ph == "parameters" {
                        let mut names = Vec::new();
                        let mut vals = Vec::new();
                        for k in p {
                            let mut kw = Vec::new();
                            self.lower_kw(k, &mut kw)?;
                            for (n, v) in kw {
                                names.push(n);
                                vals.push(v);
                            }
                        }
                        return Ok(Node::NamedTuple(names, vals));
                    }
                }
                if !a.is_empty() && a.iter().all(|x| x.is_head("=")) {
                    let mut names = Vec::new();
                    let mut vals = Vec::new();
                    for x in a {
                        let n = x.args()[0].as_sym().ok_or_else(|| TuarError::new("invalid named tuple", line))?;
                        names.push(Rc::from(n));
                        vals.push(self.lower(&x.args()[1])?);
                    }
                    return Ok(Node::NamedTuple(names, vals));
                }
                let (args, _) = self.lower_args(a)?;
                Ok(Node::Tuple(args))
            }
            "vect" => {
                let (args, _) = self.lower_args(a)?;
                Ok(Node::Vect(args))
            }
            "hcat" => Ok(Node::HCat(a.iter().map(|x| self.lower(x)).collect::<LResult<_>>()?)),
            "vcat" => {
                let mut rows = Vec::new();
                for r in a {
                    if r.is_head("row") {
                        rows.push(r.args().iter().map(|x| self.lower(x)).collect::<LResult<Vec<_>>>()?);
                    } else {
                        rows.push(vec![self.lower(r)?]);
                    }
                }
                Ok(Node::VCat(rows))
            }
            // `[a; b;; c; d]`: columns
            "ncat" => {
                if !matches!(a[0], Expr::Int(2)) {
                    return err(line, "arrays of three or more dimensions (`;;;`) are not supported");
                }
                let cols = a[1..]
                    .iter()
                    .map(|c| if c.is_head("nrow") { Ok(Node::VCat(c.args()[1..].iter().map(|x| Ok(vec![self.lower(x)?])).collect::<LResult<_>>()?)) } else { self.lower(c) })
                    .collect::<LResult<Vec<_>>>()?;
                Ok(Node::HCat(cols))
            }
            "comprehension" => self.lower_generator(&a[0]),
            "generator" | "flatten" => self.lower_generator(whole),
            "typed_comprehension" => {
                let t = self.lower(&a[0])?;
                let c = self.lower_generator(&a[1])?;
                let fid = self.it.builtin_fid("#typed_array");
                Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: vec![Arg { node: t, splat: false }, Arg { node: c, splat: false }], kw: vec![], cache: CallCache::default() })
            }
            "typed_hcat" | "typed_vcat" | "typed_ncat" => {
                let t = self.lower(&a[0])?;
                let inner = Expr::Node(h[6..].to_string(), a[1..].to_vec());
                let c = self.lower(&inner)?;
                let fid = self.it.builtin_fid("#typed_array");
                Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: vec![Arg { node: t, splat: false }, Arg { node: c, splat: false }], kw: vec![], cache: CallCache::default() })
            }
            "ref" => self.lower_ref(a),
            "." => self.lower_dot(a),
            "'" => self.lower_call(&[Expr::sym("adjoint"), a[0].clone()]),
            "->" => self.lower_arrow(&a[0], &a[1], "#anonymous"),
            "function" => {
                // local function definition inside a function body (closure)
                if a.len() == 1 {
                    return Ok(Node::Const(Value::Nothing));
                }
                // `function (x, y) ... end`: an anonymous function, as `(x, y) -> ...`
                if a[0].is_head("tuple") || a[0].is_head("...") {
                    return self.lower(&Expr::node("->", vec![a[0].clone(), a[1].clone()]));
                }
                let assign = Expr::node("=", vec![a[0].clone(), a[1].clone()]);
                self.lower_assign(&a[0], &assign.args()[1])
            }
            "do" => {
                // f(args) do x ... end  →  f(x -> ..., args...)
                let call = &a[0];
                let lam = &a[1];
                let mut v = call.args().to_vec();
                v.insert(1, lam.clone());
                self.lower_call(&v)
            }
            "string" => Ok(Node::StrCat(a.iter().map(|x| self.lower(x)).collect::<LResult<_>>()?)),
            "::" => {
                if a.len() == 1 {
                    return err(line, "invalid `::` expression");
                }
                let v = self.lower(&a[0])?;
                if self.mentions_local(&a[1]) {
                    let t = self.lower(&a[1])?;
                    return Ok(self.call_builtin("#typeassert", vec![v, t]));
                }
                match self.type_node(&a[1], line)? {
                    Node::TypeVal(t) => Ok(Node::TypeAssert(Box::new(v), t, false)),
                    t => Ok(self.call_builtin("#typeassert", vec![v, t])),
                }
            }
            "<:" | ">:" if a.len() == 2 => {
                let (mut x, mut y) = (self.lower(&a[0])?, self.lower(&a[1])?);
                if h == ">:" {
                    std::mem::swap(&mut x, &mut y);
                }
                Ok(self.call_builtin("<:", vec![x, y]))
            }
            "local" | "global" | "const" => {
                let mut out = Vec::new();
                for x in a {
                    out.push(match x {
                        Expr::Sym(s) if h == "local" => {
                            let slot = self.cur().declare_fn_level(s);
                            Node::SetLocal(slot, Box::new(Node::Const(Value::Nothing)))
                        }
                        Expr::Sym(_) => Node::Const(Value::Nothing),
                        // `local x::T` declares `x` (its later assignments are not converted to `T`)
                        Expr::Node(h2, b) if h2 == "::" && b.len() == 2 && h != "const" => match &b[0] {
                            Expr::Sym(s) if h == "local" => {
                                let slot = self.cur().declare_fn_level(s);
                                Node::SetLocal(slot, Box::new(Node::Const(Value::Nothing)))
                            }
                            Expr::Sym(_) => Node::Const(Value::Nothing),
                            _ => self.lower(x)?,
                        },
                        _ => self.lower(x)?,
                    });
                }
                Ok(if out.len() == 1 { out.pop().unwrap() } else { Node::Block(out) })
            }
            "macrocall" => self.lower_macro(a),
            "try" => {
                let body = self.lower(&a[0])?;
                let var = match &a[1] {
                    Expr::Sym(s) => Some(self.lvalue(s)?),
                    _ => None,
                };
                // `false`: no `catch` clause (only with `finally`, so the error propagates after it)
                let catch = match &a[2] {
                    Expr::Bool(false) if a.len() > 3 => None,
                    Expr::Bool(false) => Some(Box::new(Node::Const(Value::Nothing))),
                    c => Some(Box::new(self.lower(c)?)),
                };
                let finally = match a.get(3) {
                    Some(f) => Some(Box::new(self.lower(f)?)),
                    None => None,
                };
                Ok(Node::Try { body: Box::new(body), var, catch, finally })
            }
            "inert" => match &a[0] {
                Expr::Sym(s) => Ok(Node::Const(Value::Sym(Rc::from(s.as_str())))),
                e => self.lower_quote(e),
            },
            "quote" => self.lower_quote(&a[0]),
            "escape" => self.lower(&a[0]),
            // compiler hints in generated code: `Expr(:meta, :inline)`, `Expr(:inbounds, true)`
            "meta" | "inbounds" | "loopinfo" => Ok(Node::Const(Value::Nothing)),
            "$" => err(line, "`$` is only allowed in a quoted expression"),
            "toplevel_unused" => err(line, ""),
            "curly" => {
                if a[1..].iter().any(|x| self.mentions_local(x)) {
                    // `Vector{T}` where `T` is a variable
                    let name = a[0].as_sym().ok_or_else(|| TuarError::new("invalid type expression", line))?.to_string();
                    // (a struct is found now, in the module this code is in)
                    let head = match self.it.resolve_type(&a[0], &[], line) {
                        Ok(t @ Type::Struct(_)) => Value::Type(Rc::new(t)),
                        _ => Value::str(&name),
                    };
                    let mut args = vec![Node::Const(head)];
                    for x in &a[1..] {
                        args.push(self.lower(x)?);
                    }
                    return Ok(self.call_builtin("#apply_type", args));
                }
                self.type_node(whole, line)
            }
            // (`public` names are only documentation in Tuar)
            "using" | "import" | "public" => Ok(Node::Const(Value::Nothing)),
            "struct" | "abstract" | "module" => err(line, format!("`{h}` definitions are only allowed at top level")),
            "macro" => err(line, "`macro` definitions are only allowed at top level"),
            "..." => err(line, "splatting `...` is only allowed in calls and tuples"),
            _ => err(line, format!("unsupported syntax `{h}`")),
        }
    }

    /// A function's result converted to its declared return type.
    fn convert_return(&mut self, v: Node) -> LResult<Node> {
        let Some(t) = self.fns.last().and_then(|f| f.ret.clone()) else { return Ok(v) };
        if self.mentions_local(&t) {
            let t = self.lower(&t)?;
            return Ok(self.call_builtin("convert", vec![t, v]));
        }
        // (a type variable the body does not use: nothing to check)
        match self.it.resolve_type(&t, &[], self.line) {
            Ok(Type::Any) | Err(_) => Ok(v),
            Ok(t) => Ok(Node::TypeAssert(Box::new(v), t, true)),
        }
    }

    /// The thing a loop iterates over: `kwargs` gives pairs.
    fn lower_iter(&mut self, e: &Expr) -> LResult<Node> {
        let n = self.lower(e)?;
        if let (Some(s), Some(k)) = (e.as_sym(), self.fns.last().and_then(|f| f.kwrest.as_deref())) {
            if s == k {
                return Ok(self.call_builtin("pairs", vec![n]));
            }
        }
        Ok(n)
    }

    /// `:(...)` / `quote ... end`: an `Expr` value with its interpolations filled in.
    fn lower_quote(&mut self, e: &Expr) -> LResult<Node> {
        match e {
            Expr::Sym(s) => return Ok(Node::Const(Value::Sym(Rc::from(s.as_str())))),
            Expr::Int(_) | Expr::UInt(..) | Expr::Float(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Nothing => return self.lower(e),
            _ => {}
        }
        let mut xs = Vec::new();
        crate::meta::interpolations(e, 1, &mut xs);
        let k = self.it.quotes.len();
        let mut args = vec![Node::Const(Value::Int(k as i64))];
        for x in xs {
            args.push(self.lower(x)?);
        }
        self.it.quotes.push(Rc::new(e.clone()));
        Ok(self.call_builtin("#quote", args))
    }

    fn is_local(&self, name: &str) -> bool {
        self.fns.last().is_some_and(|f| f.lookup(name).is_some()) || (!self.fns.last().is_some_and(|f| f.globals.contains(name)) && self.resolve_outer(name).is_some())
    }

    /// Does a type expression use a local variable (a type parameter `T`)?
    fn mentions_local(&self, e: &Expr) -> bool {
        match e {
            Expr::Sym(s) => self.is_local(s),
            Expr::Node(h, a) if h == "curly" => a.iter().any(|x| self.mentions_local(x)),
            // `Tuple{typeof(x)}`
            Expr::Node(h, a) if h == "call" && a.len() == 2 && a[0].as_sym() == Some("typeof") => self.mentions_local(&a[1]),
            // `Vector{result_type(m, a, b)}`, `Vector{eltype(x)}`: a call on locals, evaluated when it runs
            Expr::Node(h, a) if h == "call" => a[1..].iter().any(|x| self.uses_local(x)),
            _ => false,
        }
    }

    /// Does an ordinary expression read a local variable?
    fn uses_local(&self, e: &Expr) -> bool {
        match e {
            Expr::Sym(s) => self.is_local(s),
            Expr::Node(h, _) if h == "->" || h == "quote" || h == "inert" => false,
            Expr::Node(_, a) => a.iter().any(|x| self.uses_local(x)),
            _ => false,
        }
    }

    /// A type expression in a function body: resolved now if it can be, otherwise when it runs
    /// (`Vector{Method}` in a function that is never called, a type defined later).
    fn type_node(&mut self, e: &Expr, line: u32) -> LResult<Node> {
        match self.it.resolve_type(e, &[], line) {
            Ok(t) => Ok(Node::TypeVal(t)),
            Err(_) if self.fns.iter().any(|f| !f.toplevel) => {
                let k = self.it.quotes.len();
                self.it.quotes.push(Rc::new(e.clone()));
                Ok(self.call_builtin("#type_expr", vec![Node::Const(Value::Int(k as i64))]))
            }
            Err(e) => Err(e),
        }
    }

    fn call_builtin(&mut self, name: &str, args: Vec<Node>) -> Node {
        let fid = self.it.builtin_fid(name);
        let args = args.into_iter().map(|node| Arg { node, splat: false }).collect();
        Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args, kw: vec![], cache: CallCache::default() }
    }

    /// Does `name` mean the builtin of that name here?
    fn is_builtin(&self, name: &str) -> bool {
        !self.is_local(name) && matches!((self.it.global_value_in(name), self.it.builtin_id(name)), (Some(Value::Func(f)), Some(b)) if *f == b)
    }

    fn lower_cond(&mut self, c: &Expr) -> LResult<Node> {
        // `elseif` conditions arrive as (block cond)
        if c.is_head("block") {
            return self.lower_block(c.args());
        }
        self.lower(c)
    }

    fn lower_call(&mut self, a: &[Expr]) -> LResult<Node> {
        let f = &a[0];
        let args = &a[1..];
        let plain_args = !args.iter().any(|x| x.is_head("parameters") || x.is_head("kw") || x.is_head("..."));
        if f.as_sym() == Some("ccall") {
            return self.lower_ccall(args);
        }
        // `Random.shuffle!(rng, v)`: an in-out standard-library function by its qualified name
        if let Expr::Node(h, p) = f {
            if let (true, Some(m), Some(Expr::Node(ih, n))) = (h == ".", p.first().and_then(known_module), p.get(1)) {
                if let (true, Some(name)) = (ih == "inert", n[0].as_sym()) {
                    if is_inout(name) && qualified_name(m, name).is_none() && self.is_builtin(name) {
                        let mut v = a.to_vec();
                        v[0] = Expr::sym(name);
                        return self.lower_call(&v);
                    }
                }
            }
        }
        if let Expr::Sym(name) = f {
            let is_local = self.fns.last().is_some_and(|sc| sc.lookup(name).is_some());
            // `big(π)`, `BigFloat(ℯ)`: the constant to full precision (Tuar's `π` is a `Float64`)
            if !is_local && plain_args && (name == "big" || name == "BigFloat") && args.len() == 1 {
                if let Some(c @ ("π" | "pi" | "ℯ")) = args[0].as_sym() {
                    if !self.is_local(c) {
                        return self.lower_call(&[Expr::sym("_bigconst"), Expr::node("quote", vec![Expr::sym(c)])]);
                    }
                }
            }
            if !is_local && plain_args {
                // `A' * B * ...`: `_tmul(A, B, ...)` multiplies by A' without forming it, and
                // treats a vector's adjoint as a row vector (`x'y` and `x'A*x` are scalars)
                // `(x'A) * x` (how `x'A*x` parses) flattens to `x' * A * x`
                let mut flat: Vec<Expr> = args.to_vec();
                while name == "*" && flat.len() >= 2 {
                    match &flat[0] {
                        Expr::Node(h, inner) if h == "call" && inner.len() >= 3 && inner[0].as_sym() == Some("*") && inner[1].is_head("'") => {
                            let mut v = inner[1..].to_vec();
                            v.extend_from_slice(&flat[1..]);
                            flat = v;
                        }
                        _ => break,
                    }
                }
                let args = &flat[..];
                if name == "*" && args.len() >= 2 && args[0].is_head("'") {
                    let fid = self.it.builtin_fid("_tmul");
                    let mut cargs = vec![Arg { node: self.lower(&args[0].args()[0])?, splat: false }];
                    for x in &args[1..] {
                        cargs.push(Arg { node: self.lower(x)?, splat: false });
                    }
                    return Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: cargs, kw: vec![], cache: Default::default() });
                }
                // operators with fast paths
                if args.len() == 2 {
                    if let Some(op) = BinOp::from_name(name) {
                        let fid = self.it.builtin_fid(op.name());
                        let rhs = match lit_neg_pow(name, &args[1]) {
                            Some(c) => Node::Const(c),
                            None => self.lower(&args[1])?,
                        };
                        return Ok(Node::Bin(op, fid, Box::new(self.lower(&args[0])?), Box::new(rhs)));
                    }
                }
                if args.len() > 2 && (name == "+" || name == "*") {
                    // n-ary: fold left
                    let op = BinOp::from_name(name).unwrap();
                    let fid = self.it.builtin_fid(name);
                    let mut node = self.lower(&args[0])?;
                    for x in &args[1..] {
                        node = Node::Bin(op, fid, Box::new(node), Box::new(self.lower(x)?));
                    }
                    return Ok(node);
                }
                if args.len() == 1 && name == "-" {
                    let fid = self.it.builtin_fid("-");
                    return Ok(Node::Neg(fid, Box::new(self.lower(&args[0])?)));
                }
                if args.len() == 1 && name == "!" {
                    return Ok(Node::Not(Box::new(self.lower(&args[0])?)));
                }
                if args.len() == 1 && name == "+" {
                    return self.lower(&args[0]);
                }
            }
            if let Some(base) = name.strip_prefix('.') {
                if !base.is_empty() && base != "." {
                    return self.lower_broadcast_op(base, args);
                }
            }
            if name == ":" && (args.len() == 2 || args.len() == 3) {
                let ns = args.iter().map(|x| self.lower(x)).collect::<LResult<Vec<_>>>()?;
                let fid = self.it.builtin_fid(":");
                return Ok(Node::Call {
                    f: Box::new(Node::Const(Value::Func(fid))),
                    args: ns.into_iter().map(|n| Arg { node: n, splat: false }).collect(),
                    kw: vec![],
                    cache: CallCache::default(),
                });
            }
            // `get!(Vector{Int}, d, k)`: a type to call for the default is `() -> Vector{Int}()`; so in
            // `push!(get!(Vector{Int}, d, k), x)`
            let default_type = |g: &[Expr]| g.len() == 3 && (g[0].is_head("curly") || matches!(g[0].as_sym(), Some("Dict" | "Set" | "Vector" | "Int" | "Float64" | "String")));
            let as_lambda = |g: &[Expr]| vec![Expr::node("->", vec![Expr::node("tuple", vec![]), Expr::node("block", vec![Expr::node("call", vec![g[0].clone()])])]), g[1].clone(), g[2].clone()];
            if name == "get!" && plain_args && default_type(args) && self.is_builtin(name) {
                return self.lower_call(&Expr::call("get!", as_lambda(args)).args().to_vec());
            }
            if let (true, true, Some(Expr::Node(h, g))) = (is_inout(name), plain_args, args.first()) {
                if h == "call" && g[0].as_sym() == Some("get!") && default_type(&g[1..]) && self.is_builtin("get!") {
                    let mut v = a.to_vec();
                    v[1] = Expr::call("get!", as_lambda(&g[1..]));
                    return self.lower_call(&v);
                }
            }
            // `filter!(f, v)`, `map!(f, dest, v)` and `shuffle!(rng, v)` change their second argument
            // (so does `get!(f, d, k)`, as a `do` block makes it)
            if plain_args && args.len() >= 2 && matches!(name.as_str(), "filter!" | "map!" | "shuffle!" | "rand!" | "randn!" | "randexp!" | "get!") && self.is_builtin(name) {
                let second = match name.as_str() {
                    "map!" => args.len() >= 3,
                    "get!" => args.len() == 3 && args[0].is_head("->"),
                    _ => args.len() == 2,
                };
                if second {
                    let mut v = vec![Expr::Sym(format!("#{name}")), args[1].clone(), args[0].clone()];
                    v.extend_from_slice(&args[2..]);
                    return self.lower_call(&v);
                }
            }
            // `view(A, i, :)`: as `@view A[i, :]`
            if name == "view" && plain_args && args.len() >= 2 && !self.is_local(name) && !args.iter().any(|a| a.is_head("...")) {
                let user = matches!(self.it.global_value_in(name), Some(Value::Func(f)) if !self.it.fns[*f as usize].base);
                if !user {
                    return self.lower_ref(args);
                }
            }
            // Julia sizes the table of `Dict(generator)` when it knows the length
            if let ("Dict" | "Set", [g]) = (name.as_str(), args) {
                let unsized_gen = g.is_head("flatten") || (g.is_head("generator") && g.args().get(1).is_some_and(|f| f.is_head("filter")));
                if unsized_gen && !self.is_local(name) {
                    let g = self.lower(g)?;
                    return Ok(self.call_builtin(&format!("#{name}"), vec![g]));
                }
            }
            // `push!(get!(d, k, default), x)`: change the element in the dictionary
            if is_inout(name) && plain_args && !args.is_empty() {
                if let Expr::Node(h, g) = &args[0] {
                    let lambda = g.get(1).is_some_and(|x| x.is_head("->"));
                    if h == "call" && g.len() == 4 && g[0].as_sym() == Some("get!") && self.is_builtin("get!") && self.is_place(&g[1 + lambda as usize])? {
                        let (mut pre, mut tmps) = (Vec::new(), Vec::new());
                        let (d, key) = if lambda { (&g[2], &g[3]) } else { (&g[1], &g[2]) };
                        let k = self.bind(key, &mut pre, &mut tmps)?;
                        let call = if lambda { vec![g[1].clone(), d.clone(), k.clone()] } else { vec![d.clone(), k.clone(), g[3].clone()] };
                        pre.push(self.lower(&Expr::call("get!", call))?);
                        let mut v = a.to_vec();
                        v[1] = Expr::node("ref", vec![d.clone(), k]);
                        let call = self.lower_call(&v)?;
                        return Ok(with_temps(pre, tmps, call));
                    }
                }
            }
            // in-out call: `f!(x, ...)` with `x` a variable or a nested place (`f!(c.v, ...)`)
            if is_inout(name) {
                if let Some(n) = self.lower_inout_call(f, args)? {
                    return Ok(n);
                }
            }
        }
        // the same for a function in a field or a module: `k.f!(x, ...)`, `M.f!(x, ...)`
        if let Expr::Node(h, p) = f {
            if h == "." && matches!(p.get(1), Some(Expr::Node(ih, n)) if ih == "inert" && n[0].as_sym().is_some_and(is_inout)) {
                if let Some(n) = self.lower_inout_call(f, args)? {
                    return Ok(n);
                }
            }
        }
        // `eval(x)` runs in the module this code is in; `M.eval(x)`, `Core.eval(M, x)`
        let eval_of = match f {
            Expr::Sym(s) if s == "eval" && !self.is_local("eval") && self.it.global_value_in("eval").is_none() => Some(None),
            Expr::Node(h, p) if h == "." && p.len() == 2 && matches!(&p[1], Expr::Node(ih, n) if ih == "inert" && n[0].as_sym() == Some("eval")) => Some(Some(&p[0])),
            _ => None,
        };
        if let Some(m) = eval_of {
            let here = Node::Const(Value::Int(self.it.cur_module as i64));
            let module = match m {
                Some(e) if known_module(e).is_none() => match self.it.module_of_expr(e) {
                    Some(k) => Node::Const(Value::Int(k as i64)),
                    None => here,
                },
                _ => here,
            };
            match args {
                [x] => {
                    let x = self.lower(x)?;
                    return Ok(self.call_builtin("#eval", vec![module, x]));
                }
                [m, x] => {
                    let m = self.lower(m)?;
                    let x = self.lower(x)?;
                    return Ok(self.call_builtin("#eval", vec![m, x]));
                }
                _ => {}
            }
        }
        // `NamedTuple{(:a, :b)}((x, y))`
        if let (Expr::Node(h, t), [x]) = (f, args) {
            if h == "curly" && t.len() == 2 && t[0].as_sym() == Some("NamedTuple") {
                let names = self.lower(&t[1])?;
                let x = self.lower(x)?;
                return Ok(self.call_builtin("#namedtuple", vec![names, x]));
            }
        }
        let fnode = match f {
            Expr::Sym(name) if name.starts_with('#') => self.callee_var(name)?,
            _ => self.lower_callee(f)?,
        };
        let (largs, kw) = self.lower_args(args)?;
        Ok(Node::Call { f: Box::new(fnode), args: largs, kw, cache: CallCache::default() })
    }

    /// `f!(args...)`: the first argument is in-out, and so is any other that `f!` changes
    /// (`Interp::inout_mask`, known when the call runs). Arguments that are places can be written
    /// back: variables (moved into the call), and nested places (`c.v`, `a[i]`, `@view a[r]`),
    /// read into a temporary that is written back through the path. `None`: no argument is a
    /// place (a plain call).
    fn lower_inout_call(&mut self, f: &Expr, args: &[Expr]) -> LResult<Option<Node>> {
        let positional: Vec<usize> = (0..args.len()).filter(|&k| !args[k].is_head("parameters") && !args[k].is_head("kw")).collect();
        let Some(&first) = positional.first() else { return Ok(None) };
        // places after a splatted argument have no known position
        let nplace = positional.iter().position(|&k| args[k].is_head("...")).unwrap_or(positional.len());
        let first_path = match &args[first] {
            Expr::Sym(s) => self.is_captured(s),
            x => nplace > 0 && self.is_place(x)?,
        };
        let any_place = |lw: &mut Self| -> LResult<bool> {
            for &k in &positional[..nplace] {
                if lw.is_place(&args[k])? {
                    return Ok(true);
                }
            }
            Ok(false)
        };
        if !any_place(self)? {
            return Ok(None);
        }
        let fnode = match f {
            Expr::Sym(name) => self.callee_var(name)?,
            f => self.lower_callee(f)?,
        };
        let (mut pre, mut tmps) = (Vec::new(), Vec::new());
        let (mut places, mut after) = (Vec::new(), Vec::new());
        // the other arguments, in order; places get a slot
        let mut rest: Vec<Expr> = Vec::with_capacity(args.len());
        for (k, x) in args.iter().enumerate() {
            let pos = positional.iter().position(|&p| p == k);
            let Some(pos) = pos.filter(|&p| p < nplace && (p > 0 || !first_path)) else {
                if pos != Some(0) || !first_path {
                    rest.push(x.clone());
                }
                continue;
            };
            // (a module global other than the first argument, inside a function, is read only:
            // compiled code may treat it as a constant)
            let toplevel = self.fns.last().is_none_or(|f| f.toplevel);
            match x {
                Expr::Sym(s) if !self.is_captured(s) && (pos == 0 || toplevel || self.is_local(s)) => {
                    let lv = self.index_target(s)?;
                    places.push(InoutPlace { pos: pos as u32, lv, root: Some(lv), name: Rc::from(s.as_str()), path: Rc::from([]) });
                    rest.push(x.clone());
                }
                Expr::Sym(s) if !self.is_captured(s) => rest.push(x.clone()),
                x if pos > 0 && self.is_place(x)? => {
                    // read into a temporary; write back through the path if the callee changes it
                    let (root, steps) = self.lower_path(x)?;
                    let v = self.lower(x)?;
                    let (tname, t) = self.temp();
                    pre.push(Node::SetLocal(t, Box::new(v)));
                    tmps.push(t);
                    let root_lv = match &root {
                        PathRoot::Var(lv) => Some(*lv),
                        PathRoot::Value(..) => None,
                    };
                    places.push(InoutPlace { pos: pos as u32, lv: LValue::Local(t), root: root_lv, name: Rc::from(place_root_name(x)), path: self.path_keys(x).into() });
                    after.push((pos as u32, Self::set_path(root, steps, PathOp::Replace { val: Node::Local(t) })));
                    rest.push(Expr::Sym(tname));
                }
                _ => rest.push(x.clone()),
            }
        }
        let call = if first_path {
            let (rest, kw) = self.lower_args(&rest)?;
            let (root, steps) = self.lower_path(&args[first])?;
            if let PathRoot::Var(lv) = &root {
                places.insert(0, InoutPlace { pos: 0, lv: *lv, root: Some(*lv), name: Rc::from(place_root_name(&args[first])), path: self.path_keys(&args[first]).into() });
            }
            Self::set_path(root, steps, PathOp::Call { f: fnode, rest, kw, places, after })
        } else {
            let (largs, kw) = self.lower_args(&rest)?;
            Node::CallInout { f: Box::new(fnode), args: largs, kw, places, after }
        };
        Ok(Some(with_temps(pre, tmps, call)))
    }

    /// The function an in-out call calls: `#map!` is a hidden builtin.
    fn callee_var(&mut self, name: &str) -> LResult<Node> {
        if name.starts_with('#') && self.fns.last().is_none_or(|sc| sc.lookup(name).is_none()) {
            if let Some(f) = self.it.builtin_id(name) {
                return Ok(Node::Const(Value::Func(f)));
            }
        }
        self.read_var(name)
    }

    /// The path of place `x` from its variable (`InoutPlace::path`). `x` has been lowered already.
    fn path_keys(&mut self, x: &Expr) -> Vec<PathKey> {
        match x {
            Expr::Sym(_) => vec![],
            Expr::Node(h, a) if h == "." && a.len() == 2 && a[1].is_head("inert") => {
                let mut p = self.path_keys(&a[0]);
                p.push(a[1].args().first().and_then(|n| n.as_sym()).map_or(PathKey::Unknown, |n| PathKey::Field(Rc::from(n))));
                p
            }
            Expr::Node(h, a) if h == "ref" => {
                let mut p = self.path_keys(&a[0]);
                let idx = a[1..].iter().map(|i| match i {
                    Expr::Int(i) => KeyIndex::Int(*i),
                    Expr::Sym(s) if !matches!(s.as_str(), "end" | "begin" | ":") => match self.read_var(s) {
                        Ok(Node::Local(v)) => KeyIndex::Var(LValue::Local(v)),
                        Ok(Node::Global(g)) => KeyIndex::Var(LValue::Global(g)),
                        _ => KeyIndex::Unknown,
                    },
                    _ => KeyIndex::Unknown,
                });
                p.push(PathKey::Index(idx.collect()));
                p
            }
            _ => vec![PathKey::Unknown],
        }
    }

    /// Does an in-out call write to argument expression `x`?
    fn is_place(&mut self, x: &Expr) -> LResult<bool> {
        Ok(match x {
            Expr::Sym(_) => true,
            Expr::Node(h, a) if h == "." => a.len() == 2 && a[1].is_head("inert"),
            Expr::Node(h, a) if h == "ref" => !self.is_typed_literal(&a[0])?,
            _ => view_of(x).is_some(),
        })
    }

    /// `ccall(f, Ret, (T1, T2, ...), args...)`
    fn lower_ccall(&mut self, a: &[Expr]) -> LResult<Node> {
        let line = self.line;
        let a: Vec<&Expr> = a.iter().filter(|e| !matches!(e, Expr::Line(_))).collect();
        // a calling convention may come before the return type; the platform's own is always used
        let skip = matches!(a.get(1).and_then(|e| e.as_sym()), Some("cdecl" | "stdcall" | "fastcall" | "thiscall")) as usize;
        let (Some(f), Some(ret), Some(Expr::Node(h, types))) = (a.first(), a.get(1 + skip), a.get(2 + skip)) else {
            return err(line, "ccall: expected `ccall(function, ReturnType, (ArgumentTypes...,), arguments...)`");
        };
        if h != "tuple" {
            return err(line, "ccall argument types must be a tuple; try `(T,)`");
        }
        let args = &a[3 + skip..];
        // `T...`: any number of arguments of type T, passed as C passes variadic arguments
        let mut fixed = args.len();
        let mut tys: Vec<&Expr> = types.iter().collect();
        if let Some(Expr::Node(h, t)) = types.last() {
            if h == "..." {
                fixed = tys.len() - 1;
                tys.pop();
                while tys.len() < args.len() {
                    tys.push(&t[0]);
                }
            }
        }
        if tys.len() != args.len() {
            return err(line, format!("ccall: {} argument types but {} arguments", tys.len(), args.len()));
        }
        self.build_ccall(f, ret, &tys, args, fixed)
    }

    /// `@ccall lib.f(x::T, ...; vararg::V, ...)::Ret`
    fn lower_ccall_macro(&mut self, a: &[Expr]) -> LResult<Node> {
        let line = self.line;
        let usage = "@ccall: expected `@ccall f(x::T, ...)::ReturnType`, `@ccall lib.f(...)::T` or `@ccall $pointer(...)::T`";
        let Some(Expr::Node(h, sig)) = a.iter().rfind(|e| !matches!(e, Expr::Line(_))) else { return err(line, usage) };
        let (true, Some(Expr::Node(hc, call)), Some(ret)) = (h == "::", sig.first(), sig.get(1)) else { return err(line, usage) };
        if hc != "call" {
            return err(line, usage);
        }
        let mut plain: Vec<&Expr> = Vec::new();
        let mut var: Vec<&Expr> = Vec::new();
        for x in &call[1..] {
            if x.is_head("parameters") { var.extend(x.args()) } else { plain.push(x) }
        }
        let fixed = plain.len();
        plain.extend(var);
        let (mut tys, mut args) = (Vec::new(), Vec::new());
        for x in plain {
            match x {
                Expr::Node(h, p) if h == "::" && p.len() == 2 => {
                    args.push(&p[0]);
                    tys.push(&p[1]);
                }
                _ => return err(line, "@ccall: arguments need type annotations, `x::T`"),
            }
        }
        let quoted = |s: &str| Expr::node("inert", vec![Expr::sym(s)]);
        let f = match &call[0] {
            Expr::Sym(s) => quoted(s),
            Expr::Node(h, p) if h == "$" => p[0].clone(),
            Expr::Node(h, p) if h == "." && p.len() == 2 => Expr::node("tuple", vec![p[1].clone(), p[0].clone()]),
            _ => return err(line, usage),
        };
        self.build_ccall(&f, ret, &tys, &args, fixed)
    }

    fn build_ccall(&mut self, f: &Expr, ret: &Expr, tys: &[&Expr], args: &[&Expr], fixed: usize) -> LResult<Node> {
        use crate::ffi::{CCall, CSig, CTarget, CType};
        let line = self.line;
        let quoted = |e: &Expr| -> Option<Sym> {
            match e {
                Expr::Str(s) => Some(Rc::from(s.as_str())),
                Expr::Node(h, n) if (h == "inert" || h == "quote") && n.len() == 1 => n[0].as_sym().map(Rc::from),
                _ => None,
            }
        };
        let (target, name) = if let Some(s) = quoted(f) {
            (CTarget::Process(s.clone()), s.to_string())
        } else if let Expr::Node(h, p) = f
            && h == "tuple"
            && p.len() == 2
        {
            let Some(s) = quoted(&p[0]) else { return err(line, "ccall: the function's name must be a literal, `(:name, library)`") };
            (CTarget::Library(s.clone(), self.lower(&p[1])?), s.to_string())
        } else {
            (CTarget::Pointer(self.lower(f)?), "a function pointer".to_string())
        };
        let mut ctype = |e: &Expr| -> LResult<CType> {
            // (Tuar has no `Float32` value: C's `float` is passed and returned as a `Float64`)
            if matches!(e.as_sym(), Some("Cfloat" | "Float32")) {
                return Ok(CType::F32);
            }
            let t = self.it.resolve_type(e, &[], line)?;
            crate::ffi::ctype(self.it, &t).map_err(|m| TuarError::new(format!("ccall: {m}"), line))
        };
        let ret = ctype(ret)?;
        let types = tys.iter().map(|t| ctype(t)).collect::<LResult<Vec<_>>>()?;
        let toplevel = self.fns.last().is_none_or(|f| f.toplevel);
        let (mut nodes, mut places) = (Vec::with_capacity(args.len()), Vec::with_capacity(args.len()));
        for (x, t) in args.iter().zip(&types) {
            nodes.push(self.lower(x)?);
            // a variable: C may write into its array (a global inside a function is read only)
            places.push(match x {
                Expr::Sym(s) if matches!(t, CType::Ptr(_)) && !self.is_captured(s) && (toplevel || self.is_local(s)) => Some(self.index_target(s)?),
                _ => None,
            });
        }
        Ok(Node::CCall(Box::new(CCall { target, sig: CSig { ret, args: types, fixed, name, addr: Cell::new(0) }, args: nodes, places })))
    }

    fn lower_callee(&mut self, f: &Expr) -> LResult<Node> {
        // `Base.sum(x)` / `Statistics.mean(x)`: the standard library's names are plain;
        // `M.f(x)`: module M's `f`
        if f.is_head(".") {
            if let Some(n) = self.module_member(f) {
                return Ok(n);
            }
            if let (Some(m), Some(Expr::Node(ih, n))) = (f.args().first().and_then(known_module), f.args().get(1)) {
                if ih == "inert" {
                    if let Some(name) = n[0].as_sym() {
                        return Ok(Node::Global(self.it.global_id(qualified_name(m, name).unwrap_or(name))));
                    }
                }
            }
        }
        self.lower(f)
    }

    /// `M.x` / `A.B.x` where `M` names a user module or package (and is not a local variable).
    fn module_member(&mut self, e: &Expr) -> Option<Node> {
        let a = e.args();
        let (Some(obj), Some(Expr::Node(ih, n))) = (a.first(), a.get(1)) else { return None };
        if ih != "inert" || self.it.modules.len() == 1 {
            return None;
        }
        let name = n.first()?.as_sym()?;
        let mut root = obj;
        while root.is_head(".") {
            root = root.args().first()?;
        }
        let r = root.as_sym()?;
        if is_known_module(r) || self.fns.last().is_some_and(|sc| sc.lookup(r).is_some()) {
            return None;
        }
        let m = self.it.module_of_expr(obj)?;
        let key = self.it.member_key(m, name);
        Some(Node::Global(self.it.global_id(&key)))
    }

    fn lower_broadcast_op(&mut self, base: &str, args: &[Expr]) -> LResult<Node> {
        let largs = args
            .iter()
            .enumerate()
            .map(|(i, x)| match lit_neg_pow(base, x).filter(|_| i == 1 && args.len() == 2) {
                Some(c) => Ok(Node::Const(c)),
                None => self.lower(x),
            })
            .collect::<LResult<Vec<_>>>()?;
        let op = if largs.len() == 2 { BinOp::from_name(base) } else { None };
        let fnode = self.read_var(base)?;
        Ok(Node::Broadcast { f: Box::new(fnode), op, args: largs, kw: vec![] })
    }

    fn lower_dot(&mut self, a: &[Expr]) -> LResult<Node> {
        match &a[1] {
            Expr::Node(h, n) if h == "inert" => {
                let field = n[0].as_sym().unwrap_or("?");
                if let Some(node) = self.module_member(&Expr::node(".", a.to_vec())) {
                    return Ok(node);
                }
                if let Some(m) = known_module(&a[0]) {
                    let root = a[0].as_sym().unwrap_or("Base");
                    if self.fns.last().is_none_or(|sc| sc.lookup(root).is_none()) {
                        return Ok(Node::Global(self.it.global_id(qualified_name(m, field).unwrap_or(field))));
                    }
                }
                let obj = self.lower(&a[0])?;
                Ok(Node::GetField(Box::new(obj), Rc::from(field), Cell::new(0)))
            }
            Expr::Node(h, args) if h == "tuple" => {
                // f.(args)
                let fnode = self.lower_callee(&a[0])?;
                let (largs, kw) = self.lower_args(args)?;
                if largs.iter().any(|a| a.splat) {
                    return err(self.line, "splatting inside a broadcast call is not supported yet");
                }
                let largs = largs.into_iter().map(|a| a.node).collect();
                Ok(Node::Broadcast { f: Box::new(fnode), op: None, args: largs, kw })
            }
            _ => err(self.line, "unsupported `.` syntax"),
        }
    }

    fn lower_assign(&mut self, lhs: &Expr, rhs: &Expr) -> LResult<Node> {
        let line = self.line;
        match lhs {
            Expr::Sym(name) => {
                if let Some(m) = rhs.as_sym().and_then(|r| self.it.find_module(r)) {
                    self.it.module_aliases.insert(name.to_string(), m);
                }
                // `f! = (x, ...) -> ...`: named `f!`, so it writes its first argument back
                let arrow = match rhs {
                    Expr::Node(h, a) if h == "->" => Some((&a[0], &a[1])),
                    Expr::Node(h, a) if h == "function" && a.len() == 2 && (a[0].is_head("tuple") || a[0].is_head("...")) => Some((&a[0], &a[1])),
                    _ => None,
                };
                let v = match arrow {
                    Some((p, b)) if is_inout(name) => self.lower_arrow(p, b, name)?,
                    _ => self.lower(rhs)?,
                };
                let lv = self.lvalue(name)?;
                Ok(self.set(lv, v))
            }
            Expr::Node(h, a) if h == "::" => {
                let v = self.lower(rhs)?;
                let name = a[0].as_sym().ok_or_else(|| TuarError::new("invalid typed assignment", line))?;
                if self.mentions_local(&a[1]) {
                    let t = self.lower(&a[1])?;
                    let v = self.call_builtin("convert", vec![t, v]);
                    let lv = self.lvalue(name)?;
                    return Ok(self.set(lv, v));
                }
                let t = self.it.resolve_type(&a[1], &[], line)?;
                let lv = self.lvalue(name)?;
                Ok(self.set(lv, Node::TypeAssert(Box::new(v), t, true)))
            }
            Expr::Node(h, a) if h == "tuple" => {
                self.lower_destructure(a, rhs)
            }
            Expr::Node(h, a) if h == "ref" => {
                let (root, steps) = self.lower_path(&a[0])?;
                let idx = self.lower_path_indices(&a[0], &a[1..])?;
                let val = self.lower(rhs)?;
                Ok(Self::set_path(root, steps, PathOp::Index { idx, val, broadcast: false }))
            }
            Expr::Node(h, a) if h == "." => {
                let field = match &a[1] {
                    Expr::Node(ih, n) if ih == "inert" => n[0].as_sym().unwrap_or("?").to_string(),
                    _ => return err(line, "invalid field assignment"),
                };
                if !matches!(a[0], Expr::Sym(_)) {
                    let val = self.lower(rhs)?;
                    let (root, steps) = self.lower_path(&a[0])?;
                    return Ok(Self::set_path(root, steps, PathOp::Field { field: Rc::from(field.as_str()), val }));
                }
                let obj = self.lower(&a[0])?;
                let v = self.lower(rhs)?;
                let target = match &a[0] {
                    // (a captured mutable struct is shared: its fields can be set)
                    Expr::Sym(name) if !self.is_captured(name) => Some(self.index_target(name)?),
                    _ => None,
                };
                Ok(Node::SetField { obj: Box::new(obj), field: Rc::from(field.as_str()), val: Box::new(v), target })
            }
            Expr::Node(h, _) if h == "call" || h == "where" => {
                // local function definition (closure) inside a function body
                let mut sig = parse_signature(lhs, line)?;
                let name = sig.name.clone();
                let prelude = static_params(&mut sig.params, &sig.where_vars, &sig.kwtypes, rhs);
                let body = with_prelude(prelude, rhs);
                let (params, body) = optional_params(&name, std::mem::take(&mut sig.params), body, line)?;
                self.next_self = Some(name.to_string());
                let (lam, caps) = self.lower_lambda_ret(&name, &params, &sig.kwparams, &body, sig.ret.as_ref(), line)?;
                let lv = self.lvalue(&name)?;
                let node = Node::MakeClosure { lam: Rc::new(lam), captures: caps };
                Ok(self.set(lv, node))
            }
            _ => err(line, "invalid assignment target"),
        }
    }

    fn lower_dot_assign(&mut self, lhs: &Expr, rhs: &Expr) -> LResult<Node> {
        match lhs {
            Expr::Node(h, a) if h == "ref" => {
                let (root, steps) = self.lower_path(&a[0])?;
                let idx = self.lower_path_indices(&a[0], &a[1..])?;
                let val = self.lower(rhs)?;
                Ok(Self::set_path(root, steps, PathOp::Index { idx, val, broadcast: true }))
            }
            _ => {
                let val = self.lower(rhs)?;
                let (root, steps) = self.lower_path(lhs)?;
                Ok(Self::set_path(root, steps, PathOp::Broadcast { val }))
            }
        }
    }

    fn lower_ref(&mut self, a: &[Expr]) -> LResult<Node> {
        // typed array literal: Float64[1, 2]
        if self.is_typed_literal(&a[0])? {
            let t = self.lower(&a[0])?;
            if a[1..].iter().any(|x| x.is_head("...")) {
                let (args, _) = self.lower_args(&a[1..])?;
                return Ok(self.call_builtin("#typed_array", vec![t, Node::Vect(args)]));
            }
            let elts = a[1..].iter().map(|x| self.lower(x)).collect::<LResult<Vec<_>>>()?;
            return Ok(Node::TypedVect(Box::new(t), elts));
        }
        // `x[I...]`
        if a[1..].iter().any(|x| x.is_head("...")) && !a[1..].iter().any(contains_end) {
            let (args, _) = self.lower_args(a)?;
            let fid = self.it.builtin_fid("#getindex");
            return Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args, kw: vec![], cache: CallCache::default() });
        }
        let uses_end = a[1..].iter().any(contains_end);
        if uses_end && !matches!(a[0], Expr::Sym(_)) {
            // evaluate the base once into a temporary
            let tmp = self.cur().new_slot("#ref");
            let base = self.lower(&a[0])?;
            let idx = self.lower_indices(&a[1..], EndBase::Node(Node::Local(tmp)))?;
            let n = Node::Block(vec![Node::SetLocal(tmp, Box::new(base)), Node::Index(Box::new(Node::Local(tmp)), idx)]);
            return Ok(Node::Release(vec![tmp], Box::new(n)));
        }
        let base = self.lower(&a[0])?;
        let base_reader = match &base {
            Node::Local(s) => Node::Local(*s),
            Node::Global(g) => Node::Global(*g),
            _ => Node::Const(Value::Nothing),
        };
        let idx = self.lower_indices(&a[1..], EndBase::Node(base_reader))?;
        Ok(Node::Index(Box::new(base), idx))
    }

    /// Lower index expressions, replacing `end` with `lastindex(base, d)`.
    fn lower_indices(&mut self, idx: &[Expr], base: EndBase) -> LResult<Vec<Node>> {
        let n = idx.len();
        let mut out = Vec::new();
        for (d, x) in idx.iter().enumerate() {
            if contains_end(x) {
                // `#base<n>`: the indexed variable, under a name of its own (indices nest)
                let name = format!("#base{}", self.cur().slot_names.len());
                self.cur().new_slot(&name);
                let mut bargs = vec![Expr::Sym(name.clone())];
                if n > 1 {
                    bargs.push(Expr::Int(d as i64 + 1));
                }
                let replaced = replace_end(x, &Expr::call("lastindex", bargs));
                // lower with #base bound to the base node
                let node = self.with_base(&name, &base, |this| this.lower(&replaced))?;
                out.push(node);
            } else if x.as_sym() == Some(":") {
                out.push(Node::Const(Value::Sym(Rc::from(":"))));
            } else {
                out.push(self.lower(x)?);
            }
        }
        Ok(out)
    }

    /// Lower with `name` standing for the indexed value: the variable itself (a temporary would
    /// hold a second reference to the array, and make an update copy it) or an expression.
    fn with_base(&mut self, name: &str, base: &EndBase, f: impl FnOnce(&mut Self) -> LResult<Node>) -> LResult<Node> {
        let (slot, init) = match base {
            EndBase::Node(Node::Local(s)) => (*s, None),
            EndBase::Node(Node::Global(g)) => {
                self.base_globals.insert(name.to_string(), *g);
                return f(self);
            }
            EndBase::Node(_) => return err(self.line, "`end` in this indexing position is not supported"),
            EndBase::Expr(e) => {
                let v = self.lower(e)?;
                (self.cur().new_slot(name), Some(v))
            }
        };
        self.cur().scopes.push(HashMap::new());
        self.cur().scopes.last_mut().unwrap().insert(Rc::from(name), slot);
        let r = f(self);
        self.cur().scopes.pop();
        let inner = r?;
        Ok(match init {
            None => inner,
            Some(v) => Node::Release(vec![slot], Box::new(Node::Block(vec![Node::SetLocal(slot, Box::new(v)), inner]))),
        })
    }

    fn lower_for(&mut self, spec: &Expr, body: &Expr) -> LResult<Node> {
        let specs: Vec<&Expr> = if spec.is_head("block") { spec.stmts().collect() } else { vec![spec] };
        self.cur().scopes.push(HashMap::new());
        self.cur().hard_depth += 1;
        let r = self.lower_for_specs(&specs, body);
        self.cur().hard_depth -= 1;
        self.cur().scopes.pop();
        r
    }

    fn lower_for_specs(&mut self, specs: &[&Expr], body: &Expr) -> LResult<Node> {
        let line = self.line;
        let spec = specs[0];
        let (var, iter) = match spec {
            Expr::Node(h, a) if h == "=" => (&a[0], &a[1]),
            _ => return err(line, "invalid for-loop specification"),
        };
        let iter_node = self.lower_iter(iter)?;
        let pat = self.declare_pattern(var)?;
        let inner = if specs.len() > 1 { self.lower_for_specs(&specs[1..], body)? } else { self.lower(body)? };
        // fast path for integer ranges a:b / a:s:b
        if let (Pattern::Slot(slot), Expr::Node(h, ra)) = (&pat, iter) {
            if h == "call" && ra[0].as_sym() == Some(":") && (ra.len() == 3 || ra.len() == 4) {
                if let Node::Call { args, .. } = iter_node {
                    let mut it = args.into_iter().map(|a| Box::new(a.node));
                    let start = it.next().unwrap();
                    let (step, stop) = if ra.len() == 4 {
                        let s = it.next().unwrap();
                        (Some(s), it.next().unwrap())
                    } else {
                        (None, it.next().unwrap())
                    };
                    return Ok(Node::ForRange { slot: *slot, start, step, stop, body: Box::new(inner) });
                }
            }
        }
        Ok(Node::ForIter { pat, iter: Box::new(iter_node), body: Box::new(inner) })
    }

    fn declare_pattern(&mut self, var: &Expr) -> LResult<Pattern> {
        match var {
            Expr::Sym(s) => Ok(Pattern::Slot(self.cur().declare(s))),
            Expr::Node(h, a) if h == "tuple" => Ok(Pattern::Tuple(a.iter().map(|x| self.declare_pattern(x)).collect::<LResult<_>>()?)),
            Expr::Node(h, a) if h == "::" => self.declare_pattern(&a[0]),
            _ => err(self.line, "invalid loop variable"),
        }
    }

    fn lower_generator(&mut self, g: &Expr) -> LResult<Node> {
        let line = self.line;
        let (g, flatten) = if g.is_head("flatten") { (&g.args()[0], true) } else { (g, false) };
        let a = g.args();
        if !g.is_head("generator") {
            return err(line, "invalid comprehension");
        }
        let body = &a[0];
        let (filter, specs): (Option<&Expr>, Vec<&Expr>) = if a.len() == 2 && a[1].is_head("filter") {
            let f = a[1].args();
            (Some(&f[0]), f[1..].iter().collect())
        } else {
            (None, a[1..].iter().collect())
        };
        self.cur().scopes.push(HashMap::new());
        let r = (|| -> LResult<Node> {
            let mut lspecs = Vec::new();
            for s in specs {
                let (var, iter) = match s {
                    Expr::Node(h, x) if h == "=" => (&x[0], &x[1]),
                    _ => return err(line, "invalid comprehension specification"),
                };
                let it = self.lower_iter(iter)?;
                let pat = self.declare_pattern(var)?;
                lspecs.push((pat, it));
            }
            let f = match filter {
                Some(f) => Some(Box::new(self.lower(f)?)),
                None => None,
            };
            let b = if flatten { self.lower_generator(body)? } else { self.lower(body)? };
            Ok(Node::Comprehension { specs: lspecs, filter: f, body: Box::new(b), flatten })
        })();
        self.cur().scopes.pop();
        r
    }

    fn lower_arrow(&mut self, params: &Expr, body: &Expr, name: &str) -> LResult<Node> {
        let line = self.line;
        let plist: Vec<&Expr> = if params.is_head("tuple") { params.args().iter().collect() } else { vec![params] };
        let mut specs = Vec::new();
        let mut kws = Vec::new();
        // `(x; k = 1) -> ...` parses as a block: positional `x`, then keywords
        if params.is_head("block") {
            let mut items = params.args().iter().filter(|p| !p.is_head("line") && !matches!(p, Expr::Line(..)));
            if let Some(first) = items.next() {
                specs.push(parse_param(first, line)?);
            }
            for k in items {
                kws.push(parse_kwparam(k, line)?);
            }
        }
        let plist = if params.is_head("block") { Vec::new() } else { plist };
        for p in plist {
            if p.is_head("parameters") {
                for k in p.args() {
                    kws.push(parse_kwparam(k, line)?);
                }
                continue;
            }
            specs.push(parse_param(p, line)?);
        }
        let (specs, body) = optional_params(name, specs, body.clone(), line)?;
        let (lam, caps) = self.lower_lambda(name, &specs, &kws, &body, line)?;
        Ok(Node::MakeClosure { lam: Rc::new(lam), captures: caps })
    }

    /// `@warn msg x k=v ...`: `_log(level, file, line, msg, "x", x, "k", v, ...)`. `@debug` does
    /// nothing (Julia's default logger hides it and does not evaluate its arguments).
    fn lower_log(&mut self, level: &str, args: &[Expr]) -> LResult<Node> {
        let line = self.line;
        if level == "debug" {
            return Ok(Node::Const(Value::Nothing));
        }
        let mut xs = args.iter().filter(|e| !matches!(e, Expr::Line(_)));
        let Some(msg) = xs.next() else { return err(line, format!("@{level} needs a message")) };
        let file = self.it.file_sym();
        let mut nodes = vec![
            Node::Const(Value::str(level)),
            Node::Const(Value::str(&file)),
            Node::Const(Value::Int(line as i64)),
            self.lower(msg)?,
        ];
        for x in xs {
            let (name, val) = match x {
                Expr::Node(h, kv) if (h == "=" || h == "kw") && kv.len() == 2 => (kv[0].as_sym().unwrap_or("?").to_string(), &kv[1]),
                e => (crate::meta::code_of(self.it, e), e),
            };
            nodes.push(Node::Const(Value::str(&name)));
            nodes.push(self.lower(val)?);
        }
        let fid = self.it.builtin_fid("_log");
        let args = nodes.into_iter().map(|node| Arg { node, splat: false }).collect();
        Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args, kw: vec![], cache: CallCache::default() })
    }

    /// Julia's `Test` macros as code calling `stdlib/test.tuar`.
    fn test_macro(&mut self, name: &str, args: &[Expr], line: u32) -> LResult<Expr> {
        let args: Vec<&Expr> = args.iter().filter(|e| !matches!(e, Expr::Line(_))).collect();
        let file = Expr::Str(self.it.file_sym().to_string());
        let ln = Expr::Int(line as i64);
        let sym = Expr::sym;
        let block = |v: Vec<Expr>| Expr::node("block", v);
        let set = |a: Expr, b: Expr| Expr::node("=", vec![a, b]);
        // `let r = nothing; try r = body catch e; r = _TestThrew(e) end; tail(r) end`
        let guarded = |body: Expr, tail: Expr| {
            Expr::node(
                "let",
                vec![
                    block(vec![set(sym("#tr"), Expr::Nothing)]),
                    block(vec![
                        Expr::node("try", vec![block(vec![body]), sym("#te"), block(vec![set(sym("#tr"), Expr::call("_TestThrew", vec![sym("#te")]))])]),
                        tail,
                    ]),
                ],
            )
        };
        let Some(&first) = args.first() else { return err(line, format!("{name} needs an expression")) };
        match name {
            "@test" | "@test_broken" | "@test_skip" => {
                // trailing `atol = x` become keyword arguments of the tested call
                let mut ex = first.clone();
                let kws: Vec<Expr> = args[1..].iter().filter(|e| e.is_head("=")).map(|e| Expr::node("kw", e.args().to_vec())).collect();
                if !kws.is_empty() {
                    if let Expr::Node(h, a) = &mut ex
                        && h == "call"
                    {
                        // `a ≈ b atol = x` is `isapprox(a, b; atol = x)`
                        if a[0].as_sym() == Some("≈") {
                            a[0] = sym("isapprox");
                        }
                        a.extend(kws);
                    } else {
                        return err(line, format!("{name}: keyword arguments need a call, as in `@test a ≈ b atol = 1e-8`"));
                    }
                }
                let text = Expr::Str(crate::meta::code_of(self.it, &ex));
                let broken = Expr::Bool(name != "@test");
                if name == "@test_skip" {
                    return Ok(Expr::call("_test_record", vec![Expr::call("_TestValue", vec![Expr::Bool(false)]), text, file, ln, broken]));
                }
                const CMP: &[&str] = &["==", "!=", "≠", "===", "!==", "≈", "≉", "<", "<=", "≤", ">", ">=", "≥", "isapprox", "in", "∈", "∉", "isequal", "startswith", "endswith", "occursin"];
                let value = match &ex {
                    Expr::Node(h, a)
                        if h == "call" && a.len() >= 3 && a[0].as_sym().is_some_and(|f| CMP.contains(&f)) && a[1..3].iter().all(|x| !x.is_head("...") && !x.is_head("parameters")) =>
                    {
                        let mut call = a.clone();
                        call[1] = sym("#ta");
                        call[2] = sym("#tb");
                        Expr::node(
                            "let",
                            vec![
                                block(vec![set(sym("#ta"), a[1].clone()), set(sym("#tb"), a[2].clone())]),
                                block(vec![Expr::call("_TestCmp", vec![Expr::node("call", call), sym("#ta"), sym("#tb"), Expr::Str(a[0].as_sym().unwrap().to_string())])]),
                            ],
                        )
                    }
                    _ => Expr::call("_TestValue", vec![ex.clone()]),
                };
                Ok(guarded(set(sym("#tr"), value), Expr::call("_test_record", vec![sym("#tr"), text, file, ln, broken])))
            }
            "@test_throws" => {
                let Some(&ex) = args.get(1) else { return err(line, "@test_throws needs an exception type and an expression") };
                let text = Expr::Str(crate::meta::code_of(self.it, ex));
                let body = block(vec![ex.clone(), set(sym("#tr"), Expr::call("_TestNoThrow", vec![]))]);
                Ok(guarded(body, Expr::call("_test_throws_record", vec![first.clone(), sym("#tr"), text, file, ln])))
            }
            // the expression's value; `@test_nowarn`/`@test_logs` count as a passing test when it does not throw
            "@inferred" => Ok(args.last().copied().unwrap().clone()),
            _ if name != "@testset" => {
                let ex = args.last().copied().unwrap().clone();
                let text = Expr::Str(crate::meta::code_of(self.it, &ex));
                let body = block(vec![set(sym("#tv"), ex), set(sym("#tr"), Expr::call("_TestValue", vec![Expr::Bool(true)]))]);
                let tail = block(vec![Expr::call("_test_record", vec![sym("#tr"), text, file, ln, Expr::Bool(false)]), sym("#tv")]);
                Ok(Expr::node("let", vec![block(vec![set(sym("#tv"), Expr::Nothing)]), block(vec![guarded(body, tail)])]))
            }
            _ => {
                // `@testset [opts...] ["name"] begin ... end` or `... for x in xs ... end`
                let rest: Vec<&Expr> = args.iter().copied().filter(|e| !e.is_head("=")).collect();
                let (title, body) = match rest.as_slice() {
                    [b] => (Expr::Str("test set".into()), (*b).clone()),
                    [t, b] => ((*t).clone(), (*b).clone()),
                    _ => return err(line, "@testset needs an optional name and a `begin ... end` or `for` block"),
                };
                let one = |inner: Expr, title: Expr| {
                    Expr::node(
                        "let",
                        vec![
                            block(vec![set(sym("#ts"), Expr::call("_testset_begin", vec![title]))]),
                            block(vec![
                                Expr::node("try", vec![block(vec![inner]), sym("#tse"), block(vec![Expr::call("_testset_error", vec![sym("#ts"), sym("#tse"), file.clone(), ln.clone(), Expr::call("catch_backtrace", vec![])])])]),
                                Expr::call("_testset_end", vec![sym("#ts")]),
                            ]),
                        ],
                    )
                };
                Ok(match body {
                    Expr::Node(h, a) if h == "for" => Expr::node("for", vec![a[0].clone(), block(vec![one(a[1].clone(), title)])]),
                    b => one(b, title),
                })
            }
        }
    }

    fn lower_macro(&mut self, a: &[Expr]) -> LResult<Node> {
        let line = self.line;
        let name = match &a[0] {
            Expr::Sym(s) => s.clone(),
            // `Base.@ccallable` parses as `(. Base (inert @ccallable))`
            Expr::Node(h, x) if h == "." => match x.last() {
                Some(Expr::Node(q, y)) if (q == "inert" || q == "quote") && y.len() == 1 => y[0].as_sym().unwrap_or("").to_string(),
                Some(e) => e.as_sym().unwrap_or("").to_string(),
                None => String::new(),
            },
            _ => String::new(),
        };
        let args = &a[1..];
        if let Some((f, m)) = crate::meta::find_macro(self.it, &a[0]) {
            let e = crate::meta::expand(self.it, f, m, args, line)?;
            return self.lower(&e);
        }
        match name.as_str() {
            "@eval" => {
                let xs: Vec<&Expr> = args.iter().filter(|e| !matches!(e, Expr::Line(_))).collect();
                let (m, e) = match xs[..] {
                    [e] => (Node::Const(Value::Int(self.it.cur_module as i64)), e),
                    [m, e] => (self.lower(m)?, e),
                    _ => return err(line, "@eval needs an expression"),
                };
                let q = self.lower_quote(e)?;
                Ok(self.call_builtin("#eval", vec![m, q]))
            }
            "@macroexpand" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(e) => {
                    let m = Node::Const(Value::Int(self.it.cur_module as i64));
                    let q = self.lower_quote(e)?;
                    Ok(self.call_builtin("macroexpand", vec![m, q]))
                }
                None => err(line, "@macroexpand needs an expression"),
            },
            "@gensym" => {
                let mut out = Vec::new();
                for x in args {
                    if let Expr::Sym(s) = x {
                        let call = Expr::call("gensym", vec![Expr::node("inert", vec![x.clone()])]);
                        out.push(self.lower_assign(&Expr::sym(s), &call)?);
                    }
                }
                Ok(Node::Block(out))
            }
            "@doc" => Ok(Node::Const(Value::Nothing)),
            "@raw_str" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(e) => self.lower(e),
                None => err(line, "invalid raw string"),
            },
            "@MIME_str" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(e) => {
                    let t = self.it.resolve_type(&Expr::node("macrocall", vec![Expr::sym("@MIME_str"), e.clone()]), &[], line)?;
                    Ok(Node::TypeVal(t))
                }
                None => err(line, "invalid MIME string"),
            },
            "@enum" => err(line, "`@enum` is only allowed at top level"),
            // `if @generated ... else ... end` (an optionally generated function): the plain branch
            "@generated" if args.iter().all(|e| matches!(e, Expr::Line(_))) => Ok(Node::Const(Value::Bool(false))),
            "@generated" => err(line, "`@generated` functions are only allowed at top level"),
            // exported entry point of a library compiled ahead of time (`tuar build`, tuar-jit cgen.rs);
            // when the file just runs, it is the plain definition
            "@ccallable" => self.lower_block(args),
            "@ccall" => self.lower_ccall_macro(args),
            "@time" => Ok(Node::Measure(Measure::Time, Box::new(self.lower_block(args)?))),
            "@elapsed" => Ok(Node::Measure(Measure::Elapsed, Box::new(self.lower_block(args)?))),
            "@allocated" => Ok(Node::Measure(Measure::Allocated, Box::new(self.lower_block(args)?))),
            "@allocations" => Ok(Node::Measure(Measure::Allocations, Box::new(self.lower_block(args)?))),
            "@btime" | "@belapsed" => {
                // BenchmarkTools: `$x` interpolates a value; Tuar evaluates `x` on every evaluation,
                // which costs the same for a variable
                let args: Vec<&Expr> = args.iter().filter(|e| !matches!(e, Expr::Line(_))).collect();
                let Some(body) = args.first() else { return err(line, format!("{name} needs an expression")) };
                let body = Box::new(self.lower(&strip_interp(body))?);
                let mut setup = None;
                let mut opts = Vec::new();
                for o in &args[1..] {
                    match o {
                        Expr::Node(h, kv) if h == "=" && kv.len() == 2 => match kv[0].as_sym() {
                            Some("setup") => setup = Some(Box::new(self.lower(&strip_interp(&kv[1]))?)),
                            Some(k @ ("evals" | "samples" | "seconds")) => opts.push((Rc::from(k), self.lower(&kv[1])?)),
                            Some("teardown" | "gcsample" | "gctrial" | "time_tolerance" | "memory_tolerance") => {}
                            _ => return err(line, format!("unsupported {name} option `{}`", tuar_syntax::sexpr::sexpr(o))),
                        },
                        _ => return err(line, format!("unsupported {name} argument `{}`", tuar_syntax::sexpr::sexpr(o))),
                    }
                }
                Ok(Node::Bench { elapsed: name == "@belapsed", body, setup, opts })
            }
            "@code_ir" | "@code_typed" | "@code_native" | "@code_llvm" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(Expr::Node(h, c)) if h == "call" && !c.is_empty() => {
                    let f = Box::new(self.lower(&c[0])?);
                    let (cargs, _) = self.lower_args(&c[1..])?;
                    Ok(Node::CodeIr { native: matches!(name.as_str(), "@code_native" | "@code_llvm"), f, args: cargs })
                }
                _ => err(line, format!("{name} needs a function call, e.g. `{name} f(1.0)`")),
            },
            "@test" | "@test_broken" | "@test_skip" | "@test_throws" | "@test_nowarn" | "@test_logs" | "@inferred" | "@testset" => {
                let e = self.test_macro(&name, args, line)?;
                self.lower(&e)
            }
            "@assert" => {
                let msg = match args.get(1) {
                    Some(Expr::Str(s)) => s.clone(),
                    _ => format!("AssertionError: {}", crate::meta::code_of(self.it, &args[0])),
                };
                Ok(Node::Assert(Box::new(self.lower(&args[0])?), msg))
            }
            "@formula" | "@bf" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(ex) => match formula_expr(ex) {
                    Ok(f) => self.lower(&f),
                    Err(m) => err(line, m),
                },
                None => err(line, "@formula needs an expression `y ~ terms`"),
            },
            "@show" => {
                let mut out = Vec::new();
                for x in args {
                    out.push(Node::Show(crate::meta::code_of(self.it, x), Box::new(self.lower(x)?)));
                }
                Ok(if out.len() == 1 { out.pop().unwrap() } else { Node::Block(out) })
            }
            // slices are copies in Tuar; under `@views`, `f!(x[i:j])` writes the slice back
            "@views" => {
                let saved = std::mem::replace(&mut self.views, true);
                let r = self.lower_block(args);
                self.views = saved;
                r
            }
            // fixed-size arrays from an array expression: `@SVector [1, 2]`, `@SMatrix [1 2; 3 4]`,
            // `@SVector zeros(3)`, `@SVector [i^2 for i in 1:3]`
            "@SVector" | "@SMatrix" | "@SArray" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(x) => {
                    let x = self.lower(x)?;
                    Ok(self.call_builtin("#static", vec![x]))
                }
                None => err(line, format!("{name} needs an array expression")),
            },
            "@view" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(Expr::Node(h, r)) if h == "ref" => self.lower_ref(r),
                _ => err(line, "@view needs an indexing expression `x[...]`"),
            },
            // `GC.@preserve x y expr`: Tuar's objects do not move
            "@preserve" => match args.iter().rfind(|e| !matches!(e, Expr::Line(_))) {
                Some(e) => self.lower(e),
                None => err(line, "@preserve needs an expression"),
            },
            "@pure" | "@boundscheck" | "@inbounds" | "@simd" | "@inline" | "@noinline" | "@fastmath" | "@interpret" | "@propagate_inbounds" | "@nospecialize" | "@static" => {
                // performance annotations are not needed in Tuar (the compiler decides)
                self.lower_block(args)
            }
            // `Base.@assume_effects :foldable f(x) = ...`: a promise to Julia's optimiser
            "@assume_effects" => match args.iter().rfind(|e| !matches!(e, Expr::Line(_))) {
                Some(e) => self.lower(e),
                None => err(line, "@assume_effects needs an expression"),
            },
            // `Threads.@spawn expr` / `@async expr`: Tuar runs one thread, so the task runs now and
            // `fetch`/`wait` return at once (`_DoneTask`, base.tuar)
            "@spawn" | "@async" => match args.iter().rfind(|e| !matches!(e, Expr::Line(_))) {
                Some(e) => {
                    let v = self.lower(e)?;
                    let f = self.it.global_id("_DoneTask");
                    Ok(Node::Call { f: Box::new(Node::Global(f)), args: vec![Arg { node: v, splat: false }], kw: vec![], cache: CallCache::default() })
                }
                None => err(line, format!("{name} needs an expression")),
            },
            // `big"123..."` (a `BigInt`; with a point or an exponent, a `BigFloat`), and the
            // integer literals too large for `Int64`/`UInt64` (`Core.@int128_str` ...)
            "@big_str" | "Core.@big_str" | "Core.@int128_str" | "Core.@uint128_str" => match args.iter().find(|e| !matches!(e, Expr::Line(_) | Expr::Nothing)) {
                Some(Expr::Str(s)) => match crate::ints::literal(name.trim_start_matches("Core."), &s.replace('_', "")) {
                    Some(v) => Ok(Node::Const(v)),
                    None => err(line, format!("invalid {} literal \"{s}\"", if name.contains("128") { "128-bit integer" } else { "BigInt or BigFloat" })),
                },
                _ => err(line, "invalid big literal"),
            },
            "@v_str" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(Expr::Str(s)) => {
                    let f = self.it.global_id("VersionNumber");
                    let arg = Arg { node: Node::Const(Value::str(s)), splat: false };
                    Ok(Node::Call { f: Box::new(Node::Global(f)), args: vec![arg], kw: vec![], cache: CallCache::default() })
                }
                _ => err(line, "invalid version literal"),
            },
            // `r"..."flags` and `s"..."` (regex.rs)
            "@r_str" | "@s_str" => {
                let xs: Vec<&Expr> = args.iter().filter(|e| !matches!(e, Expr::Line(_))).collect();
                let (ty, mut cargs) = if name == "@r_str" { ("Regex", Vec::new()) } else { ("SubstitutionString", Vec::new()) };
                match (&xs[..], name.as_str()) {
                    ([Expr::Str(p)], _) => cargs.push(Value::str(p)),
                    ([Expr::Str(p), Expr::Str(f)], "@r_str") => {
                        cargs.push(Value::str(p));
                        cargs.push(Value::str(f));
                    }
                    _ => return err(line, format!("invalid {} literal", if name == "@r_str" { "regex" } else { "substitution string" })),
                }
                let f = self.it.global_id(ty);
                let args = cargs.into_iter().map(|v| Arg { node: Node::Const(v), splat: false }).collect();
                Ok(Node::Call { f: Box::new(Node::Global(f)), args, kw: vec![], cache: CallCache::default() })
            }
            "@__MODULE__" => {
                let m = self.it.modules[self.it.cur_module].name.clone();
                Ok(Node::Const(Value::Sym(m)))
            }
            "@__LINE__" => Ok(Node::Const(Value::Int(line as i64))),
            "@__FILE__" => Ok(Node::Const(Value::str(&self.it.file_sym()))),
            "@__DIR__" => {
                let f = self.it.file_sym();
                let dir = std::path::Path::new(&*f).parent().map(|p| p.display().to_string()).unwrap_or_default();
                Ok(Node::Const(Value::str(if dir.is_empty() { "." } else { &dir })))
            }
            "@__dot__" => {
                let e = dotify(&args[0]);
                self.lower(&e)
            }
            "Core.@doc" => self.lower(&args[1]),
            // one thread: the loop itself (`@threads :static for ...` too)
            "@threads" => match args.last() {
                Some(e) if e.is_head("for") => self.lower(e),
                _ => err(line, "@threads needs a `for` loop"),
            },
            // is `x` bound here? Reading an unbound variable raises, so: try to
            "@isdefined" => match args.iter().find(|e| !matches!(e, Expr::Line(_))) {
                Some(Expr::Sym(s)) => {
                    let read = self.read_var(s)?;
                    let body = Node::Block(vec![read, Node::Const(Value::Bool(true))]);
                    Ok(Node::Try { body: Box::new(body), var: None, catch: Some(Box::new(Node::Const(Value::Bool(false)))), finally: None })
                }
                _ => err(line, "@isdefined needs a variable name"),
            },
            "@info" | "@warn" | "@error" | "@debug" => self.lower_log(&name[1..], args),
            "@printf" => {
                let (fargs, _) = self.lower_args(args)?;
                let fid = self.it.builtin_fid("@printf");
                Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: fargs, kw: vec![], cache: CallCache::default() })
            }
            // a command: `git log $branch`
            "@cmd" | "Core.@cmd" => match args.last() {
                Some(Expr::Str(s)) => self.lower_cmd(s, line),
                _ => err(line, "invalid command literal"),
            },
            "@jl_str" => {
                // jl"code": Julia code, run by Julia (crates/tuar-interop)
                let (fargs, _) = self.lower_args(&args[args.len().saturating_sub(1)..])?;
                let fid = self.it.builtin_fid("julia_eval");
                Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: fargs, kw: vec![], cache: CallCache::default() })
            }
            "@sprintf" => {
                let (fargs, _) = self.lower_args(args)?;
                let fid = self.it.builtin_fid("@sprintf");
                Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: fargs, kw: vec![], cache: CallCache::default() })
            }
            _ => err(line, format!("unknown macro `{name}`: not defined, and not one Tuar provides")),
        }
    }
}

/// `name => value` among keyword arguments, as in `f(; name => value)`.
fn is_kw_pair(e: &Expr) -> bool {
    matches!(e, Expr::Node(h, a) if h == "call" && a.len() == 3 && a[0].as_sym() == Some("=>"))
}

/// Remove BenchmarkTools-style `$x` interpolation.
fn strip_interp(e: &Expr) -> Expr {
    match e {
        Expr::Node(h, a) if h == "$" && a.len() == 1 => strip_interp(&a[0]),
        Expr::Node(h, a) => Expr::Node(h.clone(), a.iter().map(strip_interp).collect()),
        other => other.clone(),
    }
}

// --------------------------------------------------------------------------------- signatures

pub struct ParamSpec {
    pub name: Option<String>,
    pub ty: Option<Expr>,
    pub default: Option<Expr>,
    pub vararg: bool,
    /// A destructured parameter `(a, b)` (then `name` is a hidden variable).
    pub pattern: Option<Expr>,
}

pub struct Signature {
    pub name: String,
    /// qualifying module (e.g. `Base` in `Base.show`, `M` in `M.f`)
    pub qual: Option<Expr>,
    pub params: Vec<ParamSpec>,
    pub kwparams: Vec<(Sym, Option<Expr>)>,
    /// declared types of keyword parameters (`mode::M = nothing`): where `M` comes from
    pub kwtypes: Vec<(String, Expr)>,
    pub where_vars: Vec<(String, Option<Expr>)>,
    /// declared return type
    pub ret: Option<Expr>,
    /// type parameters of the name (`P{T}(x) where T`)
    pub curly: Vec<Expr>,
}

pub fn parse_param(p: &Expr, line: u32) -> LResult<ParamSpec> {
    match p {
        Expr::Sym(s) => Ok(ParamSpec { name: Some(s.clone()), ty: None, default: None, vararg: false, pattern: None }),
        Expr::Node(h, a) if h == "macrocall" && crate::interp::macro_is(&a[0], "@nospecialize") => match a[1..].iter().find(|x| !matches!(x, Expr::Line(_))) {
            Some(x) => parse_param(x, line),
            None => err(line, "invalid @nospecialize"),
        },
        Expr::Node(h, _) if h == "tuple" => {
            thread_local! { static N: Cell<u32> = const { Cell::new(0) }; }
            let n = N.with(|n| n.replace(n.get() + 1));
            Ok(ParamSpec { name: Some(format!("#arg{n}")), ty: None, default: None, vararg: false, pattern: Some(p.clone()) })
        }
        Expr::Node(h, a) if h == "::" => {
            if a.len() == 1 {
                return Ok(ParamSpec { name: None, ty: Some(a[0].clone()), default: None, vararg: false, pattern: None });
            }
            let mut inner = parse_param(&a[0], line)?;
            inner.ty = Some(a[1].clone());
            Ok(inner)
        }
        Expr::Node(h, a) if h == "kw" || h == "=" => {
            let mut inner = parse_param(&a[0], line)?;
            inner.default = Some(a[1].clone());
            Ok(inner)
        }
        Expr::Node(h, a) if h == "..." => {
            let mut inner = parse_param(&a[0], line)?;
            inner.vararg = true;
            Ok(inner)
        }
        _ => err(line, format!("invalid function parameter `{}`", tuar_syntax::sexpr::sexpr(p))),
    }
}

fn parse_kwparam(k: &Expr, line: u32) -> LResult<(Sym, Option<Expr>)> {
    match k {
        Expr::Sym(s) => Ok((Rc::from(s.as_str()), None)),
        Expr::Node(h, a) if h == "kw" || h == "=" => {
            let name = match &a[0] {
                Expr::Sym(s) => s.clone(),
                Expr::Node(h2, b) if h2 == "::" => b[0].as_sym().unwrap_or("?").to_string(),
                _ => return err(line, "invalid keyword parameter"),
            };
            Ok((Rc::from(name.as_str()), Some(a[1].clone())))
        }
        Expr::Node(h, a) if h == "::" => Ok((Rc::from(a[0].as_sym().unwrap_or("?")), None)),
        // `kwargs...`: marked by the name's `...` suffix (`lower_lambda` gives it its own slot)
        Expr::Node(h, a) if h == "..." => match a[0].as_sym() {
            Some(s) => Ok((Rc::from(format!("{s}...").as_str()), None)),
            None => err(line, "invalid keyword parameter"),
        },
        _ => err(line, "invalid keyword parameter"),
    }
}

pub fn parse_signature(sig: &Expr, line: u32) -> LResult<Signature> {
    let mut where_vars = Vec::new();
    let mut ret = None;
    let mut s = sig;
    // strip `where` clauses and return-type annotations
    loop {
        match s {
            Expr::Node(h, a) if h == "where" => {
                for v in &a[1..] {
                    match v {
                        Expr::Sym(n) => where_vars.push((n.clone(), None)),
                        Expr::Node(h2, b) if h2 == "<:" => where_vars.push((b[0].as_sym().unwrap_or("?").to_string(), Some(b[1].clone()))),
                        // `T >: Missing`: a lower bound (not checked)
                        Expr::Node(h2, b) if h2 == ">:" => where_vars.push((b[0].as_sym().unwrap_or("?").to_string(), None)),
                        _ => {}
                    }
                }
                s = &a[0];
            }
            Expr::Node(h, a) if h == "::" && a.len() == 2 && (a[0].is_head("call") || a[0].is_head("where")) => {
                ret = Some(a[1].clone());
                s = &a[0]
            }
            _ => break,
        }
    }
    let a = match s {
        Expr::Node(h, a) if h == "call" => a,
        _ => return err(line, "invalid function signature"),
    };
    let qual = match &a[0] {
        Expr::Node(h, x) if h == "." => x.first().cloned(),
        _ => None,
    };
    let name = match &a[0] {
        Expr::Sym(n) => n.clone(),
        Expr::Node(h, x) if h == "." => match x.get(1) {
            Some(Expr::Node(ih, n)) if ih == "inert" => n[0].as_sym().unwrap_or("?").to_string(),
            _ => return err(line, "invalid qualified function name"),
        },
        Expr::Node(h, x) if h == "curly" => x[0].as_sym().unwrap_or("?").to_string(),
        // `(f::T)(x) = ...`, a method for calling objects of type T
        Expr::Node(h, _) if h == "::" => "#functor".to_string(),
        _ => return err(line, "invalid function name"),
    };
    // `Tables.istable(::Type{MyTable}) = true`: the name Tuar has for the module's function
    let name = match qual.as_ref().and_then(|q| q.as_sym()).and_then(|m| qualified_name(m, &name)) {
        Some(n) => n.to_string(),
        None => name,
    };
    let qual = if name == "#functor" { Some(Expr::sym("Base")) } else { qual };
    let mut params = Vec::new();
    if name == "#functor" {
        params.push(parse_param(&a[0], line)?);
    }
    let mut kwparams = Vec::new();
    let mut kwtypes = Vec::new();
    for p in &a[1..] {
        if p.is_head("parameters") {
            for k in p.args() {
                kwparams.push(parse_kwparam(k, line)?);
                let typed = if k.is_head("kw") || k.is_head("=") { &k.args()[0] } else { k };
                if let Expr::Node(h, b) = typed {
                    if h == "::" && b.len() == 2 {
                        if let Some(n) = b[0].as_sym() {
                            kwtypes.push((n.to_string(), b[1].clone()));
                        }
                    }
                }
            }
            continue;
        }
        params.push(parse_param(p, line)?);
    }
    let curly = match &a[0] {
        Expr::Node(h, x) if h == "curly" => x[1..].to_vec(),
        _ => Vec::new(),
    };
    Ok(Signature { name, qual, params, kwparams, kwtypes, where_vars, ret, curly })
}

// ------------------------------------------------------------------------------------- helpers

/// `getproperty(x, :f)` (or `getfield`) as the `x.f` it means, for assignment targets.
fn member_call(e: &Expr) -> Option<Expr> {
    let Expr::Node(h, a) = e else { return None };
    if h != "call" || a.len() != 3 || !matches!(a[0].as_sym(), Some("getproperty" | "getfield" | "Base.getproperty" | "Base.getfield")) {
        return None;
    }
    if !(a[2].is_head("quote") || a[2].is_head("inert")) || a[2].args().len() != 1 {
        return None;
    }
    let f = a[2].args()[0].as_sym()?;
    Some(Expr::node(".", vec![a[1].clone(), Expr::node("inert", vec![Expr::Sym(f.to_string())])]))
}

fn scan_assigned(e: &Expr, out: &mut Vec<String>, globals: &mut HashSet<Sym>) {
    let Expr::Node(h, a) = e else { return };
    match h.as_str() {
        "=" | "+=" | "-=" | "*=" | "/=" | "^=" | "÷=" | "%=" | "|=" | "&=" | "//=" | "<<=" | ">>=" => {
            collect_lhs(&a[0], out);
            // a short-form local function `f(x) = body`: its body's assignments are its own
            let short_fn = h == "=" && {
                let lhs = if a[0].is_head("::") { &a[0].args()[0] } else { &a[0] };
                lhs.is_head("call") || lhs.is_head("where")
            };
            if !short_fn {
                scan_assigned(&a[1], out, globals);
            }
        }
        "->" | "function" | "quote" | "inert" | "macro" => {}
        "do" => scan_assigned(&a[0], out, globals),
        "global" => {
            for x in a {
                match x {
                    Expr::Sym(s) => {
                        globals.insert(Rc::from(s.as_str()));
                    }
                    // `global x = v`, `global x += v`, `global x, y = v`
                    Expr::Node(h2, b) if h2.ends_with('=') && b.len() == 2 => {
                        let mut names = Vec::new();
                        collect_lhs(&b[0], &mut names);
                        globals.extend(names.iter().map(|s| Rc::from(s.as_str())));
                        scan_assigned(&b[1], out, globals);
                    }
                    _ => {}
                }
            }
        }
        "for" => {
            // loop variables are scoped to the loop
            scan_assigned(&a[1], out, globals);
            let specs: Vec<&Expr> = if a[0].is_head("block") { a[0].stmts().collect() } else { vec![&a[0]] };
            for s in specs {
                if let Some(it) = s.args().get(1) {
                    scan_assigned(it, out, globals);
                }
            }
        }
        "let" => scan_assigned(&a[1], out, globals),
        // `(mean = mean(x), n = 3)`: field names, not variables
        "tuple" if !a.is_empty() && a.iter().all(|x| x.is_head("=") && x.args().len() == 2) => {
            a.iter().for_each(|x| scan_assigned(&x.args()[1], out, globals));
        }
        "comprehension" | "generator" => {}
        "try" => {
            scan_assigned(&a[0], out, globals);
            if let Some(Expr::Sym(v)) = a.get(1) {
                out.push(v.clone());
            }
            for x in &a[2..] {
                scan_assigned(x, out, globals);
            }
        }
        _ => {
            for x in a {
                scan_assigned(x, out, globals);
            }
        }
    }
}

/// The variables a function body declares `local` (outside nested functions).
fn scan_locals(e: &Expr, out: &mut Vec<String>) {
    let Expr::Node(h, a) = e else { return };
    match h.as_str() {
        "local" => {
            for x in a {
                match x {
                    Expr::Node(h2, b) if h2.ends_with('=') && b.len() == 2 => collect_lhs(&b[0], out),
                    x => collect_lhs(x, out),
                }
            }
        }
        "->" | "function" | "quote" | "inert" | "macro" => {}
        "=" if a[0].is_head("call") || a[0].is_head("where") => {}
        _ => a.iter().for_each(|x| scan_locals(x, out)),
    }
}

/// A closure's optional positional parameters, `(a, b = 1) -> body` (Julia gives it one method
/// per arity): the optional ones become a vararg tail, unpacked with their defaults at the top
/// of the body as the closure's own locals. Defaults may use the parameters before them.
fn optional_params(name: &str, params: Vec<ParamSpec>, body: Expr, line: u32) -> LResult<(Vec<ParamSpec>, Expr)> {
    let Some(k) = params.iter().position(|p| p.default.is_some() && !p.vararg) else { return Ok((params, body)) };
    if params[k..].iter().any(|p| p.default.is_none() || p.pattern.is_some() || p.name.is_none()) {
        return err(line, format!("{name}: optional arguments must come last, and be named"));
    }
    let n = params.len() - k;
    let rest = Expr::Sym("#optional".to_string());
    let len = Expr::call("length", vec![rest.clone()]);
    let msg = format!("MethodError: {} takes {} to {} arguments", if name.starts_with('#') { "this function" } else { name }, k, k + n);
    let mut stmts = vec![Expr::node("||", vec![Expr::call("<=", vec![len.clone(), Expr::Int(n as i64)]), Expr::call("error", vec![Expr::Str(msg)])])];
    for (j, p) in params[k..].iter().enumerate() {
        let given = Expr::call("<=", vec![Expr::Int(j as i64 + 1), len.clone()]);
        let mut v = Expr::node("if", vec![given, Expr::node("ref", vec![rest.clone(), Expr::Int(j as i64 + 1)]), p.default.clone().unwrap()]);
        if let Some(t) = &p.ty {
            v = Expr::node("::", vec![v, t.clone()]);
        }
        stmts.push(Expr::node("local", vec![Expr::node("=", vec![Expr::Sym(p.name.clone().unwrap()), v])]));
    }
    stmts.push(body);
    let mut out: Vec<ParamSpec> = params.into_iter().take(k).collect();
    out.push(ParamSpec { name: Some("#optional".to_string()), ty: None, default: None, vararg: true, pattern: None });
    Ok((out, Expr::node("block", stmts)))
}

/// The variables assigned outside every `for`/`while`/`let` body (and outside nested
/// functions): in Julia, these are the function's own locals, visible to its closures.
fn scan_unscoped_assigned(e: &Expr, out: &mut Vec<String>) {
    let Expr::Node(h, a) = e else { return };
    match h.as_str() {
        "=" | "+=" | "-=" | "*=" | "/=" | "^=" | "÷=" | "%=" | "|=" | "&=" | "//=" | "<<=" | ">>=" => {
            collect_lhs(&a[0], out);
            let lhs = if a[0].is_head("::") { &a[0].args()[0] } else { &a[0] };
            if !(h == "=" && (lhs.is_head("call") || lhs.is_head("where"))) {
                scan_unscoped_assigned(&a[1], out);
            }
        }
        // (`try` bodies count as unscoped here: a closure inside one is not tracked)
        "for" | "while" | "let" | "->" | "function" | "quote" | "inert" | "macro" | "comprehension" | "generator" | "global" => {}
        "do" => scan_unscoped_assigned(&a[0], out),
        _ => a.iter().for_each(|x| scan_unscoped_assigned(x, out)),
    }
}

pub(crate) fn collect_lhs(lhs: &Expr, out: &mut Vec<String>) {
    match lhs {
        Expr::Sym(s) => {
            if !out.contains(s) {
                out.push(s.clone())
            }
        }
        Expr::Node(h, a) if h == "tuple" || h == "parameters" => {
            for x in a {
                collect_lhs(x, out);
            }
        }
        Expr::Node(h, a) if h == "::" || h == "..." => collect_lhs(&a[0], out),
        Expr::Node(h, a) if h == "call" || h == "where" => {
            // local function definition
            if let Ok(sig) = parse_signature(lhs, 0) {
                if !out.contains(&sig.name) {
                    out.push(sig.name);
                }
            }
            let _ = a;
        }
        _ => {}
    }
}

/// The signature and body of a local function definition statement (`f(x) = ...`, `function f(x) ... end`).
fn local_fn_parts(e: &Expr) -> Option<(&Expr, &Expr)> {
    match e {
        Expr::Node(h, a) if (h == "=" || h == "function") && a.len() == 2 && (a[0].is_head("call") || a[0].is_head("where")) => {
            Some((&a[0], &a[1]))
        }
        _ => None,
    }
}

/// The local functions of a block that must form a group (`Lowerer::lower_fn_group`): those from the
/// first one whose body names a local function defined after it in the block. None if no local function
/// refers forward, or if a name is defined twice (a group member is one closure).
fn local_fn_group(a: &[Expr]) -> Option<Vec<(usize, String)>> {
    let defs: Vec<(usize, String, &Expr)> = a
        .iter()
        .enumerate()
        .filter_map(|(i, x)| {
            let (lhs, rhs) = local_fn_parts(x)?;
            Some((i, parse_signature(lhs, 0).ok()?.name.to_string(), rhs))
        })
        .collect();
    if defs.len() < 2 {
        return None;
    }
    let first = defs.iter().enumerate().position(|(k, (_, _, body))| defs[k + 1..].iter().any(|(_, n, _)| mentions_sym(body, n)))?;
    let names: Vec<&String> = defs.iter().map(|(_, n, _)| n).collect();
    if (1..names.len()).any(|k| names[..k].contains(&names[k])) {
        return None;
    }
    Some(defs[first..].iter().map(|(i, n, _)| (*i, n.clone())).collect())
}

fn mentions_sym(e: &Expr, name: &str) -> bool {
    match e {
        Expr::Sym(s) => s == name,
        Expr::Node(_, a) => a.iter().any(|x| mentions_sym(x, name)),
        _ => false,
    }
}

/// `x ^ -n` with a literal negative integer: Julia's `literal_pow` makes it `float(x)^-n` for an integer
/// `x` (`2^-1 == 0.5`), where a computed negative power of an integer is a DomainError. The exponent
/// becomes the float `-n.0`: integers then give the float power, and floats are unchanged, since an
/// integral float exponent takes the integer-power path in T0 (`jmath::pow`) and in compiled code.
fn lit_neg_pow(op: &str, e: &Expr) -> Option<Value> {
    match e {
        Expr::Int(n) if op == "^" && *n < 0 && *n > -(1 << 53) => Some(Value::Float(*n as f64)),
        _ => None,
    }
}

/// The variable at the root of a place expression (`c` in `c.v[i]`), for messages.
fn place_root_name(e: &Expr) -> &str {
    match e {
        Expr::Sym(s) => s,
        Expr::Node(h, a) if (h == "." || h == "ref") && !a.is_empty() => place_root_name(&a[0]),
        _ => match view_of(e) {
            Some(a) if !a.is_empty() => place_root_name(&a[0]),
            _ => "?",
        },
    }
}

/// The in-out parameters a `!` function's body shows (`Lambda::inout_own`, `inout_rebound`,
/// `inout_deps`), for its `np` positional parameters (slots `0..np`).
fn inout_params(body: &Node, np: u32) -> (u64, u64, Vec<InoutDep>) {
    fn bit(s: u32, np: u32) -> u64 {
        if s < np && s < 64 { 1 << s } else { 0 }
    }
    fn pat(p: &Pattern, np: u32, out: &mut u64) {
        match p {
            Pattern::Slot(s) => *out |= bit(*s, np),
            Pattern::Tuple(ps) => ps.iter().for_each(|p| pat(p, np, out)),
        }
    }
    fn callee(f: &Node) -> DepCallee {
        match f {
            Node::Global(g) => DepCallee::Global(*g),
            Node::Const(Value::Func(fid)) => DepCallee::Func(*fid),
            _ => DepCallee::Unknown,
        }
    }
    fn places(ps: &[InoutPlace], f: &Node, np: u32, own: &mut u64, deps: &mut Vec<InoutDep>) {
        for p in ps {
            if let LValue::Local(s) = p.lv {
                if bit(s, np) == 0 {
                    continue;
                }
                if p.pos == 0 {
                    *own |= bit(s, np);
                } else {
                    deps.push(InoutDep { param: s, callee: callee(f), pos: p.pos });
                }
            }
        }
    }
    fn walk(n: &Node, np: u32, own: &mut u64, reb: &mut u64, deps: &mut Vec<InoutDep>) {
        let local = |lv: &LValue| if let LValue::Local(s) = lv { bit(*s, np) } else { 0 };
        match n {
            Node::SetLocal(s, _) | Node::ForRange { slot: s, .. } => *reb |= bit(*s, np),
            Node::ForIter { pat: p, .. } => pat(p, np, reb),
            Node::Comprehension { specs, .. } => specs.iter().for_each(|(p, _)| pat(p, np, reb)),
            Node::Destructure { targets, .. } => targets.iter().for_each(|t| *reb |= local(t)),
            Node::Try { var: Some(v), .. } => *reb |= local(v),
            Node::SetIndex { target, .. } | Node::BroadcastAssign { target, .. } => *own |= local(target),
            Node::SetField { target: Some(t), .. } => *own |= local(t),
            Node::SetPath { root, op, .. } => {
                if let PathRoot::Var(lv) = root {
                    *own |= local(lv);
                }
                if let PathOp::Call { f, places: ps, .. } = &**op {
                    places(ps, f, np, own, deps);
                }
            }
            Node::CallInout { f, places: ps, .. } => places(ps, f, np, own, deps),
            // C may write into an array it gets a pointer to
            Node::CCall(c) => {
                for (p, t) in c.places.iter().zip(&c.sig.args) {
                    if let (Some(lv), crate::ffi::CType::Ptr(Type::Param(crate::value::Gen::Ptr, _))) = (p, t) {
                        *own |= local(lv);
                    }
                }
            }
            _ => {}
        }
        n.for_each_child(&mut |c| walk(c, np, own, reb, deps));
    }
    let (mut own, mut reb, mut deps) = (0, 0, Vec::new());
    walk(body, np, &mut own, &mut reb, &mut deps);
    // the first parameter is in-out whatever the body does
    reb &= !1;
    own = (own & !reb) | 1;
    deps.retain(|d| bit(d.param, np) & reb == 0);
    (own, reb, deps)
}

/// Is `name` an in-out `f!` function (whose first argument is written back)? Not the operator `!`.
pub fn is_inout(name: &str) -> bool {
    name.len() > 1 && name.ends_with('!')
}

/// The indexing arguments of `@view x[i...]` and `view(x, i...)`: `x`, then the indices.
pub(crate) fn view_of(e: &Expr) -> Option<&[Expr]> {
    match e {
        Expr::Node(h, a) if h == "macrocall" && crate::interp::macro_is(&a[0], "@view") => a[1..].iter().find(|x| x.is_head("ref")).map(|x| x.args()),
        Expr::Node(h, a) if h == "call" && a.len() >= 3 && a[0].as_sym() == Some("view") => Some(&a[1..]),
        _ => None,
    }
}

/// Does `e` call anything but an operator (so that evaluating it twice might matter)?
fn has_call(e: &Expr) -> bool {
    match e {
        Expr::Node(h, a) if h == "call" => {
            !a[0].as_sym().is_some_and(|s| tuar_syntax::parser::op_prec(s).is_some()) || a[1..].iter().any(has_call)
        }
        Expr::Node(h, _) if h == "macrocall" || h == "do" || h == "block" || h.ends_with('=') => true,
        Expr::Node(_, a) => a.iter().any(has_call),
        _ => false,
    }
}

/// `n` after the statements `pre`, clearing the temporaries they set.
fn with_temps(mut pre: Vec<Node>, tmps: Vec<u32>, n: Node) -> Node {
    if pre.is_empty() {
        return n;
    }
    pre.push(n);
    Node::Release(tmps, Box::new(Node::Block(pre)))
}

fn contains_end(e: &Expr) -> bool {
    match e {
        Expr::Sym(s) => s == "end" || s == "begin",
        Expr::Node(h, _) if h == "ref" => false, // nested indexing has its own `end`
        Expr::Node(_, a) => a.iter().any(contains_end),
        _ => false,
    }
}

fn replace_end(e: &Expr, with: &Expr) -> Expr {
    match e {
        Expr::Sym(s) if s == "end" => with.clone(),
        Expr::Sym(s) if s == "begin" => Expr::Int(1),
        Expr::Node(h, _) if h == "ref" => e.clone(),
        Expr::Node(h, a) => Expr::Node(h.clone(), a.iter().map(|x| replace_end(x, with)).collect()),
        _ => e.clone(),
    }
}

/// `@.`: dot every call and operator.
fn dotify(e: &Expr) -> Expr {
    match e {
        Expr::Node(h, a) if h == "call" => {
            let f = &a[0];
            let args: Vec<Expr> = a[1..].iter().map(dotify).collect();
            match f.as_sym() {
                Some(op) if tuar_syntax::parser::op_prec(op).is_some() && !op.starts_with('.') => {
                    let mut v = vec![Expr::Sym(format!(".{op}"))];
                    v.extend(args);
                    Expr::node("call", v)
                }
                _ => Expr::node(".", vec![f.clone(), Expr::node("tuple", args)]),
            }
        }
        Expr::Node(h, a) if h == "=" => Expr::node(".=", vec![a[0].clone(), dotify(&a[1])]),
        Expr::Node(h, a) if h == "+=" || h == "-=" || h == "*=" || h == "/=" => {
            Expr::Node(format!(".{h}"), vec![a[0].clone(), dotify(&a[1])])
        }
        Expr::Node(h, a) if h == "ref" => Expr::node("ref", a.to_vec()),
        Expr::Node(h, a) => Expr::Node(h.clone(), a.iter().map(dotify).collect()),
        _ => e.clone(),
    }
}

/// An expression as Julia's `string(::Expr)` prints it, for the calls and operators that appear in
/// formula function terms (`log(age)`, `x ^ 2`, `(a + b) / 2`, `-x`).
fn julia_text(e: &Expr) -> String {
    fn prec(e: &Expr) -> Option<u8> {
        match e {
            Expr::Node(h, a) if h == "call" && a.len() == 3 => a[0].as_sym().and_then(tuar_syntax::parser::op_prec).map(|p| p as u8),
            _ => None,
        }
    }
    match e {
        Expr::Sym(s) => s.clone(),
        Expr::Int(i) => i.to_string(),
        Expr::Float(x) => tuar_syntax::fmt::fmt_float(*x),
        Expr::UInt(u, bits) => format!("0x{u:0w$x}", w = (*bits / 4) as usize),
        Expr::Bool(b) => b.to_string(),
        Expr::Str(s) => format!("{s:?}"),
        Expr::Node(h, a) if h == "call" && a.len() == 3 && prec(e).is_some() => {
            let p = prec(e).unwrap();
            let op = a[0].as_sym().unwrap();
            let right_assoc = op == "^";
            let side = |x: &Expr, right: bool| {
                let t = julia_text(x);
                match prec(x) {
                    Some(q) if q < p || (q == p && right != right_assoc) => format!("({t})"),
                    _ => t,
                }
            };
            format!("{} {op} {}", side(&a[1], false), side(&a[2], true))
        }
        Expr::Node(h, a) if h == "call" && a.len() == 2 && matches!(a[0].as_sym(), Some("-" | "+" | "!")) => {
            let t = julia_text(&a[1]);
            if prec(&a[1]).is_some() { format!("{}({t})", a[0].as_sym().unwrap()) } else { format!("{}{t}", a[0].as_sym().unwrap()) }
        }
        Expr::Node(h, a) if h == "call" => {
            format!("{}({})", julia_text(&a[0]), a[1..].iter().map(julia_text).collect::<Vec<_>>().join(", "))
        }
        Expr::Node(h, a) if h == "ref" => {
            format!("{}[{}]", julia_text(&a[0]), a[1..].iter().map(julia_text).collect::<Vec<_>>().join(", "))
        }
        _ => tuar_syntax::sexpr::sexpr(e),
    }
}

/// `@formula(y ~ a + b & c + 0)` -> `_formula(:y, (:a, (:b, :c), 0))`: symbols for columns, tuples for
/// interactions, integers for intercept terms; `a * b` -> `_star(a, b)`; any other call is a
/// function term, `log(x + 1)` -> `_fterm("log(x + 1)", (:x,), (x,) -> log(x + 1))` (StatsModels:
/// every symbol in an argument position is a column). `models.tuar` builds the formula.
fn formula_expr(e: &Expr) -> Result<Expr, String> {
    fn columns(e: &Expr, out: &mut Vec<String>) {
        match e {
            Expr::Sym(s) if !matches!(s.as_str(), "π" | "pi" | "ℯ" | "Inf" | "NaN" | "missing" | "nothing") => {
                if !out.contains(s) {
                    out.push(s.clone())
                }
            }
            Expr::Node(h, a) if h == "call" => a[1..].iter().for_each(|x| columns(x, out)),
            Expr::Node(h, a) if h == "inert" || h == "quote" => {
                let _ = a;
            }
            Expr::Node(_, a) => a.iter().for_each(|x| columns(x, out)),
            _ => {}
        }
    }
    fn term(e: &Expr) -> Result<Expr, String> {
        match e {
            Expr::Sym(s) => Ok(Expr::node("inert", vec![Expr::sym(s)])),
            Expr::Int(k) => Ok(Expr::Int(*k)),
            Expr::Node(h, x) if h == "call" && x.len() == 2 && x[0].as_sym() == Some("-") && matches!(x[1], Expr::Int(_)) => match &x[1] {
                Expr::Int(k) => Ok(Expr::Int(-*k)),
                _ => unreachable!(),
            },
            Expr::Node(h, x) if h == "call" && x[0].as_sym() == Some("&") => Ok(Expr::node("tuple", x[1..].iter().map(term).collect::<Result<_, _>>()?)),
            Expr::Node(h, x) if h == "call" && x[0].as_sym() == Some("*") => Ok(Expr::call("_star", x[1..].iter().map(term).collect::<Result<_, _>>()?)),
            // brms group-level terms: `(1 + x | g)` correlated, `(1 + x || g)` uncorrelated, and
            // `(terms | g1:g2)` (which Julia parses as `(terms | g1):g2`)
            Expr::Node(h, x) if h == "call" && x.len() == 3 && x[0].as_sym() == Some("|") => group_term(&x[1], &x[2], true),
            Expr::Node(h, x) if h == "||" && x.len() == 2 => group_term(&x[0], &x[1], false),
            Expr::Node(h, x) if h == "call" && x.len() == 3 && x[0].as_sym() == Some(":") && matches!(&x[1], Expr::Node(h2, y) if h2 == "call" && y.len() == 3 && y[0].as_sym() == Some("|")) => {
                let Expr::Node(_, y) = &x[1] else { unreachable!() };
                group_term(&y[1], &Expr::call(":", vec![y[2].clone(), x[2].clone()]), true)
            }
            Expr::Node(h, x) if h == "call" && x[0].as_sym() == Some("+") => {
                Err(format!("formula term `{}`: a sum is only allowed at the top level of a formula (use `({})` inside a function, e.g. `identity(...)`)", julia_text(e), julia_text(e)))
            }
            Expr::Node(h, _) if h == "call" => {
                let mut cols = Vec::new();
                columns(e, &mut cols);
                let params = Expr::node("tuple", cols.iter().map(|c| Expr::sym(c)).collect());
                let syms = Expr::node("tuple", cols.iter().map(|c| Expr::node("inert", vec![Expr::sym(c)])).collect());
                let lam = Expr::node("->", vec![params, e.clone()]);
                Ok(Expr::call("_fterm", vec![Expr::Str(julia_text(e)), syms, lam]))
            }
            _ => Err(format!("formula term `{}` is not supported (columns, `&`, `*`, 0/1/-1 and function calls are)", julia_text(e))),
        }
    }
    fn group_term(lhs: &Expr, g: &Expr, correlated: bool) -> Result<Expr, String> {
        let mut ts = Vec::new();
        terms(lhs, &mut ts)?;
        fn gsyms(g: &Expr, out: &mut Vec<Expr>) -> Result<(), String> {
            match g {
                Expr::Sym(s) => Ok(out.push(Expr::node("inert", vec![Expr::sym(s)]))),
                Expr::Node(h, x) if h == "call" && x.len() == 3 && x[0].as_sym() == Some(":") => {
                    gsyms(&x[1], out)?;
                    gsyms(&x[2], out)
                }
                _ => Err(format!("grouping factor `{}` is not supported (a column, or columns joined by `:`)", julia_text(g))),
            }
        }
        let mut gs = Vec::new();
        gsyms(g, &mut gs)?;
        Ok(Expr::call("_reterm", vec![Expr::node("tuple", ts), Expr::node("tuple", gs), Expr::Bool(correlated)]))
    }
    // `y | trials(n) + weights(w)`: brms addition terms on the response
    fn response(e: &Expr) -> Result<Expr, String> {
        match e {
            Expr::Node(h, x) if h == "call" && x.len() == 3 && x[0].as_sym() == Some("|") => {
                let mut adds = Vec::new();
                fn add(a: &Expr, out: &mut Vec<Expr>) -> Result<(), String> {
                    match a {
                        Expr::Node(h, x) if h == "call" && x[0].as_sym() == Some("+") => x[1..].iter().try_for_each(|t| add(t, out)),
                        Expr::Node(h, x) if h == "call" && matches!(x[0], Expr::Sym(_)) => {
                            let args = x[1..]
                                .iter()
                                .map(|v| match v {
                                    Expr::Sym(s) => Ok(Expr::node("inert", vec![Expr::sym(s)])),
                                    Expr::Int(_) | Expr::Float(_) | Expr::Str(_) => Ok(v.clone()),
                                    _ => Err(format!("addition term `{}`: arguments must be columns or numbers", julia_text(a))),
                                })
                                .collect::<Result<Vec<_>, _>>()?;
                            out.push(Expr::call("_addition", vec![Expr::Str(x[0].as_sym().unwrap().to_string()), Expr::node("tuple", args)]));
                            Ok(())
                        }
                        _ => Err(format!("addition term `{}` is not supported (e.g. `trials(n)`, `weights(w)`)", julia_text(a))),
                    }
                }
                add(&x[2], &mut adds)?;
                Ok(Expr::call("_resp", vec![term(&x[1])?, Expr::node("tuple", adds)]))
            }
            _ => term(e),
        }
    }
    fn terms(e: &Expr, out: &mut Vec<Expr>) -> Result<(), String> {
        match e {
            Expr::Node(h, x) if h == "call" && x[0].as_sym() == Some("+") => x[1..].iter().try_for_each(|t| terms(t, out)),
            _ => Ok(out.push(term(e)?)),
        }
    }
    match e {
        Expr::Node(h, x) if h == "call" && x.len() == 3 && x[0].as_sym() == Some("~") => {
            let mut rhs = Vec::new();
            terms(&x[2], &mut rhs)?;
            Ok(Expr::call("_formula", vec![response(&x[1])?, Expr::node("tuple", rhs)]))
        }
        _ => Err("@formula needs an expression `y ~ terms`".into()),
    }
}
