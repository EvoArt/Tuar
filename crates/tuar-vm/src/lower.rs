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
    /// `f!(x, ...)`: `x` is in-out (PLAN.md decision 4).
    CallInout { f: Box<Node>, args: Vec<Arg>, kw: Vec<(Sym, Node)>, target: LValue },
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
    MakeClosure { lam: Rc<Lambda>, captures: Vec<Node> },
    StrCat(Vec<Node>),
    /// `f.(args...)` / `a .+ b`
    Broadcast { f: Box<Node>, op: Option<BinOp>, args: Vec<Node>, kw: Vec<(Sym, Node)> },
    BroadcastAssign { target: LValue, val: Box<Node> },
    Destructure { targets: Vec<LValue>, val: Box<Node> },
    TypeAssert(Box<Node>, Type),
    Try { body: Box<Node>, var: Option<LValue>, catch: Box<Node>, finally: Option<Box<Node>> },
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
    pub inout: bool,
    pub slot_names: Vec<Sym>,
    pub line: u32,
    /// The file it was defined in (empty in the standard library).
    pub file: Sym,
}

pub const KNOWN_MODULES: &[&str] = &[
    "Base", "Core", "Statistics", "LinearAlgebra", "Random", "Printf", "Main", "BenchmarkTools", "InteractiveUtils", "Distributions", "StatsFuns", "SpecialFunctions",
    "LogExpFunctions", "StatsBase", "CSV", "DataFrames", "GLM", "StatsModels", "StatsAPI", "PracticalBayesianRegression", "JuliaCall", "Threads",
];

/// Module-qualified names that are not the plain name in Tuar's flat namespace (`CSV.read` is not
/// Base's `read`).
pub fn qualified_name(module: &str, name: &str) -> Option<&'static str> {
    Some(match (module, name) {
        ("CSV", "read") => "_CSV_read",
        ("CSV", "write") => "_CSV_write",
        ("CSV", "File") => "_CSV_File",
        _ => return None,
    })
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
}

impl FnScope {
    fn new(toplevel: bool) -> Self {
        FnScope { slot_names: Vec::new(), scopes: vec![HashMap::new()], captures: Vec::new(), globals: HashSet::new(), toplevel }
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
}

type LResult<T> = Result<T, TuarError>;

fn err<T>(line: u32, msg: impl Into<String>) -> LResult<T> {
    Err(TuarError::new(msg, line))
}

impl<'a> Lowerer<'a> {
    pub fn new(it: &'a mut Interp) -> Self {
        Lowerer { it, fns: Vec::new(), line: 0 }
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
            slot_names: sc.slot_names,
            line,
            file: self.it.file_sym(),
        })
    }

    /// Lower a function body given its parameter list. Returns the lambda and, for closures, the
    /// list of captured names with how to read them in the enclosing function.
    pub fn lower_lambda(&mut self, name: &str, params: &[ParamSpec], kwparams: &[(Sym, Option<Expr>)], body: &Expr, line: u32) -> LResult<(Lambda, Vec<Node>)> {
        let toplevel_parent = self.fns.is_empty();
        let mut sc = FnScope::new(false);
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
        // pre-scan assignments → function-level locals
        let mut assigned = Vec::new();
        let mut globals = HashSet::new();
        scan_assigned(body, &mut assigned, &mut globals);
        sc.globals = globals;
        // reject assignment to captured variables (closures capture by value)
        for a in &assigned {
            if sc.lookup(a).is_some() || sc.globals.contains(a.as_str()) {
                continue;
            }
            if !toplevel_parent && self.resolve_outer(a).is_some() {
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
        let body = if res.is_ok() { self.lower(body) } else { Err(res.unwrap_err()) };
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
            inout: name.ends_with('!') && !params.is_empty(),
            slot_names: sc.slot_names,
            line,
            file: self.it.file_sym(),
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

    /// Node reading variable `name` in the current function, adding captures as needed.
    fn read_var(&mut self, name: &str) -> LResult<Node> {
        let depth = self.fns.len();
        if depth == 0 {
            return Ok(Node::Global(self.it.global_ref(name)));
        }
        if let Some(s) = self.fns[depth - 1].lookup(name) {
            return Ok(Node::Local(s));
        }
        if self.fns[depth - 1].globals.contains(name) || self.fns[depth - 1].toplevel {
            return Ok(Node::Global(self.it.global_ref(name)));
        }
        // search enclosing functions
        let mut found = None;
        for i in (0..depth - 1).rev() {
            if self.fns[i].lookup(name).is_some() {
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
    /// no local here or in an enclosing function is the global `x`, as if declared `global`. A
    /// captured `x` is the closure's own copy, so writing to it is an error, as for `x = v`.
    fn index_target(&mut self, name: &str) -> LResult<LValue> {
        let line = self.line;
        if self.fns.is_empty() {
            return Ok(LValue::Global(self.it.global_ref(name)));
        }
        let f = self.cur();
        if f.globals.contains(name) {
            return Ok(LValue::Global(self.it.global_ref(name)));
        }
        if let Some(s) = f.scopes.iter().rev().find_map(|sc| sc.get(name).copied()) {
            return Ok(LValue::Local(s));
        }
        if f.toplevel {
            return Ok(LValue::Global(self.it.global_ref(name)));
        }
        if f.captures.iter().any(|(n, _)| &**n == name) || self.resolve_outer(name).is_some() {
            return err(
                line,
                format!("cannot assign into `{name}[...]` inside a closure: Tuar closures capture variables by value, so this would change only the closure's copy (return the new array instead)"),
            );
        }
        Ok(LValue::Global(self.it.global_ref(name)))
    }

    /// [`Self::index_target`] for an in-out call or a field write, whose message for a captured
    /// variable is a plain assignment's.
    fn write_target(&mut self, name: &str) -> LResult<LValue> {
        let captured = self.fns.last().is_some_and(|f| f.captures.iter().any(|(n, _)| &**n == name));
        if captured { self.lvalue(name) } else { self.index_target(name) }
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
                self.read_var(s)
            }
            Expr::Node(h, a) => self.lower_node(h, a, e),
        }
    }

    fn lower_block(&mut self, a: &[Expr]) -> LResult<Node> {
        let mut out = Vec::with_capacity(a.len());
        for x in a {
            out.push(self.lower(x)?);
        }
        if out.len() == 1 {
            return Ok(out.pop().unwrap());
        }
        Ok(Node::Block(out))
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

    fn lower_kw(&mut self, k: &Expr, kw: &mut Vec<(Sym, Node)>) -> LResult<()> {
        match k {
            Expr::Node(h, p) if h == "kw" || h == "=" => {
                let name = p[0].as_sym().ok_or_else(|| TuarError::new("invalid keyword argument", self.line))?;
                kw.push((Rc::from(name), self.lower(&p[1])?));
            }
            Expr::Sym(s) => kw.push((Rc::from(s.as_str()), self.read_var(s)?)),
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
                let rhs = Expr::call(op, vec![a[0].clone(), a[1].clone()]);
                self.lower_assign(&a[0], &rhs)
            }
            ".+=" | ".-=" | ".*=" | "./=" | ".^=" => {
                let op = format!(".{}", &h[1..h.len() - 1]);
                let rhs = Expr::call(&op, vec![a[0].clone(), a[1].clone()]);
                self.lower_dot_assign(&a[0], &rhs)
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
                let mut node = self.lower(&parts.pop().unwrap())?;
                while let Some(p) = parts.pop() {
                    node = Node::And(Box::new(self.lower(&p)?), Box::new(node));
                }
                Ok(node)
            }
            "while" => {
                let c = self.lower_cond(&a[0])?;
                let b = self.lower(&a[1])?;
                Ok(Node::While(Box::new(c), Box::new(b)))
            }
            "for" => self.lower_for(&a[0], &a[1]),
            "let" => {
                self.cur().scopes.push(HashMap::new());
                let r = (|| -> LResult<Node> {
                    let mut out = Vec::new();
                    let binds: Vec<&Expr> = if a[0].is_head("block") { a[0].stmts().collect() } else { vec![&a[0]] };
                    for b in binds {
                        match b {
                            Expr::Node(h, p) if h == "=" => {
                                let v = self.lower(&p[1])?;
                                let name = p[0].as_sym().ok_or_else(|| TuarError::new("invalid let binding", line))?;
                                let s = self.cur().declare(name);
                                out.push(Node::SetLocal(s, Box::new(v)));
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
                self.cur().scopes.pop();
                r
            }
            "return" => Ok(Node::Return(Box::new(if a.is_empty() { Node::Const(Value::Nothing) } else { self.lower(&a[0])? }))),
            "break" => Ok(Node::Break),
            "continue" => Ok(Node::Continue),
            "tuple" => {
                if let Some(Expr::Node(ph, p)) = a.first() {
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
            "comprehension" => self.lower_generator(&a[0]),
            "generator" | "flatten" => self.lower_generator(whole),
            "typed_comprehension" => {
                let t = self.lower(&a[0])?;
                let c = self.lower_generator(&a[1])?;
                let fid = self.it.builtin_fid("#typed_array");
                Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: vec![Arg { node: t, splat: false }, Arg { node: c, splat: false }], kw: vec![], cache: CallCache::default() })
            }
            "typed_hcat" | "typed_vcat" => {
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
                let t = self.it.resolve_type(&a[1], &[], line)?;
                Ok(Node::TypeAssert(Box::new(v), t))
            }
            "local" => {
                let x = &a[0];
                match x {
                    Expr::Sym(s) => {
                        let slot = self.cur().declare_fn_level(s);
                        Ok(Node::SetLocal(slot, Box::new(Node::Const(Value::Nothing))))
                    }
                    _ => self.lower(x),
                }
            }
            "global" | "const" => {
                let x = &a[0];
                match x {
                    Expr::Sym(_) => Ok(Node::Const(Value::Nothing)),
                    _ => self.lower(x),
                }
            }
            "macrocall" => self.lower_macro(a),
            "try" => {
                let body = self.lower(&a[0])?;
                let var = match &a[1] {
                    Expr::Sym(s) => Some(self.lvalue(s)?),
                    _ => None,
                };
                let catch = match &a[2] {
                    Expr::Bool(false) => Node::Const(Value::Nothing),
                    c => self.lower(c)?,
                };
                let finally = match a.get(3) {
                    Some(f) => Some(Box::new(self.lower(f)?)),
                    None => None,
                };
                Ok(Node::Try { body: Box::new(body), var, catch: Box::new(catch), finally })
            }
            "inert" => match &a[0] {
                Expr::Sym(s) => Ok(Node::Const(Value::Sym(Rc::from(s.as_str())))),
                _ => err(line, "unsupported quoted expression"),
            },
            "curly" => {
                let t = self.it.resolve_type(whole, &[], line)?;
                Ok(Node::TypeVal(t))
            }
            "using" | "import" => Ok(Node::Const(Value::Nothing)),
            "struct" | "abstract" | "module" => err(line, format!("`{h}` definitions are only allowed at top level")),
            "quote" => err(line, "quoting / metaprogramming is not supported in Tuar (yet)"),
            "..." => err(line, "splatting `...` is only allowed in calls and tuples"),
            _ => err(line, format!("unsupported syntax `{h}`")),
        }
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
        if let Expr::Sym(name) = f {
            let is_local = self.fns.last().is_some_and(|sc| sc.lookup(name).is_some());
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
                        return Ok(Node::Bin(op, fid, Box::new(self.lower(&args[0])?), Box::new(self.lower(&args[1])?)));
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
            // in-out call: `f!(x, ...)` with `x` a variable
            if name.ends_with('!') {
                if let Some(Expr::Sym(target)) = args.iter().find(|x| !x.is_head("parameters")) {
                    if !(self.fns.last().is_some_and(|sc| sc.captures.iter().any(|(n, _)| &**n == target.as_str()))) {
                        let target = target.clone();
                        let fnode = self.read_var(name)?;
                        let (largs, kw) = self.lower_args(args)?;
                        let lv = self.write_target(&target)?;
                        return Ok(Node::CallInout { f: Box::new(fnode), args: largs, kw, target: lv });
                    }
                }
            }
        }
        let fnode = self.lower_callee(f)?;
        let (largs, kw) = self.lower_args(args)?;
        Ok(Node::Call { f: Box::new(fnode), args: largs, kw, cache: CallCache::default() })
    }

    fn lower_callee(&mut self, f: &Expr) -> LResult<Node> {
        // `Base.sum(x)` / `Statistics.mean(x)`: the standard library's names are plain;
        // `M.f(x)`: module M's `f`
        if f.is_head(".") {
            if let Some(n) = self.module_member(f) {
                return Ok(n);
            }
            if let (Some(Expr::Sym(m)), Some(Expr::Node(ih, n))) = (f.args().first(), f.args().get(1)) {
                if ih == "inert" && KNOWN_MODULES.contains(&m.as_str()) {
                    if let Some(name) = n[0].as_sym() {
                        return Ok(Node::Global(self.it.global_id(qualified_name(m, name).unwrap_or(name))));
                    }
                }
            }
        }
        if f.is_head("curly") {
            let t = self.it.resolve_type(f, &[], self.line)?;
            return Ok(Node::TypeVal(t));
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
        if KNOWN_MODULES.contains(&r) || self.fns.last().is_some_and(|sc| sc.lookup(r).is_some()) {
            return None;
        }
        let m = self.it.module_of_expr(obj)?;
        let key = self.it.member_key(m, name);
        Some(Node::Global(self.it.global_id(&key)))
    }

    fn lower_broadcast_op(&mut self, base: &str, args: &[Expr]) -> LResult<Node> {
        let largs = args.iter().map(|x| self.lower(x)).collect::<LResult<Vec<_>>>()?;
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
                if let Expr::Sym(m) = &a[0] {
                    if KNOWN_MODULES.contains(&m.as_str()) && self.fns.last().is_none_or(|sc| sc.lookup(m).is_none()) {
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
                let v = self.lower(rhs)?;
                let lv = self.lvalue(name)?;
                Ok(self.set(lv, v))
            }
            Expr::Node(h, a) if h == "::" => {
                let v = self.lower(rhs)?;
                let t = self.it.resolve_type(&a[1], &[], line)?;
                let name = a[0].as_sym().ok_or_else(|| TuarError::new("invalid typed assignment", line))?;
                let lv = self.lvalue(name)?;
                Ok(self.set(lv, Node::TypeAssert(Box::new(v), t)))
            }
            Expr::Node(h, a) if h == "tuple" => {
                let v = self.lower(rhs)?;
                let mut targets = Vec::new();
                for x in a {
                    let n = x.as_sym().ok_or_else(|| TuarError::new("only variables can be destructured into", line))?;
                    targets.push(self.lvalue(n)?);
                }
                Ok(Node::Destructure { targets, val: Box::new(v) })
            }
            Expr::Node(h, a) if h == "ref" => {
                let target = match &a[0] {
                    Expr::Sym(s) => self.index_target(s)?,
                    _ => return err(line, "indexed assignment needs a variable on the left (Tuar arrays are values: `x[i] = v` rebinds `x`)"),
                };
                let base = Self::read_lv(target);
                let idx = self.lower_indices(&a[1..], &base)?;
                let v = self.lower(rhs)?;
                Ok(Node::SetIndex { target, idx, val: Box::new(v), broadcast: false })
            }
            Expr::Node(h, a) if h == "." => {
                let field = match &a[1] {
                    Expr::Node(ih, n) if ih == "inert" => n[0].as_sym().unwrap_or("?").to_string(),
                    _ => return err(line, "invalid field assignment"),
                };
                let obj = self.lower(&a[0])?;
                let v = self.lower(rhs)?;
                let target = match &a[0] {
                    Expr::Sym(name) => Some(self.write_target(name)?),
                    _ => None,
                };
                Ok(Node::SetField { obj: Box::new(obj), field: Rc::from(field.as_str()), val: Box::new(v), target })
            }
            Expr::Node(h, _) if h == "call" || h == "where" => {
                // local function definition (closure) inside a function body
                let sig = parse_signature(lhs, line)?;
                let name = sig.name.clone();
                let (lam, caps) = self.lower_lambda(&name, &sig.params, &sig.kwparams, rhs, line)?;
                let lv = self.lvalue(&name)?;
                let node = Node::MakeClosure { lam: Rc::new(lam), captures: caps };
                Ok(self.set(lv, node))
            }
            _ => err(line, "invalid assignment target"),
        }
    }

    fn lower_dot_assign(&mut self, lhs: &Expr, rhs: &Expr) -> LResult<Node> {
        let line = self.line;
        match lhs {
            Expr::Sym(name) => {
                let v = self.lower(rhs)?;
                let lv = self.index_target(name)?;
                Ok(Node::BroadcastAssign { target: lv, val: Box::new(v) })
            }
            Expr::Node(h, a) if h == "ref" => {
                let target = match &a[0] {
                    Expr::Sym(s) => self.index_target(s)?,
                    _ => return err(line, "`.=` into an index needs a variable"),
                };
                let base = Self::read_lv(target);
                let idx = self.lower_indices(&a[1..], &base)?;
                let v = self.lower(rhs)?;
                Ok(Node::SetIndex { target, idx, val: Box::new(v), broadcast: true })
            }
            _ => err(line, "invalid `.=` target"),
        }
    }

    fn lower_ref(&mut self, a: &[Expr]) -> LResult<Node> {
        let line = self.line;
        // typed array literal: Float64[1, 2]
        if let Expr::Sym(s) = &a[0] {
            if let Some(Value::Type(_)) = self.it.global_value_in(s) {
                if self.fns.last().is_none_or(|sc| sc.lookup(s).is_none()) {
                    let t = self.read_var(s)?;
                    let elts = a[1..].iter().map(|x| self.lower(x)).collect::<LResult<Vec<_>>>()?;
                    return Ok(Node::TypedVect(Box::new(t), elts));
                }
            }
        }
        let uses_end = a[1..].iter().any(contains_end);
        if uses_end && !matches!(a[0], Expr::Sym(_)) {
            // evaluate the base once into a temporary
            let tmp = self.cur().new_slot("#ref");
            let base = self.lower(&a[0])?;
            let idx = self.lower_indices(&a[1..], &Node::Local(tmp))?;
            return Ok(Node::Block(vec![Node::SetLocal(tmp, Box::new(base)), Node::Index(Box::new(Node::Local(tmp)), idx)]));
        }
        let base = self.lower(&a[0])?;
        let base_reader = match &base {
            Node::Local(s) => Node::Local(*s),
            Node::Global(g) => Node::Global(*g),
            _ => Node::Const(Value::Nothing),
        };
        let _ = line;
        let idx = self.lower_indices(&a[1..], &base_reader)?;
        Ok(Node::Index(Box::new(base), idx))
    }

    /// Lower index expressions, replacing `end` with `lastindex(base, d)`.
    fn lower_indices(&mut self, idx: &[Expr], base: &Node) -> LResult<Vec<Node>> {
        let n = idx.len();
        let mut out = Vec::new();
        for (d, x) in idx.iter().enumerate() {
            if contains_end(x) {
                let last = if n == 1 {
                    Expr::call("lastindex", vec![Expr::sym("#base")])
                } else {
                    Expr::call("lastindex", vec![Expr::sym("#base"), Expr::Int(d as i64 + 1)])
                };
                let replaced = replace_end(x, &last);
                // lower with #base bound to the base node
                let node = self.with_base(base, |this| this.lower(&replaced))?;
                out.push(node);
            } else if x.as_sym() == Some(":") {
                out.push(Node::Const(Value::Sym(Rc::from(":"))));
            } else {
                out.push(self.lower(x)?);
            }
        }
        Ok(out)
    }

    fn with_base(&mut self, base: &Node, f: impl FnOnce(&mut Self) -> LResult<Node>) -> LResult<Node> {
        let slot = self.cur().new_slot("#base");
        self.cur().scopes.push(HashMap::new());
        self.cur().scopes.last_mut().unwrap().insert(Rc::from("#base"), slot);
        let r = f(self);
        self.cur().scopes.pop();
        let inner = r?;
        let read = match base {
            Node::Local(s) => Node::Local(*s),
            Node::Global(g) => Node::Global(*g),
            _ => return err(self.line, "`end` in this indexing position is not supported"),
        };
        Ok(Node::Block(vec![Node::SetLocal(slot, Box::new(read)), inner]))
    }

    fn lower_for(&mut self, spec: &Expr, body: &Expr) -> LResult<Node> {
        let specs: Vec<&Expr> = if spec.is_head("block") { spec.stmts().collect() } else { vec![spec] };
        self.cur().scopes.push(HashMap::new());
        let r = self.lower_for_specs(&specs, body);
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
        let iter_node = self.lower(iter)?;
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
                let it = self.lower(iter)?;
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
        for p in plist {
            if p.is_head("parameters") {
                for k in p.args() {
                    kws.push(parse_kwparam(k, line)?);
                }
                continue;
            }
            specs.push(parse_param(p, line)?);
        }
        let (lam, caps) = self.lower_lambda(name, &specs, &kws, body, line)?;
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
                e => (expr_text(e), e),
            };
            nodes.push(Node::Const(Value::str(&name)));
            nodes.push(self.lower(val)?);
        }
        let fid = self.it.builtin_fid("_log");
        let args = nodes.into_iter().map(|node| Arg { node, splat: false }).collect();
        Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args, kw: vec![], cache: CallCache::default() })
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
        match name.as_str() {
            // exported entry point of a library compiled ahead of time (`tuar build`, tuar-jit cgen.rs);
            // when the file just runs, it is the plain definition
            "@ccallable" => self.lower_block(args),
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
            "@assert" => {
                let msg = match args.get(1) {
                    Some(Expr::Str(s)) => s.clone(),
                    _ => format!("AssertionError: {}", tuar_syntax::sexpr::sexpr(&args[0])),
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
                    out.push(Node::Show(expr_text(x), Box::new(self.lower(x)?)));
                }
                Ok(if out.len() == 1 { out.pop().unwrap() } else { Node::Block(out) })
            }
            "@inbounds" | "@simd" | "@inline" | "@noinline" | "@fastmath" | "@views" | "@interpret" | "@propagate_inbounds" | "@nospecialize" | "@static" => {
                // performance annotations are not needed in Tuar (the compiler decides)
                self.lower_block(args)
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
                    Ok(Node::Try { body: Box::new(body), var: None, catch: Box::new(Node::Const(Value::Bool(false))), finally: None })
                }
                _ => err(line, "@isdefined needs a variable name"),
            },
            "@info" | "@warn" | "@error" | "@debug" => self.lower_log(&name[1..], args),
            "@printf" => {
                let (fargs, _) = self.lower_args(args)?;
                let fid = self.it.builtin_fid("@printf");
                Ok(Node::Call { f: Box::new(Node::Const(Value::Func(fid))), args: fargs, kw: vec![], cache: CallCache::default() })
            }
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
            _ => err(line, format!("unknown macro `{name}` (Tuar has no user macros yet)")),
        }
    }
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
}

pub struct Signature {
    pub name: String,
    /// qualifying module (e.g. `Base` in `Base.show`, `M` in `M.f`)
    pub qual: Option<Expr>,
    pub params: Vec<ParamSpec>,
    pub kwparams: Vec<(Sym, Option<Expr>)>,
    pub where_vars: Vec<(String, Option<Expr>)>,
}

pub fn parse_param(p: &Expr, line: u32) -> LResult<ParamSpec> {
    match p {
        Expr::Sym(s) => Ok(ParamSpec { name: Some(s.clone()), ty: None, default: None, vararg: false }),
        Expr::Node(h, a) if h == "::" => {
            if a.len() == 1 {
                return Ok(ParamSpec { name: None, ty: Some(a[0].clone()), default: None, vararg: false });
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
    let mut s = sig;
    // strip `where` clauses and return-type annotations
    loop {
        match s {
            Expr::Node(h, a) if h == "where" => {
                for v in &a[1..] {
                    match v {
                        Expr::Sym(n) => where_vars.push((n.clone(), None)),
                        Expr::Node(h2, b) if h2 == "<:" => where_vars.push((b[0].as_sym().unwrap_or("?").to_string(), Some(b[1].clone()))),
                        _ => {}
                    }
                }
                s = &a[0];
            }
            Expr::Node(h, a) if h == "::" && a.len() == 2 && a[0].is_head("call") => s = &a[0],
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
        _ => return err(line, "invalid function name"),
    };
    let mut params = Vec::new();
    let mut kwparams = Vec::new();
    for p in &a[1..] {
        if p.is_head("parameters") {
            for k in p.args() {
                kwparams.push(parse_kwparam(k, line)?);
            }
            continue;
        }
        params.push(parse_param(p, line)?);
    }
    Ok(Signature { name, qual, params, kwparams, where_vars })
}

// ------------------------------------------------------------------------------------- helpers

fn scan_assigned(e: &Expr, out: &mut Vec<String>, globals: &mut HashSet<Sym>) {
    let Expr::Node(h, a) = e else { return };
    match h.as_str() {
        "=" | "+=" | "-=" | "*=" | "/=" | "^=" | "÷=" | "%=" | "|=" | "&=" => {
            collect_lhs(&a[0], out);
            scan_assigned(&a[1], out, globals);
        }
        "->" | "function" => {}
        "do" => scan_assigned(&a[0], out, globals),
        "global" => {
            for x in a {
                match x {
                    Expr::Sym(s) => {
                        globals.insert(Rc::from(s.as_str()));
                    }
                    Expr::Node(h2, b) if h2 == "=" => {
                        if let Some(s) = b[0].as_sym() {
                            globals.insert(Rc::from(s));
                        }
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

fn collect_lhs(lhs: &Expr, out: &mut Vec<String>) {
    match lhs {
        Expr::Sym(s) => {
            if !out.contains(s) {
                out.push(s.clone())
            }
        }
        Expr::Node(h, a) if h == "tuple" => {
            for x in a {
                collect_lhs(x, out);
            }
        }
        Expr::Node(h, a) if h == "::" => collect_lhs(&a[0], out),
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

fn contains_end(e: &Expr) -> bool {
    match e {
        Expr::Sym(s) => s == "end",
        Expr::Node(h, _) if h == "ref" => false, // nested indexing has its own `end`
        Expr::Node(_, a) => a.iter().any(contains_end),
        _ => false,
    }
}

fn replace_end(e: &Expr, with: &Expr) -> Expr {
    match e {
        Expr::Sym(s) if s == "end" => with.clone(),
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

fn expr_text(e: &Expr) -> String {
    // reconstruct a readable source form for @show (approximation)
    match e {
        Expr::Sym(s) => s.clone(),
        Expr::Int(i) => i.to_string(),
        Expr::Node(h, a) if h == "call" && a.len() == 3 && a[0].as_sym().is_some_and(|s| tuar_syntax::parser::op_prec(s).is_some()) => {
            format!("{} {} {}", expr_text(&a[1]), a[0].as_sym().unwrap(), expr_text(&a[2]))
        }
        Expr::Node(h, a) if h == "call" => {
            format!("{}({})", expr_text(&a[0]), a[1..].iter().map(expr_text).collect::<Vec<_>>().join(", "))
        }
        Expr::Node(h, a) if h == "ref" => {
            format!("{}[{}]", expr_text(&a[0]), a[1..].iter().map(expr_text).collect::<Vec<_>>().join(", "))
        }
        _ => tuar_syntax::sexpr::sexpr(e),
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
