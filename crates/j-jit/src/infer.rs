//! Type inference for one specialisation (a method plus concrete argument kinds).
//!
//! Flow-insensitive over the lowered `Node` tree: every slot has one kind for the whole body,
//! the join of everything assigned to it. Anything outside the supported subset, or a slot or
//! expression whose kind is not unique, makes the whole specialisation stay in T0 ("bail").
//! Calls to user functions create callee specialisations; recursion is solved by the fixpoint
//! in `lib.rs` (callees still being inferred contribute their current return-kind guess).
use crate::{Jit, SpecState};
use j_vm::builtins::MATH1;
use j_vm::interp::Interp;
use j_vm::lower::{BinOp, LValue, Lambda, Node, Pattern};
use j_vm::tier::Kind;
use j_vm::value::{Type, Value};

/// Lattice: `Bottom` (no value yet / never returns) below the concrete kinds. Conflicts bail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    Bottom,
    K(Kind),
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
    IsEven,
    IsOdd,
}

pub enum Target {
    User { fid: u32, m: u32 },
    Intr(Intr),
}

/// Function or type a callee node refers to, if it is a compile-time constant.
fn callee_value(it: &Interp, f: &Node) -> Option<Value> {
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
pub fn resolve(it: &Interp, f: &Node, args: &[Kind]) -> IResult<Target> {
    let Some(fv) = callee_value(it, f) else { return bail("call of a non-constant function") };
    let fid = match fv {
        Value::Func(fid) => fid,
        Value::Type(t) => {
            return match (&*t, args) {
                (Type::Float64, [Kind::Int | Kind::Float]) => Ok(Target::Intr(Intr::ToFloat)),
                _ => bail(format!("constructor call {}", it.types.type_name(&t))),
            };
        }
        _ => unreachable!(),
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
        ("length" | "lastindex", [k]) if k.is_array() => Intr::Length,
        ("size" | "lastindex", [k, Kind::Int]) if k.is_array() => Intr::Size,
        ("float", [k]) if scalar(*k) => Intr::ToFloat,
        ("iseven", [Kind::Int]) => Intr::IsEven,
        ("isodd", [Kind::Int]) => Intr::IsOdd,
        (_, [k]) if scalar(*k) => match MATH1.iter().position(|m| m.0 == name) {
            Some(i) => Intr::Math1(i),
            None => return bail(format!("builtin {name}")),
        },
        _ => return bail(format!("builtin {name}")),
    };
    Ok(Target::Intr(intr))
}

pub fn intr_kind(i: Intr, args: &[Kind]) -> Kind {
    match i {
        Intr::Math1(_) | Intr::Sqrt | Intr::ToFloat => Kind::Float,
        Intr::Abs => args[0],
        Intr::Length | Intr::Size => Kind::Int,
        Intr::IsEven | Intr::IsOdd => Kind::Bool,
    }
}

/// Result kind of a built-in binary operator on unboxed operands.
pub fn bin_kind(op: BinOp, a: Kind, b: Kind) -> Option<Kind> {
    use BinOp::*;
    use Kind::*;
    let cmp = matches!(op, Lt | Le | Gt | Ge | Eq | Ne | Egal | NotEgal);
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

/// Kind of a `TypeAssert` target, if it is a kind.
fn type_kind(t: &Type) -> Option<Kind> {
    Some(match t {
        Type::Int64 => Kind::Int,
        Type::Float64 => Kind::Float,
        Type::Bool => Kind::Bool,
        Type::Nothing => Kind::Nothing,
        _ => return None,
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

/// Array parameters written in place by `x[i] = v` (syntactic).
pub fn mutated_params(lam: &Lambda) -> Vec<bool> {
    fn walk(n: &Node, out: &mut Vec<bool>) {
        if let Node::SetIndex { target: LValue::Local(s), .. } = n {
            if (*s as usize) < out.len() {
                out[*s as usize] = true;
            }
        }
        n.for_each_child(&mut |c| walk(c, out));
    }
    let mut out = vec![false; lam.nparams];
    walk(&lam.body, &mut out);
    out
}

pub struct Infer<'a> {
    pub it: &'a Interp,
    pub jit: &'a mut Jit,
    pub lam: &'a Lambda,
    pub slots: Vec<Ty>,
    pub ret: Ty,
    pub mutated: Vec<bool>,
    loops: u32,
}

impl<'a> Infer<'a> {
    fn set_slot(&mut self, s: u32, t: Ty) -> IResult<()> {
        let s = s as usize;
        match join(self.slots[s], t) {
            Some(j) => {
                self.slots[s] = j;
                Ok(())
            }
            None => bail(format!("variable `{}` changes type", self.lam.slot_names[s])),
        }
    }

    fn kinds(&mut self, args: &[&Node]) -> IResult<Option<Vec<Kind>>> {
        let mut ks = Vec::with_capacity(args.len());
        let mut bottom = false;
        for a in args {
            match self.ty(a, true)? {
                Ty::K(k) => ks.push(k),
                Ty::Bottom => bottom = true,
            }
        }
        Ok(if bottom { None } else { Some(ks) })
    }

    fn cond(&mut self, c: &Node) -> IResult<()> {
        match self.ty(c, true)? {
            Ty::Bottom | Ty::K(Kind::Bool) => Ok(()),
            Ty::K(k) => bail(format!("non-boolean ({}) condition", k.name())),
        }
    }

    pub fn ty(&mut self, n: &Node, want: bool) -> IResult<Ty> {
        use Node::*;
        Ok(match n {
            Const(v) => match v {
                Value::Int(_) => Ty::K(Kind::Int),
                Value::Float(_) => Ty::K(Kind::Float),
                Value::Bool(_) => Ty::K(Kind::Bool),
                Value::Nothing => Ty::K(Kind::Nothing),
                _ => return bail("constant of unsupported type"),
            },
            Local(s) => self.slots[*s as usize],
            SetLocal(s, v) => {
                let t = self.ty(v, true)?;
                if let Ty::K(k) = t {
                    if k.is_array() && !self.lam.slot_names[*s as usize].starts_with('#') {
                        return bail("array variable assignment");
                    }
                }
                self.set_slot(*s, t)?;
                t
            }
            Global(g) => {
                let g = *g as usize;
                match (&self.it.globals[g], self.it.global_const[g]) {
                    (Value::Int(_), true) => Ty::K(Kind::Int),
                    (Value::Float(_), true) => Ty::K(Kind::Float),
                    (Value::Bool(_), true) => Ty::K(Kind::Bool),
                    _ => return bail(format!("global `{}`", self.it.global_names[g])),
                }
            }
            Line(_) => Ty::K(Kind::Nothing),
            Block(ns) => {
                let mut t = Ty::K(Kind::Nothing);
                for (i, x) in ns.iter().enumerate() {
                    t = self.ty(x, want && i + 1 == ns.len())?;
                }
                t
            }
            If(c, a, b) => {
                self.cond(c)?;
                let ta = self.ty(a, want)?;
                let tb = self.ty(b, want)?;
                match join(ta, tb) {
                    Some(t) => t,
                    None if !want => Ty::K(Kind::Nothing),
                    None => return bail("branches of different types"),
                }
            }
            And(a, b) | Or(a, b) => {
                self.cond(a)?;
                self.cond(b)?;
                Ty::K(Kind::Bool)
            }
            Not(a) => {
                self.cond(a)?;
                Ty::K(Kind::Bool)
            }
            While(c, body) => {
                self.cond(c)?;
                self.loops += 1;
                self.ty(body, false)?;
                self.loops -= 1;
                Ty::K(Kind::Nothing)
            }
            ForRange { slot, start, step, stop, body } => {
                let mut ends = vec![&**start, &**stop];
                if let Some(s) = step {
                    ends.push(s);
                }
                for e in ends {
                    match self.ty(e, true)? {
                        Ty::K(Kind::Int) | Ty::Bottom => {}
                        _ => return bail("non-integer range"),
                    }
                }
                self.set_slot(*slot, Ty::K(Kind::Int))?;
                self.loops += 1;
                self.ty(body, false)?;
                self.loops -= 1;
                Ty::K(Kind::Nothing)
            }
            ForIter { pat, iter, body } => {
                let Pattern::Slot(slot) = pat else { return bail("destructuring loop") };
                let elt = if let Some(x) = eachindex_arg(self.it, iter) {
                    match self.ty(x, true)? {
                        Ty::K(k) if k.is_array() => Ty::K(Kind::Int),
                        Ty::Bottom => Ty::Bottom,
                        _ => return bail("eachindex of a non-array"),
                    }
                } else {
                    if let Local(s) = **iter {
                        if self.mutated.get(s as usize) == Some(&true) {
                            return bail("loop over an array that is modified in the loop");
                        }
                    }
                    match self.ty(iter, true)? {
                        Ty::K(Kind::VecF) => Ty::K(Kind::Float),
                        Ty::K(Kind::VecI) => Ty::K(Kind::Int),
                        Ty::Bottom => Ty::Bottom,
                        _ => return bail("loop over an unsupported iterator"),
                    }
                };
                self.set_slot(*slot, elt)?;
                self.loops += 1;
                self.ty(body, false)?;
                self.loops -= 1;
                Ty::K(Kind::Nothing)
            }
            Return(v) => {
                let t = self.ty(v, true)?;
                match join(self.ret, t) {
                    Some(j) => self.ret = j,
                    None => return bail("returns values of different types"),
                }
                Ty::Bottom
            }
            Break | Continue => {
                if self.loops == 0 {
                    return bail("break/continue outside a loop");
                }
                Ty::Bottom
            }
            Bin(op, _, a, b) => {
                let ta = self.ty(a, true)?;
                let tb = self.ty(b, true)?;
                match (ta, tb) {
                    (Ty::K(x), Ty::K(y)) => match bin_kind(*op, x, y) {
                        Some(k) => Ty::K(k),
                        None => return bail(format!("operator {} on {} and {}", op.name(), x.name(), y.name())),
                    },
                    _ => Ty::Bottom,
                }
            }
            Neg(_, a) => match self.ty(a, true)? {
                Ty::K(k @ (Kind::Int | Kind::Float)) => Ty::K(k),
                Ty::Bottom => Ty::Bottom,
                Ty::K(k) => return bail(format!("negation of {}", k.name())),
            },
            Call { f, args, kw, .. } => {
                if !kw.is_empty() || args.iter().any(|a| a.splat) {
                    return bail("keyword or splatted arguments");
                }
                let nodes: Vec<&Node> = args.iter().map(|a| &a.node).collect();
                let Some(ks) = self.kinds(&nodes)? else { return Ok(Ty::Bottom) };
                match resolve(self.it, f, &ks)? {
                    Target::Intr(i) => Ty::K(intr_kind(i, &ks)),
                    Target::User { fid, m } => {
                        let sid = self.jit.spec(self.it, fid, m, ks)?;
                        let sp = &self.jit.specs[sid];
                        if let SpecState::Failed(why) = &sp.state {
                            return bail(format!("callee {}: {why}", sp.name));
                        }
                        if sp.mutated.iter().any(|m| *m) {
                            return bail(format!("callee {} modifies an array argument", sp.name));
                        }
                        if matches!(sp.ret, Ty::K(k) if k.is_array()) {
                            return bail(format!("callee {} returns an array", sp.name));
                        }
                        sp.ret
                    }
                }
            }
            Index(base, idx) => {
                let tb = self.ty(base, true)?;
                let mut ki = Vec::new();
                for x in idx {
                    match self.ty(x, true)? {
                        Ty::K(Kind::Int) => ki.push(Kind::Int),
                        Ty::Bottom => {}
                        _ => return bail("non-integer index"),
                    }
                }
                match (tb, idx.len()) {
                    (Ty::K(Kind::VecF), 1) | (Ty::K(Kind::MatF), 1 | 2) => Ty::K(Kind::Float),
                    (Ty::K(Kind::VecI), 1) => Ty::K(Kind::Int),
                    (Ty::Bottom, _) => Ty::Bottom,
                    _ => return bail("unsupported indexing"),
                }
            }
            SetIndex { target, idx, val, broadcast } => {
                let LValue::Local(s) = target else { return bail("indexed assignment to a global") };
                if *broadcast || (*s as usize) >= self.lam.nparams {
                    return bail("indexed assignment to a local array");
                }
                let tv = self.ty(val, true)?;
                for x in idx {
                    match self.ty(x, true)? {
                        Ty::K(Kind::Int) | Ty::Bottom => {}
                        _ => return bail("non-integer index"),
                    }
                }
                let ok = match (self.slots[*s as usize], idx.len(), tv) {
                    (_, _, Ty::Bottom) => true,
                    (Ty::K(Kind::VecF), 1, Ty::K(Kind::Float | Kind::Int)) => true,
                    (Ty::K(Kind::MatF), 1 | 2, Ty::K(Kind::Float | Kind::Int)) => true,
                    (Ty::K(Kind::VecI), 1, Ty::K(Kind::Int)) => true,
                    _ => false,
                };
                if !ok {
                    return bail("unsupported indexed assignment");
                }
                tv
            }
            TypeAssert(v, t) => {
                let tv = self.ty(v, true)?;
                match (tv, type_kind(t)) {
                    (Ty::Bottom, _) => Ty::Bottom,
                    (Ty::K(k), Some(k2)) if k == k2 => tv,
                    _ => return bail("type conversion"),
                }
            }
            other => return bail(format!("unsupported construct {}", node_name(other))),
        })
    }
}

/// Infer slot kinds and the return kind of a lambda for the given parameter kinds.
pub fn infer(it: &Interp, jit: &mut Jit, lam: &Lambda, params: &[Kind]) -> IResult<(Vec<Ty>, Ty)> {
    if !lam.kwparams.is_empty() || !lam.capture_slots.is_empty() || lam.vararg {
        return bail("keyword parameters, varargs or captures");
    }
    if matches!(lam.body, Node::NewStruct(..)) {
        return bail("struct constructor");
    }
    let mutated = mutated_params(lam);
    if lam.inout && params.first().is_some_and(|k| !k.is_array()) {
        // `f!(x)` hands its final `x` back; only supported when `x` is an array updated in place
        return bail("in-out function with a scalar first argument");
    }
    let mut inf = Infer { it, jit, lam, slots: vec![Ty::Bottom; lam.nslots.max(params.len())], ret: Ty::Bottom, mutated, loops: 0 };
    for (i, k) in params.iter().enumerate() {
        inf.slots[i] = Ty::K(*k);
    }
    for _ in 0..16 {
        let before = inf.slots.clone();
        inf.ret = Ty::Bottom;
        let t = inf.ty(&lam.body, true)?;
        inf.ret = join(inf.ret, t).ok_or_else(|| Bail("returns values of different types".into()))?;
        if inf.slots == before {
            let (slots, ret) = (inf.slots, inf.ret);
            check_defined(lam, &slots)?;
            return Ok((slots, ret));
        }
    }
    bail("type inference did not converge")
}

/// Every read of a local must be preceded by an assignment on all paths (T0 raises
/// `UndefVarError` otherwise; compiled code does not track definedness).
fn check_defined(lam: &Lambda, slots: &[Ty]) -> IResult<()> {
    // `None`: unreachable (after return/break/continue)
    type St = Option<Vec<bool>>;
    fn meet(a: St, b: St) -> St {
        match (a, b) {
            (None, x) | (x, None) => x,
            (Some(a), Some(b)) => Some(a.iter().zip(&b).map(|(x, y)| *x && *y).collect()),
        }
    }
    fn walk(n: &Node, st: &mut St, names: &[j_vm::value::Sym]) -> IResult<()> {
        use Node::*;
        match n {
            Local(s) => {
                if let Some(d) = st {
                    if !d[*s as usize] {
                        return bail(format!("`{}` may be used before it is assigned", names[*s as usize]));
                    }
                }
            }
            SetLocal(s, v) => {
                walk(v, st, names)?;
                if let Some(d) = st {
                    d[*s as usize] = true;
                }
            }
            If(c, a, b) => {
                walk(c, st, names)?;
                let mut sa = st.clone();
                walk(a, &mut sa, names)?;
                let mut sb = st.clone();
                walk(b, &mut sb, names)?;
                *st = meet(sa, sb);
            }
            And(a, b) | Or(a, b) => {
                walk(a, st, names)?;
                let mut sb = st.clone();
                walk(b, &mut sb, names)?;
            }
            While(c, body) => {
                walk(c, st, names)?;
                let mut sb = st.clone();
                walk(body, &mut sb, names)?;
            }
            ForRange { slot, start, step, stop, body } => {
                walk(start, st, names)?;
                if let Some(s) = step {
                    walk(s, st, names)?;
                }
                walk(stop, st, names)?;
                let mut sb = st.clone();
                if let Some(d) = &mut sb {
                    d[*slot as usize] = true;
                }
                walk(body, &mut sb, names)?;
            }
            ForIter { pat, iter, body } => {
                walk(iter, st, names)?;
                let mut sb = st.clone();
                if let (Some(d), Pattern::Slot(s)) = (&mut sb, pat) {
                    d[*s as usize] = true;
                }
                walk(body, &mut sb, names)?;
            }
            Return(v) => {
                walk(v, st, names)?;
                *st = None;
            }
            Break | Continue => *st = None,
            SetIndex { idx, val, .. } => {
                walk(val, st, names)?;
                for x in idx {
                    walk(x, st, names)?;
                }
            }
            _ => {
                let mut r = Ok(());
                n.for_each_child(&mut |c| {
                    if r.is_ok() {
                        r = walk(c, st, names);
                    }
                });
                r?;
            }
        }
        Ok(())
    }
    let mut d = vec![false; slots.len()];
    for x in d.iter_mut().take(lam.nparams) {
        *x = true;
    }
    walk(&lam.body, &mut Some(d), &lam.slot_names)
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
        MakeClosure { .. } => "closure",
        StrCat(_) => "string interpolation",
        Broadcast { .. } | BroadcastAssign { .. } => "broadcast",
        Destructure { .. } => "destructuring",
        TypeAssert(..) => "type assertion",
        Try { .. } => "try",
        Time(_) | Elapsed(_) => "timing macro",
        Assert(..) => "@assert",
        Show(..) => "@show",
        NewStruct(..) => "struct constructor",
        TypeVal(_) => "type",
    }
}
