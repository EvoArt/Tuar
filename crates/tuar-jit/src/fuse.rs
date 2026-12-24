//! Compiled, fused broadcasts and whole-array reductions, on the typed SSA of one specialisation
//! (after inference, before `rc.rs`, so ownership and unwinding of the new loops come for free).
//!
//! Elementwise array operations (`Bcast` of an operator or of a scalar function, and array `+`,
//! `-`, scaling) form trees: an operation whose result is used only by other elementwise
//! operations (or `sum`) in the same block is computed inside its consumer's loop instead of
//! into an array of its own. Each tree that remains (its root) becomes one native loop writing one
//! new array; `sum(tree)`, `sum(f, x)` and `dot(a, b)` become loops with no array at all (`sum`
//! of more than 1024 floats writes the elements once and calls the runtime's pairwise sum, so
//! results stay bit-identical to the interpreter's).
//!
//! The loop needs every array in the tree to have the same shape. When that is not known (two
//! or more different arrays), a check picks the loop or, on mismatch, the original operations
//! (the runtime's broadcast, which handles length-1 dimensions and raises Julia's errors).
//!
//! Also: elements of an array made by `fill(x, dims)` are `x` (value semantics: that SSA value
//! never changes), so such arrays are read as the scalar; `length(t)` of a fused temporary `t`
//! is computed from its operands' lengths, so derivative code that only needs the shape of an
//! intermediate does not keep it alive; and arrays from `fill` that end up used only for their
//! length are not allocated.
use crate::infer::{self, Intr, Target, Ty};
use crate::ir::*;
use tuar_vm::interp::Interp;
use tuar_vm::lower::BinOp;
use tuar_vm::tier::Kind;
use tuar_vm::value::{Sym, Type, Value};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// Is fusion enabled (`TUAR_FUSE=0` turns it off, for comparisons)?
pub fn enabled() -> bool {
    thread_local! {
        static ON: bool = std::env::var("TUAR_FUSE").map_or(true, |v| v != "0");
    }
    ON.with(|x| *x)
}

/// Element kind of an array kind.
fn elt_of(k: Kind) -> Option<Kind> {
    match k {
        Kind::VecF | Kind::MatF => Some(Kind::Float),
        Kind::VecI | Kind::MatI => Some(Kind::Int),
        Kind::VecB => Some(Kind::Bool),
        _ => None,
    }
}

/// 1 for vectors, 2 for matrices, 0 otherwise.
fn rank(k: Kind) -> u8 {
    match k {
        Kind::VecF | Kind::VecI | Kind::VecB => 1,
        Kind::MatF | Kind::MatI => 2,
        _ => 0,
    }
}

/// What a fused node computes per element.
#[derive(Clone)]
enum El {
    Bin(BinOp),
    Call(Value, Sym, Target),
    /// The first operand's element: `_unbcast(c, v)` and `_bcastto(t, d)` of derivative code,
    /// whose result is shaped like the second operand. Inside a loop the shapes agree (the
    /// shape check covers both operands), so they are the identity there.
    First,
}

/// An elementwise array operation that can run inside a loop.
#[derive(Clone)]
struct Cand {
    op: El,
    args: Vec<V>,
    /// Element kind of the result.
    elt: Kind,
    rank: u8,
    /// No user or runtime calls: may be moved and recomputed.
    pure: bool,
    line: u32,
    block: B,
}

#[derive(Clone, Copy, PartialEq)]
enum Red {
    Sum,
    Dot,
}

/// A reduction: `sum(x)`, `sum(f, x)` (`map` = the synthetic node for `f.(x)`), `dot(a, b)`.
#[derive(Clone)]
struct Reduction {
    red: Red,
    args: Vec<V>,
    map: Option<V>,
}

#[derive(Clone, Copy)]
enum Tree {
    /// An array read element by element.
    Arr(V),
    /// An array from `fill(x, ...)`: (array, x).
    Fill(V, V),
    Scalar(V),
    /// A fused node (key into `cands`).
    Node(V),
}

struct Fz<'a> {
    it: &'a Interp,
    f: Func,
    tys: Vec<Ty>,
    targets: Vec<Option<Target>>,
    cands: HashMap<V, Cand>,
    reds: HashMap<V, Reduction>,
    inl: HashSet<V>,
    /// Arrays from `fill(x, dims...)`: (x, dims).
    fills: HashMap<V, (V, Vec<V>)>,
    /// In-out functions: the value of the in-out argument at the root being expanded.
    x0: Option<V>,
    /// `_bassign(v, x)` (`x .= v`): the array `x` whose buffer the loop writes.
    dests: HashMap<V, V>,
    /// Root value -> the parameter of the block after its loop.
    subst: HashMap<V, V>,
}

/// Callee return type of a user function specialisation, if it is being compiled.
pub type RetOf<'a> = &'a dyn Fn(u32, u32, &[Kind]) -> Option<Ty>;

/// Rewrite `f` (typed by `tys`, calls resolved by `targets`). `None`: nothing to fuse.
pub fn fuse(it: &Interp, f: &Func, tys: &[Ty], targets: &[Option<Target>], ret_of: RetOf<'_>) -> Option<(Func, Vec<Ty>, Vec<Option<Target>>)> {
    if !enabled() {
        return None;
    }
    let mut z = Fz {
        it,
        f: f.clone(),
        tys: tys.to_vec(),
        targets: targets.to_vec(),
        cands: HashMap::new(),
        reds: HashMap::new(),
        inl: HashSet::new(),
        fills: HashMap::new(),
        x0: None,
        dests: HashMap::new(),
        subst: HashMap::new(),
    };
    if !z.find(ret_of) {
        return None;
    }
    z.decide();
    z.rewrite_lens();
    z.expand();
    z.cleanup();
    z.f.compute_rpo();
    Some((z.f, z.tys, z.targets))
}

impl<'a> Fz<'a> {
    fn kind(&self, v: V) -> Option<Kind> {
        match self.tys.get(v as usize) {
            Some(Ty::K(k)) => Some(*k),
            _ => None,
        }
    }

    /// Find candidates and reductions; false if there is no work.
    fn find(&mut self, ret_of: RetOf<'_>) -> bool {
        let mut synth = Vec::new();
        for &b in &self.f.rpo {
            for inst in &self.f.blocks[b as usize].insts {
                if let Op::Fill(x, dims) = &inst.op {
                    if self.kind(inst.dst).and_then(elt_of) == self.kind(*x) {
                        self.fills.insert(inst.dst, (*x, dims.clone()));
                    }
                }
                if let Some(c) = self.cand(inst, b, ret_of) {
                    if let Op::Call { name, args, .. } = &inst.op {
                        if &**name == "_bassign" {
                            self.dests.insert(inst.dst, args[1]);
                        }
                    }
                    self.cands.insert(inst.dst, c);
                } else if let Some((r, m)) = self.reduction(inst, b, ret_of) {
                    if let Some(c) = m {
                        synth.push((inst.dst, c));
                    }
                    self.reds.insert(inst.dst, r);
                }
            }
        }
        for (d, c) in synth {
            let key = self.f.new_val(None);
            self.tys.push(Ty::Bottom);
            self.cands.insert(key, c);
            self.reds.get_mut(&d).unwrap().map = Some(key);
        }
        !self.cands.is_empty() || !self.reds.is_empty()
    }

    /// The per-element operation of calling `f` on scalars of kinds `elts`, giving `elt`.
    fn elt_call(&self, f: &Value, elts: &[Kind], elt: Kind, ret_of: RetOf<'_>) -> Option<(El, bool)> {
        let name: Sym = match f {
            Value::Func(fid) => self.it.fns[*fid as usize].name.clone(),
            Value::Type(_) => Rc::from("convert"),
            _ => return None,
        };
        let t = infer::resolve(self.it, f, elts).ok()?;
        let pure = match t {
            Target::Intr(Intr::Check(_) | Intr::ToInt(..) | Intr::Length | Intr::Size | Intr::IsEmpty) => return None,
            Target::Intr(i) => {
                if infer::intr_kind(i, elts) != elt {
                    return None;
                }
                true
            }
            Target::User { fid, m } => {
                if ret_of(fid, m, elts) != Some(Ty::K(elt)) {
                    return None;
                }
                false
            }
            // the inferred broadcast kind came from the builtin's result kind
            Target::Rt(_) => false,
        };
        Some((El::Call(f.clone(), name, t), pure))
    }

    fn cand(&self, inst: &Inst, b: B, ret_of: RetOf<'_>) -> Option<Cand> {
        let kd = self.kind(inst.dst)?;
        let r = rank(kd);
        let elt = elt_of(kd)?;
        let scalar = |k: Kind| matches!(k, Kind::Int | Kind::Float | Kind::Bool);
        let num = |k: Kind| matches!(k, Kind::Int | Kind::Float);
        let (op, args, pure) = match &inst.op {
            Op::Bcast { f, op, args } => {
                let ks: Vec<Kind> = args.iter().map(|a| self.kind(*a)).collect::<Option<_>>()?;
                if !ks.iter().all(|k| scalar(*k) || rank(*k) == r) {
                    return None;
                }
                let elts: Vec<Kind> = ks.iter().map(|k| if scalar(*k) { *k } else { elt_of(*k).unwrap() }).collect();
                match op {
                    Some(o) if args.len() == 2 => {
                        // Bool operands are promoted by the runtime; leave those to it
                        if !elts.iter().all(|k| num(*k)) || infer::bin_kind(*o, elts[0], elts[1]) != Some(elt) {
                            return None;
                        }
                        (El::Bin(*o), args.clone(), true)
                    }
                    Some(_) => return None,
                    None => {
                        let (op, pure) = self.elt_call(f, &elts, elt, ret_of)?;
                        (op, args.clone(), pure)
                    }
                }
            }
            Op::Call { args, site, inout: false, .. } if args.len() == 2 => {
                let Some(Target::Rt(fid)) = self.targets.get(*site as usize).copied().flatten() else { return None };
                let (k0, k1) = (self.kind(args[0])?, self.kind(args[1])?);
                let ok = match &*self.it.fns[fid as usize].name {
                    "_bassign" => {
                        let ok = k1 == kd && (rank(k0) == r || scalar(k0));
                        return ok.then(|| Cand { op: El::First, args: args.clone(), elt, rank: r, pure: true, line: inst.line, block: b });
                    }
                    "_unbcast" => rank(k0) == r && k1 == kd,
                    "_bcastto" => (rank(k0) == r || k0 == Kind::Float) && k1 == kd,
                    _ => false,
                };
                if !ok || elt != Kind::Float || (k0 != Kind::Float && elt_of(k0) != Some(Kind::Float)) {
                    return None;
                }
                (El::First, args.clone(), true)
            }
            Op::Bin(o, a, c) => {
                let (ka, kc) = (self.kind(*a)?, self.kind(*c)?);
                let ok = match o {
                    BinOp::Add | BinOp::Sub => rank(ka) == r && rank(kc) == r,
                    BinOp::Mul => (num(ka) && rank(kc) == r) || (rank(ka) == r && num(kc)),
                    BinOp::Div => rank(ka) == r && num(kc),
                    _ => false,
                };
                let ea = if num(ka) { ka } else { elt_of(ka)? };
                let ec = if num(kc) { kc } else { elt_of(kc)? };
                if !ok || !num(ea) || !num(ec) || infer::bin_kind(*o, ea, ec) != Some(elt) {
                    return None;
                }
                (El::Bin(*o), vec![*a, *c], true)
            }
            _ => return None,
        };
        Some(Cand { op, args, elt, rank: r, pure, line: inst.line, block: b })
    }

    fn reduction(&self, inst: &Inst, b: B, ret_of: RetOf<'_>) -> Option<(Reduction, Option<Cand>)> {
        let Op::Call { args, site, inout: false, .. } = &inst.op else { return None };
        let Some(Target::Rt(fid)) = self.targets.get(*site as usize).copied().flatten() else { return None };
        let name = &*self.it.fns[fid as usize].name;
        let kd = self.kind(inst.dst)?;
        let ks: Vec<Kind> = args.iter().map(|a| self.kind(*a)).collect::<Option<_>>()?;
        match (name, ks.as_slice(), kd) {
            ("sum", [Kind::VecF | Kind::MatF], Kind::Float) | ("sum", [Kind::VecI | Kind::VecB], Kind::Int) => {
                Some((Reduction { red: Red::Sum, args: args.clone(), map: None }, None))
            }
            ("sum", [Kind::Func(g), a], _) if rank(*a) > 0 => {
                let ex = elt_of(*a)?;
                let y = match kd {
                    Kind::Float => Kind::Float,
                    Kind::Int => {
                        // Int results, or Bools counted as Ints
                        let t = infer::resolve(self.it, &Value::Func(*g), &[ex]).ok()?;
                        match t {
                            Target::Intr(i) => infer::intr_kind(i, &[ex]),
                            Target::User { fid, m } => match ret_of(fid, m, &[ex]) {
                                Some(Ty::K(k)) => k,
                                _ => return None,
                            },
                            Target::Rt(_) => return None,
                        }
                    }
                    _ => return None,
                };
                let (op, pure) = self.elt_call(&Value::Func(*g), &[ex], y, ret_of)?;
                let c = Cand { op, args: vec![args[1]], elt: y, rank: rank(*a), pure, line: inst.line, block: b };
                Some((Reduction { red: Red::Sum, args: args.clone(), map: None }, Some(c)))
            }
            ("dot", [a @ (Kind::VecF | Kind::VecI | Kind::MatF), c @ (Kind::VecF | Kind::VecI | Kind::MatF)], _) => {
                let want = if *a == Kind::VecI && *c == Kind::VecI { Kind::Int } else { Kind::Float };
                (kd == want).then(|| (Reduction { red: Red::Dot, args: args.clone(), map: None }, None))
            }
            _ => None,
        }
    }

    /// Can a pure computation move past this instruction (it has no effects and raises nothing
    /// that could come first)?
    fn crossable(&self, inst: &Inst) -> bool {
        if let Some(c) = self.cands.get(&inst.dst) {
            return c.pure;
        }
        if self.reds.contains_key(&inst.dst) {
            return true;
        }
        let scalar = |v: &V| matches!(self.kind(*v), Some(Kind::Int | Kind::Float | Kind::Bool));
        match &inst.op {
            Op::Undef
            | Op::Const(_)
            | Op::Neg(_)
            | Op::Not(_) | Op::Cut(_)
            | Op::And(..)
            | Op::Or(..)
            | Op::Select(..)
            | Op::Len(_)
            | Op::Elt(..)
            | Op::GetField(..)
            | Op::MkTuple(_)
            | Op::MkNamed(..)
            | Op::MkFixed(..)
            | Op::MkClosure(..)
            | Op::Part(..)
            | Op::TypeAssert(..)
            | Op::Fill(..)
            | Op::NewVec { .. }
            | Op::VecLit(_)
            | Op::InBounds(..) => true,
            Op::Bin(o, a, b) => scalar(a) && scalar(b) && !matches!(o, BinOp::Pow | BinOp::Rem | BinOp::IntDiv),
            Op::Call { site, .. } => matches!(self.targets.get(*site as usize).copied().flatten(), Some(Target::Intr(i)) if !matches!(i, Intr::Check(_) | Intr::ToInt(..))),
            _ => false,
        }
    }

    /// Which candidates are computed inside their consumers' loops.
    fn decide(&mut self) {
        // uses of every value: (block, instruction index) or the terminator (usize::MAX)
        let mut uses: HashMap<V, Vec<(B, usize)>> = HashMap::new();
        let mut pos: HashMap<V, (B, usize)> = HashMap::new();
        for &b in &self.f.rpo {
            let blk = &self.f.blocks[b as usize];
            for (k, inst) in blk.insts.iter().enumerate() {
                pos.insert(inst.dst, (b, k));
                let mut ops = inst.op.operands();
                ops.extend(inst.x0);
                for v in ops {
                    uses.entry(v).or_default().push((b, k));
                }
            }
            let t = self.f.term(b);
            for v in t.uses().into_iter().chain(t.edges().iter().flat_map(|e| e.args.clone())) {
                uses.entry(v).or_default().push((b, usize::MAX));
            }
        }
        // `x .= f.(y)` with a user's `f`: straight into `x`, if nothing with an effect is in between
        for (d, _) in self.dests.clone() {
            let v = self.cands[&d].args[0];
            let (Some(&(b, k)), Some(&(bv, kv))) = (pos.get(&d), pos.get(&v)) else { continue };
            let once = uses.get(&v).is_some_and(|u| u.len() == 1);
            if self.cands.get(&v).is_some_and(|c| !c.pure) && once && b == bv && (kv + 1..k).all(|j| self.crossable(&self.f.blocks[b as usize].insts[j])) {
                self.inl.insert(v);
                self.cands.get_mut(&d).unwrap().pure = false;
            }
        }
        let keys: Vec<V> = self.cands.keys().copied().filter(|v| pos.contains_key(v)).collect();
        for v in keys {
            let c = &self.cands[&v];
            if !c.pure {
                continue;
            }
            let (bv, kv) = pos[&v];
            let cheap = matches!(c.op, El::Bin(BinOp::Add | BinOp::Sub | BinOp::Mul)) && c.args.iter().all(|a| !self.cands.contains_key(a));
            let mut absorbed = 0;
            let mut ok = true;
            for &(b, k) in uses.get(&v).map(|u| u.as_slice()).unwrap_or(&[]) {
                if k == usize::MAX {
                    ok = false;
                    break;
                }
                let inst = &self.f.blocks[b as usize].insts[k];
                if inst.x0 == Some(v) {
                    ok = false;
                    break;
                }
                let consumer = match self.cands.get(&inst.dst) {
                    Some(cc) => cc.args.contains(&v),
                    None => match self.reds.get(&inst.dst) {
                        Some(r) => r.red == Red::Sum && r.args.last() == Some(&v),
                        None => false,
                    },
                };
                if b == bv && consumer {
                    if !(kv + 1..k).all(|j| self.crossable(&self.f.blocks[b as usize].insts[j])) {
                        ok = false;
                        break;
                    }
                    absorbed += inst.op.operands().iter().filter(|x| **x == v).count();
                } else if b != bv && matches!(inst.op, Op::Len(_)) && c.rank == 1 {
                    // rewritten from the operands' lengths
                } else {
                    ok = false;
                    break;
                }
            }
            if ok && absorbed >= 1 && (absorbed == 1 || cheap) {
                self.inl.insert(v);
            }
        }
    }

    fn child(&self, a: V) -> Tree {
        if self.inl.contains(&a) {
            Tree::Node(a)
        } else if let Some((x, _)) = self.fills.get(&a) {
            Tree::Fill(a, *x)
        } else if self.kind(a).is_some_and(|k| k.is_array()) {
            Tree::Arr(a)
        } else {
            Tree::Scalar(a)
        }
    }

    /// Distinct arrays of a tree (whose shapes must agree).
    fn arrays(&self, t: Tree, out: &mut Vec<V>) {
        match t {
            Tree::Arr(a) | Tree::Fill(a, _) => {
                if !out.contains(&a) {
                    out.push(a);
                }
            }
            Tree::Scalar(_) => {}
            Tree::Node(v) => {
                for a in self.cands[&v].args.clone() {
                    self.arrays(self.child(a), out);
                }
            }
        }
    }

    /// The arrays whose lengths give the length of a tree (`length` of a fused temporary): as
    /// `arrays`, except that `_unbcast` / `_bcastto` have their second operand's shape.
    fn len_arrays(&self, t: Tree, out: &mut Vec<V>) {
        match t {
            Tree::Node(v) if matches!(self.cands[&v].op, El::First) => self.len_arrays(self.child(self.cands[&v].args[1]), out),
            Tree::Node(v) => {
                for a in self.cands[&v].args.clone() {
                    self.len_arrays(self.child(a), out);
                }
            }
            t => self.arrays(t, out),
        }
    }

    /// Nodes of a tree (keys into `cands`).
    fn nodes(&self, t: Tree, out: &mut Vec<V>) {
        if let Tree::Node(v) = t {
            if !out.contains(&v) {
                out.push(v);
                for a in self.cands[&v].args.clone() {
                    self.nodes(self.child(a), out);
                }
            }
        }
    }

    fn push(&mut self, b: B, op: Op, ty: Ty, line: u32) -> V {
        let d = self.f.new_val(None);
        self.tys.push(ty);
        let mut inst = Inst::new(d, op, line);
        inst.x0 = self.x0;
        self.f.blocks[b as usize].insts.push(inst);
        d
    }

    fn int(&mut self, b: B, x: i64) -> V {
        self.push(b, Op::Const(Lit::Int(x)), Ty::K(Kind::Int), 0)
    }

    fn val(&mut self, ty: Ty) -> V {
        self.tys.push(ty);
        self.f.new_val(None)
    }

    fn block(&mut self, params: Vec<V>) -> B {
        self.f.blocks.push(Block { params, insts: vec![], term: None });
        (self.f.blocks.len() - 1) as B
    }

    fn jump(&mut self, from: B, to: B, args: Vec<V>) {
        self.f.blocks[from as usize].term = Some(Term::Jump(Edge { to, args }));
    }

    fn site(&mut self, t: Target) -> u32 {
        let s = self.f.ncalls;
        self.f.ncalls += 1;
        self.targets.push(Some(t));
        if matches!(t, Target::User { .. }) {
            self.f.calls_user = true;
        }
        s
    }

    /// `size(a, d)` of a matrix.
    fn size(&mut self, b: B, a: V, d: i64, line: u32) -> V {
        let dv = self.int(b, d);
        let site = self.site(Target::Intr(Intr::Size));
        let f = self.it.global_value("size").cloned().unwrap_or(Value::Nothing);
        self.push(b, Op::Call { f, name: Rc::from("size"), args: vec![a, dv], site, inout: false }, Ty::K(Kind::Int), line)
    }

    /// The scalar `e` as a value of kind `k` (`x .= v` keeps the element type of `x`).
    fn convert(&mut self, b: B, e: V, k: Kind, line: u32) -> V {
        let mut e = e;
        if self.kind(e) == Some(Kind::Bool) && k != Kind::Bool {
            let (o, z) = (self.int(b, 1), self.int(b, 0));
            e = self.push(b, Op::Select(e, o, z), Ty::K(Kind::Int), line);
        }
        if self.kind(e) == Some(Kind::Int) && k == Kind::Float {
            let site = self.site(Target::Intr(Intr::ToFloat));
            let f = Value::Type(Rc::new(Type::Float64));
            e = self.push(b, Op::Call { f, name: Rc::from("convert"), args: vec![e], site, inout: false }, Ty::K(k), line);
        }
        e
    }

    /// Lines in `b` computing the element of `t` at index `i`.
    fn elem(&mut self, b: B, t: Tree, i: V, memo: &mut HashMap<V, V>) -> V {
        match t {
            Tree::Scalar(x) | Tree::Fill(_, x) => x,
            Tree::Arr(a) => {
                if let Some(e) = memo.get(&a) {
                    return *e;
                }
                let k = elt_of(self.kind(a).unwrap()).unwrap();
                let e = self.push(b, Op::Elt(a, vec![i]), Ty::K(k), 0);
                memo.insert(a, e);
                e
            }
            Tree::Node(v) => {
                if let Some(e) = memo.get(&v) {
                    return *e;
                }
                let c = self.cands[&v].clone();
                if matches!(c.op, El::First) {
                    let e = self.elem(b, self.child(c.args[0]), i, memo);
                    let e = self.convert(b, e, c.elt, c.line);
                    memo.insert(v, e);
                    return e;
                }
                let es: Vec<V> = c.args.iter().map(|a| self.elem(b, self.child(*a), i, memo)).collect();
                let op = match &c.op {
                    El::First => unreachable!(),
                    El::Bin(o) => Op::Bin(*o, es[0], es[1]),
                    El::Call(f, name, t) => {
                        let site = self.site(*t);
                        Op::Call { f: f.clone(), name: name.clone(), args: es, site, inout: false }
                    }
                };
                let e = self.push(b, op, Ty::K(c.elt), c.line);
                memo.insert(v, e);
                e
            }
        }
    }

    /// A counted loop from `from`: `i = start, start + lanes, ...` while `i + lanes - 1 <= n`,
    /// carrying accumulators updated by `step` (straight-line code in the body block). Returns
    /// the exit block (no terminator yet), and `i` and the accumulators there.
    fn fold(&mut self, from: B, start: V, init: Vec<(V, Ty)>, n: V, lanes: i64, step: &mut dyn FnMut(&mut Self, B, V, &[V]) -> Vec<V>) -> (B, V, Vec<V>) {
        let i = self.val(Ty::K(Kind::Int));
        let accs: Vec<V> = init.iter().map(|(_, t)| self.val(*t)).collect();
        let h = self.block(std::iter::once(i).chain(accs.iter().copied()).collect());
        let body = self.block(vec![]);
        let exit = self.block(vec![]);
        self.jump(from, h, std::iter::once(start).chain(init.iter().map(|x| x.0)).collect());
        let lim = if lanes == 1 {
            i
        } else {
            let c = self.int(h, lanes - 1);
            self.push(h, Op::Bin(BinOp::Add, i, c), Ty::K(Kind::Int), 0)
        };
        let c = self.push(h, Op::Bin(BinOp::Le, lim, n), Ty::K(Kind::Bool), 0);
        self.f.blocks[h as usize].term = Some(Term::Br(c, Edge { to: body, args: vec![] }, Edge { to: exit, args: vec![] }));
        let new = step(self, body, i, &accs);
        let l = self.int(body, lanes);
        let i2 = self.push(body, Op::Bin(BinOp::Add, i, l), Ty::K(Kind::Int), 0);
        self.jump(body, h, std::iter::once(i2).chain(new).collect());
        (exit, i, accs)
    }

    /// Can a loop over `t` be SIMD code (`codegen/simd.rs`: arithmetic on floats)? Returns the
    /// number of operations.
    fn simd_ops(&self, t: Tree) -> Option<usize> {
        let Tree::Node(v) = t else {
            return match t {
                Tree::Arr(a) => matches!(self.kind(a), Some(Kind::VecF | Kind::MatF)).then_some(0),
                _ => Some(0),
            };
        };
        let c = &self.cands[&v];
        let (ok, args) = match &c.op {
            El::First => (true, &c.args[..1]),
            El::Bin(o) => (matches!(o, BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div), &c.args[..]),
            El::Call(_, _, t) => (matches!(t, Target::Intr(Intr::Abs | Intr::Abs2 | Intr::ToFloat)), &c.args[..]),
        };
        if !ok || c.elt != Kind::Float {
            return None;
        }
        args.iter().try_fold(1, |s, a| Some(s + self.simd_ops(self.child(*a))?))
    }

    /// Write the elements of `t` into the array `out` (`x`: the array of the tree with that
    /// buffer, for `x .= t`; element `i` is read before it is written).
    fn write_loop(&mut self, from: B, t: Tree, k: Kind, out: V, x: Option<V>, n: V, line: u32) -> (B, V) {
        // the rest of the loop cannot raise: naming the old value of `x` there would keep it alive,
        // and every update would copy
        let x0 = self.x0;
        let own = x.is_some() && x0 == x;
        if own {
            self.x0 = None;
        }
        let put = |z: &mut Self, b: B, i: V, acc: V| {
            let mut memo = HashMap::new();
            if let Some(x) = x.filter(|x| z.reads(t, *x)) {
                let e = z.push(b, Op::Elt(acc, vec![i]), Ty::K(elt_of(k).unwrap()), 0);
                memo.insert(x, e);
            }
            // (an error in the middle of `x .= f.(y)` hands back `x` as far as it was written)
            let quiet = z.x0;
            z.x0 = if own { Some(acc) } else { x0 };
            let e = z.elem(b, t, i, &mut memo);
            z.x0 = quiet;
            z.push(b, Op::SetElt(acc, vec![i], e), Ty::K(k), line)
        };
        let one = self.int(from, 1);
        let (mut at, mut start, mut arr) = (from, one, out);
        if let (Kind::VecF | Kind::MatF, Some(ops)) = (k, self.simd_ops(t)) {
            // copies of the body, alike instruction for instruction, in a block of their own
            let u: i64 = if ops <= 6 { 8 } else { 4 };
            let (i, acc) = (self.val(Ty::K(Kind::Int)), self.val(Ty::K(k)));
            let h = self.block(vec![i, acc]);
            let (body, latch, exit) = (self.block(vec![]), self.block(vec![]), self.block(vec![]));
            self.jump(at, h, vec![start, arr]);
            let c = self.int(h, u - 1);
            let last = self.push(h, Op::Bin(BinOp::Add, i, c), Ty::K(Kind::Int), 0);
            let go = self.push(h, Op::Bin(BinOp::Le, last, n), Ty::K(Kind::Bool), 0);
            self.f.blocks[h as usize].term = Some(Term::Br(go, Edge { to: body, args: vec![] }, Edge { to: exit, args: vec![] }));
            let mut bounds = vec![self.tys.len() as V];
            let mut a = acc;
            for j in 0..u {
                let c = self.int(body, j);
                let ij = self.push(body, Op::Bin(BinOp::Add, i, c), Ty::K(Kind::Int), 0);
                a = put(self, body, ij, a);
                bounds.push(self.tys.len() as V);
            }
            self.jump(body, latch, vec![]);
            let c = self.int(latch, u);
            let i2 = self.push(latch, Op::Bin(BinOp::Add, i, c), Ty::K(Kind::Int), 0);
            self.jump(latch, h, vec![i2, a]);
            self.f.unrolled.push(Unrolled { block: body, bounds });
            (at, start, arr) = (exit, i, acc);
        }
        let (exit, _, accs) = self.fold(at, start, vec![(arr, Ty::K(k))], n, 1, &mut |z, b, i, accs| vec![put(z, b, i, accs[0])]);
        self.x0 = x0;
        (exit, accs[0])
    }

    /// Does computing an element of `t` read the array `x`?
    fn reads(&self, t: Tree, x: V) -> bool {
        match t {
            Tree::Arr(a) => a == x,
            Tree::Node(v) => {
                let c = &self.cands[&v];
                let args = if matches!(c.op, El::First) { &c.args[..1] } else { &c.args[..] };
                args.iter().any(|a| self.reads(self.child(*a), x))
            }
            _ => false,
        }
    }

    /// A new array of kind `k` and dimensions `dims` holding the elements of `t`.
    fn map_loop(&mut self, from: B, t: Tree, k: Kind, dims: Vec<V>, n: V, line: u32) -> (B, V) {
        let z = match elt_of(k).unwrap() {
            Kind::Float => Lit::Float(0.0),
            Kind::Int => Lit::Int(0),
            _ => Lit::Bool(false),
        };
        let zv = self.push(from, Op::Const(z), Ty::K(elt_of(k).unwrap()), 0);
        let out = self.push(from, Op::Fill(zv, dims), Ty::K(k), line);
        self.write_loop(from, t, k, out, None, n, line)
    }

    /// `length(v)` of fused vector temporaries in other blocks, from the lengths of the arrays
    /// they are computed from (broadcast: each is 1 or the common length).
    fn rewrite_lens(&mut self) {
        let rpo = self.f.rpo.clone();
        for b in rpo {
            let mut k = 0;
            while k < self.f.blocks[b as usize].insts.len() {
                let inst = &self.f.blocks[b as usize].insts[k];
                let Op::Len(v) = inst.op else {
                    k += 1;
                    continue;
                };
                if !self.inl.contains(&v) || self.cands[&v].block == b {
                    k += 1;
                    continue;
                }
                let (line, x0) = (inst.line, inst.x0);
                let mut arrs = Vec::new();
                self.len_arrays(Tree::Node(v), &mut arrs);
                // build the lines in a scratch block, then splice them in before the `length`
                let tmp = self.block(vec![]);
                self.x0 = x0;
                let mut acc = self.push(tmp, Op::Len(arrs[0]), Ty::K(Kind::Int), line);
                for a in &arrs[1..] {
                    let l = self.push(tmp, Op::Len(*a), Ty::K(Kind::Int), line);
                    let one = self.int(tmp, 1);
                    let ne = self.push(tmp, Op::Bin(BinOp::Ne, l, one), Ty::K(Kind::Bool), line);
                    acc = self.push(tmp, Op::Select(ne, l, acc), Ty::K(Kind::Int), line);
                }
                self.x0 = None;
                let mut new = std::mem::take(&mut self.f.blocks[tmp as usize].insts);
                self.f.blocks.pop();
                let n = new.len();
                self.f.blocks[b as usize].insts[k].op = Op::TypeAssert(acc, Type::Int64);
                let tail = self.f.blocks[b as usize].insts.split_off(k);
                new.extend(tail);
                self.f.blocks[b as usize].insts.extend(new);
                k += n + 1;
            }
        }
    }

    /// Expand every root (a candidate not computed inside another, or a reduction), last first
    /// within each block so earlier positions stay valid.
    fn expand(&mut self) {
        let mut roots: Vec<(usize, usize, V)> = Vec::new();
        for (ri, &b) in self.f.rpo.iter().enumerate() {
            for (k, inst) in self.f.blocks[b as usize].insts.iter().enumerate() {
                let d = inst.dst;
                if (self.cands.contains_key(&d) && !self.inl.contains(&d)) || self.reds.contains_key(&d) {
                    roots.push((ri, k, d));
                }
            }
        }
        roots.sort_by(|x, y| (y.0, y.1).cmp(&(x.0, x.1)));
        let rpo = self.f.rpo.clone();
        for (ri, k, d) in roots {
            self.expand_root(rpo[ri], k, d);
        }
    }

    fn expand_root(&mut self, b: B, k: usize, d: V) {
        let root = self.f.blocks[b as usize].insts[k].clone();
        let line = root.line;
        self.x0 = root.x0;
        let kd = self.kind(d).unwrap();
        // the tree, its arrays, and the reduction (if any)
        let red = self.reds.get(&d).cloned();
        let (tree, mut arrs) = match &red {
            None => (Tree::Node(d), Vec::new()),
            Some(r) if r.red == Red::Dot => (Tree::Scalar(d), r.args.clone()),
            Some(r) => match r.map {
                Some(m) => (Tree::Node(m), Vec::new()),
                None => (self.child(r.args[0]), Vec::new()),
            },
        };
        if arrs.is_empty() {
            self.arrays(tree, &mut arrs);
        }
        if red.as_ref().is_some_and(|r| r.red == Red::Dot) {
            arrs.dedup();
        }
        let rk = arrs.first().and_then(|a| self.kind(*a)).map_or(1, rank);
        // split the block: `b` keeps the code before the root, `join` takes the rest (an unrolled
        // loop body is no longer one block of alike copies: scalar code)
        self.f.unrolled.retain(|u| u.block != b);
        let tail = self.f.blocks[b as usize].insts.split_off(k + 1);
        self.f.blocks[b as usize].insts.pop();
        let term = self.f.blocks[b as usize].term.take();
        let r = self.val(Ty::K(kd));
        self.f.var[r as usize] = self.f.var[d as usize].clone();
        self.subst.insert(d, r);
        let join = self.block(vec![r]);
        self.f.blocks[join as usize].insts = tail;
        self.f.blocks[join as usize].term = term;
        let n = self.push(b, Op::Len(arrs[0]), Ty::K(Kind::Int), line);
        let is_dot = red.as_ref().is_some_and(|r| r.red == Red::Dot);
        let dims = if rk == 2 && !is_dot && (red.is_none() || arrs.len() > 1) {
            vec![self.size(b, arrs[0], 1, line), self.size(b, arrs[0], 2, line)]
        } else {
            vec![n]
        };
        // `sum(f, x)` of no elements is an error unless `f` is known: raised by the runtime's `sum`
        let nonempty = match (&red, &root.op) {
            (Some(r), Op::Call { args, .. }) if r.red == Red::Sum && args.len() == 2 => match self.kind(args[0]) {
                Some(Kind::Func(g)) => !tuar_vm::builtins::EMPTY_SUM_FNS.contains(&&*self.it.fns[g as usize].name),
                _ => true,
            },
            _ => false,
        };
        let fast = if arrs.len() > 1 || nonempty {
            // same shape everywhere (dot: same length), else the original operations
            let mut ok: Option<V> = None;
            if nonempty {
                let zero = self.int(b, 0);
                ok = Some(self.push(b, Op::Bin(BinOp::Gt, n, zero), Ty::K(Kind::Bool), line));
            }
            for a in arrs[1..].to_vec() {
                let pairs = if dims.len() == 2 {
                    let (r1, c1) = (self.size(b, a, 1, line), self.size(b, a, 2, line));
                    vec![(r1, dims[0]), (c1, dims[1])]
                } else {
                    vec![(self.push(b, Op::Len(a), Ty::K(Kind::Int), line), n)]
                };
                for (x, y) in pairs {
                    let e = self.push(b, Op::Bin(BinOp::Eq, x, y), Ty::K(Kind::Bool), line);
                    ok = Some(match ok {
                        None => e,
                        Some(o) => self.push(b, Op::And(o, e), Ty::K(Kind::Bool), line),
                    });
                }
            }
            let (fast, slow) = (self.block(vec![]), self.block(vec![]));
            self.f.blocks[b as usize].term = Some(Term::Br(ok.unwrap(), Edge { to: fast, args: vec![] }, Edge { to: slow, args: vec![] }));
            self.slow_path(b, slow, &root, tree, join);
            fast
        } else {
            b
        };
        match red {
            None => {
                let (exit, out) = match self.dests.get(&d).copied().filter(|x| !self.inl.contains(x)) {
                    Some(x) => self.write_loop(fast, tree, kd, x, Some(x), n, line),
                    None => self.map_loop(fast, tree, kd, dims, n, line),
                };
                self.jump(exit, join, vec![out]);
            }
            Some(rd) if rd.red == Red::Dot => {
                let (a, c) = (rd.args[0], rd.args[1]);
                let z = if kd == Kind::Int { Lit::Int(0) } else { Lit::Float(0.0) };
                let z = self.push(fast, Op::Const(z), Ty::K(kd), 0);
                let one = self.int(fast, 1);
                let (exit, _, accs) = self.fold(fast, one, vec![(z, Ty::K(kd))], n, 1, &mut |zz, bb, i, accs| {
                    let mut memo = HashMap::new();
                    let x = zz.elem(bb, Tree::Arr(a), i, &mut memo);
                    let y = zz.elem(bb, Tree::Arr(c), i, &mut memo);
                    let p = zz.push(bb, Op::Bin(BinOp::Mul, x, y), Ty::K(kd), line);
                    vec![zz.push(bb, Op::Bin(BinOp::Add, accs[0], p), Ty::K(kd), line)]
                });
                self.jump(exit, join, accs);
            }
            Some(_) if kd == Kind::Int => {
                // sequential (wrapping) sum; Bools count as 1
                let z = self.int(fast, 0);
                let one = self.int(fast, 1);
                let (exit, _, accs) = self.fold(fast, one, vec![(z, Ty::K(Kind::Int))], n, 1, &mut |zz, bb, i, accs| {
                    let mut e = zz.elem(bb, tree, i, &mut HashMap::new());
                    if zz.kind(e) == Some(Kind::Bool) {
                        let (o, n0) = (zz.int(bb, 1), zz.int(bb, 0));
                        e = zz.push(bb, Op::Select(e, o, n0), Ty::K(Kind::Int), line);
                    }
                    vec![zz.push(bb, Op::Bin(BinOp::Add, accs[0], e), Ty::K(Kind::Int), line)]
                });
                self.jump(exit, join, accs);
            }
            Some(_) => self.float_sum(fast, &root, tree, n, join, line),
        }
    }

    /// `sum` of floats, as `tuar_vm::builtins::pairwise_sum`: up to 1024 elements, four
    /// accumulators over groups of four, then the rest in order; more, the elements are written
    /// to a vector and summed by the runtime.
    fn float_sum(&mut self, from: B, root: &Inst, tree: Tree, n: V, join: B, line: u32) {
        let fl = Ty::K(Kind::Float);
        // no elements: 0.0 (the accumulators start at the identity -0.0)
        let (none, some) = (self.block(vec![]), self.block(vec![]));
        let zero = self.int(from, 0);
        let empty = self.push(from, Op::Bin(BinOp::Eq, n, zero), Ty::K(Kind::Bool), line);
        self.f.blocks[from as usize].term = Some(Term::Br(empty, Edge { to: none, args: vec![] }, Edge { to: some, args: vec![] }));
        let z0 = self.push(none, Op::Const(Lit::Float(0.0)), fl, 0);
        self.jump(none, join, vec![z0]);
        let from = some;
        let lim = self.int(from, 1024);
        let small = self.push(from, Op::Bin(BinOp::Le, n, lim), Ty::K(Kind::Bool), line);
        let (sm, big) = (self.block(vec![]), self.block(vec![]));
        self.f.blocks[from as usize].term = Some(Term::Br(small, Edge { to: sm, args: vec![] }, Edge { to: big, args: vec![] }));
        let z: Vec<(V, Ty)> = (0..4).map(|_| (self.push(sm, Op::Const(Lit::Float(-0.0)), fl, 0), fl)).collect();
        let one = self.int(sm, 1);
        let (mid, i, a) = self.fold(sm, one, z, n, 4, &mut |zz, bb, i, accs| {
            let mut out = Vec::new();
            for (j, acc) in accs.iter().enumerate() {
                let ij = if j == 0 {
                    i
                } else {
                    let c = zz.int(bb, j as i64);
                    zz.push(bb, Op::Bin(BinOp::Add, i, c), Ty::K(Kind::Int), 0)
                };
                let e = zz.elem(bb, tree, ij, &mut HashMap::new());
                out.push(zz.push(bb, Op::Bin(BinOp::Add, *acc, e), fl, line));
            }
            out
        });
        let s01 = self.push(mid, Op::Bin(BinOp::Add, a[0], a[1]), fl, line);
        let s23 = self.push(mid, Op::Bin(BinOp::Add, a[2], a[3]), fl, line);
        let s = self.push(mid, Op::Bin(BinOp::Add, s01, s23), fl, line);
        let (exit, _, acc) = self.fold(mid, i, vec![(s, fl)], n, 1, &mut |zz, bb, i, accs| {
            let e = zz.elem(bb, tree, i, &mut HashMap::new());
            vec![zz.push(bb, Op::Bin(BinOp::Add, accs[0], e), fl, line)]
        });
        self.jump(exit, join, acc);
        // more than 1024: the runtime's pairwise sum of the elements
        let (at, arr) = match tree {
            Tree::Arr(a) => (big, a),
            _ => self.map_loop(big, tree, Kind::VecF, vec![n], n, line),
        };
        let Op::Call { f, name, site, .. } = &root.op else { unreachable!() };
        let t = self.targets[*site as usize].unwrap();
        let site = self.site(t);
        let r = self.push(at, Op::Call { f: f.clone(), name: name.clone(), args: vec![arr], site, inout: false }, fl, line);
        self.jump(at, join, vec![r]);
    }

    /// The original operations of a tree and its root, for shapes the loop does not handle.
    fn slow_path(&mut self, b: B, slow: B, root: &Inst, tree: Tree, join: B) {
        let mut ns = Vec::new();
        self.nodes(tree, &mut ns);
        let mut subst: HashMap<V, V> = HashMap::new();
        let originals: Vec<Inst> = self.f.blocks[b as usize].insts.iter().filter(|i| ns.contains(&i.dst)).cloned().collect();
        // arrays from `fill` again (the loop reads them as scalars, so the originals may go)
        let mut operands: Vec<V> = originals.iter().chain(std::iter::once(root)).flat_map(|i| i.op.operands()).collect();
        operands.dedup();
        for a in operands {
            if let (Some((x, dims)), false) = (self.fills.get(&a).cloned(), subst.contains_key(&a)) {
                let c = self.push(slow, Op::Fill(x, dims), self.tys[a as usize], root.line);
                subst.insert(a, c);
            }
        }
        for inst in originals.iter().chain(std::iter::once(root)) {
            let mut op = inst.op.clone();
            op.map_operands(&mut |v| subst.get(&v).copied().unwrap_or(v));
            if let Op::Call { site, .. } = &mut op {
                let t = self.targets[*site as usize].unwrap();
                *site = self.site(t);
            }
            let ty = self.tys[inst.dst as usize];
            let d = self.push(slow, op, ty, inst.line);
            self.f.var[d as usize] = self.f.var[inst.dst as usize].clone();
            subst.insert(inst.dst, d);
        }
        let r = subst[&root.dst];
        self.jump(slow, join, vec![r]);
    }

    /// Remove the fused instructions; read arrays from `fill` that are only measured as their
    /// dimensions; drop pure instructions nothing uses.
    fn cleanup(&mut self) {
        // a root's value is the parameter of the block after its loop
        let subst = std::mem::take(&mut self.subst);
        let mut sub = |v: V| subst.get(&v).copied().unwrap_or(v);
        for blk in &mut self.f.blocks {
            blk.insts.retain(|i| !self.inl.contains(&i.dst));
            for inst in &mut blk.insts {
                inst.op.map_operands(&mut sub);
                inst.x0 = inst.x0.map(&mut sub);
            }
            if let Some(t) = &mut blk.term {
                t.map_uses(&mut sub);
                for e in t.edges_mut() {
                    e.args.iter_mut().for_each(|a| *a = sub(*a));
                }
            }
        }
        loop {
            let mut uses: HashMap<V, usize> = HashMap::new();
            let mut only_len: HashMap<V, bool> = HashMap::new();
            for blk in &self.f.blocks {
                for inst in &blk.insts {
                    let mut ops = inst.op.operands();
                    ops.extend(inst.x0);
                    for v in ops {
                        *uses.entry(v).or_default() += 1;
                        let l = matches!(inst.op, Op::Len(_));
                        only_len.entry(v).and_modify(|x| *x &= l).or_insert(l);
                    }
                }
                if let Some(t) = &blk.term {
                    for v in t.uses().into_iter().chain(t.edges().iter().flat_map(|e| e.args.clone())) {
                        *uses.entry(v).or_default() += 1;
                        only_len.insert(v, false);
                    }
                }
            }
            let fills: HashMap<V, V> = self
                .f
                .blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .filter_map(|i| match &i.op {
                    Op::Fill(_, dims) if dims.len() == 1 && only_len.get(&i.dst) == Some(&true) => Some((i.dst, dims[0])),
                    _ => None,
                })
                .collect();
            let mut changed = false;
            for bi in 0..self.f.blocks.len() {
                let mut k = 0;
                while k < self.f.blocks[bi].insts.len() {
                    let inst = &self.f.blocks[bi].insts[k];
                    if let Op::Len(a) = inst.op {
                        if let Some(&dim) = fills.get(&a) {
                            // `fill`'s dimension, clamped at 0 as the runtime does
                            let (dst, line, x0) = (inst.dst, inst.line, inst.x0);
                            let zero = self.f.new_val(None);
                            self.tys.push(Ty::K(Kind::Int));
                            let neg = self.f.new_val(None);
                            self.tys.push(Ty::K(Kind::Bool));
                            let mk = |d: V, op: Op| {
                                let mut i = Inst::new(d, op, line);
                                i.x0 = x0;
                                i
                            };
                            let blk = &mut self.f.blocks[bi];
                            blk.insts[k] = mk(dst, Op::Select(neg, zero, dim));
                            blk.insts.insert(k, mk(neg, Op::Bin(BinOp::Lt, dim, zero)));
                            blk.insts.insert(k, mk(zero, Op::Const(Lit::Int(0))));
                            k += 3;
                            changed = true;
                            continue;
                        }
                    }
                    k += 1;
                }
            }
            if changed {
                // use counts are stale
                continue;
            }
            let tys = &self.tys;
            let scalar = |v: &V| matches!(tys[*v as usize], Ty::K(Kind::Int | Kind::Float | Kind::Bool));
            for blk in &mut self.f.blocks {
                let before = blk.insts.len();
                blk.insts.retain(|i| {
                    let dead = !uses.contains_key(&i.dst)
                        && match &i.op {
                            Op::Const(_) | Op::Len(_) | Op::Fill(..) | Op::Select(..) | Op::Elt(..) | Op::Neg(_) | Op::Not(_) | Op::Cut(_) | Op::And(..) | Op::Or(..) => true,
                            Op::Bin(o, a, b) => scalar(a) && scalar(b) && !matches!(o, BinOp::Pow | BinOp::Rem | BinOp::IntDiv),
                            _ => false,
                        };
                    !dead
                });
                changed |= blk.insts.len() != before;
            }
            if !changed {
                break;
            }
        }
    }
}
