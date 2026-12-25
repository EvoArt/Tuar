//! Reverse mode: one function that runs the primal, then the adjoint code (`(f, ∇f)`).
//!
//! Layout of the generated function (`f` is the flattened primal):
//!
//! - **Forward sweep**: `f`'s own blocks, unchanged except that (a) a block with several
//!   predecessors gets a tag parameter (which incoming edge was taken) and pushes it onto the
//!   integer tape, (b) a block pushes the primal values its own adjoint code needs that are not
//!   otherwise available there (values computed in loops or branches), and (c) returns jump to
//!   a *turn* block instead.
//! - **Turn block**: allocates the adjoint state, seeds the adjoint of the returned value and
//!   jumps to the reverse of the block that returned.
//! - **Reverse blocks**: one per primal block. It pops the values its forward copy pushed,
//!   runs the adjoint of every active instruction last to first, then pops its tag and jumps,
//!   through an edge block that passes block-parameter adjoints to the edge's arguments, to the
//!   reverse of the predecessor actually taken. The reverse of the entry block returns
//!   `(f, ∇f)`.
//!
//! Adjoint state is explicit SSA threaded through the reverse blocks: a `Vector{Float64}` of
//! slots for scalar adjoints that cross blocks (adjoints local to one block stay SSA values),
//! and one shadow array per active array (per buffer: versions of an array updated in place
//! share it). Values are taken from their slot (and the slot is cleared, inside loops) when the
//! reverse sweep reaches their definition, so every iteration's values get their own adjoints.
use super::*;
use crate::rc;
use std::collections::HashSet;

pub fn reverse(it: &Interp, flat: &Flat, vjp: bool) -> IResult<Func> {
    let f = split_critical_edges(&flat.f);
    let dump = std::env::var("TUAR_AD_DUMP").is_ok();
    if dump {
        eprintln!("--- reverse of
{}", f.display(&|_| None));
    }
    let r = Rev::new(it, &f, &flat.t, vjp)?.run()?;
    if dump {
        eprintln!("--- reverse
{}", r.display(&|_| None));
    }
    Ok(r)
}

/// `f` with an empty block on every edge from a block with several successors to a block with
/// several predecessors, so every loop exit leads to a block of its own (`Lp`). Adds no values.
fn split_critical_edges(f: &Func) -> Func {
    let mut f = f.clone();
    let mut npreds = vec![0usize; f.blocks.len()];
    for &b in &f.rpo {
        for e in f.term(b).edges() {
            npreds[e.to as usize] += 1;
        }
    }
    let mut any = false;
    for b in f.rpo.clone() {
        let Some(Term::Br(..)) = &f.blocks[b as usize].term else { continue };
        for k in 0..2 {
            let mut t = f.blocks[b as usize].term.take().unwrap();
            let e = &mut t.edges_mut()[k];
            if npreds[e.to as usize] > 1 {
                let s = f.blocks.len() as B;
                f.blocks.push(Block { params: vec![], insts: vec![], term: Some(Term::Jump(Edge { to: e.to, args: std::mem::take(&mut e.args) })) });
                e.to = s;
                any = true;
            }
            f.blocks[b as usize].term = Some(t);
        }
    }
    if any {
        f.compute_rpo();
    }
    f
}

struct Rev<'a> {
    g: Gen<'a>,
    p: &'a Func,
    t: &'a Typed,
    cfg: Cfg,
    active: Vec<bool>,
    /// Blocks whose values reverse code may use directly: they run at most once, before the
    /// function returns.
    direct: Vec<bool>,
    /// Adjoint slot of each active scalar whose adjoint crosses blocks.
    slot: Vec<Option<i64>>,
    nslots: i64,
    /// Shadow class of each array value (versions of one buffer share one).
    class: Vec<Option<usize>>,
    /// Per class with an active member, its shadow (see `Shadow`).
    shads: Vec<Shadow>,
    /// Shadow index of each class (`None`: no active member).
    shadow_of: Vec<Option<usize>>,
    /// In-place updates that copy (the old version is used afterwards).
    copying: HashSet<V>,
    /// Elements read from arrays whose buffer is never updated (`a[i]` of a parameter or data):
    /// the reverse sweep reads them again instead of saving them.
    reloads: HashMap<V, (V, Vec<V>)>,
    /// Counted loops, whose counter the reverse sweep recomputes.
    loops: Vec<Lp>,
    /// The loop each header block heads.
    loop_of: Vec<Option<usize>>,
    /// The loop whose counter each value is.
    iv_of: HashMap<V, usize>,
    /// Cheap scalar operations the reverse sweep may recompute instead of taping their results
    /// (`free`): `+ - *` (and `/` of floats), negation, comparisons, `!`, type assertions.
    cheap_defs: HashMap<V, Op>,
    /// Join blocks entered from the two arms of one branch whose condition the reverse sweep can
    /// recompute (`free`): the condition and the index of the predecessor its `true` arm reaches.
    /// They have no tag.
    join_cond: Vec<Option<(V, usize)>>,
    /// Per exit edge of counted loops: the loops it leaves, outermost first.
    exits: HashMap<(B, usize), Vec<usize>>,
    vjp: bool,
    // state while generating a reverse block
    /// Adjoints of the scalars whose adjoints cross blocks (`slot`).
    slots: Vec<V>,
    /// Per counted loop: its counter in the iteration being reversed, and its start value when
    /// that is not available otherwise (`Lp::start_free`).
    riv: Vec<V>,
    rst: Vec<V>,
    sh: Vec<V>,
    local: HashMap<V, V>,
    cur_c: B,
    prims: HashMap<V, V>,
    /// Per primal block: (primal value, its stand-in in the reverse block) saved on the tape.
    saved: Vec<Vec<(V, V)>>,
    /// Dimensions of arrays (`prim_dims`), as `prims`.
    pdims: HashMap<V, Vec<V>>,
    /// The broadcast being differentiated has two or more array operands, so an operand may
    /// be smaller than the result (a length-1 vector, a row or a column): its adjoint is summed
    /// down to its shape (`_unbcast`, the identity when the shapes agree).
    widen: bool,
}

/// The adjoint of a shadow class. A class all of whose arrays are created (by an operation other
/// than an in-place update) in direct blocks has a fixed shape: its shadow starts as zeros shaped
/// like `rep` in the turn block. Otherwise the class is `dynamic` (an array created in a loop or a
/// branch, or a loop-carried array replaced each iteration): its shadow starts empty (meaning
/// zero), contributions are added with `_accum`, a rule reading it first makes it zeros of the
/// right shape (`_ensure`), and the rule of a creating operation empties it again, as `take` clears
/// a scalar's adjoint.
struct Shadow {
    rep: Option<V>,
    kind: Kind,
    dynamic: bool,
}

/// A counted loop: the header `h` has one entry edge and one back edge, a parameter `iv` that
/// the back edge advances by the constant `step` and that the entry edge starts at `start`,
/// every exit edge leads to a block with no other predecessor, and nothing in the loop
/// returns. The forward sweep records neither the counter nor which edge entered the header:
/// the reverse sweep pops the counter's final value when it re-enters the loop through an
/// exit, steps it back on each back edge, and leaves through the entry edge when it equals
/// `start` again.
struct Lp {
    h: B,
    iv: V,
    step: i64,
    start: V,
    /// Indices of the entry and back edges in `Cfg::preds[h]`.
    entry: usize,
    back: usize,
    body: Vec<bool>,
    /// `start` can be recomputed at the header in the reverse sweep; otherwise each exit also
    /// records it.
    start_free: bool,
}

fn find(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    x
}

impl<'a> Rev<'a> {
    fn new(it: &'a Interp, p: &'a Func, t: &'a Typed, vjp: bool) -> IResult<Rev<'a>> {
        let n = p.nvals as usize;
        let x = p.blocks[0].params[0];
        let active = activity(p, &t.tys, &[x]);
        let cfg = Cfg::of(p);
        let rets: Vec<B> = p.rpo.iter().copied().filter(|b| matches!(p.term(*b), Term::Ret(..))).collect();
        let nb = p.blocks.len();
        let direct: Vec<bool> = (0..nb as B).map(|b| cfg.idom[b as usize] != u32::MAX && !cfg.in_cycle[b as usize] && rets.iter().all(|r| cfg.dominates(b, *r))).collect();
        let kind = |v: V| match t.tys.get(v as usize) {
            Some(Ty::K(k)) => Some(*k),
            _ => None,
        };
        // adjoints local to the defining block: an instruction's result used only by
        // instructions of its own block
        let mut local_ok = vec![true; n];
        for &b in &p.rpo {
            let blk = &p.blocks[b as usize];
            for pv in &blk.params {
                local_ok[*pv as usize] = false;
            }
            for inst in &blk.insts {
                for o in inst.op.operands() {
                    if cfg.def[o as usize] != b {
                        local_ok[o as usize] = false;
                    }
                }
            }
            for u in p.term(b).uses() {
                local_ok[u as usize] = false;
            }
            for e in p.term(b).edges() {
                for a in &e.args {
                    local_ok[*a as usize] = false;
                }
            }
        }
        let mut slot = vec![None; n];
        let mut nslots = 0;
        for v in 0..n {
            if active[v] && kind(v as V) == Some(Kind::Float) && !local_ok[v] {
                slot[v] = Some(nslots);
                nslots += 1;
            }
        }
        // shadow classes: in-place updates whose old version dies, type assertions, block
        // arguments whose live range does not overlap the parameter's
        let live_in = rc::live_in(p);
        let mut copying = HashSet::new();
        let mut parent: Vec<usize> = (0..n).collect();
        // the arrays live just after each array's definition
        let mut live_after: HashMap<V, Vec<V>> = HashMap::new();
        let mut joins: Vec<(V, V)> = Vec::new();
        for &b in &p.rpo {
            for pv in &p.blocks[b as usize].params {
                if is_arr(kind(*pv)) {
                    live_after.insert(*pv, live_in[b as usize].iter().filter(|u| u != pv && is_arr(kind(*u))).collect());
                }
            }
            let mut live = rc::Set::new(p.nvals);
            for e in p.term(b).edges() {
                live.union(&live_in[e.to as usize]);
                for a in &e.args {
                    live.add(*a);
                }
            }
            for u in p.term(b).uses() {
                live.add(u);
            }
            for inst in p.blocks[b as usize].insts.iter().rev() {
                if is_arr(kind(inst.dst)) {
                    live_after.insert(inst.dst, live.iter().filter(|u| *u != inst.dst && is_arr(kind(*u))).collect());
                }
                live.del(inst.dst);
                match &inst.op {
                    Op::SetIndex(a, ..) | Op::SetElt(a, ..) if is_arr(kind(inst.dst)) => {
                        if live.has(*a) {
                            copying.insert(inst.dst);
                        } else {
                            let (x, y) = (find(&mut parent, *a as usize), find(&mut parent, inst.dst as usize));
                            parent[x] = y;
                        }
                    }
                    Op::TypeAssert(a, _) if is_arr(kind(inst.dst)) => {
                        let (x, y) = (find(&mut parent, *a as usize), find(&mut parent, inst.dst as usize));
                        parent[x] = y;
                    }
                    _ => {}
                }
                for o in inst.op.operands() {
                    live.add(o);
                }
            }
            for e in p.term(b).edges() {
                for (pv, a) in p.blocks[e.to as usize].params.iter().zip(&e.args) {
                    if is_arr(kind(*pv)) {
                        joins.push((*pv, *a));
                    }
                }
            }
        }
        // a parameter shares its argument's shadow unless both are live at once (the old value of a
        // loop-carried array read after the new one is computed): then the edge moves the
        // adjoint across (`split`)
        let mut split = HashSet::new();
        let arrays: Vec<V> = (0..n as V).filter(|v| is_arr(kind(*v)) && cfg.def[*v as usize] != u32::MAX).collect();
        for (pv, a) in joins {
            let (x, y) = (find(&mut parent, pv as usize), find(&mut parent, a as usize));
            if x == y {
                continue;
            }
            let mx: Vec<V> = arrays.iter().copied().filter(|v| find(&mut parent, *v as usize) == x).collect();
            let my: Vec<V> = arrays.iter().copied().filter(|v| find(&mut parent, *v as usize) == y).collect();
            let overlap = |p: &[V], q: &[V]| p.iter().any(|u| live_after.get(u).is_some_and(|l| l.iter().any(|w| q.contains(w))));
            if overlap(&mx, &my) || overlap(&my, &mx) {
                split.insert(pv);
            } else {
                parent[x] = y;
            }
        }
        let mut class = vec![None; n];
        let mut roots: HashMap<usize, usize> = HashMap::new();
        let mut members: Vec<Vec<V>> = Vec::new();
        for v in 0..n {
            if !is_arr(kind(v as V)) || cfg.def[v] == u32::MAX {
                continue;
            }
            let r = find(&mut parent, v);
            let c = *roots.entry(r).or_insert_with(|| {
                members.push(Vec::new());
                members.len() - 1
            });
            class[v] = Some(c);
            members[c].push(v as V);
        }
        // arrays created by an instruction (not an in-place update of the same buffer)
        let mut creating = HashSet::new();
        for &b in &p.rpo {
            for inst in &p.blocks[b as usize].insts {
                let update = match &inst.op {
                    Op::SetIndex(..) | Op::SetElt(..) => !copying.contains(&inst.dst),
                    Op::TypeAssert(..) => true,
                    _ => false,
                };
                if !update && is_arr(kind(inst.dst)) {
                    creating.insert(inst.dst);
                }
            }
        }
        // (a parameter that does not share its argument's shadow starts a new array)
        creating.extend(split.iter().copied());
        let mut shads = Vec::new();
        let mut shadow_of = vec![None; members.len()];
        for (c, ms) in members.iter().enumerate() {
            if !ms.iter().any(|v| active[*v as usize]) {
                continue;
            }
            let rep = ms.iter().copied().find(|v| direct[cfg.def[*v as usize] as usize]);
            let dynamic = rep.is_none() || ms.iter().any(|v| creating.contains(v) && !direct[cfg.def[*v as usize] as usize]);
            let Some(k) = kind(ms[0]) else { return bail("internal: shadow of an array of unknown kind") };
            if dynamic && !matches!(k, Kind::VecF | Kind::MatF) {
                let name = ms.iter().find_map(|v| p.var[*v as usize].clone()).map(|s| format!(" `{s}`")).unwrap_or_default();
                return bail(format!("the array{name} is created inside a loop or a branch and depends on x: not supported yet"));
            }
            shadow_of[c] = Some(shads.len());
            shads.push(Shadow { rep, kind: k, dynamic });
        }
        // arrays whose buffer nothing updates (in place or through an in-out call)
        let mut bufs = crate::build::Classes::of(p);
        let mut updated = HashSet::new();
        for &b in &p.rpo {
            for inst in &p.blocks[b as usize].insts {
                let a = match &inst.op {
                    Op::Call { args, inout: true, .. } => Some(args[0]),
                    Op::FinalAt(c, k) => p.blocks.iter().flat_map(|b| &b.insts).find(|i| i.dst == *c).and_then(|i| if let Op::Call { args, .. } = &i.op { args.get(*k as usize).copied() } else { None }),
                    op => op.updates(),
                };
                if let Some(a) = a {
                    updated.insert(bufs.find(a));
                }
            }
        }
        let mut reloads = HashMap::new();
        for &b in &p.rpo {
            for inst in &p.blocks[b as usize].insts {
                if let Op::Index(a, idx) | Op::Elt(a, idx) = &inst.op {
                    let d = cfg.def[*a as usize];
                    let arr = matches!(kind(*a), Some(Kind::VecF | Kind::MatF | Kind::VecI | Kind::VecB));
                    if arr && d != u32::MAX && direct[d as usize] && !updated.contains(&bufs.find(*a)) {
                        reloads.insert(inst.dst, (*a, idx.clone()));
                    }
                }
            }
        }
        // counted loops (headers in reverse postorder: outer loops first)
        let mut cheap_defs = HashMap::new();
        for &b in &p.rpo {
            for inst in &p.blocks[b as usize].insts {
                let cheap = match (&inst.op, kind(inst.dst)) {
                    (Op::Bin(BinOp::Add | BinOp::Sub | BinOp::Mul, ..), Some(Kind::Int | Kind::Float)) => true,
                    (Op::Bin(BinOp::Div, ..), Some(Kind::Float)) => true,
                    (Op::Bin(BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne, ..), Some(Kind::Bool)) => true,
                    (Op::Neg(_), Some(Kind::Int | Kind::Float)) | (Op::Not(_), Some(Kind::Bool)) => true,
                    (Op::TypeAssert(..), Some(Kind::Int | Kind::Float | Kind::Bool)) => true,
                    _ => false,
                };
                if cheap {
                    cheap_defs.insert(inst.dst, inst.op.clone());
                }
            }
        }
        let int_const = |v: V| match const_of(p, &cfg, v) {
            Some(Lit::Int(n)) => Some(n),
            _ => None,
        };
        let mut loops: Vec<Lp> = Vec::new();
        let mut loop_of = vec![None; nb];
        let mut iv_of = HashMap::new();
        let mut exits: HashMap<(B, usize), Vec<usize>> = HashMap::new();
        'headers: for &h in &p.rpo {
            let ps = &cfg.preds[h as usize];
            if ps.len() != 2 {
                continue;
            }
            let backs: Vec<usize> = (0..2).filter(|&k| cfg.dominates(h, ps[k].0)).collect();
            if backs.len() != 1 {
                continue;
            }
            let (back, entry) = (backs[0], 1 - backs[0]);
            let mut body = vec![false; nb];
            body[h as usize] = true;
            let mut stack = vec![ps[back].0];
            while let Some(x) = stack.pop() {
                if !body[x as usize] {
                    body[x as usize] = true;
                    stack.extend(cfg.preds[x as usize].iter().map(|e| e.0));
                }
            }
            let mut out = Vec::new();
            for &b in &p.rpo {
                if !body[b as usize] {
                    continue;
                }
                if matches!(p.term(b), Term::Ret(..)) {
                    continue 'headers;
                }
                for (ei, e) in p.term(b).edges().iter().enumerate() {
                    if !body[e.to as usize] {
                        if cfg.preds[e.to as usize].len() != 1 {
                            continue 'headers;
                        }
                        out.push((b, ei));
                    }
                }
            }
            let eargs = &p.term(ps[entry].0).edges()[ps[entry].1].args;
            let bargs = &p.term(ps[back].0).edges()[ps[back].1].args;
            let counter = p.blocks[h as usize].params.iter().enumerate().find_map(|(k, &iv)| {
                if kind(iv) != Some(Kind::Int) {
                    return None;
                }
                let step = match cheap_defs.get(&bargs[k]) {
                    Some(Op::Bin(BinOp::Add, a, c)) if *a == iv => int_const(*c),
                    Some(Op::Bin(BinOp::Add, c, a)) if *a == iv => int_const(*c),
                    Some(Op::Bin(BinOp::Sub, a, c)) if *a == iv => int_const(*c).and_then(|n| n.checked_neg()),
                    _ => None,
                }?;
                (step != 0).then_some((iv, step, eargs[k]))
            });
            let Some((iv, step, start)) = counter else { continue };
            let l = loops.len();
            loops.push(Lp { h, iv, step, start, entry, back, body, start_free: false });
            loop_of[h as usize] = Some(l);
            iv_of.insert(iv, l);
            for e in out {
                exits.entry(e).or_default().push(l);
            }
        }
        let nl = loops.len();
        let g = Gen::new(it, p.clone(), &t.tys);
        Ok(Rev {
            g,
            p,
            t,
            cfg,
            active,
            direct,
            slot,
            nslots,
            class,
            shads,
            shadow_of,
            copying,
            reloads,
            loops,
            loop_of,
            iv_of,
            cheap_defs,
            join_cond: vec![None; nb],
            exits,
            vjp,
            slots: vec![0; nslots as usize],
            riv: vec![0; nl],
            rst: vec![0; nl],
            sh: Vec::new(),
            local: HashMap::new(),
            cur_c: 0,
            prims: HashMap::new(),
            saved: vec![Vec::new(); nb],
            pdims: HashMap::new(),
            widen: false,
        })
    }

    fn pk(&self, v: V) -> Option<Kind> {
        match self.t.tys.get(v as usize) {
            Some(Ty::K(k)) => Some(*k),
            _ => None,
        }
    }

    fn act(&self, v: V) -> bool {
        self.active[v as usize]
    }

    fn name(&self, v: V) -> String {
        match &self.p.var[v as usize] {
            Some(s) if !s.starts_with('#') => format!(" `{s}`"),
            _ => String::new(),
        }
    }

    // ------------------------------------------------------------------------- adjoint state

    fn state(&self) -> Vec<V> {
        self.slots.iter().chain(&self.riv).chain(&self.rst).chain(&self.sh).copied().collect()
    }

    fn set_state(&mut self, vs: &[V]) {
        let (ns, nl) = (self.slots.len(), self.riv.len());
        self.slots = vs[..ns].to_vec();
        self.riv = vs[ns..ns + nl].to_vec();
        self.rst = vs[ns + nl..ns + 2 * nl].to_vec();
        self.sh = vs[ns + 2 * nl..].to_vec();
    }

    /// A block taking the adjoint state as parameters (those it only passes on are removed
    /// at the end, `prune_params`).
    fn rblock(&mut self) -> B {
        let b = self.g.block();
        for _ in 0..self.nslots {
            self.g.param(b, Some(Kind::Float));
        }
        for _ in 0..2 * self.loops.len() {
            self.g.param(b, Some(Kind::Int));
        }
        for i in 0..self.shads.len() {
            let k = self.shads[i].kind;
            self.g.param(b, Some(k));
        }
        b
    }

    fn enter(&mut self, b: B) {
        self.g.cur = b;
        let ps = self.g.f.blocks[b as usize].params.clone();
        self.set_state(&ps);
    }

    fn jump_state(&mut self, to: B) {
        let s = self.state();
        self.g.jump(to, s);
    }

    fn shadow_index(&self, v: V) -> IResult<usize> {
        match self.class[v as usize].and_then(|c| self.shadow_of[c]) {
            Some(i) => Ok(i),
            None => bail(format!("internal: no shadow for{}", self.name(v))),
        }
    }

    /// The adjoint of scalar `v` at its definition (`None`: zero); it is cleared for the next
    /// iteration of a loop.
    fn take(&mut self, v: V) -> Option<V> {
        match self.slot[v as usize] {
            Some(s) => {
                let a = self.slots[s as usize];
                if self.cfg.in_cycle[self.cfg.def[v as usize] as usize] {
                    self.slots[s as usize] = self.g.fc(0.0);
                }
                Some(a)
            }
            None => self.local.remove(&v),
        }
    }

    /// Accumulate `c` into the adjoint of scalar `v`.
    fn add(&mut self, v: V, c: V) -> IResult<()> {
        if !self.act(v) {
            return Ok(());
        }
        if self.pk(v) != Some(Kind::Float) {
            return bail(format!("internal: scalar adjoint of {:?}", self.pk(v)));
        }
        match self.slot[v as usize] {
            Some(s) => {
                let a = self.slots[s as usize];
                self.slots[s as usize] = self.g.bin(BinOp::Add, a, c)?;
            }
            None => {
                let n = match self.local.get(&v) {
                    Some(l) => self.g.bin(BinOp::Add, *l, c)?,
                    None => c,
                };
                self.local.insert(v, n);
            }
        }
        Ok(())
    }

    /// The adjoint of array `v`, zeros if it is zero (a dynamic shadow is empty then).
    fn shadow(&mut self, v: V) -> IResult<V> {
        let i = self.shadow_index(v)?;
        if self.shads[i].dynamic {
            let mut args = vec![self.sh[i]];
            args.extend(self.prim_dims(v)?);
            self.sh[i] = self.g.call("_ensure", args, self.shads[i].kind)?;
        }
        Ok(self.sh[i])
    }

    /// An empty (zero) dynamic shadow.
    fn empty_shadow(&mut self, i: usize) -> IResult<V> {
        match self.shads[i].kind {
            Kind::VecF => self.g.call("_aemptyv", vec![], Kind::VecF),
            k => self.g.call("_aemptym", vec![], k),
        }
    }

    /// Reverse code reached an array of `v`'s class that does not depend on x (the zeros a loop
    /// starts from): the class's adjoint ends here. In a loop the shadow is used again, for the
    /// array of the iteration before, and must start from zero.
    fn drop_shadow(&mut self, v: V, def: B) -> IResult<()> {
        if def == u32::MAX || self.direct[def as usize] && self.direct[self.cur_c as usize] {
            return Ok(());
        }
        let i = self.shadow_index(v)?;
        self.sh[i] = if self.shads[i].dynamic {
            self.empty_shadow(i)?
        } else {
            let z = self.g.fc(0.0);
            self.g.fill_like(self.sh[i], z)?
        };
        Ok(())
    }

    /// Accumulate the array `c` (shaped like `v`) into the shadow of array `v`.
    fn add_arr(&mut self, v: V, c: V) -> IResult<()> {
        if !self.act(v) {
            return Ok(());
        }
        // the adjoint of an ordinary array that was used with ones on the GPU
        let c = match (self.g.kind(c), self.pk(v)) {
            (Some(k), Some(p)) if k.on_gpu() && !p.on_gpu() => self.g.call("cpu", vec![c], k.as_cpu())?,
            // (and the other way, for `cpu(x)`)
            (Some(k), Some(p)) if k.is_array() && !k.on_gpu() && p.on_gpu() => self.g.call("gpu", vec![c], k.as_gpu().unwrap())?,
            _ => c,
        };
        let i = self.shadow_index(v)?;
        self.sh[i] = if self.shads[i].dynamic && !is_arr(self.g.kind(c)) {
            // a number added to every element (`sum`)
            let s = self.shadow(v)?;
            self.g.ew(BinOp::Add, s, c)?
        } else if self.shads[i].dynamic {
            let k = self.shads[i].kind;
            self.g.call("_accum", vec![self.sh[i], c], k)?
        } else {
            self.g.ew(BinOp::Add, self.sh[i], c)?
        };
        Ok(())
    }

    /// Accumulate a contribution to array or scalar `v`: an array contribution to a scalar (a
    /// scalar broadcast against arrays) is summed.
    fn contrib(&mut self, v: V, c: V) -> IResult<()> {
        if !self.act(v) {
            return Ok(());
        }
        match (is_arr(self.pk(v)), is_arr(self.g.kind(c))) {
            // an operand smaller than the result (`v .+ M`, `v' .* M`, `[a] .* v`): sums over
            // the dimensions it was extended along
            (true, true) if self.widen || self.pk(v) != self.g.kind(c) => {
                // (the shadow has the operand's shape and, unlike the operand, is always at hand)
                let sv = self.shadow(v)?;
                let k = self.pk(v).unwrap();
                let r = self.g.call("_unbcast", vec![c, sv], k)?;
                self.add_arr(v, r)
            }
            (true, _) => self.add_arr(v, c),
            (false, true) => {
                let s = self.g.call("sum", vec![c], Kind::Float)?;
                self.add(v, s)
            }
            (false, false) => self.add(v, c),
        }
    }

    /// Accumulate the scalar `c` into element `idx` of the shadow of `v`.
    fn add_elt(&mut self, v: V, idx: Vec<V>, c: V) -> IResult<()> {
        if !self.act(v) {
            return Ok(());
        }
        let i = self.shadow_index(v)?;
        let s = self.shadow(v)?;
        let k = self.g.kind(s);
        let e = self.g.emit(Op::Elt(s, idx.clone()), Some(Kind::Float));
        let e2 = self.g.bin(BinOp::Add, e, c)?;
        self.sh[i] = self.g.emit(Op::SetElt(s, idx, e2), k);
        Ok(())
    }

    /// The primal value `u` in the reverse block being generated: itself if it is computed
    /// once before the turn, a constant copied, or else a value saved on the tape by the forward
    /// copy of the block.
    fn prim(&mut self, u: V) -> IResult<V> {
        if let Some(v) = self.prims.get(&u) {
            return Ok(*v);
        }
        if let Some(l) = const_of(self.p, &self.cfg, u) {
            let k = self.pk(u);
            let v = self.g.emit(Op::Const(l), k);
            self.prims.insert(u, v);
            return Ok(v);
        }
        if let Some((a, idx)) = self.reloads.get(&u).cloned() {
            // the forward sweep checked the indices
            let ix = self.prims_of(&idx)?;
            let v = self.g.emit(Op::Elt(a, ix), self.pk(u));
            self.prims.insert(u, v);
            return Ok(v);
        }
        let d = self.cfg.def[u as usize];
        if d != u32::MAX && self.direct[d as usize] {
            return Ok(u);
        }
        if self.free(u) {
            // a loop counter, or cheap arithmetic on counters and available values
            let v = match self.iv_of.get(&u) {
                Some(&l) => self.riv[l],
                None => match self.cheap_defs.get(&u).cloned() {
                    Some(Op::Bin(op, a, b)) => {
                        let pa = self.prim(a)?;
                        let pb = self.prim(b)?;
                        self.g.bin(op, pa, pb)?
                    }
                    Some(Op::Neg(a)) => {
                        let pa = self.prim(a)?;
                        self.g.neg(pa)?
                    }
                    Some(Op::Not(a)) => {
                        let pa = self.prim(a)?;
                        self.g.emit(Op::Not(pa), Some(Kind::Bool))
                    }
                    Some(Op::TypeAssert(a, _)) => self.prim(a)?,
                    _ => return bail("internal: recomputing a value"),
                },
            };
            self.prims.insert(u, v);
            return Ok(v);
        }
        let k = self.pk(u);
        if !matches!(k, Some(Kind::Float | Kind::Int | Kind::Bool | Kind::VecF | Kind::MatF)) {
            let what = k.map_or("value", |k| k.name());
            return bail(format!("the derivative needs the {what}{} computed inside a loop or a branch: not supported yet", self.name(u)));
        }
        let v = self.g.new_val(k);
        self.saved[self.cur_c as usize].push((u, v));
        self.prims.insert(u, v);
        Ok(v)
    }

    /// The dimensions of the array `u` in the reverse block being generated: computed there if `u`
    /// is at hand without the tape, else computed by the forward copy of the block and saved.
    fn prim_dims(&mut self, u: V) -> IResult<Vec<V>> {
        if let Some(ds) = self.pdims.get(&u) {
            return Ok(ds.clone());
        }
        let ds = if self.prims.contains_key(&u) || self.free(u) {
            let pu = self.prim(u)?;
            self.g.dims(pu)?
        } else {
            // (appended to the forward block, before the tape's pushes)
            let (cur, line) = (self.g.cur, self.g.line);
            self.g.cur = self.cur_c;
            self.g.line = self.p.blocks[self.cur_c as usize].insts.last().map_or(0, |i| i.line);
            let fds = self.g.dims(u)?;
            self.g.cur = cur;
            self.g.line = line;
            let mut ds = Vec::new();
            for fd in fds {
                let v = self.g.new_val(Some(Kind::Int));
                self.saved[self.cur_c as usize].push((fd, v));
                ds.push(v);
            }
            ds
        };
        self.pdims.insert(u, ds.clone());
        Ok(ds)
    }

    fn prims_of(&mut self, us: &[V]) -> IResult<Vec<V>> {
        us.iter().map(|u| self.prim(*u)).collect()
    }

    /// Can the reverse block of `cur_c` have the primal value `u` without the tape: a constant, a
    /// value computed once before the turn, the counter of a loop containing `cur_c`, or integer
    /// arithmetic on such values? (Its operands' latest values are the ones `u` was computed
    /// from: `u`'s block dominates `cur_c`, and theirs dominate `u`'s.)
    fn free(&self, u: V) -> bool {
        let mut budget = 8;
        self.free_in(u, &mut budget)
    }

    /// `free`, recomputing at most `budget` operations.
    fn free_in(&self, u: V, budget: &mut u32) -> bool {
        if const_of(self.p, &self.cfg, u).is_some() {
            return true;
        }
        let d = self.cfg.def[u as usize];
        if d == u32::MAX {
            return false;
        }
        if self.direct[d as usize] {
            return true;
        }
        if let Some(&l) = self.iv_of.get(&u) {
            return self.loops[l].body[self.cur_c as usize];
        }
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        if let Some((_, idx)) = self.reloads.get(&u) {
            return idx.iter().all(|i| self.free_in(*i, budget));
        }
        match self.cheap_defs.get(&u) {
            Some(Op::Bin(_, a, b)) => self.free_in(*a, budget) && self.free_in(*b, budget),
            Some(Op::Neg(a) | Op::Not(a) | Op::TypeAssert(a, _)) => self.free_in(*a, budget),
            _ => false,
        }
    }

    // ------------------------------------------------------------------------- the function

    fn run(mut self) -> IResult<Func> {
        let p = self.p;
        let nb = p.blocks.len();
        let rets: Vec<(B, V)> = p
            .rpo
            .iter()
            .filter_map(|b| match p.term(*b) {
                Term::Ret(v, _) => Some((*b, *v)),
                _ => None,
            })
            .collect();
        let ret_kind = self.t.ret;
        let ret_k = match ret_kind {
            Ty::K(k) => k,
            Ty::Bottom => return bail("the function never returns"),
        };
        // counted loops whose start the reverse sweep can recompute at the header
        for l in 0..self.loops.len() {
            self.cur_c = self.loops[l].h;
            self.loops[l].start_free = self.free(self.loops[l].start);
        }
        // joins of the two arms of a branch whose condition the reverse sweep can recompute: the
        // last execution of the branch block decides the arm (each arm's first block has the
        // branch as its only predecessor, critical edges being split, and dominates the
        // predecessor of the join it reaches)
        for &d in &p.rpo {
            let ps = self.cfg.preds[d as usize].clone();
            if ps.len() != 2 || self.loop_of[d as usize].is_some() {
                continue;
            }
            let c = self.cfg.idom[d as usize];
            if c == u32::MAX {
                continue;
            }
            let Term::Br(cond, et, ef) = p.term(c) else { continue };
            let (t, f, cond) = (et.to, ef.to, *cond);
            if t == f {
                continue;
            }
            let dom = |a: B, b: B| self.cfg.dominates(a, b);
            let ti = if dom(t, ps[0].0) && dom(f, ps[1].0) {
                0
            } else if dom(t, ps[1].0) && dom(f, ps[0].0) {
                1
            } else {
                continue;
            };
            self.cur_c = d;
            if self.free(cond) {
                self.join_cond[d as usize] = Some((cond, ti));
            }
        }
        // forward sweep: tags of blocks with several predecessors (not counted-loop headers)
        for &d in &p.rpo {
            if self.cfg.preds[d as usize].len() < 2 || self.loop_of[d as usize].is_some() || self.join_cond[d as usize].is_some() {
                continue;
            }
            let tp = self.g.param(d, Some(Kind::Int));
            for (k, &(c, ei)) in self.cfg.preds[d as usize].clone().iter().enumerate() {
                self.g.cur = c;
                let kv = self.g.ic(k as i64);
                let t = self.g.f.blocks[c as usize].term.as_mut().expect("terminator");
                t.edges_mut()[ei].args.push(kv);
            }
            let pv = self.g.new_val(Some(Kind::Nothing));
            self.g.f.blocks[d as usize].insts.insert(0, Inst::new(pv, Op::Push(tp), p.blocks[d as usize].insts.first().map_or(0, |i| i.line)));
        }
        // the exit of a counted loop records the counter (and the start) for the reverse sweep:
        // first thing in the exit's target, popped by the edge block after its reverse block
        for (&(c, ei), ls) in &self.exits {
            let d = p.term(c).edges()[ei].to;
            let line = p.blocks[d as usize].insts.first().map_or(0, |i| i.line);
            let mut pushes = Vec::new();
            for &l in ls {
                let lp = &self.loops[l];
                pushes.push(lp.iv);
                if !lp.start_free {
                    pushes.push(lp.start);
                }
            }
            for (k, u) in pushes.into_iter().enumerate() {
                let pv = self.g.new_val(Some(Kind::Nothing));
                self.g.f.blocks[d as usize].insts.insert(k, Inst::new(pv, Op::Push(u), line));
            }
        }
        // returns jump to the turn block
        let turn = self.g.block();
        let y = self.g.param(turn, Some(ret_k));
        let rtag = if rets.len() > 1 { Some(self.g.param(turn, Some(Kind::Int))) } else { None };
        for (k, &(b, v)) in rets.iter().enumerate() {
            self.g.cur = b;
            let mut args = vec![v];
            if rtag.is_some() {
                args.push(self.g.ic(k as i64));
            }
            self.g.jump(turn, args);
        }
        let seed = if self.vjp {
            let w = self.g.new_val(Some(ret_k));
            self.g.f.blocks[0].params.insert(1, w);
            Some(w)
        } else {
            None
        };
        // reverse blocks and edge blocks
        let mut rb: Vec<Option<B>> = vec![None; nb];
        for &c in &p.rpo {
            if !matches!(p.term(c), Term::Unreachable) {
                rb[c as usize] = Some(self.rblock());
            }
        }
        let mut re: HashMap<(B, usize), B> = HashMap::new();
        for &d in &p.rpo {
            if rb[d as usize].is_none() {
                continue;
            }
            for (c, ei) in self.cfg.preds[d as usize].clone() {
                let b = self.rblock();
                re.insert((c, ei), b);
            }
        }
        let done = self.rblock();
        // turn: allocate the adjoint state, seed, go to the reverse of the returning block
        self.g.cur = turn;
        self.g.line = p.blocks[0].insts.first().map_or(0, |i| i.line);
        let z = self.g.fc(0.0);
        self.slots = vec![z; self.nslots as usize];
        let zi = self.g.ic(0);
        self.riv = vec![zi; self.loops.len()];
        self.rst = vec![zi; self.loops.len()];
        self.sh.clear();
        for i in 0..self.shads.len() {
            let s = match self.shads[i].rep {
                Some(r) if !self.shads[i].dynamic => {
                    let z = self.g.fc(0.0);
                    self.g.fill_like(r, z)?
                }
                _ => self.empty_shadow(i)?,
            };
            self.sh.push(s);
        }
        let start = self.state();
        for (k, &(b, v)) in rets.iter().enumerate() {
            if k + 1 < rets.len() {
                let kv = self.g.ic(k as i64);
                let c = self.g.bin(BinOp::Eq, rtag.unwrap(), kv)?;
                let yes = self.g.block();
                let no = self.g.block();
                self.g.set_term(Term::Br(c, Edge { to: yes, args: vec![] }, Edge { to: no, args: vec![] }));
                self.g.cur = yes;
                self.seed(v, seed)?;
                self.jump_state(rb[b as usize].unwrap());
                self.g.cur = no;
                self.set_state(&start);
            } else {
                self.seed(v, seed)?;
                self.jump_state(rb[b as usize].unwrap());
            }
        }
        // the reverse of each block
        for &c in &p.rpo {
            let Some(r) = rb[c as usize] else { continue };
            self.enter(r);
            self.local.clear();
            self.prims.clear();
            self.pdims.clear();
            self.cur_c = c;
            for inst in p.blocks[c as usize].insts.iter().rev() {
                self.rule(inst)?;
            }
            let preds = self.cfg.preds[c as usize].clone();
            if let Some(l) = self.loop_of[c as usize] {
                // entered through the entry edge iff the counter is back at its start
                let (start, start_free, entry, back) = {
                    let lp = &self.loops[l];
                    (lp.start, lp.start_free, lp.entry, lp.back)
                };
                let st = if start_free { self.prim(start)? } else { self.rst[l] };
                let cnd = self.g.bin(BinOp::Eq, self.riv[l], st)?;
                let yes = self.g.block();
                let no = self.g.block();
                self.g.set_term(Term::Br(cnd, Edge { to: yes, args: vec![] }, Edge { to: no, args: vec![] }));
                self.g.cur = yes;
                self.jump_state(re[&preds[entry]]);
                self.g.cur = no;
                self.jump_state(re[&preds[back]]);
                continue;
            }
            if let Some((cond, ti)) = self.join_cond[c as usize] {
                // the arm the branch took last
                let pc = self.prim(cond)?;
                let yes = self.g.block();
                let no = self.g.block();
                self.g.set_term(Term::Br(pc, Edge { to: yes, args: vec![] }, Edge { to: no, args: vec![] }));
                self.g.cur = yes;
                self.jump_state(re[&preds[ti]]);
                self.g.cur = no;
                self.jump_state(re[&preds[1 - ti]]);
                continue;
            }
            match preds.len() {
                _ if c == 0 => self.jump_state(done),
                0 => self.g.set_term(Term::Unreachable),
                1 => {
                    let to = re[&preds[0]];
                    self.jump_state(to);
                }
                n => {
                    let tag = self.g.emit(Op::Pop(Kind::Int), Some(Kind::Int));
                    for (k, e) in preds.iter().enumerate() {
                        let to = re[e];
                        if k + 1 < n {
                            let kv = self.g.ic(k as i64);
                            let cnd = self.g.bin(BinOp::Eq, tag, kv)?;
                            // arrays go along jumps only (`rc.rs` counts references there)
                            let yes = self.g.block();
                            let no = self.g.block();
                            self.g.set_term(Term::Br(cnd, Edge { to: yes, args: vec![] }, Edge { to: no, args: vec![] }));
                            self.g.cur = yes;
                            self.jump_state(to);
                            self.g.cur = no;
                        } else {
                            self.jump_state(to);
                        }
                    }
                }
            }
        }
        // edge blocks: block-parameter adjoints flow to the edge's arguments
        for (&(c, ei), &b) in &re {
            self.enter(b);
            self.prims.clear();
            self.pdims.clear();
            let e = p.term(c).edges()[ei].clone();
            // (all at once: in `a, b = b, a` an argument is another parameter's old value, so
            // every adjoint is read before any is added to)
            let mut moves: Vec<(V, V)> = Vec::new();
            for (pv, a) in p.blocks[e.to as usize].params.iter().zip(&e.args) {
                if !self.act(*pv) {
                    continue;
                }
                if is_arr(self.pk(*pv)) {
                    if self.class[*pv as usize] != self.class[*a as usize] {
                        // the parameter's adjoint goes to the argument
                        let i = self.shadow_index(*pv)?;
                        let s = self.sh[i];
                        if self.shads[i].dynamic {
                            self.sh[i] = self.empty_shadow(i)?;
                        }
                        if self.act(*a) {
                            moves.push((*a, s));
                        }
                    } else if !self.act(*a) {
                        self.cur_c = c;
                        self.drop_shadow(*pv, self.cfg.def[*a as usize])?;
                    }
                    continue;
                }
                if let Some(v) = self.take(*pv) {
                    moves.push((*a, v));
                }
            }
            for (a, s) in moves {
                if !is_arr(self.pk(a)) {
                    self.add(a, s)?;
                    continue;
                }
                let j = self.shadow_index(a)?;
                self.sh[j] = if self.shads[j].dynamic {
                    let k = self.shads[j].kind;
                    self.g.call("_accum", vec![self.sh[j], s], k)?
                } else {
                    let ds = self.g.dims(self.sh[j])?;
                    let mut args = vec![s];
                    args.extend(ds);
                    let k = self.shads[j].kind;
                    let s = self.g.call("_ensure", args, k)?;
                    self.g.ew(BinOp::Add, self.sh[j], s)?
                };
            }
            if let Some(l) = self.loop_of[e.to as usize] {
                // back edge: the previous iteration's counter
                if self.cfg.preds[e.to as usize][self.loops[l].back] == (c, ei) {
                    let s = self.g.ic(self.loops[l].step);
                    self.riv[l] = self.g.bin(BinOp::Sub, self.riv[l], s)?;
                }
            }
            if let Some(ls) = self.exits.get(&(c, ei)).cloned() {
                // re-entering counted loops through their exit: the recorded counters
                for &l in ls.iter().rev() {
                    if !self.loops[l].start_free {
                        self.rst[l] = self.g.emit(Op::Pop(Kind::Int), Some(Kind::Int));
                    }
                    self.riv[l] = self.g.emit(Op::Pop(Kind::Int), Some(Kind::Int));
                }
            }
            self.jump_state(rb[c as usize].unwrap());
        }
        // done: (f, ∇f)
        self.enter(done);
        self.prims.clear();
        self.pdims.clear();
        let x = p.blocks[0].params[0];
        let grad = match self.pk(x) {
            Some(Kind::Float) => match (self.act(x), self.slot[x as usize]) {
                (true, Some(s)) => self.slots[s as usize],
                _ => self.g.fc(0.0),
            },
            _ if self.act(x) => self.shadow(x)?,
            _ => self.g.zero_like(x)?,
        };
        let gk = self.g.kind(grad);
        let tk = tuar_vm::tier::tuple_kind(&[ret_k, gk.unwrap_or(Kind::Float)]);
        let r = self.g.emit(Op::MkTuple(vec![y, grad]), Some(tk));
        self.g.set_term(Term::Ret(r, vec![]));
        // the tape: each forward block pushes what its reverse block pops
        for c in 0..nb {
            let saved = std::mem::take(&mut self.saved[c]);
            if saved.is_empty() {
                continue;
            }
            let line = p.blocks[c].insts.last().map_or(0, |i| i.line);
            for (u, _) in &saved {
                let pv = self.g.new_val(Some(Kind::Nothing));
                let op = if is_arr(self.g.kind(*u)) { self.rt_op("_tpush", vec![*u])? } else { Op::Push(*u) };
                self.g.f.blocks[c].insts.push(Inst::new(pv, op, line));
            }
            let r = rb[c].expect("reverse block of a block with saved values");
            let mut pops = Vec::new();
            for (u, v) in saved.iter().rev() {
                let op = match self.g.kind(*u) {
                    Some(Kind::VecF) => self.rt_op("_tpopv", vec![])?,
                    Some(Kind::MatF) => self.rt_op("_tpopm", vec![])?,
                    Some(k) => Op::Pop(k),
                    None => return bail("internal: saving a value of unknown kind"),
                };
                pops.push(Inst::new(*v, op, line));
            }
            let blk = &mut self.g.f.blocks[r as usize];
            let rest = std::mem::take(&mut blk.insts);
            blk.insts = pops;
            blk.insts.extend(rest);
        }
        let kinds = std::mem::take(&mut self.g.kinds);
        let mut f = super::fold_adjoints(self.g.finish(), &|v| kinds.get(v as usize) == Some(&Some(Kind::Float)));
        prune_params(&mut f);
        f.updated = crate::build::updated_params(&f);
        Ok(f)
    }

    /// A call of the runtime function `name` (for instructions placed by hand).
    fn rt_op(&mut self, name: &str, args: Vec<V>) -> IResult<Op> {
        let f = self.g.func(name)?;
        let site = self.g.f.ncalls;
        self.g.f.ncalls += 1;
        Ok(Op::Call { f, name: Rc::from(name), args, site, inout: false })
    }

    /// Seed the adjoint of the returned value: 1 (gradient) or the cotangent `w` (vjp).
    fn seed(&mut self, v: V, w: Option<V>) -> IResult<()> {
        if !self.act(v) {
            return Ok(());
        }
        if is_arr(self.pk(v)) {
            let w = w.ok_or_else(|| infer::Bail("internal: array result without a cotangent".into()))?;
            return self.add_arr(v, w);
        }
        let s = match w {
            Some(w) => w,
            None => self.g.fc(1.0),
        };
        self.add(v, s)
    }

    // ------------------------------------------------------------------------- rules

    fn rule(&mut self, inst: &Inst) -> IResult<()> {
        let d = inst.dst;
        if !self.act(d) {
            return Ok(());
        }
        self.g.line = inst.line;
        let kd = self.pk(d);
        if is_arr(kd) {
            self.rule_arr(inst)?;
            // written into an array that does not depend on x: what is left is that array's
            // adjoint, which nothing takes
            if let Some(a) = inst.op.updates().filter(|a| !self.act(*a) && !self.copying.contains(&d)) {
                self.drop_shadow(d, self.cfg.def[a as usize])?;
            }
            return Ok(());
        }
        if kd != Some(Kind::Float) {
            return bail(format!("{} gives a {}{} that depends on x: not supported yet", op_desc(&inst.op), kd.map_or("value", |k| k.name()), self.name(d)));
        }
        let Some(gy) = self.take(d) else { return Ok(()) };
        match &inst.op {
            Op::Bin(op, a, b) => self.rule_bin(*op, *a, *b, d, gy),
            Op::Neg(a) => {
                let n = self.g.neg(gy)?;
                self.add(*a, n)
            }
            Op::TypeAssert(a, _) => self.add(*a, gy),
            Op::Select(c, a, b) => {
                let pc = self.prim(*c)?;
                let z = self.g.fc(0.0);
                if self.act(*a) {
                    let s = self.g.emit(Op::Select(pc, gy, z), Some(Kind::Float));
                    self.add(*a, s)?;
                }
                if self.act(*b) {
                    let s = self.g.emit(Op::Select(pc, z, gy), Some(Kind::Float));
                    self.add(*b, s)?;
                }
                Ok(())
            }
            Op::Call { args, .. } => self.rule_call(inst, args, gy),
            Op::Bcast { f, op, args } => self.rule_bcast(d, f, *op, args, gy),
            Op::Index(a, idx) | Op::Elt(a, idx) if is_arr(self.pk(*a)) => {
                let ix = self.prims_of(idx)?;
                self.add_elt(*a, ix, gy)
            }
            op => bail(format!("no derivative rule for {}", op_desc(op))),
        }
    }

    fn rule_bin(&mut self, op: BinOp, a: V, b: V, d: V, gy: V) -> IResult<()> {
        match op {
            BinOp::Add => {
                self.add(a, gy)?;
                self.add(b, gy)
            }
            BinOp::Sub => {
                self.add(a, gy)?;
                if self.act(b) {
                    let n = self.g.neg(gy)?;
                    self.add(b, n)?;
                }
                Ok(())
            }
            BinOp::Mul => {
                if self.act(a) {
                    let pb = self.prim(b)?;
                    let t = self.g.bin(BinOp::Mul, gy, pb)?;
                    self.add(a, t)?;
                }
                if self.act(b) {
                    let pa = self.prim(a)?;
                    let t = self.g.bin(BinOp::Mul, gy, pa)?;
                    self.add(b, t)?;
                }
                Ok(())
            }
            BinOp::Div => {
                let pb = self.prim(b)?;
                let t = self.g.bin(BinOp::Div, gy, pb)?;
                self.add(a, t)?;
                if self.act(b) {
                    // d(a/b)/db = -y/b
                    let y = self.prim(d)?;
                    let u = self.g.bin(BinOp::Mul, t, y)?;
                    let n = self.g.neg(u)?;
                    self.add(b, n)?;
                }
                Ok(())
            }
            BinOp::Pow => {
                if self.act(a) {
                    let t = self.dpow_base(a, b)?;
                    let u = self.g.ew(BinOp::Mul, gy, t)?;
                    self.add(a, u)?;
                }
                if self.act(b) {
                    let u = self.dpow_exp(a, d, gy)?;
                    self.add(b, u)?;
                }
                Ok(())
            }
            op => bail(format!("no derivative rule for the operator {}", op.name())),
        }
    }

    /// ∂(a^b)/∂a = b a^(b-1), elementwise (exact for the constant exponents 0, 1 and 2).
    fn dpow_base(&mut self, a: V, b: V) -> IResult<V> {
        match const_of(self.p, &self.cfg, b) {
            Some(Lit::Int(0)) => Ok(self.g.fc(0.0)),
            Some(Lit::Float(x)) if x == 0.0 => Ok(self.g.fc(0.0)),
            Some(Lit::Int(1)) => Ok(self.g.fc(1.0)),
            Some(Lit::Float(x)) if x == 1.0 => Ok(self.g.fc(1.0)),
            Some(Lit::Int(2)) => {
                let pa = self.prim(a)?;
                let two = self.g.fc(2.0);
                self.g.ew(BinOp::Mul, two, pa)
            }
            Some(Lit::Float(x)) if x == 2.0 => {
                let pa = self.prim(a)?;
                let two = self.g.fc(2.0);
                self.g.ew(BinOp::Mul, two, pa)
            }
            _ => {
                let pa = self.prim(a)?;
                let pb = self.prim(b)?;
                let one = if self.pk(b) == Some(Kind::Int) { self.g.ic(1) } else { self.g.fc(1.0) };
                let bm1 = self.g.ew(BinOp::Sub, pb, one)?;
                let pw = self.g.ew(BinOp::Pow, pa, bm1)?;
                self.g.ew(BinOp::Mul, pb, pw)
            }
        }
    }

    /// `ȳ ∂(a^b)/∂b = ȳ y log(a)`, elementwise.
    fn dpow_exp(&mut self, a: V, d: V, gy: V) -> IResult<V> {
        let pa = self.prim(a)?;
        let y = self.prim(d)?;
        let la = self.g.ecall("log", vec![pa])?;
        let u = self.g.ew(BinOp::Mul, gy, y)?;
        self.g.ew(BinOp::Mul, u, la)
    }

    fn rule_call(&mut self, inst: &Inst, args: &[V], gy: V) -> IResult<()> {
        let d = inst.dst;
        let Some((name, target)) = builtin_name(self.g.it, self.t, &inst.op) else {
            return bail("internal: call without a resolved built-in");
        };
        match target {
            Target::Intr(infer::Intr::ToFloat) => self.add(args[0], gy),
            Target::Intr(infer::Intr::Sqrt | infer::Intr::Math1(_)) => {
                let name = if matches!(target, Target::Intr(infer::Intr::Sqrt)) { "sqrt".to_string() } else { name };
                let Some(e) = rules::d1(&name) else { return bail(format!("no derivative rule for `{name}`")) };
                let x = if e.uses_x() { Some(self.prim(args[0])?) } else { None };
                let y = if e.uses_y() { Some(self.prim(d)?) } else { None };
                let dd = self.g.expr(&e, x, y)?;
                let t = self.g.bin(BinOp::Mul, gy, dd)?;
                self.add(args[0], t)
            }
            Target::Intr(infer::Intr::Abs) => {
                // zero at zero
                let px = self.prim(args[0])?;
                let z = self.g.fc(0.0);
                let pos = self.g.bin(BinOp::Gt, px, z)?;
                let neg = self.g.bin(BinOp::Lt, px, z)?;
                let ng = self.g.neg(gy)?;
                let s1 = self.g.emit(Op::Select(neg, ng, z), Some(Kind::Float));
                let s2 = self.g.emit(Op::Select(pos, gy, s1), Some(Kind::Float));
                self.add(args[0], s2)
            }
            Target::Intr(infer::Intr::Abs2) => {
                let px = self.prim(args[0])?;
                let two = self.g.fc(2.0);
                let t = self.g.bin(BinOp::Mul, two, px)?;
                let u = self.g.bin(BinOp::Mul, gy, t)?;
                self.add(args[0], u)
            }
            Target::Intr(infer::Intr::Math2(_)) => self.rule_math2(&name, args, gy),
            Target::Intr(infer::Intr::Clamp) => {
                let (x, lo, hi) = (args[0], args[1], args[2]);
                let px = self.prim(x)?;
                let plo = self.prim(lo)?;
                let phi = self.prim(hi)?;
                let z = self.g.fc(0.0);
                if self.act(x) {
                    let c1 = self.g.bin(BinOp::Ge, px, plo)?;
                    let c2 = self.g.bin(BinOp::Le, px, phi)?;
                    let inside = self.g.emit(Op::And(c1, c2), Some(Kind::Bool));
                    let s = self.g.emit(Op::Select(inside, gy, z), Some(Kind::Float));
                    self.add(x, s)?;
                }
                if self.act(lo) {
                    let c = self.g.bin(BinOp::Lt, px, plo)?;
                    let s = self.g.emit(Op::Select(c, gy, z), Some(Kind::Float));
                    self.add(lo, s)?;
                }
                if self.act(hi) {
                    let c = self.g.bin(BinOp::Gt, px, phi)?;
                    let s = self.g.emit(Op::Select(c, gy, z), Some(Kind::Float));
                    self.add(hi, s)?;
                }
                Ok(())
            }
            Target::Rt(_) | Target::Intr(infer::Intr::MinMax(_)) => match (name.as_str(), args.len()) {
                ("min" | "max", 2) => {
                    let (pa, pb) = (self.prim(args[0])?, self.prim(args[1])?);
                    let c = self.g.bin(if name == "min" { BinOp::Le } else { BinOp::Ge }, pa, pb)?;
                    let z = self.g.fc(0.0);
                    if self.act(args[0]) {
                        let s = self.g.emit(Op::Select(c, gy, z), Some(Kind::Float));
                        self.add(args[0], s)?;
                    }
                    if self.act(args[1]) {
                        let s = self.g.emit(Op::Select(c, z, gy), Some(Kind::Float));
                        self.add(args[1], s)?;
                    }
                    Ok(())
                }
                ("ifelse", 3) => {
                    let pc = self.prim(args[0])?;
                    let z = self.g.fc(0.0);
                    if self.act(args[1]) {
                        let s = self.g.emit(Op::Select(pc, gy, z), Some(Kind::Float));
                        self.add(args[1], s)?;
                    }
                    if self.act(args[2]) {
                        let s = self.g.emit(Op::Select(pc, z, gy), Some(Kind::Float));
                        self.add(args[2], s)?;
                    }
                    Ok(())
                }
                ("hypot", 2) => {
                    let y = self.prim(d)?;
                    for &a in args {
                        if self.act(a) {
                            let pa = self.prim(a)?;
                            let t = self.g.bin(BinOp::Mul, gy, pa)?;
                            let u = self.g.bin(BinOp::Div, t, y)?;
                            self.add(a, u)?;
                        }
                    }
                    Ok(())
                }
                ("muladd" | "fma", 3) => {
                    if self.act(args[0]) {
                        let pb = self.prim(args[1])?;
                        let t = self.g.bin(BinOp::Mul, gy, pb)?;
                        self.add(args[0], t)?;
                    }
                    if self.act(args[1]) {
                        let pa = self.prim(args[0])?;
                        let t = self.g.bin(BinOp::Mul, gy, pa)?;
                        self.add(args[1], t)?;
                    }
                    self.add(args[2], gy)
                }
                ("atan", 2) => {
                    // atan(y, x)
                    let (py, px) = (self.prim(args[0])?, self.prim(args[1])?);
                    let yy = self.g.bin(BinOp::Mul, py, py)?;
                    let xx = self.g.bin(BinOp::Mul, px, px)?;
                    let r = self.g.bin(BinOp::Add, yy, xx)?;
                    let s = self.g.bin(BinOp::Div, gy, r)?;
                    if self.act(args[0]) {
                        let t = self.g.bin(BinOp::Mul, s, px)?;
                        self.add(args[0], t)?;
                    }
                    if self.act(args[1]) {
                        let t = self.g.bin(BinOp::Mul, s, py)?;
                        let n = self.g.neg(t)?;
                        self.add(args[1], n)?;
                    }
                    Ok(())
                }
                ("xlogy" | "xlog1py" | "logbeta", 2) => self.rule_math2(&name, args, gy),
                ("sum", 1) => self.contrib(args[0], gy),
                ("sign", 1) => Ok(()),
                ("logdet" | "det", 1) => {
                    // d logdet(A) = tr(A⁻¹ dA): Ā += ȳ A⁻ᵀ (det: times det(A))
                    if self.act(args[0]) {
                        let pa = self.prim(args[0])?;
                        let ai = self.g.call("inv", vec![pa], Kind::MatF)?;
                        let ait = self.g.call("permutedims", vec![ai], Kind::MatF)?;
                        let c = if name == "det" {
                            let y = self.prim(d)?;
                            self.g.bin(BinOp::Mul, gy, y)?
                        } else {
                            gy
                        };
                        let t = self.g.ew(BinOp::Mul, c, ait)?;
                        self.add_arr(args[0], t)?;
                    }
                    Ok(())
                }
                ("tr", 1) => {
                    if self.act(args[0]) {
                        let pa = self.prim(args[0])?;
                        let t = self.g.call("_diagadj", vec![gy, pa], Kind::MatF)?;
                        self.add_arr(args[0], t)?;
                    }
                    Ok(())
                }
                ("mean", 1) => {
                    let n = self.g.emit(Op::Len(args[0]), Some(Kind::Int));
                    let nf = self.g.call("float", vec![n], Kind::Float)?;
                    let t = self.g.bin(BinOp::Div, gy, nf)?;
                    self.contrib(args[0], t)
                }
                ("dot" | "_tmul", 2) if self.pk(args[0]) == Some(Kind::VecF) || self.pk(args[1]) == Some(Kind::VecF) || name == "dot" => {
                    if self.act(args[0]) {
                        let pb = self.prim(args[1])?;
                        let t = self.g.ew(BinOp::Mul, gy, pb)?;
                        self.add_arr(args[0], t)?;
                    }
                    if self.act(args[1]) {
                        let pa = self.prim(args[0])?;
                        let t = self.g.ew(BinOp::Mul, gy, pa)?;
                        self.add_arr(args[1], t)?;
                    }
                    Ok(())
                }
                ("_tmul", 3) => {
                    // y = x'Ay: x̄ += ȳ Ay, ȳ += ȳ A'x, Ā += ȳ x y'
                    let (x, a, yv) = (args[0], args[1], args[2]);
                    let (px, pa, py) = (self.prim(x)?, self.prim(a)?, self.prim(yv)?);
                    if self.act(x) {
                        let ay = self.g.bin(BinOp::Mul, pa, py)?;
                        let t = self.g.ew(BinOp::Mul, gy, ay)?;
                        self.add_arr(x, t)?;
                    }
                    if self.act(yv) {
                        let ax = self.g.call("_tmul", vec![pa, px], Kind::VecF)?;
                        let t = self.g.ew(BinOp::Mul, gy, ax)?;
                        self.add_arr(yv, t)?;
                    }
                    if self.act(a) {
                        let o = self.g.call("_outer", vec![px, py], Kind::MatF)?;
                        let t = self.g.ew(BinOp::Mul, gy, o)?;
                        self.add_arr(a, t)?;
                    }
                    Ok(())
                }
                ("norm", 1) => {
                    let y = self.prim(d)?;
                    let s = self.g.bin(BinOp::Div, gy, y)?;
                    let pa = self.prim(args[0])?;
                    let t = self.g.ew(BinOp::Mul, s, pa)?;
                    self.add_arr(args[0], t)
                }
                _ => bail(format!("no derivative rule for `{name}` (with {} argument(s))", args.len())),
            },
            _ => bail(format!("no derivative rule for `{name}`")),
        }
    }

    fn rule_math2(&mut self, name: &str, args: &[V], gy: V) -> IResult<()> {
        let (x, y) = (args[0], args[1]);
        match name {
            "xlogy" | "xlog1py" => {
                // x log(y): d/dx = log(y), d/dy = x / y (log1p, 1 + y for xlog1py)
                if self.act(x) {
                    let py = self.prim(y)?;
                    let l = self.g.call(if name == "xlogy" { "log" } else { "log1p" }, vec![py], Kind::Float)?;
                    let t = self.g.bin(BinOp::Mul, gy, l)?;
                    self.add(x, t)?;
                }
                if self.act(y) {
                    let (px, py) = (self.prim(x)?, self.prim(y)?);
                    let den = if name == "xlogy" {
                        py
                    } else {
                        let one = self.g.fc(1.0);
                        self.g.bin(BinOp::Add, one, py)?
                    };
                    let t = self.g.bin(BinOp::Mul, gy, px)?;
                    let u = self.g.bin(BinOp::Div, t, den)?;
                    self.add(y, u)?;
                }
                Ok(())
            }
            "logbeta" => {
                let (pa, pb) = (self.prim(x)?, self.prim(y)?);
                let ab = self.g.bin(BinOp::Add, pa, pb)?;
                let s = self.g.call("digamma", vec![ab], Kind::Float)?;
                for (v, pv) in [(x, pa), (y, pb)] {
                    if self.act(v) {
                        let dg = self.g.call("digamma", vec![pv], Kind::Float)?;
                        let t = self.g.bin(BinOp::Sub, dg, s)?;
                        let u = self.g.bin(BinOp::Mul, gy, t)?;
                        self.add(v, u)?;
                    }
                }
                Ok(())
            }
            _ => bail(format!("no derivative rule for `{name}`")),
        }
    }

    /// `y = f.(args...)` / `y = a .op b` with adjoint `s` (an array, or a scalar when every
    /// argument is one).
    fn rule_bcast(&mut self, d: V, f: &Value, op: Option<BinOp>, args: &[V], s: V) -> IResult<()> {
        self.widen = args.iter().filter(|a| is_arr(self.pk(**a))).count() > 1;
        let r = self.rule_bcast1(d, f, op, args, s);
        self.widen = false;
        r
    }

    fn rule_bcast1(&mut self, d: V, f: &Value, op: Option<BinOp>, args: &[V], s: V) -> IResult<()> {
        match (op, args.len()) {
            (Some(BinOp::Add), 2) => {
                self.contrib(args[0], s)?;
                self.contrib(args[1], s)
            }
            (Some(BinOp::Sub), 2) => {
                self.contrib(args[0], s)?;
                if self.act(args[1]) {
                    let n = self.g.neg(s)?;
                    self.contrib(args[1], n)?;
                }
                Ok(())
            }
            (Some(BinOp::Mul), 2) => {
                if self.act(args[0]) {
                    let pb = self.prim(args[1])?;
                    let t = self.g.ew(BinOp::Mul, s, pb)?;
                    self.contrib(args[0], t)?;
                }
                if self.act(args[1]) {
                    let pa = self.prim(args[0])?;
                    let t = self.g.ew(BinOp::Mul, s, pa)?;
                    self.contrib(args[1], t)?;
                }
                Ok(())
            }
            (Some(BinOp::Div), 2) => {
                let pb = self.prim(args[1])?;
                let t = self.g.ew(BinOp::Div, s, pb)?;
                self.contrib(args[0], t)?;
                if self.act(args[1]) {
                    let y = self.prim(d)?;
                    let u = self.g.ew(BinOp::Mul, t, y)?;
                    let n = self.g.neg(u)?;
                    self.contrib(args[1], n)?;
                }
                Ok(())
            }
            (Some(BinOp::Pow), 2) => {
                if self.act(args[0]) {
                    let t = self.dpow_base(args[0], args[1])?;
                    let u = self.g.ew(BinOp::Mul, s, t)?;
                    self.contrib(args[0], u)?;
                }
                if self.act(args[1]) {
                    let u = self.dpow_exp(args[0], d, s)?;
                    self.contrib(args[1], u)?;
                }
                Ok(())
            }
            (None, 1) => {
                let Value::Func(fid) = f else { return bail("broadcast of a non-function") };
                let func = &self.g.it.fns[*fid as usize];
                let name = func.name.to_string();
                if !func.methods.is_empty() {
                    return bail(format!("broadcast of the user function `{name}`: write a loop instead"));
                }
                let Some(e) = rules::d1(&name) else {
                    return bail(format!("no derivative rule for `{name}.`"));
                };
                let x = if e.uses_x() { Some(self.prim(args[0])?) } else { None };
                let y = if e.uses_y() { Some(self.prim(d)?) } else { None };
                let dd = self.g.expr(&e, x, y)?;
                let t = self.g.ew(BinOp::Mul, s, dd)?;
                self.contrib(args[0], t)
            }
            (Some(BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne), _) => Ok(()),
            (Some(op), _) => bail(format!("no derivative rule for the broadcast operator .{}", op.name())),
            // (over arrays on the GPU; ordinary ones are loops)
            (None, 2 | 3) if matches!(f, Value::Func(_)) => {
                let Value::Func(fid) = f else { unreachable!() };
                let name = self.g.it.fns[*fid as usize].name.clone();
                if matches!(&*name, "&" | "|") {
                    return Ok(());
                }
                let xs = args.iter().map(|a| self.prim(*a)).collect::<IResult<Vec<V>>>()?;
                for (i, a) in args.iter().enumerate() {
                    // (the condition of an `ifelse` has no derivative)
                    if self.act(*a) && !(i == 0 && &*name == "ifelse") {
                        let t = self.g.partial(&name, i, &xs, s)?;
                        self.contrib(*a, t)?;
                    }
                }
                Ok(())
            }
            (None, n) => bail(format!("no derivative rule for a broadcast of a function of {n} arguments")),
        }
    }

    /// Adjoint of an instruction whose result is an array, with the result's shadow.
    fn rule_arr(&mut self, inst: &Inst) -> IResult<()> {
        let d = inst.dst;
        let s = self.shadow(d)?;
        let i = self.shadow_index(d)?;
        let update = match &inst.op {
            Op::SetIndex(..) | Op::SetElt(..) => !self.copying.contains(&d),
            Op::TypeAssert(..) => true,
            _ => false,
        };
        if self.shads[i].dynamic && !update {
            // the array is created here: earlier arrays of its class (the previous iteration's)
            // start from zero
            self.sh[i] = self.empty_shadow(i)?;
        }
        match &inst.op {
            Op::Bin(op, a, b) => {
                let (a, b) = (*a, *b);
                let cpu = |k: Option<Kind>| k.map(|k| k.as_cpu());
                let (ka, kb) = (cpu(self.pk(a)), cpu(self.pk(b)));
                let arr = |k: Option<Kind>| matches!(k, Some(Kind::VecF | Kind::MatF | Kind::VecI));
                match (op, ka, kb) {
                    (BinOp::Add, ..) if arr(ka) && arr(kb) => {
                        self.add_arr(a, s)?;
                        self.add_arr(b, s)
                    }
                    (BinOp::Sub, ..) if arr(ka) && arr(kb) => {
                        self.add_arr(a, s)?;
                        if self.act(b) {
                            let n = self.g.neg(s)?;
                            self.add_arr(b, n)?;
                        }
                        Ok(())
                    }
                    (BinOp::Mul, Some(Kind::MatF), Some(Kind::VecF | Kind::MatF)) => {
                        if self.act(b) {
                            // A' s
                            let pa = self.prim(a)?;
                            let k = kb.unwrap();
                            let t = self.g.call("_tmul", vec![pa, s], k)?;
                            self.add_arr(b, t)?;
                        }
                        if self.act(a) {
                            let pb = self.prim(b)?;
                            let t = if kb == Some(Kind::VecF) {
                                self.g.call("_outer", vec![s, pb], Kind::MatF)?
                            } else {
                                // Ā += s B'
                                let bt = self.g.call("permutedims", vec![pb], Kind::MatF)?;
                                self.g.bin(BinOp::Mul, s, bt)?
                            };
                            self.add_arr(a, t)?;
                        }
                        Ok(())
                    }
                    (BinOp::Mul, Some(Kind::VecF), Some(Kind::MatF)) => {
                        // v * B with B a 1 × m row (an outer product): v̄ += s vec(B), B̄ += v's
                        if self.act(a) {
                            let pb = self.prim(b)?;
                            let vb = self.g.call("vec", vec![pb], Kind::VecF)?;
                            let t = self.g.bin(BinOp::Mul, s, vb)?;
                            self.add_arr(a, t)?;
                        }
                        if self.act(b) {
                            let pa = self.prim(a)?;
                            let t = self.g.call("_tmul", vec![pa, s], Kind::MatF)?;
                            self.add_arr(b, t)?;
                        }
                        Ok(())
                    }
                    (BinOp::Mul, ..) => {
                        let (sv, av) = if arr(ka) { (b, a) } else { (a, b) };
                        if self.act(av) {
                            let ps = self.prim(sv)?;
                            let t = self.g.ew(BinOp::Mul, ps, s)?;
                            self.add_arr(av, t)?;
                        }
                        if self.act(sv) {
                            let pa = self.prim(av)?;
                            let t = self.g.call("dot", vec![s, pa], Kind::Float)?;
                            self.add(sv, t)?;
                        }
                        Ok(())
                    }
                    (BinOp::Div, ..) if arr(ka) && !arr(kb) => {
                        let ps = self.prim(b)?;
                        if self.act(a) {
                            let t = self.g.ew(BinOp::Div, s, ps)?;
                            self.add_arr(a, t)?;
                        }
                        if self.act(b) {
                            let y = self.prim(d)?;
                            let dt = self.g.call("dot", vec![s, y], Kind::Float)?;
                            let u = self.g.bin(BinOp::Div, dt, ps)?;
                            let n = self.g.neg(u)?;
                            self.add(b, n)?;
                        }
                        Ok(())
                    }
                    _ => bail(format!("no derivative rule for {} on {} and {}", op.name(), ka.map_or("?", |k| k.name()), kb.map_or("?", |k| k.name()))),
                }
            }
            Op::Bcast { f, op, args } => self.rule_bcast(d, f, *op, args, s),
            Op::Fill(v, _) => {
                if self.act(*v) {
                    let t = self.g.call("sum", vec![s], Kind::Float)?;
                    self.add(*v, t)?;
                }
                Ok(())
            }
            Op::NewVec { .. } => Ok(()),
            Op::VecLit(xs) => {
                for (i, x) in xs.iter().enumerate() {
                    if self.act(*x) {
                        let k = self.g.ic(i as i64 + 1);
                        let e = self.g.emit(Op::Elt(s, vec![k]), Some(Kind::Float));
                        self.add(*x, e)?;
                    }
                }
                Ok(())
            }
            Op::SetIndex(a, idx, v) | Op::SetElt(a, idx, v) => {
                // y = a with y[idx] = v: v gets ȳ[idx]; the old element gets nothing
                let ix = self.prims_of(idx)?;
                if self.act(*v) {
                    let e = self.g.emit(Op::Elt(s, ix.clone()), Some(Kind::Float));
                    self.add(*v, e)?;
                }
                let z = self.g.fc(0.0);
                let k = self.g.kind(s);
                let s2 = self.g.emit(Op::SetElt(s, ix, z), k);
                if update || !self.shads[i].dynamic {
                    self.sh[i] = s2;
                }
                if self.copying.contains(&d) && self.act(*a) {
                    if self.cfg.in_cycle[self.cfg.def[d as usize] as usize] && !self.shads[i].dynamic {
                        return bail(format!("an array{} updated in a loop while an older copy of it is still used: not supported yet", self.name(*a)));
                    }
                    self.add_arr(*a, s2)?;
                }
                Ok(())
            }
            Op::TypeAssert(..) => Ok(()),
            Op::Call { args, .. } => {
                let Some((name, _)) = builtin_name(self.g.it, self.t, &inst.op) else { return bail("internal: unresolved call") };
                match (name.as_str(), args.len()) {
                    ("copy", 1) => self.add_arr(args[0], s),
                    ("#matlit", _) => {
                        // element k (column order) gets s[k]
                        for (k, x) in args[2..].iter().enumerate() {
                            if self.act(*x) {
                                let ix = self.g.ic(k as i64 + 1);
                                let e = self.g.emit(Op::Elt(s, vec![ix]), Some(Kind::Float));
                                self.add(*x, e)?;
                            }
                        }
                        Ok(())
                    }
                    ("permutedims" | "adjoint" | "transpose", 1)
                        if self.pk(args[0]).map(|k| k.as_cpu()) == Some(Kind::MatF) =>
                    {
                        if self.act(args[0]) {
                            let t = self.g.call("permutedims", vec![s], Kind::MatF)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    // a vector's adjoint (a 1 × n matrix) and `vec(A)`: the same elements
                    ("adjoint" | "transpose" | "permutedims" | "vec", 1) => {
                        if self.act(args[0]) {
                            let pa = self.prim(args[0])?;
                            let k = self.pk(args[0]).unwrap();
                            let t = self.g.call("_reshapeas", vec![s, pa], k)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("diagm", 1) if self.pk(args[0]).map(|k| k.as_cpu()) == Some(Kind::VecF) => {
                        if self.act(args[0]) {
                            let t = self.g.call("diag", vec![s], Kind::VecF)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("_tmul", 2) if self.pk(args[1]).map(|k| k.as_cpu()) == Some(Kind::MatF) => {
                        // Y = A'B (A a matrix, or a vector: a 1 × n row): Ā += B Y̅', B̄ += A Y̅
                        let (am, bm) = (args[0], args[1]);
                        let vec_a = self.pk(am).map(|k| k.as_cpu()) == Some(Kind::VecF);
                        if self.act(am) {
                            let pb = self.prim(bm)?;
                            let t = if vec_a {
                                let vs = self.g.call("vec", vec![s], Kind::VecF)?;
                                self.g.bin(BinOp::Mul, pb, vs)?
                            } else {
                                let st = self.g.call("permutedims", vec![s], Kind::MatF)?;
                                self.g.bin(BinOp::Mul, pb, st)?
                            };
                            self.add_arr(am, t)?;
                        }
                        if self.act(bm) {
                            let pa = self.prim(am)?;
                            let t = if vec_a {
                                let vs = self.g.call("vec", vec![s], Kind::VecF)?;
                                self.g.call("_outer", vec![pa, vs], Kind::MatF)?
                            } else {
                                self.g.bin(BinOp::Mul, pa, s)?
                            };
                            self.add_arr(bm, t)?;
                        }
                        Ok(())
                    }
                    ("gpu" | "cpu", 1) => self.add_arr(args[0], s),
                    ("diag", 1) if self.pk(args[0]).map(|k| k.as_cpu()) == Some(Kind::MatF) => {
                        if self.act(args[0]) {
                            let pa = self.prim(args[0])?;
                            let t = self.g.call("_diagadj", vec![s, pa], Kind::MatF)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("\\", 2) if self.pk(args[0]).map(|k| k.as_cpu()) == Some(Kind::MatF) => {
                        // Z = A \ B: B̄ += A⁻ᵀ Z̄, Ā -= (A⁻ᵀ Z̄) Zᵀ
                        let (am, bm) = (args[0], args[1]);
                        let pa = self.prim(am)?;
                        let at = self.g.call("permutedims", vec![pa], Kind::MatF)?;
                        let kb = self.pk(bm).unwrap();
                        let bc = self.g.call("\\", vec![at, s], kb)?;
                        if self.act(bm) {
                            self.add_arr(bm, bc)?;
                        }
                        if self.act(am) {
                            let pz = self.prim(d)?;
                            let t = if kb.as_cpu() == Kind::VecF {
                                self.g.call("_outer", vec![bc, pz], Kind::MatF)?
                            } else {
                                let zt = self.g.call("permutedims", vec![pz], Kind::MatF)?;
                                self.g.bin(BinOp::Mul, bc, zt)?
                            };
                            let n = self.g.neg(t)?;
                            self.add_arr(am, n)?;
                        }
                        Ok(())
                    }
                    ("inv", 1) if self.pk(args[0]).map(|k| k.as_cpu()) == Some(Kind::MatF) => {
                        // Y = A⁻¹: Ā -= Yᵀ Ȳ Yᵀ
                        if self.act(args[0]) {
                            let py = self.prim(d)?;
                            let yt = self.g.call("permutedims", vec![py], Kind::MatF)?;
                            let a1 = self.g.bin(BinOp::Mul, yt, s)?;
                            let t = self.g.bin(BinOp::Mul, a1, yt)?;
                            let n = self.g.neg(t)?;
                            self.add_arr(args[0], n)?;
                        }
                        Ok(())
                    }
                    ("tril" | "triu" | "_phi" | "_sym", _) => {
                        // linear and self-adjoint
                        if self.act(args[0]) {
                            let mut xs = vec![s];
                            xs.extend(self.prims_of(&args[1..])?);
                            let t = self.g.call(&name, xs, Kind::MatF)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("_symmetric", 2) => {
                        if self.act(args[0]) {
                            let up = self.prim(args[1])?;
                            let t = self.g.call("_symadj", vec![s, up], Kind::MatF)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("_cholL", 1) => {
                        if self.act(args[0]) {
                            let pl = self.prim(d)?;
                            let t = self.g.call("_cholrev", vec![pl, s], Kind::MatF)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("_kern", 4) => {
                        if self.act(args[0]) || self.act(args[1]) {
                            return bail("the derivative of a covariance with respect to the points");
                        }
                        if self.act(args[2]) {
                            let mut xs = vec![s];
                            xs.extend(self.prims_of(&args)?);
                            let t = self.g.call("_kernrev", xs, Kind::VecF)?;
                            self.add_arr(args[2], t)?;
                        }
                        Ok(())
                    }
                    ("_lsolve" | "_lsolvet", 2) => {
                        // Z = L \ B: B̄ += L⁻ᵀ Z̄, L̄ -= tril(B̄ Zᵀ); Z = L' \ B: B̄ += L⁻¹ Z̄, L̄ -= tril(Z B̄ᵀ)
                        let (lm, bm) = (args[0], args[1]);
                        let pl = self.prim(lm)?;
                        let kb = self.pk(bm).unwrap();
                        let other = if name == "_lsolve" { "_lsolvet" } else { "_lsolve" };
                        let bc = self.g.call(other, vec![pl, s], kb)?;
                        if self.act(bm) {
                            self.add_arr(bm, bc)?;
                        }
                        if self.act(lm) {
                            let pz = self.prim(d)?;
                            let (x, y) = if name == "_lsolve" { (bc, pz) } else { (pz, bc) };
                            let t = self.g.call("_ltrilouter", vec![x, y], Kind::MatF)?;
                            let n = self.g.neg(t)?;
                            self.add_arr(lm, n)?;
                        }
                        Ok(())
                    }
                    // (a gather on the GPU; ordinary ones are loops)
                    ("#getindex", 2) => {
                        if self.act(args[0]) {
                            let (pi, pv) = (self.prim(args[1])?, self.shadow(args[0])?);
                            let n = self.g.emit(Op::Len(pv), Some(Kind::Int));
                            let t = self.g.call("_scatter", vec![s, pi, n], Kind::VecG)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("_unbcast", 2) => {
                        // the pullback of summing down is extending back
                        if self.act(args[0]) {
                            let pc = self.prim(args[0])?;
                            let k = self.pk(args[0]).unwrap();
                            let t = self.g.call("_bcastto", vec![s, pc], k)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("_bcastto" | "_bassign", 2) => {
                        let saved = self.widen;
                        self.widen = true;
                        let r = self.contrib(args[0], s);
                        self.widen = saved;
                        r
                    }
                    ("_reshapeas", 2) => {
                        if self.act(args[0]) {
                            let pa = self.prim(args[0])?;
                            let k = self.pk(args[0]).unwrap();
                            let t = self.g.call("_reshapeas", vec![s, pa], k)?;
                            self.add_arr(args[0], t)?;
                        }
                        Ok(())
                    }
                    ("_tmul", 2) if self.pk(args[0]).map(|k| k.as_cpu()) == Some(Kind::MatF) && self.pk(args[1]).map(|k| k.as_cpu()) == Some(Kind::VecF) => {
                        // y = X'r: r̄ += X s, X̄ += r s'
                        let (xm, r) = (args[0], args[1]);
                        if self.act(r) {
                            let px = self.prim(xm)?;
                            let t = self.g.bin(BinOp::Mul, px, s)?;
                            self.add_arr(r, t)?;
                        }
                        if self.act(xm) {
                            let pr = self.prim(r)?;
                            let t = self.g.call("_outer", vec![pr, s], Kind::MatF)?;
                            self.add_arr(xm, t)?;
                        }
                        Ok(())
                    }
                    _ => bail(format!("no derivative rule for `{name}` returning an array")),
                }
            }
            op => bail(format!("no derivative rule for {} of arrays", op_desc(op))),
        }
    }
}

/// A short description of an operation for messages.
pub fn op_desc(op: &Op) -> String {
    match op {
        Op::Call { name, .. } => format!("`{name}`"),
        Op::GetField(_, f) => format!("the field access .{f}"),
        Op::NewStruct(..) => "a struct".into(),
        Op::MkTuple(_) | Op::MkClosure(..) | Op::Part(..) => "a tuple or closure".into(),
        Op::Final(_) | Op::FinalAt(..) => "an in-out call (`f!`)".into(),
        Op::Select(..) => "`ifelse`".into(),
        Op::Bin(op, ..) => format!("the operator {}", op.name()),
        Op::Index(..) | Op::Elt(..) => "indexing".into(),
        Op::SetIndex(..) | Op::SetElt(..) => "indexed assignment".into(),
        Op::Bcast { .. } => "a broadcast".into(),
        _ => "this operation".into(),
    }
}
