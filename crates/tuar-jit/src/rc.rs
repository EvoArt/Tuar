//! Ownership and reference counting for one specialisation (after inference), in the style of
//! Perceus (Reinking et al., PLDI 2021) and Lean 4's borrow inference, simplified:
//!
//! - Array parameters whose buffer the function updates (`Func::updated`) are *owned*: the caller
//!   passes a unique reference and the callee releases it. Other array parameters are *borrowed*:
//!   the caller keeps them alive, the callee never counts them.
//! - Every other array value is owned and holds one reference: allocations, call results, in-out
//!   finals, copy-on-write results, in-place update results and block parameters.
//! - Consuming uses take a reference: in-place updates, `unique`, owned call arguments, block
//!   arguments, returns. A consumed value that is still live afterwards gets an `inc` first; an
//!   owned value dies (`dec`) after its last use if that use does not consume it.
//! - In-place updates need a unique buffer. When that is not known statically (the value may
//!   come from a call or a parameter, or another version of the buffer is still live), a `unique`
//!   check (copy on write) goes first. An owned parameter holds a reference, not necessarily the
//!   only one: the callee copies when it first writes, so a path that does not write copies
//!   nothing. Builtins that update an argument in place (`push!`) get the check at the call.
//! - Every instruction records what to release if it raises (`Inst::unwind`); in-out functions
//!   hand the current value of their in-out argument back instead.
use crate::build::Classes;
use crate::infer::Ty;
use crate::ir::*;
use tuar_vm::tier::Kind;
use std::collections::HashMap;

/// Bitset over values.
#[derive(Clone, PartialEq)]
pub struct Set(Vec<u64>);

impl Set {
    pub fn new(n: u32) -> Set {
        Set(vec![0; (n as usize).div_ceil(64)])
    }
    pub fn add(&mut self, v: V) {
        self.0[v as usize / 64] |= 1 << (v % 64);
    }
    pub fn del(&mut self, v: V) {
        self.0[v as usize / 64] &= !(1 << (v % 64));
    }
    pub fn has(&self, v: V) -> bool {
        self.0.get(v as usize / 64).is_some_and(|w| w & (1 << (v % 64)) != 0)
    }
    pub fn union(&mut self, o: &Set) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= b;
        }
    }
    pub fn minus(&mut self, o: &Set) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a &= !b;
        }
    }
    pub fn iter(&self) -> impl Iterator<Item = V> + '_ {
        self.0.iter().enumerate().flat_map(|(w, bits)| (0..64).filter(move |i| bits & (1 << i) != 0).map(move |i| (w * 64 + i) as V))
    }
}

/// Values an instruction keeps alive: its operands and, in in-out functions, the current value
/// of the in-out argument (needed if the instruction raises).
fn inst_uses(inst: &Inst) -> Vec<V> {
    let mut u = inst.op.operands();
    // (taking a call's final value cannot raise: it needs no in-out value to hand back, and its
    // `x0`, the value the call consumed, must not be kept alive past the call)
    if !matches!(inst.op, Op::Final(_) | Op::FinalAt(..)) {
        u.extend(inst.x0);
    }
    u
}

/// Live values at the start of each block (excluding its parameters).
pub fn live_in(f: &Func) -> Vec<Set> {
    let n = f.blocks.len();
    let mut live_in = vec![Set::new(f.nvals); n];
    loop {
        let mut changed = false;
        for &b in f.rpo.iter().rev() {
            let mut live = live_out_of(f, &live_in, b);
            for v in f.term(b).uses() {
                live.add(v);
            }
            let blk = &f.blocks[b as usize];
            for inst in blk.insts.iter().rev() {
                live.del(inst.dst);
                for v in inst_uses(inst) {
                    live.add(v);
                }
            }
            for p in &blk.params {
                live.del(*p);
            }
            if live != live_in[b as usize] {
                live_in[b as usize] = live;
                changed = true;
            }
        }
        if !changed {
            return live_in;
        }
    }
}

/// Live values at the end of block `b` (after its terminator's own uses): successors' live-in
/// values and the arguments passed along the edges.
pub fn live_out_of(f: &Func, live_in: &[Set], b: B) -> Set {
    let mut lo = Set::new(f.nvals);
    for e in f.term(b).edges() {
        lo.union(&live_in[e.to as usize]);
        for a in &e.args {
            lo.add(*a);
        }
    }
    lo
}

pub struct Rc_<'a> {
    pub f: Func,
    pub tys: Vec<Ty>,
    /// Owned-parameter mask of the callee of each call site (empty: all borrowed), and whether
    /// the callee makes those arguments unique itself (compiled code) or needs them so (a builtin).
    pub callee_owned: &'a dyn Fn(u32) -> (Vec<bool>, bool),
    pub owned_params: Vec<bool>,
    /// Constant arrays: kept alive by the constant pool, so borrowed.
    pub const_arrays: Set,
}

/// Make reference counting explicit in a copy of `f` typed by `tys`.
/// Returns the new function and the types of its values (new values appended).
pub fn insert_rc(f: &Func, tys: &[Ty], params: &[Kind], callee_owned: &dyn Fn(u32) -> (Vec<bool>, bool)) -> (Func, Vec<Ty>) {
    let owned_params: Vec<bool> = params.iter().zip(&f.updated).map(|(k, u)| k.is_array() && *u).collect();
    let mut const_arrays = Set::new(f.nvals);
    for &b in &f.rpo {
        for inst in &f.blocks[b as usize].insts {
            if let Op::Const(Lit::Arr(_)) = inst.op {
                const_arrays.add(inst.dst);
            }
        }
    }
    let mut r = Rc_ { f: f.clone(), tys: tys.to_vec(), callee_owned, owned_params, const_arrays };
    r.split_critical_edges();
    r.hoist_unique();
    r.insert_unique();
    r.insert_counts();
    (r.f, r.tys)
}

impl<'a> Rc_<'a> {
    /// Does the value hold array references (an array, or a tuple with arrays inside)?
    fn is_arr(&self, v: V) -> bool {
        matches!(self.tys[v as usize], Ty::K(k) if k.has_refs())
    }

    fn is_array(&self, v: V) -> bool {
        matches!(self.tys[v as usize], Ty::K(k) if k.is_array())
    }

    fn borrowed(&self, v: V) -> bool {
        if self.const_arrays.has(v) {
            return true;
        }
        match self.f.blocks[0].params.iter().position(|p| *p == v) {
            Some(i) => !self.owned_params[i],
            None => false,
        }
    }

    fn owned(&self, v: V) -> bool {
        self.is_arr(v) && !self.borrowed(v)
    }

    fn new_val(&mut self, ty: Ty, name: Option<tuar_vm::value::Sym>) -> V {
        self.tys.push(ty);
        self.f.new_val(name)
    }

    /// Owned positions of a call's arguments.
    fn call_owned(&self, op: &Op) -> Vec<bool> {
        match op {
            Op::Call { site, args, .. } => {
                let mut m = (self.callee_owned)(*site).0;
                m.resize(args.len(), false);
                m
            }
            _ => vec![],
        }
    }

    /// Array operands an instruction consumes (with multiplicity) and borrows.
    fn consumed_borrowed(&self, op: &Op) -> (Vec<V>, Vec<V>) {
        let mut cons = Vec::new();
        let mut borr = Vec::new();
        match op {
            Op::SetIndex(a, ..) | Op::SetElt(a, ..) | Op::Unique(a) => {
                cons.push(*a);
            }
            Op::MkTuple(xs) | Op::MkNamed(_, xs) | Op::MkClosure(_, xs) => {
                cons.extend(xs.iter().copied().filter(|x| self.is_arr(*x)));
                return (cons, borr);
            }
            Op::Call { args, .. } => {
                let own = self.call_owned(op);
                for (a, o) in args.iter().zip(own) {
                    if self.is_arr(*a) {
                        if o { cons.push(*a) } else { borr.push(*a) }
                    }
                }
                return (cons, borr);
            }
            Op::Inc(_) | Op::Dec(_) => return (cons, borr),
            _ => {}
        }
        for v in op.operands() {
            if self.is_arr(v) && !cons.contains(&v) {
                borr.push(v);
            }
        }
        (cons, borr)
    }

    /// Put an empty block on every edge from a branching block into a block with several
    /// predecessors, so values that die along one edge can be released in a block of its own.
    fn split_critical_edges(&mut self) {
        let mut npreds = vec![0usize; self.f.blocks.len()];
        for &b in &self.f.rpo {
            for e in self.f.term(b).edges() {
                npreds[e.to as usize] += 1;
            }
        }
        let rpo = self.f.rpo.clone();
        for b in rpo {
            if !matches!(self.f.term(b), Term::Br(..)) {
                continue;
            }
            for i in 0..2 {
                let (to, args) = {
                    let t = self.f.blocks[b as usize].term.as_ref().unwrap();
                    let e = t.edges()[i];
                    (e.to, e.args.clone())
                };
                if npreds[to as usize] < 2 && args.is_empty() {
                    continue;
                }
                let nb = self.f.blocks.len() as B;
                self.f.blocks.push(Block { params: vec![], insts: vec![], term: Some(Term::Jump(Edge { to, args })) });
                let t = self.f.blocks[b as usize].term.as_mut().unwrap();
                let e = t.edges_mut().into_iter().nth(i).unwrap();
                e.to = nb;
                e.args.clear();
            }
        }
        self.f.compute_rpo();
    }

    /// Statically unique values: fresh buffers, and block parameters all of whose arguments are
    /// (not the function's own: a parameter may share its buffer with the caller's).
    fn known_unique(&self) -> Vec<bool> {
        let n = self.f.nvals as usize;
        let mut uniq = vec![false; n];
        for &b in &self.f.rpo {
            if b != 0 {
                for p in &self.f.blocks[b as usize].params {
                    uniq[*p as usize] = true;
                }
            }
            for inst in &self.f.blocks[b as usize].insts {
                uniq[inst.dst as usize] = matches!(inst.op, Op::Fill(..) | Op::NewVec { .. } | Op::VecLit(_) | Op::SetIndex(..) | Op::SetElt(..) | Op::Unique(_));
            }
        }
        loop {
            let mut changed = false;
            for &b in &self.f.rpo {
                for e in self.f.term(b).edges() {
                    for (p, a) in self.f.blocks[e.to as usize].params.iter().zip(&e.args) {
                        if uniq[*p as usize] && !uniq[*a as usize] {
                            uniq[*p as usize] = false;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        uniq
    }

    /// An array a loop updates that is not known to be unique when the loop starts: check (and
    /// copy) once before the loop instead of at the first update of every trip, which would also
    /// keep the body from being SIMD code.
    fn hoist_unique(&mut self) {
        let mut pos = vec![usize::MAX; self.f.blocks.len()];
        for (k, &b) in self.f.rpo.iter().enumerate() {
            pos[b as usize] = k;
        }
        let rpo = self.f.rpo.clone();
        let mut preds: Vec<Vec<B>> = vec![Vec::new(); self.f.blocks.len()];
        for &b in &rpo {
            for e in self.f.term(b).edges() {
                preds[e.to as usize].push(b);
            }
        }
        let mut uniq = self.known_unique();
        // outer loops first: a check there also serves the loops inside
        for (hk, &h) in rpo.iter().enumerate() {
            let (back, entry): (Vec<B>, Vec<B>) = preds[h as usize].iter().partition(|p| pos[**p as usize] >= hk);
            if h == 0 || back.is_empty() || entry.iter().any(|p| self.f.term(*p).edges().len() != 1) {
                continue;
            }
            // the loop's blocks: those that reach a back edge without leaving through the header
            let mut inside = vec![false; self.f.blocks.len()];
            inside[h as usize] = true;
            let mut todo = back;
            while let Some(b) = todo.pop() {
                if !std::mem::replace(&mut inside[b as usize], true) {
                    todo.extend(preds[b as usize].iter().copied());
                }
            }
            let mut classes = Classes::of(&self.f);
            let updated: Vec<V> = rpo.iter().filter(|b| inside[**b as usize]).flat_map(|b| self.f.blocks[*b as usize].insts.iter()).filter_map(|i| i.op.updates()).map(|a| classes.find(a)).collect();
            let params = self.f.blocks[h as usize].params.clone();
            let mut any = false;
            for (k, p) in params.iter().enumerate() {
                if uniq[*p as usize] || !self.is_array(*p) || !updated.contains(&classes.find(*p)) {
                    continue;
                }
                for &e in &entry {
                    let a = self.f.term(e).edges()[0].args[k];
                    if uniq[a as usize] {
                        continue;
                    }
                    let (line, x0) = self.f.blocks[e as usize].insts.last().map_or((0, None), |i| (i.line, i.x0));
                    let u = self.new_val(self.tys[a as usize], self.f.var[a as usize].clone());
                    let mut ui = Inst::new(u, Op::Unique(a), line);
                    ui.x0 = x0;
                    let blk = &mut self.f.blocks[e as usize];
                    blk.insts.push(ui);
                    blk.term.as_mut().unwrap().edges_mut()[0].args[k] = u;
                    any = true;
                }
            }
            if any {
                uniq = self.known_unique();
            }
        }
    }

    /// Copy-on-write checks before in-place updates and owned call arguments whose buffer is not
    /// known to be unique there.
    fn insert_unique(&mut self) {
        let mut classes = Classes::of(&self.f);
        let uniq = self.known_unique();
        let live_in = live_in(&self.f);
        // (block, instruction index, operand position) needing a check
        let mut sites: Vec<(B, usize, usize)> = Vec::new();
        for &b in &self.f.rpo {
            let mut live = live_out_of(&self.f, &live_in, b);
            for v in self.f.term(b).uses() {
                live.add(v);
            }
            let blk = &self.f.blocks[b as usize];
            for (k, inst) in blk.insts.iter().enumerate().rev() {
                live.del(inst.dst);
                // positions of operands that must be unique buffers
                let positions: Vec<usize> = match &inst.op {
                    Op::SetIndex(..) | Op::SetElt(..) => vec![0],
                    Op::Call { args, site, .. } if !(self.callee_owned)(*site).1 => {
                        let own = self.call_owned(&inst.op);
                        (0..args.len()).filter(|i| own[*i] && self.is_array(args[*i])).collect()
                    }
                    _ => vec![],
                };
                let ops = inst.op.operands();
                for pos in positions {
                    let a = ops[pos];
                    let class = classes.find(a);
                    // only values holding arrays share buffers (a tuple's scalars join its class)
                    let other_live = live.iter().any(|v| classes.find(v) == class && self.is_arr(v));
                    let used_twice = ops.iter().filter(|x| **x == a).count() > 1;
                    if !uniq[a as usize] || other_live || used_twice {
                        sites.push((b, k, pos));
                    }
                }
                for v in inst_uses(inst) {
                    live.add(v);
                }
            }
        }
        // insert, last first so indices stay valid
        sites.sort_by(|x, y| y.cmp(x));
        let mut last = None;
        let mut before = 0; // copies already put in front of this instruction
        for (b, at, pos) in sites {
            before = if last == Some((b, at)) { before + 1 } else { 0 };
            last = Some((b, at));
            let k = at + before;
            let (a, line, x0) = {
                let inst = &self.f.blocks[b as usize].insts[k];
                (inst.op.operands()[pos], inst.line, inst.x0)
            };
            let ty = self.tys[a as usize];
            let name = self.f.var[a as usize].clone();
            let u = self.new_val(ty, name);
            let mut ui = Inst::new(u, Op::Unique(a), line);
            ui.x0 = x0;
            let inst = &mut self.f.blocks[b as usize].insts[k];
            let mut i = 0;
            inst.op.map_operands(&mut |v| {
                let r = if i == pos { u } else { v };
                i += 1;
                r
            });
            if inst.x0 == Some(a) {
                inst.x0 = Some(u);
            }
            self.f.blocks[b as usize].insts.insert(k, ui);
        }
    }

    fn insert_counts(&mut self) {
        let live_in = live_in(&self.f);
        let rpo = self.f.rpo.clone();
        // values released at the start of a block (they die along the edge into it)
        let mut entry_decs: HashMap<B, Vec<V>> = HashMap::new();
        for &b in &rpo {
            if let Term::Br(..) = self.f.term(b) {
                let lo = live_out_of(&self.f, &live_in, b);
                for e in self.f.term(b).edges() {
                    let mut dying = lo.clone();
                    dying.minus(&live_in[e.to as usize]);
                    let ds: Vec<V> = dying.iter().filter(|v| self.owned(*v)).collect();
                    entry_decs.entry(e.to).or_default().extend(ds);
                }
            }
        }
        let inout = self.f.inout;
        for &b in &rpo {
            let mut live = live_out_of(&self.f, &live_in, b);
            let term = self.f.term(b).clone();
            // terminator: consuming uses
            let mut tail: Vec<Inst> = Vec::new();
            let consumed: Vec<V> = match &term {
                Term::Jump(e) => e.args.iter().copied().filter(|v| self.is_arr(*v)).collect(),
                Term::Ret(v, x) => std::iter::once(*v).chain(x.iter().copied()).filter(|v| self.is_arr(*v)).collect(),
                _ => vec![],
            };
            let after: Set = match &term {
                Term::Jump(e) => live_in[e.to as usize].clone(),
                Term::Ret(..) => Set::new(self.f.nvals),
                _ => live.clone(),
            };
            let mut seen = Vec::new();
            for &v in &consumed {
                if seen.contains(&v) {
                    continue;
                }
                seen.push(v);
                let c = consumed.iter().filter(|x| **x == v).count();
                let incs = if !self.owned(v) || after.has(v) { c } else { c - 1 };
                for _ in 0..incs {
                    tail.push(self.rc_inst(Op::Inc(v), 0, None));
                }
            }
            for v in term.uses() {
                live.add(v);
            }
            // instructions, last first
            let insts = std::mem::take(&mut self.f.blocks[b as usize].insts);
            let mut out_rev: Vec<Inst> = tail.into_iter().rev().collect();
            for mut inst in insts.into_iter().rev() {
                let line = inst.line;
                let mut post: Vec<Inst> = Vec::new();
                let mut pre: Vec<Inst> = Vec::new();
                let d = inst.dst;
                if self.owned(d) && !live.has(d) {
                    post.push(self.rc_inst(Op::Dec(d), line, None));
                }
                live.del(d);
                let (cons, borr) = self.consumed_borrowed(&inst.op);
                let mut vs: Vec<V> = cons.clone();
                vs.extend(borr.iter().copied());
                vs.sort();
                vs.dedup();
                let mut moved = Vec::new();
                for v in vs {
                    let c = cons.iter().filter(|x| **x == v).count();
                    let bn = borr.iter().filter(|x| **x == v).count();
                    if !self.owned(v) {
                        for _ in 0..c {
                            pre.push(self.rc_inst(Op::Inc(v), line, None));
                        }
                    } else if live.has(v) || bn > 0 {
                        for _ in 0..c {
                            pre.push(self.rc_inst(Op::Inc(v), line, None));
                        }
                        if !live.has(v) {
                            post.push(self.rc_inst(Op::Dec(v), line, None));
                        }
                    } else {
                        for _ in 1..c {
                            pre.push(self.rc_inst(Op::Inc(v), line, None));
                        }
                        if c >= 1 {
                            moved.push(v);
                        }
                    }
                }
                // what to release if this instruction raises: every owned value held right now,
                // except references a call has already taken over
                let mut held = live.clone();
                for v in inst_uses(&inst) {
                    held.add(v);
                }
                let is_call = matches!(inst.op, Op::Call { .. });
                let mut dec: Vec<V> = held.iter().filter(|v| self.owned(*v) && !(is_call && moved.contains(v))).collect();
                let callee_inout = matches!(inst.op, Op::Call { inout: true, .. });
                let mut u = Unwind::default();
                if let (true, Some(x)) = (inout, inst.x0) {
                    let own_target = matches!(&inst.op, Op::Call { args, inout: true, .. } if args[0] == x);
                    if !own_target {
                        u.drop_callee_final = callee_inout;
                        u.set_final = Some(x);
                        u.final_inc = !self.owned(x);
                        dec.retain(|v| *v != x);
                    }
                } else {
                    u.drop_callee_final = callee_inout;
                }
                u.dec = dec;
                inst.unwind = u;
                for v in inst_uses(&inst) {
                    live.add(v);
                }
                out_rev.extend(post.into_iter().rev());
                out_rev.push(inst);
                out_rev.extend(pre.into_iter().rev());
            }
            // block start: owned parameters that are never used, values dying along the edge in
            let mut head: Vec<Inst> = Vec::new();
            for p in self.f.blocks[b as usize].params.clone() {
                if self.owned(p) && !live.has(p) {
                    head.push(self.rc_inst(Op::Dec(p), 0, None));
                }
            }
            for v in entry_decs.remove(&b).unwrap_or_default() {
                head.push(self.rc_inst(Op::Dec(v), 0, None));
            }
            let mut insts: Vec<Inst> = head;
            insts.extend(out_rev.into_iter().rev());
            // `Undef`s stay first in the entry block (codegen does not care, but listings read better)
            self.f.blocks[b as usize].insts = insts;
        }
    }

    fn rc_inst(&mut self, op: Op, line: u32, x0: Option<V>) -> Inst {
        let d = self.new_val(Ty::K(Kind::Nothing), None);
        let mut i = Inst::new(d, op, line);
        i.x0 = x0;
        i
    }
}
