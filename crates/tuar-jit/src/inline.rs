//! Inlining small functions into the compiled functions that call them.
//!
//! It works on typed SSA, after `comptime::specialise` and before `fuse` and `rc`: the callee's
//! specialisation (itself already inlined into) replaces the call, and ownership, copy on write
//! and what to release after an error are then worked out for the whole. A callee compiled in the
//! same request is finished first, so inlining goes bottom up; one that is being worked on
//! (recursion) stays a call.
//!
//! An inlined instruction still names its own function in errors and stack traces: its `line`
//! holds, above [`LINE_BITS`], a position in `Func::inlined`.
use crate::infer::{Target, Ty};
use crate::ir::*;
use std::collections::{HashMap, HashSet};
use tuar_vm::tier::Kind;
use tuar_vm::value::Sym;

/// A line number is below this; what is above is 1 + the position in `Func::inlined`.
pub const LINE_BITS: u32 = 20;
const MAX_INLINED: usize = (1 << (32 - LINE_BITS)) - 2;
/// Most instructions of a function that is inlined.
const MAX_CALLEE: usize = 80;
/// Inlining stops when a function has this many instructions.
const MAX_CALLER: usize = 4000;

/// A function with a loop stays a call where more numbers than this are in use across it: there are
/// 16 registers for them, and a loop among more values than fit spills and reloads some of them
/// in every iteration. (The call itself costs little next to a loop.)
const MAX_ACROSS_LOOP: usize = 12;

/// A call that was inlined: the function called, its file, and the call's own `line` (which may
/// itself be in an inlined function).
#[derive(Clone, Debug)]
pub struct Inlined {
    pub name: Sym,
    pub file: Sym,
    pub call: u32,
}

/// The line of an instruction, and the position in `Func::inlined` of the function it is from.
pub fn split_line(line: u32) -> (u32, Option<usize>) {
    (line & ((1 << LINE_BITS) - 1), (line >> LINE_BITS).checked_sub(1).map(|i| i as usize))
}

/// A function ready to be compiled or inlined, with the types of its values and its call targets.
#[derive(Clone)]
pub struct Body {
    pub f: Func,
    pub tys: Vec<Ty>,
    pub targets: Vec<Option<Target>>,
}

/// Instructions that become code.
fn size(f: &Func) -> usize {
    f.rpo.iter().flat_map(|b| &f.blocks[*b as usize].insts).filter(|i| !matches!(i.op, Op::Const(_) | Op::Final(_) | Op::FinalAt(..) | Op::MkTuple(_) | Op::MkNamed(..) | Op::MkClosure(..) | Op::Part(..))).count()
}

pub fn small(f: &Func) -> bool {
    size(f) <= MAX_CALLEE && f.globals.is_empty()
}

/// How many floating-point registers a value of this kind takes.
fn floats(k: Kind) -> usize {
    match k {
        Kind::Float => 1,
        k => k.elts().map_or(0, |ks| ks.iter().map(|k| floats(*k)).sum()),
    }
}

fn has_loop(f: &Func) -> bool {
    let mut seen = vec![false; f.blocks.len()];
    f.rpo.iter().any(|&b| {
        seen[b as usize] = true;
        f.term(b).edges().iter().any(|e| seen[e.to as usize])
    })
}

/// The calls across which more than `MAX_ACROSS_LOOP` numbers are in use.
fn crowded(me: &Body) -> HashSet<V> {
    let f = &me.f;
    let mut out = HashSet::new();
    let size = |v: V| match me.tys[v as usize] {
        Ty::K(k) => floats(k),
        Ty::Bottom => 0,
    };
    let calls = |b: &B| f.blocks[*b as usize].insts.iter().any(|i| matches!(i.op, Op::Call { .. }));
    if !f.rpo.iter().any(calls) || (0..f.nvals).map(size).sum::<usize>() <= MAX_ACROSS_LOOP {
        return out;
    }
    let mut constant = vec![false; f.nvals as usize];
    f.rpo.iter().flat_map(|b| &f.blocks[*b as usize].insts).for_each(|i| constant[i.dst as usize] = matches!(i.op, Op::Const(_)));
    let live_in = crate::rc::live_in(f);
    for b in f.rpo.iter().filter(|b| calls(b)) {
        let mut live = crate::rc::live_out_of(f, &live_in, *b);
        f.term(*b).uses().into_iter().for_each(|v| live.add(v));
        for i in f.blocks[*b as usize].insts.iter().rev() {
            live.del(i.dst);
            if matches!(i.op, Op::Call { .. }) && live.iter().filter(|v| !constant[*v as usize]).map(size).sum::<usize>() > MAX_ACROSS_LOOP {
                out.insert(i.dst);
            }
            i.op.operands().into_iter().for_each(|v| live.add(v));
        }
    }
    out
}

/// Inline into `me` every call `callee` gives a body for (arguments: the call's target and its
/// argument kinds). Returns whether there was one.
pub fn inline_calls(me: &mut Body, callee: &mut dyn FnMut(Target, &[Kind]) -> Option<std::rc::Rc<Callee>>) -> bool {
    let mut any = false;
    let mut total = size(&me.f);
    let crowded = crowded(me);
    // the blocks of `me` itself (a callee's own calls were considered when it was made)
    for b in me.f.rpo.clone() {
        let mut b = b;
        let mut k = 0;
        while k < me.f.blocks[b as usize].insts.len() {
            let inst = &me.f.blocks[b as usize].insts[k];
            k += 1;
            let Op::Call { args, site, inout, .. } = &inst.op else { continue };
            let Some(Some(target @ Target::User { .. })) = me.targets.get(*site as usize).copied() else { continue };
            let kinds: Option<Vec<Kind>> = args
                .iter()
                .map(|a| match me.tys[*a as usize] {
                    Ty::K(k) => Some(k),
                    Ty::Bottom => None,
                })
                .collect();
            let Some(g) = kinds.and_then(|ks| callee(target, &ks)) else { continue };
            let mask = g.body.f.inout_mask();
            if mask != 0 && !*inout || g.ret == Ty::Bottom || total + size(&g.body.f) > MAX_CALLER || me.f.inlined.len() + g.body.f.inlined.len() >= MAX_INLINED || crowded.contains(&inst.dst) && has_loop(&g.body.f) {
                continue;
            }
            // after an error this function hands back its first argument as it was then: that is
            // only known if the callee's own first argument is it, or the callee cannot change it
            if let Some(x) = inst.x0 {
                if args.iter().enumerate().any(|(i, a)| *a == x && i > 0 && i < 64 && mask >> i & 1 != 0) {
                    continue;
                }
            }
            total += size(&g.body.f);
            b = splice(me, b, k - 1, &g);
            k = 0;
            any = true;
        }
    }
    if any {
        me.f.compute_rpo();
        clean(me);
        me.f.calls_user = me.f.rpo.iter().flat_map(|b| &me.f.blocks[*b as usize].insts).any(|i| match &i.op {
            Op::Call { site, .. } => matches!(me.targets.get(*site as usize), Some(Some(Target::User { .. }))),
            Op::CallVal { .. } | Op::BcastVal { .. } | Op::Bcast { .. } => true,
            _ => false,
        });
    }
    any
}

/// What is inlined for a call.
pub struct Callee {
    pub body: Body,
    pub ret: Ty,
    pub name: Sym,
    pub file: Sym,
    /// What it may write in mutable structs, and the in-out arguments it hands back unchanged
    /// (`effects.rs`).
    pub writes: crate::effects::Writes,
    pub same: u64,
}

/// Replace the call at `blocks[b].insts[k]` by the callee's body. Returns the block that the code
/// after the call is now in.
fn splice(me: &mut Body, b: B, k: usize, callee: &Callee) -> B {
    let g = &callee.body.f;
    let f = &mut me.f;
    let call = f.blocks[b as usize].insts[k].clone();
    let Op::Call { args, .. } = &call.op else { unreachable!() };
    let (vbase, bbase, sbase) = (f.nvals, f.blocks.len() as B, f.ncalls);
    f.nvals += g.nvals;
    f.var.extend(g.var.iter().cloned());
    me.tys.resize(vbase as usize, Ty::Bottom);
    me.tys.extend(callee.body.tys.iter().copied());
    me.tys.resize(f.nvals as usize, Ty::Bottom);
    f.ncalls += g.ncalls;
    me.targets.resize(sbase as usize, None);
    me.targets.extend(callee.body.targets.iter().copied());
    me.targets.resize(f.ncalls as usize, None);
    // positions in `inlined`: this call, then those inside the callee
    let ibase = f.inlined.len() as u32;
    f.inlined.push(Inlined { name: callee.name.clone(), file: callee.file.clone(), call: call.line });
    let line = |l: u32| match split_line(l) {
        (l, None) => l | (ibase + 1) << LINE_BITS,
        (l, Some(i)) => l | (ibase + 2 + i as u32) << LINE_BITS,
    };
    f.inlined.extend(g.inlined.iter().map(|x| Inlined { call: line(x.call), ..x.clone() }));
    // this function's in-out argument during the call: the callee's own one, or left alone
    let same = f.inout && g.inout && call.x0.is_some() && args.first().copied() == call.x0;
    let cont = bbase + g.blocks.len() as B;
    let rv = |v: V| v + vbase;
    for blk in &g.blocks {
        let mut nb = Block { params: blk.params.iter().map(|p| rv(*p)).collect(), insts: Vec::with_capacity(blk.insts.len()), term: None };
        for inst in &blk.insts {
            let mut i = inst.clone();
            i.dst = rv(i.dst);
            i.op.map_operands(&mut |v| rv(v));
            match &mut i.op {
                Op::NewVec { like, .. } => *like = rv(*like),
                Op::Call { site, .. } | Op::CallVal { site, .. } | Op::BcastVal { site, .. } => *site += sbase,
                _ => {}
            }
            i.line = line(i.line);
            i.x0 = if same { i.x0.map(rv) } else { call.x0 };
            nb.insts.push(i);
        }
        nb.term = blk.term.clone().map(|t| match t {
            Term::Ret(v, x) => Term::Jump(Edge { to: cont, args: std::iter::once(rv(v)).chain(x.into_iter().map(rv)).collect() }),
            mut t => {
                t.map_uses(&mut |v| rv(v));
                for e in t.edges_mut() {
                    e.to += bbase;
                    e.args.iter_mut().for_each(|a| *a = rv(*a));
                }
                t
            }
        });
        f.blocks.push(nb);
    }
    f.unrolled.extend(g.unrolled.iter().map(|u| Unrolled { block: u.block + bbase, bounds: u.bounds.iter().map(|v| rv(*v)).collect() }));
    // the result, and the in-out arguments' final values in the callee's order
    let r = f.new_val(None);
    me.tys.push(callee.ret);
    let mask = g.inout_mask();
    let mut fins: Vec<(u32, V)> = Vec::new();
    for i in (0..64).filter(|i| mask >> i & 1 != 0) {
        fins.push((i, f.new_val(None)));
        me.tys.push(me.tys[args[i as usize] as usize]);
    }
    let tail = f.blocks[b as usize].insts.split_off(k + 1);
    f.blocks[b as usize].insts.pop();
    let term = f.blocks[b as usize].term.take();
    f.blocks[b as usize].term = Some(Term::Jump(Edge { to: bbase, args: args.clone() }));
    f.blocks.push(Block { params: std::iter::once(r).chain(fins.iter().map(|x| x.1)).collect(), insts: tail, term });
    let mut subst: HashMap<V, V> = HashMap::new();
    subst.insert(call.dst, r);
    for blk in &mut f.blocks {
        blk.insts.retain(|i| {
            let at = match i.op {
                Op::Final(c) if c == call.dst => 0,
                Op::FinalAt(c, k) if c == call.dst => k,
                _ => return true,
            };
            let v = fins.iter().find(|x| x.0 == at).expect("a final value the callee gives");
            subst.insert(i.dst, v.1);
            false
        });
    }
    crate::ad::apply_subst(f, &subst);
    cont
}

/// After inlining: merges of one value, elements of tuples made here, and values nothing uses.
pub fn clean(me: &mut Body) {
    crate::ad::remove_trivial_params(&mut me.f);
    let f = &mut me.f;
    let mut made: HashMap<V, Vec<V>> = HashMap::new();
    for &b in &f.rpo {
        for i in &f.blocks[b as usize].insts {
            if let Op::MkTuple(xs) | Op::MkNamed(_, xs) | Op::MkClosure(_, xs) = &i.op {
                made.insert(i.dst, xs.clone());
            }
        }
    }
    let mut subst = HashMap::new();
    for &b in &f.rpo {
        for i in &f.blocks[b as usize].insts {
            if let Op::Part(t, j) = &i.op {
                if let Some(x) = made.get(t).and_then(|xs| xs.get(*j as usize)) {
                    if me.tys[*x as usize] == me.tys[i.dst as usize] {
                        subst.insert(i.dst, *x);
                    }
                }
            }
        }
    }
    for blk in &mut f.blocks {
        blk.insts.retain(|i| !subst.contains_key(&i.dst));
    }
    crate::ad::apply_subst(f, &subst);
    loop {
        let used = crate::comptime::uses(f);
        let mut any = false;
        for &b in &f.rpo {
            let insts = &mut f.blocks[b as usize].insts;
            let n = insts.len();
            insts.retain(|i| used[i.dst as usize] || !matches!(i.op, Op::Const(_) | Op::MkTuple(_) | Op::MkNamed(..) | Op::MkClosure(..) | Op::Part(..) | Op::GetField(..) | Op::Len(_)));
            any |= insts.len() != n;
        }
        if !any {
            break;
        }
    }
    // (the entry block of an inlined function that only jumps on needs no block of its own, but
    // Cranelift merges those)
}
