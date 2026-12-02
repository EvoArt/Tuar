//! Automatic differentiation as a transform of typed SSA (PLAN.md decision 6; design notes in
//! docs/autodiff.md).
//!
//! A derivative request names a method (or closure) and the kinds of its arguments. The method's
//! SSA is *flattened* first: every call of a user function is inlined (recursively, including
//! the standard library's Tuar code such as `logpdf(::Normal, x)`), and structs and tuples that
//! only carry values from a constructor to a field access are scalar-replaced. What is left
//! is one function over scalars, arrays and built-in operations, each of which has a
//! derivative rule. Then:
//!
//! - `rev.rs` (reverse mode) generates one function that runs the primal forward, recording on a
//!   tape the values and branch decisions the reverse sweep needs, then runs the adjoint code
//!   backwards over the blocks actually executed, and returns `(f, ∇f)` (or `(f, J'w)`);
//! - `fwd.rs` (forward mode) interleaves tangent code with the primal and returns `(f, Tuar v)`.
//!
//! Hessian-vector products are reverse mode applied to the forward-mode function. The generated
//! functions are ordinary SSA: they go through type inference, reference counting and Cranelift
//! like any other specialisation, and are cached per method, argument kinds and mode.
pub mod fwd;
pub mod rev;
mod rules;

use crate::Jit;
use crate::build;
use crate::infer::{self, IResult, Target, Ty, Typed, bail};
use crate::ir::*;
use tuar_vm::interp::Interp;
use tuar_vm::lower::{BinOp, Lambda};
use tuar_vm::tier::{AdMode, Kind};
use tuar_vm::value::Value;
use rules::E;
use std::collections::HashMap;
use std::rc::Rc;

/// Rounds of inlining before giving up (a recursive function never runs out of calls).
const MAX_ROUNDS: usize = 40;
/// Calls inlined into one derivative before giving up.
const MAX_INLINED: usize = 5000;

/// A function with every user call inlined, typed for the requested argument kinds.
pub struct Flat {
    pub f: Func,
    pub t: Typed,
    /// Kinds of its parameters: the arguments, then the globals it reads (`Func::globals`).
    pub kinds: Vec<Kind>,
}

/// The derivative code for `lam` (a closure's captured values are parameters after its own) for
/// arguments of kinds `kinds`, and the kinds of the derivative function's parameters.
pub fn derive(jit: &mut Jit, it: &Interp, lam: &Lambda, closure: bool, kinds: &[Kind], mode: AdMode) -> IResult<(Func, Vec<Kind>)> {
    // inference creates specialisations of the callees it sees; they are not compiled
    let (nspecs, nmap) = (jit.specs.len(), jit.map.len());
    let r = derive_in(jit, it, lam, closure, kinds, mode);
    if jit.specs.len() > nspecs || jit.map.len() > nmap {
        jit.specs.truncate(nspecs);
        jit.map.retain(|_, sid| *sid < nspecs);
    }
    r
}

fn derive_in(jit: &mut Jit, it: &Interp, lam: &Lambda, closure: bool, kinds: &[Kind], mode: AdMode) -> IResult<(Func, Vec<Kind>)> {
    let kx = kinds[0];
    if !matches!(kx, Kind::Float | Kind::VecF | Kind::MatF) {
        return bail(format!("cannot differentiate with respect to a {}", kx.name()));
    }
    let flat = flatten(jit, it, lam, closure, kinds)?;
    let kinds = &flat.kinds[..];
    let ret = match flat.t.ret {
        Ty::K(k) => k,
        Ty::Bottom => return bail("the function never returns"),
    };
    let scalar_out = |what: &str| -> IResult<()> {
        match ret {
            Kind::Float => Ok(()),
            k => bail(format!("{what} needs a function returning a Float64, this one returns {}", k.name())),
        }
    };
    let with_seed = |seed: Kind| -> Vec<Kind> {
        let mut ps = vec![kx, seed];
        ps.extend_from_slice(&kinds[1..]);
        ps
    };
    let out = match mode {
        AdMode::Gradient => {
            scalar_out("gradient")?;
            (rev::reverse(it, &flat, false)?, kinds.to_vec())
        }
        AdMode::Vjp => {
            if !matches!(ret, Kind::Float | Kind::VecF | Kind::MatF) {
                return bail(format!("vjp needs a function returning Float64 values, this one returns {}", ret.name()));
            }
            (rev::reverse(it, &flat, true)?, with_seed(ret))
        }
        AdMode::Jvp => {
            if !matches!(ret, Kind::Float | Kind::VecF | Kind::MatF) {
                return bail(format!("forward mode needs a function returning Float64 values, this one returns {}", ret.name()));
            }
            (fwd::forward(it, &flat, false)?, with_seed(kx))
        }
        AdMode::Hvp => {
            scalar_out("hessian")?;
            let ps = with_seed(kx);
            let ff = fwd::forward(it, &flat, true)?;
            let t = infer::infer(it, jit, &ff, &ps)?;
            (rev::reverse(it, &Flat { f: ff, t, kinds: ps.clone() }, false)?, ps)
        }
    };
    Ok(out)
}

// ----------------------------------------------------------------------------- flattening

/// Build `lam`'s SSA and inline every call of a user function, then scalar-replace structs and
/// tuples, until no user call is left.
pub fn flatten(jit: &mut Jit, it: &Interp, lam: &Lambda, closure: bool, kinds: &[Kind]) -> IResult<Flat> {
    let _ = closure;
    let mut f = build::build_with(it, lam, true)?;
    if f.inout {
        return bail("cannot differentiate a `!` function");
    }
    let mut kinds = kinds.to_vec();
    for &g in &f.globals {
        match Kind::of(&it.globals[g as usize]) {
            Some(k) => kinds.push(k),
            None => return bail(format!("the global `{}` has a type the JIT does not support", it.global_names[g as usize])),
        }
    }
    let kinds = &kinds[..];
    if f.blocks[0].params.len() != kinds.len() {
        return bail("wrong number of arguments");
    }
    f.unrolled.clear();
    let mut cache: HashMap<*const Lambda, Rc<Func>> = HashMap::new();
    let mut inlined = 0;
    let mut rounds = 0;
    loop {
        let t = infer::infer(it, jit, &f, kinds)?;
        // direct calls of functions and closures, known values, unreachable code
        let pending = f.rpo.iter().filter(|b| t.reach[**b as usize]).any(|b| {
            f.blocks[*b as usize].insts.iter().any(|i| match &i.op {
                // an `ntuple` or `map` to unroll
                Op::Call { f: g, site, .. } if t.targets[*site as usize].is_none() && crate::comptime::unrolled_name(it, g).is_some() => t.tys[i.dst as usize] == Ty::Bottom,
                Op::Call { site, .. } | Op::CallVal { site, .. } => {
                    let returns = match t.targets[*site as usize] {
                        Some(Target::User { .. }) => true,
                        Some(Target::Rt(fid)) => &*it.fns[fid as usize].name != "error",
                        _ => false,
                    };
                    returns && t.tys[i.dst as usize] == Ty::Bottom
                }
                Op::BcastVal { .. } | Op::Bcast { .. } => t.tys[i.dst as usize] == Ty::Bottom,
                _ => false,
            })
        });
        if let Some((nf, ..)) = crate::comptime::specialise(it, &f, &t, !pending)? {
            if changes(&f, &nf) {
                f = nf;
                continue;
            }
        }
        let mut calls = Vec::new();
        for &b in &f.rpo {
            for (k, inst) in f.blocks[b as usize].insts.iter().enumerate() {
                if let Op::Call { site, .. } = &inst.op {
                    if let Some(Target::User { fid, m }) = t.targets[*site as usize] {
                        calls.push((b, k, fid, m));
                    }
                }
            }
        }
        if calls.is_empty() && expand_broadcasts(it, &mut f, &t) {
            f.compute_rpo();
            continue;
        }
        if calls.is_empty() {
            if remove_trivial_params(&mut f) | scalar_replace(it, &mut f, &t)? {
                continue;
            }
            return Ok(Flat { f, t, kinds: kinds.to_vec() });
        }
        rounds += 1;
        if rounds > MAX_ROUNDS || inlined > MAX_INLINED {
            let names: Vec<String> = calls.iter().take(3).map(|c| it.fns[c.2 as usize].name.to_string()).collect();
            return bail(format!("recursive functions are not supported (still calling {} after inlining {inlined} calls)", names.join(", ")));
        }
        // last first, so the positions of the others stay valid
        calls.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
        for (b, k, fid, m) in calls {
            let clam = tuar_vm::tier::lambda_of(it, fid, m);
            let g = match cache.get(&Rc::as_ptr(&clam)) {
                Some(g) => g.clone(),
                None => {
                    let g = Rc::new(build::build(it, &clam).map_err(|e| infer::Bail(format!("{}: {}", clam.name, e.0)))?);
                    cache.insert(Rc::as_ptr(&clam), g.clone());
                    g
                }
            };
            if g.inout && !matches!(f.blocks[b as usize].insts[k].op, Op::Call { inout: true, .. }) {
                return bail(format!("{}: in-out function called without write-back", clam.name));
            }
            inline(&mut f, b, k, &g);
            inlined += 1;
        }
        f.compute_rpo();
    }
}

/// Did `comptime::specialise` change anything (it always runs for functions that make closures)?
fn changes(f: &Func, g: &Func) -> bool {
    let count = |f: &Func| f.rpo.iter().map(|b| f.blocks[*b as usize].insts.len()).sum::<usize>();
    let left = |f: &Func, skip: fn(&Op) -> bool| f.rpo.iter().flat_map(|b| f.blocks[*b as usize].insts.iter()).filter(|i| !skip(&i.op)).count();
    let constant = |o: &Op| matches!(o, Op::Const(_));
    let direct = |o: &Op| !matches!(o, Op::CallVal { .. } | Op::BcastVal { .. });
    f.rpo != g.rpo || count(f) != count(g) || left(f, constant) != left(g, constant) || left(f, direct) != left(g, direct)
}

/// Replace the call at `f.blocks[b].insts[k]` by a copy of `g`'s body: the block is split at the
/// call, the callee's entry takes the arguments, its returns jump to the continuation, whose
/// parameters stand for the call's result (and in-out final value).
fn inline(f: &mut Func, b: B, k: usize, g: &Func) {
    let call = f.blocks[b as usize].insts[k].clone();
    let Op::Call { args, inout, .. } = &call.op else { unreachable!() };
    let (vbase, bbase, sbase) = (f.nvals, f.blocks.len() as B, f.ncalls);
    f.nvals += g.nvals;
    f.var.extend(g.var.iter().cloned());
    f.ncalls += g.ncalls;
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
                Op::Call { site, .. } => *site += sbase,
                _ => {}
            }
            i.x0 = None;
            i.unwind = Unwind::default();
            nb.insts.push(i);
        }
        nb.term = blk.term.clone().map(|t| match t {
            Term::Ret(v, x) => Term::Jump(Edge { to: cont, args: std::iter::once(rv(v)).chain(x.map(rv)).collect() }),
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
    let r = f.new_val(None);
    let fin = if *inout && g.inout { Some(f.new_val(None)) } else { None };
    let tail = f.blocks[b as usize].insts.split_off(k + 1);
    f.blocks[b as usize].insts.pop();
    let term = f.blocks[b as usize].term.take();
    f.blocks[b as usize].term = Some(Term::Jump(Edge { to: bbase, args: args.clone() }));
    f.blocks.push(Block { params: std::iter::once(r).chain(fin).collect(), insts: tail, term });
    // the call's result is the continuation's parameter; its final value the second one
    let mut subst: HashMap<V, V> = HashMap::new();
    subst.insert(call.dst, r);
    if let Some(fin) = fin {
        for blk in &mut f.blocks {
            blk.insts.retain(|i| match i.op {
                Op::Final(c) if c == call.dst => {
                    subst.insert(i.dst, fin);
                    false
                }
                _ => true,
            });
        }
    }
    apply_subst(f, &subst);
}

/// `g.(args...)` with a user function `g`, one vector argument and scalars otherwise: an
/// explicit loop calling `g` (inlined in the next round), so its derivative comes from `g`'s
/// body. Returns whether any was expanded.
fn expand_broadcasts(it: &Interp, f: &mut Func, t: &Typed) -> bool {
    let kind = |v: V| match t.tys.get(v as usize) {
        Some(Ty::K(k)) => Some(*k),
        _ => None,
    };
    let mut todo = Vec::new();
    for &b in &f.rpo {
        for (k, inst) in f.blocks[b as usize].insts.iter().enumerate() {
            let Op::Bcast { f: Value::Func(fid), op: None, args } = &inst.op else { continue };
            if it.fns[*fid as usize].methods.is_empty() {
                continue;
            }
            let ks: Option<Vec<Kind>> = args.iter().map(|a| kind(*a)).collect();
            let Some(ks) = ks else { continue };
            let vecs: Vec<usize> = (0..ks.len()).filter(|i| matches!(ks[*i], Kind::VecF | Kind::VecI | Kind::VecB)).collect();
            if vecs.len() == 1 && ks.iter().all(|k| matches!(k, Kind::VecF | Kind::VecI | Kind::VecB | Kind::Float | Kind::Int | Kind::Bool)) {
                todo.push((b, k, *fid, vecs[0]));
            }
        }
    }
    todo.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
    let any = !todo.is_empty();
    for (b, k, fid, pos) in todo {
        let inst = f.blocks[b as usize].insts[k].clone();
        let Op::Bcast { f: fv, args, .. } = &inst.op else { unreachable!() };
        let line = inst.line;
        let tail = f.blocks[b as usize].insts.split_off(k + 1);
        f.blocks[b as usize].insts.pop();
        let term = f.blocks[b as usize].term.take();
        let nb = f.blocks.len() as B;
        let (h, body, exit) = (nb, nb + 1, nb + 2);
        f.blocks.extend([Block::default(), Block::default(), Block { params: vec![], insts: tail, term }]);
        let push = |f: &mut Func, blk: B, op: Op| {
            let d = f.new_val(None);
            f.blocks[blk as usize].insts.push(Inst::new(d, op, line));
            d
        };
        let arr = args[pos];
        let n = push(f, b, Op::Len(arr));
        let one = push(f, b, Op::Const(Lit::Int(1)));
        let y0 = push(f, b, Op::NewVec { len: n, like: n, any: false });
        f.blocks[b as usize].term = Some(Term::Jump(Edge { to: h, args: vec![one, y0] }));
        let i = f.new_val(None);
        let y = f.new_val(None);
        f.blocks[h as usize].params = vec![i, y];
        let c = push(f, h, Op::Bin(BinOp::Le, i, n));
        f.blocks[h as usize].term = Some(Term::Br(c, Edge { to: body, args: vec![] }, Edge { to: exit, args: vec![] }));
        let e = push(f, body, Op::Elt(arr, vec![i]));
        let cargs: Vec<V> = args.iter().enumerate().map(|(j, a)| if j == pos { e } else { *a }).collect();
        let site = f.ncalls;
        f.ncalls += 1;
        let r = push(f, body, Op::Call { f: fv.clone(), name: it.fns[fid as usize].name.clone(), args: cargs, site, inout: false });
        // the element type of the result is that of the calls
        if let Op::NewVec { like, .. } = &mut f.blocks[b as usize].insts.last_mut().unwrap().op {
            *like = r;
        }
        let y2 = push(f, body, Op::SetElt(y, vec![i], r));
        let one2 = push(f, body, Op::Const(Lit::Int(1)));
        let i2 = push(f, body, Op::Bin(BinOp::Add, i, one2));
        f.blocks[body as usize].term = Some(Term::Jump(Edge { to: h, args: vec![i2, y2] }));
        let mut subst = HashMap::new();
        subst.insert(inst.dst, y);
        apply_subst(f, &subst);
    }
    any
}

/// Drop block parameters that receive one value along every edge (an inlined call's result
/// has one return to pass), so later passes see the value itself. Returns whether any went.
pub fn remove_trivial_params(f: &mut Func) -> bool {
    let mut subst: HashMap<V, V> = HashMap::new();
    let res = |s: &HashMap<V, V>, mut v: V| {
        while let Some(w) = s.get(&v) {
            v = *w;
        }
        v
    };
    loop {
        let mut changed = false;
        let mut incoming: HashMap<B, Vec<Vec<V>>> = HashMap::new();
        for &b in &f.rpo {
            for e in f.term(b).edges() {
                incoming.entry(e.to).or_default().push(e.args.clone());
            }
        }
        for &b in &f.rpo[1..] {
            let Some(inc) = incoming.get(&b) else { continue };
            for (i, &p) in f.blocks[b as usize].params.iter().enumerate() {
                if subst.contains_key(&p) {
                    continue;
                }
                let mut same: Option<V> = None;
                let mut trivial = true;
                for args in inc {
                    let a = res(&subst, args[i]);
                    if a == p || Some(a) == same {
                        continue;
                    }
                    if same.is_some() {
                        trivial = false;
                        break;
                    }
                    same = Some(a);
                }
                if let (true, Some(w)) = (trivial, same) {
                    subst.insert(p, w);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    if subst.is_empty() {
        return false;
    }
    let keep: Vec<Vec<bool>> = f.blocks.iter().map(|blk| blk.params.iter().map(|p| !subst.contains_key(p)).collect()).collect();
    for blk in &mut f.blocks {
        blk.params.retain(|p| !subst.contains_key(p));
        if let Some(t) = &mut blk.term {
            for e in t.edges_mut() {
                let k = &keep[e.to as usize];
                let mut i = 0;
                e.args.retain(|_| {
                    i += 1;
                    k[i - 1]
                });
            }
        }
    }
    apply_subst(f, &subst);
    true
}

/// Drop block parameters that only pass one value along (`remove_trivial_params`) or whose
/// value nothing uses: the reverse sweep threads every adjoint and loop counter through every
/// block, and this leaves only the ones live there.
pub fn prune_params(f: &mut Func) {
    while remove_trivial_params(f) | remove_dead_params(f) {}
}

/// Drop block parameters (not the entry's) whose value is used by no instruction or
/// terminator, directly or through other block parameters. Returns whether any went.
fn remove_dead_params(f: &mut Func) -> bool {
    let mut need = vec![false; f.nvals as usize];
    for &b in &f.rpo {
        let blk = &f.blocks[b as usize];
        for inst in &blk.insts {
            for o in inst.op.operands() {
                need[o as usize] = true;
            }
            if let Op::NewVec { like, .. } = &inst.op {
                need[*like as usize] = true;
            }
        }
        for u in f.term(b).uses() {
            need[u as usize] = true;
        }
    }
    // the entry's parameters, and those of blocks never reached (left alone)
    let mut reached = vec![false; f.blocks.len()];
    for &b in &f.rpo {
        reached[b as usize] = true;
    }
    for (b, blk) in f.blocks.iter().enumerate() {
        if b == 0 || !reached[b] {
            for p in &blk.params {
                need[*p as usize] = true;
            }
        }
    }
    loop {
        let mut changed = false;
        for &b in &f.rpo {
            for e in f.term(b).edges() {
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    if need[*p as usize] && !need[*a as usize] {
                        need[*a as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let keep: Vec<Vec<bool>> = f.blocks.iter().map(|blk| blk.params.iter().map(|p| need[*p as usize]).collect()).collect();
    if keep.iter().all(|k| k.iter().all(|x| *x)) {
        return false;
    }
    for blk in &mut f.blocks {
        blk.params.retain(|p| need[*p as usize]);
        if let Some(t) = &mut blk.term {
            for e in t.edges_mut() {
                let k = &keep[e.to as usize];
                let mut i = 0;
                e.args.retain(|_| {
                    i += 1;
                    k[i - 1]
                });
            }
        }
    }
    true
}

/// Replace uses of values (`subst` may chain).
pub fn apply_subst(f: &mut Func, subst: &HashMap<V, V>) {
    if subst.is_empty() {
        return;
    }
    let res = |mut v: V| {
        while let Some(w) = subst.get(&v) {
            v = *w;
        }
        v
    };
    for blk in &mut f.blocks {
        for inst in &mut blk.insts {
            inst.op.map_operands(&mut |v| res(v));
            if let Op::NewVec { like, .. } = &mut inst.op {
                *like = res(*like);
            }
            inst.x0 = inst.x0.map(res);
        }
        if let Some(t) = &mut blk.term {
            t.map_uses(&mut |v| res(v));
            for e in t.edges_mut() {
                e.args.iter_mut().for_each(|a| *a = res(*a));
            }
        }
    }
}

/// `s.field` of a struct built in the function, `t[i]` / destructuring of a tuple built in it:
/// the value itself (an Int stored in a Float64 field is converted). Returns whether anything
/// changed.
fn scalar_replace(it: &Interp, f: &mut Func, t: &Typed) -> IResult<bool> {
    let mut defs: HashMap<V, Op> = HashMap::new();
    let mut ints: HashMap<V, i64> = HashMap::new();
    for blk in &f.blocks {
        for inst in &blk.insts {
            match &inst.op {
                Op::NewStruct(..) | Op::MkTuple(_) | Op::MkClosure(..) | Op::TypeAssert(..) => {
                    defs.insert(inst.dst, inst.op.clone());
                }
                Op::Const(Lit::Int(i)) => {
                    ints.insert(inst.dst, *i);
                }
                _ => {}
            }
        }
    }
    // through type assertions
    let root = |mut v: V| loop {
        match defs.get(&v) {
            Some(Op::TypeAssert(a, _)) => v = *a,
            _ => return v,
        }
    };
    let ty = |v: V| match t.tys.get(v as usize) {
        Some(Ty::K(k)) => Some(*k),
        _ => None,
    };
    let mut subst = HashMap::new();
    let mut convert: Vec<(V, V)> = Vec::new();
    for blk in &f.blocks {
        for inst in &blk.insts {
            let to = match &inst.op {
                Op::GetField(o, field) => match defs.get(&root(*o)) {
                    Some(Op::NewStruct(def, xs)) => {
                        let d = &it.types.structs[*def as usize];
                        let i = d.fields.iter().position(|f| f == field);
                        let layout = tuar_vm::tier::struct_layout(*def);
                        match (i, layout) {
                            (Some(i), Some(l)) => {
                                if l[i] == Kind::Float && ty(xs[i]) == Some(Kind::Int) {
                                    convert.push((inst.dst, xs[i]));
                                    None
                                } else {
                                    Some(xs[i])
                                }
                            }
                            _ => None,
                        }
                    }
                    _ => None,
                },
                Op::Part(tv, i) => match defs.get(&root(*tv)) {
                    Some(Op::MkTuple(xs) | Op::MkClosure(_, xs)) => xs.get(*i as usize).copied(),
                    _ => None,
                },
                Op::Index(tv, idx) if idx.len() == 1 => match (defs.get(&root(*tv)), ints.get(&idx[0])) {
                    (Some(Op::MkTuple(xs)), Some(k)) if *k >= 1 => xs.get(*k as usize - 1).copied(),
                    _ => None,
                },
                _ => None,
            };
            if let Some(x) = to {
                subst.insert(inst.dst, x);
            }
        }
    }
    if subst.is_empty() && convert.is_empty() {
        return Ok(false);
    }
    let float = match it.global_value("float") {
        Some(v @ Value::Func(_)) => v.clone(),
        _ => return bail("`float` is not defined"),
    };
    for blk in &mut f.blocks {
        blk.insts.retain(|i| !subst.contains_key(&i.dst));
        for inst in &mut blk.insts {
            if let Some((_, x)) = convert.iter().find(|(d, _)| *d == inst.dst) {
                inst.op = Op::Call { f: float.clone(), name: Rc::from("float"), args: vec![*x], site: f.ncalls, inout: false };
                f.ncalls += 1;
            }
        }
    }
    apply_subst(f, &subst);
    Ok(true)
}

// ----------------------------------------------------------------------------- analyses

/// Can values of this kind carry a derivative?
pub fn diff_kind(k: Kind) -> bool {
    match k {
        Kind::Float | Kind::VecF | Kind::MatF => true,
        Kind::Struct(def) => tuar_vm::tier::struct_layout(def).is_some_and(|l| l.contains(&Kind::Float)),
        Kind::Tuple(_) | Kind::Closure(_) | Kind::SArr(_) => k.elts().unwrap().iter().any(|k| diff_kind(*k)),
        _ => false,
    }
}

pub fn is_arr(k: Option<Kind>) -> bool {
    matches!(k, Some(Kind::VecF | Kind::MatF))
}

/// Activity: `varied` values depend on the active parameters, `useful` ones influence the
/// result. Only values that are both need derivative code.
pub fn activity(f: &Func, tys: &[Ty], active_params: &[V]) -> Vec<bool> {
    let n = f.nvals as usize;
    let diff = |v: V| matches!(tys.get(v as usize), Some(Ty::K(k)) if diff_kind(*k));
    let mut varied = vec![false; n];
    for p in active_params {
        varied[*p as usize] = diff(*p);
    }
    loop {
        let mut changed = false;
        for &b in &f.rpo {
            for inst in &f.blocks[b as usize].insts {
                let d = inst.dst as usize;
                if !varied[d] && diff(inst.dst) && inst.op.operands().iter().any(|o| varied[*o as usize]) {
                    varied[d] = true;
                    changed = true;
                }
            }
            for e in f.term(b).edges() {
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    if varied[*a as usize] && !varied[*p as usize] && diff(*p) {
                        varied[*p as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut useful = vec![false; n];
    for &b in &f.rpo {
        if let Term::Ret(v, _) = f.term(b) {
            useful[*v as usize] = diff(*v);
        }
    }
    loop {
        let mut changed = false;
        for &b in f.rpo.iter().rev() {
            for e in f.term(b).edges() {
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    if useful[*p as usize] && !useful[*a as usize] && diff(*a) {
                        useful[*a as usize] = true;
                        changed = true;
                    }
                }
            }
            for inst in f.blocks[b as usize].insts.iter().rev() {
                if useful[inst.dst as usize] {
                    for o in inst.op.operands() {
                        if !useful[o as usize] && diff(o) {
                            useful[o as usize] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    varied.iter().zip(&useful).map(|(a, b)| *a && *b).collect()
}

/// Control-flow facts about the primal: predecessors, dominators, cycles, definitions.
pub struct Cfg {
    /// Incoming edges of each block: (predecessor, edge index in its terminator), in a fixed order
    /// (the index of an edge in this list is its tag).
    pub preds: Vec<Vec<(B, usize)>>,
    pub idom: Vec<B>,
    pub in_cycle: Vec<bool>,
    /// Block defining each value (a parameter or an instruction); `u32::MAX`: none.
    pub def: Vec<B>,
    pub rpo_index: Vec<usize>,
}

impl Cfg {
    pub fn of(f: &Func) -> Cfg {
        let nb = f.blocks.len();
        let mut preds = vec![Vec::new(); nb];
        for &b in &f.rpo {
            for (i, e) in f.term(b).edges().iter().enumerate() {
                preds[e.to as usize].push((b, i));
            }
        }
        let mut rpo_index = vec![usize::MAX; nb];
        for (i, &b) in f.rpo.iter().enumerate() {
            rpo_index[b as usize] = i;
        }
        // Cooper, Harvey & Kennedy, "A Simple, Fast Dominance Algorithm"
        let mut idom = vec![u32::MAX; nb];
        idom[0] = 0;
        loop {
            let mut changed = false;
            for &b in &f.rpo[1..] {
                let mut new = u32::MAX;
                for &(p, _) in &preds[b as usize] {
                    if idom[p as usize] == u32::MAX {
                        continue;
                    }
                    new = if new == u32::MAX {
                        p
                    } else {
                        let (mut x, mut y) = (p, new);
                        while x != y {
                            while rpo_index[x as usize] > rpo_index[y as usize] {
                                x = idom[x as usize];
                            }
                            while rpo_index[y as usize] > rpo_index[x as usize] {
                                y = idom[y as usize];
                            }
                        }
                        x
                    };
                }
                if new != idom[b as usize] {
                    idom[b as usize] = new;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // a block is in a cycle if it can reach itself
        let succs = |b: B| f.term(b).edges().iter().map(|e| e.to).collect::<Vec<_>>();
        let mut in_cycle = vec![false; nb];
        for &b in &f.rpo {
            let mut seen = vec![false; nb];
            let mut stack = succs(b);
            while let Some(x) = stack.pop() {
                if x == b {
                    in_cycle[b as usize] = true;
                    break;
                }
                if !seen[x as usize] {
                    seen[x as usize] = true;
                    stack.extend(succs(x));
                }
            }
        }
        let mut def = vec![u32::MAX; f.nvals as usize];
        for &b in &f.rpo {
            let blk = &f.blocks[b as usize];
            for p in &blk.params {
                def[*p as usize] = b;
            }
            for i in &blk.insts {
                def[i.dst as usize] = b;
            }
        }
        Cfg { preds, idom, in_cycle, def, rpo_index }
    }

    pub fn dominates(&self, a: B, mut b: B) -> bool {
        loop {
            if a == b {
                return true;
            }
            if b == 0 || self.idom[b as usize] == u32::MAX {
                return false;
            }
            b = self.idom[b as usize];
        }
    }
}

// ----------------------------------------------------------------------------- code generation

/// Emits instructions into a function being transformed, tracking the kind of every value.
pub struct Gen<'a> {
    pub it: &'a Interp,
    pub f: Func,
    pub kinds: Vec<Option<Kind>>,
    pub cur: B,
    pub line: u32,
}

impl<'a> Gen<'a> {
    pub fn new(it: &'a Interp, f: Func, tys: &[Ty]) -> Gen<'a> {
        let kinds = (0..f.nvals as usize)
            .map(|v| match tys.get(v) {
                Some(Ty::K(k)) => Some(*k),
                _ => None,
            })
            .collect();
        Gen { it, f, kinds, cur: 0, line: 0 }
    }

    pub fn kind(&self, v: V) -> Option<Kind> {
        self.kinds[v as usize]
    }

    pub fn new_val(&mut self, k: Option<Kind>) -> V {
        self.kinds.push(k);
        self.f.new_val(None)
    }

    pub fn block(&mut self) -> B {
        self.f.blocks.push(Block::default());
        (self.f.blocks.len() - 1) as B
    }

    pub fn param(&mut self, b: B, k: Option<Kind>) -> V {
        let p = self.new_val(k);
        self.f.blocks[b as usize].params.push(p);
        p
    }

    pub fn emit(&mut self, op: Op, k: Option<Kind>) -> V {
        let d = self.new_val(k);
        self.f.blocks[self.cur as usize].insts.push(Inst::new(d, op, self.line));
        d
    }

    pub fn set_term(&mut self, t: Term) {
        self.f.blocks[self.cur as usize].term = Some(t);
    }

    pub fn jump(&mut self, to: B, args: Vec<V>) {
        self.set_term(Term::Jump(Edge { to, args }));
    }

    pub fn fc(&mut self, x: f64) -> V {
        self.emit(Op::Const(Lit::Float(x)), Some(Kind::Float))
    }

    pub fn ic(&mut self, x: i64) -> V {
        self.emit(Op::Const(Lit::Int(x)), Some(Kind::Int))
    }

    fn func(&self, name: &str) -> IResult<Value> {
        match self.it.global_value(name) {
            Some(v @ Value::Func(_)) => Ok(v.clone()),
            _ => bail(format!("derivative code needs `{name}`, which is not defined")),
        }
    }

    /// A call of the built-in function `name` returning kind `k`.
    pub fn call(&mut self, name: &str, args: Vec<V>, k: Kind) -> IResult<V> {
        let f = self.func(name)?;
        let site = self.f.ncalls;
        self.f.ncalls += 1;
        Ok(self.emit(Op::Call { f, name: Rc::from(name), args, site, inout: false }, Some(k)))
    }

    /// `op` on scalars, or on whole arrays (matrix products, scaling, `+`/`-` of equal shapes).
    pub fn bin(&mut self, op: BinOp, a: V, b: V) -> IResult<V> {
        let (ka, kb) = (self.kind(a), self.kind(b));
        let k = match (ka, kb) {
            (Some(x), Some(y)) => infer::bin_kind(op, x, y).or_else(|| infer::arr_bin_kind(op, x, y)),
            _ => None,
        };
        match k {
            Some(k) => Ok(self.emit(Op::Bin(op, a, b), Some(k))),
            None => bail(format!("internal: derivative code {} on {:?} and {:?}", op.name(), ka, kb)),
        }
    }

    fn bcast_kind(&self, args: &[V]) -> Kind {
        if args.iter().any(|a| self.kind(*a) == Some(Kind::MatF)) {
            Kind::MatF
        } else if args.iter().any(|a| self.kind(*a) == Some(Kind::VecF)) {
            Kind::VecF
        } else {
            Kind::Float
        }
    }

    /// Elementwise `op`: a scalar operation, or a broadcast if either operand is an array.
    pub fn ew(&mut self, op: BinOp, a: V, b: V) -> IResult<V> {
        if !is_arr(self.kind(a)) && !is_arr(self.kind(b)) {
            return self.bin(op, a, b);
        }
        let f = self.func(op.name())?;
        let k = self.bcast_kind(&[a, b]);
        Ok(self.emit(Op::Bcast { f, op: Some(op), args: vec![a, b] }, Some(k)))
    }

    /// Elementwise call of the built-in `name` (a broadcast over arrays).
    pub fn ecall(&mut self, name: &str, args: Vec<V>) -> IResult<V> {
        if !args.iter().any(|a| is_arr(self.kind(*a))) {
            return self.call(name, args, Kind::Float);
        }
        let f = self.func(name)?;
        let k = self.bcast_kind(&args);
        Ok(self.emit(Op::Bcast { f, op: None, args }, Some(k)))
    }

    pub fn neg(&mut self, a: V) -> IResult<V> {
        if is_arr(self.kind(a)) {
            let m = self.fc(-1.0);
            return self.ew(BinOp::Mul, m, a);
        }
        Ok(self.emit(Op::Neg(a), self.kind(a)))
    }

    /// `a + b` where `a` may be zero (`None`).
    pub fn add_opt(&mut self, a: Option<V>, b: V) -> IResult<V> {
        match a {
            None => Ok(b),
            Some(a) => self.ew(BinOp::Add, a, b),
        }
    }

    /// Dimensions of an array value.
    pub fn dims(&mut self, a: V) -> IResult<Vec<V>> {
        match self.kind(a) {
            Some(Kind::VecF) => Ok(vec![self.emit(Op::Len(a), Some(Kind::Int))]),
            Some(Kind::MatF) => {
                let one = self.ic(1);
                let two = self.ic(2);
                let m = self.call("size", vec![a, one], Kind::Int)?;
                let n = self.call("size", vec![a, two], Kind::Int)?;
                Ok(vec![m, n])
            }
            k => bail(format!("internal: dims of {k:?}")),
        }
    }

    /// An array shaped like `like` filled with the scalar `x`.
    pub fn fill_like(&mut self, like: V, x: V) -> IResult<V> {
        let ds = self.dims(like)?;
        let k = self.kind(like);
        Ok(self.emit(Op::Fill(x, ds), k))
    }

    /// Zero shaped like `like` (a scalar or an array).
    pub fn zero_like(&mut self, like: V) -> IResult<V> {
        let z = self.fc(0.0);
        if is_arr(self.kind(like)) { self.fill_like(like, z) } else { Ok(z) }
    }

    /// Evaluate a derivative expression at `x` (and `y = f(x)`), elementwise over arrays. `x` and
    /// `y` are needed only if the expression uses them (`E::uses_x`, `E::uses_y`).
    pub fn expr(&mut self, e: &E, x: Option<V>, y: Option<V>) -> IResult<V> {
        Ok(match e {
            E::X => x.ok_or_else(|| infer::Bail("internal: derivative expression without x".into()))?,
            E::Y => y.ok_or_else(|| infer::Bail("internal: derivative expression without y".into()))?,
            E::C(c) => self.fc(*c),
            E::Neg(a) => {
                let a = self.expr(a, x, y)?;
                self.neg(a)?
            }
            E::Bin(op, a, b) => {
                let a = self.expr(a, x, y)?;
                let b = self.expr(b, x, y)?;
                self.ew(*op, a, b)?
            }
            E::Call(name, a) => {
                let a = self.expr(a, x, y)?;
                self.ecall(name, vec![a])?
            }
        })
    }

    /// The finished function: reachable blocks, updated parameters.
    pub fn finish(mut self) -> Func {
        for blk in &mut self.f.blocks {
            for i in &mut blk.insts {
                i.x0 = None;
            }
            if blk.term.is_none() {
                blk.term = Some(Term::Unreachable);
            }
        }
        self.f.nparams = self.f.blocks[0].params.len();
        self.f.inout = false;
        self.f.calls_user = false;
        self.f.unrolled.clear();
        self.f.asserts.clear();
        self.f.compute_rpo();
        self.f.updated = build::updated_params(&self.f);
        self.f
    }
}

/// Is `v` the constant `c` (Int or Float)?
pub fn const_of(f: &Func, cfg: &Cfg, v: V) -> Option<Lit> {
    let b = *cfg.def.get(v as usize)?;
    if b == u32::MAX {
        return None;
    }
    f.blocks[b as usize].insts.iter().find(|i| i.dst == v).and_then(|i| match i.op {
        Op::Const(l) => Some(l),
        _ => None,
    })
}

/// The name of a built-in a call resolved to (`Intr`/`Rt` targets).
pub fn builtin_name(it: &Interp, t: &Typed, op: &Op) -> Option<(String, Target)> {
    let Op::Call { site, f, .. } = op else { return None };
    let target = t.targets.get(*site as usize).copied().flatten()?;
    let name = match (target, f) {
        (Target::Intr(infer::Intr::Math1(i)), _) => tuar_vm::builtins::MATH1[i].0.to_string(),
        (Target::Intr(infer::Intr::Math2(i)), _) => tuar_vm::builtins::MATH2[i].0.to_string(),
        (Target::Intr(infer::Intr::Math3(i)), _) => tuar_vm::builtins::MATH3[i].0.to_string(),
        (_, Value::Func(fid)) => it.fns[*fid as usize].name.to_string(),
        _ => return None,
    };
    Some((name, target))
}
