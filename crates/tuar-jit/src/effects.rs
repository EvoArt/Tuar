//! What functions write in mutable structs, and field assignments that change nothing.
//!
//! `f!(x.a, ...)` is a read of `x.a`, the call, and an assignment of the final value back. When
//! `f!` hands its argument back as it got it, and nothing in between can assign that field, the
//! assignment is dropped (`drop_same_writes`), and with it the need to build the value.
use crate::infer::{Target, Ty};
use crate::inline::{Body, Callee};
use crate::ir::*;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use tuar_vm::interp::Interp;
use tuar_vm::tier::{Kind, DROPPED};
use tuar_vm::value::{Sym, Value};

/// A field of the mutable structs of one definition (`None`: all of its fields).
pub type Place = (u32, Option<Sym>);

/// Where a function (with all it calls) may write in mutable structs; `None`: anywhere.
pub type Writes = Option<HashSet<Place>>;

/// May `ws` change `at`?
fn hits(ws: &Writes, at: &Place) -> bool {
    ws.as_ref().is_none_or(|ws| ws.contains(&(at.0, None)) || ws.contains(at))
}

/// Can code that has a value of kind `k` reach a mutable struct, or call something unknown?
fn reaches(k: Kind) -> bool {
    match k {
        Kind::MRef(_) | Kind::Func(_) | Kind::Closure(_) => true,
        Kind::Rec(id) => tuar_vm::tier::rec_parts(id).1.iter().any(|k| *k == DROPPED || reaches(*k)),
        k => k.elts().is_some_and(|es| es.iter().any(|k| *k == DROPPED || reaches(*k))),
    }
}

/// The values of a function that are the same as an earlier one, or reads of a field.
struct Defs<'a> {
    ops: HashMap<V, &'a Op>,
}

impl<'a> Defs<'a> {
    fn new(f: &'a Func) -> Defs<'a> {
        Defs { ops: f.rpo.iter().flat_map(|b| &f.blocks[*b as usize].insts).map(|i| (i.dst, &i.op)).collect() }
    }

    /// `v`, or what it is a copy of: an in-out argument the callee hands back unchanged.
    fn same_as(&self, mut v: V, same: &HashMap<V, u64>) -> V {
        loop {
            let (c, k) = match self.ops.get(&v) {
                Some(Op::Final(c)) => (*c, 0),
                Some(Op::FinalAt(c, k)) => (*c, *k),
                _ => return v,
            };
            match self.ops.get(&c) {
                Some(Op::Call { args, .. }) if k < 64 && same.get(&c).is_some_and(|m| m >> k & 1 != 0) => v = args[k as usize],
                _ => return v,
            }
        }
    }
}

fn const_of(d: &Defs, v: V) -> Option<Value> {
    match d.ops.get(&v)? {
        Op::Const(Lit::Const(id)) => Some(tuar_vm::tier::const_value(*id)),
        _ => None,
    }
}

/// The struct definition and field that an assignment through `root` along `path` changes.
fn place(it: &Interp, root: Kind, path: &[Value]) -> Option<Place> {
    let mut k = root;
    let mut at = None;
    for f in path {
        let Value::Sym(f) = f else { return None };
        if let Kind::MRef(id) = k {
            at = Some((tuar_vm::tier::mref_parts(id).0, Some(f.clone())));
        }
        k = crate::infer::field_kind(it, k, f)?;
    }
    at
}

/// Drop the assignments in `me` that change nothing; what is left that it may write, and the
/// in-out arguments (a bit each) it hands back as it got them.
pub fn drop_same_writes(it: &Interp, me: &mut Body, callee: &mut dyn FnMut(Target, &[Kind]) -> Option<Rc<Callee>>) -> (Writes, u64) {
    let kind = |v: V| match me.tys.get(v as usize) {
        Some(Ty::K(k)) => Some(*k),
        _ => None,
    };
    let d = Defs::new(&me.f);
    let mut writes: Writes = Some(HashSet::new());
    let mut same: HashMap<V, u64> = HashMap::new();
    let mut sets: Vec<(V, &[V])> = Vec::new();
    for i in me.f.rpo.iter().flat_map(|b| &me.f.blocks[*b as usize].insts) {
        let what: Writes = match &i.op {
            Op::Call { f, name, args, site, .. } => {
                let ks: Option<Vec<Kind>> = args.iter().map(|a| kind(*a)).collect();
                match (me.targets.get(*site as usize).copied().flatten(), ks) {
                    (Some(Target::Intr(_)), _) => continue,
                    (Some(t @ Target::User { .. }), Some(ks)) => match callee(t, &ks) {
                        Some(c) => {
                            same.insert(i.dst, c.same);
                            c.writes.clone()
                        }
                        None if !ks.iter().any(|k| reaches(*k)) && !matches!(f, Value::Closure(_)) => continue,
                        None => None,
                    },
                    (Some(Target::Rt(_)), Some(ks)) => match (&**name, &ks[..]) {
                        ("#mfield_set", _) => {
                            sets.push((i.dst, &args[..]));
                            continue;
                        }
                        ("#mpath_set", [root, ..]) => match const_of(&d, args[1]) {
                            Some(Value::Tuple(p)) => place(it, *root, &p).map(|p| HashSet::from([p])),
                            _ => None,
                        },
                        ("rand" | "randn" | "randexp", [Kind::MRef(id), rest @ ..]) if !rest.iter().any(|k| reaches(*k)) => Some(HashSet::from([(tuar_vm::tier::mref_parts(*id).0, None)])),
                        _ if !ks.iter().any(|k| reaches(*k)) => continue,
                        _ => None,
                    },
                    _ => None,
                }
            }
            Op::Bcast { f: Value::Func(g), args, .. } if it.fns[*g as usize].methods.is_empty() && args.iter().all(|a| kind(*a).is_some_and(|k| !reaches(k))) => continue,
            Op::Bcast { op: Some(_), args, .. } if args.iter().all(|a| kind(*a).is_some_and(|k| k.words() > 0 && !reaches(k))) => continue,
            Op::CallVal { .. } | Op::BcastVal { .. } | Op::Bcast { .. } => None,
            _ => continue,
        };
        match (&mut writes, what) {
            (Some(ws), Some(new)) => ws.extend(new),
            (ws, _) => *ws = None,
        }
    }
    // assignments of the value read from the same field, and the others
    let mut back: Vec<(V, Place)> = Vec::new();
    for (dst, args) in sets {
        let whole = (|| {
            let (Some(Value::Tuple(p)), Some(f)) = (const_of(&d, args[1]), const_of(&d, args[2])) else { return None };
            let path: Vec<Value> = p.iter().cloned().chain([f]).collect();
            Some((place(it, kind(args[0])?, &path)?, path))
        })();
        let Some((at, path)) = whole else {
            writes = None;
            continue;
        };
        let mut v = d.same_as(args[3], &same);
        let read = path.iter().rev().all(|f| match (d.ops.get(&v), f) {
            (Some(Op::GetField(o, g)), Value::Sym(f)) if g == f => {
                v = d.same_as(*o, &same);
                true
            }
            _ => false,
        }) && v == d.same_as(args[0], &same);
        if read {
            back.push((dst, at));
        } else if let Some(ws) = &mut writes {
            ws.insert(at);
        }
    }
    let mut gone: HashSet<V> = HashSet::new();
    for (dst, at) in back {
        if hits(&writes, &at) {
            if let Some(ws) = &mut writes {
                ws.insert(at);
            }
        } else {
            gone.insert(dst);
        }
    }
    // in-out arguments handed back unchanged
    let mask = me.f.inout_mask();
    let mut keeps = mask;
    let params = &me.f.blocks[me.f.rpo[0] as usize].params;
    for b in &me.f.rpo {
        if let Some(Term::Ret(_, xs)) = &me.f.blocks[*b as usize].term {
            for (i, x) in (0..64u32).filter(|i| mask >> i & 1 != 0).zip(xs) {
                if params.get(i as usize) != Some(&d.same_as(*x, &same)) {
                    keeps &= !(1 << i);
                }
            }
        }
    }
    drop(d);
    if !gone.is_empty() {
        // (the result, `nothing`, may be named by a later instruction)
        for b in me.f.rpo.clone() {
            for i in &mut me.f.blocks[b as usize].insts {
                if gone.contains(&i.dst) {
                    i.op = Op::Const(Lit::Nothing);
                }
            }
        }
        crate::inline::clean(me);
    }
    (writes, keeps)
}

/// Read once what stays the same while the function runs: a field of an immutable struct, or one
/// that nothing here may write (`writes`), of the same struct value. A read that follows another
/// is the other's value, and one in a loop is made before it.
pub fn share_reads(me: &mut Body, writes: &Writes) {
    // (each round moves reads of what the last one moved: `data.spec.codes`)
    for _ in 0..4 {
        let tys = &me.tys;
        let kind = |v: V| match tys.get(v as usize) {
            Some(Ty::K(k)) => Some(*k),
            _ => None,
        };
        // the value read from, and which part of it
        let read = |op: &Op| -> Option<(V, Result<Sym, u32>)> {
            match op {
                Op::GetField(o, f) => match kind(*o)? {
                    Kind::Rec(_) => Some((*o, Ok(f.clone()))),
                    Kind::MRef(id) if !hits(writes, &(tuar_vm::tier::mref_parts(id).0, Some(f.clone()))) => Some((*o, Ok(f.clone()))),
                    _ => None,
                },
                Op::Part(t, j) => Some((*t, Err(*j))),
                _ => None,
            }
        };
        let f = &mut me.f;
        if !f.rpo.iter().any(|b| f.blocks[*b as usize].insts.iter().any(|i| matches!(i.op, Op::GetField(..)) && read(&i.op).is_some())) {
            return;
        }
        let cfg = crate::ad::Cfg::of(f);
        // a read after the same one
        let mut subst: HashMap<V, V> = HashMap::new();
        let mut seen: HashMap<(V, Result<Sym, u32>), Vec<(V, B)>> = HashMap::new();
        for b in f.rpo.clone() {
            f.blocks[b as usize].insts.retain(|i| {
                let Some((mut o, part)) = read(&i.op) else { return true };
                while let Some(w) = subst.get(&o) {
                    o = *w;
                }
                let at = seen.entry((o, part)).or_default();
                match at.iter().find(|(v, d)| tys[*v as usize] == tys[i.dst as usize] && cfg.dominates(*d, b)) {
                    Some((v, _)) => {
                        subst.insert(i.dst, *v);
                        false
                    }
                    None => {
                        at.push((i.dst, b));
                        true
                    }
                }
            });
        }
        crate::ad::apply_subst(f, &subst);
        // loops: a header, its blocks, and the one block it is entered from
        let mut loops: Vec<(HashSet<B>, B)> = Vec::new();
        for &h in &f.rpo {
            let (back, enter): (Vec<B>, Vec<B>) = cfg.preds[h as usize].iter().map(|p| p.0).partition(|p| cfg.dominates(h, *p));
            let ([_, ..], [from]) = (&back[..], &enter[..]) else { continue };
            let mut blocks = HashSet::from([h]);
            let mut todo = back;
            while let Some(b) = todo.pop() {
                if blocks.insert(b) {
                    todo.extend(cfg.preds[b as usize].iter().map(|p| p.0));
                }
            }
            loops.push((blocks, *from));
        }
        let mut def = cfg.def.clone();
        let mut moved = false;
        for b in f.rpo.clone() {
            let mut k = 0;
            while k < f.blocks[b as usize].insts.len() {
                let i = &f.blocks[b as usize].insts[k];
                k += 1;
                let Some((o, _)) = read(&i.op) else { continue };
                // (outer loops' headers come first)
                let Some((_, to)) = loops.iter().find(|(blocks, _)| blocks.contains(&b) && !blocks.contains(&def[o as usize])) else { continue };
                // the in-out argument where it goes, for errors
                let x0 = f.blocks[*to as usize].insts.last().and_then(|i| i.x0);
                if i.x0.is_some() != x0.is_some() {
                    continue;
                }
                k -= 1;
                let mut i = f.blocks[b as usize].insts.remove(k);
                i.x0 = x0;
                def[i.dst as usize] = *to;
                f.blocks[*to as usize].insts.push(i);
                moved = true;
            }
        }
        if !moved {
            return;
        }
    }
}
