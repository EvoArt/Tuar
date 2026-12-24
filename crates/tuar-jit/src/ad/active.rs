//! What a function can ask of its own derivative: `differentiating(x)`, does `x` depend on what the
//! derivative is taken by, and `ignore_derivatives(f)::T`, `f()` as an ordinary call whose result
//! is constant. Together they let code keep values between gradients (a cache), where Julia
//! code would test for `Dual`s.

use super::*;
use crate::infer::Cst;

/// Is this `ignore_derivatives(f)::T` (`#ignore(T, f)`)? Its value depends on nothing.
pub fn ignores(op: &Op) -> bool {
    matches!(op, Op::Call { name, .. } if &**name == "#ignore")
}

/// Decide the first `differentiating(x)` that is reached. Code whose types are not known yet (the
/// branches such a test leads to) counts as passing on whatever it is given, so an `x` that may
/// depend on the argument is said to.
pub fn resolve(it: &Interp, f: &mut Func, t: &Typed) -> bool {
    let asked = |op: &Op| match op {
        Op::Call { f: Value::Func(fid), name, args, .. } if &**name == "differentiating" && it.fns[*fid as usize].builtin.is_some() => match &args[..] {
            [x] => Some(*x),
            _ => None,
        },
        _ => None,
    };
    let known = |v: V| matches!(t.tys.get(v as usize), Some(Ty::K(_)));
    let mut first = None;
    'find: for &b in f.rpo.iter().filter(|b| t.reach[**b as usize]) {
        for (k, i) in f.blocks[b as usize].insts.iter().enumerate() {
            if let Some(x) = asked(&i.op).filter(|x| known(*x)) {
                first = Some((b, k, x));
                break 'find;
            }
        }
    }
    let Some((b, k, x)) = first else { return false };
    let taken = possible(f, t);
    let can = |v: V| match t.tys.get(v as usize) {
        Some(Ty::K(k)) => diff_kind(*k),
        _ => true,
    };
    let mut active = vec![false; f.nvals as usize];
    active[f.blocks[0].params[0] as usize] = true;
    loop {
        let mut changed = false;
        for &b in f.rpo.iter().filter(|b| taken.contains_key(b)) {
            for i in &f.blocks[b as usize].insts {
                if !active[i.dst as usize] && can(i.dst) && !ignores(&i.op) && asked(&i.op).is_none() && i.op.operands().iter().any(|o| active[*o as usize]) {
                    active[i.dst as usize] = true;
                    changed = true;
                }
            }
            for (k, e) in f.term(b).edges().into_iter().enumerate() {
                if taken[&b] == Some(k) {
                    continue;
                }
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    if active[*a as usize] && !active[*p as usize] && can(*p) {
                        active[*p as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    f.blocks[b as usize].insts[k].op = Op::Const(Lit::Bool(active[x as usize]));
    true
}

/// The blocks that may run, each with the edge known never to be taken. Inference has not seen
/// what the undecided branches lead to, so a condition counts as known only if nothing from there
/// can change it.
fn possible(f: &Func, t: &Typed) -> HashMap<u32, Option<usize>> {
    let lit = |c: V| if let Cst::Lit(Lit::Bool(x)) = t.cst[c as usize] { Some(x as usize) } else { None };
    let mut doubt = vec![false; f.nvals as usize];
    loop {
        let mut taken: HashMap<u32, Option<usize>> = HashMap::new();
        let mut todo = vec![0u32];
        while let Some(b) = todo.pop() {
            if taken.contains_key(&b) {
                continue;
            }
            let never = match f.term(b) {
                Term::Br(c, ..) if t.reach[b as usize] && !doubt[*c as usize] => lit(*c),
                _ => None,
            };
            taken.insert(b, never);
            todo.extend(f.term(b).edges().iter().enumerate().filter(|(k, _)| never != Some(*k)).map(|(_, e)| e.to));
        }
        let mut changed = false;
        for &b in f.rpo.iter().filter(|b| taken.contains_key(b)) {
            for i in &f.blocks[b as usize].insts {
                if !doubt[i.dst as usize] && (!t.reach[b as usize] || i.op.operands().iter().any(|o| doubt[*o as usize])) {
                    doubt[i.dst as usize] = true;
                    changed = true;
                }
            }
            // has inference followed the edges of this block?
            let seen = t.reach[b as usize]
                && match f.term(b) {
                    Term::Br(c, ..) => matches!(t.tys[*c as usize], Ty::K(_)) && t.cst[*c as usize] != Cst::Unk && !(doubt[*c as usize] && lit(*c).is_some()),
                    _ => true,
                };
            for (k, e) in f.term(b).edges().into_iter().enumerate() {
                if taken[&b] == Some(k) {
                    continue;
                }
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    if (!seen || doubt[*a as usize]) && !doubt[*p as usize] {
                        doubt[*p as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            return taken;
        }
    }
}

/// Give the functions passed to `ignore_derivatives` the structs of the data they capture as they
/// are (`whole`), not as the fields derivative code reads. Returns whether anything changed.
pub fn ignored_data(it: &Interp, f: &mut Func, t: &Typed, whole: &HashMap<V, V>) -> IResult<bool> {
    let mut made: HashMap<V, Op> = HashMap::new();
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
        if matches!(i.op, Op::MkClosure(..) | Op::TypeAssert(..)) {
            made.insert(i.dst, i.op.clone());
        }
    }
    let root = |mut v: V| {
        while let Some(Op::TypeAssert(a, _)) = made.get(&v) {
            v = *a;
        }
        v
    };
    // a struct compiled code cannot hand to an ordinary call
    fn in_fields(k: Kind) -> Option<u32> {
        match k {
            Kind::Struct(d) if tuar_vm::tier::struct_layout(d).is_none() => Some(d),
            k => k.elts().and_then(|es| es.iter().find_map(|e| if *e == tuar_vm::tier::DROPPED { None } else { in_fields(*e) })),
        }
    }
    let mut any = false;
    for b in f.rpo.clone().into_iter().filter(|b| t.reach[*b as usize]) {
        let mut k = 0;
        while k < f.blocks[b as usize].insts.len() {
            let inst = &f.blocks[b as usize].insts[k];
            let line = inst.line;
            let g = match &inst.op {
                op @ Op::Call { args, .. } if ignores(op) => root(args[1]),
                _ => {
                    k += 1;
                    continue;
                }
            };
            if let Some(Op::MkClosure(c, xs)) = made.get(&g) {
                let mut new = xs.clone();
                for x in &mut new {
                    let Some(Ty::K(kind)) = t.tys.get(*x as usize) else { continue };
                    let Some(def) = in_fields(*kind) else { continue };
                    match whole.get(&root(*x)) {
                        Some(w) => *x = *w,
                        None if whole.is_empty() => return bail(NEEDS_WHOLE),
                        None => return bail(format!("`ignore_derivatives` of a function that uses a `{}` made in the function or held by other data: pass the data itself", it.types.structs[def as usize].name)),
                    }
                }
                if new != *xs {
                    let v = f.new_val(None);
                    let op = Op::MkClosure(c.clone(), new);
                    let insts = &mut f.blocks[b as usize].insts;
                    if let Op::Call { args, .. } = &mut insts[k].op {
                        args[1] = v;
                    }
                    insts.insert(k, Inst::new(v, op, line));
                    k += 1;
                    any = true;
                }
            }
            k += 1;
        }
    }
    Ok(any)
}
