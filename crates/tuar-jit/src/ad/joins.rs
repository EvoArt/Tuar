//! `nothing` or a value: `w = iseven(t) ? nothing : f(x)`, then `w === nothing ? a : g(a, w)`.
//! Compiled code has one type for each variable. The block where the two meet is copied for the
//! ways that bring `nothing`, and the ways on from it likewise if they meet again before the
//! test: in each copy the variable has one type, and the test is decided when types are inferred.

use super::*;

/// How many blocks one derivative may have copied.
pub const MAX_COPIES: usize = 200;

/// Give the incoming edges `edges` (block, edge index) of block `b` a copy of it. `false`: not a
/// block this can copy (it starts a loop, say), and nothing has changed.
pub fn copy_block(f: &mut Func, b: B, edges: &[(B, usize)]) -> bool {
    f.compute_rpo();
    let nb = f.blocks.len();
    let mut at = vec![usize::MAX; nb];
    f.rpo.iter().enumerate().for_each(|(i, x)| at[*x as usize] = i);
    let into: Vec<(B, usize)> = f.rpo.iter().flat_map(|p| f.term(*p).edges().into_iter().enumerate().filter(|(_, e)| e.to == b).map(|(k, _)| (*p, k)).collect::<Vec<_>>()).collect();
    let moved = into.iter().filter(|e| edges.contains(e)).count();
    if b == 0 || moved == 0 || moved == into.len() || into.iter().any(|(p, _)| at[*p as usize] >= at[b as usize]) {
        return false;
    }
    // (the final values of an in-out call are read by name)
    if f.blocks[b as usize].insts.iter().any(|i| matches!(&i.op, Op::Call { inout: true, .. } | Op::CallVal { inout: true, .. } | Op::Final(_) | Op::FinalAt(..))) {
        return false;
    }

    // the copy
    let mut blk = f.blocks[b as usize].clone();
    let defs: Vec<V> = blk.params.iter().copied().chain(blk.insts.iter().map(|i| i.dst)).collect();
    let mut to: HashMap<V, V> = HashMap::new();
    for d in &defs {
        let v = f.new_val(f.var[*d as usize].clone());
        to.insert(*d, v);
    }
    let copied: Vec<(V, Type)> = f.asserts.iter().filter_map(|(v, t)| to.get(v).map(|w| (*w, t.clone()))).collect();
    f.asserts.extend(copied);
    let rename = |to: &HashMap<V, V>, v: V| to.get(&v).copied().unwrap_or(v);
    blk.params.iter_mut().for_each(|p| *p = to[p]);
    for i in &mut blk.insts {
        i.dst = to[&i.dst];
        rename_inst(i, &|v| rename(&to, v));
        if let Op::Call { site, .. } | Op::CallVal { site, .. } | Op::BcastVal { site, .. } = &mut i.op {
            *site = f.ncalls;
            f.ncalls += 1;
        }
    }
    if let Some(t) = &mut blk.term {
        rename_term(t, &|v| rename(&to, v));
    }
    let b2 = nb as B;
    f.blocks.push(blk);
    for (p, k) in edges {
        if let Some(t) = &mut f.blocks[*p as usize].term {
            if let Some(e) = t.edges_mut().into_iter().nth(*k).filter(|e| e.to == b) {
                e.to = b2;
            }
        }
    }
    f.compute_rpo();

    // a value of the block used after it is now one of two: a parameter wherever ways meet
    let nb = f.blocks.len();
    let index: HashMap<V, usize> = defs.iter().enumerate().map(|(j, d)| (*d, j)).collect();
    let n = defs.len();
    let mut live = vec![vec![false; n]; nb];
    let mut preds = vec![Vec::new(); nb];
    for &x in &f.rpo {
        for e in f.term(x).edges() {
            preds[e.to as usize].push(x);
        }
        if x == b || x == b2 {
            continue;
        }
        let blk = &f.blocks[x as usize];
        let mut mark = |v: V| {
            if let Some(j) = index.get(&v) {
                live[x as usize][*j] = true;
            }
        };
        for i in &blk.insts {
            i.op.operands().into_iter().for_each(&mut mark);
            if let Op::NewVec { like, .. } = &i.op {
                mark(*like);
            }
            i.x0.into_iter().for_each(&mut mark);
        }
        if let Some(t) = &blk.term {
            t.uses().into_iter().for_each(&mut mark);
            t.edges().into_iter().for_each(|e| e.args.iter().copied().for_each(&mut mark));
        }
    }
    loop {
        let mut changed = false;
        for &x in f.rpo.iter().rev().filter(|x| **x != b && **x != b2) {
            for y in f.term(x).edges().iter().map(|e| e.to as usize).collect::<Vec<_>>() {
                for j in 0..n {
                    if live[y][j] && !live[x as usize][j] {
                        live[x as usize][j] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut out: Vec<HashMap<V, V>> = vec![HashMap::new(); nb];
    let mut added: Vec<Vec<V>> = vec![Vec::new(); nb];
    out[b2 as usize] = to;
    for x in f.rpo.clone().into_iter().filter(|x| *x != b && *x != b2) {
        let xi = x as usize;
        let mut cur = HashMap::new();
        for (j, d) in defs.iter().enumerate().filter(|(j, _)| live[xi][*j]) {
            let _ = j;
            let v = if preds[xi].len() == 1 {
                rename(&out[preds[xi][0] as usize], *d)
            } else {
                let v = f.new_val(f.var[*d as usize].clone());
                f.blocks[xi].params.push(v);
                added[xi].push(*d);
                v
            };
            cur.insert(*d, v);
        }
        let blk = &mut f.blocks[xi];
        blk.insts.iter_mut().for_each(|i| rename_inst(i, &|v| rename(&cur, v)));
        if let Some(t) = &mut blk.term {
            rename_term(t, &|v| rename(&cur, v));
        }
        out[xi] = cur;
    }
    for x in f.rpo.clone() {
        let Some(mut t) = f.blocks[x as usize].term.take() else { continue };
        for e in t.edges_mut() {
            e.args.extend(added[e.to as usize].iter().map(|d| rename(&out[x as usize], *d)));
        }
        f.blocks[x as usize].term = Some(t);
    }
    true
}

fn rename_inst(i: &mut Inst, to: &dyn Fn(V) -> V) {
    i.op.map_operands(&mut |v| to(v));
    if let Op::NewVec { like, .. } = &mut i.op {
        *like = to(*like);
    }
    i.x0 = i.x0.map(to);
}

fn rename_term(t: &mut Term, to: &dyn Fn(V) -> V) {
    t.map_uses(&mut |v| to(v));
    for e in t.edges_mut() {
        e.args.iter_mut().for_each(|a| *a = to(*a));
    }
}
