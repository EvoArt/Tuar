//! Structs built in the function differentiated and then written to: a mutable struct
//! (`w.n += 1`), or any struct whose array fields are updated in place (`w.a[i] = x`), such as a
//! work buffer passed to `step!(w, ...)`. With every call inlined each field is a variable, which
//! becomes ordinary SSA here: a read is the field's current value, a write gives it a new one,
//! and loops and joins get block parameters for the fields still to be read.

use super::*;

/// `#mfield_set(o, path, field, v)` or `#mpath_set(o, path, v, i...)`: the struct, the fields the
/// path names, the field set (the first of these only), and the value and indices.
fn write_of(consts: &HashMap<V, u32>, it: &Interp, op: &Op) -> Option<(V, Vec<Sym>, Option<Sym>, Vec<V>)> {
    let Op::Call { f: Value::Func(fid), args, .. } = op else { return None };
    let field = match &*it.fns[*fid as usize].name {
        "#mfield_set" => true,
        "#mpath_set" => false,
        _ => return None,
    };
    let Value::Tuple(path) = tuar_vm::tier::const_value(*consts.get(&args[1])?) else { return None };
    let path = path.iter().map(|s| if let Value::Sym(s) = s { Some(s.clone()) } else { None }).collect::<Option<Vec<_>>>()?;
    if !field {
        return Some((args[0], path, None, args[2..].to_vec()));
    }
    let Value::Sym(s) = tuar_vm::tier::const_value(*consts.get(&args[2])?) else { return None };
    Some((args[0], path, Some(s), vec![args[3]]))
}

/// Turn the fields of such structs into variables. `data`: the types of the structs among the
/// arguments, which the entry block builds from their fields. Returns whether anything changed.
pub fn replace(it: &Interp, f: &mut Func, t: &Typed, data: &HashSet<u32>) -> IResult<bool> {
    let mut consts: HashMap<V, u32> = HashMap::new();
    let mut objs: HashMap<V, (u32, Vec<V>)> = HashMap::new();
    let mut same: HashMap<V, V> = HashMap::new();
    let mut read_from: HashMap<V, V> = HashMap::new();
    let mut plain: HashSet<V> = f.blocks[0].params.iter().copied().collect();
    let mut given: HashSet<V> = HashSet::new();
    for &b in &f.rpo {
        for i in &f.blocks[b as usize].insts {
            match &i.op {
                Op::Const(l) => {
                    if let Lit::Const(c) = l {
                        consts.insert(i.dst, *c);
                    }
                    if matches!(l, Lit::Nothing | Lit::Func(_)) {
                        plain.insert(i.dst);
                    }
                }
                Op::MkNamed(_, xs) if xs.iter().all(|x| plain.contains(x)) => {
                    plain.insert(i.dst);
                }
                Op::NewStruct(def, xs) => {
                    if b == f.rpo[0] && data.contains(def) && xs.iter().all(|x| plain.contains(x)) {
                        plain.insert(i.dst);
                        given.insert(i.dst);
                    }
                    objs.insert(i.dst, (*def, xs.clone()));
                }
                Op::TypeAssert(a, _) => {
                    same.insert(i.dst, *a);
                }
                Op::GetField(a, _) => {
                    read_from.insert(i.dst, *a);
                }
                _ => {}
            }
        }
    }
    let root = |mut v: V| {
        while let Some(a) = same.get(&v) {
            v = *a;
        }
        v
    };
    let kind = |v: V| match t.tys.get(v as usize) {
        Some(Ty::K(k)) => Some(*k),
        _ => None,
    };
    let type_name = |v: V| match kind(v) {
        Some(Kind::Struct(d)) => it.types.structs[d as usize].name.to_string(),
        _ => "struct".to_string(),
    };

    // the objects written to; a write further down a path goes through a read of the inner one
    let mut written: Vec<V> = Vec::new();
    let mut deeper = false;
    for b in f.rpo.clone() {
        if !t.reach[b as usize] {
            continue;
        }
        let mut k = 0;
        while k < f.blocks[b as usize].insts.len() {
            let inst = &f.blocks[b as usize].insts[k];
            let line = inst.line;
            let Some((o, path, field, _)) = write_of(&consts, it, &inst.op) else {
                k += 1;
                continue;
            };
            if !matches!(kind(o), Some(Kind::Struct(_))) {
                k += 1;
                continue;
            }
            let steps = path.len() - usize::from(field.is_none() && !path.is_empty());
            if steps > 0 {
                let g = f.new_val(None);
                let p = f.new_val(None);
                let rest: Vec<Value> = path[1..].iter().cloned().map(Value::Sym).collect();
                let rest = Lit::Const(tuar_vm::tier::const_id(&Value::Tuple(Rc::new(rest))));
                let insts = &mut f.blocks[b as usize].insts;
                if let Op::Call { args, .. } = &mut insts[k].op {
                    args[0] = g;
                    args[1] = p;
                }
                insts.insert(k, Inst::new(p, Op::Const(rest), line));
                insts.insert(k, Inst::new(g, Op::GetField(o, path[0].clone()), line));
                deeper = true;
                k += 3;
                continue;
            }
            // (an object that is a field of another: that one's fields first)
            let mut r = root(o);
            while let Some(a) = read_from.get(&r) {
                r = root(*a);
            }
            if given.contains(&r) {
                return bail(format!("a write to a field of a `{}` given as data", type_name(o)));
            }
            if !objs.contains_key(&r) {
                return bail(format!("a write to a `{}` that is chosen by a branch or carried by a loop: build it once, before", type_name(o)));
            }
            if !written.contains(&r) {
                written.push(r);
            }
            k += 1;
        }
    }
    if deeper {
        return Ok(true);
    }
    if written.is_empty() {
        return Ok(false);
    }
    // (of an object stored in a field of another, that one goes first)
    let mut o = *written.last().unwrap();
    while let Some((p, _)) = objs.iter().find(|(_, (_, xs))| xs.iter().any(|x| root(*x) == o)) {
        o = *p;
    }
    let (def, init) = objs[&o].clone();
    let info = &it.types.structs[def as usize];
    let name = info.name.to_string();
    let Some(layout) = tuar_vm::tier::struct_ad_layout(def) else { return bail(format!("struct {name}")) };
    let n = init.len();
    let index = |s: &Sym| info.fields.iter().position(|x| x == s).ok_or_else(|| infer::Bail(format!("type {name} has no field {s}")));

    // every use must be a read or a write
    let is = |v: V| root(v) == o;
    let escapes = || infer::Bail(format!("a `{name}` that is written to and also stored, returned or passed on whole: only its fields can be used"));
    let used = {
        let mut used = HashSet::new();
        for b in &f.blocks {
            for i in &b.insts {
                used.extend(i.op.operands());
            }
            if let Some(t) = &b.term {
                used.extend(t.uses());
                t.edges().iter().for_each(|e| used.extend(e.args.iter().copied()));
            }
        }
        used
    };
    for &b in &f.rpo {
        let blk = &f.blocks[b as usize];
        for i in &blk.insts {
            let ok = match &i.op {
                Op::GetField(..) | Op::TypeAssert(..) => true,
                op if write_of(&consts, it, op).is_some_and(|w| is(w.0)) => !op.operands()[1..].iter().any(|v| is(*v)),
                // (a value nothing uses goes)
                Op::NewStruct(..) | Op::MkTuple(_) | Op::MkNamed(..) | Op::MkClosure(..) if !used.contains(&i.dst) => true,
                op => !op.operands().iter().any(|v| is(*v)),
            };
            if !ok {
                return Err(escapes());
            }
        }
        let t = f.term(b);
        if t.uses().iter().any(|v| is(*v)) || t.edges().iter().any(|e| e.args.iter().any(|v| is(*v))) {
            return Err(escapes());
        }
    }

    // fields read before they are written, on some way from the start of each block
    let nb = f.blocks.len();
    let (mut reads, mut kill) = (vec![vec![false; n]; nb], vec![vec![false; n]; nb]);
    for &b in &f.rpo {
        let bi = b as usize;
        for i in &f.blocks[bi].insts {
            if i.dst == o {
                kill[bi] = vec![true; n];
            } else if let Op::GetField(a, s) = &i.op {
                if is(*a) {
                    let j = index(s)?;
                    reads[bi][j] |= !kill[bi][j];
                }
            } else if let Some((_, path, field, _)) = write_of(&consts, it, &i.op).filter(|w| is(w.0)) {
                match field {
                    Some(s) => kill[bi][index(&s)?] = true,
                    None => {
                        let j = index(&path[0])?;
                        reads[bi][j] |= !kill[bi][j];
                        kill[bi][j] = true;
                    }
                }
            }
        }
    }
    let mut live = reads;
    loop {
        let mut changed = false;
        for &b in f.rpo.iter().rev() {
            for e in f.term(b).edges() {
                for j in 0..n {
                    if live[e.to as usize][j] && !kill[b as usize][j] && !live[b as usize][j] {
                        live[b as usize][j] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // each block's fields on entry (a parameter where ways meet), then on leaving it
    let mut preds = vec![Vec::new(); nb];
    for &b in &f.rpo {
        for e in f.term(b).edges() {
            preds[e.to as usize].push(b);
        }
    }
    let float = match it.global_value("float") {
        Some(v @ Value::Func(_)) => v.clone(),
        _ => return bail("`float` is not defined"),
    };
    let mut params: Vec<Vec<usize>> = vec![Vec::new(); nb];
    let mut out: Vec<Vec<Option<V>>> = vec![vec![None; n]; nb];
    let mut subst = HashMap::new();
    for b in f.rpo.clone() {
        let bi = b as usize;
        let mut cur: Vec<Option<V>> = vec![None; n];
        for j in 0..n {
            if live[bi][j] {
                cur[j] = if preds[bi].len() == 1 && preds[bi][0] != b {
                    out[preds[bi][0] as usize][j]
                } else {
                    let v = f.new_val(Some(info.fields[j].clone()));
                    f.blocks[bi].params.push(v);
                    params[bi].push(j);
                    Some(v)
                };
            }
        }
        let insts = std::mem::take(&mut f.blocks[bi].insts);
        let mut new = Vec::with_capacity(insts.len());
        for i in insts {
            // a value stored in field `j`, as the field's type
            let store = |f: &mut Func, new: &mut Vec<Inst>, j: usize, v: V| -> IResult<V> {
                match (layout[j], kind(v)) {
                    (Kind::Float, Some(Kind::Int)) => {
                        let d = f.new_val(None);
                        new.push(Inst::new(d, Op::Call { f: float.clone(), name: Rc::from("float"), args: vec![v], site: f.ncalls, inout: false }, i.line));
                        f.ncalls += 1;
                        Ok(d)
                    }
                    (_, None) => Ok(v),
                    (k, Some(l)) if k == l => Ok(v),
                    (k, Some(l)) => bail(format!("the field `{}` of a `{name}` changes type from {} to {}", info.fields[j], k.name(), l.name())),
                }
            };
            if i.dst == o {
                for j in 0..n {
                    cur[j] = Some(store(f, &mut new, j, init[j])?);
                }
                continue;
            }
            if let Op::GetField(a, s) = &i.op {
                if is(*a) {
                    let Some(v) = cur[index(s)?] else { return Err(escapes()) };
                    subst.insert(i.dst, v);
                    continue;
                }
            }
            if matches!(&i.op, Op::TypeAssert(a, _) if is(*a)) || matches!(&i.op, Op::NewStruct(..) | Op::MkTuple(_) | Op::MkNamed(..) | Op::MkClosure(..)) && i.op.operands().iter().any(|v| is(*v)) {
                continue;
            }
            match write_of(&consts, it, &i.op).filter(|w| is(w.0)) {
                Some((_, _, Some(s), xs)) => {
                    let j = index(&s)?;
                    cur[j] = Some(store(f, &mut new, j, xs[0])?);
                }
                Some((_, path, None, xs)) => {
                    let j = index(&path[0])?;
                    let Some(a) = cur[j] else { return Err(escapes()) };
                    let d = f.new_val(None);
                    new.push(Inst::new(d, Op::SetIndex(a, xs[1..].to_vec(), xs[0]), i.line));
                    cur[j] = Some(d);
                }
                None => {
                    new.push(i);
                    continue;
                }
            }
            // (the write's own value is `nothing`)
            new.push(Inst::new(i.dst, Op::Const(Lit::Nothing), i.line));
        }
        f.blocks[bi].insts = new;
        out[bi] = cur;
    }
    for b in f.rpo.clone() {
        let Some(mut term) = f.blocks[b as usize].term.take() else { continue };
        for e in term.edges_mut() {
            for j in &params[e.to as usize] {
                let Some(v) = out[b as usize][*j] else { return Err(escapes()) };
                e.args.push(v);
            }
        }
        f.blocks[b as usize].term = Some(term);
    }
    apply_subst(f, &subst);
    remove_trivial_params(f);
    Ok(true)
}

/// A value that depends on x stored in a struct given as data would leave the derivative without
/// a trace: an error.
pub fn check_data(it: &Interp, flat: &Flat) -> IResult<()> {
    let active = varied(&flat.f, &flat.t.tys, &[flat.f.blocks[0].params[0]]);
    for &b in &flat.f.rpo {
        for i in &flat.f.blocks[b as usize].insts {
            let Op::Call { f: Value::Func(fid), args, .. } = &i.op else { continue };
            let v = match &*it.fns[*fid as usize].name {
                "#mfield_set" => args[3],
                "#mpath_set" => args[2],
                _ => continue,
            };
            if active[v as usize] {
                return bail("a value that depends on x is stored in a struct given as data (only structs built in the function can hold one)");
            }
        }
    }
    Ok(())
}
