//! SIMD code for unrolled loop bodies (`ir::Unrolled`).
//!
//! `build::emit_fast_loop` emits the copies of an unrolled body from the same syntax, so copy
//! `k` and copy `k + 1` are instruction for instruction alike, differing only in the iteration
//! they compute. Pairs of consecutive copies become one copy on two-lane vectors (`f64x2`:
//! Cranelift's x64 backend has no wider vectors): superword-level parallelism where the
//! isomorphism is known by construction rather than searched for.
//!
//! A value of a pair is the same scalar in both lanes (`Uni`), a float vector (`Vec`), an
//! integer `base + off[lane]` (`Aff`, indices), or an array (`Arr`, the same buffer). The block
//! keeps its scalar code unless every instruction has a vector form that cannot raise, every
//! operand pairs up and memory dependences allow it: an array the
//! body stores to is only accessed at the stored index. Arrays updated in place are unique
//! (value semantics), so they alias nothing else. Pairs run in order, so dependences between
//! pairs hold as in scalar code.
//!
//! A value carried from one iteration to the next, such as a sum, stays scalar (`Chain`): strict
//! floating-point order forbids reassociating it. Its terms are computed in pairs and added one
//! after the other, if there is enough work in a term for that to pay.
use super::*;

/// Shape of a value of a pair of copies.
#[derive(Clone, PartialEq, Debug)]
enum Sh {
    Unit,
    /// The same scalar in both lanes.
    Uni,
    /// Floats in an `f64x2`.
    Vec,
    /// Integers `sum(coef * value) + off[lane]` (values: scalars available to both lanes).
    Aff(Vec<(V, i64)>, [i64; 2]),
    /// An array: the buffer of the given root value.
    Arr(V),
    /// Two scalars, the second computed from the first: a running sum or product.
    Chain,
}

/// Where a pair's operand comes from.
#[derive(Clone, Copy)]
enum Src {
    /// A value both lanes share (defined before the pair).
    Out(V),
    /// The value at this position of the pair.
    Pos(usize),
}

struct Pair<'f> {
    a: Vec<&'f crate::ir::Inst>,
    b: Vec<&'f crate::ir::Inst>,
    pos_a: HashMap<V, usize>,
    pos_b: HashMap<V, usize>,
}

/// Which operand of copy b's `op` is `first`, copy a's result, if it is a sum, difference or product
/// carried on from it.
fn chain_operand(op: &Op, first: V, ob: &[V]) -> Option<usize> {
    let Op::Bin(op, ..) = op else { return None };
    match (ob[0] == first, ob[1] == first, op) {
        (true, false, BinOp::Add | BinOp::Sub | BinOp::Mul) => Some(0),
        (false, true, BinOp::Add | BinOp::Mul) => Some(1),
        _ => None,
    }
}

fn vflags() -> MemFlagsData {
    MemFlagsData::new().with_notrap()
}

impl<'a, 'b> Gen<'a, 'b> {
    /// Emit the unrolled block `u` with SIMD code; `false` (nothing emitted) if it does not
    /// qualify.
    pub(super) fn emit_simd(&mut self, u: &Unrolled) -> bool {
        if std::env::var("TUAR_SIMD").is_ok_and(|v| v == "0") {
            return false;
        }
        let ok = self.try_simd(u);
        if std::env::var("TUAR_JIT_LOG").is_ok_and(|v| !v.is_empty() && v != "0") {
            let what = if ok { "SIMD code" } else { "scalar code (no SIMD form)" };
            eprintln!("[jit] {}: unrolled loop (line {}) gets {what}", self.spec.name, self.f.blocks[u.block as usize].insts.first().map_or(0, |i| i.line));
        }
        ok
    }

    fn try_simd(&mut self, u: &Unrolled) -> bool {
        let f = self.f;
        let insts = &f.blocks[u.block as usize].insts;
        let ncopies = u.bounds.len() - 1;
        if ncopies < 2 || ncopies % 2 != 0 {
            return false;
        }
        let mut copies: Vec<Vec<&crate::ir::Inst>> = vec![Vec::new(); ncopies];
        for inst in insts {
            let Some(k) = (0..ncopies).find(|&k| u.bounds[k] <= inst.dst && inst.dst < u.bounds[k + 1]) else { return false };
            copies[k].push(inst);
        }
        if copies.iter().any(|c| c.len() != copies[0].len()) {
            return false;
        }
        // array values in the block share their root's buffer
        let mut root: HashMap<V, V> = HashMap::new();
        for inst in insts {
            if let Op::SetElt(a, ..) | Op::SetIndex(a, ..) | Op::TypeAssert(a, _) = &inst.op {
                if self.kind(inst.dst).is_array() {
                    let r = *root.get(a).unwrap_or(a);
                    root.insert(inst.dst, r);
                }
            }
        }
        let mut pairs = Vec::new();
        let mut shapes = Vec::new();
        for p in 0..ncopies / 2 {
            let (ca, cb) = (&copies[2 * p], &copies[2 * p + 1]);
            let pair = Pair {
                a: ca.clone(),
                b: cb.clone(),
                pos_a: ca.iter().enumerate().map(|(i, x)| (x.dst, i)).collect(),
                pos_b: cb.iter().enumerate().map(|(i, x)| (x.dst, i)).collect(),
            };
            let Some(sh) = self.analyse(&pair, &root) else { return false };
            pairs.push(pair);
            shapes.push(sh);
        }
        if shapes[0].contains(&Sh::Chain) {
            let work: usize = pairs[0].a.iter().zip(&shapes[0]).filter(|(_, s)| **s == Sh::Vec).map(|(i, _)| match i.op {
                Op::Bin(BinOp::Div, ..) => 4,
                Op::Bin(..) => 1,
                Op::Call { .. } => 2,
                _ => 0,
            }).sum();
            if work < 6 {
                return false;
            }
        }
        for (pair, sh) in pairs.iter().zip(&shapes) {
            self.emit_pair(pair, sh, &root);
        }
        true
    }

    fn src(&self, pair: &Pair, x: V, y: V) -> Option<Src> {
        match (pair.pos_a.get(&x), pair.pos_b.get(&y)) {
            (Some(p), Some(q)) if p == q => Some(Src::Pos(*p)),
            (None, None) if x == y => Some(Src::Out(x)),
            _ => None,
        }
    }

    fn int_const(&self, v: V) -> Option<i64> {
        match self.consts[v as usize] {
            Some(Lit::Int(c)) => Some(c),
            _ => None,
        }
    }

    /// An integer operand as an affine form.
    fn as_aff(&self, s: &Sh, x: V) -> Option<(Vec<(V, i64)>, [i64; 2])> {
        match s {
            Sh::Aff(t, o) => Some((t.clone(), *o)),
            Sh::Uni => Some(match self.int_const(x) {
                Some(c) => (vec![], [c, c]),
                None => (vec![(x, 1)], [0, 0]),
            }),
            _ => None,
        }
    }

    /// Shapes of the pair's values; `None`: no SIMD code for the block.
    fn analyse(&self, pair: &Pair, root: &HashMap<V, V>) -> Option<Vec<Sh>> {
        let mut sh: Vec<Sh> = Vec::with_capacity(pair.a.len());
        // memory accesses: (array root, index form, store?)
        let mut mem: Vec<(V, Sh, bool)> = Vec::new();
        let rt = |v: V| *root.get(&v).unwrap_or(&v);
        for (ia, ib) in pair.a.iter().zip(&pair.b) {
            if std::mem::discriminant(&ia.op) != std::mem::discriminant(&ib.op) || self.kind(ia.dst) != self.kind(ib.dst) {
                return None;
            }
            let (oa, ob) = (ia.op.operands(), ib.op.operands());
            if oa.len() != ob.len() {
                return None;
            }
            let mut ops: Vec<(Src, Sh, V)> = Vec::new();
            for (x, y) in oa.iter().zip(&ob) {
                if self.kind(*x).is_array() {
                    if rt(*x) != rt(*y) || !self.kind(*y).is_array() {
                        return None;
                    }
                    ops.push((Src::Out(*x), Sh::Arr(rt(*x)), *x));
                    continue;
                }
                if *y == ia.dst && chain_operand(&ia.op, ia.dst, &ob).is_some() && !pair.pos_a.contains_key(x) {
                    ops.push((Src::Out(*x), Sh::Chain, *x));
                    continue;
                }
                let s = self.src(pair, *x, *y)?;
                let shape = match s {
                    Src::Out(_) => Sh::Uni,
                    Src::Pos(p) if sh[p] == Sh::Chain => return None,
                    Src::Pos(p) => sh[p].clone(),
                };
                ops.push((s, shape, *x));
            }
            let all_uni = ops.iter().all(|(_, s, _)| matches!(s, Sh::Uni | Sh::Arr(_)));
            let k = self.kind(ia.dst);
            let out = match (&ia.op, &ib.op) {
                (Op::Const(x), Op::Const(y)) => match (x, y) {
                    _ if x == y => {
                        if matches!(x, Lit::Nothing) {
                            Sh::Unit
                        } else {
                            Sh::Uni
                        }
                    }
                    (Lit::Int(p), Lit::Int(q)) => Sh::Aff(vec![], [*p, *q]),
                    (Lit::Float(_), Lit::Float(_)) => Sh::Vec,
                    _ => return None,
                },
                (Op::TypeAssert(..), _) => ops[0].1.clone(),
                // arithmetic on whole arrays goes through the runtime
                (Op::Bin(..), _) if ops.iter().any(|o| matches!(o.1, Sh::Arr(_))) => return None,
                (Op::Bin(op, ..), Op::Bin(op2, ..)) if op == op2 && ops.iter().any(|o| o.1 == Sh::Chain) => {
                    let term = &ops[if ops[0].1 == Sh::Chain { 1 } else { 0 }];
                    if k != Kind::Float || term.1 != Sh::Vec || ops.iter().any(|o| self.kind(o.2) != Kind::Float) {
                        return None;
                    }
                    Sh::Chain
                }
                (Op::Bin(op, ..), Op::Bin(op2, ..)) if op == op2 => {
                    if all_uni && !matches!(op, BinOp::Pow | BinOp::Rem | BinOp::IntDiv) {
                        Sh::Uni
                    } else if k == Kind::Int {
                        let (a, b) = (&ops[0], &ops[1]);
                        let (ta, oa_) = self.as_aff(&a.1, a.2)?;
                        let (tb, ob_) = self.as_aff(&b.1, b.2)?;
                        match op {
                            BinOp::Add | BinOp::Sub => {
                                let sgn = if *op == BinOp::Add { 1 } else { -1 };
                                let mut t = ta;
                                for (v, c) in tb {
                                    t.push((v, sgn * c));
                                }
                                Sh::Aff(t, [oa_[0] + sgn * ob_[0], oa_[1] + sgn * ob_[1]])
                            }
                            BinOp::Mul => {
                                let (t, o, c) = match (self.int_const(a.2).filter(|_| matches!(a.1, Sh::Uni)), self.int_const(b.2).filter(|_| matches!(b.1, Sh::Uni))) {
                                    (_, Some(c)) => (ta, oa_, c),
                                    (Some(c), _) => (tb, ob_, c),
                                    _ => return None,
                                };
                                Sh::Aff(t.into_iter().map(|(v, x)| (v, x * c)).collect(), [o[0] * c, o[1] * c])
                            }
                            _ => return None,
                        }
                    } else if k == Kind::Float {
                        for (_, s, x) in &ops {
                            match (s, self.kind(*x)) {
                                (Sh::Uni | Sh::Vec, Kind::Float) | (Sh::Uni | Sh::Aff(..), Kind::Int) => {}
                                _ => return None,
                            }
                        }
                        match op {
                            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => Sh::Vec,
                            BinOp::Pow => {
                                let e = &ops[1];
                                let n = match self.consts[e.2 as usize] {
                                    Some(Lit::Int(n)) => n,
                                    Some(Lit::Float(c)) if c == 2.0 || c == 3.0 => c as i64,
                                    _ => return None,
                                };
                                if !matches!(e.1, Sh::Uni) || !(n == 2 || n == 3) || self.kind(ops[0].2) != Kind::Float {
                                    return None;
                                }
                                Sh::Vec
                            }
                            _ => return None,
                        }
                    } else {
                        return None;
                    }
                }
                (Op::Neg(_), _) => match (&ops[0].1, k) {
                    (Sh::Uni, _) => Sh::Uni,
                    (Sh::Vec, Kind::Float) => Sh::Vec,
                    (Sh::Aff(t, o), Kind::Int) => Sh::Aff(t.iter().map(|(v, c)| (*v, -c)).collect(), [-o[0], -o[1]]),
                    _ => return None,
                },
                (Op::Elt(_, idx), _) => {
                    let ak = self.kind(ops[0].2);
                    if idx.len() != 1 || !matches!(ak, Kind::VecF | Kind::MatF) {
                        return None;
                    }
                    let Sh::Arr(r) = ops[0].1 else { return None };
                    match &ops[1].1 {
                        Sh::Uni => {
                            mem.push((r, Sh::Uni, false));
                            Sh::Uni
                        }
                        Sh::Aff(t, o) if o[1] == o[0] + 1 => {
                            mem.push((r, Sh::Aff(t.clone(), *o), false));
                            Sh::Vec
                        }
                        _ => return None,
                    }
                }
                (Op::SetElt(_, idx, _), _) => {
                    let ak = self.kind(ops[0].2);
                    if idx.len() != 1 || !matches!(ak, Kind::VecF | Kind::MatF) {
                        return None;
                    }
                    let Sh::Arr(r) = ops[0].1 else { return None };
                    let Sh::Aff(t, o) = &ops[1].1 else { return None };
                    if o[1] != o[0] + 1 {
                        return None;
                    }
                    match (&ops[2].1, self.kind(ops[2].2)) {
                        (Sh::Uni | Sh::Vec, Kind::Float) | (Sh::Uni | Sh::Aff(..), Kind::Int) => {}
                        _ => return None,
                    }
                    mem.push((r, Sh::Aff(t.clone(), *o), true));
                    Sh::Arr(r)
                }
                (Op::Call { site, .. }, _) => {
                    let Some(Target::Intr(i)) = self.spec.t.targets[*site as usize] else { return None };
                    if let (Intr::MinMax(_), [x, y]) = (i, &ops[..]) {
                        if ops.iter().any(|o| self.kind(o.2) != Kind::Float) {
                            return None;
                        }
                        sh.push(match (&x.1, &y.1) {
                            (Sh::Uni, Sh::Uni) => Sh::Uni,
                            (Sh::Uni | Sh::Vec, Sh::Uni | Sh::Vec) => Sh::Vec,
                            _ => return None,
                        });
                        continue;
                    }
                    if ops.len() != 1 {
                        return None;
                    }
                    match (i, &ops[0].1, self.kind(ops[0].2)) {
                        (Intr::Abs | Intr::Abs2 | Intr::ToFloat, Sh::Uni, _) => Sh::Uni,
                        (Intr::Abs | Intr::Abs2 | Intr::ToFloat, Sh::Vec, Kind::Float) => Sh::Vec,
                        (Intr::ToFloat, Sh::Aff(..), Kind::Int) => Sh::Vec,
                        _ => return None,
                    }
                }
                _ => return None,
            };
            sh.push(out);
        }
        // an array stored to is only accessed at the stored index
        for (r, idx, store) in &mem {
            if *store && mem.iter().any(|(r2, i2, _)| r2 == r && i2 != idx) {
                return None;
            }
        }
        Some(sh)
    }

    /// Scalar value of an affine form's base (the sum of its terms).
    fn aff_base(&mut self, t: &[(V, i64)]) -> Cv {
        let mut acc: Option<Cv> = None;
        for (v, c) in t {
            let x = self.val(*v);
            let x = if *c == 1 { x } else { self.b.ins().imul_imm_s(x, *c) };
            acc = Some(match acc {
                None => x,
                Some(a) => self.b.ins().iadd(a, x),
            });
        }
        match acc {
            Some(a) => a,
            None => self.iconst(0),
        }
    }

    /// An operand as an `f64x2`.
    fn fvec(&mut self, s: &Sh, x: V, vecs: &HashMap<V, Cv>) -> Cv {
        match s {
            Sh::Vec => vecs[&x],
            Sh::Uni => {
                let v = self.val(x);
                let v = self.to_f64(self.kind(x), v);
                self.b.ins().splat(types::F64X2, v)
            }
            Sh::Aff(t, o) => {
                let base = self.aff_base(t);
                let l0 = self.b.ins().iadd_imm_s(base, o[0]);
                let l1 = self.b.ins().iadd_imm_s(base, o[1]);
                let f0 = self.b.ins().fcvt_from_sint(types::F64, l0);
                let f1 = self.b.ins().fcvt_from_sint(types::F64, l1);
                let v = self.b.ins().scalar_to_vector(types::F64X2, f0);
                self.b.ins().insertlane(v, f1, 1)
            }
            Sh::Unit | Sh::Arr(_) | Sh::Chain => unreachable!("not a number"),
        }
    }

    /// Address of element `base + off` (1-based) of the array `arr`: a pointer the copies share,
    /// and a displacement.
    fn lane_addr(&mut self, arr: V, t: &[(V, i64)], off: i64) -> (Cv, i32) {
        let data = self.vals[arr as usize][1];
        let base = self.aff_base(t);
        let (lin, disp) = match i32::try_from((off - 1) * 8) {
            Ok(d) => (base, d),
            Err(_) => (self.b.ins().iadd_imm_s(base, off - 1), 0),
        };
        let byte = self.b.ins().ishl_imm_u(lin, 3);
        (self.b.ins().iadd(data, byte), disp)
    }

    fn emit_pair(&mut self, pair: &Pair, sh: &[Sh], root: &HashMap<V, V>) {
        // vector values by the lane-0 value they stand for
        let mut vecs: HashMap<V, Cv> = HashMap::new();
        let rt = |v: V| *root.get(&v).unwrap_or(&v);
        for (j, (ia, ib)) in pair.a.iter().zip(&pair.b).enumerate() {
            let (oa, ob) = (ia.op.operands(), ib.op.operands());
            if sh[j] == Sh::Chain {
                let (Op::Bin(op, ..), Some(c)) = (&ia.op, chain_operand(&ia.op, ia.dst, &ob)) else { unreachable!("analysed") };
                let term = vecs[&oa[1 - c]];
                let mut acc = self.val(oa[c]);
                for (lane, dst) in [ia.dst, ib.dst].into_iter().enumerate() {
                    let t = self.b.ins().extractlane(term, lane as u8);
                    acc = match op {
                        BinOp::Add => self.b.ins().fadd(acc, t),
                        BinOp::Sub => self.b.ins().fsub(acc, t),
                        BinOp::Mul => self.b.ins().fmul(acc, t),
                        _ => unreachable!("analysed"),
                    };
                    self.vals[dst as usize] = vec![acc];
                }
                continue;
            }
            // operand shapes, keyed by lane-0 value (`Pos` operands' lane-0 value is in `vecs`)
            let ops: Vec<(Sh, V)> = oa
                .iter()
                .zip(&ob)
                .map(|(x, y)| {
                    if self.kind(*x).is_array() {
                        return (Sh::Arr(rt(*x)), rt(*x));
                    }
                    match self.src(pair, *x, *y).expect("analysed") {
                        Src::Out(v) => (Sh::Uni, v),
                        Src::Pos(p) => (sh[p].clone(), pair.a[p].dst),
                    }
                })
                .collect();
            let (da, db) = (ia.dst, ib.dst);
            match &sh[j] {
                Sh::Chain => unreachable!("done above"),
                Sh::Unit => {
                    self.vals[da as usize] = vec![];
                    self.vals[db as usize] = vec![];
                }
                Sh::Uni => {
                    // all operands uniform: lane 0's scalar code serves both lanes
                    self.line = ia.line;
                    self.unwind = ia.unwind.clone();
                    let out = self.emit(&ia.op, da).expect("uniform scalar code");
                    self.vals[da as usize] = out.clone();
                    self.vals[db as usize] = out;
                }
                Sh::Aff(t, o) => {
                    let base = self.aff_base(t);
                    let l0 = self.b.ins().iadd_imm_s(base, o[0]);
                    let l1 = self.b.ins().iadd_imm_s(base, o[1]);
                    self.vals[da as usize] = vec![l0];
                    self.vals[db as usize] = vec![l1];
                }
                Sh::Arr(r) => {
                    if let Op::SetElt(_, _, _) = &ia.op {
                        let (Sh::Aff(t, o), (vs, vx)) = (&ops[1].0, &ops[2]) else { unreachable!() };
                        let v = self.fvec(vs, *vx, &vecs);
                        let (addr, disp) = self.lane_addr(*r, t, o[0]);
                        self.b.ins().store(vflags(), v, addr, disp);
                    }
                    let w = self.vals[*r as usize].clone();
                    self.vals[da as usize] = w.clone();
                    self.vals[db as usize] = w;
                }
                Sh::Vec => {
                    let v = match &ia.op {
                        Op::Const(Lit::Float(x)) => {
                            let Op::Const(Lit::Float(y)) = ib.op else { unreachable!() };
                            let a = self.b.ins().f64const(*x);
                            let b = self.b.ins().f64const(y);
                            let v = self.b.ins().scalar_to_vector(types::F64X2, a);
                            self.b.ins().insertlane(v, b, 1)
                        }
                        Op::Bin(BinOp::Pow, ..) => {
                            let x = self.fvec(&ops[0].0, ops[0].1, &vecs);
                            let n = match self.consts[ops[1].1 as usize] {
                                Some(Lit::Int(n)) => n,
                                Some(Lit::Float(c)) => c as i64,
                                _ => unreachable!(),
                            };
                            let x2 = self.b.ins().fmul(x, x);
                            if n == 3 { self.b.ins().fmul(x2, x) } else { x2 }
                        }
                        Op::Bin(op, ..) => {
                            let x = self.fvec(&ops[0].0, ops[0].1, &vecs);
                            let y = self.fvec(&ops[1].0, ops[1].1, &vecs);
                            match op {
                                BinOp::Add => self.b.ins().fadd(x, y),
                                BinOp::Sub => self.b.ins().fsub(x, y),
                                BinOp::Mul => self.b.ins().fmul(x, y),
                                BinOp::Div => self.b.ins().fdiv(x, y),
                                _ => unreachable!(),
                            }
                        }
                        Op::Neg(_) => {
                            let x = self.fvec(&ops[0].0, ops[0].1, &vecs);
                            self.b.ins().fneg(x)
                        }
                        Op::TypeAssert(..) => self.fvec(&ops[0].0, ops[0].1, &vecs),
                        Op::Elt(..) => {
                            let (Sh::Arr(r), Sh::Aff(t, o)) = (&ops[0].0, &ops[1].0) else { unreachable!() };
                            let (addr, disp) = self.lane_addr(*r, t, o[0]);
                            self.b.ins().load(types::F64X2, vflags(), addr, disp)
                        }
                        Op::Call { site, .. } if ops.len() == 2 => {
                            let x = self.fvec(&ops[0].0, ops[0].1, &vecs);
                            let y = self.fvec(&ops[1].0, ops[1].1, &vecs);
                            match self.spec.t.targets[*site as usize] {
                                Some(Target::Intr(Intr::MinMax(true))) => self.b.ins().fmax(x, y),
                                _ => self.b.ins().fmin(x, y),
                            }
                        }
                        Op::Call { site, .. } => {
                            let x = self.fvec(&ops[0].0, ops[0].1, &vecs);
                            match self.spec.t.targets[*site as usize] {
                                Some(Target::Intr(Intr::Abs)) => self.b.ins().fabs(x),
                                Some(Target::Intr(Intr::Abs2)) => self.b.ins().fmul(x, x),
                                _ => x,
                            }
                        }
                        _ => unreachable!("analysed"),
                    };
                    vecs.insert(da, v);
                    // scalar lanes for uses outside the pair (unused ones are removed)
                    let l0 = self.b.ins().extractlane(v, 0);
                    let l1 = self.b.ins().extractlane(v, 1);
                    self.vals[da as usize] = vec![l0];
                    self.vals[db as usize] = vec![l1];
                }
            }
        }
    }
}
