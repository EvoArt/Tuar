//! Forward mode: tangent code interleaved with the primal, returning `(f, Tuar v)` (or just `Tuar v`,
//! the input of reverse mode for Hessian-vector products).
//!
//! The tangent `v` is a new parameter after `x`. Every value that depends on `x` and influences
//! the result gets a tangent value computed right after it; block parameters get tangent
//! parameters, edges pass tangents (zero where the incoming value does not depend on `x`).
//! Control flow is the primal's: forward mode needs no tape.
use super::*;

pub fn forward(it: &Interp, flat: &Flat, tangent_only: bool) -> IResult<Func> {
    let p = &flat.f;
    let x = p.blocks[0].params[0];
    let need = activity(p, &flat.t.tys, &[x]);
    let cfg = Cfg::of(p);
    let fw = Fwd { g: Gen::new(it, p.clone(), &flat.t.tys), p, t: &flat.t, cfg, need, tan: HashMap::new() };
    fw.run(tangent_only)
}

struct Fwd<'a> {
    g: Gen<'a>,
    p: &'a Func,
    t: &'a Typed,
    cfg: Cfg,
    need: Vec<bool>,
    tan: HashMap<V, V>,
}

impl<'a> Fwd<'a> {
    fn pk(&self, v: V) -> Option<Kind> {
        match self.t.tys.get(v as usize) {
            Some(Ty::K(k)) => Some(*k),
            _ => None,
        }
    }

    fn tn(&self, v: V) -> Option<V> {
        self.tan.get(&v).copied()
    }

    /// The tangent of `v`, zero if it has none.
    fn tz(&mut self, v: V) -> IResult<V> {
        match self.tn(v) {
            Some(t) => Ok(t),
            None if self.pk(v).is_none() => Ok(v),
            None => self.g.zero_like(v),
        }
    }

    fn run(mut self, tangent_only: bool) -> IResult<Func> {
        let p = self.p;
        let x = p.blocks[0].params[0];
        let kx = self.pk(x);
        let v = self.g.new_val(kx);
        self.g.f.blocks[0].params.insert(1, v);
        self.tan.insert(x, v);
        for &b in &p.rpo[1..] {
            for &pv in &p.blocks[b as usize].params {
                if self.need[pv as usize] {
                    let k = self.pk(pv);
                    let tp = self.g.param(b, k);
                    self.tan.insert(pv, tp);
                }
            }
        }
        for &b in &p.rpo {
            let insts = std::mem::take(&mut self.g.f.blocks[b as usize].insts);
            self.g.cur = b;
            for inst in insts {
                self.g.line = inst.line;
                self.g.f.blocks[b as usize].insts.push(inst.clone());
                if self.need[inst.dst as usize] {
                    if let Some(t) = self.rule(&inst)? {
                        let t = if is_arr(self.pk(inst.dst)) && !is_arr(self.g.kind(t)) { self.g.fill_like(inst.dst, t)? } else { t };
                        self.tan.insert(inst.dst, t);
                    }
                }
            }
            let term = self.g.f.blocks[b as usize].term.clone().unwrap_or(Term::Unreachable);
            match term {
                Term::Ret(y, _) => {
                    let ty = self.tz(y)?;
                    let r = if tangent_only {
                        ty
                    } else {
                        let k = tuar_vm::tier::tuple_kind(&[self.pk(y).unwrap_or(Kind::Float), self.g.kind(ty).unwrap_or(Kind::Float)]);
                        self.g.emit(Op::MkTuple(vec![y, ty]), Some(k))
                    };
                    self.g.set_term(Term::Ret(r, vec![]));
                }
                Term::Jump(_) | Term::Br(..) => {
                    let edges: Vec<Edge> = term.edges().into_iter().cloned().collect();
                    let mut extra: Vec<Vec<V>> = Vec::new();
                    for e in &edges {
                        let mut ts = Vec::new();
                        for (pv, a) in p.blocks[e.to as usize].params.iter().zip(&e.args) {
                            if self.need[*pv as usize] {
                                ts.push(self.tz(*a)?);
                            }
                        }
                        extra.push(ts);
                    }
                    let t = self.g.f.blocks[b as usize].term.as_mut().unwrap();
                    for (e, ts) in t.edges_mut().into_iter().zip(extra) {
                        e.args.extend(ts);
                    }
                }
                Term::Unreachable => {}
            }
        }
        Ok(self.g.finish())
    }

    /// Sum of optional terms (`None`: all zero).
    fn sum(&mut self, ts: Vec<Option<V>>) -> IResult<Option<V>> {
        let mut acc: Option<V> = None;
        for t in ts.into_iter().flatten() {
            acc = Some(match acc {
                None => t,
                Some(a) => self.g.ew(BinOp::Add, a, t)?,
            });
        }
        Ok(acc)
    }

    /// `t * c` elementwise if `t` is a tangent.
    fn scale(&mut self, t: Option<V>, c: V) -> IResult<Option<V>> {
        match t {
            Some(t) => Ok(Some(self.g.ew(BinOp::Mul, t, c)?)),
            None => Ok(None),
        }
    }

    /// ∂(a^b)/∂a = b a^(b-1), elementwise.
    fn dpow_base(&mut self, a: V, b: V) -> IResult<V> {
        match const_of(self.p, &self.cfg, b) {
            Some(Lit::Int(0)) => Ok(self.g.fc(0.0)),
            Some(Lit::Float(x)) if x == 0.0 => Ok(self.g.fc(0.0)),
            Some(Lit::Int(1)) => Ok(self.g.fc(1.0)),
            Some(Lit::Float(x)) if x == 1.0 => Ok(self.g.fc(1.0)),
            Some(Lit::Int(2)) => {
                let two = self.g.fc(2.0);
                self.g.ew(BinOp::Mul, two, a)
            }
            Some(Lit::Float(x)) if x == 2.0 => {
                let two = self.g.fc(2.0);
                self.g.ew(BinOp::Mul, two, a)
            }
            _ => {
                let one = if self.pk(b) == Some(Kind::Int) { self.g.ic(1) } else { self.g.fc(1.0) };
                let bm1 = self.g.ew(BinOp::Sub, b, one)?;
                let pw = self.g.ew(BinOp::Pow, a, bm1)?;
                self.g.ew(BinOp::Mul, b, pw)
            }
        }
    }

    /// The tangent of `a .^ b` / `a ^ b` (`d` its value).
    fn pow(&mut self, a: V, b: V, d: V) -> IResult<Option<V>> {
        let t1 = match self.tn(a) {
            Some(ta) => {
                let dp = self.dpow_base(a, b)?;
                Some(self.g.ew(BinOp::Mul, ta, dp)?)
            }
            None => None,
        };
        let t2 = match self.tn(b) {
            Some(tb) => {
                let la = self.g.ecall("log", vec![a])?;
                let u = self.g.ew(BinOp::Mul, d, la)?;
                Some(self.g.ew(BinOp::Mul, tb, u)?)
            }
            None => None,
        };
        self.sum(vec![t1, t2])
    }

    fn rule(&mut self, inst: &Inst) -> IResult<Option<V>> {
        let d = inst.dst;
        match &inst.op {
            Op::Bin(op, a, b) => self.rule_bin(*op, *a, *b, d),
            Op::Neg(a) => match self.tn(*a) {
                Some(t) => Ok(Some(self.g.neg(t)?)),
                None => Ok(None),
            },
            Op::TypeAssert(a, _) => Ok(self.tn(*a)),
            Op::Select(c, a, b) => {
                if is_arr(self.pk(d)) {
                    return bail("forward mode through `ifelse` of arrays: not supported yet");
                }
                let (ta, tb) = (self.tz(*a)?, self.tz(*b)?);
                Ok(Some(self.g.emit(Op::Select(*c, ta, tb), Some(Kind::Float))))
            }
            Op::Call { args, .. } => self.rule_call(inst, args),
            Op::Bcast { f, op, args } => self.rule_bcast(d, f, *op, args),
            Op::Index(a, idx) | Op::Elt(a, idx) if is_arr(self.pk(*a)) => match self.tn(*a) {
                Some(ta) => Ok(Some(self.g.emit(Op::Elt(ta, idx.clone()), Some(Kind::Float)))),
                None => Ok(None),
            },
            Op::SetIndex(a, idx, v) | Op::SetElt(a, idx, v) => {
                let base = self.tz(*a)?;
                let tv = self.tz(*v)?;
                let k = self.pk(d);
                Ok(Some(self.g.emit(Op::SetElt(base, idx.clone(), tv), k)))
            }
            Op::Fill(v, dims) => match self.tn(*v) {
                Some(tv) => {
                    let k = self.pk(d);
                    Ok(Some(self.g.emit(Op::Fill(tv, dims.clone()), k)))
                }
                None => Ok(None),
            },
            Op::NewVec { len, like, any } => {
                if self.pk(d) != Some(Kind::VecF) {
                    return Ok(None);
                }
                Ok(Some(self.g.emit(Op::NewVec { len: *len, like: *like, any: *any }, Some(Kind::VecF))))
            }
            Op::VecLit(xs) => {
                let mut ts = Vec::new();
                for x in xs {
                    ts.push(match self.tn(*x) {
                        Some(t) => t,
                        None => self.g.fc(0.0),
                    });
                }
                Ok(Some(self.g.emit(Op::VecLit(ts), Some(Kind::VecF))))
            }
            op => bail(format!("forward mode: no rule for {}", rev::op_desc(op))),
        }
    }

    fn rule_bin(&mut self, op: BinOp, a: V, b: V, d: V) -> IResult<Option<V>> {
        let (ta, tb) = (self.tn(a), self.tn(b));
        match op {
            BinOp::Add => self.sum(vec![ta, tb]),
            BinOp::Sub => {
                let nb = match tb {
                    Some(t) => Some(self.g.neg(t)?),
                    None => None,
                };
                self.sum(vec![ta, nb])
            }
            BinOp::Mul => {
                let mat = (matches!(self.pk(a), Some(Kind::MatF)) && is_arr(self.pk(b))) || (self.pk(a) == Some(Kind::VecF) && self.pk(b) == Some(Kind::MatF));
                let t1 = match ta {
                    Some(t) if mat => Some(self.g.bin(BinOp::Mul, t, b)?),
                    Some(t) => Some(self.mul(t, b)?),
                    None => None,
                };
                let t2 = match tb {
                    Some(t) if mat => Some(self.g.bin(BinOp::Mul, a, t)?),
                    Some(t) => Some(self.mul(a, t)?),
                    None => None,
                };
                self.sum(vec![t1, t2])
            }
            BinOp::Div => {
                let t1 = match ta {
                    Some(t) => Some(self.div(t, b)?),
                    None => None,
                };
                let t2 = match tb {
                    Some(t) => {
                        let u = self.mul(d, t)?;
                        let w = self.div(u, b)?;
                        Some(self.g.neg(w)?)
                    }
                    None => None,
                };
                self.sum(vec![t1, t2])
            }
            BinOp::Pow => self.pow(a, b, d),
            op => bail(format!("forward mode: no rule for the operator {}", op.name())),
        }
    }

    /// `a * b` for scalars or scaling an array (whole-array multiplication, not elementwise
    /// between arrays).
    fn mul(&mut self, a: V, b: V) -> IResult<V> {
        if is_arr(self.g.kind(a)) && is_arr(self.g.kind(b)) {
            return self.g.ew(BinOp::Mul, a, b);
        }
        self.g.bin(BinOp::Mul, a, b)
    }

    fn div(&mut self, a: V, b: V) -> IResult<V> {
        if is_arr(self.g.kind(b)) {
            return self.g.ew(BinOp::Div, a, b);
        }
        self.g.bin(BinOp::Div, a, b)
    }

    fn rule_call(&mut self, inst: &Inst, args: &[V]) -> IResult<Option<V>> {
        let d = inst.dst;
        let Some((name, target)) = builtin_name(self.g.it, self.t, &inst.op) else { return bail("internal: call without a resolved built-in") };
        let t0 = args.first().and_then(|a| self.tn(*a));
        match target {
            Target::Intr(infer::Intr::ToFloat) => Ok(t0),
            Target::Intr(infer::Intr::Sqrt | infer::Intr::Math1(_)) => {
                let name = if matches!(target, Target::Intr(infer::Intr::Sqrt)) { "sqrt".to_string() } else { name };
                let Some(e) = rules::d1(&name) else { return bail(format!("no derivative rule for `{name}`")) };
                let Some(t) = t0 else { return Ok(None) };
                let dd = self.g.expr(&e, Some(args[0]), Some(d))?;
                Ok(Some(self.g.bin(BinOp::Mul, dd, t)?))
            }
            Target::Intr(infer::Intr::Abs) => {
                let Some(t) = t0 else { return Ok(None) };
                let z = self.g.fc(0.0);
                let pos = self.g.bin(BinOp::Gt, args[0], z)?;
                let neg = self.g.bin(BinOp::Lt, args[0], z)?;
                let nt = self.g.neg(t)?;
                let s1 = self.g.emit(Op::Select(neg, nt, z), Some(Kind::Float));
                Ok(Some(self.g.emit(Op::Select(pos, t, s1), Some(Kind::Float))))
            }
            Target::Intr(infer::Intr::Abs2) => {
                let Some(t) = t0 else { return Ok(None) };
                let two = self.g.fc(2.0);
                let u = self.g.bin(BinOp::Mul, two, args[0])?;
                Ok(Some(self.g.bin(BinOp::Mul, u, t)?))
            }
            Target::Intr(infer::Intr::Clamp) => {
                let (x, lo, hi) = (args[0], args[1], args[2]);
                let z = self.g.fc(0.0);
                let mut ts = Vec::new();
                if let Some(t) = self.tn(x) {
                    let c1 = self.g.bin(BinOp::Ge, x, lo)?;
                    let c2 = self.g.bin(BinOp::Le, x, hi)?;
                    let inside = self.g.emit(Op::And(c1, c2), Some(Kind::Bool));
                    ts.push(Some(self.g.emit(Op::Select(inside, t, z), Some(Kind::Float))));
                }
                if let Some(t) = self.tn(lo) {
                    let c = self.g.bin(BinOp::Lt, x, lo)?;
                    ts.push(Some(self.g.emit(Op::Select(c, t, z), Some(Kind::Float))));
                }
                if let Some(t) = self.tn(hi) {
                    let c = self.g.bin(BinOp::Gt, x, hi)?;
                    ts.push(Some(self.g.emit(Op::Select(c, t, z), Some(Kind::Float))));
                }
                self.sum(ts)
            }
            Target::Intr(infer::Intr::Math2(_)) => self.rule_math2(&name, args),
            Target::Rt(_) | Target::Intr(infer::Intr::MinMax(_)) => match (name.as_str(), args.len()) {
                ("min" | "max", 2) => {
                    let c = self.g.bin(if name == "min" { BinOp::Le } else { BinOp::Ge }, args[0], args[1])?;
                    let (ta, tb) = (self.tz(args[0])?, self.tz(args[1])?);
                    Ok(Some(self.g.emit(Op::Select(c, ta, tb), Some(Kind::Float))))
                }
                ("ifelse", 3) => {
                    let (ta, tb) = (self.tz(args[1])?, self.tz(args[2])?);
                    Ok(Some(self.g.emit(Op::Select(args[0], ta, tb), Some(Kind::Float))))
                }
                ("hypot", 2) => {
                    let mut ts = Vec::new();
                    for &a in args {
                        if let Some(t) = self.tn(a) {
                            let u = self.g.bin(BinOp::Mul, a, t)?;
                            ts.push(Some(self.g.bin(BinOp::Div, u, d)?));
                        }
                    }
                    self.sum(ts)
                }
                ("muladd" | "fma", 3) => {
                    let t1 = self.scale(self.tn(args[0]), args[1])?;
                    let t2 = self.scale(self.tn(args[1]), args[0])?;
                    let t3 = self.tn(args[2]);
                    self.sum(vec![t1, t2, t3])
                }
                ("atan", 2) => {
                    let (y, x) = (args[0], args[1]);
                    let yy = self.g.bin(BinOp::Mul, y, y)?;
                    let xx = self.g.bin(BinOp::Mul, x, x)?;
                    let r = self.g.bin(BinOp::Add, yy, xx)?;
                    let t1 = match self.tn(y) {
                        Some(t) => {
                            let u = self.g.bin(BinOp::Mul, x, t)?;
                            Some(self.g.bin(BinOp::Div, u, r)?)
                        }
                        None => None,
                    };
                    let t2 = match self.tn(x) {
                        Some(t) => {
                            let u = self.g.bin(BinOp::Mul, y, t)?;
                            let w = self.g.bin(BinOp::Div, u, r)?;
                            Some(self.g.neg(w)?)
                        }
                        None => None,
                    };
                    self.sum(vec![t1, t2])
                }
                ("xlogy" | "xlog1py" | "logbeta", 2) => self.rule_math2(&name, args),
                ("sum" | "mean", 1) => match t0 {
                    Some(t) => Ok(Some(self.g.call(&name, vec![t], Kind::Float)?)),
                    None => Ok(None),
                },
                ("copy", 1) => Ok(t0),
                ("_bassign", 2) => match t0 {
                    Some(t) => {
                        let k = self.pk(d).unwrap_or(Kind::VecF);
                        Ok(Some(self.g.call("_bcastto", vec![t, d], k)?))
                    }
                    None => Ok(None),
                },
                ("sign", 1) => Ok(None),
                ("logdet" | "det", 1) => match t0 {
                    Some(t) => {
                        let ai = self.g.call("inv", vec![args[0]], Kind::MatF)?;
                        let ait = self.g.call("permutedims", vec![ai], Kind::MatF)?;
                        let r = self.g.call("dot", vec![ait, t], Kind::Float)?;
                        if name == "det" {
                            Ok(Some(self.g.bin(BinOp::Mul, d, r)?))
                        } else {
                            Ok(Some(r))
                        }
                    }
                    None => Ok(None),
                },
                ("tr" | "tril" | "triu" | "_phi" | "_sym" | "_symmetric", _) => match t0 {
                    Some(t) => {
                        let mut xs = vec![t];
                        xs.extend_from_slice(&args[1..]);
                        let k = self.pk(d).unwrap_or(Kind::MatF);
                        Ok(Some(self.g.call(&name, xs, k)?))
                    }
                    None => Ok(None),
                },
                ("inv", 1) => match t0 {
                    Some(t) => {
                        let a1 = self.g.bin(BinOp::Mul, d, t)?;
                        let a2 = self.g.bin(BinOp::Mul, a1, d)?;
                        Ok(Some(self.g.neg(a2)?))
                    }
                    None => Ok(None),
                },
                ("_kern", 4) => {
                    if self.tn(args[0]).is_some() || self.tn(args[1]).is_some() {
                        return bail("the derivative of a covariance with respect to the points");
                    }
                    match self.tn(args[2]) {
                        Some(t) => Ok(Some(self.g.call("_kerntan", vec![t, args[0], args[1], args[2], args[3]], Kind::MatF)?)),
                        None => Ok(None),
                    }
                }
                ("\\" | "_lsolve" | "_lsolvet", 2) => {
                    // Ż = A \ (Ḃ - Ȧ Z) (Lᵀ for `_lsolvet`)
                    let (ta, tb) = (self.tn(args[0]), self.tn(args[1]));
                    if ta.is_none() && tb.is_none() {
                        return Ok(None);
                    }
                    let kb = self.pk(args[1]).unwrap_or(Kind::VecF);
                    let az = match ta {
                        Some(t) if name == "_lsolvet" => Some(self.g.call("_tmul", vec![t, d], kb)?),
                        Some(t) => Some(self.g.bin(BinOp::Mul, t, d)?),
                        None => None,
                    };
                    let r = match (tb, az) {
                        (Some(b), Some(z)) => self.g.ew(BinOp::Sub, b, z)?,
                        (Some(b), None) => b,
                        (None, Some(z)) => self.g.neg(z)?,
                        (None, None) => unreachable!(),
                    };
                    Ok(Some(self.g.call(&name, vec![args[0], r], kb)?))
                }
                ("_cholL", 1) => match t0 {
                    Some(t) => {
                        // L̇ = L Φ(L⁻¹ sym(Ȧ) L⁻ᵀ)
                        let s = self.g.call("_sym", vec![t], Kind::MatF)?;
                        let x = self.g.call("_lsolve", vec![d, s], Kind::MatF)?;
                        let xt = self.g.call("permutedims", vec![x], Kind::MatF)?;
                        let y = self.g.call("_lsolve", vec![d, xt], Kind::MatF)?;
                        let p = self.g.call("_phi", vec![y], Kind::MatF)?;
                        Ok(Some(self.g.bin(BinOp::Mul, d, p)?))
                    }
                    None => Ok(None),
                },
                ("adjoint" | "transpose" | "permutedims" | "vec", 1) => match t0 {
                    Some(t) => {
                        let k = self.pk(d).unwrap_or(Kind::MatF);
                        let name = if name == "permutedims" || self.pk(args[0]) == Some(Kind::MatF) && name != "vec" { "permutedims" } else { name.as_str() };
                        Ok(Some(self.g.call(name, vec![t], k)?))
                    }
                    None => Ok(None),
                },
                ("#matlit", _) => {
                    let mut ts = vec![args[0], args[1]];
                    let mut any = false;
                    for x in &args[2..] {
                        match self.tn(*x) {
                            Some(t) => {
                                any = true;
                                ts.push(t)
                            }
                            None => ts.push(self.g.fc(0.0)),
                        }
                    }
                    if !any {
                        return Ok(None);
                    }
                    Ok(Some(self.g.call("#matlit", ts, Kind::MatF)?))
                }
                ("diagm", 1) => match t0 {
                    Some(t) => Ok(Some(self.g.call("diagm", vec![t], Kind::MatF)?)),
                    None => Ok(None),
                },
                ("gpu" | "cpu", 1) => match t0 {
                    Some(t) => {
                        let k = self.pk(d).ok_or_else(|| infer::Bail("internal: the kind of an array".into()))?;
                        Ok(Some(self.g.call(&name, vec![t], k)?))
                    }
                    None => Ok(None),
                },
                ("diag", 1) => match t0 {
                    Some(t) => Ok(Some(self.g.call("diag", vec![t], Kind::VecF)?)),
                    None => Ok(None),
                },
                ("_tmul", 3) => {
                    let mut ts = Vec::new();
                    for q in 0..3 {
                        if let Some(t) = self.tn(args[q]) {
                            let mut xs = args.to_vec();
                            xs[q] = t;
                            ts.push(Some(self.g.call("_tmul", xs, Kind::Float)?));
                        }
                    }
                    self.sum(ts)
                }
                ("dot", 2) | ("_tmul", 2) => {
                    let k = self.pk(d).unwrap_or(Kind::Float);
                    let t1 = match self.tn(args[0]) {
                        Some(t) => Some(self.g.call(&name, vec![t, args[1]], k)?),
                        None => None,
                    };
                    let t2 = match self.tn(args[1]) {
                        Some(t) => Some(self.g.call(&name, vec![args[0], t], k)?),
                        None => None,
                    };
                    self.sum(vec![t1, t2])
                }
                ("norm", 1) => match t0 {
                    Some(t) => {
                        let dt = self.g.call("dot", vec![args[0], t], Kind::Float)?;
                        Ok(Some(self.g.bin(BinOp::Div, dt, d)?))
                    }
                    None => Ok(None),
                },
                _ => bail(format!("no derivative rule for `{name}` (with {} argument(s))", args.len())),
            },
            _ => bail(format!("no derivative rule for `{name}`")),
        }
    }

    fn rule_math2(&mut self, name: &str, args: &[V]) -> IResult<Option<V>> {
        let (x, y) = (args[0], args[1]);
        match name {
            "xlogy" | "xlog1py" => {
                let t1 = match self.tn(x) {
                    Some(t) => {
                        let l = self.g.call(if name == "xlogy" { "log" } else { "log1p" }, vec![y], Kind::Float)?;
                        Some(self.g.bin(BinOp::Mul, t, l)?)
                    }
                    None => None,
                };
                let t2 = match self.tn(y) {
                    Some(t) => {
                        let den = if name == "xlogy" {
                            y
                        } else {
                            let one = self.g.fc(1.0);
                            self.g.bin(BinOp::Add, one, y)?
                        };
                        let u = self.g.bin(BinOp::Mul, x, t)?;
                        Some(self.g.bin(BinOp::Div, u, den)?)
                    }
                    None => None,
                };
                self.sum(vec![t1, t2])
            }
            "logbeta" => {
                let ab = self.g.bin(BinOp::Add, x, y)?;
                let s = self.g.call("digamma", vec![ab], Kind::Float)?;
                let mut ts = Vec::new();
                for v in [x, y] {
                    if let Some(t) = self.tn(v) {
                        let dg = self.g.call("digamma", vec![v], Kind::Float)?;
                        let w = self.g.bin(BinOp::Sub, dg, s)?;
                        ts.push(Some(self.g.bin(BinOp::Mul, w, t)?));
                    }
                }
                self.sum(ts)
            }
            _ => bail(format!("no derivative rule for `{name}`")),
        }
    }

    fn rule_bcast(&mut self, d: V, f: &Value, op: Option<BinOp>, args: &[V]) -> IResult<Option<V>> {
        let t = self.rule_bcast1(d, f, op, args)?;
        // a tangent passed through from one operand has that operand's shape, which may be
        // smaller than the result's (`v .+ M`, `[a] .+ v`): extend it (`_bcastto`, the identity
        // when the shapes agree)
        let arrays = args.iter().filter(|a| is_arr(self.pk(**a))).count();
        let passed = matches!(op, Some(BinOp::Add | BinOp::Sub)) && args.iter().filter(|a| self.tn(**a).is_some()).count() == 1;
        match t {
            Some(t) if passed && is_arr(self.pk(d)) && (arrays > 1 || self.g.kind(t) != self.pk(d)) => {
                let k = self.pk(d).unwrap();
                Ok(Some(self.g.call("_bcastto", vec![t, d], k)?))
            }
            t => Ok(t),
        }
    }

    fn rule_bcast1(&mut self, d: V, f: &Value, op: Option<BinOp>, args: &[V]) -> IResult<Option<V>> {
        let ts: Vec<Option<V>> = args.iter().map(|a| self.tn(*a)).collect();
        match (op, args.len()) {
            (Some(BinOp::Add), 2) => self.sum(ts),
            (Some(BinOp::Sub), 2) => {
                let nb = match ts[1] {
                    Some(t) => Some(self.g.neg(t)?),
                    None => None,
                };
                self.sum(vec![ts[0], nb])
            }
            (Some(BinOp::Mul), 2) => {
                let t1 = self.scale(ts[0], args[1])?;
                let t2 = self.scale(ts[1], args[0])?;
                self.sum(vec![t1, t2])
            }
            (Some(BinOp::Div), 2) => {
                let t1 = match ts[0] {
                    Some(t) => Some(self.g.ew(BinOp::Div, t, args[1])?),
                    None => None,
                };
                let t2 = match ts[1] {
                    Some(t) => {
                        let u = self.g.ew(BinOp::Mul, d, t)?;
                        let w = self.g.ew(BinOp::Div, u, args[1])?;
                        Some(self.g.neg(w)?)
                    }
                    None => None,
                };
                self.sum(vec![t1, t2])
            }
            (Some(BinOp::Pow), 2) => self.pow(args[0], args[1], d),
            (None, 1) => {
                let Value::Func(fid) = f else { return bail("broadcast of a non-function") };
                let func = &self.g.it.fns[*fid as usize];
                let name = func.name.to_string();
                if !func.methods.is_empty() {
                    return bail(format!("broadcast of the user function `{name}`: write a loop instead"));
                }
                let Some(e) = rules::d1(&name) else { return bail(format!("no derivative rule for `{name}.`")) };
                let Some(t) = ts[0] else { return Ok(None) };
                let dd = self.g.expr(&e, Some(args[0]), Some(d))?;
                Ok(Some(self.g.ew(BinOp::Mul, dd, t)?))
            }
            (Some(BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge | BinOp::Eq | BinOp::Ne), _) => Ok(None),
            (Some(op), _) => bail(format!("no derivative rule for the broadcast operator .{}", op.name())),
            // (over arrays on the GPU; ordinary ones are loops)
            (None, 2 | 3) if matches!(f, Value::Func(_)) => {
                let Value::Func(fid) = f else { unreachable!() };
                let name = self.g.it.fns[*fid as usize].name.clone();
                if matches!(&*name, "&" | "|") {
                    return Ok(None);
                }
                let mut parts = Vec::with_capacity(ts.len());
                for (i, t) in ts.iter().enumerate() {
                    parts.push(match t {
                        // (the condition of an `ifelse` has no derivative)
                        Some(_) if i == 0 && &*name == "ifelse" => None,
                        Some(t) => Some(self.g.partial(&name, i, args, *t)?),
                        None => None,
                    });
                }
                self.sum(parts)
            }
            (None, n) => bail(format!("no derivative rule for a broadcast of a function of {n} arguments")),
        }
    }
}
