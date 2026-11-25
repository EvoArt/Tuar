//! Lowered `Node` tree → SSA (`ir.rs`).
//!
//! Variables (slots) become SSA values with the on-the-fly construction of Braun et al., "Simple
//! and Efficient Construction of Static Single Assignment Form" (CC 2013): block parameters are
//! created on demand when a variable is read, loop headers stay unsealed until their back edges
//! are known. Trivial block parameters are removed afterwards.
//!
//! The IR is built once per method and does not depend on argument types, so the checks that need
//! no types run here:
//! - definite assignment: no instruction may use a variable that is unassigned on some path
//!   (T0 would raise `UndefVarError`; compiled code does not track definedness);
//! - in-place updates: values connected by `setindex`, block arguments and type assertions share
//!   one buffer. `setindex` writes that buffer in place, which is only correct if no other version
//!   of it is live afterwards (otherwise T0's copy-on-write would have copied). Liveness decides.
use crate::infer::{IResult, bail, callee_value, eachindex_arg, node_name};
use crate::ir::*;
use j_vm::interp::Interp;
use j_vm::lower::{BinOp, LValue, Lambda, Node, Pattern};
use j_vm::value::{Sym, Type, Value};
use std::collections::HashMap;
use std::rc::Rc;

pub fn build(it: &Interp, lam: &Lambda) -> IResult<Func> {
    if !lam.kwparams.is_empty() || !lam.capture_slots.is_empty() || lam.vararg {
        return bail("keyword parameters, varargs or captures");
    }
    if matches!(lam.body, Node::NewStruct(..)) {
        return bail("struct constructor");
    }
    let mut b = Builder {
        it,
        lam,
        blocks: Vec::new(),
        preds: Vec::new(),
        sealed: Vec::new(),
        incomplete: Vec::new(),
        defs: HashMap::new(),
        var: Vec::new(),
        undefs: HashMap::new(),
        cur: 0,
        line: lam.line,
        loops: Vec::new(),
        ncalls: 0,
        calls_user: false,
    };
    let entry = b.new_block();
    b.seal(entry);
    for i in 0..lam.nparams {
        let p = b.new_val(Some(lam.slot_names[i].clone()));
        b.blocks[0].params.push(p);
        b.write(i as u32, entry, p);
    }
    if let Some(v) = b.emit(&lam.body, true)? {
        b.terminate(Term::Ret(v));
    }
    b.finish()
}

#[derive(Clone, Copy)]
enum Step {
    Const(i64),
    Dyn(V),
}

/// What a counted loop binds each iteration.
enum Bind {
    /// The loop variable is the counter.
    Counter(u32),
    /// The loop variable is the counter-th element of the array.
    Elt(u32, V),
}

struct Builder<'a> {
    it: &'a Interp,
    lam: &'a Lambda,
    blocks: Vec<Block>,
    /// (predecessor, edge index in its terminator)
    preds: Vec<Vec<(B, usize)>>,
    sealed: Vec<bool>,
    /// Block parameters created for variables read before the block was sealed.
    incomplete: Vec<Vec<(u32, V)>>,
    /// Current value of (slot, block).
    defs: HashMap<(u32, B), V>,
    var: Vec<Option<Sym>>,
    /// One `undef` per slot (so messages can name the variable).
    undefs: HashMap<u32, V>,
    cur: B,
    line: u32,
    /// (continue target, break target)
    loops: Vec<(B, B)>,
    ncalls: u32,
    calls_user: bool,
}

impl<'a> Builder<'a> {
    // ------------------------------------------------------------------------- blocks and values

    fn new_val(&mut self, name: Option<Sym>) -> V {
        self.var.push(name);
        (self.var.len() - 1) as V
    }

    fn new_block(&mut self) -> B {
        self.blocks.push(Block::default());
        self.preds.push(Vec::new());
        self.sealed.push(false);
        self.incomplete.push(Vec::new());
        (self.blocks.len() - 1) as B
    }

    fn push(&mut self, op: Op) -> V {
        let dst = self.new_val(None);
        let line = self.line;
        self.blocks[self.cur as usize].insts.push(Inst { dst, op, line });
        dst
    }

    fn lit(&mut self, l: Lit) -> V {
        self.push(Op::Const(l))
    }

    fn nothing(&mut self) -> V {
        self.lit(Lit::Nothing)
    }

    /// A block nothing can reach (sealed without predecessors).
    fn is_dead(&self, b: B) -> bool {
        b != 0 && self.sealed[b as usize] && self.preds[b as usize].is_empty()
    }

    fn terminate(&mut self, t: Term) {
        let cur = self.cur;
        debug_assert!(self.blocks[cur as usize].term.is_none(), "block terminated twice");
        if self.is_dead(cur) {
            self.blocks[cur as usize].term = Some(Term::Unreachable);
            return;
        }
        for (i, e) in t.edges().iter().enumerate() {
            debug_assert!(!self.sealed[e.to as usize], "edge into a sealed block");
            self.preds[e.to as usize].push((cur, i));
        }
        self.blocks[cur as usize].term = Some(t);
    }

    fn jump(&mut self, to: B, args: Vec<V>) {
        self.terminate(Term::Jump(Edge { to, args }));
    }

    fn br(&mut self, c: V, a: B, aa: Vec<V>, b: B, ba: Vec<V>) {
        self.terminate(Term::Br(c, Edge { to: a, args: aa }, Edge { to: b, args: ba }));
    }

    fn edge_mut(&mut self, b: B, i: usize) -> &mut Edge {
        let t = self.blocks[b as usize].term.as_mut().expect("predecessor without terminator");
        t.edges_mut().into_iter().nth(i).expect("edge index")
    }

    // ------------------------------------------------------------------------- variables

    fn write(&mut self, slot: u32, b: B, v: V) {
        self.defs.insert((slot, b), v);
        if self.var[v as usize].is_none() {
            self.var[v as usize] = Some(self.lam.slot_names[slot as usize].clone());
        }
    }

    fn undef(&mut self, slot: u32) -> V {
        if let Some(v) = self.undefs.get(&slot) {
            return *v;
        }
        let v = self.new_val(Some(self.lam.slot_names[slot as usize].clone()));
        self.blocks[0].insts.insert(0, Inst { dst: v, op: Op::Undef, line: self.lam.line });
        self.undefs.insert(slot, v);
        v
    }

    fn read(&mut self, slot: u32, b: B) -> V {
        if let Some(v) = self.defs.get(&(slot, b)) {
            return *v;
        }
        let bi = b as usize;
        let v = if !self.sealed[bi] {
            let p = self.new_val(Some(self.lam.slot_names[slot as usize].clone()));
            self.blocks[bi].params.push(p);
            self.incomplete[bi].push((slot, p));
            p
        } else if self.preds[bi].len() == 1 {
            let p = self.preds[bi][0].0;
            self.read(slot, p)
        } else if self.preds[bi].is_empty() {
            self.undef(slot)
        } else {
            let p = self.new_val(Some(self.lam.slot_names[slot as usize].clone()));
            self.blocks[bi].params.push(p);
            // break cycles: the parameter is the variable's value in this block
            self.defs.insert((slot, b), p);
            self.add_operands(slot, b);
            p
        };
        self.defs.insert((slot, b), v);
        v
    }

    /// Pass the variable's value along every incoming edge (to the parameter just appended).
    fn add_operands(&mut self, slot: u32, b: B) {
        let preds = self.preds[b as usize].clone();
        for (p, i) in preds {
            let v = self.read(slot, p);
            self.edge_mut(p, i).args.push(v);
        }
    }

    fn seal(&mut self, b: B) {
        let inc = std::mem::take(&mut self.incomplete[b as usize]);
        for (slot, _) in inc {
            self.add_operands(slot, b);
        }
        self.sealed[b as usize] = true;
    }

    // ------------------------------------------------------------------------- expressions

    /// Emit `n` into the current block. `None`: control does not continue (the current block has
    /// been terminated); nothing more may be emitted into it.
    fn emit(&mut self, n: &Node, want: bool) -> IResult<Option<V>> {
        use Node::*;
        Ok(Some(match n {
            Const(v) => match v {
                Value::Int(i) => self.lit(Lit::Int(*i)),
                Value::Float(x) => self.lit(Lit::Float(*x)),
                Value::Bool(x) => self.lit(Lit::Bool(*x)),
                Value::Nothing => self.nothing(),
                _ => return bail("constant of unsupported type"),
            },
            Local(s) => self.read(*s, self.cur),
            SetLocal(s, v) => {
                if self.lam.inout && *s == 0 {
                    return bail("in-out function rebinds its first argument");
                }
                let Some(x) = self.emit(v, true)? else {
                    return Ok(None);
                };
                self.write(*s, self.cur, x);
                x
            }
            Global(g) => {
                let g = *g as usize;
                match (&self.it.globals[g], self.it.global_const[g]) {
                    (Value::Int(i), true) => self.lit(Lit::Int(*i)),
                    (Value::Float(x), true) => self.lit(Lit::Float(*x)),
                    (Value::Bool(x), true) => self.lit(Lit::Bool(*x)),
                    _ => return bail(format!("global `{}`", self.it.global_names[g])),
                }
            }
            Line(l) => {
                self.line = *l;
                self.nothing()
            }
            Block(ns) => {
                let mut r = None;
                for (i, x) in ns.iter().enumerate() {
                    match self.emit(x, want && i + 1 == ns.len())? {
                        Some(v) => r = Some(v),
                        None => return Ok(None),
                    }
                }
                match r {
                    Some(v) => v,
                    None => self.nothing(),
                }
            }
            If(c, a, b) => return self.emit_if(c, a, b, want),
            And(a, b) => return self.emit_andor(a, b, true),
            Or(a, b) => return self.emit_andor(a, b, false),
            Not(a) => {
                let Some(x) = self.emit(a, true)? else {
                    return Ok(None);
                };
                self.push(Op::Not(x))
            }
            While(c, body) => return self.emit_while(c, body),
            ForRange { slot, start, step, stop, body } => {
                let Some(a) = self.emit(start, true)? else {
                    return Ok(None);
                };
                let st = match step {
                    None => Step::Const(1),
                    Some(s) => match &**s {
                        Const(Value::Int(k)) if *k != 0 => Step::Const(*k),
                        s => match self.emit(s, true)? {
                            None => return Ok(None),
                            Some(v) => Step::Dyn(v),
                        },
                    },
                };
                let Some(b) = self.emit(stop, true)? else {
                    return Ok(None);
                };
                // T0 runs non-integer ranges generically
                let a = self.push(Op::TypeAssert(a, Type::Int64));
                let b = self.push(Op::TypeAssert(b, Type::Int64));
                return self.emit_counted(a, st, b, Bind::Counter(*slot), body);
            }
            ForIter { pat, iter, body } => {
                let Pattern::Slot(slot) = pat else {
                    return bail("destructuring loop");
                };
                if let Some(x) = eachindex_arg(self.it, iter) {
                    let Some(arr) = self.emit(x, true)? else {
                        return Ok(None);
                    };
                    let n = self.push(Op::Len(arr));
                    let one = self.lit(Lit::Int(1));
                    return self.emit_counted(one, Step::Const(1), n, Bind::Counter(*slot), body);
                }
                let Some(arr) = self.emit(iter, true)? else {
                    return Ok(None);
                };
                let n = self.push(Op::Len(arr));
                let one = self.lit(Lit::Int(1));
                return self.emit_counted(one, Step::Const(1), n, Bind::Elt(*slot, arr), body);
            }
            Return(v) => {
                let Some(x) = self.emit(v, true)? else {
                    return Ok(None);
                };
                self.terminate(Term::Ret(x));
                return Ok(None);
            }
            Break | Continue => {
                let Some(&(cont, exit)) = self.loops.last() else {
                    return bail("break/continue outside a loop");
                };
                self.jump(if matches!(n, Break) { exit } else { cont }, vec![]);
                return Ok(None);
            }
            Bin(op, _, a, b) => {
                let Some(x) = self.emit(a, true)? else {
                    return Ok(None);
                };
                let Some(y) = self.emit(b, true)? else {
                    return Ok(None);
                };
                self.push(Op::Bin(*op, x, y))
            }
            Neg(_, a) => {
                let Some(x) = self.emit(a, true)? else {
                    return Ok(None);
                };
                self.push(Op::Neg(x))
            }
            Call { f, args, kw, .. } => {
                if !kw.is_empty() || args.iter().any(|a| a.splat) {
                    return bail("keyword or splatted arguments");
                }
                let Some(fv) = callee_value(self.it, f) else {
                    return bail("call of a non-constant function");
                };
                let name: Sym = match &fv {
                    Value::Func(fid) => {
                        let func = &self.it.fns[*fid as usize];
                        if !func.methods.is_empty() {
                            self.calls_user = true;
                        }
                        func.name.clone()
                    }
                    Value::Type(t) => Rc::from(self.it.types.type_name(t)),
                    _ => unreachable!(),
                };
                let mut xs = Vec::with_capacity(args.len());
                for a in args {
                    let Some(x) = self.emit(&a.node, true)? else {
                        return Ok(None);
                    };
                    xs.push(x);
                }
                let site = self.ncalls;
                self.ncalls += 1;
                self.push(Op::Call { f: fv, name, args: xs, site })
            }
            Index(base, idx) => {
                let Some(a) = self.emit(base, true)? else {
                    return Ok(None);
                };
                let mut iv = Vec::with_capacity(idx.len());
                for x in idx {
                    let Some(i) = self.emit(x, true)? else {
                        return Ok(None);
                    };
                    iv.push(i);
                }
                self.push(Op::Index(a, iv))
            }
            SetIndex { target, idx, val, broadcast } => {
                let LValue::Local(s) = target else {
                    return bail("indexed assignment to a global");
                };
                if *broadcast {
                    return bail("broadcasting indexed assignment");
                }
                // T0's order: value, indices, then the target variable
                let Some(v) = self.emit(val, true)? else {
                    return Ok(None);
                };
                let mut iv = Vec::with_capacity(idx.len());
                for x in idx {
                    let Some(i) = self.emit(x, true)? else {
                        return Ok(None);
                    };
                    iv.push(i);
                }
                let a = self.read(*s, self.cur);
                let a2 = self.push(Op::SetIndex(a, iv, v));
                self.write(*s, self.cur, a2);
                v
            }
            TypeAssert(v, t) => {
                let Some(x) = self.emit(v, want)? else {
                    return Ok(None);
                };
                self.push(Op::TypeAssert(x, t.clone()))
            }
            other => return bail(format!("unsupported construct {}", node_name(other))),
        }))
    }

    fn emit_if(&mut self, c: &Node, a: &Node, b: &Node, want: bool) -> IResult<Option<V>> {
        let Some(cv) = self.emit(c, true)? else {
            return Ok(None);
        };
        let tb = self.new_block();
        let eb = self.new_block();
        let merge = self.new_block();
        let p = want.then(|| {
            let p = self.new_val(None);
            self.blocks[merge as usize].params.push(p);
            p
        });
        self.br(cv, tb, vec![], eb, vec![]);
        for (blk, node) in [(tb, a), (eb, b)] {
            self.seal(blk);
            self.cur = blk;
            if let Some(x) = self.emit(node, want)? {
                self.jump(merge, if want { vec![x] } else { vec![] });
            }
        }
        self.seal(merge);
        self.cur = merge;
        if self.preds[merge as usize].is_empty() {
            return Ok(None);
        }
        Ok(Some(match p {
            Some(p) => p,
            None => self.nothing(),
        }))
    }

    fn emit_andor(&mut self, a: &Node, b: &Node, is_and: bool) -> IResult<Option<V>> {
        let Some(av) = self.emit(a, true)? else {
            return Ok(None);
        };
        let rhs = self.new_block();
        let merge = self.new_block();
        let p = self.new_val(None);
        self.blocks[merge as usize].params.push(p);
        let short = self.lit(Lit::Bool(!is_and));
        if is_and {
            self.br(av, rhs, vec![], merge, vec![short]);
        } else {
            self.br(av, merge, vec![short], rhs, vec![]);
        }
        self.seal(rhs);
        self.cur = rhs;
        if let Some(bv) = self.emit(b, true)? {
            self.jump(merge, vec![bv]);
        }
        self.seal(merge);
        self.cur = merge;
        Ok(Some(p))
    }

    fn emit_while(&mut self, c: &Node, body: &Node) -> IResult<Option<V>> {
        let header = self.new_block();
        self.jump(header, vec![]);
        self.cur = header;
        let Some(cv) = self.emit(c, true)? else {
            self.seal(header);
            return Ok(None);
        };
        let bodyb = self.new_block();
        let exit = self.new_block();
        self.br(cv, bodyb, vec![], exit, vec![]);
        self.seal(bodyb);
        self.cur = bodyb;
        self.loops.push((header, exit));
        let r = self.emit(body, false)?;
        self.loops.pop();
        if r.is_some() {
            self.jump(header, vec![]);
        }
        self.seal(header);
        self.finish_loop(exit)
    }

    /// Counted loop `i = a, a+step, ...` while `i <= b` (`>=` for negative steps), as T0's
    /// `for_range`.
    fn emit_counted(&mut self, a: V, step: Step, b: V, bind: Bind, body: &Node) -> IResult<Option<V>> {
        // loop-invariant parts of the condition
        let dir = match step {
            Step::Const(_) => None,
            Step::Dyn(s) => {
                let s = self.push(Op::TypeAssert(s, Type::Int64));
                self.push(Op::Check(Check::StepNonzero, s));
                let zero = self.lit(Lit::Int(0));
                let pos = self.push(Op::Bin(BinOp::Gt, s, zero));
                let neg = self.push(Op::Bin(BinOp::Lt, s, zero));
                Some((s, pos, neg))
            }
        };
        let header = self.new_block();
        let i = self.new_val(None);
        self.blocks[header as usize].params.push(i);
        self.jump(header, vec![a]);
        self.cur = header;
        let go = match (step, dir) {
            (Step::Const(k), _) if k > 0 => self.push(Op::Bin(BinOp::Le, i, b)),
            (Step::Const(_), _) => self.push(Op::Bin(BinOp::Ge, i, b)),
            (Step::Dyn(_), Some((_, pos, neg))) => {
                let le = self.push(Op::Bin(BinOp::Le, i, b));
                let ge = self.push(Op::Bin(BinOp::Ge, i, b));
                let x = self.push(Op::And(pos, le));
                let y = self.push(Op::And(neg, ge));
                self.push(Op::Or(x, y))
            }
            (Step::Dyn(_), None) => unreachable!(),
        };
        let bodyb = self.new_block();
        let latch = self.new_block();
        let exit = self.new_block();
        self.br(go, bodyb, vec![], exit, vec![]);
        self.seal(bodyb);
        self.cur = bodyb;
        match bind {
            Bind::Counter(slot) => self.write(slot, bodyb, i),
            Bind::Elt(slot, arr) => {
                let x = self.push(Op::Elt(arr, i));
                self.write(slot, bodyb, x);
            }
        }
        self.loops.push((latch, exit));
        let r = self.emit(body, false)?;
        self.loops.pop();
        if r.is_some() {
            self.jump(latch, vec![]);
        }
        self.seal(latch);
        self.cur = latch;
        let sv = match (step, dir) {
            (Step::Const(k), _) => self.lit(Lit::Int(k)),
            (_, Some((s, _, _))) => s,
            _ => unreachable!(),
        };
        let next = self.push(Op::Bin(BinOp::Add, i, sv));
        self.jump(header, vec![next]);
        self.seal(header);
        self.finish_loop(exit)
    }

    fn finish_loop(&mut self, exit: B) -> IResult<Option<V>> {
        self.seal(exit);
        self.cur = exit;
        if self.preds[exit as usize].is_empty() {
            // e.g. `while true` without `break`: nothing after the loop runs
            return Ok(None);
        }
        Ok(Some(self.nothing()))
    }

    // ------------------------------------------------------------------------- finishing

    fn finish(self) -> IResult<Func> {
        let Builder { lam, mut blocks, var, ncalls, calls_user, undefs, .. } = self;
        let nvals = var.len();
        let rpo = reverse_postorder(&blocks);
        let reach = {
            let mut r = vec![false; blocks.len()];
            for &b in &rpo {
                r[b as usize] = true;
            }
            r
        };
        // drop dead blocks' edges so no pass sees them
        for (b, blk) in blocks.iter_mut().enumerate() {
            if !reach[b] {
                blk.term = Some(Term::Unreachable);
                blk.insts.clear();
                blk.params.clear();
            }
        }

        // remove trivial parameters: all incoming arguments are the parameter itself or one value
        let mut alias: Vec<V> = (0..nvals as V).collect();
        fn res(alias: &[V], mut v: V) -> V {
            while alias[v as usize] != v {
                v = alias[v as usize];
            }
            v
        }
        let mut removed = vec![false; nvals];
        let incoming = |blocks: &[Block], b: B| -> Vec<Vec<V>> {
            let mut out = Vec::new();
            for &p in &rpo {
                for e in blocks[p as usize].term.as_ref().map(|t| t.edges()).unwrap_or_default() {
                    if e.to == b {
                        out.push(e.args.clone());
                    }
                }
            }
            out
        };
        loop {
            let mut changed = false;
            for &b in &rpo[1..] {
                let inc = incoming(&blocks, b);
                for (pi, &p) in blocks[b as usize].params.iter().enumerate() {
                    if removed[p as usize] {
                        continue;
                    }
                    let mut same: Option<V> = None;
                    let mut trivial = true;
                    for args in &inc {
                        let a = res(&alias, args[pi]);
                        if a == p || Some(a) == same {
                            continue;
                        }
                        if same.is_some() {
                            trivial = false;
                            break;
                        }
                        same = Some(a);
                    }
                    if trivial {
                        // a parameter with no other input is never defined: keep it, as undef
                        if let Some(w) = same {
                            alias[p as usize] = w;
                            removed[p as usize] = true;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        // rewrite: drop removed parameters and their arguments, resolve aliases
        let keep: Vec<Vec<bool>> = blocks.iter().map(|blk| blk.params.iter().map(|p| !removed[*p as usize]).collect()).collect();
        for blk in blocks.iter_mut() {
            blk.params.retain(|p| !removed[*p as usize]);
            for inst in &mut blk.insts {
                inst.op.map_operands(&mut |v| res(&alias, v));
            }
            if let Some(t) = &mut blk.term {
                match t {
                    Term::Br(c, ..) => *c = res(&alias, *c),
                    Term::Ret(v) => *v = res(&alias, *v),
                    _ => {}
                }
                for e in t.edges_mut() {
                    let k = &keep[e.to as usize];
                    let mut i = 0;
                    e.args.retain(|_| {
                        i += 1;
                        k[i - 1]
                    });
                    for a in &mut e.args {
                        *a = res(&alias, *a);
                    }
                }
            }
        }

        let f =
            Func { name: lam.name.clone(), blocks, nvals: nvals as u32, nparams: lam.nparams, rpo, var, ncalls, mutated: vec![false; lam.nparams], calls_user, inout: lam.inout };
        check_defined(&f, &undefs)?;
        let mutated = check_inplace(&f)?;
        Ok(Func { mutated, ..f })
    }
}

fn reverse_postorder(blocks: &[Block]) -> Vec<B> {
    let mut seen = vec![false; blocks.len()];
    let mut post = Vec::new();
    // iterative DFS: (block, next edge index)
    let mut stack: Vec<(B, usize)> = vec![(0, 0)];
    seen[0] = true;
    while let Some(&mut (b, ref mut i)) = stack.last_mut() {
        let succs: Vec<B> = blocks[b as usize].term.as_ref().map(|t| t.edges().iter().map(|e| e.to).collect()).unwrap_or_default();
        if *i < succs.len() {
            let s = succs[*i];
            *i += 1;
            if !seen[s as usize] {
                seen[s as usize] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    post
}

/// No instruction or terminator may use a value that is undefined on some path.
fn check_defined(f: &Func, undefs: &HashMap<u32, V>) -> IResult<()> {
    let mut maybe = vec![false; f.nvals as usize];
    for v in undefs.values() {
        maybe[*v as usize] = true;
    }
    loop {
        let mut changed = false;
        for &b in &f.rpo {
            for e in f.term(b).edges() {
                let params = &f.blocks[e.to as usize].params;
                for (p, a) in params.iter().zip(&e.args) {
                    if maybe[*a as usize] && !maybe[*p as usize] {
                        maybe[*p as usize] = true;
                        changed = true;
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }
    let used = |v: V| -> IResult<()> {
        if maybe[v as usize] {
            let name = f.var[v as usize].as_deref().unwrap_or("?");
            return bail(format!("`{name}` may be used before it is assigned"));
        }
        Ok(())
    };
    for &b in &f.rpo {
        for inst in &f.blocks[b as usize].insts {
            for v in inst.op.operands() {
                used(v)?;
            }
        }
        if let Some(v) = f.term(b).uses() {
            used(v)?;
        }
    }
    Ok(())
}

/// Bitset over values.
#[derive(Clone, PartialEq)]
struct Set(Vec<u64>);

impl Set {
    fn new(n: u32) -> Set {
        Set(vec![0; (n as usize).div_ceil(64)])
    }
    fn add(&mut self, v: V) {
        self.0[v as usize / 64] |= 1 << (v % 64);
    }
    fn del(&mut self, v: V) {
        self.0[v as usize / 64] &= !(1 << (v % 64));
    }
    fn union(&mut self, o: &Set) {
        for (a, b) in self.0.iter_mut().zip(&o.0) {
            *a |= b;
        }
    }
    fn iter(&self) -> impl Iterator<Item = V> + '_ {
        self.0.iter().enumerate().flat_map(|(w, bits)| (0..64).filter(move |i| bits & (1 << i) != 0).map(move |i| (w * 64 + i) as V))
    }
}

/// Live values at the end of each block (including arguments passed along its edges).
fn live_out(f: &Func) -> Vec<Set> {
    let n = f.blocks.len();
    let mut live_in = vec![Set::new(f.nvals); n];
    let mut out = vec![Set::new(f.nvals); n];
    loop {
        let mut changed = false;
        for &b in f.rpo.iter().rev() {
            let mut lo = Set::new(f.nvals);
            for e in f.term(b).edges() {
                lo.union(&live_in[e.to as usize]);
                for a in &e.args {
                    lo.add(*a);
                }
            }
            let mut live = lo.clone();
            if let Some(v) = f.term(b).uses() {
                live.add(v);
            }
            let blk = &f.blocks[b as usize];
            for inst in blk.insts.iter().rev() {
                live.del(inst.dst);
                for v in inst.op.operands() {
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
            out[b as usize] = lo;
        }
        if !changed {
            return out;
        }
    }
}

/// Check that every `setindex` can update its buffer in place, and return the parameters whose
/// buffer is updated (the caller makes those unique before the call).
fn check_inplace(f: &Func) -> IResult<Vec<bool>> {
    // buffer classes
    let mut uf: Vec<V> = (0..f.nvals).collect();
    fn find(uf: &mut [V], mut v: V) -> V {
        while uf[v as usize] != v {
            uf[v as usize] = uf[uf[v as usize] as usize];
            v = uf[v as usize];
        }
        v
    }
    fn union(uf: &mut [V], a: V, b: V) {
        let (a, b) = (find(uf, a), find(uf, b));
        uf[a as usize] = b;
    }
    let mut any = false;
    for &b in &f.rpo {
        for inst in &f.blocks[b as usize].insts {
            match &inst.op {
                Op::SetIndex(a, ..) | Op::TypeAssert(a, _) => {
                    any |= matches!(inst.op, Op::SetIndex(..));
                    union(&mut uf, *a, inst.dst);
                }
                _ => {}
            }
        }
        for e in f.term(b).edges() {
            for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                union(&mut uf, *p, *a);
            }
        }
    }
    let mut mutated = vec![false; f.nparams];
    if !any {
        return Ok(mutated);
    }
    let out = live_out(f);
    let mut updated = Set::new(f.nvals);
    for &b in &f.rpo {
        let blk = &f.blocks[b as usize];
        let mut live = out[b as usize].clone();
        if let Some(v) = f.term(b).uses() {
            live.add(v);
        }
        for inst in blk.insts.iter().rev() {
            live.del(inst.dst);
            if let Op::SetIndex(a, ..) = inst.op {
                let class = find(&mut uf, a);
                updated.add(class);
                for v in live.iter().collect::<Vec<_>>() {
                    if find(&mut uf, v) == class {
                        let name = f.var[v as usize].as_deref().or(f.var[a as usize].as_deref()).unwrap_or("?");
                        return bail(format!("array `{name}` is used after an in-place update (needs a copy)"));
                    }
                }
            }
            for v in inst.op.operands() {
                live.add(v);
            }
        }
    }
    for (i, &p) in f.blocks[0].params.iter().enumerate() {
        let c = find(&mut uf, p);
        mutated[i] = updated.iter().any(|u| u == c);
    }
    Ok(mutated)
}
