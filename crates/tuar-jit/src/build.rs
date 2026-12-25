//! Lowered `Node` tree → SSA (`ir.rs`).
//!
//! Variables (slots) become SSA values with the on-the-fly construction of Braun et al., "Simple
//! and Efficient Construction of Static Single Assignment Form" (CC 2013): block parameters are
//! created on demand when a variable is read, loop headers stay unsealed until their back edges
//! are known. Trivial block parameters are removed afterwards.
//!
//! The IR is built once per method and does not depend on argument types, so the checks and
//! analyses that need no types run here:
//! - definite assignment: no instruction may use a variable that is unassigned on some path
//!   (T0 would raise `UndefVarError`; compiled code does not track definedness);
//! - updated parameters: values connected by in-place updates, in-out calls and block arguments
//!   share one buffer ("class"). A parameter whose class is updated is owned by the callee;
//! - bounds checks: `a[i]` in `for i in eachindex(a)` (or `1:length(a)`) needs none.
use crate::infer::{Bail, IResult, bail, callee_value, eachindex_arg, node_name};
use crate::ir::*;
use tuar_vm::interp::Interp;
use tuar_vm::tier::Kind;
use tuar_vm::lower::{Arg, BinOp, LValue, Lambda, Node, Pattern};
use tuar_vm::value::{Sym, Type, Value};
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

pub fn build(it: &Interp, lam: &Lambda) -> IResult<Func> {
    build_with(it, lam, false)
}

/// A function with a vararg parameter, called with `nvar` arguments in it: those arguments are
/// parameters of their own, made a tuple on entry. (A tuple's words are its elements' words, so
/// callers pass the arguments as they are.)
pub fn build_varargs(it: &Interp, lam: &Lambda, nvar: usize) -> IResult<Func> {
    build_passing(it, lam, false, false, &[], &[], lam, Some(nvar))
}

/// `build_varargs` for a function called by derivative code.
pub fn build_varargs_ad(it: &Interp, lam: &Lambda, nvar: usize) -> IResult<Func> {
    build_passing(it, lam, false, true, &[], &[], lam, Some(nvar))
}

/// A closure's captured values are parameters after its own. `data`: build for derivative code
/// (`ad`), which takes the non-constant globals the function reads as data arguments after those
/// (`Func::globals`). Otherwise functions reading such globals are not compiled.
pub fn build_with(it: &Interp, lam: &Lambda, data: bool) -> IResult<Func> {
    build_for(it, lam, data, data, &[])
}

/// Built-ins that derivative code replaces by a Tuar definition (stdlib/autodiff.tuar) when it is
/// built, by name: their arguments may have types compiled code cannot pass to the built-in.
const AD_BUILD: &[(&str, &str)] = &[
    ("vcat", "_ad_vcat"),
    ("hcat", "_ad_hcat"),
    (":", "_ad_colon"),
    ("reverse", "_ad_reverse"),
    ("sort", "_ad_sort"),
    ("repeat", "_ad_repeat"),
    ("reshape", "_ad_reshape"),
    ("map", "_ad_map"),
    ("reduce", "_ad_reduce"),
    ("foldl", "_ad_reduce"),
];

/// `ad`: for derivative code, which may use the definitions of stdlib/autodiff.tuar.
///
/// `kinds`: the parameters' kinds, or none. In-out calls of a parameter (`f!(du, u)`) need the
/// function: which variables the call changes depends on it. Without `kinds` they are refused.
pub fn build_for(it: &Interp, lam: &Lambda, data: bool, ad: bool, kinds: &[Kind]) -> IResult<Func> {
    match &lam.with {
        Some((f, names)) => build_passing(it, f, data, ad, names, kinds, lam, None),
        None => build_passing(it, lam, data, ad, &[], kinds, lam, None),
    }
}

/// Could knowing the parameters' `kinds` make a function compile that `build` refused?
pub fn passes_functions(kinds: &[Kind]) -> bool {
    kinds.iter().any(|k| matches!(k, Kind::Func(_) | Kind::Closure(_)))
}

/// `passed`: keyword arguments that are given, as parameters after the captured values. `outer`:
/// the function `lam`'s body is compiled as (`Lambda::with`), which says what is in-out.
fn build_passing(it: &Interp, lam: &Lambda, data: bool, ad: bool, passed: &[Sym], kinds: &[Kind], outer: &Lambda, nvar: Option<usize>) -> IResult<Func> {
    if lam.vararg && (nvar.is_none() || lam.nparams == 0) {
        return bail("varargs");
    }
    // (an in-out `!` function with varargs: only if the varargs are not in-out, so the in-out
    // parameters are arguments at the same positions)
    if lam.vararg && lam.inout && (lam.nparams > 64 || it.inout_mask_of_lambda(lam) >> (lam.nparams - 1) != 0) {
        return bail("in-out varargs");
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
        nslots: lam.nslots.max(lam.nparams) as u32,
        cur: 0,
        line: lam.line,
        loops: Vec::new(),
        ncalls: 0,
        calls_user: false,
        counter: None,
        in_bounds: Vec::new(),
        unchecked: HashSet::new(),
        decided: HashMap::new(),
        unrolled: Vec::new(),
        asserts: Vec::new(),
        globals: data.then(Vec::new),
        prelude: Vec::new(),
        const_arrays: HashMap::new(),
        ad,
        multi: Vec::new(),
        kinds,
        callees: Vec::new(),
        first_out: outer.inout,
        inout: it.inout_mask_of_lambda(outer) & if lam.nparams >= 64 { u64::MAX } else { (1u64 << lam.nparams) - 1 },
    };
    let entry = b.new_block();
    b.seal(entry);
    for i in 0..lam.nparams {
        if lam.vararg && i + 1 == lam.nparams {
            let mut ps = Vec::new();
            for _ in 0..nvar.unwrap_or(0) {
                let p = b.new_val(None);
                b.blocks[0].params.push(p);
                ps.push(p);
            }
            let t = b.push(Op::MkTuple(ps));
            b.write(i as u32, entry, t);
            continue;
        }
        let p = b.new_val(Some(lam.slot_names[i].clone()));
        b.blocks[0].params.push(p);
        b.write(i as u32, entry, p);
    }
    for &s in &lam.capture_slots {
        let p = b.new_val(Some(b.slot_name(s)));
        b.blocks[0].params.push(p);
        b.write(s, entry, p);
    }
    // keyword parameters: compiled code is entered without keyword arguments (T0 runs calls
    // that pass some), so each takes its default, in order, as T0's `invoke`
    for name in passed {
        let Some(kp) = lam.kwparams.iter().find(|p| p.name == *name) else { return bail(format!("keyword argument `{name}`")) };
        let p = b.new_val(Some(name.clone()));
        b.blocks[0].params.push(p);
        b.write(kp.slot, entry, p);
    }
    for kp in lam.kwparams.iter().filter(|p| !passed.contains(&p.name)) {
        let Some(d) = &kp.default else { return bail(format!("keyword argument `{}` without a default", kp.name)) };
        let Some(v) = b.emit(d, true)? else { return bail("keyword default does not return") };
        b.write(kp.slot, b.cur, v);
    }
    if let Some(v) = b.emit(&lam.body, true)? {
        b.ret(v);
    }
    b.finish()
}

#[derive(Clone, Copy)]
enum Step {
    Const(i64),
    Dyn(V),
}

/// What a counted loop binds each iteration.
#[derive(Clone, Copy)]
enum Bind {
    /// The loop variable is the counter.
    Counter(u32),
    /// The loop variable is `start + counter - 1`.
    Offset(u32, V),
    /// The loop variable is the counter-th element of the array.
    Elt(u32, V),
    /// The counter-th column (or row) of a matrix: (variable, matrix, all indices along it, is it a column).
    Slice(u32, V, V, bool),
    /// Several variables, `for (i, x) in enumerate(xs)`: an entry of `Builder::multi`.
    Multi(u32),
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
    /// Slots, including hidden ones the builder adds (comprehension results).
    nslots: u32,
    cur: B,
    line: u32,
    /// (continue target, break target)
    loops: Vec<(B, B)>,
    ncalls: u32,
    calls_user: bool,
    /// Counter of the innermost counted loop being emitted.
    counter: Option<V>,
    /// (loop counter, length): counters running over `1:length` of an array.
    in_bounds: Vec<(V, V)>,
    /// `Index`/`SetIndex` nodes whose indices the guard of the loop being emitted proved in
    /// bounds (by address: the nodes of the loop body).
    unchecked: HashSet<*const Node>,
    /// Comparisons of the loop variable whose result is known in the code being emitted
    /// (`emit_split_loop`), by address.
    decided: HashMap<*const Node, bool>,
    unrolled: Vec<Unrolled>,
    asserts: Vec<(V, Type)>,
    /// Building for derivative code: non-constant globals read, each an entry parameter.
    globals: Option<Vec<(u32, V)>>,
    /// Constant arrays, defined at the start of the entry block (one value per global, so bounds
    /// checks of its indices can be removed).
    prelude: Vec<Inst>,
    const_arrays: HashMap<u32, V>,
    ad: bool,
    multi: Vec<Vec<Bind>>,
    /// The in-out parameters (`Interp::inout_mask` of the function this is a method of).
    inout: u64,
    /// Is the first parameter in-out?
    first_out: bool,
    /// The parameters' kinds, if this is built for particular ones (`build_for`).
    kinds: &'a [Kind],
    /// (value called in-out, the parameter it must be)
    callees: Vec<(V, V)>,
}

impl<'a> Builder<'a> {
    // ------------------------------------------------------------------------- blocks and values

    fn new_val(&mut self, name: Option<Sym>) -> V {
        self.var.push(name);
        (self.var.len() - 1) as V
    }

    fn slot_name(&self, slot: u32) -> Sym {
        match self.lam.slot_names.get(slot as usize) {
            Some(s) => s.clone(),
            None => Rc::from("#comprehension"),
        }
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
        let mut inst = Inst::new(dst, op, self.line);
        if self.first_out {
            inst.x0 = Some(self.read(0, self.cur));
        }
        self.blocks[self.cur as usize].insts.push(inst);
        dst
    }

    /// Is `v` defined in the current block by an instruction satisfying `pred`?
    fn is_op(&self, v: V, pred: impl Fn(&Op) -> bool) -> bool {
        self.blocks[self.cur as usize].insts.iter().rev().find(|i| i.dst == v).is_some_and(|i| pred(&i.op))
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

    fn ret(&mut self, v: V) {
        // in-out parameters: the final value (the value passed in, for one that is reassigned)
        let mut x = Vec::new();
        for k in 0..self.lam.nparams.min(64) {
            if self.inout >> k & 1 != 0 {
                x.push(if k > 0 && self.lam.inout_rebound >> k & 1 != 0 { self.blocks[0].params[k] } else { self.read(k as u32, self.cur) });
            }
        }
        self.terminate(Term::Ret(v, x));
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
            self.var[v as usize] = Some(self.slot_name(slot));
        }
    }

    fn undef(&mut self, slot: u32) -> V {
        if let Some(v) = self.undefs.get(&slot) {
            return *v;
        }
        let v = self.new_val(Some(self.slot_name(slot)));
        self.blocks[0].insts.insert(0, Inst::new(v, Op::Undef, self.lam.line));
        self.undefs.insert(slot, v);
        v
    }

    fn read(&mut self, slot: u32, b: B) -> V {
        if let Some(v) = self.defs.get(&(slot, b)) {
            return *v;
        }
        let bi = b as usize;
        let v = if !self.sealed[bi] {
            let p = self.new_val(Some(self.slot_name(slot)));
            self.blocks[bi].params.push(p);
            self.incomplete[bi].push((slot, p));
            p
        } else if self.preds[bi].len() == 1 {
            let p = self.preds[bi][0].0;
            self.read(slot, p)
        } else if self.preds[bi].is_empty() {
            self.undef(slot)
        } else {
            let p = self.new_val(Some(self.slot_name(slot)));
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

    fn emit_all(&mut self, ns: &[&Node]) -> IResult<Option<Vec<V>>> {
        let mut out = Vec::with_capacity(ns.len());
        for n in ns {
            let Some(x) = self.emit(n, true)? else { return Ok(None) };
            out.push(x);
        }
        Ok(Some(out))
    }

    fn emit_args(&mut self, args: &[Arg]) -> IResult<Option<Vec<V>>> {
        if args.iter().any(|a| a.splat) {
            return bail("splatted arguments");
        }
        self.emit_args_all(args)
    }

    /// `g(a, t...)` (`g`: `nothing` for the tuple of the arguments): written out by `ad::ad_ops`, once
    /// it is known what `t` is. The name says which arguments are splatted.
    fn emit_splat(&mut self, g: V, args: &[Arg]) -> IResult<Option<V>> {
        let Some(mut xs) = self.emit_args_all(args)? else { return Ok(None) };
        let name: String = args.iter().map(|a| if a.splat { '1' } else { '0' }).collect();
        let Some(fid) = self.it.builtin_id("#splat") else { return bail("splatted arguments") };
        xs.insert(0, g);
        let site = self.ncalls;
        self.ncalls += 1;
        self.calls_user = true;
        Ok(Some(self.push(Op::Call { f: Value::Func(fid), name: Rc::from(format!("#splat{name}")), args: xs, site, inout: false })))
    }

    fn emit_args_all(&mut self, args: &[Arg]) -> IResult<Option<Vec<V>>> {
        self.emit_all(&args.iter().map(|a| &a.node).collect::<Vec<_>>())
    }

    /// Emit `n` into the current block. `None`: control does not continue (the current block has
    /// been terminated); nothing more may be emitted into it.
    fn emit(&mut self, n: &Node, want: bool) -> IResult<Option<V>> {
        use Node::*;
        Ok(Some(match n {
            Const(v) => match self.constant(v) {
                Some(x) => x,
                None => return bail("constant of unsupported type"),
            },
            Local(s) => self.read(*s, self.cur),
            SetLocal(s, v) => {
                let Some(x) = self.emit(v, true)? else { return Ok(None) };
                self.write(*s, self.cur, x);
                x
            }
            Global(_) if self.ad && self.is_identity(n) => {
                let Some(Value::Struct(s)) = self.it.global_value("_ad_I") else { return bail("derivative code needs the global `_ad_I`") };
                let one = self.lit(Lit::Float(1.0));
                self.push(Op::NewStruct(s.def, vec![one]))
            }
            Global(g) => {
                let g = *g as usize;
                match (&self.it.globals[g], self.it.global_const[g]) {
                    (Value::Int(i), true) => self.lit(Lit::Int(*i)),
                    (Value::Float(x), true) => self.lit(Lit::Float(*x)),
                    (Value::Bool(x), true) => self.lit(Lit::Bool(*x)),
                    (Value::Nothing, _) if &*self.it.global_names[g] == "nothing" => self.nothing(),
                    // function bindings are constants for compiled code (rebinding one recompiles)
                    (Value::Func(fid), _) => self.lit(Lit::Func(*fid)),
                    // a type passed as a value (`floor(Int, x)`); type bindings are constants
                    (v @ Value::Type(_), _) => self.lit(Lit::Const(tuar_vm::tier::const_id(v))),
                    // (derivative code takes a struct or named tuple field by field, `tuar_vm::tier::AdArgs`)
                    (v, _) if self.globals.is_some() && (tuar_vm::tier::ad_kind(v).is_some() || matches!(v, Value::Range(_)) || matches!(v, Value::Arr(a) if a.dims.len() == 2 && matches!(a.data, tuar_vm::value::ArrData::I64(_) | tuar_vm::value::ArrData::Bool(_))) || matches!(v, Value::Struct(_) | Value::MStruct(_) | Value::Cell(_) | Value::NamedTuple(_)) || matches!(v, Value::Closure(_) | Value::Arr(_)) && tuar_vm::tier::Kind::of(v).is_some() || tuar_vm::tier::is_ragged(v) || tuar_vm::tier::is_tuples(v)) => {
                        let gs = self.globals.as_ref().unwrap();
                        match gs.iter().find(|(x, _)| *x == g as u32) {
                            Some((_, p)) => *p,
                            None => {
                                let p = self.new_val(Some(self.it.global_names[g].clone()));
                                self.blocks[0].params.push(p);
                                self.globals.as_mut().unwrap().push((g as u32, p));
                                p
                            }
                        }
                    }
                    (v @ Value::Arr(a), true) if tuar_vm::tier::Kind::of(v).is_some() && self.it.embed_global(g as u32) => match self.const_arrays.get(&(g as u32)) {
                        Some(x) => *x,
                        None => {
                            let x = self.new_val(Some(self.it.global_names[g].clone()));
                            self.prelude.push(Inst::new(x, Op::Const(Lit::Arr(tuar_vm::tier::const_array_id(a))), self.lam.line));
                            self.const_arrays.insert(g as u32, x);
                            x
                        }
                    },
                    // (a function defined in a block at top level is a variable: defining it again
                    // drops the code that holds it)
                    (Value::Str(_) | Value::Char(_) | Value::Sym(_) | Value::Struct(_) | Value::Tuple(_) | Value::Closure(_), c) if c || self.embed_closure(g as u32) => {
                        let v = self.it.globals[g].clone();
                        match self.constant(&v) {
                            Some(x) => x,
                            None => return bail(format!("global `{}`", self.it.global_names[g])),
                        }
                    }
                    _ => return bail(format!("global `{}`", self.it.global_names[g])),
                }
            }
            // (liveness, not slots, decides when compiled code drops a temporary)
            Release(_, x) => return self.emit(x, want),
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
            If(c, a, b) => {
                return match decided(c, &self.decided) {
                    Some(true) => self.emit(a, want),
                    Some(false) => self.emit(b, want),
                    None => self.emit_if(c, a, b, want),
                }
            }
            And(a, b) if decided(a, &self.decided) == Some(true) => return self.emit(b, want),
            Or(a, b) if decided(a, &self.decided) == Some(false) => return self.emit(b, want),
            And(a, _) | Or(a, _) if decided(a, &self.decided).is_some() => self.lit(Lit::Bool(matches!(n, Or(..)))),
            And(a, b) => return self.emit_andor(a, b, true, want),
            Or(a, b) => return self.emit_andor(a, b, false, want),
            Not(a) => {
                let Some(x) = self.emit(a, true)? else { return Ok(None) };
                self.push(Op::Not(x))
            }
            While(c, body) => return self.emit_while(c, body),
            ForRange { slot, start, step: None, stop, body } if matches!(**start, Const(Value::Int(1))) && length_arg(self.it, stop).is_some() => {
                let arr = length_arg(self.it, stop).unwrap();
                let Some(arr) = self.emit(arr, true)? else { return Ok(None) };
                let n = self.push(Op::Len(arr));
                let one = self.lit(Lit::Int(1));
                return self.emit_counted(one, Step::Const(1), n, Bind::Counter(*slot), Some(body), &mut |s| s.emit(body, false));
            }
            ForRange { slot, start, step, stop, body } => {
                let Some(a) = self.emit(start, true)? else { return Ok(None) };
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
                let Some(b) = self.emit(stop, true)? else { return Ok(None) };
                // T0 runs non-integer ranges generically
                let a = self.push(Op::TypeAssert(a, Type::Int64));
                let b = self.push(Op::TypeAssert(b, Type::Int64));
                return self.emit_counted(a, st, b, Bind::Counter(*slot), Some(body), &mut |s| s.emit(body, false));
            }
            ForIter { pat: pat @ Pattern::Tuple(_), iter, body } if matches!(&**iter, Tuple(xs) if xs.len() <= 8 && xs.iter().all(|a| !a.splat)) => {
                let Tuple(xs) = &**iter else { unreachable!() };
                return self.emit_each(pat, xs, body);
            }
            ForIter { pat, iter, body } => {
                let Some((n, bind)) = self.iterate(pat, iter)? else { return Ok(None) };
                let one = self.lit(Lit::Int(1));
                return self.emit_counted(one, Step::Const(1), n, bind, Some(body), &mut |s| s.emit(body, false));
            }
            Comprehension { specs, filter, body, flatten } => {
                return match (&specs[..], filter, flatten) {
                    ([(pat, iter)], None, false) => self.emit_map(pat, iter, body, true),
                    ([(pat, iter)], Some(keep), false) if self.ad => self.emit_filtered(pat, iter, keep, body),
                    ([rows, cols], None, false) if self.ad => self.emit_grid(rows, cols, body),
                    _ => bail("comprehension with a filter or several iterators"),
                };
            }
            Return(v) => {
                let Some(x) = self.emit(v, true)? else { return Ok(None) };
                self.ret(x);
                return Ok(None);
            }
            Break | Continue => {
                let Some(&(cont, exit)) = self.loops.last() else { return bail("break/continue outside a loop") };
                self.jump(if matches!(n, Break) { exit } else { cont }, vec![]);
                return Ok(None);
            }
            Bin(..) if self.decided.contains_key(&(n as *const Node)) => {
                let known = self.decided[&(n as *const Node)];
                self.lit(Lit::Bool(known))
            }
            Bin(op, _, a, b) => {
                let Some(x) = self.emit(a, true)? else { return Ok(None) };
                let Some(y) = self.emit(b, true)? else { return Ok(None) };
                self.push(Op::Bin(*op, x, y))
            }
            Neg(_, a) => {
                let Some(x) = self.emit(a, true)? else { return Ok(None) };
                self.push(Op::Neg(x))
            }
            // derivative code only knows errors with constant text
            Call { f, args, kw, .. } if self.ad && kw.is_empty() && self.raises(f, args).is_some() => {
                let text = self.raises(f, args).unwrap();
                let Some(error) = self.it.builtin_id("error") else { return bail("error") };
                let text = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::str(&text))));
                self.call(Value::Func(error), vec![text], false)?
            }
            Call { f, args, kw, .. } => {
                if let (Some(Value::Func(fid)), true) = (callee_value(self.it, f), args.is_empty()) {
                    if &*self.it.fns[fid as usize].name == "#kwtuple" {
                        return self.emit_kwtuple(kw);
                    }
                }
                if !kw.is_empty() {
                    // `truncated(d; lower = a, upper = b)`
                    if let (true, Some(g @ Value::Func(fid)), [_]) = (self.ad, callee_value(self.it, f), &args[..]) {
                        let named = |n: &str| kw.iter().find(|k| &*k.0 == n).map(|k| &k.1);
                        if &*self.it.fns[fid as usize].name == "truncated" && kw.iter().all(|k| matches!(&*k.0, "lower" | "upper")) {
                            let Some(mut xs) = self.emit_args(args)? else { return Ok(None) };
                            for n in ["lower", "upper"] {
                                xs.push(match named(n) {
                                    Some(x) => match self.emit(x, true)? {
                                        Some(v) => v,
                                        None => return Ok(None),
                                    },
                                    None => self.nothing(),
                                });
                            }
                            if named("upper").is_none() {
                                xs.pop();
                            }
                            return Ok(Some(self.call(g, xs, false)?));
                        }
                    }
                    // `reduce(f, x; init)`
                    if let (true, Some(Value::Func(fid)), [(k, init)], 2, true) = (self.ad, callee_value(self.it, f), &kw[..], args.len(), args.iter().all(|a| !a.splat)) {
                        let func = &self.it.fns[fid as usize];
                        if &**k == "init" && matches!(&*func.name, "reduce" | "foldl") && func.builtin.is_some() && plain(self.it, func) {
                            let Some(mut xs) = self.emit_args(args)? else { return Ok(None) };
                            let Some(v) = self.emit(init, true)? else { return Ok(None) };
                            xs.push(v);
                            let g = self.global_fn("_ad_reduce_init")?;
                            return Ok(Some(self.call(g, xs, false)?));
                        }
                    }
                    // a function with one method for this number of arguments
                    if let (true, Some(Value::Func(fid)), true) = (self.ad, callee_value(self.it, f), args.iter().all(|a| !a.splat)) {
                        let names: Vec<Sym> = kw.iter().map(|k| k.0.clone()).collect();
                        let mut fits = self.it.fns[fid as usize].methods.iter().filter(|m| m.lambda.nparams == args.len() && !m.lambda.kwparams.is_empty());
                        if let (Some(m), None) = (fits.next(), fits.next()) {
                            if let Some(lam) = Lambda::with_keywords(&m.lambda, &names) {
                                let Some(mut xs) = self.emit_args(args)? else { return Ok(None) };
                                for (_, x) in kw {
                                    let Some(v) = self.emit(x, true)? else { return Ok(None) };
                                    xs.push(v);
                                }
                                let g = Value::Closure(Rc::new(tuar_vm::value::Closure::new(Rc::new(lam), Vec::new())));
                                return Ok(Some(self.call(g, xs, false)?));
                            }
                        }
                    }
                    return bail("keyword arguments");
                }
                // `Matrix(I, m, n)` and `I(n)`
                if self.ad && self.is_identity(f) && args.len() == 1 && !args[0].splat {
                    let Some(xs) = self.emit_args(args)? else { return Ok(None) };
                    let eye = self.global_fn("_ad_eye")?;
                    return Ok(Some(self.call(eye, xs, false)?));
                }
                if self.ad && args.len() == 3 && self.is_identity(&args[0].node) && args.iter().all(|a| !a.splat) && matches!(callee_value(self.it, f), Some(Value::Type(_))) {
                    let Some(xs) = self.emit_args(&args[1..])? else { return Ok(None) };
                    let eye = self.global_fn("_ad_eye")?;
                    return Ok(Some(self.call(eye, xs, false)?));
                }
                if let Some(r) = self.emit_undef_array(f, args)? {
                    return Ok(r);
                }
                let fv = match callee_value(self.it, f) {
                    Some(fv) => self.ad_def(&fv, args)?.or(Some(fv)),
                    None => None,
                };
                if self.ad && args.iter().any(|a| a.splat) {
                    let g = match &fv {
                        Some(Value::Func(fid)) => self.lit(Lit::Func(*fid)),
                        Some(v) => match self.constant(v) {
                            Some(g) => g,
                            None => return bail("splatted arguments"),
                        },
                        None => match self.emit(f, true)? {
                            Some(g) => g,
                            None => return Ok(None),
                        },
                    };
                    return self.emit_splat(g, args);
                }
                let Some(fv) = fv else {
                    // a parameter, a closure, ...: what it calls follows from its kind
                    let Some(g) = self.emit(f, true)? else { return Ok(None) };
                    let Some(xs) = self.emit_args(args)? else { return Ok(None) };
                    self.calls_user = true;
                    let site = self.ncalls;
                    self.ncalls += 1;
                    return Ok(Some(self.push(Op::CallVal { f: g, args: xs, site, inout: false })));
                };
                // `@SVector [x, y, ...]`
                if let (Value::Func(fid), [Arg { node: Vect(xs), splat: false }]) = (&fv, &args[..]) {
                    if &*self.it.fns[*fid as usize].name == "#static" && !xs.is_empty() && xs.iter().all(|x| !x.splat) {
                        let Some(vs) = self.emit_args(xs)? else { return Ok(None) };
                        return Ok(Some(self.call(Value::Type(Rc::new(Type::SArr(Some(1), None, None))), vs, false)?));
                    }
                }
                if let Some(r) = self.emit_constructor(&fv, args)? {
                    return Ok(r);
                }
                if let Some(r) = self.emit_mapreduce(&fv, args)? {
                    return Ok(r);
                }
                let Some(xs) = self.emit_args(args)? else { return Ok(None) };
                // `min(a, b, c)`: two at a time
                if let (Value::Func(fid), true) = (&fv, xs.len() > 2) {
                    let func = &self.it.fns[*fid as usize];
                    if plain(self.it, func) && matches!(&*func.name, "min" | "max") {
                        let mut xs = xs.into_iter();
                        let mut v = xs.next().expect("arguments");
                        for x in xs {
                            v = self.call(fv.clone(), vec![v, x], false)?;
                        }
                        return Ok(Some(v));
                    }
                }
                self.call(fv, xs, false)?
            }
            CallInout { f, args, kw, places, after } => {
                if !kw.is_empty() {
                    return bail("keyword arguments");
                }
                if args.iter().any(|a| a.splat) {
                    return bail("splatted arguments");
                }
                // (`g`: the closure called, for its captured values)
                let (fv, g) = match callee_value(self.it, f) {
                    Some(fv) => (fv, None),
                    None => match self.passed_function(f) {
                        Some((fv, g)) => (fv, Some(g)),
                        None if self.ad => return bail(format!("call of a non-constant function{}", self.callee_desc(f))),
                        None => {
                            // a closure in a variable (`p! = s.f; p!(x, ...)`): its in-out set is known once
                            // its kind is (`comptime::specialise`), so every variable argument gets a final
                            if !after.is_empty() {
                                return bail("in-out call of a non-constant function on a field or element");
                            }
                            let mut slots: Vec<Option<u32>> = vec![None; args.len()];
                            for p in places.iter().filter(|p| p.pos < 64) {
                                let LValue::Local(s) = p.lv else { return bail("in-out call on a global") };
                                if slots.contains(&Some(s)) {
                                    return bail("a variable passed to two in-out arguments");
                                }
                                slots[p.pos as usize] = Some(s);
                            }
                            let Some(g) = self.emit(f, true)? else { return Ok(None) };
                            let mut xs: Vec<V> = Vec::with_capacity(args.len());
                            for (a, s) in args.iter().zip(&slots) {
                                if s.is_none() {
                                    let Some(x) = self.emit(&a.node, true)? else { return Ok(None) };
                                    xs.push(x);
                                } else {
                                    xs.push(0);
                                }
                            }
                            for (k, s) in slots.iter().enumerate() {
                                if let Some(s) = s {
                                    xs[k] = self.read(*s, self.cur);
                                }
                            }
                            self.calls_user = true;
                            let site = self.ncalls;
                            self.ncalls += 1;
                            let r = self.push(Op::CallVal { f: g, args: xs, site, inout: true });
                            for (k, s) in slots.iter().enumerate() {
                                if let Some(s) = s {
                                    let fin = self.push(Op::FinalAt(r, k as u32));
                                    self.write(*s, self.cur, fin);
                                }
                            }
                            return Ok(Some(r));
                        }
                    },
                };
                let mask = match &fv {
                    Value::Func(fid) => self.it.inout_mask_ro(*fid),
                    Value::Closure(c) => c.lambda.inout_own,
                    _ => 1,
                };
                if after.iter().any(|(k, _)| mask >> k & 1 != 0) {
                    return bail("in-out argument that is a field or element");
                }
                // the in-out variables, by position
                let mut slots: Vec<Option<u32>> = vec![None; args.len()];
                for p in places.iter().filter(|p| p.pos < 64 && mask >> p.pos & 1 != 0) {
                    let LValue::Local(s) = p.lv else { return bail("in-out call on a global") };
                    if slots.contains(&Some(s)) {
                        return bail("a variable passed to two in-out arguments");
                    }
                    slots[p.pos as usize] = Some(s);
                }
                // (a first argument that is not a variable: T0 drops its final value too)
                // T0's order: the other arguments, then the in-out variables
                let mut xs: Vec<V> = Vec::with_capacity(args.len());
                for (a, s) in args.iter().zip(&slots) {
                    if s.is_none() {
                        let Some(x) = self.emit(&a.node, true)? else { return Ok(None) };
                        xs.push(x);
                    } else {
                        xs.push(0);
                    }
                }
                for (k, s) in slots.iter().enumerate() {
                    if let Some(s) = s {
                        xs[k] = self.read(*s, self.cur);
                    }
                }
                if let (Value::Closure(c), Some(g)) = (&fv, g) {
                    if xs.len() != c.lambda.nparams {
                        return bail("call of a closure with the wrong number of arguments");
                    }
                    for i in 0..c.lambda.capture_slots.len() {
                        xs.push(self.push(Op::Part(g, i as u32)));
                    }
                }
                let r = self.call(fv, xs, mask != 0)?;
                for (k, s) in slots.iter().enumerate() {
                    if let Some(s) = s {
                        let fin = self.push(if k == 0 { Op::Final(r) } else { Op::FinalAt(r, k as u32) });
                        self.write(*s, self.cur, fin);
                    }
                }
                r
            }
            Vect(args) => {
                let Some(xs) = self.emit_args(args)? else { return Ok(None) };
                if xs.is_empty() {
                    return bail("empty vector literal");
                }
                self.push(Op::VecLit(xs))
            }
            // `[a b; c d]` and `[a b]`: a matrix of numbers (inference checks the elements)
            VCat(rows) if rows.len() >= 1 && rows[0].len() >= 2 && rows.iter().all(|r| r.len() == rows[0].len()) => {
                let (m, n) = (rows.len(), rows[0].len());
                let cols: Vec<&Node> = (0..m * n).map(|k| &rows[k % m][k / m]).collect();
                let Some(mut xs) = self.emit_all(&cols)? else { return Ok(None) };
                let Some(fid) = self.it.builtin_id("#matlit") else { return bail("array literal") };
                let (mv, nv) = (self.lit(Lit::Int(m as i64)), self.lit(Lit::Int(n as i64)));
                xs.splice(0..0, [mv, nv]);
                self.call(Value::Func(fid), xs, false)?
            }
            HCat(elts) if elts.len() >= 2 => {
                let cols: Vec<&Node> = elts.iter().collect();
                let Some(mut xs) = self.emit_all(&cols)? else { return Ok(None) };
                let Some(fid) = self.it.builtin_id("#matlit") else { return bail("array literal") };
                let (mv, nv) = (self.lit(Lit::Int(1)), self.lit(Lit::Int(elts.len() as i64)));
                xs.splice(0..0, [mv, nv]);
                self.call(Value::Func(fid), xs, false)?
            }
            // `[a; b]` in derivative code: numbers and vectors, one under the other
            VCat(rows) if self.ad && !rows.is_empty() && rows.iter().all(|r| r.len() == 1) => {
                let parts: Vec<&Node> = rows.iter().map(|r| &r[0]).collect();
                let Some(xs) = self.emit_all(&parts)? else { return Ok(None) };
                let join = self.global_fn("_ad_vcat")?;
                let mut xs = xs.into_iter();
                let mut v = xs.next().expect("a row");
                if rows.len() == 1 {
                    v = self.call(join.clone(), vec![v], false)?;
                }
                for x in xs {
                    v = self.call(join.clone(), vec![v, x], false)?;
                }
                v
            }
            Index(base, idx) => {
                let Some(a) = self.emit(base, true)? else { return Ok(None) };
                // `r[]` of a `Ref` (inference checks it is one)
                if idx.is_empty() {
                    return Ok(Some(self.push(Op::GetField(a, Rc::from(tuar_vm::value::REF_FIELD)))));
                }
                let Some(iv) = self.emit_all(&idx.iter().collect::<Vec<_>>())? else { return Ok(None) };
                if self.unchecked.contains(&(n as *const Node)) { self.push(Op::Elt(a, iv)) } else { self.push(Op::Index(a, iv)) }
            }
            SetIndex { target: LValue::Global(g), idx, val, broadcast: false } if idx.is_empty() => {
                let Some(v) = self.emit(val, true)? else { return Ok(None) };
                let Some(r) = self.emit(&Global(*g), true)? else { return Ok(None) };
                self.set_ref(r, v)?;
                v
            }
            SetIndex { target, idx, val, broadcast } => {
                let LValue::Local(s) = target else { return bail("indexed assignment to a global") };
                if *broadcast {
                    if !self.ad || idx.len() != 1 {
                        return bail("broadcasting indexed assignment");
                    }
                    let Some(v) = self.emit(val, true)? else { return Ok(None) };
                    let Some(at) = self.emit(&idx[0], true)? else { return Ok(None) };
                    let a = self.read(*s, self.cur);
                    let set = self.global_fn("_ad_setat")?;
                    let a2 = self.call(set, vec![a, at, v], false)?;
                    self.write(*s, self.cur, a2);
                    return Ok(Some(v));
                }
                // T0's order: value, indices, then the target variable
                let Some(v) = self.emit(val, true)? else { return Ok(None) };
                let Some(iv) = self.emit_all(&idx.iter().collect::<Vec<_>>())? else { return Ok(None) };
                let a = self.read(*s, self.cur);
                if iv.is_empty() {
                    self.set_ref(a, v)?;
                    return Ok(Some(v));
                }
                let a2 = if self.unchecked.contains(&(n as *const Node)) { self.push(Op::SetElt(a, iv, v)) } else { self.push(Op::SetIndex(a, iv, v)) };
                self.write(*s, self.cur, a2);
                v
            }
            // `x .= v`: the variable gets a new value, `v` in the shape and element type of `x`
            // (written into `x`'s own buffer when nothing else holds it, fuse.rs)
            BroadcastAssign { target, val } => {
                let LValue::Local(s) = target else { return bail("broadcast assignment to a global") };
                let Some(v) = self.emit(val, true)? else { return Ok(None) };
                let a = self.read(*s, self.cur);
                let Some(fid) = self.it.builtin_id("_bassign") else { return bail("broadcast assignment") };
                let a2 = self.call(Value::Func(fid), vec![v, a], false)?;
                self.write(*s, self.cur, a2);
                a2
            }
            TypeAssert(v, t, _) if self.ad && self.ignored(v).is_some() => {
                let g = self.ignored(v).unwrap();
                let Some(g) = self.emit(g, true)? else { return Ok(None) };
                let ty = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Type(Rc::new(t.clone())))));
                let f = self.global_fn("#ignore")?;
                self.call(f, vec![ty, g], false)?
            }
            TypeAssert(v, t, _) => {
                let Some(x) = self.emit(v, want)? else { return Ok(None) };
                if crate::infer::type_kind(t).is_none() {
                    // (an array or tuple passes through: its ownership does not change hands)
                    self.asserts.push((x, t.clone()));
                    x
                } else {
                    self.push(Op::TypeAssert(x, t.clone()))
                }
            }
            NewStruct(def, n) => {
                // the constructor's body: its parameters are the fields
                let xs = (0..*n as u32).map(|i| self.read(i, self.cur)).collect();
                self.push(Op::NewStruct(*def, xs))
            }
            GetField(obj, field, _) => {
                let Some(o) = self.emit(obj, true)? else { return Ok(None) };
                self.push(Op::GetField(o, field.clone()))
            }
            Broadcast { f, op, args, kw } => {
                if !kw.is_empty() {
                    return bail("broadcast with keyword arguments");
                }
                let Some(fv) = callee_value(self.it, f) else {
                    let Some(g) = self.emit(f, true)? else { return Ok(None) };
                    let Some(xs) = self.emit_all(&args.iter().collect::<Vec<_>>())? else { return Ok(None) };
                    self.calls_user = true;
                    let site = self.ncalls;
                    self.ncalls += 1;
                    return Ok(Some(self.push(Op::BcastVal { f: g, args: xs, site })));
                };
                let Some(xs) = self.emit_all(&args.iter().collect::<Vec<_>>())? else { return Ok(None) };
                // (tasks are their values here: `call`)
                if let (true, Value::Func(fid), [x]) = (self.ad, &fv, &xs[..])
                    && &*self.it.fns[*fid as usize].name == "fetch"
                {
                    return Ok(Some(*x));
                }
                // `.-x`, and `a .+ b .+ c` written as one call: the operators of two arguments
                let name = match &fv {
                    Value::Func(fid) if op.is_none() && plain(self.it, &self.it.fns[*fid as usize]) => self.it.fns[*fid as usize].name.clone(),
                    _ => Rc::from(""),
                };
                match (&*name, xs.len()) {
                    ("-", 1) => {
                        let m = self.lit(Lit::Int(-1));
                        let Some(f) = self.it.builtin_id("*") else { return bail("broadcast -") };
                        self.push(Op::Bcast { f: Value::Func(f), op: Some(BinOp::Mul), args: vec![m, xs[0]] })
                    }
                    ("+" | "*", 3..) => {
                        let o = if &*name == "+" { BinOp::Add } else { BinOp::Mul };
                        let mut acc = xs[0];
                        for x in &xs[1..] {
                            acc = self.push(Op::Bcast { f: fv.clone(), op: Some(o), args: vec![acc, *x] });
                        }
                        acc
                    }
                    _ => self.push(Op::Bcast { f: fv, op: *op, args: xs }),
                }
            }
            Tuple(args) if self.ad && args.iter().any(|a| a.splat) => {
                let g = self.lit(Lit::Nothing);
                return self.emit_splat(g, args);
            }
            Tuple(args) => {
                let Some(xs) = self.emit_args(args)? else { return Ok(None) };
                self.push(Op::MkTuple(xs))
            }
            NamedTuple(names, vals) => {
                let Some(xs) = self.emit_all(&vals.iter().collect::<Vec<_>>())? else { return Ok(None) };
                self.push(Op::MkNamed(Rc::from(&names[..]), xs))
            }
            Destructure { targets, val } => {
                let slots: Vec<u32> = targets
                    .iter()
                    .map(|t| match t {
                        LValue::Local(s) => Ok(*s),
                        LValue::Global(_) => bail("destructuring into a global"),
                    })
                    .collect::<IResult<_>>()?;
                match &**val {
                    // `a, b = x, y` as a statement: no tuple (all right-hand sides first, as T0)
                    Tuple(args) if !want && args.len() == slots.len() && args.iter().all(|a| !a.splat) => {
                        let Some(xs) = self.emit_args(args)? else { return Ok(None) };
                        for (s, x) in slots.iter().zip(xs) {
                            self.write(*s, self.cur, x);
                        }
                        self.nothing()
                    }
                    v => {
                        let Some(t) = self.emit(v, true)? else { return Ok(None) };
                        for (i, s) in slots.iter().enumerate() {
                            let x = self.push(Op::Part(t, i as u32));
                            self.write(*s, self.cur, x);
                        }
                        t
                    }
                }
            }
            // `SA[x, y, ...]`: a fixed-size array (`infer::fixed_ctor`)
            TypedVect(t, elts) if !elts.is_empty() && matches!(const_type(self.it, t), Some(Type::SArr(..))) => {
                let ty = const_type(self.it, t).unwrap();
                let Some(xs) = self.emit_all(&elts.iter().collect::<Vec<_>>())? else { return Ok(None) };
                self.call(Value::Type(Rc::new(ty)), xs, false)?
            }
            TypedVect(t, elts) if elts.is_empty() => {
                // `Float64[]` / `Int[]`: an empty vector
                let lit = match const_type(self.it, t) {
                    Some(Type::Float64) => Lit::Float(0.0),
                    Some(Type::Int64) => Lit::Int(0),
                    _ => return bail("typed array literal of an unsupported element type"),
                };
                let x = self.lit(lit);
                let n = self.lit(Lit::Int(0));
                self.push(Op::Fill(x, vec![n]))
            }
            MakeClosure { lam, captures } => {
                let Some(xs) = self.emit_all(&captures.iter().collect::<Vec<_>>())? else { return Ok(None) };
                self.push(Op::MkClosure(lam.clone(), xs))
            }
            TypeVal(t) => self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Type(Rc::new(t.clone()))))),
            // `root.f.g[i] = v`, `root.f.g = v` through a mutable struct `root` (inference checks
            // it is one): the runtime's own nested assignment (`#mpath_set`, `#mfield_set`)
            SetPath { root, steps, op } => {
                use tuar_vm::lower::{PathOp, PathRoot, PathStep};
                let mut fields = Vec::with_capacity(steps.len());
                for st in steps {
                    let PathStep::Field(f) = st else { return bail("nested assignment through an index") };
                    fields.push(Value::Sym(f.clone()));
                }
                let (name, v, mut rest) = match &**op {
                    PathOp::Index { idx, val, broadcast: false } if idx.is_empty() => {
                        let Some(v) = self.emit(val, true)? else { return Ok(None) };
                        let mut r = match root {
                            PathRoot::Var(LValue::Local(s)) => self.read(*s, self.cur),
                            PathRoot::Value(n, _) => {
                                let Some(r) = self.emit(n, true)? else { return Ok(None) };
                                r
                            }
                            PathRoot::Var(LValue::Global(_)) => return bail("nested assignment into a global"),
                        };
                        for fld in &fields {
                            let Value::Sym(fld) = fld else { unreachable!() };
                            r = self.push(Op::GetField(r, fld.clone()));
                        }
                        self.set_ref(r, v)?;
                        return Ok(Some(v));
                    }
                    PathOp::Index { idx, val, broadcast: false } => {
                        let Some(v) = self.emit(val, true)? else { return Ok(None) };
                        let Some(iv) = self.emit_all(&idx.iter().collect::<Vec<_>>())? else { return Ok(None) };
                        ("#mpath_set", v, std::iter::once(v).chain(iv).collect::<Vec<_>>())
                    }
                    PathOp::Field { field, val } => {
                        let Some(v) = self.emit(val, true)? else { return Ok(None) };
                        let f = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Sym(field.clone()))));
                        ("#mfield_set", v, vec![f, v])
                    }
                    // `f!(root.f.g, ...)`: the call, then its final value written back
                    PathOp::Call { f, rest, kw, places, .. } if kw.is_empty() && !fields.is_empty() && !rest.iter().any(|a| a.splat) => {
                        let Some(fv) = callee_value(self.it, f) else { return bail(format!("call of a non-constant function{}", self.callee_desc(f))) };
                        let mask = match &fv {
                            Value::Func(fid) => self.it.inout_mask_ro(*fid),
                            _ => 1,
                        };
                        if mask & !1 != 0 && places.iter().any(|p| p.pos < 64 && p.pos > 0 && mask >> p.pos & 1 != 0) {
                            return bail("in-out call on a field with other in-out arguments");
                        }
                        let Some(mut xs) = self.emit_all(&rest.iter().map(|a| &a.node).collect::<Vec<_>>())? else { return Ok(None) };
                        let r = match root {
                            PathRoot::Var(LValue::Local(s)) => self.read(*s, self.cur),
                            PathRoot::Value(n, _) => {
                                let Some(r) = self.emit(n, true)? else { return Ok(None) };
                                r
                            }
                            PathRoot::Var(_) => return bail("nested assignment into a global"),
                        };
                        let mut place = r;
                        for fld in &fields {
                            let Value::Sym(fld) = fld else { unreachable!() };
                            place = self.push(Op::GetField(place, fld.clone()));
                        }
                        xs.insert(0, place);
                        let res = self.call(fv, xs, true)?;
                        if mask & 1 != 0 {
                            let fin = self.push(Op::Final(res));
                            let Value::Sym(last) = fields.pop().unwrap() else { unreachable!() };
                            let lf = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Sym(last))));
                            let path = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Tuple(Rc::new(fields)))));
                            let Some(fid) = self.it.builtin_id("#mfield_set") else { return bail("nested assignment") };
                            self.call(Value::Func(fid), vec![r, path, lf, fin], false)?;
                        }
                        return Ok(Some(res));
                    }
                    _ => return bail("nested assignment other than `x.f[i] = v`, `x.f.g = v` or `f!(x.f, ...)`"),
                };
                let r = match root {
                    PathRoot::Var(LValue::Local(s)) => self.read(*s, self.cur),
                    PathRoot::Value(n, _) => {
                        let Some(r) = self.emit(n, true)? else { return Ok(None) };
                        r
                    }
                    PathRoot::Var(_) => return bail("nested assignment into a global"),
                };
                let path = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Tuple(Rc::new(fields)))));
                let Some(fid) = self.it.builtin_id(name) else { return bail("nested assignment") };
                rest.splice(0..0, [r, path]);
                self.call(Value::Func(fid), rest, false)?;
                v
            }
            SetField { obj, field, val, .. } => {
                // a field of a mutable struct (`#mfield_set` takes nothing else): `setproperty!`
                // methods are for the fields a struct does not have
                let Some(v) = self.emit(val, true)? else { return Ok(None) };
                let Some(o) = self.emit(obj, true)? else { return Ok(None) };
                let f = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Sym(field.clone()))));
                let path = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Tuple(Rc::new(Vec::new())))));
                let Some(fid) = self.it.builtin_id("#mfield_set") else { return bail("field assignment") };
                self.call(Value::Func(fid), vec![o, path, f, v], false)?;
                v
            }
            other => return bail(format!("unsupported construct {}", node_name(other))),
        }))
    }

    /// `r[] = v` of a `Ref`.
    fn set_ref(&mut self, r: V, v: V) -> IResult<()> {
        let f = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Sym(Rc::from(tuar_vm::value::REF_FIELD)))));
        let path = self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Tuple(Rc::new(Vec::new())))));
        let Some(fid) = self.it.builtin_id("#mfield_set") else { return bail("field assignment") };
        self.call(Value::Func(fid), vec![r, path, f, v], false)?;
        Ok(())
    }

    /// May compiled code hold the value of global `g`, a function that is not constant?
    fn embed_closure(&self, g: u32) -> bool {
        matches!(self.it.globals[g as usize], Value::Closure(_)) && self.it.embed_global(g)
    }

    /// A value known when the code is built: a scalar, a string, a function, or an immutable
    /// struct, tuple or closure of such values.
    fn constant(&mut self, v: &Value) -> Option<V> {
        Some(match v {
            Value::Int(i) => self.lit(Lit::Int(*i)),
            Value::Float(x) => self.lit(Lit::Float(*x)),
            Value::Bool(x) => self.lit(Lit::Bool(*x)),
            Value::Nothing => self.nothing(),
            Value::Func(fid) => self.lit(Lit::Func(*fid)),
            Value::Str(_) | Value::Char(_) | Value::Sym(_) | Value::Type(_) => self.lit(Lit::Const(tuar_vm::tier::const_id(v))),
            Value::Struct(s) if tuar_vm::tier::struct_layout(s.def).is_some() => {
                let xs = s.fields.iter().map(|x| self.constant(x)).collect::<Option<Vec<_>>>()?;
                self.push(Op::NewStruct(s.def, xs))
            }
            Value::Tuple(t) => {
                let xs = t.iter().map(|x| self.constant(x)).collect::<Option<Vec<_>>>()?;
                self.push(Op::MkTuple(xs))
            }
            Value::Closure(c) => {
                let xs = c.captures.iter().map(|x| self.constant(x)).collect::<Option<Vec<_>>>()?;
                self.push(Op::MkClosure(c.lambda.clone(), xs))
            }
            _ => return None,
        })
    }

    /// `emit` a branch of a conditional. Code the JIT does not support becomes `Op::Bail` at the
    /// start of the branch (the current block): specialisations that cannot take the branch
    /// compile without it.
    fn emit_branch(&mut self, n: &Node, want: bool) -> IResult<Option<V>> {
        let (start, nblocks, nloops, nbounds) = (self.cur, self.blocks.len(), self.loops.len(), self.in_bounds.len());
        let (counter, unchecked) = (self.counter, self.unchecked.clone());
        match self.emit(n, want) {
            Ok(r) => Ok(r),
            Err(Bail(why)) => {
                let d = self.new_val(None);
                let line = self.line;
                self.blocks[start as usize].insts.insert(0, Inst::new(d, Op::Bail(Rc::from(why.as_str())), line));
                for b in nblocks..self.blocks.len() {
                    if !self.sealed[b] {
                        self.seal(b as B);
                    }
                }
                for b in std::iter::once(start as usize).chain(nblocks..self.blocks.len()) {
                    if self.blocks[b].term.is_none() {
                        self.blocks[b].term = Some(Term::Unreachable);
                    }
                }
                self.loops.truncate(nloops);
                self.in_bounds.truncate(nbounds);
                self.counter = counter;
                self.unchecked = unchecked;
                Ok(None)
            }
        }
    }

    /// ` `name`` of a callee node, for messages.
    /// The function that parameter (or captured variable) `f` is, when building for particular
    /// kinds, and its value; a closure as the in-out function `f!(...)` calls it as.
    fn passed_function(&mut self, f: &Node) -> Option<(Value, V)> {
        let Node::Local(s) = f else { return None };
        let n = self.lam.nparams;
        let i = if (*s as usize) < n { *s as usize } else { n + self.lam.capture_slots.iter().position(|c| c == s)? };
        let fv = match *self.kinds.get(i)? {
            Kind::Func(fid) => Value::Func(fid),
            Kind::Closure(id) => {
                let lam = tuar_vm::tier::closure_body(tuar_vm::tier::closure_parts(id).0);
                let mask = self.it.closure_inout_mask_ro(&lam);
                Value::Closure(Rc::new(tuar_vm::value::Closure::new(tuar_vm::tier::inout_closure(&lam, mask)?, Vec::new())))
            }
            _ => return None,
        };
        let v = self.read(*s, self.cur);
        let p = self.blocks[0].params[i];
        self.callees.push((v, p));
        Some((fv, v))
    }

    fn callee_desc(&self, f: &Node) -> String {
        match f {
            Node::Global(g) => format!(" `{}`", self.it.global_names[*g as usize]),
            Node::Local(s) => format!(" `{}`", self.slot_name(*s)),
            _ => String::new(),
        }
    }

    /// `(; a = x, nt..., b = y)`: named tuples of the runs of named values, merged in order with
    /// the splatted ones (`merge`, which inference and `comptime::specialise` work out from the
    /// names in the kinds).
    fn emit_kwtuple(&mut self, kw: &[(Sym, Node)]) -> IResult<Option<V>> {
        let merge = match self.it.global_value("merge") {
            Some(v @ Value::Func(_)) => v.clone(),
            _ => return bail("`merge` is not defined"),
        };
        let mut acc: Option<V> = None;
        let mut run: (Vec<Sym>, Vec<V>) = (Vec::new(), Vec::new());
        let flush = |b: &mut Self, acc: &mut Option<V>, run: &mut (Vec<Sym>, Vec<V>)| -> IResult<()> {
            if run.0.is_empty() {
                return Ok(());
            }
            let (ns, xs) = std::mem::take(run);
            let t = b.push(Op::MkNamed(Rc::from(ns), xs));
            *acc = Some(match *acc {
                Some(a) => b.call(merge.clone(), vec![a, t], false)?,
                None => t,
            });
            Ok(())
        };
        for (k, n) in kw {
            let Some(x) = self.emit(n, true)? else { return Ok(None) };
            if &**k == "..." {
                flush(self, &mut acc, &mut run)?;
                acc = Some(match acc {
                    Some(a) => self.call(merge.clone(), vec![a, x], false)?,
                    // (`merge` of one: a named tuple, as T0 checks)
                    None => {
                        let e = self.push(Op::MkNamed(Rc::from(Vec::new()), vec![]));
                        self.call(merge.clone(), vec![e, x], false)?
                    }
                });
            } else {
                if run.0.contains(k) {
                    flush(self, &mut acc, &mut run)?;
                }
                run.0.push(k.clone());
                run.1.push(x);
            }
        }
        flush(self, &mut acc, &mut run)?;
        Ok(Some(match acc {
            Some(a) => a,
            None => self.push(Op::MkNamed(Rc::from(Vec::new()), vec![])),
        }))
    }

    fn call(&mut self, fv: Value, args: Vec<V>, inout: bool) -> IResult<V> {
        // (derivative code turns a `Ref` it makes into a variable, `ad::objects`)
        // a task has run when it is made (base.tuar): here it is its value
        if let (true, Value::Type(t), [x]) = (self.ad && !inout, &fv, &args[..])
            && let Type::Struct(def) = &**t
            && &*self.it.types.structs[*def as usize].name == "_DoneTask"
        {
            return Ok(*x);
        }
        if let (true, Value::Func(fid), [x]) = (self.ad && !inout, &fv, &args[..])
            && &*self.it.fns[*fid as usize].name == "fetch"
        {
            return Ok(*x);
        }
        if let (true, Value::Func(fid), []) = (self.ad, &fv, &args[..])
            && &*self.it.fns[*fid as usize].name == "differentiating"
        {
            return Ok(self.lit(Lit::Bool(true)));
        }
        if let (true, Value::Type(t), [x]) = (self.ad && !inout, &fv, &args[..])
            && let Type::Param(tuar_vm::value::Gen::Ref, ps) = &**t
        {
            let t = match ps.first().cloned().flatten() {
                Some(t) => self.lit(Lit::Const(tuar_vm::tier::const_id(&Value::Type(Rc::new(t))))),
                None => self.lit(Lit::Nothing),
            };
            return Ok(self.push(Op::NewStruct(tuar_vm::value::REF_DEF, vec![*x, t])));
        }
        let name: Sym = match &fv {
            Value::Func(fid) => {
                let func = &self.it.fns[*fid as usize];
                if !plain(self.it, func) {
                    self.calls_user = true;
                }
                func.name.clone()
            }
            Value::Type(t) => Rc::from(self.it.types.type_name(t)),
            // a function with some of its keyword arguments given (`Lambda::with_keywords`)
            Value::Closure(c) => {
                self.calls_user = true;
                c.lambda.name.clone()
            }
            _ => unreachable!(),
        };
        let site = self.ncalls;
        self.ncalls += 1;
        Ok(self.push(Op::Call { f: fv, name, args, site, inout }))
    }

    /// `Vector{T}(undef, n)`, `Matrix{T}(undef, m, n)`: a `Fill` with zeros, as T0 makes them. `T` may
    /// be known only to inference (`T = eltype(x)`). `Ok(None)`: not such a call.
    fn emit_undef_array(&mut self, f: &Node, args: &[Arg]) -> IResult<Option<Option<V>>> {
        let [Arg { node: Node::Global(u), splat: false }, dims @ ..] = args else { return Ok(None) };
        if &*self.it.global_names[*u as usize] != "undef" || dims.is_empty() || dims.iter().any(|a| a.splat) {
            return Ok(None);
        }
        let (elt, nd) = match callee_value(self.it, f) {
            Some(Value::Type(t)) => match &*t {
                Type::Array(Some(e), nd) if **e == Type::Float64 => (Ok(Lit::Float(0.0)), *nd),
                Type::Array(Some(e), nd) if **e == Type::Int64 => (Ok(Lit::Int(0)), *nd),
                _ => return Ok(None),
            },
            Some(_) => return Ok(None),
            None => {
                let Node::Call { f: g, args: ps, .. } = f else { return Ok(None) };
                let (Some(Value::Func(fid)), [Arg { node: Node::Const(Value::Str(head)), .. }, Arg { node: t, splat: false }]) = (callee_value(self.it, g), &ps[..]) else {
                    return Ok(None);
                };
                if &*self.it.fns[fid as usize].name != "#apply_type" {
                    return Ok(None);
                }
                let nd = match &*head.to_string() {
                    "Vector" => Some(1),
                    "Matrix" => Some(2),
                    "Array" => None,
                    _ => return Ok(None),
                };
                (Err(t), nd)
            }
        };
        if dims.len() > 2 || nd.is_some_and(|n| n as usize != dims.len()) {
            return Ok(None);
        }
        let val = match elt {
            Ok(l) => self.lit(l),
            Err(t) => {
                let Some(t) = self.emit(t, true)? else { return Ok(Some(None)) };
                self.zero_of_type(t)?
            }
        };
        let nodes: Vec<&Node> = dims.iter().map(|a| &a.node).collect();
        let Some(ds) = self.emit_all(&nodes)? else { return Ok(Some(None)) };
        let ds = ds.into_iter().map(|d| self.push(Op::TypeAssert(d, Type::Int64))).collect();
        Ok(Some(Some(self.push(Op::Fill(val, ds)))))
    }

    /// `error("... $x")` and `throw(ArgumentError("... $x"))`: the message, without the values in
    /// it (`None`: not such a call, or `error` of a constant string, compiled as it is).
    fn raises(&self, f: &Node, args: &[Arg]) -> Option<String> {
        fn text(n: &Node) -> Option<String> {
            match n {
                Node::Const(Value::Str(s)) => Some(s.to_string()),
                Node::StrCat(parts) => Some(parts.iter().map(|p| text(p).unwrap_or_else(|| "…".into())).collect()),
                _ => None,
            }
        }
        let Some(Value::Func(fid)) = callee_value(self.it, f) else { return None };
        let func = &self.it.fns[fid as usize];
        let ([a], true) = (args, func.builtin.is_some()) else { return None };
        match (&*func.name, &a.node) {
            ("error", n @ Node::StrCat(_)) => text(n),
            ("throw", Node::Call { f, args, .. }) => {
                let name = match callee_value(self.it, f)? {
                    Value::Type(t) => self.it.types.type_name(&t),
                    Value::Func(g) => self.it.fns[g as usize].name.to_string(),
                    _ => return None,
                };
                let parts: Vec<String> = args.iter().filter_map(|a| text(&a.node)).collect();
                Some(if parts.is_empty() { name } else { format!("{name}: {}", parts.join(" ")) })
            }
            _ => None,
        }
    }

    /// `zero(T)` of a value that is a type.
    fn zero_of_type(&mut self, t: V) -> IResult<V> {
        let zero = self.global_fn("zero")?;
        self.call(zero, vec![t], false)
    }

    /// Is this value the result of a call that gives a type (`eltype(x)`, `promote_type(S, T)`)?
    fn is_type_value(&self, v: V) -> bool {
        self.blocks.iter().flat_map(|b| &b.insts).any(|i| i.dst == v && matches!(&i.op, Op::Call { name, .. } if matches!(&**name, "eltype" | "promote_type" | "typeof" | "float") ))
    }

    /// Is `v` an integer by the operation that makes it?
    fn surely_int(&self, v: V) -> bool {
        self.blocks.iter().flat_map(|b| &b.insts).any(|i| i.dst == v && (matches!(&i.op, Op::Const(Lit::Int(_)) | Op::Len(_) | Op::Bin(..)) || matches!(&i.op, Op::Call { name, .. } if matches!(&**name, "length" | "size"))))
    }

    /// `zeros`/`ones`/`fill` (built-in, not extended): a `Fill`. `Ok(None)` if `fv` is not one
    /// of them; `Ok(Some(None))` if control does not continue.
    fn emit_constructor(&mut self, fv: &Value, args: &[Arg]) -> IResult<Option<Option<V>>> {
        let Value::Func(fid) = fv else { return Ok(None) };
        let func = &self.it.fns[*fid as usize];
        if !plain(self.it, func) || func.builtin.is_none() || args.iter().any(|a| a.splat) {
            return Ok(None);
        }
        let name = &*func.name;
        let (val, dims) = match name {
            "zeros" | "ones" => {
                let one = name == "ones";
                let (int, dims) = match args.first().and_then(|a| const_type(self.it, &a.node)) {
                    Some(Type::Int64) => (true, &args[1..]),
                    Some(Type::Float64) => (false, &args[1..]),
                    Some(_) => return bail(format!("{name} of an unsupported element type")),
                    None => (false, args),
                };
                let lit = match (int, one) {
                    (true, o) => Lit::Int(o as i64),
                    (false, o) => Lit::Float(o as i64 as f64),
                };
                let v = self.lit(lit);
                (Some(v), dims)
            }
            "fill" if !args.is_empty() => (None, args),
            _ => return Ok(None),
        };
        let mut nodes: Vec<&Node> = dims.iter().map(|a| &a.node).collect();
        if val.is_none() {
            nodes.remove(0);
        }
        if nodes.is_empty() || nodes.len() > 2 + (name != "fill") as usize {
            return bail(format!("{name} with {} dimensions", nodes.len()));
        }
        let val = match val {
            Some(v) => v,
            None => match self.emit(&args[0].node, true)? {
                Some(v) => v,
                None => return Ok(Some(None)),
            },
        };
        let Some(mut ds) = self.emit_all(&nodes)? else { return Ok(Some(None)) };
        // `zeros(T, n)` where only inference knows `T`
        let mut val = val;
        if name == "zeros" && ds.len() >= 2 && self.is_type_value(ds[0]) {
            val = self.zero_of_type(ds[0])?;
            ds.remove(0);
        }
        // (a first argument whose type only inference knows: `infer::TuplePlan::Fill`)
        if name != "fill" && dims.len() == args.len() && (!self.ad || ds.len() > 1) && !self.surely_int(ds[0]) {
            return Ok(Some(Some(self.call(fv.clone(), ds, false)?)));
        }
        if ds.len() == 3 && name != "fill" && dims.len() == args.len() {
            return Ok(Some(Some(self.call(fv.clone(), ds, false)?)));
        }
        if ds.len() > 2 {
            return bail(format!("{name} with {} dimensions", ds.len()));
        }
        let ds = ds.into_iter().map(|d| self.push(Op::TypeAssert(d, Type::Int64))).collect();
        Ok(Some(Some(self.push(Op::Fill(val, ds)))))
    }

    /// `sum(f, x)` (also `prod`, `maximum`, `minimum`) with a constant `f`: `[f(e) for e in x]`
    /// in a native loop, then the reduction of that vector through the runtime. T0 reduces the
    /// mapped values the same way, so results agree. `Ok(None)`: not such a call.
    fn emit_mapreduce(&mut self, fv: &Value, args: &[Arg]) -> IResult<Option<Option<V>>> {
        let Value::Func(fid) = fv else { return Ok(None) };
        let func = &self.it.fns[*fid as usize];
        if !plain(self.it, func) || func.builtin.is_none() || args.len() != 2 || args.iter().any(|a| a.splat) {
            return Ok(None);
        }
        if !matches!(&*func.name, "sum" | "prod" | "maximum" | "minimum") {
            return Ok(None);
        }
        // (x may be on the GPU, where there are no loops: `ad::ad_ops` decides, knowing its kind)
        if self.ad && &*func.name == "sum" && tuar_vm::gpu::used() && colon_args(self.it, &args[1].node).is_none() && !matches!(args[1].node, Node::Comprehension { .. }) {
            return Ok(None);
        }
        let g = match callee_value(self.it, &args[0].node) {
            Some(g @ Value::Func(_)) => Node::Const(g),
            Some(_) => return Ok(None),
            None => match &args[0].node {
                n @ (Node::Local(_) | Node::MakeClosure { .. }) => {
                    let Some(f) = self.emit(n, true)? else { return Ok(Some(None)) };
                    let fs = self.nslots;
                    self.nslots += 1;
                    self.write(fs, self.cur, f);
                    Node::Local(fs)
                }
                _ => return Ok(None),
            },
        };
        let fnode = match &g {
            Node::Local(s) => Some(Node::Local(*s)),
            _ => None,
        };
        let slot = self.nslots;
        self.nslots += 1;
        let body = Node::Call { f: Box::new(g), args: vec![Arg { node: Node::Local(slot), splat: false }], kw: vec![], cache: Default::default() };
        let name = self.it.fns[*fid as usize].name.clone();
        let known = match callee_value(self.it, &args[0].node) {
            Some(Value::Func(g)) => tuar_vm::builtins::EMPTY_SUM_FNS.contains(&&*self.it.fns[g as usize].name),
            _ => false,
        };
        let Some(mut v) = self.emit_map(&Pattern::Slot(slot), &args[1].node, &body, false)? else { return Ok(Some(None)) };
        if &*name == "sum" && !known {
            // `isempty(v) && error(...)`: as the runtime's `sum(f, x)`
            let tmp = self.nslots;
            self.nslots += 1;
            self.write(tmp, self.cur, v);
            let (Some(isempty), Some(error)) = (self.it.builtin_id("isempty"), self.it.builtin_id("error")) else { return bail("sum(f, x): no error builtin") };
            let call = |fid: u32, x: Node| Node::Call {
                f: Box::new(Node::Const(Value::Func(fid))),
                args: vec![Arg { node: x, splat: false }],
                kw: vec![],
                cache: Default::default(),
            };
            let mut cond = call(isempty, Node::Local(tmp));
            if let Some(f) = fnode {
                let Some(ok) = self.it.builtin_id("_empty_sum_ok") else { return bail("sum(f, x)") };
                cond = Node::And(Box::new(cond), Box::new(Node::Not(Box::new(call(ok, f)))));
            }
            let raise = call(error, Node::Const(Value::str(tuar_vm::builtins::EMPTY_SUM)));
            if self.emit(&Node::If(Box::new(cond), Box::new(raise), Box::new(Node::Const(Value::Nothing))), false)?.is_none() {
                return Ok(Some(None));
            }
            v = self.read(tmp, self.cur);
        }
        Ok(Some(Some(self.call(fv.clone(), vec![v], false)?)))
    }

    /// How a `for` loop or comprehension iterates `iter`: (number of iterations, binding).
    fn iteration(&mut self, slot: u32, iter: &Node) -> IResult<Option<(V, Bind)>> {
        if let Some(x) = eachindex_arg(self.it, iter) {
            let Some(arr) = self.emit(x, true)? else { return Ok(None) };
            return Ok(Some((self.push(Op::Len(arr)), Bind::Counter(slot))));
        }
        // `axes(x, d)`: counts to `size(x, d)`
        if let Node::Call { f, args, kw, .. } = iter {
            if let (true, [x, d], Some(Value::Func(fid))) = (kw.is_empty() && !args.iter().any(|a| a.splat), &args[..], callee_value(self.it, f)) {
                let func = &self.it.fns[fid as usize];
                if &*func.name == "axes" && func.builtin.is_some() && plain(self.it, func) {
                    let Some(size) = self.it.builtin_id("size") else { return bail("size") };
                    let Some(xs) = self.emit_all(&[&x.node, &d.node])? else { return Ok(None) };
                    let n = self.call(Value::Func(size), xs, false)?;
                    let n = self.push(Op::TypeAssert(n, Type::Int64));
                    return Ok(Some((n, Bind::Counter(slot))));
                }
            }
        }
        if let Some([a, b]) = colon_args(self.it, iter) {
            // `a:b` (a `ForRange` in loops; comprehensions get the call)
            let Some(a) = self.emit(a, true)? else { return Ok(None) };
            let Some(b) = self.emit(b, true)? else { return Ok(None) };
            let a = self.push(Op::TypeAssert(a, Type::Int64));
            let b = self.push(Op::TypeAssert(b, Type::Int64));
            let d = self.push(Op::Bin(BinOp::Sub, b, a));
            let one = self.lit(Lit::Int(1));
            let n = self.push(Op::Bin(BinOp::Add, d, one));
            let zero = self.lit(Lit::Int(0));
            let empty = self.push(Op::Bin(BinOp::Lt, b, a));
            let n = self.push(Op::Select(empty, zero, n));
            return Ok(Some((n, Bind::Offset(slot, a))));
        }
        let Some(arr) = self.emit(iter, true)? else { return Ok(None) };
        Ok(Some((self.push(Op::Len(arr)), Bind::Elt(slot, arr))))
    }

    /// `iteration` for a pattern: a variable, or `(i, x) in enumerate(xs)` and `(a, b) in zip(xs, ys)`.
    fn iterate(&mut self, pat: &Pattern, iter: &Node) -> IResult<Option<(V, Bind)>> {
        let pats = match pat {
            Pattern::Slot(slot) => {
                if let (true, Node::Call { f, args, .. }) = (self.ad, iter) {
                    if let (Some(Value::Func(fid)), [m]) = (callee_value(self.it, f), &args[..]) {
                        let name = self.it.fns[fid as usize].name.clone();
                        if matches!(&*name, "eachcol" | "eachrow") {
                            let col = &*name == "eachcol";
                            let Some(m) = self.emit(&m.node, true)? else { return Ok(None) };
                            let Some(size) = self.it.builtin_id("size") else { return bail("size") };
                            let (one, two) = (self.lit(Lit::Int(1)), self.lit(Lit::Int(2)));
                            let n = self.call(Value::Func(size), vec![m, if col { two } else { one }], false)?;
                            let len = self.call(Value::Func(size), vec![m, if col { one } else { two }], false)?;
                            let colon = self.global_fn("_ad_colon")?;
                            let all = self.call(colon, vec![one, len], false)?;
                            return Ok(Some((n, Bind::Slice(*slot, m, all, col))));
                        }
                    }
                }
                return self.iteration(*slot, iter);
            }
            Pattern::Tuple(ps) => ps,
        };
        let no = || bail("a loop that unpacks something other than `enumerate(x)` or `zip(x, y)`");
        let Node::Call { f, args, kw, .. } = iter else { return no() };
        let Some(Value::Func(fid)) = callee_value(self.it, f) else { return no() };
        let func = &self.it.fns[fid as usize];
        if func.builtin.is_none() || !plain(self.it, func) || !kw.is_empty() || args.iter().any(|a| a.splat) {
            return no();
        }
        let mut binds = Vec::new();
        let mut count = None;
        match (&*func.name, &pats[..], &args[..]) {
            ("enumerate", [Pattern::Slot(i), x], [xs]) => {
                let Some((n, bind)) = self.iterate(x, &xs.node)? else { return Ok(None) };
                binds = vec![Bind::Counter(*i), bind];
                count = Some(n);
            }
            ("zip", ps, xs) if !ps.is_empty() && ps.len() == xs.len() => {
                for (p, x) in ps.iter().zip(xs) {
                    let Some((n, bind)) = self.iterate(p, &x.node)? else { return Ok(None) };
                    binds.push(bind);
                    count = Some(match count {
                        None => n,
                        Some(m) => {
                            let less = self.push(Op::Bin(BinOp::Lt, n, m));
                            self.push(Op::Select(less, n, m))
                        }
                    });
                }
            }
            _ => return no(),
        }
        self.multi.push(binds);
        Ok(count.map(|n| (n, Bind::Multi(self.multi.len() as u32 - 1))))
    }

    /// Is `n` LinearAlgebra's `I`?
    fn is_identity(&self, n: &Node) -> bool {
        let Node::Global(g) = n else { return false };
        let Value::Struct(s) = &self.it.globals[*g as usize] else { return false };
        &*self.it.types.structs[s.def as usize].name == "UniformScaling" && matches!(s.fields.first(), Some(Value::Bool(true)))
    }

    /// A function of the standard library, by name (asks for it to be loaded if it is not yet).
    fn global_fn(&self, name: &str) -> IResult<Value> {
        match self.it.global_value(name) {
            Some(g @ Value::Func(_)) => Ok(g.clone()),
            _ => bail(format!("derivative code needs the global `{name}`")),
        }
    }

    /// The `f` of a call `ignore_derivatives(f)`.
    fn ignored<'n>(&self, n: &'n Node) -> Option<&'n Node> {
        let Node::Call { f, args, kw, .. } = n else { return None };
        let Some(Value::Func(fid)) = callee_value(self.it, f) else { return None };
        (&*self.it.fns[fid as usize].name == "ignore_derivatives" && kw.is_empty() && args.len() == 1 && !args[0].splat).then(|| &args[0].node)
    }

    /// What derivative code calls instead of the built-in `f` (`AD_BUILD`), if anything.
    fn ad_def(&self, f: &Value, args: &[Arg]) -> IResult<Option<Value>> {
        let Value::Func(fid) = f else { return Ok(None) };
        let func = &self.it.fns[*fid as usize];
        if !self.ad || func.builtin.is_none() || !plain(self.it, func) || args.is_empty() || args.iter().any(|a| a.splat) {
            return Ok(None);
        }
        match AD_BUILD.iter().find(|d| d.0 == &*func.name) {
            Some((_, def)) => self.global_fn(def).map(Some),
            None => Ok(None),
        }
    }

    /// `[body for x in iter if keep]` (derivative code): the kept values fill the start of a
    /// vector, which is then cut to length.
    fn emit_filtered(&mut self, pat: &Pattern, iter: &Node, keep: &Node, body: &Node) -> IResult<Option<V>> {
        let Some((n, bind)) = self.iterate(pat, iter)? else { return Ok(None) };
        let (zero, one) = (self.lit(Lit::Float(0.0)), self.lit(Lit::Int(1)));
        let arr = self.push(Op::Fill(zero, vec![n]));
        let (out, kept) = (self.nslots, self.nslots + 1);
        self.nslots += 2;
        self.write(out, self.cur, arr);
        let none = self.lit(Lit::Int(0));
        self.write(kept, self.cur, none);
        let r = self.emit_counted(one, Step::Const(1), n, bind, None, &mut |s| {
            let Some(c) = s.emit(keep, true)? else { return Ok(None) };
            let (yes, next) = (s.new_block(), s.new_block());
            s.br(c, yes, vec![], next, vec![]);
            s.seal(yes);
            s.cur = yes;
            if let Some(v) = s.emit(body, true)? {
                let k = s.read(kept, s.cur);
                let one = s.lit(Lit::Int(1));
                let k = s.push(Op::Bin(BinOp::Add, k, one));
                s.write(kept, s.cur, k);
                let a = s.read(out, s.cur);
                let a = s.push(Op::SetElt(a, vec![k], v));
                s.write(out, s.cur, a);
                s.jump(next, vec![]);
            }
            s.seal(next);
            s.cur = next;
            Ok(Some(s.nothing()))
        })?;
        if r.is_none() {
            return Ok(None);
        }
        let head = self.global_fn("_ad_head")?;
        let (a, k) = (self.read(out, self.cur), self.read(kept, self.cur));
        Ok(Some(self.call(head, vec![a, k], false)?))
    }

    /// `[body for i in rows, j in cols]` (derivative code): a matrix of Float64.
    fn emit_grid(&mut self, rows: &(Pattern, Node), cols: &(Pattern, Node), body: &Node) -> IResult<Option<V>> {
        let Some((m, across)) = self.iterate(&rows.0, &rows.1)? else { return Ok(None) };
        let Some((n, down)) = self.iterate(&cols.0, &cols.1)? else { return Ok(None) };
        let (zero, one) = (self.lit(Lit::Float(0.0)), self.lit(Lit::Int(1)));
        let arr = self.push(Op::Fill(zero, vec![m, n]));
        let out = self.nslots;
        self.nslots += 1;
        self.write(out, self.cur, arr);
        let r = self.emit_counted(one, Step::Const(1), n, down, None, &mut |s| {
            let j = s.counter.expect("column counter");
            let one = s.lit(Lit::Int(1));
            s.emit_counted(one, Step::Const(1), m, across, None, &mut |s| {
                let Some(v) = s.emit(body, true)? else { return Ok(None) };
                let i = s.counter.expect("row counter");
                let a = s.read(out, s.cur);
                let a = s.push(Op::SetElt(a, vec![i, j], v));
                s.write(out, s.cur, a);
                Ok(Some(v))
            })
        })?;
        if r.is_none() {
            return Ok(None);
        }
        Ok(Some(self.read(out, self.cur)))
    }

    /// A new vector of `body` evaluated for each element of `iter` (bound to `slot`). Empty:
    /// `Vector{Any}` if `any` (T0's comprehensions), else of the element type.
    fn emit_map(&mut self, pat: &Pattern, iter: &Node, body: &Node, any: bool) -> IResult<Option<V>> {
        let Some((n, bind)) = self.iterate(pat, iter)? else { return Ok(None) };
        // a comprehension over a matrix is a matrix: left to the interpreter
        if let (true, false, Bind::Elt(_, over)) = (any, self.ad, bind) {
            self.push(Op::Check(Check::NotMatrix, over));
        }
        let arr = self.push(Op::NewVec { len: n, like: n, any });
        let (nb, ni) = (self.cur as usize, self.blocks[self.cur as usize].insts.len() - 1);
        // the vector being filled is a hidden variable, so the loop carries it like any other
        let hidden = self.nslots;
        self.nslots += 1;
        self.write(hidden, self.cur, arr);
        let one = self.lit(Lit::Int(1));
        let mut like = None;
        let r = self.emit_counted(one, Step::Const(1), n, bind, Some(body), &mut |s| {
            let Some(v) = s.emit(body, true)? else { return Ok(None) };
            like = Some(v);
            let a = s.read(hidden, s.cur);
            let i = s.counter.expect("comprehension counter");
            let a2 = s.push(Op::SetElt(a, vec![i], v));
            s.write(hidden, s.cur, a2);
            Ok(Some(v))
        })?;
        let Some(like) = like else { return bail("comprehension body does not return") };
        if let Op::NewVec { like: l, .. } = &mut self.blocks[nb].insts[ni].op {
            *l = like;
        }
        if r.is_none() {
            return Ok(None);
        }
        Ok(Some(self.read(hidden, self.cur)))
    }

    fn emit_if(&mut self, c: &Node, a: &Node, b: &Node, want: bool) -> IResult<Option<V>> {
        let Some(cv) = self.emit(c, true)? else { return Ok(None) };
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
            if let Some(x) = self.emit_branch(node, want)? {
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

    fn emit_andor(&mut self, a: &Node, b: &Node, is_and: bool, want: bool) -> IResult<Option<V>> {
        let Some(av) = self.emit(a, true)? else { return Ok(None) };
        if !want {
            // `c && f!(x)` as a statement: a conditional, its value unused (so the right side
            // need not be a Bool)
            let rhs = self.new_block();
            let merge = self.new_block();
            if is_and {
                self.br(av, rhs, vec![], merge, vec![]);
            } else {
                self.br(av, merge, vec![], rhs, vec![]);
            }
            self.seal(rhs);
            self.cur = rhs;
            if self.emit_branch(b, false)?.is_some() {
                self.jump(merge, vec![]);
            }
            self.seal(merge);
            self.cur = merge;
            return Ok(Some(self.nothing()));
        }
        let rhs = self.new_block();
        let merge = self.new_block();
        if !want {
            // `c && (x = y)` as a statement: the two sides need not have the same type
            if is_and {
                self.br(av, rhs, vec![], merge, vec![]);
            } else {
                self.br(av, merge, vec![], rhs, vec![]);
            }
            self.seal(rhs);
            self.cur = rhs;
            if self.emit_branch(b, false)?.is_some() {
                self.jump(merge, vec![]);
            }
            self.seal(merge);
            self.cur = merge;
            return Ok(Some(self.nothing()));
        }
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
        if let Some(bv) = self.emit_branch(b, true)? {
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
        let bodyb = self.new_block();
        let exit = self.new_block();
        if matches!(c, Node::Const(Value::Bool(true))) {
            // `while true`: leaves only by `break` (or `return`)
            self.jump(bodyb, vec![]);
        } else {
            let Some(cv) = self.emit(c, true)? else {
                self.seal(header);
                return Ok(None);
            };
            self.br(cv, bodyb, vec![], exit, vec![]);
        }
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
    /// `for_range`. `body` emits the loop body (`self.counter` is the counter meanwhile); `node`
    /// is its syntax, if any, for `plan_loop`.
    ///
    /// An innermost loop with step 1 may get a fast copy first (`plan_loop`): a guard computed
    /// once proves the array accesses of the body in bounds over the whole loop, and the copy,
    /// unrolled when the body is small, runs without bounds checks while at least `unroll`
    /// iterations remain. The ordinary loop then runs the rest (all of it if the guard fails),
    /// so errors are raised by the same iteration, with the same earlier effects, as in T0.
    ///
    /// A body that compares the loop variable with something fixed (`i == 1 ? n : i - 1`) may get
    /// another copy before that one, for the iterations between those (`emit_split_loop`).
    fn emit_counted(&mut self, a: V, step: Step, b: V, bind: Bind, node: Option<&Node>, body: &mut dyn FnMut(&mut Self) -> IResult<Option<V>>) -> IResult<Option<V>> {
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
        let over_len = matches!(step, Step::Const(1)) && self.is_op(a, |op| matches!(op, Op::Const(Lit::Int(1)))) && self.is_op(b, |op| matches!(op, Op::Len(_)));
        let exit = self.new_block();
        let mut start = a;
        let plan = match (step, node) {
            (Step::Const(1), Some(n)) => plan_loop(self.it, n, bind, self.ad),
            _ => None,
        };
        if let (Step::Const(1), Some(n), Bind::Counter(var)) = (step, node, bind) {
            if let Some(split) = plan_split(self.it, n, var, self.ad) {
                start = self.emit_split_loop(a, b, bind, &split, body)?;
            }
        }
        if let Some(plan) = plan {
            match self.emit_fast_loop(start, b, bind, &plan, exit, body)? {
                Some(s) => start = s,
                None => return self.finish_loop(exit),
            }
        }
        let header = self.new_block();
        let i = self.new_val(None);
        self.blocks[header as usize].params.push(i);
        if over_len {
            self.in_bounds.push((i, b));
        }
        self.jump(header, vec![start]);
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
        self.br(go, bodyb, vec![], exit, vec![]);
        self.seal(bodyb);
        self.cur = bodyb;
        self.bind_var(bind, i);
        self.loops.push((latch, exit));
        let saved = self.counter.replace(i);
        let r = body(self);
        self.counter = saved;
        self.loops.pop();
        if r?.is_some() {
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

    /// Bind the loop variable for the iteration whose counter is `i`.
    fn bind_var(&mut self, bind: Bind, i: V) {
        match bind {
            Bind::Counter(slot) => self.write(slot, self.cur, i),
            Bind::Offset(slot, start) => {
                let one = self.lit(Lit::Int(1));
                let k = self.push(Op::Bin(BinOp::Sub, i, one));
                let x = self.push(Op::Bin(BinOp::Add, start, k));
                self.write(slot, self.cur, x);
            }
            Bind::Elt(slot, arr) => {
                let x = self.push(Op::Elt(arr, vec![i]));
                self.write(slot, self.cur, x);
            }
            Bind::Slice(slot, m, all, col) => {
                let x = self.push(Op::Index(m, if col { vec![all, i] } else { vec![i, all] }));
                self.write(slot, self.cur, x);
            }
            Bind::Multi(k) => {
                for b in self.multi[k as usize].clone() {
                    self.bind_var(b, i);
                }
            }
        }
    }

    /// The iterations of the counted loop `a:b` up to and including those in which every
    /// comparison in `split.cuts` has the result decided for it: first the ones before them, in
    /// an ordinary loop, then those themselves in a fast copy without the comparisons. Returns
    /// the counter at which the loop continues: `a`, if fewer than half of the iterations are
    /// such, or what the variable is compared with is no Int.
    fn emit_split_loop(&mut self, a: V, b: V, bind: Bind, split: &Split<'_>, body: &mut dyn FnMut(&mut Self) -> IResult<Option<V>>) -> IResult<V> {
        let (mut lo, mut hi) = (a, b);
        // within 2^61 of zero nothing below overflows
        let (least, most) = (self.lit(Lit::Int(-(1 << 61))), self.lit(Lit::Int(1 << 61)));
        let one = self.lit(Lit::Int(1));
        let mut ok = self.push(Op::Bin(BinOp::Gt, a, least));
        let c = self.push(Op::Bin(BinOp::Lt, b, most));
        ok = self.push(Op::And(ok, c));
        for cut in &split.cuts {
            let Some(x) = self.emit(cut.with, true)? else { return bail("loop bound") };
            let x = self.push(Op::Cut(x));
            let c = self.push(Op::Bin(BinOp::Gt, x, least));
            ok = self.push(Op::And(ok, c));
            let c = self.push(Op::Bin(BinOp::Lt, x, most));
            ok = self.push(Op::And(ok, c));
            let k = self.lit(Lit::Int(cut.add));
            let x = self.push(Op::Bin(BinOp::Add, x, k));
            // the new bounds, if x is what decides them
            let (from, to) = match cut.keep {
                Keep::From => (Some(x), None),
                Keep::To => (None, Some(x)),
                Keep::Except => {
                    // the longer side of x
                    let (l, r) = (self.push(Op::Bin(BinOp::Sub, x, a)), self.push(Op::Bin(BinOp::Sub, b, x)));
                    let right = self.push(Op::Bin(BinOp::Lt, l, r));
                    let (next, last) = (self.push(Op::Bin(BinOp::Add, x, one)), self.push(Op::Bin(BinOp::Sub, x, one)));
                    (Some(self.push(Op::Select(right, next, lo))), Some(self.push(Op::Select(right, hi, last))))
                }
            };
            if let Some(x) = from {
                let c = self.push(Op::Bin(BinOp::Gt, x, lo));
                lo = self.push(Op::Select(c, x, lo));
            }
            if let Some(x) = to {
                let c = self.push(Op::Bin(BinOp::Lt, x, hi));
                hi = self.push(Op::Select(c, x, hi));
            }
        }
        let kept = self.push(Op::Bin(BinOp::Sub, hi, lo));
        let all = self.push(Op::Bin(BinOp::Sub, b, a));
        let twice = self.push(Op::Bin(BinOp::Add, kept, kept));
        let c = self.push(Op::Bin(BinOp::Ge, twice, all));
        ok = self.push(Op::And(ok, c));
        let few = self.lit(Lit::Int(split.plan.unroll as i64));
        let c = self.push(Op::Bin(BinOp::Ge, kept, few));
        ok = self.push(Op::And(ok, c));

        let inner = self.new_block();
        let after = self.new_block();
        let at = self.new_val(None);
        self.blocks[after as usize].params.push(at);
        self.br(ok, inner, vec![], after, vec![a]);
        self.seal(inner);
        self.cur = inner;
        let before = self.push(Op::Bin(BinOp::Sub, lo, one));
        self.emit_counted(a, Step::Const(1), before, bind, None, body)?;
        let exit = self.new_block();
        self.decided.extend(split.decided.iter().map(|(n, x)| (*n, *x)));
        let r = self.emit_fast_loop(lo, hi, bind, &split.plan, exit, body);
        split.decided.keys().for_each(|n| {
            self.decided.remove(n);
        });
        self.seal(exit);
        // (nothing jumps to `exit`: a body with `break` is not split)
        self.blocks[exit as usize].term = Some(Term::Unreachable);
        if let Some(next) = r? {
            self.jump(after, vec![next]);
        }
        self.seal(after);
        self.cur = after;
        Ok(at)
    }

    /// The fast copy of a counted loop `a:b` (see `emit_counted`). Returns the counter at which
    /// the ordinary loop continues (`None`: control does not continue).
    fn emit_fast_loop(&mut self, a: V, b: V, bind: Bind, plan: &Plan, exit: B, body: &mut dyn FnMut(&mut Self) -> IResult<Option<V>>) -> IResult<Option<V>> {
        let u = plan.unroll;
        // range of the loop variable over the loop (an empty loop may fail the guard: harmless)
        let (vlo, vhi) = match bind {
            Bind::Counter(_) => (a, b),
            Bind::Offset(_, s) => {
                let one = self.lit(Lit::Int(1));
                let lo = self.push(Op::Bin(BinOp::Sub, a, one));
                let lo = self.push(Op::Bin(BinOp::Add, s, lo));
                let hi = self.push(Op::Bin(BinOp::Sub, b, one));
                let hi = self.push(Op::Bin(BinOp::Add, s, hi));
                (lo, hi)
            }
            Bind::Multi(_) | Bind::Slice(..) => unreachable!("no plan for several variables"),
            Bind::Elt(..) => (a, b),
        };
        // the fast copy runs while i <= lim, so its last iteration's i + u - 1 <= b
        let lim = if u > 1 {
            let k = self.lit(Lit::Int(u as i64 - 1));
            self.push(Op::Bin(BinOp::Sub, b, k))
        } else {
            b
        };
        let mut ok = self.push(Op::Bin(BinOp::Le, lim, b));
        let mut seen: Vec<(Base, &Vec<Form>)> = Vec::new();
        for (_, slot, forms) in &plan.proven {
            if seen.contains(&(*slot, forms)) {
                continue;
            }
            seen.push((*slot, forms));
            let arr = match *slot {
                Base::Local(s) => self.read(s, self.cur),
                Base::Global(g) => match self.emit(&Node::Global(g), true)? {
                    Some(x) => x,
                    None => return bail("global"),
                },
            };
            let mut ranges = Vec::new();
            for f in forms.iter() {
                ranges.push(match *f {
                    Form::Var(c) if c == 0 => (vlo, vhi),
                    Form::Var(c) => {
                        let k = self.lit(Lit::Int(c));
                        (self.push(Op::Bin(BinOp::Add, vlo, k)), self.push(Op::Bin(BinOp::Add, vhi, k)))
                    }
                    Form::Inv(t) => {
                        let x = self.read(t, self.cur);
                        (x, x)
                    }
                    Form::Const(c) => {
                        let x = self.lit(Lit::Int(c));
                        (x, x)
                    }
                });
            }
            let g = self.push(Op::InBounds(arr, ranges));
            ok = self.push(Op::And(ok, g));
        }
        // rotated: tested before the first trip and after each, one branch per trip
        let first = self.push(Op::Bin(BinOp::Le, a, lim));
        let ok = self.push(Op::And(ok, first));
        let fb = self.new_block();
        let fi = self.new_val(None);
        self.blocks[fb as usize].params.push(fi);
        let fexit = self.new_block();
        let fo = self.new_val(None);
        self.blocks[fexit as usize].params.push(fo);
        let flatch = self.new_block();
        self.br(ok, fb, vec![a], fexit, vec![a]);
        self.cur = fb;
        self.loops.push((flatch, exit));
        for (p, ..) in &plan.proven {
            self.unchecked.insert(*p);
        }
        let saved = self.counter;
        let mut bounds = vec![self.var.len() as V];
        let mut r = Ok(Some(fi));
        for k in 0..u {
            // `fi + 0` too when unrolled: the copies stay instruction for instruction alike (SIMD)
            let ik = if u == 1 {
                fi
            } else {
                let kv = self.lit(Lit::Int(k as i64));
                self.push(Op::Bin(BinOp::Add, fi, kv))
            };
            self.bind_var(bind, ik);
            self.counter = Some(ik);
            r = body(self);
            bounds.push(self.var.len() as V);
            if !matches!(r, Ok(Some(_))) {
                break;
            }
        }
        self.counter = saved;
        for (p, ..) in &plan.proven {
            self.unchecked.remove(p);
        }
        self.loops.pop();
        let straight = self.cur == fb;
        if r?.is_some() {
            self.jump(flatch, vec![]);
            if u > 1 && straight {
                self.unrolled.push(Unrolled { block: fb, bounds });
            }
        }
        self.seal(flatch);
        self.cur = flatch;
        let uv = self.lit(Lit::Int(u as i64));
        let next = self.push(Op::Bin(BinOp::Add, fi, uv));
        let go = self.push(Op::Bin(BinOp::Le, next, lim));
        self.br(go, fb, vec![next], fexit, vec![next]);
        self.seal(fb);
        self.seal(fexit);
        self.cur = fexit;
        Ok(Some(fo))
    }

    /// `for (a, b) in ((x, y), (z, w))`: the body once for each element, as they may differ in
    /// type.
    fn emit_each(&mut self, pat: &Pattern, xs: &[Arg], body: &Node) -> IResult<Option<V>> {
        let Some(vals) = self.emit_args(xs)? else { return Ok(None) };
        let exit = self.new_block();
        let saved = self.counter.take();
        for x in vals {
            self.unpack(pat, x);
            let next = self.new_block();
            self.loops.push((next, exit));
            let r = self.emit(body, false);
            self.loops.pop();
            if r?.is_some() {
                self.jump(next, vec![]);
            }
            self.seal(next);
            self.cur = next;
            if self.preds[next as usize].is_empty() {
                self.counter = saved;
                return self.finish_loop(exit);
            }
        }
        self.counter = saved;
        self.jump(exit, vec![]);
        self.finish_loop(exit)
    }

    /// Assign the parts of `x` to the variables of a pattern.
    fn unpack(&mut self, pat: &Pattern, x: V) {
        match pat {
            Pattern::Slot(s) => self.write(*s, self.cur, x),
            Pattern::Tuple(ps) => {
                for (i, p) in ps.iter().enumerate() {
                    let part = self.push(Op::Part(x, i as u32));
                    self.unpack(p, part);
                }
            }
        }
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
        let Builder { lam, mut blocks, var, ncalls, calls_user, undefs, in_bounds, unrolled, globals, prelude, asserts, inout, first_out, callees, .. } = self;
        blocks[0].insts.splice(0..0, prelude);
        let nvals = var.len();
        let nparams = blocks[0].params.len();
        let mut f = Func {
            name: lam.name.clone(),
            blocks: Vec::new(),
            nvals: nvals as u32,
            nparams,
            rpo: Vec::new(),
            var,
            inlined: Vec::new(),
            ncalls,
            updated: vec![false; nparams],
            calls_user,
            inout: first_out,
            inout_more: inout & !1,
            unrolled,
            asserts,
            globals: globals.unwrap_or_default().into_iter().map(|(g, _)| g).collect(),
        };
        std::mem::swap(&mut f.blocks, &mut blocks);
        f.compute_rpo();
        let rpo = f.rpo.clone();
        let blocks = &mut f.blocks;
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
                let inc = incoming(blocks, b);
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
                    // a parameter with no other input is never defined: keep it, as undef
                    if let (true, Some(w)) = (trivial, same) {
                        alias[p as usize] = w;
                        removed[p as usize] = true;
                        changed = true;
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
                if let Op::NewVec { like, .. } = &mut inst.op {
                    *like = res(&alias, *like);
                }
                inst.x0 = inst.x0.map(|v| res(&alias, v));
            }
            if let Some(t) = &mut blk.term {
                t.map_uses(&mut |v| res(&alias, v));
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
        for (v, _) in &mut f.asserts {
            *v = res(&alias, *v);
        }
        if callees.iter().any(|(v, p)| res(&alias, *v) != *p) {
            return bail("in-out call of a parameter that is assigned another function");
        }
        check_defined(&f, &undefs)?;
        // `a[i]` with `i` counting over `1:length(a)` (the same array value): no bounds check
        let mut len_of: HashMap<V, V> = HashMap::new();
        for blk in &f.blocks {
            for inst in &blk.insts {
                if let Op::Len(a) = inst.op {
                    len_of.insert(inst.dst, a);
                }
            }
        }
        let safe: Vec<(V, V)> = in_bounds.iter().filter_map(|(i, n)| len_of.get(&res(&alias, *n)).map(|a| (res(&alias, *i), *a))).collect();
        for blk in &mut f.blocks {
            for inst in &mut blk.insts {
                if let Op::Index(a, idx) = &inst.op {
                    if idx.len() == 1 && safe.contains(&(idx[0], *a)) {
                        inst.op = Op::Elt(*a, vec![idx[0]]);
                    }
                }
            }
        }
        f.updated = updated_params(&f);
        Ok(f)
    }
}

// ----------------------------------------------------------------------------- loop planning

/// An index expression whose range over a loop is known before the loop runs.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    /// The loop variable plus a constant.
    Var(i64),
    /// A variable the loop does not assign.
    Inv(u32),
    Const(i64),
}

/// The array of an indexing expression: a variable, or a constant global.
#[derive(Clone, Copy, PartialEq)]
enum Base {
    Local(u32),
    Global(u32),
}

/// The fast copy of an innermost counted loop (`Builder::emit_fast_loop`).
struct Plan {
    /// `Index`/`SetIndex` nodes the guard proves in bounds: (node, array, index forms).
    proven: Vec<(*const Node, Base, Vec<Form>)>,
    /// Iterations per trip through the copy.
    unroll: usize,
}

/// Where a comparison of the loop variable stops having the result decided for it.
struct Cut<'n> {
    /// The other operand, which the loop does not change, and what to add to it.
    with: &'n Node,
    add: i64,
    keep: Keep,
}

/// The iterations of a loop in which a comparison has the result decided for it: those from the
/// cut on, up to it, or on one side of it.
#[derive(Clone, Copy)]
enum Keep {
    From,
    To,
    Except,
}

/// A copy of a counted loop for the iterations in which comparisons of the loop variable have known
/// results (`Builder::emit_split_loop`).
struct Split<'n> {
    cuts: Vec<Cut<'n>>,
    decided: HashMap<*const Node, bool>,
    plan: Plan,
}

/// The condition's value, if the comparisons in it with a known result decide it.
fn decided(c: &Node, known: &HashMap<*const Node, bool>) -> Option<bool> {
    if known.is_empty() {
        return None;
    }
    match c {
        Node::Bin(..) => known.get(&(c as *const Node)).copied(),
        Node::Not(a) => decided(a, known).map(|x| !x),
        Node::And(a, b) => match (decided(a, known), decided(b, known)) {
            (Some(false), _) => Some(false),
            (Some(true), x) => x,
            _ => None,
        },
        Node::Or(a, b) => match (decided(a, known), decided(b, known)) {
            (Some(true), _) => Some(true),
            (Some(false), x) => x,
            _ => None,
        },
        _ => None,
    }
}

/// Syntax nodes an unrolled body may have in all its copies (bounds compile time): the factor
/// is the largest of 8, 4, 2 within it. Small bodies get 8 copies: per-trip overhead matters
/// most for them, and SIMD code pairs copies.
const UNROLL_BUDGET: usize = 96;
/// The same for a pair of copies of straight-line code, which SIMD code may make into one (not in
/// derivative code, which has none).
const PAIR_BUDGET: usize = 240;

fn unroll_by(nodes: usize, branches: bool) -> usize {
    match [8, 4, 2].into_iter().find(|u| u * nodes <= UNROLL_BUDGET) {
        Some(u) => u,
        None if !branches && 2 * nodes <= PAIR_BUDGET => 2,
        None => 1,
    }
}

/// Builtins compiled inline (`infer::intrinsic`): calls of them do not stop unrolling.
const CHEAP_CALLS: &[&str] = &["sqrt", "abs", "abs2", "length", "lastindex", "size", "float", "Float64", "iseven", "isodd", "min", "max"];

/// What a loop body does, from its syntax.
#[derive(Default)]
struct Scan<'n> {
    /// Calls of user functions or builtins other than the few compiled inline (`CHEAP_CALLS`):
    /// they dominate the body's time, so unrolling it only costs compile time.
    calls: bool,
    /// Variables assigned (an indexed assignment `x[i] = v` does not count: it keeps the length).
    assigned: HashSet<u32>,
    /// Nested loops, closures, `try`, ...: no plan.
    complex: bool,
    jumps: bool,
    branches: bool,
    nodes: usize,
    /// (node, array variable, index nodes) of `x[...]` and `x[...] = v` with `x` a variable.
    accesses: Vec<(&'n Node, Base, Vec<&'n Node>)>,
    /// To tell whether a callee is one of `CHEAP_CALLS`.
    it: Option<&'n Interp>,
    /// Comparisons with a known result: code they rule out is not looked at.
    decided: Option<&'n HashMap<*const Node, bool>>,
    /// `Bin` nodes.
    bins: Vec<&'n Node>,
}

fn scan_lvalue(l: &LValue, s: &mut Scan<'_>) {
    match l {
        LValue::Local(v) => {
            s.assigned.insert(*v);
        }
        LValue::Global(_) => {}
    }
}

fn scan<'n>(n: &'n Node, s: &mut Scan<'n>) {
    use Node::*;
    fn args<'n>(xs: &'n [Arg], s: &mut Scan<'n>) {
        xs.iter().for_each(|a| scan(&a.node, s));
    }
    if let Some(known) = s.decided {
        match n {
            If(c, a, b) => {
                if let Some(x) = decided(c, known) {
                    return scan(if x { a } else { b }, s);
                }
            }
            And(a, b) | Or(a, b) => {
                if let Some(x) = decided(a, known) {
                    return if x == matches!(n, And(..)) { scan(b, s) } else { s.nodes += 1 };
                }
            }
            Bin(..) if known.contains_key(&(n as *const Node)) => {
                s.nodes += 1;
                return;
            }
            _ => {}
        }
    }
    s.nodes += 1;
    if let Bin(..) = n {
        s.bins.push(n);
    }
    match n {
        Const(_) | Local(_) | Global(_) | Line(_) | NewStruct(..) | TypeVal(_) => {}
        SelfClosure | SiblingClosure(..) => s.complex = true,
        SetLocal(v, x) => {
            s.assigned.insert(*v);
            scan(x, s);
        }
        SetGlobal(_, x) | Not(x) | Return(x) | Neg(_, x) | GetField(x, ..) | TypeAssert(x, ..) | Assert(x, _) | Show(_, x) => scan(x, s),
        Block(xs) | HCat(xs) | StrCat(xs) => xs.iter().for_each(|x| scan(x, s)),
        If(a, b, c) => {
            s.branches = true;
            scan(a, s);
            scan(b, s);
            scan(c, s);
        }
        And(a, b) | Or(a, b) | Bin(_, _, a, b) => {
            s.branches |= !matches!(n, Bin(..));
            scan(a, s);
            scan(b, s);
        }
        Break | Continue => s.jumps = true,
        Call { f, args: xs, kw, .. } => {
            if s.it.is_none_or(|it| !is_cheap(it, f)) {
                s.calls = true;
            }
            scan(f, s);
            args(xs, s);
            kw.iter().for_each(|(_, x)| scan(x, s));
        }
        CallInout { f, args: xs, kw, places, after } => {
            s.calls = true;
            places.iter().for_each(|p| scan_lvalue(&p.lv, s));
            scan(f, s);
            args(xs, s);
            kw.iter().for_each(|(_, x)| scan(x, s));
            after.iter().for_each(|(_, x)| scan(x, s));
        }
        Tuple(xs) | Vect(xs) => args(xs, s),
        NamedTuple(_, xs) => xs.iter().for_each(|x| scan(x, s)),
        VCat(rows) => rows.iter().flatten().for_each(|x| scan(x, s)),
        TypedVect(t, xs) => {
            scan(t, s);
            xs.iter().for_each(|x| scan(x, s));
        }
        Index(base, idx) => {
            scan(base, s);
            idx.iter().for_each(|x| scan(x, s));
            match **base {
                Local(v) => s.accesses.push((n, Base::Local(v), idx.iter().collect())),
                Global(g) => s.accesses.push((n, Base::Global(g), idx.iter().collect())),
                _ => {}
            }
        }
        SetIndex { target, idx, val, broadcast } => {
            scan(val, s);
            idx.iter().for_each(|x| scan(x, s));
            match target {
                LValue::Local(v) if !*broadcast => s.accesses.push((n, Base::Local(*v), idx.iter().collect())),
                LValue::Local(v) => {
                    s.assigned.insert(*v);
                }
                LValue::Global(_) => {}
            }
        }
        SetField { obj, val, .. } => {
            scan(obj, s);
            scan(val, s);
        }
        Broadcast { f, args: xs, kw, .. } => {
            s.calls = true;
            scan(f, s);
            xs.iter().for_each(|x| scan(x, s));
            kw.iter().for_each(|(_, x)| scan(x, s));
        }
        BroadcastAssign { target, val } => {
            scan_lvalue(target, s);
            scan(val, s);
        }
        Destructure { targets, val } => {
            targets.iter().for_each(|t| scan_lvalue(t, s));
            scan(val, s);
        }
        Release(_, x) => scan(x, s),
        While(..) | ForRange { .. } | ForIter { .. } | Comprehension { .. } | MakeClosure { .. } | Try { .. } | Measure(..) | Bench { .. } | CodeIr { .. } | SetPath { .. } | CCall(_) => s.complex = true,
    }
}

/// The index node's range over the loop, if known (`var`: the loop variable, when it counts).
fn index_form(n: &Node, var: Option<u32>, s: &Scan<'_>) -> Option<Form> {
    use Node::*;
    let is_var = |n: &Node| matches!(n, Local(v) if Some(*v) == var);
    match n {
        Local(v) if Some(*v) == var => Some(Form::Var(0)),
        Local(v) if !s.assigned.contains(v) => Some(Form::Inv(*v)),
        Const(Value::Int(c)) => Some(Form::Const(*c)),
        Bin(BinOp::Add, _, a, b) => match (&**a, &**b) {
            (x, Const(Value::Int(c))) | (Const(Value::Int(c)), x) if is_var(x) => Some(Form::Var(*c)),
            _ => None,
        },
        Bin(BinOp::Sub, _, a, b) => match (&**a, &**b) {
            (x, Const(Value::Int(c))) if is_var(x) && *c != i64::MIN => Some(Form::Var(-*c)),
            _ => None,
        },
        _ => None,
    }
}

fn is_cheap(it: &Interp, f: &Node) -> bool {
    match callee_value(it, f) {
        Some(Value::Func(fid)) => {
            let func = &it.fns[fid as usize];
            plain(it, func) && CHEAP_CALLS.contains(&&*func.name)
        }
        Some(Value::Type(t)) => matches!(*t, Type::Float64),
        _ => false,
    }
}

/// A single expression, without the line numbers around it.
fn alone(n: &Node) -> &Node {
    if let Node::Block(xs) = n {
        let mut real = xs.iter().filter(|x| !matches!(x, Node::Line(_)));
        if let (Some(x), None) = (real.next(), real.next()) {
            return alone(x);
        }
    }
    n
}

/// Plan the copy of the loop `for var in a:b` in which comparisons of `var` with something fixed
/// are decided. Which way is a guess that the guard checks (`emit_split_loop`): `i == x` is false
/// in most iterations, a constant is near the start of the range, and a variable near its end.
fn plan_split<'n>(it: &'n Interp, body: &'n Node, var: u32, ad: bool) -> Option<Split<'n>> {
    let mut all = Scan { it: Some(it), ..Scan::default() };
    scan(body, &mut all);
    if all.complex || all.jumps || all.bins.is_empty() || all.assigned.contains(&var) {
        return None;
    }
    // what a comparison may be with: nothing the loop changes, and nothing that raises an error
    fn fixed(it: &Interp, n: &Node, var: u32, s: &Scan<'_>) -> bool {
        match n {
            Node::Const(Value::Int(_)) => true,
            Node::Local(v) => *v != var && !s.assigned.contains(v),
            Node::Bin(BinOp::Add | BinOp::Sub, _, a, b) => fixed(it, a, var, s) && fixed(it, b, var, s),
            n => length_arg(it, n).is_some_and(|a| matches!(a, Node::Local(v) if *v != var && !s.assigned.contains(v))),
        }
    }
    let (none, unknown) = (HashMap::new(), HashMap::new());
    let (mut cuts, mut known) = (Vec::new(), HashMap::new());
    for n in &all.bins {
        let Node::Bin(op, _, x, y) = n else { continue };
        let shift = |x: &Node| match form_of(x, Some(var), &all.assigned, &none, &unknown) {
            Some(Form::Var(c)) if c.abs() < 1 << 31 => Some(c),
            _ => None,
        };
        let (c, with, op) = match (shift(x), shift(y)) {
            (Some(c), None) if fixed(it, y, var, &all) => (c, &**y, *op),
            (None, Some(c)) if fixed(it, x, var, &all) => {
                let flipped = match op {
                    BinOp::Lt => BinOp::Gt,
                    BinOp::Le => BinOp::Ge,
                    BinOp::Gt => BinOp::Lt,
                    BinOp::Ge => BinOp::Le,
                    o => *o,
                };
                (c, &**x, flipped)
            }
            _ => continue,
        };
        // var + c op with
        let early = matches!(with, Node::Const(_));
        let (value, keep, add) = match op {
            BinOp::Eq => (false, Keep::Except, -c),
            BinOp::Ne => (true, Keep::Except, -c),
            BinOp::Lt if early => (false, Keep::From, -c),
            BinOp::Lt => (true, Keep::To, -c - 1),
            BinOp::Le if early => (false, Keep::From, 1 - c),
            BinOp::Le => (true, Keep::To, -c),
            BinOp::Gt if early => (true, Keep::From, 1 - c),
            BinOp::Gt => (false, Keep::To, -c),
            BinOp::Ge if early => (true, Keep::From, -c),
            BinOp::Ge => (false, Keep::To, -c - 1),
            _ => continue,
        };
        cuts.push(Cut { with, add, keep });
        known.insert(*n as *const Node, value);
    }
    if cuts.is_empty() || cuts.len() > 6 {
        return None;
    }
    // what is left of the body: straight-line code, statement by statement, with the variables
    // that are the loop variable plus a constant
    let mut stmts = Vec::new();
    fn flatten<'n>(n: &'n Node, known: &HashMap<*const Node, bool>, out: &mut Vec<&'n Node>) {
        match n {
            Node::Block(xs) => xs.iter().for_each(|x| flatten(x, known, out)),
            Node::If(c, a, b) if decided(c, known).is_some() => flatten(if decided(c, known) == Some(true) { a } else { b }, known, out),
            n => out.push(n),
        }
    }
    flatten(body, &known, &mut stmts);
    let mut locals: HashMap<u32, Form> = HashMap::new();
    let (mut proven, mut nodes, mut branches) = (Vec::new(), 0, false);
    for n in stmts {
        let mut s = Scan { it: Some(it), decided: Some(&known), ..Scan::default() };
        scan(n, &mut s);
        if s.calls {
            return None;
        }
        nodes += s.nodes;
        branches |= s.branches;
        locals.retain(|v, _| !s.assigned.contains(v));
        for (node, arr, idx) in &s.accesses {
            let fixed = match arr {
                Base::Local(v) => !all.assigned.contains(v),
                Base::Global(g) => it.global_const[*g as usize] && matches!(it.globals[*g as usize], Value::Arr(_)),
            };
            if !fixed || idx.is_empty() || idx.len() > 2 {
                continue;
            }
            let forms: Option<Vec<Form>> = idx.iter().map(|x| form_of(x, Some(var), &all.assigned, &locals, &known)).collect();
            if let Some(forms) = forms {
                proven.push((*node as *const Node, *arr, forms));
            }
        }
        if let Node::SetLocal(v, x) = n {
            if let Some(f) = form_of(x, Some(var), &all.assigned, &locals, &known) {
                locals.insert(*v, f);
            }
        }
    }
    let unroll = unroll_by(nodes, branches || ad);
    if proven.is_empty() && unroll == 1 {
        return None;
    }
    Some(Split { cuts, decided: known, plan: Plan { proven, unroll } })
}

/// `index_form` in the split copy of a loop: conditions are decided, and `locals` have known forms.
fn form_of(n: &Node, var: Option<u32>, assigned: &HashSet<u32>, locals: &HashMap<u32, Form>, known: &HashMap<*const Node, bool>) -> Option<Form> {
    use Node::*;
    let of = |n: &Node| form_of(n, var, assigned, locals, known);
    match alone(n) {
        Local(v) if Some(*v) == var => Some(Form::Var(0)),
        Local(v) if !assigned.contains(v) => Some(Form::Inv(*v)),
        Local(v) => locals.get(v).copied(),
        Const(Value::Int(c)) => Some(Form::Const(*c)),
        If(c, a, b) => of(if decided(c, known)? { a } else { b }),
        Bin(BinOp::Add, _, a, b) => match (of(a)?, of(b)?) {
            (Form::Var(x), Form::Const(y)) | (Form::Const(x), Form::Var(y)) => x.checked_add(y).map(Form::Var),
            (Form::Const(x), Form::Const(y)) => x.checked_add(y).map(Form::Const),
            _ => None,
        },
        Bin(BinOp::Sub, _, a, b) => match (of(a)?, of(b)?) {
            (Form::Var(x), Form::Const(y)) => x.checked_sub(y).map(Form::Var),
            (Form::Const(x), Form::Const(y)) => x.checked_sub(y).map(Form::Const),
            _ => None,
        },
        _ => None,
    }
}

/// Plan the fast copy of a counted loop with step 1 over `body`, if it is worth one: the body
/// has array accesses the guard can prove, or is small enough to unroll.
fn plan_loop(it: &Interp, body: &Node, bind: Bind, ad: bool) -> Option<Plan> {
    let mut s = Scan { it: Some(it), ..Scan::default() };
    scan(body, &mut s);
    if s.complex || matches!(bind, Bind::Multi(_) | Bind::Slice(..)) {
        return None;
    }
    let var = match bind {
        Bind::Counter(v) | Bind::Offset(v, _) if !s.assigned.contains(&v) => Some(v),
        Bind::Counter(v) | Bind::Offset(v, _) | Bind::Elt(v, _) => {
            // the loop variable takes a new value each iteration: not invariant
            s.assigned.insert(v);
            None
        }
        Bind::Multi(_) | Bind::Slice(..) => None,
    };
    let mut proven = Vec::new();
    for (node, arr, idx) in &s.accesses {
        // only indexed assignment may change the array, and it keeps its length
        let fixed = match arr {
            Base::Local(v) => !s.assigned.contains(v),
            Base::Global(g) => it.global_const[*g as usize] && matches!(it.globals[*g as usize], Value::Arr(_)),
        };
        if !fixed || idx.is_empty() || idx.len() > 2 {
            continue;
        }
        let forms: Option<Vec<Form>> = idx.iter().map(|x| index_form(x, var, &s)).collect();
        if let Some(forms) = forms {
            proven.push((*node as *const Node, *arr, forms));
        }
    }
    let unroll = if s.jumps || s.calls { 1 } else { unroll_by(s.nodes, s.branches || ad) };
    if proven.is_empty() && unroll == 1 {
        return None;
    }
    Some(Plan { proven, unroll })
}

/// The node is a constant type (`Int`, `Float64`, ...)?
/// Is the built-in `f` what it was: no methods, or only the standard library's own for tables and
/// sparse matrices, which no compiled code holds?
pub(crate) fn plain(it: &Interp, f: &tuar_vm::interp::Function) -> bool {
    f.methods.iter().all(|m| {
        m.sig.iter().any(|t| {
            let n = it.types.type_name(t);
            n.starts_with("DataFrame") || n.starts_with("SparseMatrixCSC") || n.starts_with("_Ragged") || n.starts_with("_Tuples")
        })
    })
}

fn const_type(it: &Interp, n: &Node) -> Option<Type> {
    match callee_value(it, n)? {
        Value::Type(t) => Some((*t).clone()),
        _ => None,
    }
}

/// `length(a)` with the built-in `length`: its operand.
fn length_arg<'n>(it: &Interp, n: &'n Node) -> Option<&'n Node> {
    if let Node::Call { f, args, kw, .. } = n {
        if let (Some(Value::Func(fid)), [a], true) = (callee_value(it, f), &args[..], kw.is_empty()) {
            let func = &it.fns[fid as usize];
            if &*func.name == "length" && plain(it, func) && !a.splat {
                return Some(&a.node);
            }
        }
    }
    None
}

/// `a:b` with the built-in `:`: its two operands.
fn colon_args<'n>(it: &Interp, n: &'n Node) -> Option<[&'n Node; 2]> {
    if let Node::Call { f, args, kw, .. } = n {
        if let (Some(Value::Func(fid)), [a, b], true) = (callee_value(it, f), &args[..], kw.is_empty()) {
            let func = &it.fns[fid as usize];
            if &*func.name == ":" && plain(it, func) && !a.splat && !b.splat {
                return Some([&a.node, &b.node]);
            }
        }
    }
    None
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
            if let Some(x) = inst.x0 {
                used(x)?;
            }
        }
        for v in f.term(b).uses() {
            used(v)?;
        }
    }
    Ok(())
}

/// Union-find over values.
pub struct Classes(Vec<V>);

impl Classes {
    /// Buffer classes: values connected by in-place updates, in-out calls (argument and final
    /// value), copy-on-write checks, type assertions and block arguments.
    pub fn of(f: &Func) -> Classes {
        let mut c = Classes((0..f.nvals).collect());
        let mut call_args: HashMap<V, &[V]> = HashMap::new();
        for &b in &f.rpo {
            for inst in &f.blocks[b as usize].insts {
                match &inst.op {
                    Op::SetIndex(a, ..) | Op::SetElt(a, ..) | Op::TypeAssert(a, _) | Op::Unique(a) | Op::Part(a, _) => c.union(*a, inst.dst),
                    // a tuple shares its arrays' buffers
                    Op::MkTuple(xs) | Op::MkNamed(_, xs) | Op::MkClosure(_, xs) => xs.iter().for_each(|x| c.union(*x, inst.dst)),
                    // `x .= v` writes the buffer of `x`
                    Op::Call { name, args, .. } if &**name == "_bassign" => c.union(args[1], inst.dst),
                    Op::Call { args, inout: true, .. } | Op::CallVal { args, inout: true, .. } => {
                        call_args.insert(inst.dst, args);
                    }
                    Op::Final(call) => {
                        if let Some(a) = call_args.get(call) {
                            c.union(a[0], inst.dst);
                        }
                    }
                    Op::FinalAt(call, k) => {
                        if let Some(a) = call_args.get(call) {
                            c.union(a[*k as usize], inst.dst);
                        }
                    }
                    _ => {}
                }
            }
            for e in f.term(b).edges() {
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    c.union(*p, *a);
                }
            }
        }
        c
    }
    pub fn find(&mut self, mut v: V) -> V {
        while self.0[v as usize] != v {
            self.0[v as usize] = self.0[self.0[v as usize] as usize];
            v = self.0[v as usize];
        }
        v
    }
    fn union(&mut self, a: V, b: V) {
        let (a, b) = (self.find(a), self.find(b));
        self.0[a as usize] = b;
    }
}

/// Parameters whose buffer class is updated in place or passed to an in-out call.
pub fn updated_params(f: &Func) -> Vec<bool> {
    let mut c = Classes::of(f);
    let mut upd = std::collections::HashSet::new();
    for &b in &f.rpo {
        let mut args_of: HashMap<V, &[V]> = HashMap::new();
        for inst in &f.blocks[b as usize].insts {
            let a = match &inst.op {
                Op::Call { args, inout: true, .. } => {
                    args_of.insert(inst.dst, args);
                    Some(args[0])
                }
                Op::CallVal { args, inout: true, .. } => {
                    args_of.insert(inst.dst, args);
                    None
                }
                Op::FinalAt(call, k) => args_of.get(call).map(|a| a[*k as usize]),
                Op::Call { name, args, .. } if &**name == "_bassign" => Some(args[1]),
                op => op.updates(),
            };
            if let Some(a) = a {
                upd.insert(c.find(a));
            }
        }
    }
    let params = f.blocks[0].params.clone();
    params.iter().map(|p| upd.contains(&c.find(*p))).collect()
}
