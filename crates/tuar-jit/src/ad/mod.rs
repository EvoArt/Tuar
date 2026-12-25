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
mod active;
mod joins;
mod objects;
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
use tuar_vm::value::{Sym, Type, Value};
use rules::E;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;

/// In the reason a derivative failed: `ignore_derivatives` is to be given a struct of the data, which
/// `AdForm::Whole` passes.
pub const NEEDS_WHOLE: &str = "`ignore_derivatives` needs the data whole";

/// Rounds of inlining before giving up (a recursive function never runs out of calls).
const MAX_ROUNDS: usize = 200;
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
    objects::check_data(it, &flat)?;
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

/// Adjoints start at 0 and most get one contribution, scaled by 1 for the result's: `0 + x`,
/// `1 * x` and `-(-x)` are `x` (but for the sign of a zero).
fn fold_adjoints(mut f: Func, float: &dyn Fn(V) -> bool) -> Func {
    let mut lits: HashMap<V, f64> = HashMap::new();
    let mut negs: HashMap<V, V> = HashMap::new();
    let mut subst: HashMap<V, V> = HashMap::new();
    f.compute_rpo();
    for b in f.rpo.clone() {
        f.blocks[b as usize].insts.retain_mut(|i| {
            let res = |mut v: V| {
                while let Some(w) = subst.get(&v) {
                    v = *w;
                }
                v
            };
            let is = |v: V, x: f64| lits.get(&v) == Some(&x);
            let to = match &i.op {
                Op::Const(Lit::Float(x)) => {
                    lits.insert(i.dst, *x);
                    None
                }
                Op::Bin(BinOp::Add, a, b) if is(res(*a), 0.0) => Some(res(*b)),
                Op::Bin(BinOp::Add | BinOp::Sub, a, b) if is(res(*b), 0.0) => Some(res(*a)),
                Op::Bin(BinOp::Mul, a, b) if is(res(*a), 1.0) => Some(res(*b)),
                Op::Bin(BinOp::Mul, a, b) if is(res(*b), 1.0) => Some(res(*a)),
                Op::Neg(a) => {
                    let a = res(*a);
                    let n = negs.get(&a).copied();
                    negs.insert(i.dst, a);
                    n
                }
                _ => None,
            };
            // (`1.0 * n` of an integer is a conversion)
            match to.filter(|v| float(*v)) {
                Some(v) => {
                    subst.insert(i.dst, v);
                    false
                }
                None => true,
            }
        });
    }
    apply_subst(&mut f, &subst);
    f
}

// ----------------------------------------------------------------------------- flattening

/// Build `lam`'s SSA and inline every call of a user function, then scalar-replace structs and
/// tuples, until no user call is left.
pub fn flatten(jit: &mut Jit, it: &Interp, lam: &Lambda, closure: bool, kinds: &[Kind]) -> IResult<Flat> {
    let _ = closure;
    let mut args = std::mem::take(&mut jit.ad_args);
    // the arguments' kinds (those of structs passed field by field do not matter here)
    let known: Vec<Kind> = if args.is_empty() {
        kinds.to_vec()
    } else {
        args.iter().map(|a| if let tuar_vm::tier::AdArg::Leaf(k) = a { *k } else { Kind::Nothing }).collect()
    };
    let mut f = build::build_with(it, lam, true).or_else(|e| if build::passes_functions(&known) { build::build_for(it, lam, true, true, &known) } else { Err(e) })?;
    if f.inout {
        return bail("cannot differentiate a `!` function");
    }
    let mut kinds = kinds.to_vec();
    // the globals it reads are parameters after the arguments (structs field by field)
    let gvals: Vec<Value> = f.globals.iter().map(|g| it.globals[*g as usize].clone()).collect();
    let ga = match tuar_vm::tier::AdArgs::data(&gvals, jit.ad_refs) {
        Ok(ga) => ga,
        Err(why) => {
            let bad = f.globals.iter().find(|g| tuar_vm::tier::ad_kind(&it.globals[**g as usize]).is_none()).map_or(String::new(), |g| format!(" `{}`", it.global_names[*g as usize]));
            return bail(if why.is_empty() { format!("the global variable{bad} has a type the JIT does not support") } else { why });
        }
    };
    tuar_vm::tier::add_ad_arg_layouts(&ga).map_err(infer::Bail)?;
    kinds.extend_from_slice(&ga.kinds);
    if args.is_empty() {
        args = kinds[..kinds.len() - ga.kinds.len()].iter().map(|k| tuar_vm::tier::AdArg::Leaf(*k)).collect();
    }
    args.extend(ga.args);
    let whole = expand_struct_params(&mut f, &args);
    let mut data = HashSet::new();
    args.iter().for_each(|a| struct_types(a, &mut data));
    let kinds = &kinds[..];
    if f.blocks[0].params.len() != kinds.len() {
        return bail("wrong number of arguments");
    }
    f.unrolled.clear();
    // (the functions passed, for those built for particular ones)
    let mut cache: HashMap<(*const Lambda, usize, Vec<Kind>), Rc<Func>> = HashMap::new();
    let mut inlined = 0;
    let mut rounds = 0;
    let mut copies = 0;
    // why the first of the branches that end in an error could not be compiled
    let mut raised: Option<String> = None;
    loop {
        if ad_defs(it, &mut f, None)? {
            continue;
        }
        // a branch that could not be compiled raises if it is taken
        for b in f.rpo.clone().into_iter().filter(|_| jit.ad_raise) {
            if let Some((k, why)) = f.blocks[b as usize].insts.iter().enumerate().find_map(|(k, i)| if let Op::Bail(w) = &i.op { Some((k, w.clone())) } else { None }) {
                raise_from(it, &mut f, b, k, &why)?;
                raised.get_or_insert(why.to_string());
            }
        }
        jit.ad_fusing = true;
        jit.ad_nothing = None;
        let t = infer::infer(it, jit, &f, kinds);
        jit.ad_fusing = false;
        if let (true, Some((of, b, from))) = (t.is_err() && copies < joins::MAX_COPIES, jit.ad_nothing.take()) {
            if of == &f as *const Func as usize && joins::copy_block(&mut f, b, &from) {
                copies += 1;
                continue;
            }
        }
        let t = t?;
        if ad_defs(it, &mut f, Some(&t))? || ad_ops(it, jit, &mut f, &t)? {
            continue;
        }
        if expand_broadcasts(it, &mut f, &t, true) {
            f.compute_rpo();
            continue;
        }
        // direct calls of functions and closures, known values, unreachable code
        let pending = f.rpo.iter().filter(|b| t.reach[**b as usize]).any(|b| {
            f.blocks[*b as usize].insts.iter().any(|i| match &i.op {
                // an `ntuple` or `map` to unroll
                Op::Call { f: g, site, .. } if t.targets[*site as usize].is_none() && crate::comptime::unrolled_name(it, g).is_some() => t.tys[i.dst as usize] == Ty::Bottom,
                Op::Call { f: g, name, args, site, inout: false, .. } if t.targets[*site as usize].is_none() && args.iter().map(|a| if let Some(Ty::K(k)) = t.tys.get(*a as usize) { Some(*k) } else { None }).collect::<Option<Vec<_>>>().is_some_and(|ks| matches!(written_out(it, g, name, &ks), Ok(true))) => true,
                Op::Call { site, .. } | Op::CallVal { site, .. } => {
                    let returns = match t.targets[*site as usize] {
                        Some(Target::User { .. }) => true,
                        Some(Target::Rt(fid)) => &*it.fns[fid as usize].name != "error",
                        _ => false,
                    };
                    returns && t.tys[i.dst as usize] == Ty::Bottom
                }
                Op::BcastVal { .. } | Op::Bcast { .. } => t.tys[i.dst as usize] == Ty::Bottom,
                Op::Undef | Op::Bail(_) | Op::Check(..) | Op::TypeAssert(..) => false,
                // any other operation whose operands are known but whose value is not yet (a field
                // that is a call of `getproperty`, say)
                op => t.tys[i.dst as usize] == Ty::Bottom && op.operands().iter().all(|v| t.tys.get(*v as usize).is_some_and(|k| *k != Ty::Bottom)),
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
        if calls.is_empty() && (expand_gathers(it, &mut f, &t) || expand_broadcasts(it, &mut f, &t, false)) {
            f.compute_rpo();
            continue;
        }
        if calls.is_empty() {
            if remove_trivial_params(&mut f) || objects::replace(it, &mut f, &t, &data)? {
                f.compute_rpo();
                continue;
            }
            if remove_trivial_params(&mut f) | split_params(&mut f, &t) | scalar_replace(it, &mut f, &t)? {
                continue;
            }
            if active::resolve(it, &mut f, &t) || active::ignored_data(it, &mut f, &t, &whole)? {
                continue;
            }
            // a broadcast giving structs that `expand_broadcasts` could not fuse
            let unfused = f.rpo.iter().filter(|b| t.reach[**b as usize]).flat_map(|b| f.blocks[*b as usize].insts.iter()).any(|i| matches!(i.op, Op::Bcast { .. }) && t.tys[i.dst as usize] == Ty::Bottom);
            if unfused {
                return bail("a broadcast giving an array of structs (`Normal.(μ, σ)`): use it once, inside another broadcast such as `logpdf.(Normal.(μ, σ), y)`, or write a loop");
            }
            // a struct with array fields exists only until its fields are read in place (those
            // no longer used go first, the outer of nested ones before the inner)
            let used_of = |f: &Func| {
                let mut used = HashSet::new();
                for b in &f.blocks {
                    for i in &b.insts {
                        used.extend(i.op.operands());
                    }
                    if let Some(term) = &b.term {
                        used.extend(term.uses());
                        for e in term.edges() {
                            used.extend(e.args.iter().copied());
                        }
                    }
                }
                used
            };
            let mut used = used_of(&f);
            loop {
                let before: usize = f.blocks.iter().map(|b| b.insts.len()).sum();
                for b in &mut f.blocks {
                    b.insts.retain(|i| used.contains(&i.dst) || !matches!(&i.op, Op::NewStruct(def, _) if tuar_vm::tier::struct_layout(*def).is_none()) && !matches!(i.op, Op::MkNamed(..) | Op::MkFixed(..)));
                }
                if f.blocks.iter().map(|b| b.insts.len()).sum::<usize>() == before {
                    break;
                }
                used = used_of(&f);
            }
            for b in f.rpo.iter().filter(|b| t.reach[**b as usize]) {
                for i in &f.blocks[*b as usize].insts {
                    if let Op::NewStruct(def, _) = &i.op {
                        if tuar_vm::tier::struct_layout(*def).is_none() && used.contains(&i.dst) {
                            let name = &it.types.structs[*def as usize].name;
                            return bail(format!("a `{name}` (a struct with array fields) that is passed through a loop, a branch or the result: build it where its fields are used"));
                        }
                    }
                }
            }
            for b in &mut f.blocks {
                b.insts.retain(|i| !matches!(&i.op, Op::NewStruct(def, _) if tuar_vm::tier::struct_layout(*def).is_none()));
            }
            if let (Ty::Bottom, Some(why)) = (t.ret, raised) {
                return bail(why);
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
            let Op::Call { args: cargs, .. } = &f.blocks[b as usize].insts[k].op else { unreachable!() };
            let ks: Vec<Kind> = cargs.iter().map(|a| if let Some(Ty::K(k)) = t.tys.get(*a as usize) { *k } else { Kind::Nothing }).collect();
            // (the arguments in a vararg parameter: what is left after the others and the captures)
            let nvar = if clam.vararg { ks.len().checked_sub(clam.nparams.max(1) - 1 + clam.capture_slots.len()) } else { None };
            let key = (Rc::as_ptr(&clam), nvar.map_or(0, |n| n + 1), if build::passes_functions(&ks) { ks } else { Vec::new() });
            let g = match cache.get(&key) {
                Some(g) => g.clone(),
                None => {
                    let g = match nvar {
                        Some(n) => build::build_varargs_ad(it, &clam, n),
                        None => build::build_for(it, &clam, false, true, &[]).or_else(|e| if key.2.is_empty() { Err(e) } else { build::build_for(it, &clam, false, true, &key.2) }),
                    };
                    let g = match g {
                        Ok(g) => Rc::new(g),
                        // (called in a branch: the others may be all that is needed)
                        Err(e) if jit.ad_raise && avoidable(&f, b) => {
                            let why = format!("{}: {}", clam.name, e.0);
                            raise_from(it, &mut f, b, k, &why)?;
                            raised.get_or_insert(why);
                            continue;
                        }
                        Err(e) => return bail(format!("{}: {}", clam.name, e.0)),
                    };
                    cache.insert(key, g.clone());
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

/// The kind of an element of an array, here or on the GPU; other kinds as they are.
fn elt_of(k: Kind) -> Kind {
    let k = k.as_cpu();
    infer::elt_kind(k).unwrap_or(k)
}

/// The body of the function `g`, for a dotted call of it over arrays on the GPU: each operation
/// becomes the dotted one, written to `out`, except those that do not depend on the elements.
/// `arrays`: which arguments are dotted over (others are numbers, or captured values);
/// `kinds`: of the elements and those values. Returns the operation giving the result.
#[allow(clippy::too_many_arguments)]
fn lifted(it: &Interp, jit: &mut Jit, f: &mut Func, g: &Rc<Lambda>, args: &[V], arrays: &[bool], kinds: &[Kind], line: u32, out: &mut Vec<Inst>) -> IResult<Op> {
    let b = build::build_for(it, g, false, true, kinds).map_err(|e| infer::Bail(format!("{}: {}", g.name, e.0).into()))?;
    let what = |w: &str| bail(format!("{} is called with a dot on arrays on the GPU, and {w}", g.name));
    let ret = match (&b.rpo[..], b.term(0)) {
        ([0], Term::Ret(r, _)) => *r,
        _ => return what("has a branch or a loop: use `ifelse(condition, x, y)`"),
    };
    let ps = &b.blocks[0].params;
    if ps.len() != args.len() {
        return what("has optional or captured arguments that are not supported there");
    }
    let t = infer::infer(it, jit, &b, kinds)?;
    let mut of: HashMap<V, V> = ps.iter().copied().zip(args.iter().copied()).collect();
    // the dotted arguments each value depends on
    let mut dep: HashMap<V, u64> = ps.iter().zip(arrays).enumerate().map(|(i, (p, a))| (*p, if *a { 1u64 << i.min(63) } else { 0 })).collect();
    let dotted = |name: &str, op: Option<BinOp>, args: Vec<V>| match it.builtin_id(name) {
        Some(g) => Ok(Op::Bcast { f: Value::Func(g), op, args }),
        None => bail(format!("derivative code needs `{name}`, which is not defined")),
    };
    for i in &b.blocks[0].insts {
        let xs = i.op.operands();
        let on = xs.iter().fold(0, |m, x| m | dep[x]);
        dep.insert(i.dst, on);
        if on == 0 {
            let mut op = i.op.clone();
            op.map_operands(&mut |v| of[&v]);
            match &mut op {
                Op::NewVec { like, .. } => *like = of[like],
                Op::Call { site, .. } | Op::CallVal { site, .. } | Op::BcastVal { site, .. } => {
                    *site = f.ncalls;
                    f.ncalls += 1;
                }
                Op::Bail(w) => return bail(w.to_string()),
                _ => {}
            }
            let d = f.new_val(None);
            out.push(Inst::new(d, op, line));
            of.insert(i.dst, d);
            continue;
        }
        // (an array among the operands would be dotted over as well)
        if xs.iter().any(|x| !matches!(t.tys[*x as usize], Ty::K(Kind::Float | Kind::Int | Kind::Bool))) {
            return what("combines an element with something that is not a number");
        }
        let to = |v: &V| of[v];
        let op = match &i.op {
            Op::Bin(o, x, y) => dotted(o.name(), Some(*o), vec![to(x), to(y)])?,
            Op::Neg(x) => {
                let d = f.new_val(None);
                out.push(Inst::new(d, Op::Const(Lit::Int(-1)), line));
                dotted("*", Some(BinOp::Mul), vec![d, to(x)])?
            }
            Op::Select(c, x, y) => dotted("ifelse", None, vec![to(c), to(x), to(y)])?,
            Op::Not(x) => dotted("!", None, vec![to(x)])?,
            Op::Call { f: h, args, inout: false, .. } => Op::Bcast { f: h.clone(), op: None, args: args.iter().map(to).collect() },
            Op::TypeAssert(x, _) | Op::Cut(x) => {
                of.insert(i.dst, to(x));
                continue;
            }
            op => return what(&format!("uses {}, which has no GPU version", rev::op_desc(op))),
        };
        let d = f.new_val(None);
        out.push(Inst::new(d, op, line));
        of.insert(i.dst, d);
    }
    if !matches!(t.tys[ret as usize], Ty::K(Kind::Float | Kind::Int | Kind::Bool)) {
        return what("does not give a number");
    }
    // the result has the shape of all the arguments, used or not
    let mut r = of[&ret];
    for (_, a) in args.iter().enumerate().filter(|(i, _)| arrays[*i] && dep[&ret] & (1u64 << (*i).min(63)) == 0) {
        let c = f.new_val(None);
        out.push(Inst::new(c, dotted("==", Some(BinOp::Eq), vec![*a, *a])?, line));
        let d = f.new_val(None);
        out.push(Inst::new(d, dotted("ifelse", None, vec![c, r, r])?, line));
        r = d;
    }
    // (it may be an argument itself)
    let zero = f.new_val(None);
    out.push(Inst::new(zero, Op::Const(Lit::Int(0)), line));
    dotted("+", Some(BinOp::Add), vec![r, zero])
}

/// Can the function return without running block `b`?
fn avoidable(f: &Func, b: B) -> bool {
    let mut seen = vec![false; f.blocks.len()];
    seen[b as usize] = true;
    let mut todo = if b == 0 { vec![] } else { vec![0] };
    while let Some(x) = todo.pop() {
        if std::mem::replace(&mut seen[x as usize], true) {
            continue;
        }
        if matches!(f.term(x), Term::Ret(..)) {
            return true;
        }
        todo.extend(f.term(x).edges().iter().map(|e| e.to));
    }
    false
}

/// End block `b` at its instruction `k` with an error.
fn raise_from(it: &Interp, f: &mut Func, b: B, k: usize, why: &str) -> IResult<()> {
    let Some(g @ Value::Func(_)) = it.global_value("error").cloned() else { return bail(why.to_string()) };
    // (the caller loads the library that defines it and tries again)
    if why.contains("derivative code needs the global") {
        return bail(why.to_string());
    }
    let line = f.blocks[b as usize].insts[k].line;
    let (m, r) = (f.new_val(None), f.new_val(None));
    let msg = Lit::Const(tuar_vm::tier::const_id(&Value::str(&format!("cannot differentiate the branch taken here: {why}"))));
    let site = f.ncalls;
    f.ncalls += 1;
    let blk = &mut f.blocks[b as usize];
    blk.insts.truncate(k);
    blk.insts.push(Inst::new(m, Op::Const(msg), line));
    blk.insts.push(Inst::new(r, Op::Call { f: g, name: Rc::from("error"), args: vec![m], site, inout: false }, line));
    blk.term = Some(Term::Unreachable);
    f.compute_rpo();
    Ok(())
}

/// The types of the structs in `a`.
fn struct_types(a: &tuar_vm::tier::AdArg, out: &mut HashSet<u32>) {
    use tuar_vm::tier::{AdArg, AdField};
    fn go(fs: &[AdField], out: &mut HashSet<u32>) {
        for f in fs {
            if let AdField::Struct(d, _) = f {
                out.insert(*d);
            }
            if let AdField::Struct(_, g) | AdField::Named(_, g) = f {
                go(g, out);
            }
        }
    }
    if let AdArg::Struct(d, _) | AdArg::Whole(d, _) = a {
        out.insert(*d);
    }
    if let AdArg::Struct(_, g) | AdArg::Whole(_, g) | AdArg::Named(_, g) = a {
        go(g, out);
    }
}

/// Structs and named tuples passed as data (`tuar_vm::tier::AdArgs`) arrive field by field: each
/// such parameter becomes parameters for its fields, from which the entry block builds the value
/// again (a field compiled code cannot take is `nothing` in a struct, `tier::DROPPED` in a named
/// tuple, and reading it fails in inference). Returns, for each struct also given whole
/// (`AdForm::Whole`), the parameter that is it. Scalar replacement then reads the fields from the
/// parameters.
fn expand_struct_params(f: &mut Func, args: &[tuar_vm::tier::AdArg]) -> HashMap<V, V> {
    use tuar_vm::tier::{AdArg, AdField};
    let mut whole = HashMap::new();
    if args.iter().all(|a| matches!(a, AdArg::Leaf(_))) {
        return whole;
    }
    // `def`: a struct; `None`: a named tuple with these names
    fn build(f: &mut Func, def: Result<u32, &Rc<[Sym]>>, fs: &[AdField], dst: Option<V>, params: &mut Vec<V>, pre: &mut Vec<Inst>, line: u32) -> V {
        let mut xs = Vec::new();
        for fl in fs {
            xs.push(match fl {
                AdField::Leaf(_) => {
                    let v = f.new_val(None);
                    params.push(v);
                    v
                }
                AdField::Struct(d, g) => build(f, Ok(*d), g, None, params, pre, line),
                AdField::Named(names, g) => build(f, Err(names), g, None, params, pre, line),
                AdField::Dropped => {
                    let v = f.new_val(None);
                    let lit = if def.is_ok() { Lit::Nothing } else { Lit::Func(u32::MAX) };
                    pre.push(Inst::new(v, Op::Const(lit), line));
                    v
                }
            });
        }
        let d = dst.unwrap_or_else(|| f.new_val(None));
        let op = match def {
            Ok(def) => Op::NewStruct(def, xs),
            Err(names) => Op::MkNamed(names.clone(), xs),
        };
        pre.push(Inst::new(d, op, line));
        d
    }
    let line = f.blocks[0].insts.first().map_or(0, |i| i.line);
    let old = f.blocks[0].params.clone();
    let (mut params, mut pre) = (Vec::new(), Vec::new());
    for (i, p) in old.iter().enumerate() {
        match args.get(i) {
            Some(AdArg::Struct(def, fs)) => {
                build(f, Ok(*def), fs, Some(*p), &mut params, &mut pre, line);
            }
            Some(AdArg::Whole(def, fs)) => {
                build(f, Ok(*def), fs, Some(*p), &mut params, &mut pre, line);
                let w = f.new_val(None);
                params.push(w);
                whole.insert(*p, w);
            }
            Some(AdArg::Named(names, fs)) => {
                build(f, Err(names), fs, Some(*p), &mut params, &mut pre, line);
            }
            _ => params.push(*p),
        }
    }
    f.blocks[0].params = params;
    pre.append(&mut f.blocks[0].insts);
    f.blocks[0].insts = pre;
    whole
}

/// Built-ins the AD differentiates through a Tuar definition (stdlib/autodiff.tuar) instead of a
/// rule: (name, its definition, whether the call is rewritten before inference, by name, because
/// compiled code cannot call the built-in itself).
const AD_DEFS: &[(&str, &str, bool)] = &[
    ("prod", "_ad_prod", false),
    ("maximum", "_ad_maximum", false),
    ("minimum", "_ad_minimum", false),
    ("var", "_ad_var", false),
    ("std", "_ad_std", false),
    ("cumsum", "_ad_cumsum", false),
    ("cumprod", "_ad_cumprod", false),
    ("logsumexp", "_ad_logsumexp", true),
    ("softmax", "_ad_softmax", true),
];

/// Rewrite one-argument calls of the built-ins in `AD_DEFS` on `Float64` arrays (`t`: typed, so
/// argument kinds are known; `None`: those rewritten by name). Returns whether any changed; asks
/// for the definition to be loaded (the caller retries) if it is not yet.
fn ad_defs(it: &Interp, f: &mut Func, t: Option<&Typed>) -> IResult<bool> {
    let mut any = false;
    if t.is_none() {
        any |= named_from_tuple(f);
    }
    for b in 0..f.blocks.len() {
        for k in 0..f.blocks[b].insts.len() {
            let Op::Call { f: Value::Func(fid), args, site, inout: false, .. } = &f.blocks[b].insts[k].op else { continue };
            if args.len() != 1 || !crate::build::plain(it, &it.fns[*fid as usize]) {
                continue;
            }
            let name = &*it.fns[*fid as usize].name;
            let Some(&(_, def, early)) = AD_DEFS.iter().find(|d| d.0 == name) else { continue };
            let ok = match t {
                None => early,
                Some(t) => {
                    let builtin = matches!(t.targets.get(*site as usize), Some(Some(Target::Rt(_))));
                    let vec_only = matches!(name, "cumsum" | "cumprod");
                    let k = t.tys.get(args[0] as usize);
                    builtin && !early && (k == Some(&Ty::K(Kind::VecF)) || (!vec_only && k == Some(&Ty::K(Kind::MatF))))
                }
            };
            if !ok {
                continue;
            }
            let g = match it.global_value(def) {
                Some(g @ Value::Func(_)) => g.clone(),
                _ => return bail(format!("derivative code needs the global `{def}`")),
            };
            if let Op::Call { f: callee, name, .. } = &mut f.blocks[b].insts[k].op {
                *callee = g;
                *name = Rc::from(def);
            }
            any = true;
        }
    }
    Ok(any)
}

/// `NamedTuple{names}(Tuple(v))` is `NamedTuple{names}(v)`: the names say how many values there are,
/// so `v` may be a vector.
fn named_from_tuple(f: &mut Func) -> bool {
    let mut of = HashMap::new();
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
        if let Op::Call { f: Value::Type(ty), args, inout: false, .. } = &i.op {
            if let (Type::Tuple(ps), [x]) = (&**ty, &args[..]) {
                if ps.is_none() {
                    of.insert(i.dst, *x);
                }
            }
        }
    }
    let mut any = false;
    for i in f.blocks.iter_mut().flat_map(|b| &mut b.insts) {
        if let Op::Call { name, args, .. } = &mut i.op {
            if let (true, Some(x)) = (&**name == "#namedtuple", args.get(1).and_then(|v| of.get(v))) {
                args[1] = *x;
                any = true;
            }
        }
    }
    if any {
        let used: HashSet<V> = f.blocks.iter().flat_map(|b| b.insts.iter().flat_map(|i| i.op.operands()).chain(b.term.iter().flat_map(|t| t.uses().into_iter().chain(t.edges().into_iter().flat_map(|e| e.args.clone()))))).collect();
        for b in &mut f.blocks {
            b.insts.retain(|i| !of.contains_key(&i.dst) || used.contains(&i.dst));
        }
    }
    any
}

/// Is this a call that `ad_ops` writes out: one with splatted arguments, `all(f, t)` or `any(f, t)` of a
/// tuple or named tuple, a `map` or `reduce` of tuples, `identity`, `values`
/// of a named tuple, or `convert` between numbers?
pub fn written_out(it: &Interp, f: &Value, name: &str, ks: &[Kind]) -> IResult<bool> {
    if let Some(which) = name.strip_prefix("#splat") {
        for (k, s) in ks[1..].iter().zip(which.bytes()) {
            if s == b'1' && !matches!(k, Kind::Tuple(_) | Kind::NTuple(_)) {
                return bail(format!("splatted arguments: a {} (only a tuple's length is known)", k.name()));
            }
        }
        return Ok(true);
    }
    let Value::Func(fid) = f else { return Ok(false) };
    let builtin = it.fns[*fid as usize].builtin.is_some();
    let tuple = |k: &Kind| matches!(k, Kind::Tuple(_) | Kind::NTuple(_));
    let function = |k: &Kind| matches!(k, Kind::Func(_) | Kind::Closure(_) | Kind::Const(_));
    match (name, ks) {
        ("identity", [_]) if builtin => return Ok(true),
        // (known once every call is inlined: `active::resolve`)
        ("differentiating", [_]) if builtin => return Ok(true),
        ("values", [Kind::NTuple(_) | Kind::Tuple(_)]) if builtin => return Ok(true),
        ("convert", [Kind::Const(c), k]) if builtin => return Ok(matches!(tuar_vm::tier::const_value(*c), Value::Type(t) if conversion(&t, *k))),
        ("_ad_map", [g, ts @ ..]) if function(g) && !ts.is_empty() && ts.iter().all(tuple) => {
            let n = |k: &Kind| k.elts().map_or(0, |e| e.len());
            if ts.iter().any(|t| n(t) != n(&ts[0])) {
                return bail("map of tuples of different lengths");
            }
            return Ok(true);
        }
        ("_ad_reduce", [g, t]) if function(g) && tuple(t) => return Ok(t.elts().is_some_and(|e| !e.is_empty())),
        ("_ad_reduce_init", [g, t, _]) if function(g) && tuple(t) => return Ok(true),
        _ => {}
    }
    Ok(builtin && matches!(name, "all" | "any") && matches!(ks, [Kind::Func(_) | Kind::Closure(_), Kind::Tuple(_) | Kind::NTuple(_)]))
}

/// Is `convert(t, x)`, for `x` of kind `k`, the call `t(x)`?
fn conversion(t: &Type, k: Kind) -> bool {
    matches!(t, Type::Float64 | Type::Int64 | Type::Bool) && matches!(k, Kind::Float | Kind::Int | Kind::Bool)
}

/// Operations that inference accepts in derivative code only, rewritten once their types are
/// known: Bools in arithmetic as 0 and 1, the negation of an array, a Bool vector as an index,
/// operators that are methods of a struct (`μ + σ * TDist(ν)`, `A + λ * I`), and `push!` and
/// `append!`, which become new vectors.
fn ad_ops(it: &Interp, jit: &mut Jit, f: &mut Func, t: &Typed) -> IResult<bool> {
    let kind = |v: V| match t.tys.get(v as usize) {
        Some(Ty::K(k)) => Some(*k),
        _ => None,
    };
    let global = |name: &str| match it.global_value(name) {
        Some(g @ Value::Func(_)) => Ok(g.clone()),
        _ => bail(format!("derivative code needs the global `{name}`")),
    };
    // a call of the value `g`, of kind `k`
    fn call_val(f: &mut Func, g: V, k: Option<Kind>, args: Vec<V>, it: &Interp) -> Op {
        let site = f.ncalls;
        f.ncalls += 1;
        match k {
            Some(Kind::Func(fid)) => Op::Call { f: Value::Func(fid), name: it.fns[fid as usize].name.clone(), args, site, inout: false },
            Some(Kind::Const(c)) => match tuar_vm::tier::const_value(c) {
                Value::Type(t) => Op::Call { name: Rc::from(it.types.type_name(&t)), f: Value::Type(t), args, site, inout: false },
                _ => Op::CallVal { f: g, args, site, inout: false },
            },
            _ => Op::CallVal { f: g, args, site, inout: false },
        }
    }
    let scalar = |k: Kind| matches!(k, Kind::Bool | Kind::Int | Kind::Float);
    let array = |k: Kind| matches!(k, Kind::VecF | Kind::VecI | Kind::MatF);
    let mut any = false;
    let mut finals = HashMap::new();
    let mut grown = HashSet::new();
    for b in f.rpo.clone() {
        if !t.reach[b as usize] {
            continue;
        }
        let insts = std::mem::take(&mut f.blocks[b as usize].insts);
        let mut out = Vec::with_capacity(insts.len());
        for mut inst in insts {
            let line = inst.line;
            let mut new = |f: &mut Func, out: &mut Vec<Inst>, op: Op| {
                let v = f.new_val(None);
                out.push(Inst::new(v, op, line));
                v
            };
            let call = |f: &mut Func, g: Value, name: &str, args: Vec<V>| {
                let site = f.ncalls;
                f.ncalls += 1;
                Op::Call { f: g, name: Rc::from(name), args, site, inout: false }
            };
            let on_gpu = |v: &V| kind(*v).is_some_and(|k| k.on_gpu());
            let op = match &inst.op {
                // arrays on the GPU: whole-array operations, where ordinary ones become loops
                Op::Call { f: g, name, args, inout: false, .. } if matches!(&**name, "sum" | "mean") && args.len() == 2 && on_gpu(&args[1]) => {
                    let site = f.ncalls;
                    f.ncalls += 1;
                    let y = new(f, &mut out, Op::BcastVal { f: args[0], args: vec![args[1]], site });
                    Some(call(f, g.clone(), name, vec![y]))
                }
                Op::Call { name, args, inout: false, .. } if &**name == "sum" && args.len() == 2 && matches!(kind(args[1]), Some(Kind::VecF | Kind::VecI | Kind::VecB | Kind::MatF)) => {
                    Some(call(f, global("_ad_sum_of")?, "_ad_sum_of", args.clone()))
                }
                Op::Index(a, idx) if idx.len() == 1 && (on_gpu(a) || on_gpu(&idx[0])) => {
                    let Some(g) = it.builtin_id("#getindex") else { return bail("indexing of an array on the GPU") };
                    Some(call(f, Value::Func(g), "#getindex", vec![*a, idx[0]]))
                }
                Op::BcastVal { f: g, args, .. } if args.iter().any(on_gpu) && matches!(kind(*g), Some(Kind::Closure(_))) => {
                    let (g, mut args) = (*g, args.clone());
                    let gk = kind(g).unwrap();
                    let Some(fv) = tuar_vm::tier::callable(gk) else { return bail("a dotted call of a value on the GPU") };
                    let Some(mut elts) = args.iter().map(|a| kind(*a).map(elt_of)).collect::<Option<Vec<Kind>>>() else {
                        out.push(inst);
                        continue;
                    };
                    let mut arrays: Vec<bool> = args.iter().map(|a| is_arr(kind(*a))).collect();
                    for (i, k) in gk.elts().unwrap().iter().enumerate() {
                        args.push(new(f, &mut out, Op::Part(g, i as u32)));
                        elts.push(*k);
                        arrays.push(false);
                    }
                    match infer::resolve(it, &fv, &elts)? {
                        Target::User { fid, m } => {
                            let g = tuar_vm::tier::lambda_of(it, fid, m);
                            Some(lifted(it, jit, f, &g, &args, &arrays, &elts, line, &mut out)?)
                        }
                        _ => None,
                    }
                }
                Op::Bcast { f: g @ Value::Func(fid), op: None, args } if args.iter().any(on_gpu) && !it.fns[*fid as usize].methods.is_empty() => {
                    let elts: Option<Vec<Kind>> = args.iter().map(|a| kind(*a).map(elt_of)).collect();
                    let Some(elts) = elts else {
                        out.push(inst);
                        continue;
                    };
                    let arrays: Vec<bool> = args.iter().map(|a| is_arr(kind(*a))).collect();
                    match infer::resolve(it, g, &elts)? {
                        Target::User { fid, m } => {
                            let (g, args) = (tuar_vm::tier::lambda_of(it, fid, m), args.clone());
                            Some(lifted(it, jit, f, &g, &args, &arrays, &elts, line, &mut out)?)
                        }
                        _ => None,
                    }
                }
                Op::Bin(op, x, y) => match (kind(*x), kind(*y)) {
                    (Some(p), Some(q)) if matches!(p, Kind::Struct(_)) || matches!(q, Kind::Struct(_)) => {
                        if matches!(op, BinOp::Eq | BinOp::Ne | BinOp::Egal | BinOp::NotEgal) {
                            None
                        } else {
                            Some(call(f, global(op.name())?, op.name(), vec![*x, *y]))
                        }
                    }
                    (Some(p), Some(q)) if scalar(p) && scalar(q) && (p == Kind::Bool || q == Kind::Bool) && !matches!(op, BinOp::Egal | BinOp::NotEgal) => {
                        let mut int = |f: &mut Func, v: V, k: Kind| {
                            if k != Kind::Bool {
                                return v;
                            }
                            let (one, zero) = (new(f, &mut out, Op::Const(Lit::Int(1))), new(f, &mut out, Op::Const(Lit::Int(0))));
                            new(f, &mut out, Op::Select(v, one, zero))
                        };
                        let (x, y, op) = (*x, *y, *op);
                        let (x, y) = (int(f, x, p), int(f, y, q));
                        Some(Op::Bin(op, x, y))
                    }
                    _ => None,
                },
                Op::Neg(x) => match kind(*x) {
                    Some(k) if array(k) => {
                        let minus = new(f, &mut out, Op::Const(Lit::Int(-1)));
                        Some(Op::Bcast { f: global("*")?, op: Some(BinOp::Mul), args: vec![minus, *x] })
                    }
                    Some(Kind::Struct(_)) => Some(call(f, global("-")?, "-", vec![*x])),
                    _ => None,
                },
                Op::Call { f: h, name, args, site, inout: false } if &**name != "differentiating" && t.targets[*site as usize].is_none() && args.iter().all(|a| kind(*a).is_some()) && written_out(it, h, name, &args.iter().filter_map(|a| kind(*a)).collect::<Vec<_>>())? => {
                    let parts = |v: V| kind(v).and_then(Kind::elts).map_or(0, |e| e.len() as u32);
                    if &**name == "identity" {
                        finals.insert(inst.dst, args[0]);
                        any = true;
                        continue;
                    }
                    if &**name == "convert" {
                        Some(call_val(f, args[0], kind(args[0]), vec![args[1]], it))
                    } else if &**name == "values" {
                        if let Some(Kind::Tuple(_)) = kind(args[0]) {
                            finals.insert(inst.dst, args[0]);
                            any = true;
                            continue;
                        }
                        let ys = (0..parts(args[0])).map(|j| new(f, &mut out, Op::Part(args[0], j))).collect();
                        Some(Op::MkTuple(ys))
                    } else if let Some(which) = name.strip_prefix("#splat") {
                        let mut xs = Vec::new();
                        for (a, s) in args[1..].iter().zip(which.bytes()) {
                            if s == b'1' {
                                for j in 0..parts(*a) {
                                    xs.push(new(f, &mut out, Op::Part(*a, j)));
                                }
                            } else {
                                xs.push(*a);
                            }
                        }
                        let site = f.ncalls;
                        f.ncalls += 1;
                        Some(match kind(args[0]) {
                            Some(Kind::Nothing) => Op::MkTuple(xs),
                            Some(Kind::Func(fid)) => {
                                let (g, name) = (Value::Func(fid), it.fns[fid as usize].name.clone());
                                // (these take any number of arguments)
                                if matches!(&*name, "+" | "*" | "min" | "max") && it.fns[fid as usize].builtin.is_some() && xs.len() > 2 {
                                    let mut acc = xs[0];
                                    for x in &xs[1..xs.len() - 1] {
                                        let c = call(f, g.clone(), &name, vec![acc, *x]);
                                        acc = new(f, &mut out, c);
                                    }
                                    call(f, g, &name, vec![acc, xs[xs.len() - 1]])
                                } else {
                                    Op::Call { f: g, name, args: xs, site, inout: false }
                                }
                            }
                            Some(Kind::Const(c)) => match tuar_vm::tier::const_value(c) {
                                Value::Type(t) => Op::Call { name: Rc::from(it.types.type_name(&t)), f: Value::Type(t), args: xs, site, inout: false },
                                _ => return bail("splatted arguments to a value that is not a function"),
                            },
                            _ => Op::CallVal { f: args[0], args: xs, site, inout: false },
                        })
                    } else if &**name == "_ad_map" {
                        let ts = &args[1..];
                        let ys: Vec<V> = (0..parts(ts[0]))
                            .map(|j| {
                                let xs = ts.iter().map(|t| new(f, &mut out, Op::Part(*t, j))).collect();
                                let c = call_val(f, args[0], kind(args[0]), xs, it);
                                new(f, &mut out, c)
                            })
                            .collect();
                        Some(match kind(ts[0]) {
                            Some(Kind::NTuple(id)) => Op::MkNamed(tuar_vm::tier::ntuple_parts(id).0, ys),
                            _ => Op::MkTuple(ys),
                        })
                    } else if name.starts_with("_ad_reduce") {
                        let t = args[1];
                        let mut from = 0;
                        let mut acc = match args.get(2) {
                            Some(init) => *init,
                            None => {
                                from = 1;
                                new(f, &mut out, Op::Part(t, 0))
                            }
                        };
                        for j in from..parts(t) {
                            let x = new(f, &mut out, Op::Part(t, j));
                            let c = call_val(f, args[0], kind(args[0]), vec![acc, x], it);
                            acc = new(f, &mut out, c);
                        }
                        finals.insert(inst.dst, acc);
                        any = true;
                        continue;
                    } else {
                        let (g, x) = (args[0], args[1]);
                        let all = &**name == "all";
                        let mut acc = None;
                        for j in 0..parts(x) {
                            let y = new(f, &mut out, Op::Part(x, j));
                            let site = f.ncalls;
                            f.ncalls += 1;
                            let y = new(f, &mut out, Op::CallVal { f: g, args: vec![y], site, inout: false });
                            acc = Some(match acc {
                                None => y,
                                Some(a) => new(f, &mut out, if all { Op::And(a, y) } else { Op::Or(a, y) }),
                            });
                        }
                        match acc {
                            Some(a) => {
                                finals.insert(inst.dst, a);
                                any = true;
                                continue;
                            }
                            None => Some(Op::Const(Lit::Bool(all))),
                        }
                    }
                }
                Op::CallVal { f: g, args, site, inout: false } if t.targets[*site as usize].is_none() && args.iter().all(|a| kind(*a).is_some()) => match kind(*g) {
                    Some(Kind::Func(fid)) if written_out(it, &Value::Func(fid), &it.fns[fid as usize].name, &args.iter().filter_map(|a| kind(*a)).collect::<Vec<_>>())? => Some(call_val(f, *g, kind(*g), args.clone(), it)),
                    _ => None,
                },
                // `ntuple(g, Val(n))`: a call for each element (its type follows once `g` is inlined)
                Op::Call { f: h, args, site, inout: false, .. } if t.targets[*site as usize].is_none() && crate::comptime::unrolled_name(it, h) == Some("ntuple") => {
                    let ks: Option<Vec<Kind>> = args.iter().map(|a| kind(*a)).collect();
                    let lits: Vec<Option<Lit>> = args.iter().map(|a| t.cst[*a as usize].lit()).collect();
                    match ks.and_then(|ks| crate::comptime::unroll_args(it, h, &ks, &lits)) {
                        Some(per) => {
                            let g = args[0];
                            let xs = (0..per.len())
                                .map(|j| {
                                    let j = new(f, &mut out, Op::Const(Lit::Int(j as i64 + 1)));
                                    let site = f.ncalls;
                                    f.ncalls += 1;
                                    new(f, &mut out, Op::CallVal { f: g, args: vec![j], site, inout: false })
                                })
                                .collect();
                            Some(Op::MkTuple(xs))
                        }
                        None => None,
                    }
                }
                // `NamedTuple{names}(v)` of a vector (`infer::named_of_vector`)
                Op::Call { name, args, inout: false, .. } if &**name == "#namedtuple" => match &args[..] {
                    [n, v] => match (kind(*n), kind(*v)) {
                        (Some(nk), Some(vk)) => match infer::named_of_vector(nk, vk) {
                            Some((names, _)) => {
                                let v = *v;
                                let n = new(f, &mut out, Op::Const(Lit::Int(names.len() as i64)));
                                let c = call(f, global("_ad_named_values")?, "_ad_named_values", vec![v, n]);
                                let v = new(f, &mut out, c);
                                let xs = (0..names.len())
                                    .map(|j| {
                                        let j = new(f, &mut out, Op::Const(Lit::Int(j as i64 + 1)));
                                        new(f, &mut out, Op::Index(v, vec![j]))
                                    })
                                    .collect();
                                Some(Op::MkNamed(names.into(), xs))
                            }
                            None => None,
                        },
                        _ => None,
                    },
                    _ => None,
                },
                Op::NewStruct(tuar_vm::value::REF_DEF, xs) => match kind(inst.dst) {
                    Some(Kind::Struct(def)) => Some(Op::NewStruct(def, xs.clone())),
                    _ => None,
                },
                Op::Len(a) if matches!(kind(*a), Some(Kind::Struct(_))) => Some(call(f, global("length")?, "length", vec![*a])),
                // (the method checks its own bounds)
                Op::InBounds(a, _) if matches!(kind(*a), Some(Kind::Struct(_))) => Some(Op::Const(Lit::Bool(true))),
                Op::Index(a, idx) | Op::Elt(a, idx) if matches!(kind(*a), Some(Kind::Struct(_))) => {
                    let xs = std::iter::once(*a).chain(idx.iter().copied()).collect();
                    Some(call(f, global("getindex")?, "getindex", xs))
                }
                Op::Index(a, idx) if idx.iter().any(|i| kind(*i) == Some(Kind::VecB)) => {
                    let g = global("_ad_findall")?;
                    let mut at = Vec::new();
                    for i in idx {
                        at.push(if kind(*i) == Some(Kind::VecB) {
                            let c = call(f, g.clone(), "_ad_findall", vec![*i]);
                            new(f, &mut out, c)
                        } else {
                            *i
                        });
                    }
                    Some(Op::Index(*a, at))
                }
                // `v[i]` of a fixed-size vector: a choice between its elements. (Reading `i` from
                // `[1, ..., n]` checks the bounds.)
                Op::Call { name, args, inout: false, .. } if &**name == "#getindex" && args.len() == 2 && matches!(kind(args[0]), Some(Kind::SArr(_))) && kind(args[1]) == Some(Kind::Int) => {
                    let n = kind(args[0]).and_then(Kind::elts).map_or(0, |e| e.len());
                    if n == 0 {
                        None
                    } else {
                        let (v, i) = (args[0], args[1]);
                        let ks: Vec<V> = (1..=n as i64).map(|k| new(f, &mut out, Op::Const(Lit::Int(k)))).collect();
                        let all = new(f, &mut out, Op::VecLit(ks.clone()));
                        let at = new(f, &mut out, Op::Index(all, vec![i]));
                        let mut op = Op::Part(v, n as u32 - 1);
                        for k in (0..n - 1).rev() {
                            let rest = new(f, &mut out, op);
                            let x = new(f, &mut out, Op::Part(v, k as u32));
                            let eq = new(f, &mut out, Op::Bin(BinOp::Eq, at, ks[k]));
                            op = Op::Select(eq, x, rest);
                        }
                        Some(op)
                    }
                }
                Op::Call { f: Value::Func(fid), name, args, inout: false, .. } if &**name == "oftype" && args.len() == 2 && it.fns[*fid as usize].builtin.is_some() && kind(args[0]) == Some(Kind::Float) && matches!(kind(args[1]), Some(Kind::Int | Kind::Float)) => {
                    let one = new(f, &mut out, Op::Const(Lit::Float(1.0)));
                    Some(Op::Bin(BinOp::Mul, args[1], one))
                }
                Op::Call { f: Value::Func(fid), name, args, inout: false, .. } if matches!(&**name, "first" | "last") && args.len() == 1 && it.fns[*fid as usize].builtin.is_some() && kind(args[0]).is_some_and(array) => {
                    let at = if &**name == "first" { Op::Const(Lit::Int(1)) } else { Op::Len(args[0]) };
                    let i = new(f, &mut out, at);
                    Some(Op::Index(args[0], vec![i]))
                }
                // `reduce(+, x)`: an operator called as a function
                Op::Call { f: Value::Func(fid), name, args, site, inout: false } if args.len() == 2 && matches!(t.targets.get(*site as usize), Some(Some(Target::Rt(g))) if g == fid) => {
                    match (BinOp::from_name(name), kind(args[0]), kind(args[1])) {
                        (Some(op), Some(p), Some(q)) if matches!(&**name, "+" | "-" | "*" | "/" | "^") && matches!((p, q), (Kind::Int | Kind::Float, Kind::Int | Kind::Float)) => Some(Op::Bin(op, args[0], args[1])),
                        _ => None,
                    }
                }
                Op::Call { name, args, inout: true, .. } if matches!(&**name, "push!" | "append!") && args.len() == 2 => {
                    grown.insert(inst.dst);
                    let def = if &**name == "push!" { "_ad_push" } else { "_ad_append" };
                    Some(call(f, global(def)?, def, args.clone()))
                }
                Op::Final(c) if grown.contains(c) => {
                    finals.insert(inst.dst, *c);
                    continue;
                }
                _ => None,
            };
            if let Some(op) = op {
                inst.op = op;
                any = true;
            }
            out.push(inst);
        }
        f.blocks[b as usize].insts = out;
    }
    apply_subst(f, &finals);
    Ok(any)
}

/// Did `comptime::specialise` change anything (it always runs for functions that make closures)?
fn changes(f: &Func, g: &Func) -> bool {
    let count = |f: &Func| f.rpo.iter().map(|b| f.blocks[*b as usize].insts.len()).sum::<usize>();
    let left = |f: &Func, skip: fn(&Op) -> bool| f.rpo.iter().flat_map(|b| f.blocks[*b as usize].insts.iter()).filter(|i| !skip(&i.op)).count();
    let constant = |o: &Op| matches!(o, Op::Const(_));
    let direct = |o: &Op| !matches!(o, Op::CallVal { .. } | Op::BcastVal { .. });
    // (a named tuple's field read becomes an element read)
    let field = |o: &Op| matches!(o, Op::GetField(..));
    // (`first` of a tuple too)
    let call = |o: &Op| matches!(o, Op::Call { .. });
    f.rpo != g.rpo || count(f) != count(g) || left(f, constant) != left(g, constant) || left(f, direct) != left(g, direct) || left(f, field) != left(g, field) || left(f, call) != left(g, call)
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
                Op::Call { site, .. } | Op::CallVal { site, .. } | Op::BcastVal { site, .. } => *site += sbase,
                _ => {}
            }
            i.x0 = None;
            i.unwind = Unwind::default();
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
    let r = f.new_val(None);
    // the in-out arguments' final values, by position (in `g`'s return order)
    let fins: Vec<(u32, V)> = if *inout { (0..64).filter(|k| g.inout_mask() >> k & 1 != 0).map(|k| (k, f.new_val(None))).collect() } else { Vec::new() };
    let tail = f.blocks[b as usize].insts.split_off(k + 1);
    f.blocks[b as usize].insts.pop();
    let term = f.blocks[b as usize].term.take();
    f.blocks[b as usize].term = Some(Term::Jump(Edge { to: bbase, args: args.clone() }));
    f.blocks.push(Block { params: std::iter::once(r).chain(fins.iter().map(|x| x.1)).collect(), insts: tail, term });
    // the call's result is the continuation's parameter; its final values the next ones
    let mut subst: HashMap<V, V> = HashMap::new();
    subst.insert(call.dst, r);
    if !fins.is_empty() {
        let fin_at = |k: u32| fins.iter().find(|x| x.0 == k).map(|x| x.1);
        for blk in &mut f.blocks {
            blk.insts.retain(|i| match i.op {
                Op::Final(c) if c == call.dst && fin_at(0).is_some() => {
                    subst.insert(i.dst, fin_at(0).unwrap());
                    false
                }
                Op::FinalAt(c, k) if c == call.dst && fin_at(k).is_some() => {
                    subst.insert(i.dst, fin_at(k).unwrap());
                    false
                }
                _ => true,
            });
        }
    }
    apply_subst(f, &subst);
}

/// One argument of a broadcast being expanded: a value (a vector, or a scalar), or a nested
/// broadcast used only here (Julia fuses `f.(g.(x), y)` into one loop: `g` is called per element).
enum Arg {
    Val(V, bool),
    Fused(V, Value, Rc<str>, Vec<Arg>),
}

impl Arg {
    fn vectors(&self, out: &mut Vec<V>) {
        match self {
            Arg::Val(v, true) => out.push(*v),
            Arg::Val(..) => {}
            Arg::Fused(_, _, _, xs) => xs.iter().for_each(|x| x.vectors(out)),
        }
    }
    fn fused(&self, out: &mut Vec<V>) {
        if let Arg::Fused(d, _, _, xs) = self {
            out.push(*d);
            xs.iter().for_each(|x| x.fused(out));
        }
    }
}

/// `g.(args...)` of a user function or a struct's constructor, or of a built-in function of
/// several arguments (a built-in of one argument has a derivative rule of its own), over vectors
/// and scalars: an explicit loop calling `g` (inlined in the next round), so its derivative
/// comes from `g`'s body or the built-in's scalar rule. Vectors of length 1 extend as in Julia;
/// other lengths must agree (`DimensionMismatch`). A struct (a distribution) is a scalar, as
/// Distributions' `broadcastable` makes it; with no vector at all the broadcast is a call (Julia
/// gives the scalar). A broadcast giving structs (`Normal.(μ, σ)`) is fused into the one that
/// uses it (`logpdf.(Normal.(μ, σ), y)`), as Julia fuses dotted calls, so no array of structs is
/// made. Returns whether any was expanded.
fn expand_broadcasts(it: &Interp, f: &mut Func, t: &Typed, closures: bool) -> bool {
    let kind = |v: V| match t.tys.get(v as usize) {
        Some(Ty::K(k)) => Some(*k),
        _ => None,
    };
    let callee = |fv: &Value, nargs: usize| -> Option<Rc<str>> {
        match fv {
            Value::Func(fid) if !crate::build::plain(it, &it.fns[*fid as usize]) || nargs >= 2 => Some(it.fns[*fid as usize].name.clone()),
            Value::Type(t) if matches!(**t, Type::Struct(_)) => Some(Rc::from(it.types.type_name(t))),
            _ => None,
        }
    };
    // uses of each value, and the expandable broadcasts by result
    let mut uses: HashMap<V, usize> = HashMap::new();
    let mut bcasts: HashMap<V, (Value, Rc<str>, Vec<V>)> = HashMap::new();
    // (`closures`: those of closures instead, each called as the value it is)
    let mut called: HashMap<V, V> = HashMap::new();
    for &b in &f.rpo {
        let blk = &f.blocks[b as usize];
        for inst in &blk.insts {
            for v in inst.op.operands() {
                *uses.entry(v).or_default() += 1;
            }
            if let (true, Op::BcastVal { f: g, args, .. }) = (closures, &inst.op) {
                if matches!(kind(*g), Some(Kind::Closure(_))) && args.iter().all(|a| kind(*a).is_some()) {
                    called.insert(inst.dst, *g);
                    bcasts.insert(inst.dst, (Value::Nothing, Rc::from("a function"), args.clone()));
                }
            }
            if let (false, Op::Bcast { f: fv, op: None, args }) = (closures, &inst.op) {
                if let Some(name) = callee(fv, args.len()) {
                    bcasts.insert(inst.dst, (fv.clone(), name, args.clone()));
                }
            }
        }
        if let Some(term) = &blk.term {
            for v in term.uses().into_iter().chain(term.edges().iter().flat_map(|e| e.args.clone())) {
                *uses.entry(v).or_default() += 1;
            }
        }
    }
    fn arg(v: V, kind: &dyn Fn(V) -> Option<Kind>, bcasts: &HashMap<V, (Value, Rc<str>, Vec<V>)>, uses: &HashMap<V, usize>) -> Option<Arg> {
        match kind(v) {
            Some(Kind::VecF | Kind::VecI | Kind::VecB) => Some(Arg::Val(v, true)),
            Some(Kind::Float | Kind::Int | Kind::Bool | Kind::Struct(_)) => Some(Arg::Val(v, false)),
            // not typed: a broadcast giving structs, fused if this is its only use
            None if uses.get(&v) == Some(&1) => {
                let (fv, name, xs) = bcasts.get(&v)?;
                let xs: Option<Vec<Arg>> = xs.iter().map(|x| arg(*x, kind, bcasts, uses)).collect();
                Some(Arg::Fused(v, fv.clone(), name.clone(), xs?))
            }
            _ => None,
        }
    }
    let mut todo = Vec::new();
    let mut fused = Vec::new();
    for &b in &f.rpo {
        for (k, inst) in f.blocks[b as usize].insts.iter().enumerate() {
            let Some((fv, name, args)) = bcasts.get(&inst.dst) else { continue };
            let xs: Option<Vec<Arg>> = args.iter().map(|x| arg(*x, &kind, &bcasts, &uses)).collect();
            let Some(xs) = xs else { continue };
            xs.iter().for_each(|x| x.fused(&mut fused));
            // a constructor over vectors makes an array of structs: only fused into another broadcast
            let mut vs = Vec::new();
            xs.iter().for_each(|x| x.vectors(&mut vs));
            if matches!(fv, Value::Type(_)) && !vs.is_empty() {
                continue;
            }
            todo.push((b, k, inst.dst, fv.clone(), name.clone(), xs));
        }
    }
    // a broadcast fused into another is computed there
    todo.retain(|x| !fused.contains(&x.2));
    todo.sort_by(|a, b| (b.0, b.1).cmp(&(a.0, a.1)));
    let mut any = false;
    for (b, k, dst, fv, name, xs) in todo {
        let line = f.blocks[b as usize].insts[k].line;
        let mut vecs = Vec::new();
        xs.iter().for_each(|x| x.vectors(&mut vecs));
        let leaves: Option<Vec<V>> = xs.iter().map(|x| if let Arg::Val(v, _) = x { Some(*v) } else { None }).collect();
        if vecs.is_empty() {
            // over scalars only: a call
            if let Some(leaves) = leaves {
                let site = f.ncalls;
                f.ncalls += 1;
                f.blocks[b as usize].insts[k].op = match called.get(&dst) {
                    Some(g) => Op::CallVal { f: *g, args: leaves, site, inout: false },
                    None => Op::Call { f: fv, name, args: leaves, site, inout: false },
                };
                any = true;
            }
            continue;
        }
        any = true;
        // the fused broadcasts are no longer computed on their own
        let mut inner = Vec::new();
        xs.iter().for_each(|x| x.fused(&mut inner));
        for blk in f.blocks.iter_mut() {
            for i in blk.insts.iter_mut() {
                if inner.contains(&i.dst) {
                    i.op = Op::Const(Lit::Nothing);
                }
            }
        }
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
        let one = push(f, b, Op::Const(Lit::Int(1)));
        // the common length: that of the vectors not of length 1 (or 1)
        let lens: Vec<V> = vecs.iter().map(|&v| push(f, b, Op::Len(v))).collect();
        let mut n = lens[0];
        for &l in &lens[1..] {
            let single = push(f, b, Op::Bin(BinOp::Eq, n, one));
            n = push(f, b, Op::Select(single, l, n));
        }
        // a vector of length 1 is read at 1 throughout
        let mut single = Vec::new();
        if lens.len() > 1 {
            for &l in &lens {
                let same = push(f, b, Op::Bin(BinOp::Eq, l, n));
                let s = push(f, b, Op::Bin(BinOp::Eq, l, one));
                let not_s = push(f, b, Op::Bin(BinOp::Ne, l, one));
                let ok = push(f, b, Op::Select(not_s, same, s));
                push(f, b, Op::Check(Check::BroadcastLen, ok));
                single.push(s);
            }
        }
        let y0 = push(f, b, Op::NewVec { len: n, like: n, any: false });
        let y0_at = f.blocks[b as usize].insts.len() - 1;
        f.blocks[b as usize].term = Some(Term::Jump(Edge { to: h, args: vec![one, y0] }));
        let i = f.new_val(None);
        let y = f.new_val(None);
        f.blocks[h as usize].params = vec![i, y];
        let c = push(f, h, Op::Bin(BinOp::Le, i, n));
        f.blocks[h as usize].term = Some(Term::Br(c, Edge { to: body, args: vec![] }, Edge { to: exit, args: vec![] }));
        // each vector's element at i
        let mut elt: HashMap<V, V> = HashMap::new();
        for (q, &v) in vecs.iter().enumerate() {
            if elt.contains_key(&v) {
                continue;
            }
            let ix = if single.is_empty() { i } else { push(f, body, Op::Select(single[q], one, i)) };
            let e = push(f, body, Op::Elt(v, vec![ix]));
            elt.insert(v, e);
        }
        fn emit(f: &mut Func, body: B, line: u32, x: &Arg, elt: &HashMap<V, V>) -> V {
            match x {
                Arg::Val(v, true) => elt[v],
                Arg::Val(v, false) => *v,
                Arg::Fused(_, fv, name, xs) => {
                    let args: Vec<V> = xs.iter().map(|x| emit(f, body, line, x, elt)).collect();
                    let site = f.ncalls;
                    f.ncalls += 1;
                    let d = f.new_val(None);
                    f.blocks[body as usize].insts.push(Inst::new(d, Op::Call { f: fv.clone(), name: name.clone(), args, site, inout: false }, line));
                    d
                }
            }
        }
        let cargs: Vec<V> = xs.iter().map(|x| emit(f, body, line, x, &elt)).collect();
        let site = f.ncalls;
        f.ncalls += 1;
        let call = match called.get(&dst) {
            Some(g) => Op::CallVal { f: *g, args: cargs, site, inout: false },
            None => Op::Call { f: fv, name, args: cargs, site, inout: false },
        };
        let r = push(f, body, call);
        // the element type of the result is that of the calls
        if let Op::NewVec { like, .. } = &mut f.blocks[b as usize].insts[y0_at].op {
            *like = r;
        }
        let y2 = push(f, body, Op::SetElt(y, vec![i], r));
        let one2 = push(f, body, Op::Const(Lit::Int(1)));
        let i2 = push(f, body, Op::Bin(BinOp::Add, i, one2));
        f.blocks[body as usize].term = Some(Term::Jump(Edge { to: h, args: vec![i2, y2] }));
        // a Float64 result is copied in the exit block (as a gather's, `expand_gathers`), so the
        // reverse sweep can read it there when the loop runs once
        let mut out = y;
        if let (true, Some(cf)) = (t.tys.get(dst as usize) == Some(&Ty::K(Kind::VecF)), it.builtin_id("copy")) {
            out = f.new_val(None);
            let site = f.ncalls;
            f.ncalls += 1;
            let call = Op::Call { f: Value::Func(cf), name: Rc::from("copy"), args: vec![y], site, inout: false };
            f.blocks[exit as usize].insts.insert(0, Inst::new(out, call, line));
        }
        let mut subst = HashMap::new();
        subst.insert(dst, out);
        apply_subst(f, &subst);
    }
    any
}

/// Turn each gather `v[g]` (a vector indexed by an Int vector, typed as a vector only while
/// flattening) into a loop that reads `v[g[i]]` with a bounds check, so the derivative is that
/// of scalar reads. Returns whether any changed.
fn expand_gathers(it: &Interp, f: &mut Func, t: &Typed) -> bool {
    let is = |v: V, k: Kind| t.tys.get(v as usize) == Some(&Ty::K(k));
    let mut todo = Vec::new();
    for &b in &f.rpo {
        if !t.reach[b as usize] {
            continue;
        }
        for (k, inst) in f.blocks[b as usize].insts.iter().enumerate() {
            if let Op::Index(a, idx) = &inst.op {
                if idx.len() == 1 && is(idx[0], Kind::VecI) && (is(*a, Kind::VecF) || is(*a, Kind::VecI) || is(*a, Kind::VecB)) {
                    todo.push((b, k, inst.dst, *a, idx.clone(), 0));
                } else if idx.len() == 2 && is(*a, Kind::MatF) {
                    // `A[1, g]`, `A[g, 2]`: one row or column, gathered
                    match (is(idx[0], Kind::VecI), is(idx[1], Kind::VecI), is(idx[0], Kind::Int), is(idx[1], Kind::Int)) {
                        (true, _, _, true) => todo.push((b, k, inst.dst, *a, idx.clone(), 0)),
                        (_, true, true, _) => todo.push((b, k, inst.dst, *a, idx.clone(), 1)),
                        _ => {}
                    }
                }
            }
        }
    }
    // last first, so the positions of the others stay valid
    todo.sort_by(|x, y| (y.0, y.1).cmp(&(x.0, x.1)));
    let any = !todo.is_empty();
    for (b, k, dst, a, idx, vp) in todo {
        let g = idx[vp];
        let line = f.blocks[b as usize].insts[k].line;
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
        let one = push(f, b, Op::Const(Lit::Int(1)));
        let n = push(f, b, Op::Len(g));
        let y0 = push(f, b, Op::NewVec { len: n, like: n, any: false });
        let y0_at = f.blocks[b as usize].insts.len() - 1;
        f.blocks[b as usize].term = Some(Term::Jump(Edge { to: h, args: vec![one, y0] }));
        let i = f.new_val(None);
        let y = f.new_val(None);
        f.blocks[h as usize].params = vec![i, y];
        let c = push(f, h, Op::Bin(BinOp::Le, i, n));
        f.blocks[h as usize].term = Some(Term::Br(c, Edge { to: body, args: vec![] }, Edge { to: exit, args: vec![] }));
        let gi = push(f, body, Op::Elt(g, vec![i]));
        let mut ix = idx.clone();
        ix[vp] = gi;
        let r = push(f, body, Op::Index(a, ix));
        if let Op::NewVec { like, .. } = &mut f.blocks[b as usize].insts[y0_at].op {
            *like = r;
        }
        let y2 = push(f, body, Op::SetElt(y, vec![i], r));
        let one2 = push(f, body, Op::Const(Lit::Int(1)));
        let i2 = push(f, body, Op::Bin(BinOp::Add, i, one2));
        f.blocks[body as usize].term = Some(Term::Jump(Edge { to: h, args: vec![i2, y2] }));
        // a Float64 result is copied in the exit block, so that, when the loop runs once (not
        // inside another loop or a branch), the reverse sweep can read it there (it cannot read
        // the loop's parameter)
        let mut out = y;
        if let (true, Some(cf)) = (is(a, Kind::VecF) || is(a, Kind::MatF), it.builtin_id("copy")) {
            out = f.new_val(None);
            let site = f.ncalls;
            f.ncalls += 1;
            let call = Op::Call { f: Value::Func(cf), name: Rc::from("copy"), args: vec![y], site, inout: false };
            f.blocks[exit as usize].insts.insert(0, Inst::new(out, call, line));
        }
        let mut subst = HashMap::new();
        subst.insert(dst, out);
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

/// Block parameters holding a fixed-size array, a tuple or a named tuple (carried by a loop, or given by either
/// branch of an `if`) become one parameter per element, from which the block builds the value
/// again: `scalar_replace` then reads the elements directly. Returns whether there were any.
fn split_params(f: &mut Func, t: &Typed) -> bool {
    let parts = |v: V| match t.tys.get(v as usize) {
        Some(Ty::K(k @ (Kind::SArr(_) | Kind::Tuple(_) | Kind::NTuple(_)))) => k.elts().filter(|e| !e.is_empty()).map(|e| (*k, e.len())),
        _ => None,
    };
    let mut any = false;
    for b in f.rpo.clone().into_iter().skip(1) {
        let params = f.blocks[b as usize].params.clone();
        let split: Vec<Option<(Kind, usize)>> = params.iter().map(|p| parts(*p)).collect();
        if split.iter().all(|s| s.is_none()) {
            continue;
        }
        any = true;
        let line = f.blocks[b as usize].insts.first().map_or(0, |i| i.line);
        let (mut new, mut build) = (Vec::new(), Vec::new());
        for (p, s) in params.iter().zip(&split) {
            let Some((k, n)) = s else {
                new.push(*p);
                continue;
            };
            let xs: Vec<V> = (0..*n).map(|_| f.new_val(None)).collect();
            new.extend(&xs);
            build.push(Inst::new(*p, match k {
                Kind::SArr(id) => Op::MkFixed(*id, xs),
                Kind::NTuple(id) => Op::MkNamed(tuar_vm::tier::ntuple_parts(*id).0, xs),
                _ => Op::MkTuple(xs),
            }, line));
        }
        let blk = &mut f.blocks[b as usize];
        blk.params = new;
        blk.insts.splice(0..0, build);
        for from in f.rpo.clone() {
            let Some(mut term) = f.blocks[from as usize].term.take() else { continue };
            for e in term.edges_mut().into_iter().filter(|e| e.to == b) {
                let mut args = Vec::new();
                for (a, s) in e.args.iter().zip(&split) {
                    match s {
                        None => args.push(*a),
                        Some((_, n)) => {
                            for i in 0..*n {
                                let x = f.new_val(None);
                                f.blocks[from as usize].insts.push(Inst::new(x, Op::Part(*a, i as u32), line));
                                args.push(x);
                            }
                        }
                    }
                }
                e.args = args;
            }
            f.blocks[from as usize].term = Some(term);
        }
    }
    any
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
                Op::NewStruct(..) | Op::MkTuple(_) | Op::MkNamed(..) | Op::MkClosure(..) | Op::MkFixed(..) | Op::TypeAssert(..) => {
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
                        let layout = tuar_vm::tier::struct_ad_layout(*def);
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
                // (an Int among the elements of a Float64 array is converted)
                Op::Part(tv, i) if matches!(defs.get(&root(*tv)), Some(Op::MkFixed(..))) => {
                    let Some(Op::MkFixed(id, xs)) = defs.get(&root(*tv)) else { unreachable!() };
                    let float = Kind::SArr(*id).elts().is_some_and(|e| e.first() == Some(&Kind::Float));
                    match xs.get(*i as usize) {
                        Some(x) if float && ty(*x) == Some(Kind::Int) => {
                            convert.push((inst.dst, *x));
                            None
                        }
                        x => x.copied(),
                    }
                }
                Op::Part(tv, i) => match defs.get(&root(*tv)) {
                    Some(Op::MkTuple(xs) | Op::MkNamed(_, xs) | Op::MkClosure(_, xs)) => xs.get(*i as usize).copied(),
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
        Kind::Float | Kind::VecF | Kind::MatF | Kind::VecG | Kind::MatG => true,
        Kind::Struct(def) => tuar_vm::tier::struct_ad_layout(def).is_some_and(|l| l.iter().any(|k| matches!(k, Kind::Float | Kind::VecF | Kind::MatF))),
        Kind::Tuple(_) | Kind::Closure(_) | Kind::SArr(_) | Kind::NTuple(_) => k.elts().unwrap().iter().any(|k| diff_kind(*k)),
        _ => false,
    }
}

pub fn is_arr(k: Option<Kind>) -> bool {
    matches!(k, Some(Kind::VecF | Kind::MatF | Kind::VecG | Kind::MatG))
}

/// The values that depend on the parameters `active_params` (and can carry a derivative).
pub fn varied(f: &Func, tys: &[Ty], active_params: &[V]) -> Vec<bool> {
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
                if !varied[d] && diff(inst.dst) && !active::ignores(&inst.op) && inst.op.operands().iter().any(|o| varied[*o as usize]) {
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
    varied
}

/// Activity: `varied` values depend on the active parameters, `useful` ones influence the
/// result. Only values that are both need derivative code.
pub fn activity(f: &Func, tys: &[Ty], active_params: &[V]) -> Vec<bool> {
    let n = f.nvals as usize;
    let diff = |v: V| matches!(tys.get(v as usize), Some(Ty::K(k)) if diff_kind(*k));
    let varied = varied(f, tys, active_params);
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
                if useful[inst.dst as usize] && !active::ignores(&inst.op) {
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
        // of arrays on the GPU: the same there (`infer::gpu_kind`)
        let to = args.last().and_then(|a| self.kind(*a));
        let k = match name {
            "cpu" | "_kernrev" => k,
            "_unbcast" | "_reshapeas" | "_bassign" | "_bcastto" if args.iter().any(|a| self.kind(*a).is_some_and(|k| k.on_gpu())) => to.unwrap_or(k),
            _ if args.iter().any(|a| self.kind(*a).is_some_and(|k| k.on_gpu())) && k.is_array() => k.as_gpu().unwrap_or(k),
            _ => k,
        };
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
        let any = |ks: &[Kind]| args.iter().any(|a| self.kind(*a).is_some_and(|k| ks.contains(&k)));
        let k = if any(&[Kind::MatF, Kind::MatG]) {
            Kind::MatF
        } else if any(&[Kind::VecF, Kind::VecG, Kind::IdxG]) {
            Kind::VecF
        } else {
            return Kind::Float;
        };
        if any(&[Kind::MatG, Kind::VecG, Kind::IdxG]) { k.as_gpu().unwrap() } else { k }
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

    /// `s` times the derivative of the elementwise function `name` in its argument `i`, at `x`.
    fn partial(&mut self, name: &str, i: usize, x: &[V], s: V) -> IResult<V> {
        // `s` where `c` holds (or does not), else 0
        fn only(g: &mut Gen, c: V, holds: bool, s: V) -> IResult<V> {
            let z = g.fc(0.0);
            g.ecall("ifelse", if holds { vec![c, s, z] } else { vec![c, z, s] })
        }
        // (conditions over ordinary arrays have no kind here)
        if matches!(name, "min" | "max" | "ifelse" | "clamp") && !x.iter().chain([&s]).any(|v| self.kind(*v).is_some_and(|k| k.on_gpu())) {
            return bail(format!("no derivative rule for `{name}.` over a matrix"));
        }
        match (name, i) {
            ("min" | "max", _) => {
                let c = self.ew(if name == "min" { BinOp::Le } else { BinOp::Ge }, x[0], x[1])?;
                only(self, c, i == 0, s)
            }
            ("ifelse", 1 | 2) => only(self, x[0], i == 1, s),
            ("clamp", 1) => {
                let c = self.ew(BinOp::Lt, x[0], x[1])?;
                only(self, c, true, s)
            }
            ("clamp", 2) => {
                let c = self.ew(BinOp::Gt, x[0], x[2])?;
                only(self, c, true, s)
            }
            ("clamp", 0) => {
                let below = self.ew(BinOp::Lt, x[0], x[1])?;
                let above = self.ew(BinOp::Gt, x[0], x[2])?;
                let t = only(self, below, false, s)?;
                only(self, above, false, t)
            }
            ("muladd" | "fma", 2) => Ok(s),
            ("muladd" | "fma", _) => self.ew(BinOp::Mul, s, x[1 - i]),
            ("hypot", _) => {
                let y = self.ecall("hypot", x.to_vec())?;
                let t = self.ew(BinOp::Mul, s, x[i])?;
                self.ew(BinOp::Div, t, y)
            }
            ("atan", _) => {
                let a = self.ew(BinOp::Mul, x[0], x[0])?;
                let b = self.ew(BinOp::Mul, x[1], x[1])?;
                let r = self.ew(BinOp::Add, a, b)?;
                let t = self.ew(BinOp::Mul, s, x[1 - i])?;
                let u = self.ew(BinOp::Div, t, r)?;
                if i == 0 { Ok(u) } else { self.neg(u) }
            }
            ("_nnact", 0) => {
                let d = self.ecall("_nndact", x.to_vec())?;
                self.ew(BinOp::Mul, s, d)
            }
            ("xlogy" | "xlog1py", 0) => {
                let l = self.ecall(if name == "xlogy" { "log" } else { "log1p" }, vec![x[1]])?;
                self.ew(BinOp::Mul, s, l)
            }
            ("xlogy" | "xlog1py", 1) => {
                let one = self.fc(1.0);
                let den = if name == "xlogy" { x[1] } else { self.ew(BinOp::Add, one, x[1])? };
                let t = self.ew(BinOp::Mul, s, x[0])?;
                self.ew(BinOp::Div, t, den)
            }
            _ => bail(format!("no derivative rule for `{name}.` over whole arrays")),
        }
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
            Some(Kind::VecF | Kind::VecG) => Ok(vec![self.emit(Op::Len(a), Some(Kind::Int))]),
            Some(Kind::MatF | Kind::MatG) => {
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
        if let Some(k @ (Kind::VecG | Kind::MatG)) = self.kind(like) {
            return self.call("_bcastto", vec![x, like], k);
        }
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
        // `Float64(x)`
        (Target::Intr(infer::Intr::ToFloat), Value::Type(_)) => "Float64".to_string(),
        _ => return None,
    };
    Some((name, target))
}
