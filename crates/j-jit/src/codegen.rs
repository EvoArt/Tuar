//! Cranelift code generation for an inferred specialisation.
//!
//! Values are flattened into Cranelift values per `Kind` (Bool → i8, Int → i64, Float → f64,
//! arrays → (Rc pointer, data pointer, dims...) as i64). Errors call a runtime helper that records
//! the error in the `JitCtx`; the function then returns a dummy value and every caller checks the
//! context's error flag after a call and unwinds the same way, adding its stack-trace frame.
use crate::infer::{self, Bail, IResult, Intr, Target, Ty, bin_kind, eachindex_arg};
use crate::{Jit, Spec};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{AbiParam, Block, BlockArg, FuncRef, Function, InstBuilder, MemFlagsData, Signature, Type, UserFuncName, Value as Cv, types};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::{FunctionBuilder, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Module};
use j_vm::interp::Interp;
use j_vm::lower::{BinOp, LValue, Node, Pattern};
use j_vm::tier::Kind;
use j_vm::value::{Sym, Value};
use std::collections::HashMap;

pub fn abi_param(c: char) -> AbiParam {
    match c {
        'i' => AbiParam::new(types::I64),
        'f' => AbiParam::new(types::F64),
        _ => unreachable!(),
    }
}

/// Cranelift types of a kind's flattened representation.
fn kind_types(k: Kind) -> &'static [Type] {
    const I3: [Type; 3] = [types::I64; 3];
    const I4: [Type; 4] = [types::I64; 4];
    match k {
        Kind::Nothing => &[],
        Kind::Bool => &[types::I8],
        Kind::Int => &[types::I64],
        Kind::Float => &[types::F64],
        Kind::VecF | Kind::VecI => &I3,
        Kind::MatF => &I4,
    }
}

/// Types returned by a native function: arrays come back as their `Rc` pointer only.
fn ret_types(t: Ty) -> &'static [Type] {
    match t {
        Ty::K(k) if k.is_array() => &[types::I64],
        Ty::K(k) => kind_types(k),
        Ty::Bottom => &[],
    }
}

pub fn native_sig(_m: &JITModule, s: &Spec) -> Signature {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(types::I64));
    for k in &s.params {
        for t in kind_types(*k) {
            sig.params.push(AbiParam::new(*t));
        }
    }
    for t in ret_types(s.ret) {
        sig.returns.push(AbiParam::new(*t));
    }
    sig
}

pub fn entry_sig(m: &JITModule) -> Signature {
    let mut sig = m.make_signature();
    for _ in 0..3 {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig
}

fn bargs(vals: &[Cv]) -> Vec<BlockArg> {
    vals.iter().map(|v| BlockArg::Value(*v)).collect()
}

/// `entry(ctx, args, ret)`: unpack flattened words, call the native function, store the result.
pub fn gen_entry(jit: &mut Jit, sid: usize, id: FuncId) -> IResult<Function> {
    let spec = &jit.specs[sid];
    let tc = jit.module.target_config();
    let mut func = Function::with_name_signature(UserFuncName::user(1, id.as_u32()), entry_sig(&jit.module));
    let callee = jit.module.declare_func_in_func(spec.func.unwrap(), &mut func);
    let mut b = FunctionBuilder::new(&mut func, &mut jit.fctx);
    let blk = b.create_block();
    b.append_block_params_for_function_params(blk);
    b.switch_to_block(blk);
    let p = b.block_params(blk).to_vec();
    let (ctx, argp, retp) = (p[0], p[1], p[2]);
    let mut args = vec![ctx];
    let mut off = 0i32;
    let fl = MemFlagsData::trusted();
    for k in &spec.params {
        for t in kind_types(*k) {
            let v = if *t == types::I8 {
                let w = b.ins().load(types::I64, fl, argp, off);
                b.ins().ireduce(types::I8, w)
            } else {
                b.ins().load(*t, fl, argp, off)
            };
            args.push(v);
            off += 8;
        }
    }
    let call = b.ins().call(callee, &args);
    let res = b.inst_results(call).to_vec();
    if let Some(r) = res.first() {
        let r = if b.func.dfg.value_type(*r) == types::I8 { b.ins().uextend(types::I64, *r) } else { *r };
        b.ins().store(fl, r, retp, 0);
    }
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(tc);
    Ok(func)
}

#[derive(Clone)]
enum CV {
    V(Kind, Vec<Cv>),
    /// control does not reach here (after return/break/continue/error)
    Never,
}

fn unit() -> CV {
    CV::V(Kind::Nothing, vec![])
}

struct Gen<'a, 'b> {
    b: FunctionBuilder<'b>,
    module: &'a mut JITModule,
    specs: &'a [Spec],
    map: &'a HashMap<(u32, u32, Vec<Kind>), usize>,
    helpers: &'a HashMap<&'static str, FuncId>,
    it: &'a Interp,
    spec: &'a Spec,
    vars: Vec<Vec<Variable>>,
    ctx: Cv,
    line: u32,
    loops: Vec<(Block, Block)>,
    hrefs: HashMap<&'static str, FuncRef>,
    frefs: HashMap<usize, FuncRef>,
    sites: Vec<(Sym, u32)>,
    site_base: u32,
    site_ids: HashMap<u32, u32>,
}

pub fn gen_native(jit: &mut Jit, it: &mut Interp, sid: usize) -> IResult<Function> {
    let Jit { module, specs, map, helpers, fctx, .. } = jit;
    let spec = &specs[sid];
    let sig = native_sig(module, spec);
    let mut func = Function::with_name_signature(UserFuncName::user(0, spec.func.unwrap().as_u32()), sig);
    let site_base = it.jit_ctx.sites.len() as u32;
    let tc = module.target_config();
    let (sites, res) = {
        let b = FunctionBuilder::new(&mut func, fctx);
        let mut g = Gen {
            b,
            module,
            specs,
            map,
            helpers,
            it,
            spec,
            vars: Vec::new(),
            ctx: Cv::from_u32(0),
            line: spec.lam.line,
            loops: Vec::new(),
            hrefs: HashMap::new(),
            frefs: HashMap::new(),
            sites: Vec::new(),
            site_base,
            site_ids: HashMap::new(),
        };
        let r = g.body();
        let Gen { b, sites, .. } = g;
        if r.is_ok() {
            b.finalize(tc);
        }
        (sites, r)
    };
    res?;
    it.jit_ctx.sites.extend(sites);
    Ok(func)
}

impl<'a, 'b> Gen<'a, 'b> {
    fn body(&mut self) -> IResult<()> {
        let entry = self.b.create_block();
        self.b.append_block_params_for_function_params(entry);
        self.b.switch_to_block(entry);
        let params = self.b.block_params(entry).to_vec();
        self.ctx = params[0];
        // variables for every slot with a kind
        for t in &self.spec.slots {
            let vs = match t {
                Ty::K(k) => kind_types(*k).iter().map(|ty| self.b.declare_var(*ty)).collect(),
                Ty::Bottom => vec![],
            };
            self.vars.push(vs);
        }
        let mut p = 1;
        for (i, k) in self.spec.params.iter().enumerate() {
            for j in 0..kind_types(*k).len() {
                let v = self.vars[i][j];
                self.b.def_var(v, params[p]);
                p += 1;
            }
        }
        // stack check (only functions that call others can recurse)
        if self.calls_specs(&self.spec.lam.body) {
            let sp = self.b.ins().get_stack_pointer(types::I64);
            let lim = self.b.ins().load(types::I64, MemFlagsData::trusted(), self.ctx, 8);
            let bad = self.b.ins().icmp(IntCC::UnsignedLessThan, sp, lim);
            self.raise_if(bad, "jit_raise_stack", &[]);
        }
        let lam = self.spec.lam.clone();
        let r = self.emit(&lam.body, true)?;
        if let CV::V(_, vals) = r {
            let vals = self.ret_vals(vals);
            self.b.ins().return_(&vals);
        }
        self.b.seal_all_blocks();
        Ok(())
    }

    fn calls_specs(&self, n: &Node) -> bool {
        let mut found = matches!(n, Node::Call { f, .. } if self.is_user_fn(f));
        n.for_each_child(&mut |c| found = found || self.calls_specs(c));
        found
    }

    fn is_user_fn(&self, f: &Node) -> bool {
        let fid = match f {
            Node::Const(Value::Func(fid)) => *fid,
            Node::Global(g) => match self.it.globals[*g as usize] {
                Value::Func(fid) => fid,
                _ => return false,
            },
            _ => return false,
        };
        !self.it.fns[fid as usize].methods.is_empty()
    }

    fn ret_vals(&self, vals: Vec<Cv>) -> Vec<Cv> {
        match self.spec.ret {
            Ty::K(k) if k.is_array() => vec![vals[0]],
            _ => vals,
        }
    }

    // ------------------------------------------------------------------------- helpers

    fn site(&mut self) -> Cv {
        let line = self.line;
        let id = match self.site_ids.get(&line) {
            Some(id) => *id,
            None => {
                let id = self.site_base + self.sites.len() as u32;
                self.sites.push((self.spec.name.clone(), line));
                self.site_ids.insert(line, id);
                id
            }
        };
        self.b.ins().iconst(types::I64, id as i64)
    }

    fn helper(&mut self, name: &'static str) -> FuncRef {
        if let Some(r) = self.hrefs.get(name) {
            return *r;
        }
        let id = self.helpers[name];
        let r = self.module.declare_func_in_func(id, self.b.func);
        self.hrefs.insert(name, r);
        r
    }

    fn call_helper(&mut self, name: &'static str, args: &[Cv]) -> Vec<Cv> {
        let f = self.helper(name);
        let c = self.b.ins().call(f, args);
        self.b.inst_results(c).to_vec()
    }

    /// Return from the function with dummy values (the error is already recorded).
    fn return_dummy(&mut self) {
        let mut vals = Vec::new();
        for t in ret_types(self.spec.ret) {
            vals.push(match *t {
                types::F64 => self.b.ins().f64const(0.0),
                t => self.b.ins().iconst(t, 0),
            });
        }
        self.b.ins().return_(&vals);
    }

    /// If `cond`, call helper `name(ctx, site, extra...)` and return (cold path).
    fn raise_if(&mut self, cond: Cv, name: &'static str, extra: &[Cv]) {
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        self.b.set_cold_block(cold);
        self.b.ins().brif(cond, cold, &[], cont, &[]);
        self.b.switch_to_block(cold);
        let site = self.site();
        let mut args = vec![self.ctx, site];
        args.extend_from_slice(extra);
        self.call_helper(name, &args);
        self.return_dummy();
        self.b.switch_to_block(cont);
    }

    /// After a call that may have raised: unwind if the context's error flag is set.
    fn check_err(&mut self, add_frame: bool) {
        let flag = self.b.ins().load(types::I64, MemFlagsData::trusted(), self.ctx, 0);
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        self.b.set_cold_block(cold);
        self.b.ins().brif(flag, cold, &[], cont, &[]);
        self.b.switch_to_block(cold);
        if add_frame {
            let site = self.site();
            let ctx = self.ctx;
            self.call_helper("jit_trace", &[ctx, site]);
        }
        self.return_dummy();
        self.b.switch_to_block(cont);
    }

    fn dead(&mut self) -> CV {
        let blk = self.b.create_block();
        self.b.switch_to_block(blk);
        CV::Never
    }

    fn to_f64(&mut self, k: Kind, v: Cv) -> Cv {
        match k {
            Kind::Int => self.b.ins().fcvt_from_sint(types::F64, v),
            _ => v,
        }
    }

    fn iconst(&mut self, v: i64) -> Cv {
        self.b.ins().iconst(types::I64, v)
    }

    fn bool_const(&mut self, v: bool) -> Cv {
        self.b.ins().iconst(types::I8, v as i64)
    }

    // ------------------------------------------------------------------------- expressions

    /// Emit a scalar operand: `Ok(None)` if control does not continue.
    fn scalar(&mut self, n: &Node) -> IResult<Option<(Kind, Cv)>> {
        match self.emit(n, true)? {
            CV::Never => Ok(None),
            CV::V(k, v) if v.len() == 1 => Ok(Some((k, v[0]))),
            CV::V(k, _) => Err(Bail(format!("expected a scalar, got {}", k.name()))),
        }
    }

    fn emit(&mut self, n: &Node, want: bool) -> IResult<CV> {
        use Node::*;
        Ok(match n {
            Const(v) => match v {
                Value::Int(i) => CV::V(Kind::Int, vec![self.iconst(*i)]),
                Value::Float(x) => CV::V(Kind::Float, vec![self.b.ins().f64const(*x)]),
                Value::Bool(x) => CV::V(Kind::Bool, vec![self.bool_const(*x)]),
                Value::Nothing => unit(),
                _ => return Err(Bail("constant".into())),
            },
            Local(s) => {
                let s = *s as usize;
                match self.spec.slots[s] {
                    Ty::K(k) => {
                        let vals = self.vars[s].clone().into_iter().map(|v| self.b.use_var(v)).collect();
                        CV::V(k, vals)
                    }
                    Ty::Bottom => self.dead(),
                }
            }
            SetLocal(s, v) => {
                let r = self.emit(v, true)?;
                if let CV::V(_, vals) = &r {
                    let vars = self.vars[*s as usize].clone();
                    for (var, val) in vars.iter().zip(vals) {
                        self.b.def_var(*var, *val);
                    }
                }
                r
            }
            Global(g) => match &self.it.globals[*g as usize] {
                Value::Int(i) => CV::V(Kind::Int, vec![self.iconst(*i)]),
                Value::Float(x) => CV::V(Kind::Float, vec![self.b.ins().f64const(*x)]),
                Value::Bool(x) => CV::V(Kind::Bool, vec![self.bool_const(*x)]),
                _ => return Err(Bail("global".into())),
            },
            Line(l) => {
                self.line = *l;
                unit()
            }
            Block(ns) => {
                let mut r = unit();
                for (i, x) in ns.iter().enumerate() {
                    r = self.emit(x, want && i + 1 == ns.len())?;
                }
                r
            }
            If(c, a, b) => self.emit_if(c, a, b, want)?,
            And(a, b) => self.emit_andor(a, b, true)?,
            Or(a, b) => self.emit_andor(a, b, false)?,
            Not(a) => match self.scalar(a)? {
                None => CV::Never,
                Some((_, v)) => CV::V(Kind::Bool, vec![self.b.ins().icmp_imm_s(IntCC::Equal, v, 0)]),
            },
            While(c, body) => {
                let header = self.b.create_block();
                let bodyb = self.b.create_block();
                let exit = self.b.create_block();
                self.b.ins().jump(header, &[]);
                self.b.switch_to_block(header);
                match self.scalar(c)? {
                    None => {}
                    Some((_, cv)) => {
                        self.b.ins().brif(cv, bodyb, &[], exit, &[]);
                    }
                }
                self.b.switch_to_block(bodyb);
                self.loops.push((header, exit));
                let r = self.emit(body, false)?;
                self.loops.pop();
                if let CV::V(..) = r {
                    self.b.ins().jump(header, &[]);
                }
                self.b.switch_to_block(exit);
                unit()
            }
            ForRange { slot, start, step, stop, body } => {
                let Some((_, a)) = self.scalar(start)? else { return Ok(CV::Never) };
                let st = match step {
                    None => Step::Const(1),
                    Some(s) => match &**s {
                        Const(Value::Int(k)) => Step::Const(*k),
                        s => match self.scalar(s)? {
                            None => return Ok(CV::Never),
                            Some((_, v)) => Step::Dyn(v),
                        },
                    },
                };
                let Some((_, b)) = self.scalar(stop)? else { return Ok(CV::Never) };
                self.emit_counted(Some(*slot), a, st, b, body, None)?
            }
            ForIter { pat, iter, body } => {
                let Pattern::Slot(slot) = pat else { return Err(Bail("pattern".into())) };
                if let Some(x) = eachindex_arg(self.it, iter) {
                    let CV::V(k, arr) = self.emit(x, true)? else { return Ok(CV::Never) };
                    let len = self.arr_len(k, &arr);
                    let one = self.iconst(1);
                    self.emit_counted(Some(*slot), one, Step::Const(1), len, body, None)?
                } else {
                    let CV::V(k, arr) = self.emit(iter, true)? else { return Ok(CV::Never) };
                    let len = self.arr_len(k, &arr);
                    let zero = self.iconst(0);
                    let one = self.iconst(1);
                    let last = self.b.ins().isub(len, one);
                    let elt = if k == Kind::VecF { types::F64 } else { types::I64 };
                    self.emit_counted(None, zero, Step::Const(1), last, body, Some((*slot, arr[1], elt)))?
                }
            }
            Return(v) => {
                let r = self.emit(v, true)?;
                if let CV::V(_, vals) = r {
                    let vals = self.ret_vals(vals);
                    self.b.ins().return_(&vals);
                }
                self.dead()
            }
            Break => {
                let (_, exit) = *self.loops.last().ok_or_else(|| Bail("break".into()))?;
                self.b.ins().jump(exit, &[]);
                self.dead()
            }
            Continue => {
                let (cont, _) = *self.loops.last().ok_or_else(|| Bail("continue".into()))?;
                self.b.ins().jump(cont, &[]);
                self.dead()
            }
            Bin(op, _, a, b) => {
                let Some(x) = self.scalar(a)? else { return Ok(CV::Never) };
                let Some(y) = self.scalar(b)? else { return Ok(CV::Never) };
                let yc = match &**b {
                    Const(v) => Some(v.clone()),
                    _ => None,
                };
                self.emit_bin(*op, x, y, yc)?
            }
            Neg(_, a) => match self.scalar(a)? {
                None => CV::Never,
                Some((Kind::Int, v)) => CV::V(Kind::Int, vec![self.b.ins().ineg(v)]),
                Some((Kind::Float, v)) => CV::V(Kind::Float, vec![self.b.ins().fneg(v)]),
                Some(_) => return Err(Bail("neg".into())),
            },
            Call { f, args, .. } => {
                let mut kinds = Vec::new();
                let mut flat = Vec::new();
                for a in args {
                    match self.emit(&a.node, true)? {
                        CV::Never => return Ok(CV::Never),
                        CV::V(k, v) => {
                            kinds.push(k);
                            flat.extend(v);
                        }
                    }
                }
                match infer::resolve(self.it, f, &kinds)? {
                    Target::Intr(i) => self.emit_intr(i, &kinds, &flat)?,
                    Target::User { fid, m } => {
                        let sid = *self.map.get(&(fid, m, kinds)).ok_or_else(|| Bail("callee not inferred".into()))?;
                        let callee = &self.specs[sid];
                        let Ty::K(rk) = callee.ret else { return Err(Bail("callee never returns".into())) };
                        let fr = match self.frefs.get(&sid) {
                            Some(r) => *r,
                            None => {
                                let r = self.module.declare_func_in_func(callee.func.ok_or_else(|| Bail("callee not declared".into()))?, self.b.func);
                                self.frefs.insert(sid, r);
                                r
                            }
                        };
                        let mut cargs = vec![self.ctx];
                        cargs.extend(flat);
                        let c = self.b.ins().call(fr, &cargs);
                        let res = self.b.inst_results(c).to_vec();
                        self.check_err(true);
                        CV::V(rk, res)
                    }
                }
            }
            Index(base, idx) => {
                let CV::V(k, arr) = self.emit(base, true)? else { return Ok(CV::Never) };
                let mut iv = Vec::new();
                for x in idx {
                    let Some((_, v)) = self.scalar(x)? else { return Ok(CV::Never) };
                    iv.push(v);
                }
                let addr = self.elt_addr(k, &arr, &iv);
                let (ek, ty) = if k == Kind::VecI { (Kind::Int, types::I64) } else { (Kind::Float, types::F64) };
                let v = self.b.ins().load(ty, MemFlagsData::trusted(), addr, 0);
                CV::V(ek, vec![v])
            }
            SetIndex { target, idx, val, .. } => {
                let LValue::Local(s) = target else { return Err(Bail("setindex".into())) };
                let Some((vk, v)) = self.scalar(val)? else { return Ok(CV::Never) };
                let mut iv = Vec::new();
                for x in idx {
                    let Some((_, i)) = self.scalar(x)? else { return Ok(CV::Never) };
                    iv.push(i);
                }
                let Ty::K(k) = self.spec.slots[*s as usize] else { return Err(Bail("setindex target".into())) };
                let arr: Vec<Cv> = self.vars[*s as usize].clone().into_iter().map(|var| self.b.use_var(var)).collect();
                let addr = self.elt_addr(k, &arr, &iv);
                let stored = if k == Kind::VecI { v } else { self.to_f64(vk, v) };
                self.b.ins().store(MemFlagsData::trusted(), stored, addr, 0);
                CV::V(vk, vec![v])
            }
            TypeAssert(v, _) => self.emit(v, want)?,
            other => return Err(Bail(format!("codegen: {}", infer::node_name(other)))),
        })
    }

    fn emit_if(&mut self, c: &Node, a: &Node, b: &Node, want: bool) -> IResult<CV> {
        let Some((_, cv)) = self.scalar(c)? else { return Ok(CV::Never) };
        let tb = self.b.create_block();
        let eb = self.b.create_block();
        let merge = self.b.create_block();
        self.b.ins().brif(cv, tb, &[], eb, &[]);
        let mut kind = None;
        for (blk, node) in [(tb, a), (eb, b)] {
            self.b.switch_to_block(blk);
            let r = self.emit(node, want)?;
            if let CV::V(k, vals) = r {
                if want {
                    if kind.is_none() {
                        kind = Some(k);
                        for v in &vals {
                            let t = self.b.func.dfg.value_type(*v);
                            self.b.append_block_param(merge, t);
                        }
                    } else if kind != Some(k) {
                        return Err(Bail("if branches differ".into()));
                    }
                    self.b.ins().jump(merge, &bargs(&vals));
                } else {
                    self.b.ins().jump(merge, &[]);
                    kind = Some(Kind::Nothing);
                }
            }
        }
        self.b.switch_to_block(merge);
        Ok(match kind {
            None => CV::Never,
            Some(k) if want => CV::V(k, self.b.block_params(merge).to_vec()),
            Some(_) => unit(),
        })
    }

    fn emit_andor(&mut self, a: &Node, b: &Node, is_and: bool) -> IResult<CV> {
        let Some((_, av)) = self.scalar(a)? else { return Ok(CV::Never) };
        let rhs = self.b.create_block();
        let merge = self.b.create_block();
        self.b.append_block_param(merge, types::I8);
        let short = self.bool_const(!is_and);
        if is_and {
            self.b.ins().brif(av, rhs, &[], merge, &[BlockArg::Value(short)]);
        } else {
            self.b.ins().brif(av, merge, &[BlockArg::Value(short)], rhs, &[]);
        }
        self.b.switch_to_block(rhs);
        if let Some((_, bv)) = self.scalar(b)? {
            self.b.ins().jump(merge, &[BlockArg::Value(bv)]);
        }
        self.b.switch_to_block(merge);
        Ok(CV::V(Kind::Bool, vec![self.b.block_params(merge)[0]]))
    }

    /// Counted loop `i = a, a+step, ...` while `i <= b` (`>=` for negative steps), as T0's
    /// `for_range`. With `elt`, the loop variable is instead the `i`-th element (0-based) of the
    /// array at `data`.
    fn emit_counted(&mut self, slot: Option<u32>, a: Cv, step: Step, b: Cv, body: &Node, elt: Option<(u32, Cv, Type)>) -> IResult<CV> {
        if let Step::Dyn(s) = step {
            let z = self.b.ins().icmp_imm_s(IntCC::Equal, s, 0);
            self.raise_if(z, "jit_raise_step0", &[]);
        }
        let counter = self.b.declare_var(types::I64);
        self.b.def_var(counter, a);
        let header = self.b.create_block();
        let bodyb = self.b.create_block();
        let cont = self.b.create_block();
        let exit = self.b.create_block();
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(header);
        let i = self.b.use_var(counter);
        let go = match step {
            Step::Const(k) if k > 0 => self.b.ins().icmp(IntCC::SignedLessThanOrEqual, i, b),
            Step::Const(_) => self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, i, b),
            Step::Dyn(s) => {
                let pos = self.b.ins().icmp_imm_s(IntCC::SignedGreaterThan, s, 0);
                let le = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, i, b);
                let neg = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, s, 0);
                let ge = self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, i, b);
                let x = self.b.ins().band(pos, le);
                let y = self.b.ins().band(neg, ge);
                self.b.ins().bor(x, y)
            }
        };
        self.b.ins().brif(go, bodyb, &[], exit, &[]);
        self.b.switch_to_block(bodyb);
        if let Some(s) = slot {
            let var = self.vars[s as usize][0];
            self.b.def_var(var, i);
        }
        if let Some((s, data, ty)) = elt {
            let off = self.b.ins().ishl_imm_u(i, 3);
            let addr = self.b.ins().iadd(data, off);
            let v = self.b.ins().load(ty, MemFlagsData::trusted(), addr, 0);
            let var = self.vars[s as usize][0];
            self.b.def_var(var, v);
        }
        self.loops.push((cont, exit));
        let r = self.emit(body, false)?;
        self.loops.pop();
        if let CV::V(..) = r {
            self.b.ins().jump(cont, &[]);
        }
        self.b.switch_to_block(cont);
        let i = self.b.use_var(counter);
        let next = match step {
            Step::Const(k) => self.b.ins().iadd_imm_s(i, k),
            Step::Dyn(s) => self.b.ins().iadd(i, s),
        };
        self.b.def_var(counter, next);
        self.b.ins().jump(header, &[]);
        self.b.switch_to_block(exit);
        Ok(unit())
    }

    fn arr_len(&mut self, k: Kind, arr: &[Cv]) -> Cv {
        match k {
            Kind::MatF => self.b.ins().imul(arr[2], arr[3]),
            _ => arr[2],
        }
    }

    /// Bounds-checked address of `arr[idx...]` (1-based).
    fn elt_addr(&mut self, k: Kind, arr: &[Cv], idx: &[Cv]) -> Cv {
        let lin;
        let ok;
        if idx.len() == 1 {
            let len = self.arr_len(k, arr);
            lin = self.b.ins().iadd_imm_s(idx[0], -1);
            ok = self.b.ins().icmp(IntCC::UnsignedLessThan, lin, len);
        } else {
            let i0 = self.b.ins().iadd_imm_s(idx[0], -1);
            let j0 = self.b.ins().iadd_imm_s(idx[1], -1);
            let oki = self.b.ins().icmp(IntCC::UnsignedLessThan, i0, arr[2]);
            let okj = self.b.ins().icmp(IntCC::UnsignedLessThan, j0, arr[3]);
            ok = self.b.ins().band(oki, okj);
            let col = self.b.ins().imul(j0, arr[2]);
            lin = self.b.ins().iadd(i0, col);
        }
        let bad = self.b.ins().icmp_imm_s(IntCC::Equal, ok, 0);
        let n = self.iconst(idx.len() as i64);
        let j = if idx.len() > 1 { idx[1] } else { self.iconst(0) };
        self.raise_if(bad, "jit_raise_bounds", &[arr[0], n, idx[0], j]);
        let off = self.b.ins().ishl_imm_u(lin, 3);
        self.b.ins().iadd(arr[1], off)
    }

    fn emit_intr(&mut self, i: Intr, kinds: &[Kind], args: &[Cv]) -> IResult<CV> {
        let k0 = kinds.first().copied().unwrap_or(Kind::Nothing);
        Ok(match i {
            Intr::Sqrt => {
                let x = self.to_f64(k0, args[0]);
                let zero = self.b.ins().f64const(0.0);
                let neg = self.b.ins().fcmp(FloatCC::LessThan, x, zero);
                let idx = self.iconst(j_vm::builtins::MATH1.iter().position(|m| m.0 == "sqrt").unwrap() as i64);
                self.raise_if(neg, "jit_raise_domain", &[idx, x]);
                CV::V(Kind::Float, vec![self.b.ins().sqrt(x)])
            }
            Intr::Math1(f) => {
                let x = self.to_f64(k0, args[0]);
                let idx = self.iconst(f as i64);
                let y = self.call_helper("jit_math1", &[idx, x])[0];
                // NaN from a non-NaN argument is a DomainError (as T0's `unary_float`)
                let ynan = self.b.ins().fcmp(FloatCC::Unordered, y, y);
                let xok = self.b.ins().fcmp(FloatCC::Ordered, x, x);
                let bad = self.b.ins().band(ynan, xok);
                self.raise_if(bad, "jit_raise_domain", &[idx, x]);
                CV::V(Kind::Float, vec![y])
            }
            Intr::Abs => match k0 {
                Kind::Int => CV::V(Kind::Int, vec![self.b.ins().iabs(args[0])]),
                _ => CV::V(Kind::Float, vec![self.b.ins().fabs(args[0])]),
            },
            Intr::Length => CV::V(Kind::Int, vec![self.arr_len(k0, args)]),
            Intr::Size => {
                // T0's `size(a, d)`: d < 1 is an error, dimensions past ndims are 1
                let nw = k0.words();
                let d = args[nw];
                let bad = self.b.ins().icmp_imm_s(IntCC::SignedLessThan, d, 1);
                self.raise_if(bad, "jit_raise_dim", &[]);
                let mut r = self.iconst(1);
                for (k, w) in (2..nw).enumerate().rev() {
                    let is = self.b.ins().icmp_imm_s(IntCC::Equal, d, k as i64 + 1);
                    r = self.b.ins().select(is, args[w], r);
                }
                CV::V(Kind::Int, vec![r])
            }
            Intr::ToFloat => CV::V(Kind::Float, vec![self.to_f64(k0, args[0])]),
            Intr::IsEven | Intr::IsOdd => {
                let bit = self.b.ins().band_imm_u(args[0], 1);
                let cc = if i == Intr::IsEven { IntCC::Equal } else { IntCC::NotEqual };
                CV::V(Kind::Bool, vec![self.b.ins().icmp_imm_s(cc, bit, 0)])
            }
        })
    }

    fn emit_bin(&mut self, op: BinOp, (ka, a): (Kind, Cv), (kb, b): (Kind, Cv), bconst: Option<Value>) -> IResult<CV> {
        use BinOp::*;
        let Some(rk) = bin_kind(op, ka, kb) else { return Err(Bail("binop".into())) };
        if ka == Kind::Int && kb == Kind::Int {
            let v = match op {
                Add => self.b.ins().iadd(a, b),
                Sub => self.b.ins().isub(a, b),
                Mul => self.b.ins().imul(a, b),
                Div => {
                    let x = self.to_f64(Kind::Int, a);
                    let y = self.to_f64(Kind::Int, b);
                    self.b.ins().fdiv(x, y)
                }
                Pow => match bconst {
                    Some(Value::Int(n)) if (0..=4).contains(&n) => {
                        let mut r = self.iconst(1);
                        for _ in 0..n {
                            r = self.b.ins().imul(r, a);
                        }
                        r
                    }
                    _ => {
                        let site = self.site();
                        let ctx = self.ctx;
                        let r = self.call_helper("jit_powi", &[ctx, site, a, b])[0];
                        self.check_err(false);
                        r
                    }
                },
                Rem | IntDiv => match bconst {
                    Some(Value::Int(c)) if c != 0 && c != -1 => {
                        if op == Rem {
                            self.b.ins().srem(a, b)
                        } else {
                            self.b.ins().sdiv(a, b)
                        }
                    }
                    _ => {
                        let site = self.site();
                        let ctx = self.ctx;
                        let r = self.call_helper(if op == Rem { "jit_rem" } else { "jit_div" }, &[ctx, site, a, b])[0];
                        self.check_err(false);
                        r
                    }
                },
                Lt => self.b.ins().icmp(IntCC::SignedLessThan, a, b),
                Le => self.b.ins().icmp(IntCC::SignedLessThanOrEqual, a, b),
                Gt => self.b.ins().icmp(IntCC::SignedGreaterThan, a, b),
                Ge => self.b.ins().icmp(IntCC::SignedGreaterThanOrEqual, a, b),
                Eq | Egal => self.b.ins().icmp(IntCC::Equal, a, b),
                Ne | NotEgal => self.b.ins().icmp(IntCC::NotEqual, a, b),
            };
            return Ok(CV::V(rk, vec![v]));
        }
        // at least one Float
        if matches!(op, Egal | NotEgal) {
            let v = if ka == kb {
                let x = self.b.ins().bitcast(types::I64, MemFlagsData::new(), a);
                let y = self.b.ins().bitcast(types::I64, MemFlagsData::new(), b);
                self.b.ins().icmp(if op == Egal { IntCC::Equal } else { IntCC::NotEqual }, x, y)
            } else {
                self.bool_const(op == NotEgal)
            };
            return Ok(CV::V(Kind::Bool, vec![v]));
        }
        let x = self.to_f64(ka, a);
        if op == Pow {
            // exponent known at compile time: T0's `pow_int` table
            let n = match (&bconst, kb) {
                (Some(Value::Int(n)), _) => Some(*n),
                (Some(Value::Float(c)), _) if c.fract() == 0.0 && c.abs() < 1024.0 => Some(*c as i64),
                _ => None,
            };
            let v = match n {
                Some(0) => self.b.ins().f64const(1.0),
                Some(1) => x,
                Some(2) => self.b.ins().fmul(x, x),
                Some(3) => {
                    let x2 = self.b.ins().fmul(x, x);
                    self.b.ins().fmul(x2, x)
                }
                Some(-1) => {
                    let one = self.b.ins().f64const(1.0);
                    self.b.ins().fdiv(one, x)
                }
                Some(-2) => {
                    let one = self.b.ins().f64const(1.0);
                    let x2 = self.b.ins().fmul(x, x);
                    self.b.ins().fdiv(one, x2)
                }
                Some(n) => {
                    let nv = self.iconst(n);
                    self.call_helper("jit_pow_fi", &[x, nv])[0]
                }
                None if kb == Kind::Int && ka == Kind::Float => self.call_helper("jit_pow_fi", &[x, b])[0],
                None => {
                    let y = self.to_f64(kb, b);
                    let site = self.site();
                    let ctx = self.ctx;
                    let r = self.call_helper("jit_powf", &[ctx, site, x, y])[0];
                    self.check_err(false);
                    r
                }
            };
            return Ok(CV::V(Kind::Float, vec![v]));
        }
        let y = self.to_f64(kb, b);
        let v = match op {
            Add => self.b.ins().fadd(x, y),
            Sub => self.b.ins().fsub(x, y),
            Mul => self.b.ins().fmul(x, y),
            Div => self.b.ins().fdiv(x, y),
            Rem => self.call_helper("jit_fmod", &[x, y])[0],
            IntDiv => {
                let q = self.b.ins().fdiv(x, y);
                self.b.ins().trunc(q)
            }
            Lt => self.b.ins().fcmp(FloatCC::LessThan, x, y),
            Le => self.b.ins().fcmp(FloatCC::LessThanOrEqual, x, y),
            Gt => self.b.ins().fcmp(FloatCC::GreaterThan, x, y),
            Ge => self.b.ins().fcmp(FloatCC::GreaterThanOrEqual, x, y),
            Eq => self.b.ins().fcmp(FloatCC::Equal, x, y),
            Ne => self.b.ins().fcmp(FloatCC::NotEqual, x, y),
            Pow | Egal | NotEgal => unreachable!(),
        };
        Ok(CV::V(rk, vec![v]))
    }
}

#[derive(Clone, Copy)]
enum Step {
    Const(i64),
    Dyn(Cv),
}
