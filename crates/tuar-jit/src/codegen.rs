//! Cranelift code generation for a typed specialisation of the SSA IR.
//!
//! Values are flattened into Cranelift values per `Kind` (Bool → i8, Int → i64, Float → f64,
//! arrays → (Rc pointer, data pointer, dims...) as i64). SSA blocks map one-to-one to Cranelift
//! blocks, block parameters to block parameters. Reference counting is explicit in the IR
//! (`rc.rs`). Errors call a runtime helper that records the error in the `JitCtx`; the function
//! then releases what the instruction's `Unwind` lists and returns dummy values, and every caller
//! checks the context's error flag after a call and unwinds the same way, adding its stack-trace
//! frame.
//!
//! Native functions return their result flattened (arrays: all words, with a reference for the
//! caller), followed for in-out functions by the final value of the in-out argument.
use crate::infer::{Bail, IResult, Intr, Target, Ty, bin_kind};
use crate::ir::{Check, Func, Lit, Op, Term, Unrolled, Unwind, V};
use crate::rt::{RtDesc, RtFn};
use crate::{Jit, Spec};
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{
    AbiParam, Block, BlockArg, FuncRef, Function, InstBuilder, MemFlagsData, Signature, StackSlotData, StackSlotKind, Type, UserFuncName, Value as Cv, types,
};
use cranelift_codegen::isa::CallConv;
use cranelift_frontend::FunctionBuilder;
use cranelift_module::{FuncId, Linkage, Module};
use tuar_vm::interp::Interp;
use tuar_vm::lower::BinOp;
use tuar_vm::tier::Kind;
use tuar_vm::value::{Sym, Value};
use std::collections::HashMap;

mod simd;

pub fn abi_param(c: char) -> AbiParam {
    match c {
        'i' => AbiParam::new(types::I64),
        'f' => AbiParam::new(types::F64),
        _ => unreachable!(),
    }
}

/// Cranelift types of a kind's flattened representation.
fn kind_types(k: Kind) -> Vec<Type> {
    match k {
        Kind::Nothing | Kind::Func(_) | Kind::Const(_) => vec![],
        Kind::Bool => vec![types::I8],
        Kind::Int => vec![types::I64],
        Kind::Float => vec![types::F64],
        Kind::VecF | Kind::VecI | Kind::VecB | Kind::VecG | Kind::IdxG => vec![types::I64; 3],
        Kind::MatF | Kind::MatI | Kind::MatG => vec![types::I64; 4],
        Kind::Arr3F | Kind::Arr3I => vec![types::I64; 5],
        Kind::Struct(def) => tuar_vm::tier::struct_layout(def).expect("struct layout").iter().flat_map(|f| kind_types(*f)).collect(),
        Kind::Tuple(_) | Kind::Closure(_) | Kind::SArr(_) | Kind::NTuple(_) => k.elts().unwrap().iter().flat_map(|e| kind_types(*e)).collect(),
        Kind::Rec(_) | Kind::MRef(_) => vec![types::I64],
    }
}

fn ty_types(t: Ty) -> Vec<Type> {
    match t {
        Ty::K(k) => kind_types(k),
        Ty::Bottom => vec![],
    }
}

/// Types a native function returns: the result, then (in-out) the final in-out arguments.
pub fn ret_sig(s: &Spec) -> Vec<Type> {
    let mut v = ty_types(s.t.ret);
    for (k, p) in s.params.iter().enumerate().take(64) {
        if s.inout >> k & 1 != 0 {
            v.extend(kind_types(*p));
        }
    }
    v
}

pub fn native_sig(_m: &dyn Module, s: &Spec) -> Signature {
    let mut sig = Signature::new(CallConv::Tail);
    sig.params.push(AbiParam::new(types::I64));
    for k in &s.params {
        for t in kind_types(*k) {
            sig.params.push(AbiParam::new(t));
        }
    }
    for t in ret_sig(s) {
        sig.returns.push(AbiParam::new(t));
    }
    sig
}

pub fn entry_sig(m: &dyn Module) -> Signature {
    let mut sig = m.make_signature();
    for _ in 0..3 {
        sig.params.push(AbiParam::new(types::I64));
    }
    sig
}

/// Cranelift type of an array kind's elements.
fn elt_type(k: Kind) -> Type {
    match k {
        Kind::VecI | Kind::MatI | Kind::Arr3I => types::I64,
        Kind::VecB => types::I8,
        _ => types::F64,
    }
}

/// Byte offset of linear (0-based) element `lin` of an array of kind `k`.
fn elt_offset(g: &mut Gen, k: Kind, lin: Cv) -> Cv {
    if k == Kind::VecB { lin } else { g.b.ins().ishl_imm_u(lin, 3) }
}

fn bargs(vals: &[Cv]) -> Vec<BlockArg> {
    vals.iter().map(|v| BlockArg::Value(*v)).collect()
}

/// `entry(ctx, args, ret)`: unpack flattened words, call the native function, store the result.
pub fn gen_entry(jit: &mut Jit, sid: usize, id: FuncId) -> IResult<Function> {
    let spec = &jit.specs[sid];
    let module = jit.module.get();
    let tc = module.target_config();
    let mut func = Function::with_name_signature(UserFuncName::user(1, id.as_u32()), entry_sig(module));
    let callee = module.declare_func_in_func(spec.func.unwrap(), &mut func);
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
            let v = if t == types::I8 {
                let w = b.ins().load(types::I64, fl, argp, off);
                b.ins().ireduce(types::I8, w)
            } else {
                b.ins().load(t, fl, argp, off)
            };
            args.push(v);
            off += 8;
        }
    }
    let call = b.ins().call(callee, &args);
    let res = b.inst_results(call).to_vec();
    for (i, r) in res.iter().enumerate() {
        let r = if b.func.dfg.value_type(*r) == types::I8 { b.ins().uextend(types::I64, *r) } else { *r };
        b.ins().store(fl, r, retp, 8 * i as i32);
    }
    b.ins().return_(&[]);
    b.seal_all_blocks();
    b.finalize(tc);
    Ok(func)
}

struct Gen<'a, 'b> {
    b: FunctionBuilder<'b>,
    module: &'a mut dyn Module,
    /// Building the precompiled image: descriptors and sites are recorded here, by symbol.
    aot: Option<&'a mut crate::aot::AotOut>,
    specs: &'a [Spec],
    map: &'a HashMap<(u32, u32, Vec<Kind>), usize>,
    helpers: &'a HashMap<&'static str, FuncId>,
    spec: &'a Spec,
    f: &'a Func,
    /// Cranelift values of every SSA value.
    vals: Vec<Vec<Cv>>,
    blocks: Vec<Option<Block>>,
    /// Constant operands (for strength reduction of `^`, `%`, `÷`).
    consts: Vec<Option<Lit>>,
    /// Final in-out arguments returned by each in-out call, by position (read by `Final`,
    /// `FinalAt`).
    finals: HashMap<(V, u32), Vec<Cv>>,
    /// What to release if the instruction being emitted raises.
    unwind: Unwind,
    ctx: Cv,
    line: u32,
    hrefs: HashMap<&'static str, FuncRef>,
    frefs: HashMap<usize, FuncRef>,
    sites: Vec<tuar_vm::interp::Frame>,
    site_base: u32,
    site_ids: HashMap<u32, u32>,
    /// Field names of every struct type.
    fields: Vec<Vec<Sym>>,
    /// Block parameters replaced by the value whose buffer they always hold.
    alias: HashMap<V, V>,
    /// Generic function of each operator (arithmetic on arrays calls it through the runtime).
    op_fids: HashMap<BinOp, u32>,
}

pub fn gen_native(jit: &mut Jit, it: &mut Interp, sid: usize) -> IResult<Function> {
    let Jit { module, specs, map, helpers, fctx, aot, .. } = jit;
    let module = module.get();
    let spec = &specs[sid];
    let sig = native_sig(module, spec);
    let mut func = Function::with_name_signature(UserFuncName::user(0, spec.func.unwrap().as_u32()), sig);
    let site_base = match aot {
        Some(a) => crate::aot::AOT_SITE_BIT | a.sites.len() as u32,
        None => it.jit_ctx.sites.len() as u32,
    };
    let tc = module.target_config();
    let f = spec.code.as_ref().ok_or_else(|| Bail("no IR".into()))?;
    let mut consts = vec![None; f.nvals as usize];
    for &b in &f.rpo {
        for inst in &f.blocks[b as usize].insts {
            if let Op::Const(l) = inst.op {
                consts[inst.dst as usize] = Some(l);
            }
        }
    }
    let (sites, res) = {
        let b = FunctionBuilder::new(&mut func, fctx);
        let mut g = Gen {
            b,
            module,
            aot: aot.as_mut(),
            specs,
            map,
            helpers,
            spec,
            f,
            vals: vec![Vec::new(); f.nvals as usize],
            blocks: vec![None; f.blocks.len()],
            consts,
            finals: HashMap::new(),
            unwind: Unwind::default(),
            ctx: Cv::from_u32(0),
            line: spec.lam.line,
            hrefs: HashMap::new(),
            frefs: HashMap::new(),
            sites: Vec::new(),
            site_base,
            site_ids: HashMap::new(),
            fields: it.types.structs.iter().map(|d| d.fields.clone()).collect(),
            alias: HashMap::new(),
            op_fids: {
                let mut m = HashMap::new();
                for &b in &f.rpo {
                    for inst in &f.blocks[b as usize].insts {
                        if let Op::Bin(op, ..) = inst.op {
                            if let Some(Value::Func(fid)) = it.global_value(op.name()) {
                                m.insert(op, *fid);
                            }
                        }
                    }
                }
                m
            },
        };
        let r = g.body();
        let Gen { b, sites, .. } = g;
        if r.is_ok() {
            b.finalize(tc);
        }
        (sites, r)
    };
    res?;
    match &mut jit.aot {
        Some(a) => a.sites.extend(sites),
        None => it.jit_ctx.sites.extend(sites),
    }
    Ok(func)
}

impl<'a, 'b> Gen<'a, 'b> {
    fn ty(&self, v: V) -> Ty {
        self.spec.ctys[v as usize]
    }

    fn kind(&self, v: V) -> Kind {
        match self.ty(v) {
            Ty::K(k) => k,
            Ty::Bottom => Kind::Nothing,
        }
    }

    fn it_fields(&self, def: u32) -> Vec<Sym> {
        self.fields[def as usize].clone()
    }

    fn val(&self, v: V) -> Cv {
        self.vals[v as usize][0]
    }

    /// Array block parameters that always hold the same buffer as one value (e.g. an array a
    /// loop updates in place: each `x[i] = v` is a new SSA value of the same buffer). They get
    /// that value's words instead of block parameters, so loops do not shuffle them around.
    fn same_buffer_params(&self) -> HashMap<V, V> {
        let f = self.f;
        // results that are their operand's buffer
        let mut ident: HashMap<V, V> = HashMap::new();
        for &b in &f.rpo {
            for inst in &f.blocks[b as usize].insts {
                if let Op::SetElt(a, ..) | Op::SetIndex(a, ..) | Op::TypeAssert(a, _) = &inst.op {
                    if self.kind(inst.dst).is_array() {
                        ident.insert(inst.dst, *a);
                    }
                }
            }
        }
        let mut alias: HashMap<V, V> = HashMap::new();
        let root = |alias: &HashMap<V, V>, mut v: V| loop {
            match ident.get(&v).or_else(|| alias.get(&v)) {
                Some(w) => v = *w,
                None => return v,
            }
        };
        // incoming arguments of each block parameter
        let mut incoming: HashMap<V, Vec<V>> = HashMap::new();
        for &b in &f.rpo {
            for e in f.term(b).edges() {
                for (p, a) in f.blocks[e.to as usize].params.iter().zip(&e.args) {
                    incoming.entry(*p).or_default().push(*a);
                }
            }
        }
        loop {
            let mut changed = false;
            for &b in &f.rpo[1..] {
                for &p in &f.blocks[b as usize].params {
                    if alias.contains_key(&p) || !self.kind(p).is_array() {
                        continue;
                    }
                    let mut same: Option<V> = None;
                    let mut ok = true;
                    for a in incoming.get(&p).map(|v| v.as_slice()).unwrap_or(&[]) {
                        let r = root(&alias, *a);
                        if r == p || Some(r) == same || self.ty(*a) != self.ty(p) {
                            ok &= self.ty(*a) == self.ty(p);
                            continue;
                        }
                        if same.is_some() {
                            ok = false;
                            break;
                        }
                        same = Some(r);
                    }
                    if let (true, Some(w)) = (ok, same) {
                        alias.insert(p, w);
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        alias.keys().map(|p| (*p, root(&alias, *p))).collect()
    }

    fn body(&mut self) -> IResult<()> {
        let f = self.f;
        self.alias = self.same_buffer_params();
        // blocks and their parameters first: edges may point forward
        for &bb in &f.rpo {
            let blk = self.b.create_block();
            self.blocks[bb as usize] = Some(blk);
            if bb == 0 {
                self.b.append_block_params_for_function_params(blk);
                let ps = self.b.block_params(blk).to_vec();
                self.ctx = ps[0];
                let mut i = 1;
                for &p in &f.blocks[0].params {
                    let n = ty_types(self.ty(p)).len();
                    self.vals[p as usize] = ps[i..i + n].to_vec();
                    i += n;
                }
            } else {
                for &p in &f.blocks[bb as usize].params {
                    if self.alias.contains_key(&p) {
                        continue;
                    }
                    let vs = ty_types(self.ty(p)).into_iter().map(|t| self.b.append_block_param(blk, t)).collect();
                    self.vals[p as usize] = vs;
                }
            }
        }
        for &bb in &f.rpo {
            self.b.switch_to_block(self.blocks[bb as usize].unwrap());
            for &p in &f.blocks[bb as usize].params {
                if let Some(w) = self.alias.get(&p) {
                    // `w` dominates the block, so its words are emitted already
                    self.vals[p as usize] = self.vals[*w as usize].clone();
                }
            }
            if bb == 0 && f.calls_user {
                // stack check (only functions that call others can recurse)
                let sp = self.b.ins().get_stack_pointer(types::I64);
                let lim = self.b.ins().load(types::I64, MemFlagsData::trusted(), self.ctx, 8);
                let bad = self.b.ins().icmp(IntCC::UnsignedLessThan, sp, lim);
                self.line = self.spec.lam.line;
                // owned parameters are ours to release; an in-out argument goes back
                let mut u = Unwind::default();
                for (i, p) in f.blocks[0].params.iter().enumerate() {
                    if self.spec.owned[i] {
                        if f.inout && i == 0 {
                            u.set_final = Some(*p);
                        } else {
                            u.dec.push(*p);
                        }
                    } else if f.inout && i == 0 {
                        u.set_final = Some(*p);
                        u.final_inc = true;
                    }
                }
                self.unwind = u;
                self.raise_if(bad, "jit_raise_stack", &[]);
            }
            let simd = f.unrolled.iter().find(|u| u.block == bb).is_some_and(|u| self.emit_simd(u));
            let mut dead = false;
            if !simd {
                for inst in &f.blocks[bb as usize].insts {
                    self.line = inst.line;
                    self.unwind = inst.unwind.clone();
                    let out = self.emit(&inst.op, inst.dst)?;
                    self.vals[inst.dst as usize] = out;
                    if matches!(inst.op, Op::Call { .. }) && self.ty(inst.dst) == Ty::Bottom {
                        // a builtin that always raises (`error`): the rest of the block never runs
                        self.return_dummy();
                        dead = true;
                        break;
                    }
                }
            }
            if dead {
                continue;
            }
            match f.term(bb) {
                Term::Unreachable => self.return_dummy(),
                Term::Jump(e) => {
                    let args = self.edge_args(e.to, &e.args);
                    let to = self.blocks[e.to as usize].unwrap();
                    self.b.ins().jump(to, &bargs(&args));
                }
                Term::Br(c, x, y) => {
                    let (xa, ya) = (self.edge_args(x.to, &x.args), self.edge_args(y.to, &y.args));
                    let (xb, yb) = (self.blocks[x.to as usize].unwrap(), self.blocks[y.to as usize].unwrap());
                    let c = self.val(*c);
                    self.b.ins().brif(c, xb, &bargs(&xa), yb, &bargs(&ya));
                }
                Term::Ret(v, x) => {
                    let mut vals = self.coerce(*v, self.spec.t.ret);
                    for x in x {
                        vals.extend(self.vals[*x as usize].clone());
                    }
                    self.b.ins().return_(&vals);
                }
            }
        }
        self.b.seal_all_blocks();
        Ok(())
    }

    /// `v` as a value of type `t` (an undefined value on a path that never uses it: zeros).
    fn coerce(&mut self, v: V, t: Ty) -> Vec<Cv> {
        if self.ty(v) == t {
            return self.vals[v as usize].clone();
        }
        self.zeros(t)
    }

    fn zeros(&mut self, t: Ty) -> Vec<Cv> {
        ty_types(t)
            .into_iter()
            .map(|ty| match ty {
                types::F64 => self.b.ins().f64const(0.0),
                ty => self.b.ins().iconst(ty, 0),
            })
            .collect()
    }

    fn edge_args(&mut self, to: u32, args: &[V]) -> Vec<Cv> {
        let params = &self.f.blocks[to as usize].params;
        let mut out = Vec::new();
        for (p, a) in params.iter().zip(args) {
            if self.alias.contains_key(p) {
                continue;
            }
            let t = self.ty(*p);
            out.extend(self.coerce(*a, t));
        }
        out
    }

    // ------------------------------------------------------------------------- helpers

    fn site(&mut self) -> Cv {
        let line = self.line;
        let id = match self.site_ids.get(&line) {
            Some(id) => *id,
            None => {
                let id = self.site_base + self.sites.len() as u32;
                let (l, at) = crate::inline::split_line(line);
                self.sites.push(match at {
                    None => (self.spec.name.clone(), l, self.spec.lam.file.clone()),
                    Some(i) => {
                        let x = &self.f.inlined[i];
                        (x.name.clone(), l, x.file.clone())
                    }
                });
                self.site_ids.insert(line, id);
                id
            }
        };
        self.b.ins().iconst(types::I64, id as i64)
    }

    /// Address of a runtime-call descriptor: baked into JIT code (the descriptor lives as long as
    /// the code, which is never freed); an imported symbol `jaot_d<k>` in the precompiled image,
    /// resolved when the image is loaded.
    fn desc_value(&mut self, desc: RtDesc) -> Cv {
        match &mut self.aot {
            None => {
                let p = Box::into_raw(Box::new(desc)) as i64;
                self.iconst(p)
            }
            Some(a) => {
                let k = a.descs.len();
                a.descs.push(desc);
                let id = self.module.declare_data(&format!("jaot_d{k}"), Linkage::Import, false, false).expect("declare descriptor");
                let gv = self.module.declare_data_in_func(id, self.b.func);
                self.b.ins().symbol_value(types::I64, gv)
            }
        }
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
        for t in ret_sig(self.spec) {
            vals.push(match t {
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
        self.release();
        self.return_dummy();
        self.b.switch_to_block(cont);
    }

    /// Error path: release what the current instruction's `Unwind` lists.
    fn release(&mut self) {
        // the functions this instruction was inlined into, innermost first
        let line = self.line;
        while let (_, Some(i)) = crate::inline::split_line(self.line) {
            self.line = self.f.inlined[i].call;
            let site = self.site();
            let ctx = self.ctx;
            self.call_helper("jit_trace", &[ctx, site]);
        }
        self.line = line;
        let u = self.unwind.clone();
        for v in &u.dec {
            for rc in self.refs(*v) {
                self.call_helper("jit_dec", &[rc]);
            }
        }
        if u.drop_callee_final {
            let ctx = self.ctx;
            self.call_helper("jit_drop_final", &[ctx]);
        }
        // (only an array goes back: any other in-out argument is the value passed in)
        if let Some(x) = u.set_final.filter(|x| self.kind(*x).is_array()) {
            let rc = self.vals[x as usize][0];
            if u.final_inc {
                self.call_helper("jit_inc", &[rc]);
            }
            let ctx = self.ctx;
            self.call_helper("jit_set_final", &[ctx, rc]);
        }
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
        self.release();
        self.return_dummy();
        self.b.switch_to_block(cont);
    }

    /// The `Rc` pointers of the arrays a value holds (itself, or inside a tuple).
    fn refs(&self, v: V) -> Vec<Cv> {
        let vals = &self.vals[v as usize];
        self.kind(v).ref_words().into_iter().map(|w| vals[w]).collect()
    }

    /// Element `i` of tuple `t`: its words, with a reference to each array in it.
    fn part(&mut self, t: V, i: usize) -> IResult<Vec<Cv>> {
        let Some(elts) = self.kind(t).elts() else { return Err(Bail("part of a non-tuple".into())) };
        let e = *elts.get(i).ok_or_else(|| Bail("tuple index".into()))?;
        let off: usize = elts[..i].iter().map(|k| k.words()).sum();
        let ws = self.vals[t as usize][off..off + e.words()].to_vec();
        for w in e.ref_words() {
            self.inc(ws[w]);
        }
        Ok(ws)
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

    // ------------------------------------------------------------------------- instructions

    fn emit(&mut self, op: &Op, dst: V) -> IResult<Vec<Cv>> {
        Ok(match op {
            Op::Undef => {
                let t = self.ty(dst);
                self.zeros(t)
            }
            Op::Const(l) => match l {
                Lit::Nothing => vec![],
                Lit::Int(i) => vec![self.iconst(*i)],
                Lit::Float(x) => vec![self.b.ins().f64const(*x)],
                Lit::Bool(x) => vec![self.b.ins().iconst(types::I8, *x as i64)],
                Lit::Func(_) | Lit::Const(_) => vec![],
                // (never freed or changed: the pool keeps a reference)
                Lit::Arr(id) => {
                    let a = tuar_vm::tier::const_array(*id);
                    let mut ws = vec![self.iconst(std::rc::Rc::as_ptr(&a) as i64), self.iconst(tuar_vm::tier::arr_data_ptr(&a) as i64)];
                    for d in &a.dims {
                        ws.push(self.iconst(*d as i64));
                    }
                    ws
                }
            },
            Op::CallVal { .. } | Op::BcastVal { .. } | Op::Bail(_) => return Err(Bail("not specialised".into())),
            Op::Bin(op, a, b) if self.kind(*a).is_array() || self.kind(*b).is_array() => {
                let fid = *self.op_fids.get(op).ok_or_else(|| Bail(format!("operator {}", op.name())))?;
                self.emit_rt(RtFn::Builtin(fid), &[*a, *b], dst, false)
            }
            Op::Bin(op, a, b) => {
                let x = (self.kind(*a), self.val(*a));
                let y = (self.kind(*b), self.val(*b));
                vec![self.emit_bin(*op, x, y, self.consts[*b as usize])?]
            }
            Op::Neg(a) => {
                let v = self.val(*a);
                vec![if self.kind(*a) == Kind::Int { self.b.ins().ineg(v) } else { self.b.ins().fneg(v) }]
            }
            Op::Not(a) => {
                let v = self.val(*a);
                vec![self.b.ins().icmp_imm_s(IntCC::Equal, v, 0)]
            }
            Op::And(a, b) => {
                let (x, y) = (self.val(*a), self.val(*b));
                vec![self.b.ins().band(x, y)]
            }
            Op::Or(a, b) => {
                let (x, y) = (self.val(*a), self.val(*b));
                vec![self.b.ins().bor(x, y)]
            }
            Op::Bcast { f, op, args } => self.emit_rt(RtFn::Broadcast(f.clone(), *op), args, dst, false),
            Op::NewStruct(def, xs) => {
                let layout = tuar_vm::tier::struct_layout(*def).ok_or_else(|| Bail("struct layout".into()))?;
                let mut out = Vec::with_capacity(xs.len());
                for (x, fk) in xs.iter().zip(layout.iter()) {
                    let v = self.val(*x);
                    out.push(if *fk == Kind::Float { self.to_f64(self.kind(*x), v) } else { v });
                }
                out
            }
            Op::MkTuple(xs) | Op::MkNamed(_, xs) | Op::MkClosure(_, xs) => xs.iter().flat_map(|x| self.vals[*x as usize].clone()).collect(),
            Op::MkFixed(id, xs) => {
                let float = tuar_vm::tier::sarr_parts(*id).1.first() == Some(&Kind::Float);
                let mut out = Vec::with_capacity(xs.len());
                for x in xs {
                    let v = self.val(*x);
                    let k = self.kind(*x);
                    out.push(if float { self.to_f64(k, v) } else { v });
                }
                out
            }
            Op::Part(t, i) => self.part(*t, *i as usize)?,
            Op::GetField(o, field) | Op::FieldPart(o, field, _) if matches!(self.kind(*o), Kind::MRef(_) | Kind::Rec(_)) => {
                // a field of a struct held by reference (`rt::jit_field`)
                let (def, fs) = match self.kind(*o) {
                    Kind::MRef(id) => tuar_vm::tier::mref_parts(id),
                    Kind::Rec(id) => tuar_vm::tier::rec_parts(id),
                    _ => unreachable!(),
                };
                let i = self.it_fields(def).iter().position(|f| f == field).ok_or_else(|| Bail("field".into()))?;
                let part = if let Op::FieldPart(_, _, j) = op { Some(*j) } else { None };
                let k = match part {
                    Some(j) => *fs[i].elts().and_then(|es| es.get(j as usize).copied()).as_ref().ok_or_else(|| Bail("element of a field".into()))?,
                    None => fs[i],
                };
                let plan = crate::rt::FieldPlan::new(matches!(self.kind(*o), Kind::MRef(_)), def, i, fs[i], part);
                // (never freed, like the code)
                let plan: &'static crate::rt::FieldPlan = Box::leak(Box::new(plan));
                let p = self.vals[*o as usize][0];
                // read here when nothing stands in the way, else by the call
                let cold = self.b.create_block();
                let cont = self.b.create_block();
                self.b.set_cold_block(cold);
                let outs: Vec<Cv> = kind_types(k).into_iter().map(|t| self.b.append_block_param(cont, t)).collect();
                if let Some(ws) = self.inline_field(p, plan, cold) {
                    let args: Vec<BlockArg> = ws.into_iter().map(BlockArg::Value).collect();
                    self.b.ins().jump(cont, &args);
                } else {
                    self.b.ins().jump(cold, &[]);
                }
                self.b.switch_to_block(cold);
                let ss = self.b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, (8 * k.words().max(1)) as u32, 3));
                let outp = self.b.ins().stack_addr(types::I64, ss, 0);
                let (ctx, site) = (self.ctx, self.site());
                let pv = self.iconst(plan as *const crate::rt::FieldPlan as i64);
                self.call_helper("jit_field", &[ctx, site, p, pv, outp]);
                self.check_err(false);
                let mut out = Vec::new();
                for (j, t) in kind_types(k).into_iter().enumerate() {
                    out.push(if t == types::I8 {
                        let w = self.b.ins().stack_load(types::I64, types::I64, ss, 8 * j as i32);
                        self.b.ins().ireduce(types::I8, w)
                    } else {
                        self.b.ins().stack_load(types::I64, t, ss, 8 * j as i32)
                    });
                }
                let args: Vec<BlockArg> = out.into_iter().map(BlockArg::Value).collect();
                self.b.ins().jump(cont, &args);
                self.b.switch_to_block(cont);
                outs
            }
            Op::FieldPart(..) => return Err(Bail("field access".into())),
            Op::GetField(o, field) => {
                let Kind::Struct(def) = self.kind(*o) else { return Err(Bail("field access".into())) };
                let i = self.it_fields(def).iter().position(|f| f == field).ok_or_else(|| Bail("field".into()))?;
                // one word per field
                vec![self.vals[*o as usize][i]]
            }
            Op::Call { args, site, inout, name, .. } => {
                let kinds: Vec<Kind> = args.iter().map(|a| self.kind(*a)).collect();
                let flat: Vec<Cv> = args.iter().flat_map(|a| self.vals[*a as usize].clone()).collect();
                match self.spec.t.targets[*site as usize].ok_or_else(|| Bail("unresolved call".into()))? {
                    Target::Intr(Intr::Check(fid)) => {
                        // parameter check: the runtime builtin runs (and raises) only when it fails
                        let ok = flat[0];
                        let cold = self.b.create_block();
                        let cont = self.b.create_block();
                        self.b.set_cold_block(cold);
                        self.b.ins().brif(ok, cont, &[], cold, &[]);
                        self.b.switch_to_block(cold);
                        self.emit_rt(RtFn::Builtin(fid), args, dst, false);
                        self.b.ins().jump(cont, &[]);
                        self.b.switch_to_block(cont);
                        vec![]
                    }
                    Target::Intr(Intr::ToInt(mode, fid)) => {
                        // in range: native; otherwise the builtin raises T0's InexactError
                        let x = self.to_f64(kinds[1], flat[0]);
                        let y = match mode {
                            0 => self.b.ins().floor(x),
                            1 => self.b.ins().ceil(x),
                            2 => self.b.ins().nearest(x),
                            _ => self.b.ins().trunc(x),
                        };
                        let ay = self.b.ins().fabs(y);
                        let lim = self.b.ins().f64const(9.2e18);
                        let ok = self.b.ins().fcmp(FloatCC::LessThanOrEqual, ay, lim);
                        let fast = self.b.create_block();
                        let cold = self.b.create_block();
                        let cont = self.b.create_block();
                        let r = self.b.append_block_param(cont, types::I64);
                        self.b.set_cold_block(cold);
                        self.b.ins().brif(ok, fast, &[], cold, &[]);
                        self.b.switch_to_block(fast);
                        let n = self.b.ins().fcvt_to_sint(types::I64, y);
                        self.b.ins().jump(cont, &[BlockArg::Value(n)]);
                        self.b.switch_to_block(cold);
                        let v = self.emit_rt(RtFn::Builtin(fid), args, dst, false);
                        self.b.ins().jump(cont, &[BlockArg::Value(v[0])]);
                        self.b.switch_to_block(cont);
                        vec![r]
                    }
                    Target::Intr(i) => self.emit_intr(i, &kinds, &flat)?,
                    Target::Rt(fid) => match (*inout, self.mpath_code(name, args, dst), self.mfield_code(name, args, dst)) {
                        (false, Some((code, float)), _) => self.emit_mpath(fid, args, dst, code, float),
                        (false, None, Some(code)) => self.emit_mfield(fid, args, dst, code),
                        _ if self.aot.is_none() && self.small_builtin(name, args, dst, *inout) => match (&**name, &kinds[..]) {
                            ("fill!", [a, x]) => {
                                let arr = self.unique(flat[..a.words()].to_vec());
                                let v = flat[a.words()];
                                let bits = match elt_of(*a) {
                                    Kind::Float => {
                                        let v = self.to_f64(*x, v);
                                        self.b.ins().bitcast(types::I64, MemFlagsData::new(), v)
                                    }
                                    _ => v,
                                };
                                let n = self.arr_len(*a, &arr);
                                self.call_helper("jit_fill_words", &[arr[1], n, bits]);
                                // the result and the final value are both this array
                                self.inc(arr[0]);
                                self.finals.insert((dst, 0), arr.clone());
                                arr
                            }
                            ("rand", _) => self.call_helper("jit_rand", &[flat[0]]),
                            (_, [a, ..]) => {
                                // an empty array: the builtin raises the error
                                let n = self.arr_len(*a, &flat);
                                let max = self.iconst((&**name == "maximum") as i64);
                                let (h, t) = if elt_of(*a) == Kind::Float { ("jit_extreme_f", types::F64) } else { ("jit_extreme_i", types::I64) };
                                let some = self.b.create_block();
                                let cold = self.b.create_block();
                                let cont = self.b.create_block();
                                let r = self.b.append_block_param(cont, t);
                                self.b.set_cold_block(cold);
                                self.b.ins().brif(n, some, &[], cold, &[]);
                                self.b.switch_to_block(some);
                                let v = self.call_helper(h, &[flat[1], n, max])[0];
                                self.b.ins().jump(cont, &[BlockArg::Value(v)]);
                                self.b.switch_to_block(cold);
                                let v = self.emit_rt(RtFn::Builtin(fid), args, dst, false);
                                self.b.ins().jump(cont, &[BlockArg::Value(v[0])]);
                                self.b.switch_to_block(cont);
                                vec![r]
                            }
                            _ => unreachable!(),
                        },
                        _ => self.emit_rt(RtFn::Builtin(fid), args, dst, *inout),
                    },
                    Target::User { fid, m } => {
                        let sid = *self.map.get(&(fid, m, kinds)).ok_or_else(|| Bail("callee not inferred".into()))?;
                        let callee = &self.specs[sid];
                        if callee.t.ret == Ty::Bottom {
                            return Err(Bail("callee never returns".into()));
                        }
                        let fr = match self.frefs.get(&sid) {
                            Some(r) => *r,
                            None => {
                                let r = self.module.declare_func_in_func(callee.func.ok_or_else(|| Bail("callee not declared".into()))?, self.b.func);
                                self.frefs.insert(sid, r);
                                r
                            }
                        };
                        let nret = ty_types(callee.t.ret).len();
                        let fin_kinds: Vec<(u32, Kind)> = callee.params.iter().enumerate().take(64).filter(|(k, _)| callee.inout >> k & 1 != 0).map(|(k, p)| (k as u32, *p)).collect();
                        let mut cargs = vec![self.ctx];
                        cargs.extend(flat);
                        let c = self.b.ins().call(fr, &cargs);
                        let mut res = self.b.inst_results(c).to_vec();
                        self.check_err(true);
                        let mut fin = res.split_off(nret);
                        for (k, p) in fin_kinds {
                            let rest = fin.split_off(kind_types(p).len().min(fin.len()));
                            self.finals.insert((dst, k), std::mem::replace(&mut fin, rest));
                        }
                        res
                    }
                }
            }
            Op::Cut(a) => match self.kind(*a) {
                Kind::Int => vec![self.val(*a)],
                _ => vec![self.iconst(crate::ir::NO_CUT)],
            },
            Op::Len(a) => {
                let k = self.kind(*a);
                let arr = self.vals[*a as usize].clone();
                vec![self.arr_len(k, &arr)]
            }
            Op::Elt(a, idx) => {
                let arr = self.vals[*a as usize].clone();
                let iv: Vec<Cv> = idx.iter().map(|x| self.val(*x)).collect();
                let k = self.kind(*a);
                let addr = self.elt_addr_unchecked(k, &arr, &iv);
                vec![self.b.ins().load(elt_type(k), MemFlagsData::trusted(), addr, 0)]
            }
            Op::InBounds(a, rs) => {
                let k = self.kind(*a);
                let arr = self.vals[*a as usize].clone();
                let dims: Vec<Cv> = if rs.len() == 1 { vec![self.arr_len(k, &arr)] } else { arr[2..2 + rs.len()].to_vec() };
                let mut ok = self.b.ins().iconst(types::I8, 1);
                for ((l, h), d) in rs.iter().zip(dims) {
                    // 1 <= lo <= hi <= d
                    let (l, h) = (self.val(*l), self.val(*h));
                    let c1 = self.b.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, l, 1);
                    let c2 = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, l, h);
                    let c3 = self.b.ins().icmp(IntCC::SignedLessThanOrEqual, h, d);
                    let c = self.b.ins().band(c1, c2);
                    let c = self.b.ins().band(c, c3);
                    ok = self.b.ins().band(ok, c);
                }
                vec![ok]
            }
            Op::Index(a, idx) if matches!(self.kind(*a), Kind::Tuple(_)) => {
                let Some(Lit::Int(i)) = self.consts[idx[0] as usize] else { return Err(Bail("tuple index".into())) };
                self.part(*a, (i - 1) as usize)?
            }
            Op::Index(a, idx) => {
                let k = self.kind(*a);
                let arr = self.vals[*a as usize].clone();
                let iv: Vec<Cv> = idx.iter().map(|x| self.val(*x)).collect();
                let addr = self.elt_addr(k, &arr, &iv);
                vec![self.b.ins().load(elt_type(k), MemFlagsData::trusted(), addr, 0)]
            }
            Op::SetIndex(a, idx, v) => {
                // in place: `build::check_inplace` proved no other version of the buffer is live
                let k = self.kind(*a);
                let arr = self.vals[*a as usize].clone();
                let iv: Vec<Cv> = idx.iter().map(|x| self.val(*x)).collect();
                let addr = self.elt_addr(k, &arr, &iv);
                let x = self.val(*v);
                let stored = if elt_type(k) == types::F64 { self.to_f64(self.kind(*v), x) } else { x };
                self.b.ins().store(MemFlagsData::trusted(), stored, addr, 0);
                arr
            }
            Op::TypeAssert(a, _) => self.vals[*a as usize].clone(),
            Op::Final(c) => self.finals.get(&(*c, 0)).cloned().ok_or_else(|| Bail("final value of a call without one".into()))?,
            Op::FinalAt(c, k) => self.finals.get(&(*c, *k)).cloned().ok_or_else(|| Bail("final value of a call without one".into()))?,
            Op::Select(c, a, b) => {
                let c = self.val(*c);
                let (x, y) = (self.val(*a), self.val(*b));
                vec![self.b.ins().select(c, x, y)]
            }
            Op::SetElt(a, idx, v) => {
                let k = self.kind(*a);
                let arr = self.vals[*a as usize].clone();
                let x = self.val(*v);
                let stored = if elt_type(k) == types::F64 { self.to_f64(self.kind(*v), x) } else { x };
                let iv: Vec<Cv> = idx.iter().map(|x| self.val(*x)).collect();
                let addr = self.elt_addr_unchecked(k, &arr, &iv);
                self.b.ins().store(MemFlagsData::trusted(), stored, addr, 0);
                arr
            }
            Op::Fill(v, dims) => {
                let k = self.kind(*v);
                let x = self.val(*v);
                let ds: Vec<Cv> = dims.iter().map(|d| self.val(*d)).collect();
                let rc = if k == Kind::Float {
                    let nd = self.iconst(ds.len() as i64);
                    let d2 = if ds.len() > 1 { ds[1] } else { self.iconst(0) };
                    self.call_helper("jit_fill_f", &[nd, ds[0], d2, x])[0]
                } else if k == Kind::Bool {
                    let x = self.b.ins().uextend(types::I64, x);
                    self.call_helper("jit_fill_b", &[ds[0], x])[0]
                } else {
                    let nd = self.iconst(ds.len() as i64);
                    let d2 = if ds.len() > 1 { ds[1] } else { self.iconst(0) };
                    self.call_helper("jit_fill_i", &[nd, ds[0], d2, x])[0]
                };
                self.new_array(rc, &ds)
            }
            Op::NewVec { len, any, .. } => {
                let float = self.iconst((self.kind(dst) == Kind::VecF) as i64);
                let n = self.val(*len);
                let any = self.iconst(*any as i64);
                let rc = self.call_helper("jit_newvec", &[float, n, any])[0];
                self.new_array(rc, &[n])
            }
            Op::VecLit(xs) => {
                let k = self.kind(dst);
                let float = self.iconst((k == Kind::VecF) as i64);
                let n = self.iconst(xs.len() as i64);
                let no = self.iconst(0);
                let rc = self.call_helper("jit_newvec", &[float, n, no])[0];
                let arr = self.new_array(rc, &[n]);
                for (i, x) in xs.iter().enumerate() {
                    let v = self.val(*x);
                    let stored = if matches!(k, Kind::VecI | Kind::MatI) { v } else { self.to_f64(self.kind(*x), v) };
                    self.b.ins().store(MemFlagsData::trusted(), stored, arr[1], 8 * i as i32);
                }
                arr
            }
            Op::Inc(a) => {
                for rc in self.refs(*a) {
                    self.inc(rc);
                }
                vec![]
            }
            Op::Dec(a) => {
                for rc in self.refs(*a) {
                    self.dec(rc);
                }
                vec![]
            }
            Op::Unique(a) => {
                let arr = self.vals[*a as usize].clone();
                self.unique(arr)
            }
            Op::Push(a) => {
                let v = self.val(*a);
                let (v, off, grow) = match self.kind(*a) {
                    Kind::Float => (v, tuar_vm::tier::TAPE_F, "jit_tape_grow_f"),
                    Kind::Bool => (self.b.ins().uextend(types::I64, v), tuar_vm::tier::TAPE_I, "jit_tape_grow_i"),
                    _ => (v, tuar_vm::tier::TAPE_I, "jit_tape_grow_i"),
                };
                self.tape_push(v, off, grow);
                vec![]
            }
            Op::Pop(k) => {
                let (ty, off) = if *k == Kind::Float { (types::F64, tuar_vm::tier::TAPE_F) } else { (types::I64, tuar_vm::tier::TAPE_I) };
                let v = self.tape_pop(ty, off);
                vec![if *k == Kind::Bool { self.b.ins().ireduce(types::I8, v) } else { v }]
            }
            Op::Check(Check::NotMatrix, _) => vec![],
            Op::Check(Check::StepNonzero, s) => {
                let s = self.val(*s);
                let z = self.b.ins().icmp_imm_s(IntCC::Equal, s, 0);
                self.raise_if(z, "jit_raise_step0", &[]);
                vec![]
            }
            Op::Check(Check::FixedIndex(k), i) => {
                let i = self.val(*i);
                let n = k.elts().map_or(0, |e| e.len()) as i64;
                let i0 = self.b.ins().iadd_imm_s(i, -1);
                let bad = self.b.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, i0, n);
                let id = match *k {
                    Kind::SArr(id) => id as i64,
                    // (a tuple: minus its length)
                    _ => -n,
                };
                let id = self.b.ins().iconst(types::I64, id);
                self.raise_if(bad, "jit_raise_fixed", &[id, i]);
                vec![]
            }
            Op::Check(Check::BroadcastLen, s) => {
                let s = self.val(*s);
                let z = self.b.ins().icmp_imm(IntCC::Equal, s, 0);
                self.raise_if(z, "jit_raise_bcast", &[]);
                vec![]
            }
        })
    }

    /// Push a word onto the tape at `off` in the context (`JitCtx::tape_f` / `tape_i`): inline,
    /// calling `grow` first when it is full.
    fn tape_push(&mut self, v: Cv, off: i32, grow: &'static str) {
        let fl = MemFlagsData::trusted();
        let len = self.b.ins().load(types::I64, fl, self.ctx, off + 8);
        let cap = self.b.ins().load(types::I64, fl, self.ctx, off + 16);
        let full = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, len, cap);
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        self.b.set_cold_block(cold);
        self.b.ins().brif(full, cold, &[], cont, &[]);
        self.b.switch_to_block(cold);
        let ctx = self.ctx;
        self.call_helper(grow, &[ctx]);
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
        let ptr = self.b.ins().load(types::I64, fl, self.ctx, off);
        let byte = self.b.ins().ishl_imm_u(len, 3);
        let addr = self.b.ins().iadd(ptr, byte);
        self.b.ins().store(fl, v, addr, 0);
        let len1 = self.b.ins().iadd_imm_s(len, 1);
        self.b.ins().store(fl, len1, self.ctx, off + 8);
    }

    /// Pop the last word pushed onto the tape at `off` (the reverse sweep pops exactly what the
    /// forward sweep pushed).
    fn tape_pop(&mut self, ty: Type, off: i32) -> Cv {
        let fl = MemFlagsData::trusted();
        let len = self.b.ins().load(types::I64, fl, self.ctx, off + 8);
        let len1 = self.b.ins().iadd_imm_s(len, -1);
        self.b.ins().store(fl, len1, self.ctx, off + 8);
        let ptr = self.b.ins().load(types::I64, fl, self.ctx, off);
        let byte = self.b.ins().ishl_imm_u(len1, 3);
        let addr = self.b.ins().iadd(ptr, byte);
        self.b.ins().load(ty, fl, addr, 0)
    }

    /// Call a builtin through the runtime (`rt::jit_call_rt`): flattened arguments and the
    /// result go through a stack slot.
    fn emit_rt(&mut self, f: RtFn, args: &[V], dst: V, inout: bool) -> Vec<Cv> {
        let kinds: Vec<Kind> = args.iter().map(|a| self.kind(*a)).collect();
        let ret = self.kind(dst);
        let flat: Vec<Cv> = args.iter().flat_map(|a| self.vals[*a as usize].clone()).collect();
        let nin = flat.len().max(1);
        let nout = (ret.words() + if inout { kinds[0].words() } else { 0 }).max(1);
        let desc = RtDesc::new(f, kinds.clone(), ret, inout);
        let ss = self.b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, (8 * (nin + nout)) as u32, 3));
        for (i, v) in flat.iter().enumerate() {
            let v = if self.b.func.dfg.value_type(*v) == types::I8 { self.b.ins().uextend(types::I64, *v) } else { *v };
            self.b.ins().stack_store(types::I64, v, ss, 8 * i as i32);
        }
        let argp = self.b.ins().stack_addr(types::I64, ss, 0);
        let retp = self.b.ins().stack_addr(types::I64, ss, 8 * nin as i32);
        let site = self.site();
        let dv = self.desc_value(desc);
        let ctx = self.ctx;
        self.call_helper("jit_call_rt", &[ctx, site, dv, argp, retp]);
        self.check_err(false);
        let mut off = 8 * nin as i32;
        let mut load = |g: &mut Self, k: Kind| -> Vec<Cv> {
            let mut out = Vec::new();
            for t in kind_types(k) {
                out.push(if t == types::I8 {
                    let w = g.b.ins().stack_load(types::I64, types::I64, ss, off);
                    g.b.ins().ireduce(types::I8, w)
                } else {
                    g.b.ins().stack_load(types::I64, t, ss, off)
                });
                off += 8;
            }
            out
        };
        let res = load(self, ret);
        if inout {
            let fin = load(self, kinds[0]);
            self.finals.insert((dst, 0), fin);
        }
        res
    }

    /// `#mpath_set(root, path, v, i...)` that `jit_mpath_fast` can do: its packed path, and
    /// whether the array holds Float64 (`v` is converted to it).
    fn mpath_code(&self, name: &str, args: &[V], dst: V) -> Option<(i64, bool)> {
        if name != "#mpath_set" || !(4..=5).contains(&args.len()) || self.kind(dst).words() != 0 {
            return None;
        }
        let Some(Lit::Const(pid)) = self.consts[args[1] as usize] else { return None };
        let Value::Tuple(fs) = tuar_vm::tier::const_value(pid) else { return None };
        let (code, k) = self.pack_path(self.kind(args[0]), &fs)?;
        let nidx = args.len() - 3;
        let vk = self.kind(args[2]);
        let float = match (k, nidx) {
            (Kind::VecF, 1) | (Kind::MatF, 2) => true,
            (Kind::VecI, 1) | (Kind::MatI, 2) => false,
            _ => return None,
        };
        let ok_val = matches!((float, vk), (true, Kind::Float | Kind::Int | Kind::Bool) | (false, Kind::Int | Kind::Bool));
        let ok_idx = args[3..].iter().all(|a| self.kind(*a) == Kind::Int);
        (ok_val && ok_idx).then_some((code, float))
    }

    /// The fields `fs` (symbols) inside mutable struct kind `root`, packed for `jit_mpath_fast`
    /// and `jit_mfield_same`, and the kind of the place they lead to.
    fn pack_path(&self, root: Kind, fs: &[Value]) -> Option<(i64, Kind)> {
        if fs.is_empty() || fs.len() > 4 {
            return None;
        }
        let mut k = root;
        let mut code: i64 = (fs.len() as i64) << 60;
        for (s, f) in fs.iter().enumerate() {
            let Value::Sym(f) = f else { return None };
            let (holder, names, kinds): (i64, Vec<Sym>, std::rc::Rc<[Kind]>) = match k {
                Kind::MRef(_) if s == 0 => {
                    let (def, ks) = crate::infer::struct_parts(k)?;
                    (0, self.fields[def as usize].clone(), ks)
                }
                Kind::Rec(_) => {
                    let (def, ks) = crate::infer::struct_parts(k)?;
                    (1, self.fields[def as usize].clone(), ks)
                }
                Kind::NTuple(id) => {
                    let (ns, ks) = tuar_vm::tier::ntuple_parts(id);
                    (2, ns.to_vec(), ks)
                }
                _ => return None,
            };
            let j = names.iter().position(|x| x == f)?;
            if j >= 0x1000 || kinds[j] == tuar_vm::tier::DROPPED {
                return None;
            }
            code |= ((j as i64) | holder << 12) << (14 * s);
            k = kinds[j];
        }
        Some((code, k))
    }

    /// `#mfield_set(root, path, f, v)`: its packed path, if `jit_mfield_same` can look at it.
    fn mfield_code(&self, name: &str, args: &[V], dst: V) -> Option<i64> {
        if name != "#mfield_set" || args.len() != 4 || self.kind(dst).words() != 0 {
            return None;
        }
        let Some(Lit::Const(pid)) = self.consts[args[1] as usize] else { return None };
        let Value::Tuple(fs) = tuar_vm::tier::const_value(pid) else { return None };
        let Some(Lit::Const(fid)) = self.consts[args[2] as usize] else { return None };
        let f @ Value::Sym(_) = tuar_vm::tier::const_value(fid) else { return None };
        let mut all = fs.to_vec();
        all.push(f);
        let (code, k) = self.pack_path(self.kind(args[0]), &all)?;
        (k == self.kind(args[3])).then_some(code)
    }

    /// `#mfield_set` that does nothing when the field already holds the value (an in-out call's
    /// final value written back, `f!(x.f, ...)`): only a different value goes to the runtime.
    fn emit_mfield(&mut self, fid: u32, args: &[V], dst: V, code: i64) -> Vec<Cv> {
        let kinds: Vec<Kind> = args.iter().map(|a| self.kind(*a)).collect();
        let flat: Vec<Cv> = args.iter().flat_map(|a| self.vals[*a as usize].clone()).collect();
        let ss = self.b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, (8 * flat.len().max(1)) as u32, 3));
        for (i, v) in flat.iter().enumerate() {
            let v = if self.b.func.dfg.value_type(*v) == types::I8 { self.b.ins().uextend(types::I64, *v) } else { *v };
            self.b.ins().stack_store(types::I64, v, ss, 8 * i as i32);
        }
        let argp = self.b.ins().stack_addr(types::I64, ss, 0);
        let dv = self.desc_value(RtDesc::new(RtFn::Builtin(fid), kinds, Kind::Nothing, false));
        let root = self.vals[args[0] as usize][0];
        let c = self.iconst(code);
        let same = self.call_helper("jit_mfield_same", &[root, c, dv, argp])[0];
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        self.b.set_cold_block(cold);
        self.b.ins().brif(same, cont, &[], cold, &[]);
        self.b.switch_to_block(cold);
        let r = self.emit_rt(RtFn::Builtin(fid), args, dst, false);
        debug_assert!(r.is_empty());
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
        vec![]
    }

    /// Take a reference to the array at `rc`.
    fn inc(&mut self, rc: Cv) {
        match crate::rt::rc_count_offset() {
            Some(off) => {
                let fl = MemFlagsData::trusted();
                let s = self.b.ins().load(types::I64, fl, rc, -off);
                let s = self.b.ins().iadd_imm_s(s, 1);
                self.b.ins().store(fl, s, rc, -off);
            }
            None => {
                self.call_helper("jit_inc", &[rc]);
            }
        }
    }

    /// Release a reference to the array at `rc` (the last one: the runtime frees it).
    fn dec(&mut self, rc: Cv) {
        let Some(off) = crate::rt::rc_count_offset() else {
            self.call_helper("jit_dec", &[rc]);
            return;
        };
        let fl = MemFlagsData::trusted();
        let s = self.b.ins().load(types::I64, fl, rc, -off);
        let last = self.b.ins().icmp_imm_u(IntCC::Equal, s, 1);
        let free = self.b.create_block();
        let keep = self.b.create_block();
        let cont = self.b.create_block();
        self.b.ins().brif(last, free, &[], keep, &[]);
        self.b.switch_to_block(keep);
        let s = self.b.ins().iadd_imm_s(s, -1);
        self.b.ins().store(fl, s, rc, -off);
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(free);
        self.call_helper("jit_dec", &[rc]);
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
    }

    /// The words of a field of the struct at `p` (`rt::FieldPlan`), loaded here; to `slow` if the
    /// struct is being written, its kinds may have changed, or a value is not laid out as
    /// expected. `None`: not a read to make here.
    fn inline_field(&mut self, p: Cv, plan: &'static crate::rt::FieldPlan, slow: Block) -> Option<Vec<Cv>> {
        use crate::rt::{Holder, Plan};
        fn leaves(p: &Plan) -> usize {
            match p {
                Plan::Seq(_, ps) => ps.iter().map(leaves).sum::<usize>() + 1,
                Plan::Unit => 0,
                _ => 1,
            }
        }
        // (precompiled code does not hold structs by reference; its addresses are another process's)
        if self.aot.is_some() {
            return None;
        }
        let l = crate::layout::layout()?;
        crate::rt::rc_count_offset()?;
        let what = plan.plan.as_ref()?;
        if leaves(what) > 8 {
            return None;
        }
        let fl = MemFlagsData::trusted();
        let flag = self.iconst(tuar_vm::value::kinds_changed_at() as i64);
        let mut stop = self.b.ins().load(types::I64, fl, flag, 0);
        let mut at = l.fields + l.vec_ptr;
        if plan.mutable {
            // (borrowed for writing: the count is negative)
            let b = self.b.ins().load(types::I64, fl, p, l.cell_borrow);
            let w = self.b.ins().sshr_imm_u(b, 63);
            stop = self.b.ins().bor(stop, w);
            at += l.cell_value;
        }
        self.go_if(stop, slow);
        let fields = self.b.ins().load(types::I64, fl, p, at);
        let mut place = (fields, plan.field as i32 * l.value);
        let vec_of = |s: &mut Self, h: Holder, (base, off): (Cv, i32)| {
            let (var, vec) = match h {
                Holder::Tuple => (l.tuple, 0),
                Holder::Named => (l.named, l.named_vec),
                Holder::Closure => (l.closure, l.closure_vec),
            };
            let rc = s.b.ins().load(types::I64, fl, base, off + var);
            s.b.ins().load(types::I64, fl, rc, l.rc + vec + l.vec_ptr)
        };
        if let Some(j) = plan.part {
            let v = vec_of(self, crate::rt::holder(plan.kind)?, place);
            place = (v, j as i32 * l.value);
        }
        let mut out = Vec::new();
        let mut arrays = Vec::new();
        let mut todo = vec![(what, place)];
        while let Some((what, (base, off))) = todo.pop() {
            match what {
                Plan::Unit => {}
                Plan::Int => out.push(self.b.ins().load(types::I64, fl, base, off + l.int)),
                Plan::Float => out.push(self.b.ins().load(types::F64, fl, base, off + l.float)),
                Plan::Bool => out.push(self.b.ins().load(types::I8, fl, base, off + l.bool)),
                Plan::Arr(e, n) => {
                    let e = match e {
                        Kind::Float => 0,
                        Kind::Int => 1,
                        _ => 2,
                    };
                    let rc = self.b.ins().load(types::I64, fl, base, off + l.arr);
                    let a = self.b.ins().iadd_imm_s(rc, l.rc as i64);
                    // (an empty array of another type stands for one of this)
                    let tag = self.b.ins().load(types::I64, fl, a, l.tag);
                    let want = self.iconst(l.tags[e]);
                    let other = self.b.ins().icmp(IntCC::NotEqual, tag, want);
                    self.go_if(other, slow);
                    out.push(a);
                    out.push(self.b.ins().load(types::I64, fl, a, l.data_ptr[e]));
                    let dims = self.b.ins().load(types::I64, fl, a, l.dims + l.vec_ptr);
                    for d in 0..*n {
                        out.push(self.b.ins().load(types::I64, fl, dims, 8 * d as i32));
                    }
                    arrays.push(a);
                }
                Plan::Rec | Plan::MRef => {
                    // pinned already by the last read here?
                    if plan.part.is_none() && !matches!(plan.plan, Some(Plan::Rec | Plan::MRef)) {
                        return None;
                    }
                    let rc = self.b.ins().load(types::I64, fl, base, off + l.strct);
                    let s = self.b.ins().iadd_imm_s(rc, l.rc as i64);
                    let memo = self.iconst(plan.pinned.as_ptr() as i64);
                    let last = self.b.ins().load(types::I64, fl, memo, 0);
                    let then = self.b.ins().load(types::I64, fl, memo, 8);
                    let gen_ = self.iconst(tuar_vm::tier::pin_gen_at() as i64);
                    let now = self.b.ins().load(types::I64, fl, gen_, 0);
                    let a = self.b.ins().bxor(last, s);
                    let b = self.b.ins().bxor(then, now);
                    let new = self.b.ins().bor(a, b);
                    self.go_if(new, slow);
                    out.push(s);
                }
                Plan::Seq(h, ps) => {
                    if ps.iter().all(|p| matches!(p, Plan::Unit)) {
                        continue;
                    }
                    let v = vec_of(self, *h, (base, off));
                    todo.extend(ps.iter().enumerate().rev().map(|(i, p)| (p, (v, i as i32 * l.value))));
                }
            }
        }
        for a in arrays {
            self.inc(a);
        }
        Some(out)
    }

    /// To block `to` (which takes no arguments) if `cond` is not 0, else on.
    fn go_if(&mut self, cond: Cv, to: Block) {
        let next = self.b.create_block();
        self.b.ins().brif(cond, to, &[], next, &[]);
        self.b.switch_to_block(next);
    }

    /// `#mpath_set` in place (`jit_mpath_fast`), the runtime's assignment when that cannot be.
    fn emit_mpath(&mut self, fid: u32, args: &[V], dst: V, code: i64, float: bool) -> Vec<Cv> {
        let root = self.vals[args[0] as usize][0];
        let v = self.val(args[2]);
        let vk = self.kind(args[2]);
        let bits = match (float, vk) {
            (true, Kind::Float) => self.b.ins().bitcast(types::I64, MemFlagsData::new(), v),
            (true, _) => {
                let w = if vk == Kind::Bool { self.b.ins().uextend(types::I64, v) } else { v };
                let x = self.b.ins().fcvt_from_sint(types::F64, w);
                self.b.ins().bitcast(types::I64, MemFlagsData::new(), x)
            }
            (false, Kind::Bool) => self.b.ins().uextend(types::I64, v),
            (false, _) => v,
        };
        let nidx = args.len() - 3;
        let i1 = self.val(args[3]);
        let i2 = if nidx == 2 { self.val(args[4]) } else { self.iconst(1) };
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        self.b.set_cold_block(cold);
        if self.inline_mpath(root, code, bits, float, nidx, i1, i2, cold) {
            self.b.ins().jump(cont, &[]);
        } else {
            let c = self.iconst(code);
            let fl = self.iconst(float as i64);
            let ni = self.iconst(nidx as i64);
            let ok = self.call_helper("jit_mpath_fast", &[root, c, bits, fl, ni, i1, i2])[0];
            self.b.ins().brif(ok, cont, &[], cold, &[]);
        }
        self.b.switch_to_block(cold);
        let r = self.emit_rt(RtFn::Builtin(fid), args, dst, false);
        debug_assert!(r.is_empty());
        self.b.ins().jump(cont, &[]);
        self.b.switch_to_block(cont);
        vec![]
    }

    /// The array `arr` (its words) if this is the only reference to it, else a copy (and that
    /// reference is released).
    fn unique(&mut self, mut arr: Vec<Cv>) -> Vec<Cv> {
        let Some(off) = crate::rt::rc_count_offset() else {
            let rc = self.call_helper("jit_unique", &[arr[0]])[0];
            let data = self.call_helper("jit_data", &[rc])[0];
            arr[0] = rc;
            arr[1] = data;
            return arr;
        };
        // inline: the only reference (strong and weak counts 1) is used as it is
        let fl = MemFlagsData::trusted();
        let s = self.b.ins().load(types::I64, fl, arr[0], -off);
        let w = self.b.ins().load(types::I64, fl, arr[0], 8 - off);
        let s1 = self.b.ins().bxor_imm_u(s, 1);
        let w1 = self.b.ins().bxor_imm_u(w, 1);
        let shared = self.b.ins().bor(s1, w1);
        let cold = self.b.create_block();
        let cont = self.b.create_block();
        let rp = self.b.append_block_param(cont, types::I64);
        let dp = self.b.append_block_param(cont, types::I64);
        self.b.set_cold_block(cold);
        self.b.ins().brif(shared, cold, &[], cont, &[BlockArg::Value(arr[0]), BlockArg::Value(arr[1])]);
        self.b.switch_to_block(cold);
        let rc = self.call_helper("jit_unique", &[arr[0]])[0];
        let data = self.call_helper("jit_data", &[rc])[0];
        self.b.ins().jump(cont, &[BlockArg::Value(rc), BlockArg::Value(data)]);
        self.b.switch_to_block(cont);
        arr[0] = rp;
        arr[1] = dp;
        arr
    }

    /// A call of a builtin on plain numbers that has a helper of its own (`fill!`, `maximum`,
    /// `minimum`, `rand(rng)`): nothing to box.
    fn small_builtin(&self, name: &str, args: &[V], dst: V, inout: bool) -> bool {
        let ks: Vec<Kind> = args.iter().map(|a| self.kind(*a)).collect();
        let words = |k: Kind| matches!(k, Kind::VecF | Kind::MatF | Kind::VecI | Kind::MatI);
        match (name, &ks[..]) {
            ("fill!", [a, x]) => inout && words(*a) && self.kind(dst) == *a && (*x == elt_of(*a) || (elt_of(*a), *x) == (Kind::Float, Kind::Int)),
            ("maximum" | "minimum", [a]) => !inout && words(*a) && self.kind(dst) == elt_of(*a),
            // (inference gives this kind only for the generator itself)
            ("rand", [Kind::MRef(_)]) => !inout && self.kind(dst) == Kind::Float,
            _ => false,
        }
    }

    /// `rt::jit_mpath_fast` as machine code: to `slow` unless everything on the path is held only
    /// there and the index is in bounds. False (and no code): not one to make here.
    #[allow(clippy::too_many_arguments)]
    fn inline_mpath(&mut self, root: Cv, code: i64, bits: Cv, float: bool, nidx: usize, i1: Cv, i2: Cv, slow: Block) -> bool {
        if self.aot.is_some() || crate::rt::rc_count_offset().is_none() {
            return false;
        }
        let Some(l) = crate::layout::layout() else { return false };
        let fl = MemFlagsData::trusted();
        let step = |s: usize| ((code >> (14 * s)) & 0xfff) as i32;
        let flag = self.iconst(tuar_vm::value::kinds_changed_at() as i64);
        let stop = self.b.ins().load(types::I64, fl, flag, 0);
        // (borrowed: the count is not 0)
        let b = self.b.ins().load(types::I64, fl, root, l.cell_borrow);
        let mut stop = self.b.ins().bor(stop, b);
        self.go_if(stop, slow);
        let mut base = self.b.ins().load(types::I64, fl, root, l.cell_value + l.fields + l.vec_ptr);
        let mut off = step(0) * l.value;
        for s in 1..(code >> 60) as usize {
            let (var, vec) = if (code >> (14 * s + 12)) & 3 == 1 { (l.strct, l.fields) } else { (l.named, l.named_vec) };
            let rc = self.b.ins().load(types::I64, fl, base, off + var);
            let n = self.b.ins().load(types::I64, fl, rc, 0);
            stop = self.b.ins().icmp_imm_u(IntCC::NotEqual, n, 1);
            self.go_if(stop, slow);
            base = self.b.ins().load(types::I64, fl, rc, l.rc + vec + l.vec_ptr);
            off = step(s) * l.value;
        }
        let rc = self.b.ins().load(types::I64, fl, base, off + l.arr);
        // one owner, no weak references, the element type expected
        let n = self.b.ins().load(types::I64, fl, rc, 0);
        let w = self.b.ins().load(types::I64, fl, rc, 8);
        let e = if float { 0 } else { 1 };
        let tag = self.b.ins().load(types::I64, fl, rc, l.rc + l.tag);
        let want = self.iconst(l.tags[e]);
        let n = self.b.ins().bxor_imm_u(n, 1);
        let w = self.b.ins().bxor_imm_u(w, 1);
        let t = self.b.ins().bxor(tag, want);
        let nw = self.b.ins().bor(n, w);
        stop = self.b.ins().bor(nw, t);
        self.go_if(stop, slow);
        let dims = self.b.ins().load(types::I64, fl, rc, l.rc + l.dims + l.vec_ptr);
        let d1 = self.b.ins().load(types::I64, fl, dims, 0);
        let mut lin = self.b.ins().iadd_imm_s(i1, -1);
        stop = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, lin, d1);
        self.go_if(stop, slow);
        if nidx == 2 {
            let d2 = self.b.ins().load(types::I64, fl, dims, 8);
            let j = self.b.ins().iadd_imm_s(i2, -1);
            stop = self.b.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, j, d2);
            self.go_if(stop, slow);
            let o = self.b.ins().imul(j, d1);
            lin = self.b.ins().iadd(lin, o);
        }
        let p = self.b.ins().load(types::I64, fl, rc, l.rc + l.data_ptr[e]);
        let o = self.b.ins().ishl_imm_u(lin, 3);
        let at = self.b.ins().iadd(p, o);
        self.b.ins().store(fl, bits, at, 0);
        true
    }

    /// Words of a new array: (Rc pointer, data pointer, dims clamped at 0 as the helpers do).
    fn new_array(&mut self, rc: Cv, dims: &[Cv]) -> Vec<Cv> {
        let data = self.call_helper("jit_data", &[rc])[0];
        let mut out = vec![rc, data];
        let zero = self.iconst(0);
        for d in dims {
            out.push(self.b.ins().smax(*d, zero));
        }
        out
    }

    fn arr_len(&mut self, k: Kind, arr: &[Cv]) -> Cv {
        match k {
            Kind::MatF | Kind::MatI | Kind::MatG => self.b.ins().imul(arr[2], arr[3]),
            Kind::Arr3F | Kind::Arr3I => {
                let n = self.b.ins().imul(arr[2], arr[3]);
                self.b.ins().imul(n, arr[4])
            }
            _ => arr[2],
        }
    }

    /// Address of `arr[idx...]` (1-based) for indices known to be in bounds. Same arithmetic as
    /// `elt_addr`, so the two can share it.
    fn elt_addr_unchecked(&mut self, k: Kind, arr: &[Cv], idx: &[Cv]) -> Cv {
        let mut lin = self.b.ins().iadd_imm_s(idx[0], -1);
        if idx.len() > 1 {
            let j0 = self.b.ins().iadd_imm_s(idx[1], -1);
            let col = self.b.ins().imul(j0, arr[2]);
            lin = self.b.ins().iadd(lin, col);
        }
        if idx.len() > 2 {
            let p = self.plane(arr, idx[2]);
            lin = self.b.ins().iadd(lin, p);
        }
        let off = elt_offset(self, k, lin);
        self.b.ins().iadd(arr[1], off)
    }

    /// Elements before the `k`th matrix of a 3-d array.
    fn plane(&mut self, arr: &[Cv], k: Cv) -> Cv {
        let k0 = self.b.ins().iadd_imm_s(k, -1);
        let n = self.b.ins().imul(arr[2], arr[3]);
        self.b.ins().imul(k0, n)
    }

    /// Bounds-checked address of `arr[idx...]` (1-based).
    fn elt_addr(&mut self, k: Kind, arr: &[Cv], idx: &[Cv]) -> Cv {
        let mut lin;
        let mut ok;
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
        if let [i, j, k] = *idx {
            let k0 = self.b.ins().iadd_imm_s(k, -1);
            let okk = self.b.ins().icmp(IntCC::UnsignedLessThan, k0, arr[4]);
            ok = self.b.ins().band(ok, okk);
            let p = self.plane(arr, k);
            lin = self.b.ins().iadd(lin, p);
            let bad = self.b.ins().icmp_imm_s(IntCC::Equal, ok, 0);
            self.raise_if(bad, "jit_raise_bounds3", &[arr[0], i, j, k]);
        } else {
            let bad = self.b.ins().icmp_imm_s(IntCC::Equal, ok, 0);
            let n = self.iconst(idx.len() as i64);
            let j = if idx.len() > 1 { idx[1] } else { self.iconst(0) };
            self.raise_if(bad, "jit_raise_bounds", &[arr[0], n, idx[0], j]);
        }
        let off = elt_offset(self, k, lin);
        self.b.ins().iadd(arr[1], off)
    }

    fn emit_intr(&mut self, i: Intr, kinds: &[Kind], args: &[Cv]) -> IResult<Vec<Cv>> {
        let k0 = kinds.first().copied().unwrap_or(Kind::Nothing);
        Ok(vec![match i {
            Intr::Sqrt => {
                let x = self.to_f64(k0, args[0]);
                let zero = self.b.ins().f64const(0.0);
                let neg = self.b.ins().fcmp(FloatCC::LessThan, x, zero);
                let idx = self.iconst(tuar_vm::builtins::MATH1.iter().position(|m| m.0 == "sqrt").unwrap() as i64);
                self.raise_if(neg, "jit_raise_domain", &[idx, x]);
                self.b.ins().sqrt(x)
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
                y
            }
            Intr::Math2(f) => {
                let x = self.to_f64(k0, args[0]);
                let y = self.to_f64(kinds[1], args[1]);
                // xlogy(x, y) is x * log(y): a negative y is log's DomainError (log1p's below -1)
                let dom = match tuar_vm::builtins::MATH2[f].0 {
                    "xlogy" => Some(("log", 0.0)),
                    "xlog1py" => Some(("log1p", -1.0)),
                    _ => None,
                };
                if let Some((lname, bound)) = dom {
                    let b = self.b.ins().f64const(bound);
                    let bad = self.b.ins().fcmp(FloatCC::LessThan, y, b);
                    let li = self.iconst(tuar_vm::builtins::MATH1.iter().position(|m| m.0 == lname).unwrap() as i64);
                    self.raise_if(bad, "jit_raise_domain", &[li, y]);
                }
                let idx = self.iconst(f as i64);
                self.call_helper("jit_math2", &[idx, x, y])[0]
            }
            Intr::Math3(f) => {
                let x = self.to_f64(k0, args[0]);
                let y = self.to_f64(kinds[1], args[1]);
                let z = self.to_f64(kinds[2], args[2]);
                let idx = self.iconst(f as i64);
                self.call_helper("jit_math3", &[idx, x, y, z])[0]
            }
            Intr::Clamp => {
                if kinds.iter().all(|k| *k == Kind::Int) {
                    let (x, lo, hi) = (args[0], args[1], args[2]);
                    let gt = self.b.ins().icmp(IntCC::SignedGreaterThan, x, hi);
                    let lt = self.b.ins().icmp(IntCC::SignedLessThan, x, lo);
                    let inner = self.b.ins().select(lt, lo, x);
                    self.b.ins().select(gt, hi, inner)
                } else {
                    let x = self.to_f64(k0, args[0]);
                    let lo = self.to_f64(kinds[1], args[1]);
                    let hi = self.to_f64(kinds[2], args[2]);
                    let gt = self.b.ins().fcmp(FloatCC::GreaterThan, x, hi);
                    let lt = self.b.ins().fcmp(FloatCC::LessThan, x, lo);
                    let inner = self.b.ins().select(lt, lo, x);
                    self.b.ins().select(gt, hi, inner)
                }
            }
            Intr::IsInteger => match k0 {
                Kind::Int => self.b.ins().iconst(types::I8, 1),
                _ => {
                    // Julia: x - trunc(x) == 0 (false for Inf and NaN)
                    let t = self.b.ins().trunc(args[0]);
                    let d = self.b.ins().fsub(args[0], t);
                    let zero = self.b.ins().f64const(0.0);
                    self.b.ins().fcmp(FloatCC::Equal, d, zero)
                }
            },
            Intr::Pred(mode) => match k0 {
                Kind::Int => match mode {
                    0 => self.b.ins().icmp_imm(IntCC::Equal, args[0], 0),
                    1 => self.b.ins().icmp_imm(IntCC::Equal, args[0], 1),
                    2 | 3 => self.b.ins().iconst(types::I8, 0),
                    _ => self.b.ins().iconst(types::I8, 1),
                },
                _ => {
                    let x = args[0];
                    match mode {
                        0 | 1 => {
                            let c = self.b.ins().f64const(mode as f64);
                            self.b.ins().fcmp(FloatCC::Equal, x, c)
                        }
                        2 => self.b.ins().fcmp(FloatCC::Unordered, x, x),
                        3 => {
                            let a = self.b.ins().fabs(x);
                            let inf = self.b.ins().f64const(f64::INFINITY);
                            self.b.ins().fcmp(FloatCC::Equal, a, inf)
                        }
                        // Julia: !isnan(x - x)
                        _ => {
                            let d = self.b.ins().fsub(x, x);
                            self.b.ins().fcmp(FloatCC::Ordered, d, d)
                        }
                    }
                }
            },
            Intr::Check(_) | Intr::ToInt(..) => unreachable!("handled at the call"),
            Intr::Abs => match k0 {
                Kind::Int => self.b.ins().iabs(args[0]),
                _ => self.b.ins().fabs(args[0]),
            },
            Intr::Abs2 => match k0 {
                Kind::Int => self.b.ins().imul(args[0], args[0]),
                _ => self.b.ins().fmul(args[0], args[0]),
            },
            Intr::Length => self.arr_len(k0, args),
            // Cranelift's fmin/fmax propagate NaN and order -0.0 below 0.0, as Julia's min/max
            Intr::MinMax(is_max) => {
                if kinds.iter().all(|k| *k == Kind::Int) {
                    if is_max { self.b.ins().smax(args[0], args[1]) } else { self.b.ins().smin(args[0], args[1]) }
                } else {
                    let x = self.to_f64(k0, args[0]);
                    let y = self.to_f64(kinds[1], args[1]);
                    if is_max { self.b.ins().fmax(x, y) } else { self.b.ins().fmin(x, y) }
                }
            }
            // Julia: finite |x| >= floatmin gives 2^(exponent(x) - 52), smaller |x| nextfloat(0.0),
            // Inf and NaN give NaN; from the exponent bits e: e >= 53 -> bits (e - 52) << 52,
            // else the subnormal 1 << max(e - 1, 0)
            Intr::Eps => {
                let bits = self.b.ins().bitcast(types::I64, MemFlagsData::new(), args[0]);
                let sh = self.b.ins().ushr_imm(bits, 52);
                let e = self.b.ins().band_imm(sh, 0x7ff);
                let big = self.b.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, e, 53);
                let em = self.b.ins().iadd_imm(e, -52);
                let nb = self.b.ins().ishl_imm(em, 52);
                let e1 = self.b.ins().iadd_imm(e, -1);
                let zero = self.iconst(0);
                let e1 = self.b.ins().smax(e1, zero);
                let one = self.iconst(1);
                let sb = self.b.ins().ishl(one, e1);
                let rb = self.b.ins().select(big, nb, sb);
                let r = self.b.ins().bitcast(types::F64, MemFlagsData::new(), rb);
                let special = self.b.ins().icmp_imm(IntCC::Equal, e, 0x7ff);
                let nan = self.b.ins().f64const(f64::NAN);
                self.b.ins().select(special, nan, r)
            }
            Intr::IsEmpty => {
                let n = self.arr_len(k0, args);
                self.b.ins().icmp_imm(IntCC::Equal, n, 0)
            }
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
                r
            }
            Intr::ToFloat => self.to_f64(k0, args[0]),
            Intr::Id => args[0],
            Intr::Bits(op) => {
                let (x, s) = (args[0], args[1]);
                match op {
                    0 => self.b.ins().band(x, s),
                    1 => self.b.ins().bor(x, s),
                    2 => self.b.ins().bxor(x, s),
                    _ => {
                        // a negative shift goes the other way; one of 64 or more leaves nothing
                        // (Cranelift takes shifts modulo 64)
                        let zero = self.b.ins().iconst(types::I64, 0);
                        let sign = self.b.ins().sshr_imm(x, 63);
                        let n = self.b.ins().ineg(s);
                        let (fwd, back, over, under) = match op {
                            3 => (self.b.ins().ishl(x, s), self.b.ins().sshr(x, n), zero, sign),
                            4 => (self.b.ins().sshr(x, s), self.b.ins().ishl(x, n), sign, zero),
                            _ => (self.b.ins().ushr(x, s), self.b.ins().ishl(x, n), zero, zero),
                        };
                        let far = self.b.ins().icmp_imm(IntCC::SignedGreaterThanOrEqual, s, 64);
                        let near = self.b.ins().icmp_imm(IntCC::UnsignedLessThan, n, 64);
                        let ok = self.b.ins().icmp_imm(IntCC::UnsignedLessThan, s, 64);
                        let b = self.b.ins().select(near, back, under);
                        let o = self.b.ins().select(far, over, b);
                        self.b.ins().select(ok, fwd, o)
                    }
                }
            }
            Intr::IsEven | Intr::IsOdd => {
                let bit = self.b.ins().band_imm_u(args[0], 1);
                let cc = if i == Intr::IsEven { IntCC::Equal } else { IntCC::NotEqual };
                self.b.ins().icmp_imm_s(cc, bit, 0)
            }
        }])
    }

    fn emit_bin(&mut self, op: BinOp, (ka, a): (Kind, Cv), (kb, b): (Kind, Cv), bconst: Option<Lit>) -> IResult<Cv> {
        use BinOp::*;
        if bin_kind(op, ka, kb).is_none() {
            return Err(Bail("binop".into()));
        }
        // a Bool in arithmetic: 0 or 1 (`bin_kind`)
        if matches!(op, Add | Sub | Mul) && (ka == Kind::Bool || kb == Kind::Bool) {
            let a = if ka == Kind::Bool { self.b.ins().uextend(types::I64, a) } else { a };
            let b = if kb == Kind::Bool { self.b.ins().uextend(types::I64, b) } else { b };
            let int = |k: Kind| if k == Kind::Bool { Kind::Int } else { k };
            let bconst = match bconst {
                Some(Lit::Bool(x)) => Some(Lit::Int(x as i64)),
                c => c,
            };
            return self.emit_bin(op, (int(ka), a), (int(kb), b), bconst);
        }
        if ka == Kind::Int && kb == Kind::Int {
            return Ok(match op {
                Add => self.b.ins().iadd(a, b),
                Sub => self.b.ins().isub(a, b),
                Mul => self.b.ins().imul(a, b),
                Div => {
                    let x = self.to_f64(Kind::Int, a);
                    let y = self.to_f64(Kind::Int, b);
                    self.b.ins().fdiv(x, y)
                }
                Pow => match bconst {
                    Some(Lit::Int(n)) if (0..=4).contains(&n) => {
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
                    Some(Lit::Int(c)) if c != 0 && c != -1 => {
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
            });
        }
        // at least one Float
        if matches!(op, Egal | NotEgal) {
            return Ok(if ka == kb {
                let x = self.b.ins().bitcast(types::I64, MemFlagsData::new(), a);
                let y = self.b.ins().bitcast(types::I64, MemFlagsData::new(), b);
                self.b.ins().icmp(if op == Egal { IntCC::Equal } else { IntCC::NotEqual }, x, y)
            } else {
                self.b.ins().iconst(types::I8, (op == NotEgal) as i64)
            });
        }
        let x = self.to_f64(ka, a);
        if op == Pow {
            // exponent known at compile time: T0's `pow_int` table
            let n = match bconst {
                Some(Lit::Int(n)) => Some(n),
                Some(Lit::Float(c)) if c.fract() == 0.0 && c.abs() < 1024.0 => Some(c as i64),
                _ => None,
            };
            return Ok(match n {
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
                    // Julia: inv(x) * inv(x)
                    let one = self.b.ins().f64const(1.0);
                    let r = self.b.ins().fdiv(one, x);
                    self.b.ins().fmul(r, r)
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
            });
        }
        let y = self.to_f64(kb, b);
        Ok(match op {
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
        })
    }
}

/// The element kind of an array of known element type.
fn elt_of(a: Kind) -> Kind {
    crate::infer::elt_kind(a).unwrap_or(Kind::Nothing)
}
