//! T1: Cranelift JIT for type-inferred specialisations (PLAN.md, Phase 2).
//!
//! Pipeline: lowered `Node` tree → SSA IR (`build.rs`, once per method; `ir.rs`) → types per
//! specialisation (`infer.rs`) → ownership and reference counting (`rc.rs`) → Cranelift
//! (`codegen.rs`).
//!
//! `Jit` implements `tuar_vm::tier::JitBackend`. For a method and concrete argument kinds it infers a
//! type for every SSA value, including all user functions it calls (recursively, with a fixpoint
//! for recursion), and compiles the whole group with Cranelift. If anything in the group is outside
//! the supported subset, the root stays in the interpreter.
pub mod ad;
pub mod aot;
pub mod build;
pub mod cgen;
mod codegen;
pub mod comptime;
pub mod fuse;
pub mod infer;
pub mod effects;
pub mod inline;
pub mod ir;
mod layout;
pub mod rc;
mod rt;

use cranelift_codegen::ir::Function;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use cranelift_object::{ObjectBuilder, ObjectModule};
use infer::{Bail, IResult, Ty, Typed};
use tuar_vm::interp::Interp;
use tuar_vm::lower::Lambda;
use tuar_vm::tier::{AdForm, AdMode, EntryFn, JitBackend, Kind, NativeEntry};
use tuar_vm::value::{Sym, Value};
use std::collections::HashMap;
use std::rc::Rc;

#[derive(Clone, Debug, PartialEq)]
pub enum SpecState {
    /// Being inferred in the current compile request.
    Pending,
    Failed(String),
    Compiled,
}

pub struct Spec {
    pub fid: u32,
    pub m: u32,
    pub params: Vec<Kind>,
    pub lam: Rc<Lambda>,
    pub name: Sym,
    /// The method's SSA IR (shared by its specialisations); `None` if it could not be built.
    pub ir: Option<Rc<ir::Func>>,
    pub t: Typed,
    /// Owned array parameters (the function updates them); others are borrowed.
    pub owned: Vec<bool>,
    /// In-out parameters (bit k: parameter k; `ir::Func::inout_mask`).
    pub inout: u64,
    /// The IR with reference counting made explicit, and its value types (after `rc.rs`).
    pub code: Option<ir::Func>,
    /// What to compile (`Jit::body`), and inline elsewhere.
    pub body: Option<Rc<inline::Callee>>,
    pub ctys: Vec<Ty>,
    pub state: SpecState,
    pub func: Option<FuncId>,
    pub entry: Option<Rc<NativeEntry>>,
    /// CLIF text, kept for `@code_native`.
    pub clif: String,
}

/// Where compiled code goes: memory (the JIT) or an object file (the precompiled image).
pub enum Mods {
    Jit(Box<JITModule>),
    Obj(Box<ObjectModule>),
}

impl Mods {
    pub fn get(&mut self) -> &mut dyn Module {
        match self {
            Mods::Jit(m) => &mut **m,
            Mods::Obj(m) => &mut **m,
        }
    }
}

pub struct Jit {
    module: Mods,
    /// Building the precompiled image (`aot::build_image`).
    aot: Option<aot::AotOut>,
    pub specs: Vec<Spec>,
    pub(crate) map: HashMap<(u32, u32, Vec<Kind>), usize>,
    /// Derivative code (`ad`) by (lambda, argument kinds, mode): its specialisation.
    ad_map: HashMap<(usize, Vec<Kind>, AdMode), usize>,
    /// SSA IR per method (keyed by its lambda), or why it cannot be built.
    irs: HashMap<*const Lambda, Result<Rc<ir::Func>, String>>,
    /// Functions with a vararg parameter, by the number of arguments in it.
    irs_var: HashMap<(*const Lambda, usize), Result<Rc<ir::Func>, String>>,
    epoch: u32,
    helpers: HashMap<&'static str, FuncId>,
    fctx: FunctionBuilderContext,
    log: bool,
    /// Inferring a function being flattened for differentiation (`ad::flatten`), not one of
    /// its callees: a broadcast giving an array of structs is left untyped for `ad` to fuse.
    pub(crate) ad_fusing: bool,
    /// The arguments of the derivative being built, structs given field by field
    /// (`tuar_vm::tier::AdArgs`; `ad::flatten` rebuilds the structs).
    pub(crate) ad_args: Vec<tuar_vm::tier::AdArg>,
    /// Building a derivative whose data structs are passed by reference (`AdArgs`).
    pub(crate) ad_refs: AdForm,
    /// Building derivative code in which a branch that cannot be compiled raises if it is taken
    /// (`ad::raise_from`), and the functions that need it.
    pub(crate) ad_raise: bool,
    /// Where inference of derivative code last stopped because `nothing` met a value of another
    /// type: the function (its address), the block, and the edges into it that bring `nothing`.
    pub(crate) ad_nothing: Option<(usize, ir::B, Vec<(ir::B, usize)>)>,
    ad_raises: std::collections::HashSet<(usize, AdMode)>,
    /// The derivatives (lambda, mode) that need it.
    ad_by_ref: std::collections::HashMap<(usize, AdMode), AdForm>,
    /// Per derivative's spec: the `AdArgs` key of the globals it reads.
    ad_gkeys: HashMap<usize, Vec<Kind>>,
    dump: bool,
    /// Inline small functions (`TUAR_JIT_INLINE=0`: do not).
    inline: bool,
    /// Cumulative compile time per pass (seconds): build, infer, rc, codegen, cranelift.
    pub times: [f64; 5],
    /// Ahead-of-time C (`cgen`): infer and lower every specialisation (fusion, reference
    /// counting) but generate no machine code, and never use the precompiled image (C needs the
    /// IR of standard-library functions too).
    pub c_only: bool,
    /// Calls evaluated at compile time (`comptime::eval_call`), and what is left of the step
    /// budget of the current compile request.
    pub(crate) folded: HashMap<(u32, u32, String), Option<ir::Lit>>,
    pub(crate) fuel: u32,
}

/// Specialisations of one method for particular functions, types or closures: more than this
/// many and calls with others stay in T0.
const MAX_COMPTIME_SPECS: usize = 64;

pub const PASSES: [&str; 5] = ["build", "infer", "rc", "codegen", "cranelift"];

impl Default for Jit {
    fn default() -> Self {
        Self::new()
    }
}

impl Jit {
    pub fn new() -> Jit {
        let mut flags = settings::builder();
        flags.set("opt_level", "speed").unwrap();
        flags.set("use_colocated_libcalls", "false").unwrap();
        flags.set("is_pic", "false").unwrap();
        // tuples and structs may need more return values than there are return registers
        flags.set("enable_multi_ret_implicit_sret", "true").unwrap();
        let isa = cranelift_native::builder().expect("host machine is not supported by Cranelift").finish(settings::Flags::new(flags)).expect("Cranelift ISA");
        let mut jb = JITBuilder::with_isa(isa, default_libcall_names());
        for (name, ptr, _, _) in &rt::helpers() {
            jb.symbol(*name, *ptr);
        }
        // calls into the precompiled standard library
        jb.symbol_lookup_fn(Box::new(aot::symbol));
        Jit::with_module(Mods::Jit(Box::new(JITModule::new(jb))), None)
    }

    /// A JIT that writes into the precompiled image instead of memory.
    pub fn new_aot() -> Result<Jit, String> {
        let ob = ObjectBuilder::new(aot::isa()?, "tuar-stdlib", default_libcall_names()).map_err(|e| e.to_string())?;
        Ok(Jit::with_module(Mods::Obj(Box::new(ObjectModule::new(ob))), Some(aot::AotOut::default())))
    }

    fn with_module(mut module: Mods, aot: Option<aot::AotOut>) -> Jit {
        let hs = rt::helpers();
        let mut helpers = HashMap::new();
        let m = module.get();
        for (name, _, params, rets) in &hs {
            let mut sig = m.make_signature();
            for c in params.chars() {
                sig.params.push(codegen::abi_param(c));
            }
            for c in rets.chars() {
                sig.returns.push(codegen::abi_param(c));
            }
            let id = m.declare_function(name, cranelift_module::Linkage::Import, &sig).expect("declare helper");
            helpers.insert(*name, id);
        }
        Jit {
            module,
            aot,
            specs: Vec::new(),
            map: HashMap::new(),
            ad_map: HashMap::new(),
            irs: HashMap::new(),
            irs_var: HashMap::new(),
            epoch: u32::MAX,
            helpers,
            fctx: FunctionBuilderContext::new(),
            log: std::env::var("TUAR_JIT_LOG").is_ok_and(|v| !v.is_empty() && v != "0"),
            ad_fusing: false,
            ad_args: Vec::new(),
            ad_refs: AdForm::Fields,
            ad_raise: false,
            ad_nothing: None,
            ad_raises: Default::default(),
            ad_by_ref: Default::default(),
            ad_gkeys: HashMap::new(),
            dump: std::env::var("TUAR_JIT_LOG").is_ok_and(|v| v == "ir"),
            inline: std::env::var("TUAR_JIT_INLINE").map_or(true, |v| v != "0"),
            times: [0.0; 5],
            c_only: false,
            folded: HashMap::new(),
            fuel: comptime::TOTAL_FUEL,
        }
    }

    /// Building the precompiled image?
    pub fn is_aot(&self) -> bool {
        self.aot.is_some()
    }

    /// The SSA of a method or closure body (shared by its specialisations).
    pub(crate) fn ir_of(&mut self, it: &Interp, lam: &Rc<Lambda>) -> Result<Rc<ir::Func>, String> {
        let t0 = std::time::Instant::now();
        let r = self.irs.entry(Rc::as_ptr(lam)).or_insert_with(|| build::build(it, lam).map(Rc::new).map_err(|Bail(why)| why)).clone();
        self.times[0] += t0.elapsed().as_secs_f64();
        r
    }

    /// Get or create the specialisation of method `m` of `fid` for `params`.
    pub fn spec(&mut self, it: &Interp, fid: u32, m: u32, params: Vec<Kind>) -> IResult<usize> {
        if let Some(&sid) = self.map.get(&(fid, m, params.clone())) {
            return Ok(sid);
        }
        let lam = tuar_vm::tier::lambda_of(it, fid, m);
        if self.aot.is_none() && !self.c_only {
            if let Some(sid) = self.spec_precompiled(it, fid, m, &params, &lam) {
                return Ok(sid);
            }
        }
        let mut built = if lam.vararg {
            // (the arguments in the vararg parameter: what is left after the others and the captures)
            match params.len().checked_sub(lam.nparams - 1 + lam.capture_slots.len()) {
                Some(n) if lam.nparams >= 1 => {
                    let t0 = std::time::Instant::now();
                    let r = self.irs_var.entry((Rc::as_ptr(&lam), n)).or_insert_with(|| build::build_varargs(it, &lam, n).map(Rc::new).map_err(|Bail(why)| why)).clone();
                    self.times[0] += t0.elapsed().as_secs_f64();
                    r
                }
                _ => Err("call with too few arguments".to_string()),
            }
        } else {
            self.ir_of(it, &lam)
        };
        if built.is_err() && build::passes_functions(&params) {
            // (`f!(x)` of a parameter: built for the function it is here)
            if let Ok(f) = build::build_for(it, &lam, false, false, &params) {
                built = Ok(Rc::new(f));
            }
        }
        if params.iter().any(|k| k.is_comptime()) {
            let n = self.specs.iter().filter(|s| s.fid == fid && s.m == m && s.params.iter().any(|k| k.is_comptime())).count();
            if n >= MAX_COMPTIME_SPECS {
                built = Err("too many specialisations for particular functions or types".into());
            } else if self.aot.is_some() && aot::spec_key(it, fid, m, &params).is_none() {
                built = Err("specialisation cannot be named".into());
            }
        }
        let (ir, state) = match built {
            Ok(ir) => (Some(ir), SpecState::Pending),
            Err(why) => (None, SpecState::Failed(why)),
        };
        let owned = match &ir {
            Some(f) => params.iter().zip(&f.updated).map(|(k, u)| k.is_array() && *u).collect(),
            None => vec![false; params.len()],
        };
        let sid = self.specs.len();
        let inout = ir.as_ref().map_or(lam.inout as u64, |f| f.inout_mask());
        self.specs.push(Spec {
            fid,
            m,
            params: params.clone(),
            name: lam.name.clone(),
            lam,
            ir,
            t: Typed::default(),
            owned,
            inout,
            code: None,
            body: None,
            ctys: Vec::new(),
            state,
            func: None,
            entry: None,
            clif: String::new(),
        });
        self.map.insert((fid, m, params), sid);
        Ok(sid)
    }

    /// A specialisation from the precompiled image: compiled, callable through its symbol.
    fn spec_precompiled(&mut self, it: &Interp, fid: u32, m: u32, params: &[Kind], lam: &Rc<Lambda>) -> Option<usize> {
        if fid & tuar_vm::tier::CLOSURE_FID != 0 || !it.fns[fid as usize].base {
            return None;
        }
        let img = aot::loaded()?;
        let key = aot::spec_key(it, fid, m, params)?;
        let a = img.specs.get(&key)?;
        // (a method defined since may have widened the function's in-out set)
        if a.inout != it.inout_mask_of_lambda(lam) & if lam.nparams >= 64 { u64::MAX } else { (1u64 << lam.nparams) - 1 } {
            return None;
        }
        let ret = aot::kind_de(it, &a.ret)?;
        let sid = self.specs.len();
        self.specs.push(Spec {
            fid,
            m,
            params: params.to_vec(),
            name: lam.name.clone(),
            lam: lam.clone(),
            ir: None,
            t: Typed { ret: Ty::K(ret), ..Typed::default() },
            owned: a.owned.clone(),
            inout: a.inout,
            code: None,
            body: None,
            ctys: Vec::new(),
            state: SpecState::Compiled,
            func: None,
            entry: None,
            clif: "precompiled (built into the binary)".into(),
        });
        let sig = codegen::native_sig(self.module.get(), &self.specs[sid]);
        let id = self.module.get().declare_function(&a.native, Linkage::Import, &sig).ok()?;
        // SAFETY: the image's entry wrapper of this specialisation, generated with `entry_sig`
        let entry: EntryFn = unsafe { std::mem::transmute::<usize, EntryFn>(a.entry) };
        let name = self.sig_desc(sid);
        let s = &mut self.specs[sid];
        s.func = Some(id);
        s.entry = Some(Rc::new(NativeEntry { entry, params: s.params.clone(), owned: s.owned.clone(), ret, inout: a.inout, name, form: Default::default() }));
        self.map.insert((fid, m, params.to_vec()), sid);
        Some(sid)
    }

    /// Finish the precompiled image: (ELF object, manifest).
    pub fn finish_aot(self, it: &Interp) -> Result<(Vec<u8>, String), String> {
        let out = self.aot.ok_or("not building an image")?;
        let manifest = aot::manifest(it, &out)?;
        let Mods::Obj(m) = self.module else { return Err("not building an image".into()) };
        let obj = m.finish().emit().map_err(|e| e.to_string())?;
        Ok((obj, manifest))
    }

    /// The typed SSA listing of a specialisation.
    pub fn typed_ir(&self, sid: usize) -> String {
        let s = &self.specs[sid];
        let (f, tys) = match (&s.code, &s.ir) {
            (Some(f), _) => (f, &s.ctys),
            (None, Some(f)) => (&**f, &s.t.tys),
            (None, None) => return String::new(),
        };
        let ty = |v: ir::V| match tys.get(v as usize) {
            Some(Ty::K(k)) => Some(k.name().to_string()),
            _ => None,
        };
        format!("{} -> {}\n{}", self.sig_desc(sid), ty_name(s.t.ret), f.display(&ty))
    }

    fn sig_desc(&self, sid: usize) -> String {
        let s = &self.specs[sid];
        format!("{}({})", s.name, s.params.iter().map(|k| format!("::{}", k.name())).collect::<Vec<_>>().join(", "))
    }

    /// `c_only`: infer and lower method `m` of `fid` for `kinds` and everything it calls.
    pub fn ensure_c(&mut self, it: &mut Interp, fid: u32, m: u32, kinds: Vec<Kind>) -> Result<usize, String> {
        self.check_epoch(it);
        self.ensure(it, fid, m, kinds).map_err(|Bail(why)| why)
    }

    /// Infer and compile the root specialisation and everything it calls.
    fn ensure(&mut self, it: &mut Interp, fid: u32, m: u32, params: Vec<Kind>) -> IResult<usize> {
        let new = !self.map.contains_key(&(fid, m, params.clone()));
        let root = self.spec(it, fid, m, params)?;
        self.finish_root(it, root, new)
    }

    /// Infer and compile specialisation `root` (just created if `new`) and its callees.
    fn finish_root(&mut self, it: &mut Interp, root: usize, new: bool) -> IResult<usize> {
        match &self.specs[root].state {
            SpecState::Compiled => return Ok(root),
            SpecState::Failed(why) => {
                if new && self.log {
                    eprintln!("[jit] stays in T0: {}: {why}", self.sig_desc(root));
                }
                return Err(Bail(why.clone()));
            }
            SpecState::Pending => {}
        }
        let first = root;
        self.fuel = comptime::TOTAL_FUEL;
        // fixpoint over the group of new specialisations
        let mut rounds = 0;
        loop {
            rounds += 1;
            if rounds > 50 {
                for s in &mut self.specs[first..] {
                    if s.state == SpecState::Pending {
                        s.state = SpecState::Failed("inference did not converge".into());
                    }
                }
                break;
            }
            let mut changed = false;
            let mut i = first;
            while i < self.specs.len() {
                if self.specs[i].state == SpecState::Pending {
                    let ir = self.specs[i].ir.clone().expect("pending specialisation without IR");
                    let params = self.specs[i].params.clone();
                    let t0 = std::time::Instant::now();
                    let fusing = std::mem::replace(&mut self.ad_fusing, false);
                    let r = infer::infer(it, self, &ir, &params);
                    self.ad_fusing = fusing;
                    self.times[1] += t0.elapsed().as_secs_f64();
                    match r {
                        Ok(t) => {
                            let s = &mut self.specs[i];
                            if s.t != t {
                                s.t = t;
                                changed = true;
                            }
                        }
                        Err(Bail(why)) => {
                            self.specs[i].state = SpecState::Failed(why);
                            changed = true;
                        }
                    }
                }
                i += 1;
            }
            if !changed {
                // a function that never returns normally stays in T0
                for s in &mut self.specs[first..] {
                    if s.state == SpecState::Pending && s.t.ret == Ty::Bottom {
                        s.state = SpecState::Failed("never returns".into());
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }
        let group: Vec<usize> = (first..self.specs.len()).filter(|&i| self.specs[i].state == SpecState::Pending).collect();
        if self.log {
            for i in first..self.specs.len() {
                match &self.specs[i].state {
                    SpecState::Failed(why) => {
                        eprintln!("[jit] stays in T0: {}: {why}", self.sig_desc(i))
                    }
                    SpecState::Compiled if self.specs[i].ir.is_none() => eprintln!("[jit] precompiled: {}", self.sig_desc(i)),
                    _ => eprintln!("[jit] compiling {} -> {:?}", self.sig_desc(i), self.specs[i].t.ret),
                }
            }
        }
        if !group.is_empty() {
            let t0 = std::time::Instant::now();
            let r = self.compile_group(it, &group);
            if self.log {
                eprintln!("[jit] compiled {} function(s) in {:.3} ms", group.len(), t0.elapsed().as_secs_f64() * 1e3);
            }
            if let Err(Bail(why)) = r {
                // (it stopped inside a function: the next one starts afresh)
                self.fctx = FunctionBuilderContext::new();
                for &i in &group {
                    self.specs[i].state = SpecState::Failed(format!("codegen: {why}"));
                }
                if self.log {
                    eprintln!("[jit] codegen failed: {why}");
                }
            }
        }
        match &self.specs[root].state {
            SpecState::Compiled => Ok(root),
            SpecState::Failed(why) => Err(Bail(why.clone())),
            SpecState::Pending => unreachable!(),
        }
    }

    /// Specialisation `sid` with direct calls, known values, no unreachable code (`comptime.rs`)
    /// and the small functions it calls inlined (`inline.rs`). `busy`: those being made.
    fn body(&mut self, it: &Interp, sid: usize, busy: &mut Vec<usize>) -> IResult<Rc<inline::Callee>> {
        let s = &self.specs[sid];
        if let Some(b) = &s.body {
            return Ok(b.clone());
        }
        let f = s.ir.clone().expect("compiling a specialisation without IR");
        let mut body = match comptime::specialise(it, &f, &s.t, true)? {
            Some((f, tys, targets)) => inline::Body { f, tys, targets },
            None => inline::Body { f: (*f).clone(), tys: s.t.tys.clone(), targets: s.t.targets.clone() },
        };
        let mut whole = true;
        let (mut writes, mut same) = (None, 0);
        if !self.c_only && self.inline {
            busy.push(sid);
            inline::inline_calls(&mut body, &mut |target, ks| {
                let infer::Target::User { fid, m } = target else { return None };
                let c = *self.map.get(&(fid, m, ks.to_vec()))?;
                if busy.contains(&c) {
                    whole = false;
                    return None;
                }
                if self.specs[c].ir.is_none() || matches!(self.specs[c].state, SpecState::Failed(_)) {
                    return None;
                }
                let g = self.body(it, c, busy).ok()?;
                inline::small(&g.body.f).then_some(g)
            });
            (writes, same) = effects::drop_same_writes(it, &mut body, &mut |target, ks| {
                let infer::Target::User { fid, m } = target else { return None };
                let c = *self.map.get(&(fid, m, ks.to_vec()))?;
                if busy.contains(&c) {
                    whole = false;
                    return None;
                }
                if self.specs[c].ir.is_none() || matches!(self.specs[c].state, SpecState::Failed(_)) {
                    return None;
                }
                self.body(it, c, busy).ok()
            });
            effects::share_reads(&mut body, &writes);
            busy.pop();
        }
        let s = &mut self.specs[sid];
        let c = Rc::new(inline::Callee { body, ret: s.t.ret, name: s.name.clone(), file: s.lam.file.clone(), writes, same });
        // (one that met itself is made again when it is compiled)
        if whole || busy.is_empty() {
            s.body = Some(c.clone());
        }
        Ok(c)
    }

    fn compile_group(&mut self, it: &mut Interp, group: &[usize]) -> IResult<()> {
        // ownership and reference counting
        let t_rc = std::time::Instant::now();
        for &sid in group {
            let body = self.body(it, sid, &mut Vec::new())?;
            let mut f = Rc::new(body.body.f.clone());
            let mut tys = Some(body.body.tys.clone());
            self.specs[sid].t.targets = body.body.targets.clone();
            let s = &self.specs[sid];
            // compiled, fused broadcasts and reductions (`fuse.rs`)
            let ret_of = |fid: u32, m: u32, ks: &[Kind]| self.map.get(&(fid, m, ks.to_vec())).map(|&c| self.specs[c].t.ret);
            if let Some((nf, ntys, ntargets)) = fuse::fuse(it, &f, tys.as_deref().unwrap_or(&s.t.tys), &s.t.targets, &ret_of) {
                f = Rc::new(nf);
                tys = Some(ntys);
                self.specs[sid].t.targets = ntargets;
            }
            let s = &self.specs[sid];
            let tys = tys.as_deref().unwrap_or(&s.t.tys);
            if let Some(nf) = ir::split_fields(&f, tys) {
                f = Rc::new(nf);
            }
            // owned-parameter mask of each call site's callee
            let mut owned_at: HashMap<u32, (Vec<bool>, bool)> = HashMap::new();
            for &b in &f.rpo {
                for inst in &f.blocks[b as usize].insts {
                    if let ir::Op::Call { args, site, inout, .. } = &inst.op {
                        if let (Some(infer::Target::Rt(_)), true) = (s.t.targets[*site as usize], *inout) {
                            // `push!(x, ...)` and friends update `x` in place: handed over unique
                            owned_at.insert(*site, (vec![true], false));
                        }
                        if let Some(infer::Target::User { fid, m }) = s.t.targets[*site as usize] {
                            let kinds: Option<Vec<Kind>> = args
                                .iter()
                                .map(|a| match tys[*a as usize] {
                                    Ty::K(k) => Some(k),
                                    Ty::Bottom => None,
                                })
                                .collect();
                            if let Some(callee) = kinds.and_then(|ks| self.map.get(&(fid, m, ks))) {
                                // compiled code makes an owned argument unique when it writes it
                                owned_at.insert(*site, (self.specs[*callee].owned.clone(), true));
                            }
                        }
                    }
                }
            }
            let callee_owned = |site: u32| owned_at.get(&site).cloned().unwrap_or_default();
            let (code, ctys) = rc::insert_rc(&f, tys, &s.params, &callee_owned);
            let s = &mut self.specs[sid];
            s.code = Some(code);
            s.ctys = ctys;
        }
        self.times[2] += t_rc.elapsed().as_secs_f64();
        if self.c_only {
            for &sid in group {
                self.specs[sid].state = SpecState::Compiled;
            }
            return Ok(());
        }
        let t_gen = std::time::Instant::now();
        // declare everything first so the group can call itself
        let mut entries = Vec::new();
        let mut names = Vec::new();
        for &sid in group {
            let sig = codegen::native_sig(self.module.get(), &self.specs[sid]);
            let esig = codegen::entry_sig(self.module.get());
            let (id, eid) = match &mut self.aot {
                None => (
                    self.module.get().declare_anonymous_function(&sig).map_err(|e| Bail(e.to_string()))?,
                    self.module.get().declare_anonymous_function(&esig).map_err(|e| Bail(e.to_string()))?,
                ),
                Some(a) => {
                    let n = a.next_fn;
                    a.next_fn += 1;
                    let (fname, ename) = (format!("jaot_f{n}"), format!("jaot_e{n}"));
                    let id = self.module.get().declare_function(&fname, Linkage::Export, &sig).map_err(|e| Bail(e.to_string()))?;
                    let eid = self.module.get().declare_function(&ename, Linkage::Export, &esig).map_err(|e| Bail(e.to_string()))?;
                    names.push((fname, ename));
                    (id, eid)
                }
            };
            self.specs[sid].func = Some(id);
            entries.push(eid);
        }
        let mut funcs: Vec<(FuncId, Function)> = Vec::new();
        for (k, &sid) in group.iter().enumerate() {
            let f = codegen::gen_native(self, it, sid)?;
            let e = codegen::gen_entry(self, sid, entries[k])?;
            funcs.push((self.specs[sid].func.unwrap(), f));
            funcs.push((entries[k], e));
        }
        self.times[3] += t_gen.elapsed().as_secs_f64();
        let t_cl = std::time::Instant::now();
        for (k, (id, f)) in funcs.into_iter().enumerate() {
            if k % 2 == 0 {
                self.specs[group[k / 2]].clif = f.display().to_string();
                if self.dump {
                    eprintln!("{}\n{}", self.typed_ir(group[k / 2]), f.display());
                }
            }
            let mut ctx = self.module.get().make_context();
            ctx.func = f;
            self.module.get().define_function(id, &mut ctx).map_err(|e| Bail(format!("{e:?}")))?;
            // `TUAR_JIT_DUMP=dir`: machine code of each native function, for `objdump -D -b binary
            // -m i386:x86-64 dir/<n>-<name>.bin`
            if let (Ok(dir), true) = (std::env::var("TUAR_JIT_DUMP"), k % 2 == 0) {
                if let Some(code) = ctx.compiled_code() {
                    let s = &self.specs[group[k / 2]];
                    let n = std::fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0);
                    let name: String = s.name.chars().map(|c| if c.is_alphanumeric() { c } else { '_' }).collect();
                    let _ = std::fs::write(format!("{dir}/{n:03}-{name}.bin"), code.code_buffer());
                }
            }
        }
        self.times[4] += t_cl.elapsed().as_secs_f64();
        if self.aot.is_some() {
            // into the image: record each specialisation in the manifest (no code to run now)
            for (k, &sid) in group.iter().enumerate() {
                let s = &self.specs[sid];
                let ret = match s.t.ret {
                    Ty::K(k) => k,
                    Ty::Bottom => Kind::Nothing,
                };
                let key = aot::spec_key(it, s.fid, s.m, &s.params).ok_or_else(|| Bail("specialisation cannot be named".into()))?;
                let line = aot::spec_line(it, &key, ret, &s.owned, s.inout, &names[k].0, &names[k].1).ok_or_else(|| Bail("result kind cannot be named".into()))?;
                self.aot.as_mut().unwrap().specs.push(line);
                self.specs[sid].state = SpecState::Compiled;
            }
            return Ok(());
        }
        let Mods::Jit(jm) = &mut self.module else { unreachable!() };
        jm.finalize_definitions().map_err(|e| Bail(e.to_string()))?;
        if let Ok(dir) = std::env::var("TUAR_JIT_DUMP") {
            // where each function is, for a sampling profiler
            let mut out = String::new();
            for &sid in group {
                let p = jm.get_finalized_function(self.specs[sid].func.expect("compiled"));
                out += &format!("{:x} {}\n", p as usize, self.specs[sid].name);
            }
            use std::io::Write;
            let _ = std::fs::OpenOptions::new().create(true).append(true).open(format!("{dir}/map.txt")).and_then(|mut f| f.write_all(out.as_bytes()));
        }
        for (k, &sid) in group.iter().enumerate() {
            let Mods::Jit(jm) = &mut self.module else { unreachable!() };
            let p = jm.get_finalized_function(entries[k]);
            // SAFETY: `p` is the entry wrapper generated with `entry_sig`, matching `EntryFn`.
            let entry: EntryFn = unsafe { std::mem::transmute::<*const u8, EntryFn>(p) };
            let s = &mut self.specs[sid];
            let ret = match s.t.ret {
                Ty::K(k) => k,
                Ty::Bottom => Kind::Nothing,
            };
            let name = self.sig_desc(sid);
            let s = &mut self.specs[sid];
            s.entry = Some(Rc::new(NativeEntry { entry, params: s.params.clone(), owned: s.owned.clone(), ret, inout: s.inout, name, form: Default::default() }));
            s.state = SpecState::Compiled;
        }
        Ok(())
    }
}

impl Jit {
    /// Methods were (re)defined: start over (old code stays allocated).
    fn check_epoch(&mut self, it: &Interp) {
        if it.epoch != self.epoch {
            self.specs.clear();
            self.map.clear();
            self.ad_map.clear();
            self.ad_gkeys.clear();
            self.ad_by_ref.clear();
            self.ad_raises.clear();
            self.irs.clear();
            self.irs_var.clear();
            self.folded.clear();
            self.epoch = it.epoch;
        }
    }

    /// Derivative code (`ad`) of `lam` for `args`, compiled and cached like a specialisation.
    /// Structs in the data go field by field, which lets the code use fields of any type it can
    /// convert; where that does not work (two values of one type with fields of different kinds,
    /// say) they go by reference, as to other compiled code.
    ///
    /// If neither works because of a branch that cannot be compiled, the code is made without
    /// that branch: taking it is an error.
    fn derive(&mut self, it: &mut Interp, lam: &Rc<Lambda>, closure: bool, mode: AdMode, args: &[Value]) -> Result<(Rc<NativeEntry>, Vec<u32>), String> {
        let lkey = (Rc::as_ptr(lam) as usize, mode);
        self.check_epoch(it);
        if !self.ad_raises.contains(&lkey) {
            match self.derive_by(it, lam, closure, mode, args) {
                Err(why) if !why.contains("global `") => {
                    self.ad_raise = true;
                    let r = self.derive_by(it, lam, closure, mode, args);
                    self.ad_raise = false;
                    return match r {
                        Ok(r) => {
                            self.ad_raises.insert(lkey);
                            Ok(r)
                        }
                        Err(w) if w.contains("global `") => Err(w),
                        Err(_) => Err(why),
                    };
                }
                r => return r,
            }
        }
        self.ad_raise = true;
        let r = self.derive_by(it, lam, closure, mode, args);
        self.ad_raise = false;
        r
    }

    fn derive_by(&mut self, it: &mut Interp, lam: &Rc<Lambda>, closure: bool, mode: AdMode, args: &[Value]) -> Result<(Rc<NativeEntry>, Vec<u32>), String> {
        let lkey = (Rc::as_ptr(lam) as usize, mode);
        self.check_epoch(it);
        self.ad_refs = self.ad_by_ref.get(&lkey).copied().unwrap_or_default();
        if self.ad_refs == AdForm::Fields {
            match self.derive_as(it, lam, closure, mode, args) {
                // (a definition to load first: the caller does, and tries again)
                Err(why) if !why.contains("global `") => {
                    let mut mixed = None;
                    let mut whole = why.contains(ad::NEEDS_WHOLE);
                    for form in [AdForm::Mixed, AdForm::Whole, AdForm::Refs] {
                        if form == AdForm::Whole && !whole {
                            continue;
                        }
                        self.ad_refs = form;
                        let r = self.derive_as(it, lam, closure, mode, args);
                        self.ad_refs = AdForm::Fields;
                        match r {
                            Ok(r) if r.0.params.iter().any(|k| tuar_vm::tier::holds_ref(*k)) => {
                                self.ad_by_ref.insert(lkey, form);
                                return Ok(r);
                            }
                            Ok(_) => {}
                            Err(w) if w.contains("global `") => return Err(w),
                            Err(w) => {
                                if self.log {
                                    eprintln!("[jit] derivative of {} with data passed as {form:?}: {w}", lam.name);
                                }
                                whole |= w.contains(ad::NEEDS_WHOLE);
                                if form == AdForm::Whole {
                                    mixed = Some(w);
                                } else {
                                    mixed.get_or_insert(w);
                                }
                            }
                        }
                    }
                    // (limits of the first form only: the reason the second gives is the one that matters)
                    let limit = why.contains("two values of one struct type") || why.contains("a write to a field of a") || why.contains(ad::NEEDS_WHOLE);
                    return Err(mixed.filter(|_| limit).unwrap_or(why));
                }
                r => return r,
            }
        }
        let r = self.derive_as(it, lam, closure, mode, args);
        self.ad_refs = AdForm::Fields;
        if r.is_err() {
            self.ad_by_ref.remove(&lkey);
        }
        r
    }

    fn derive_as(&mut self, it: &mut Interp, lam: &Rc<Lambda>, closure: bool, mode: AdMode, args: &[Value]) -> Result<(Rc<NativeEntry>, Vec<u32>), String> {
        self.check_epoch(it);
        let refs = self.ad_refs;
        let a = match tuar_vm::tier::AdArgs::of(args, refs) {
            Ok(a) => a,
            Err(why) if !why.is_empty() => return Err(why),
            Err(_) => {
                let bad: Vec<String> = args.iter().filter(|a| tuar_vm::tier::ad_kind(a).is_none()).map(|a| it.type_name_of(a)).collect();
                return Err(format!("argument type {} is not supported by the JIT", bad.join(", ")));
            }
        };
        let kinds = a.kinds.clone();
        if self.aot.is_none() && it.jit_ctx.aot_sites.is_empty() {
            if let Some(img) = aot::loaded() {
                it.jit_ctx.aot_sites = img.sites.clone();
            }
        }
        let key = (Rc::as_ptr(lam) as usize, a.key.clone(), mode);
        if let Some(&sid) = self.ad_map.get(&key) {
            let s = &self.specs[sid];
            let globals = s.ir.as_ref().map(|f| f.globals.clone()).unwrap_or_default();
            // the globals it reads must still have the kinds it was compiled for
            let gvals: Vec<Value> = globals.iter().map(|g| it.globals[*g as usize].clone()).collect();
            let now = tuar_vm::tier::AdArgs::data(&gvals, refs).ok().filter(|g| g.kinds.len() <= s.params.len() && self.ad_gkeys.get(&sid) == Some(&g.key));
            if now.is_some_and(|g| g.kinds[..] == s.params[s.params.len() - g.kinds.len()..]) {
                return match &s.state {
                    SpecState::Compiled => s.entry.clone().map(|e| (e, globals)).ok_or_else(|| "not compiled".to_string()),
                    SpecState::Failed(why) => Err(why.clone()),
                    SpecState::Pending => Err("internal: derivative still pending".into()),
                };
            }
            self.ad_map.remove(&key);
        }
        // load the standard-library code it may call, so it is inlined
        it.preload_lambda(lam);
        // (loading defines methods: without this, the code compiled now would be thrown away)
        self.check_epoch(it);
        let t0 = std::time::Instant::now();
        self.ad_args = a.args.clone();
        tuar_vm::tier::set_ad_arg_layouts(&a);
        let r = ad::derive(self, it, lam, closure, &kinds, mode);
        tuar_vm::tier::clear_ad_arg_layouts();
        self.ad_args.clear();
        let (f, params) = r.map_err(|Bail(why)| why)?;
        self.times[0] += t0.elapsed().as_secs_f64();
        let what = match mode {
            AdMode::Gradient => "gradient",
            AdMode::Vjp => "vjp",
            AdMode::Jvp => "jvp",
            AdMode::Hvp => "hvp",
        };
        let name: Sym = Rc::from(format!("{what}({})", lam.name.trim_start_matches('#')));
        let owned = params.iter().zip(&f.updated).map(|(k, u)| k.is_array() && *u).collect();
        let globals = f.globals.clone();
        let sid = self.specs.len();
        let gvals: Vec<Value> = globals.iter().map(|g| it.globals[*g as usize].clone()).collect();
        if let Ok(g) = tuar_vm::tier::AdArgs::data(&gvals, refs) {
            self.ad_gkeys.insert(sid, g.key);
        }
        self.specs.push(Spec {
            fid: u32::MAX,
            m: 0,
            params,
            lam: lam.clone(),
            name,
            inout: f.inout_mask(),
            ir: Some(Rc::new(f)),
            t: Typed::default(),
            owned,
            code: None,
            body: None,
            ctys: Vec::new(),
            state: SpecState::Pending,
            func: None,
            entry: None,
            clif: String::new(),
        });
        self.ad_map.insert(key, sid);
        match self.finish_root(it, sid, true) {
            Ok(sid) => {
                let e = self.specs[sid].entry.clone().ok_or_else(|| "not compiled".to_string())?;
                e.form.set(refs);
                Ok((e, globals))
            }
            Err(Bail(why)) => Err(format!("derivative code does not compile: {why}")),
        }
    }
}

impl JitBackend for Jit {
    fn compile(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value]) -> Result<Rc<NativeEntry>, String> {
        self.check_epoch(it);
        let Some(kinds) = args.iter().map(Kind::of).collect::<Option<Vec<_>>>() else {
            let bad: Vec<String> = args.iter().filter(|a| Kind::of(a).is_none()).map(|a| it.type_name_of(a)).collect();
            let why = format!("argument type {} is not supported by the JIT", bad.join(", "));
            if self.log {
                eprintln!("[jit] stays in T0: {}: {why}", it.call_sig(fid, args));
            }
            return Err(why);
        };
        if self.aot.is_none() && it.jit_ctx.aot_sites.is_empty() {
            if let Some(img) = aot::loaded() {
                it.jit_ctx.aot_sites = img.sites.clone();
            }
        }
        match self.ensure(it, fid, m, kinds) {
            // building the image: the interpreter runs the call
            Ok(_) if self.aot.is_some() => Err("precompiling".into()),
            Ok(sid) => self.specs[sid].entry.clone().ok_or_else(|| "not compiled".to_string()),
            Err(Bail(why)) => Err(why),
        }
    }

    fn describe(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value], native: bool) -> String {
        let Some(kinds) = args.iter().map(Kind::of).collect::<Option<Vec<_>>>() else {
            return "not compiled: argument types are not supported by the JIT".into();
        };
        self.check_epoch(it);
        match self.ensure(it, fid, m, kinds) {
            Ok(sid) => {
                let s = &self.specs[sid];
                if native { s.clif.clone() } else { self.typed_ir(sid) }
            }
            Err(Bail(why)) => format!("not compiled (runs in the interpreter): {why}"),
        }
    }

    fn pass_times(&self) -> Vec<(&'static str, f64)> {
        PASSES.iter().copied().zip(self.times).collect()
    }

    fn derivative(&mut self, it: &mut Interp, lam: &Rc<Lambda>, closure: bool, mode: AdMode, args: &[Value]) -> Result<(Rc<NativeEntry>, Vec<u32>), String> {
        self.derive(it, lam, closure, mode, args)
    }
}

/// Creates the Cranelift module on first use, so scripts that compile nothing pay no start-up cost.
#[derive(Default)]
pub struct LazyJit(Option<Jit>, f64);

impl LazyJit {
    fn get(&mut self) -> &mut Jit {
        if self.0.is_none() {
            let t0 = std::time::Instant::now();
            self.0 = Some(Jit::new());
            self.1 = t0.elapsed().as_secs_f64();
        }
        self.0.as_mut().unwrap()
    }
}

impl JitBackend for LazyJit {
    fn factory(&self) -> Option<fn() -> Box<dyn JitBackend>> {
        Some(|| Box::new(LazyJit::default()))
    }
    fn compile(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value]) -> Result<Rc<NativeEntry>, String> {
        self.get().compile(it, fid, m, args)
    }
    fn describe(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value], native: bool) -> String {
        self.get().describe(it, fid, m, args, native)
    }
    fn precompiled(&self, it: &Interp, fid: u32, m: u32, args: &[Value]) -> bool {
        aot::has(it, fid, m, args)
    }
    fn derivative(&mut self, it: &mut Interp, lam: &Rc<Lambda>, closure: bool, mode: AdMode, args: &[Value]) -> Result<(Rc<NativeEntry>, Vec<u32>), String> {
        self.get().derive(it, lam, closure, mode, args)
    }
    fn pass_times(&self) -> Vec<(&'static str, f64)> {
        let mut v = vec![("setup", self.1)];
        v.extend(self.0.as_ref().map(|j| j.pass_times()).unwrap_or_default());
        v
    }
}

/// Install the JIT into an interpreter, with the mode taken from `TUAR_JIT`. With `TUAR_JIT=off`
/// ordinary calls stay in the interpreter, but derivative code (`gradient`, ...) still compiles.
pub fn install(it: &mut Interp) {
    it.jit_mode = tuar_vm::tier::JitMode::from_env();
    it.jit = Some(Box::new(LazyJit::default()));
}

fn ty_name(t: Ty) -> &'static str {
    match t {
        Ty::K(k) => k.name(),
        Ty::Bottom => "Union{}",
    }
}
