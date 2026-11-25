//! T1: Cranelift JIT for type-inferred specialisations (PLAN.md, Phase 2).
//!
//! `Jit` implements `j_vm::tier::JitBackend`. For a method and concrete argument kinds it infers
//! kinds for every slot (`infer.rs`), including all user functions it calls (recursively, with a
//! fixpoint for recursion), and compiles the whole group with Cranelift (`codegen.rs`). If anything
//! in the group is outside the supported subset, the root stays in the interpreter.
mod codegen;
pub mod infer;
mod rt;

use cranelift_codegen::ir::Function;
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::FunctionBuilderContext;
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Module, default_libcall_names};
use infer::{Bail, IResult, Ty};
use j_vm::interp::Interp;
use j_vm::lower::Lambda;
use j_vm::tier::{EntryFn, JitBackend, Kind, NativeEntry};
use j_vm::value::{Sym, Value};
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
    pub slots: Vec<Ty>,
    pub ret: Ty,
    pub mutated: Vec<bool>,
    pub state: SpecState,
    pub func: Option<FuncId>,
    pub entry: Option<Rc<NativeEntry>>,
    /// CLIF text, kept for `@code_ir`.
    pub ir: String,
}

pub struct Jit {
    module: JITModule,
    pub specs: Vec<Spec>,
    map: HashMap<(u32, u32, Vec<Kind>), usize>,
    epoch: u32,
    helpers: HashMap<&'static str, FuncId>,
    fctx: FunctionBuilderContext,
    log: bool,
    dump: bool,
}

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
        let isa = cranelift_native::builder()
            .expect("host machine is not supported by Cranelift")
            .finish(settings::Flags::new(flags))
            .expect("Cranelift ISA");
        let mut jb = JITBuilder::with_isa(isa, default_libcall_names());
        let hs = rt::helpers();
        for (name, ptr, _, _) in &hs {
            jb.symbol(*name, *ptr);
        }
        let mut module = JITModule::new(jb);
        let mut helpers = HashMap::new();
        for (name, _, params, rets) in &hs {
            let mut sig = module.make_signature();
            for c in params.chars() {
                sig.params.push(codegen::abi_param(c));
            }
            for c in rets.chars() {
                sig.returns.push(codegen::abi_param(c));
            }
            let id = module.declare_function(name, cranelift_module::Linkage::Import, &sig).expect("declare helper");
            helpers.insert(*name, id);
        }
        Jit {
            module,
            specs: Vec::new(),
            map: HashMap::new(),
            epoch: u32::MAX,
            helpers,
            fctx: FunctionBuilderContext::new(),
            log: std::env::var("J_JIT_LOG").is_ok_and(|v| !v.is_empty() && v != "0"),
            dump: std::env::var("J_JIT_LOG").is_ok_and(|v| v == "ir"),
        }
    }

    /// Get or create the specialisation of method `m` of `fid` for `params`.
    pub fn spec(&mut self, it: &Interp, fid: u32, m: u32, params: Vec<Kind>) -> IResult<usize> {
        if let Some(&sid) = self.map.get(&(fid, m, params.clone())) {
            return Ok(sid);
        }
        let method = &it.fns[fid as usize].methods[m as usize];
        let lam = method.lambda.clone();
        let mutated = infer::mutated_params(&lam);
        let sid = self.specs.len();
        self.specs.push(Spec {
            fid,
            m,
            params: params.clone(),
            name: lam.name.clone(),
            lam,
            slots: Vec::new(),
            ret: Ty::Bottom,
            mutated,
            state: SpecState::Pending,
            func: None,
            entry: None,
            ir: String::new(),
        });
        self.map.insert((fid, m, params), sid);
        Ok(sid)
    }

    fn sig_desc(&self, sid: usize) -> String {
        let s = &self.specs[sid];
        format!("{}({})", s.name, s.params.iter().map(|k| format!("::{}", k.name())).collect::<Vec<_>>().join(", "))
    }

    /// Infer and compile the root specialisation and everything it calls.
    fn ensure(&mut self, it: &mut Interp, fid: u32, m: u32, params: Vec<Kind>) -> IResult<usize> {
        let root = self.spec(it, fid, m, params)?;
        match &self.specs[root].state {
            SpecState::Compiled => return Ok(root),
            SpecState::Failed(why) => return Err(Bail(why.clone())),
            SpecState::Pending => {}
        }
        let first = root;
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
                    let lam = self.specs[i].lam.clone();
                    let params = self.specs[i].params.clone();
                    match infer::infer(it, self, &lam, &params) {
                        Ok((slots, ret)) => {
                            let s = &mut self.specs[i];
                            if s.ret != ret || s.slots != slots {
                                s.ret = ret;
                                s.slots = slots;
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
                    if s.state == SpecState::Pending && s.ret == Ty::Bottom {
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
                    SpecState::Failed(why) => eprintln!("[jit] stays in T0: {}: {why}", self.sig_desc(i)),
                    _ => eprintln!("[jit] compiling {} -> {:?}", self.sig_desc(i), self.specs[i].ret),
                }
            }
        }
        if !group.is_empty() {
            if let Err(Bail(why)) = self.compile_group(it, &group) {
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

    fn compile_group(&mut self, it: &mut Interp, group: &[usize]) -> IResult<()> {
        // declare everything first so the group can call itself
        let mut entries = Vec::new();
        for &sid in group {
            let sig = codegen::native_sig(&self.module, &self.specs[sid]);
            let id = self.module.declare_anonymous_function(&sig).map_err(|e| Bail(e.to_string()))?;
            self.specs[sid].func = Some(id);
            let esig = codegen::entry_sig(&self.module);
            entries.push(self.module.declare_anonymous_function(&esig).map_err(|e| Bail(e.to_string()))?);
        }
        let mut funcs: Vec<(FuncId, Function)> = Vec::new();
        for (k, &sid) in group.iter().enumerate() {
            let f = codegen::gen_native(self, it, sid)?;
            let e = codegen::gen_entry(self, sid, entries[k])?;
            funcs.push((self.specs[sid].func.unwrap(), f));
            funcs.push((entries[k], e));
        }
        for (k, (id, f)) in funcs.into_iter().enumerate() {
            if k % 2 == 0 {
                self.specs[group[k / 2]].ir = f.display().to_string();
                if self.dump {
                    eprintln!("{}", f.display());
                }
            }
            let mut ctx = self.module.make_context();
            ctx.func = f;
            self.module.define_function(id, &mut ctx).map_err(|e| Bail(format!("{e:?}")))?;
        }
        self.module.finalize_definitions().map_err(|e| Bail(e.to_string()))?;
        for (k, &sid) in group.iter().enumerate() {
            let p = self.module.get_finalized_function(entries[k]);
            // SAFETY: `p` is the entry wrapper generated with `entry_sig`, matching `EntryFn`.
            let entry: EntryFn = unsafe { std::mem::transmute::<*const u8, EntryFn>(p) };
            let s = &mut self.specs[sid];
            let ret = match s.ret {
                Ty::K(k) => k,
                Ty::Bottom => Kind::Nothing,
            };
            s.entry = Some(Rc::new(NativeEntry { entry, params: s.params.clone(), mutated: s.mutated.clone(), ret, inout: s.lam.inout }));
            s.state = SpecState::Compiled;
        }
        Ok(())
    }
}

impl JitBackend for Jit {
    fn compile(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value]) -> Option<Rc<NativeEntry>> {
        if it.epoch != self.epoch {
            // methods were (re)defined: start over (old code stays allocated)
            self.specs.clear();
            self.map.clear();
            self.epoch = it.epoch;
        }
        let kinds = args.iter().map(Kind::of).collect::<Option<Vec<_>>>()?;
        match self.ensure(it, fid, m, kinds) {
            Ok(sid) => self.specs[sid].entry.clone(),
            Err(_) => None,
        }
    }

    fn describe(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value], _native: bool) -> String {
        let Some(kinds) = args.iter().map(Kind::of).collect::<Option<Vec<_>>>() else {
            return "not compiled: argument types are not supported by the JIT".into();
        };
        if it.epoch != self.epoch {
            self.specs.clear();
            self.map.clear();
            self.epoch = it.epoch;
        }
        match self.ensure(it, fid, m, kinds) {
            Ok(sid) => {
                let s = &self.specs[sid];
                let mut out = String::new();
                for (i, t) in s.slots.iter().enumerate() {
                    if let Ty::K(k) = t {
                        out.push_str(&format!("  {}::{}\n", s.lam.slot_names[i], k.name()));
                    }
                }
                out.push_str(&s.ir);
                out
            }
            Err(Bail(why)) => format!("not compiled (runs in the interpreter): {why}"),
        }
    }
}

/// Creates the Cranelift module on first use, so scripts that compile nothing pay no start-up cost.
#[derive(Default)]
pub struct LazyJit(Option<Jit>);

impl JitBackend for LazyJit {
    fn compile(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value]) -> Option<Rc<NativeEntry>> {
        self.0.get_or_insert_with(Jit::new).compile(it, fid, m, args)
    }
    fn describe(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value], native: bool) -> String {
        self.0.get_or_insert_with(Jit::new).describe(it, fid, m, args, native)
    }
}

/// Install the JIT into an interpreter, with the mode taken from `J_JIT`.
pub fn install(it: &mut Interp) {
    it.jit_mode = j_vm::tier::JitMode::from_env();
    if it.jit_mode != j_vm::tier::JitMode::Off {
        it.jit = Some(Box::new(LazyJit::default()));
    }
}
