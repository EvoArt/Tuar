//! T0 tier: tree-walking interpreter over lowered `Node`s.
use crate::host::uz;
use crate::lower::{Arg, BinOp, CallCache, InoutPlace, KeyIndex, LValue, Lambda, Lowerer, Node, PathKey, PathOp, PathRoot, PathStep, Pattern};
use crate::value::*;
use tuar_syntax::Expr;
use std::cell::Cell;
use std::collections::HashMap;
use std::io::Write;
use std::rc::Rc;
use crate::clock::Instant;

// ------------------------------------------------------------------------------------- errors

/// Set by the REPL's Ctrl-C handler to stop the running program: loops and calls in the
/// interpreter poll it and raise `InterruptException`.
pub static INTERRUPT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A stack frame: (function, line, file). The file is empty for standard-library code, which is
/// found by name when the error is printed.
pub type Frame = (Sym, u32, Sym);

#[derive(Debug, Clone)]
pub struct TuarError {
    pub msg: String,
    pub line: u32,
    pub trace: Vec<Frame>,
    /// value passed to `throw`, if any
    pub value: Option<Value>,
}

impl TuarError {
    pub fn new(msg: impl Into<String>, line: u32) -> TuarError {
        TuarError { msg: msg.into(), line, trace: Vec::new(), value: None }
    }
}

pub enum Ctrl {
    Return(Value),
    Break,
    Continue,
    Err(Box<TuarError>),
}

impl From<TuarError> for Ctrl {
    fn from(e: TuarError) -> Ctrl {
        Ctrl::Err(Box::new(e))
    }
}

pub type R = Result<Value, Ctrl>;
pub type Builtin = fn(&mut Interp, &mut Vec<Value>, &[(Sym, Value)]) -> R;

pub struct Method {
    pub sig: Vec<Type>,
    pub vararg: bool,
    pub lambda: Rc<Lambda>,
}

impl Method {
    pub fn new(sig: Vec<Type>, vararg: bool, lambda: Rc<Lambda>) -> Method {
        Method { sig, vararg, lambda }
    }
}

pub struct Function {
    pub name: Sym,
    pub methods: Vec<Method>,
    pub builtin: Option<Builtin>,
    /// Owned by the Tuar standard library: extending it requires one of your own types (closed dispatch).
    pub base: bool,
    /// What the builtin does with `missing`: nothing special, `missing` for a `missing` argument
    /// (1), or for an array with one (2).
    pub missing: u8,
    /// The in-out set (`Interp::inout_mask`) and the epoch + 1 it was found in (0: not yet).
    pub inout_cache: std::cell::Cell<(u32, u64)>,
}

impl Function {
    fn new(name: Sym, base: bool) -> Function {
        Function { name, methods: Vec::new(), builtin: None, base, missing: 0, inout_cache: Default::default() }
    }
}

const MAX_DEPTH: usize = 20_000;
pub(crate) const NO_METHOD: u32 = u32::MAX;

pub struct Interp {
    pub globals: Vec<Value>,
    pub global_names: Vec<Sym>,
    global_ids: HashMap<Sym, u32>,
    pub global_const: Vec<bool>,
    pub fns: Vec<Function>,
    fn_by_name: HashMap<Sym, u32>,
    pub types: TypeRegistry,
    pub stack: Vec<Value>,
    pub base: usize,
    depth: usize,
    /// The running closure of a `self_ref` local function (`Node::SelfClosure`).
    self_closure: Value,
    /// The stack frames of the error last caught by `try`/`catch` (`catch_backtrace()`).
    pub caught: Vec<Frame>,
    /// `depth` inside the running top-level statement (its thunk).
    top_depth: usize,
    pub line: u32,
    pub epoch: u32,
    pub rng: crate::rng::Xoshiro,
    pub out: Vec<u8>,
    pub capture: bool,
    pub start: Instant,
    pub file: String,
    /// The script the run started from (empty if none): packages resolve from its project, as
    /// Julia's do from the active project, also in code it `include`s from elsewhere.
    pub entry_file: String,
    /// `file` as frames share it, and the standard library's empty name (`file_sym`).
    file_cached: Sym,
    no_file: Sym,
    /// Loading the standard library: may extend base functions, and new functions are base.
    pub base_mode: bool,
    /// `Logging.with_logger(f, NullLogger())` depth: log messages are dropped while above 0.
    pub log_muted: i32,
    /// The running function, when it may lose a write through a field of a parameter
    /// (`Lambda::field_suspects`); otherwise `None`.
    cur_lam: Option<Rc<Lambda>>,
    /// T1 backend (installed by the embedder, e.g. the CLI) and when to use it.
    pub jit: Option<Box<dyn crate::tier::JitBackend>>,
    pub jit_mode: crate::tier::JitMode,
    pub jit_ctx: Box<crate::tier::JitCtx>,
    /// Native stack native code may use per entry from the interpreter.
    pub native_stack_budget: usize,
    /// Argument words of `call_native`, reused across calls (a nested call takes a fresh one).
    pub native_words: Vec<u64>,
    /// Function-level profiler (`tuar --profile`).
    pub prof: Option<Box<crate::prof::Profiler>>,
    /// Total time spent compiling (JIT), in nanoseconds (`@time`).
    pub compile_ns: u64,
    /// Where `flush_out` sends output instead of stdout (an embedder: R's console, Julia's
    /// `stdout`), and whether to flush at every newline (so output appears as it is printed).
    pub out_sink: Option<Box<dyn FnMut(&[u8])>>,
    pub flush_lines: bool,
    /// Host format and optional viewer for plots passed to `display`.
    pub plot_display: Option<crate::docshow::PlotDisplay>,
    /// Recycled argument vectors for calls from T0.
    argpool: Vec<Vec<Value>>,
    /// Set by `tier_call` when the specialisation stays in T0 for good.
    pub(crate) tier_failed: bool,
    /// Standard-library files not loaded yet: name they define -> index in `STDLIB`.
    /// Standard-library statements not loaded yet, by the name that needs them (`STDLIB_STMTS`
    /// indices: definitions of the name first, then methods whose signatures mention it).
    lazy: HashMap<Sym, Vec<u32>>,
    stmt_loaded: Vec<bool>,
    /// standard-library types whose definitions are running, and statements waiting for them
    stmt_defining: Vec<&'static str>,
    stmt_waiting: Vec<u32>,
    /// Nesting depth of standard-library loading (for `TUAR_STDLIB_TIMES`).
    load_depth: u32,
    /// Modules (`modules.rs`); index 0 is Main. `cur_module` is the one whose code runs or is
    /// being lowered.
    pub modules: Vec<crate::modules::Module>,
    /// Variables that were given a module, `PT = PlotPhyloTree`: `PT.T` in a type is that module's.
    pub(crate) module_aliases: HashMap<String, usize>,
    pub cur_module: usize,
    /// Packages loaded by `using`/`import`, by name.
    pub packages: HashMap<String, usize>,
    pub(crate) loading_packages: Vec<String>,
    /// Packages loaded from files, with their root folders: where `[extensions]` are looked up
    pub(crate) pkg_roots: Vec<(String, std::path::PathBuf)>,
    pub(crate) pkg_start: Option<std::path::PathBuf>,
    /// Warnings given so far (`warn.rs`): message and line.
    pub warnings: Vec<(String, u32)>,
    /// Globals below this are the builtins' and the prelude's.
    base_globals: usize,
    /// Constant globals whose arrays compiled code holds (`embed_global`).
    embedded: std::cell::RefCell<Embedded>,
    any_embedded: Cell<bool>,
    /// User macros (`meta.rs`): function id -> module that defines it.
    pub macro_modules: HashMap<u32, usize>,
    /// Templates of quoted expressions.
    pub quotes: Vec<Rc<Expr>>,
    /// Counter for generated names.
    pub gensym: u32,
    /// `@generated` functions (`meta.rs`), by the id their methods pass to `#gencall`.
    pub generated: Vec<crate::meta::Generated>,
    /// `finalizer(f, x)` (`ffi.rs`)
    pub finalizers: crate::ffi::Finalizers,
}

/// Compiled code treats the array of a `const` global as a constant. Its contents may change
/// though (`C[1] = x`): a write at top level then drops all compiled code (`unembed`), and an
/// array that functions write into is never a constant.
#[derive(Default)]
struct Embedded {
    live: std::collections::HashSet<u32>,
    /// Writes after compiled code held the array.
    writes: HashMap<u32, u32>,
    in_functions: std::collections::HashSet<u32>,
}

/// After this many writes to an embedded array, code that reads it stays in T0.
const MAX_EMBED_WRITES: u32 = 3;

mod stdlib_index {
    include!(concat!(env!("OUT_DIR"), "/stdlib_index.rs"));
}
pub use stdlib_index::{STDLIB, STDLIB_STMTS, STDLIB_TYPES};

/// The type that `MIME"s"` stands for (`prelude.tuar`): one for each MIME type Tuar can display.
pub fn mime_type(s: &str) -> &'static str {
    match s {
        "text/plain" => "_MIMEText",
        "image/svg+xml" => "_MIMESvg",
        "text/html" => "_MIMEHtml",
        "image/png" => "_MIMEPng",
        _ => "_MIMEOther",
    }
}

impl Default for Interp {
    fn default() -> Self {
        Self::new()
    }
}

impl Interp {
    pub fn new() -> Interp {
        let mut it = Interp {
            globals: Vec::new(),
            global_names: Vec::new(),
            global_ids: HashMap::new(),
            global_const: Vec::new(),
            file_cached: Rc::from(""),
            no_file: Rc::from(""),
            fns: Vec::new(),
            fn_by_name: HashMap::new(),
            types: TypeRegistry::default(),
            stack: Vec::with_capacity(1 << 16),
            base: 0,
            depth: 0,
            self_closure: Value::Nothing,
            caught: Vec::new(),
            top_depth: 1,
            line: 0,
            epoch: 0,
            rng: crate::rng::Xoshiro::from_seed(42),
            out: Vec::with_capacity(1 << 16),
            capture: false,
            start: Instant::now(),
            file: "none".into(),
            entry_file: String::new(),
            base_mode: false,
            log_muted: 0,
            cur_lam: None,
            jit: None,
            jit_mode: crate::tier::JitMode::Off,
            jit_ctx: Box::new(crate::tier::JitCtx::new()),
            native_stack_budget: 16 << 20,
            native_words: Vec::new(),
            prof: None,
            compile_ns: 0,
            out_sink: None,
            flush_lines: false,
            plot_display: None,
            argpool: Vec::new(),
            tier_failed: false,
            lazy: HashMap::new(),
            stmt_loaded: vec![false; STDLIB_STMTS.len()],
            stmt_defining: Vec::new(),
            stmt_waiting: Vec::new(),
            load_depth: 0,
            modules: vec![crate::modules::Module::main()],
            module_aliases: HashMap::new(),
            cur_module: crate::modules::MAIN,
            packages: HashMap::new(),
            loading_packages: Vec::new(),
            pkg_roots: Vec::new(),
            pkg_start: None,
            warnings: Vec::new(),
            base_globals: 0,
            embedded: Default::default(),
            any_embedded: Cell::new(false),
            macro_modules: HashMap::new(),
            quotes: Vec::new(),
            gensym: 0,
            generated: Vec::new(),
            finalizers: Default::default(),
        };
        crate::tier::clear_struct_layouts();
        crate::value::define_refs(&mut it.types);
        crate::builtins::register(&mut it);
        for (names, k) in [(crate::builtins::LIFT_MISSING, 1), (crate::builtins::REDUCE_MISSING, 2)] {
            for n in names {
                if let Some(f) = it.builtin_id(n) {
                    it.fns[f as usize].missing = k;
                }
            }
        }
        it.base_mode = true;
        if let Err(e) = it.run_source(include_str!("prelude.tuar")) {
            panic!("Tuar prelude failed to load: {}: {}", e.line, e.msg);
        }
        it.base_mode = false;
        // the rest of the standard library loads on first use, statement by statement
        let mut eager = Vec::new();
        for (k, (_, _, _, _, defines, types)) in STDLIB_STMTS.iter().enumerate() {
            let k = k as u32;
            for d in defines.iter() {
                if it.global_value(d).is_some() {
                    // a method of a builtin for builtin types only: needed from the start
                    if types.is_empty() {
                        eager.push(k);
                    }
                    continue;
                }
                let e = it.lazy.entry(Rc::from(*d)).or_default();
                if types.is_empty() || STDLIB_TYPES.contains(d) {
                    e.push(k);
                }
            }
            for t in types.iter() {
                it.lazy.entry(Rc::from(*t)).or_default().push(k);
            }
        }
        // a type's own definitions before the methods that mention it
        for (name, list) in it.lazy.iter_mut() {
            list.sort_by_key(|k| (!STDLIB_STMTS[*k as usize].4.contains(&&**name), *k));
            list.dedup();
        }
        for k in eager {
            if let Err(e) = it.load_stmt(k) {
                panic!("Tuar standard library failed to load: {}", e.msg);
            }
        }
        if let (Some(Value::Type(e)), Some(Value::Type(x))) = (it.global_value("ErrorException").cloned(), it.global_value("Exception").cloned()) {
            if let (Type::Struct(e), Type::Abstract(x)) = (&*e, &*x) {
                it.types.structs[*e as usize].supertype = Some(*x);
                set_supertype(true, *e, Some(*x));
            }
        }
        it.base_globals = it.globals.len();
        it
    }

    // -------------------------------------------------------------------------- globals

    pub fn global_id(&mut self, name: &str) -> u32 {
        if let Some(id) = self.global_ids.get(name) {
            return *id;
        }
        let id = self.globals.len() as u32;
        let s: Sym = Rc::from(name);
        self.globals.push(Value::Undef);
        self.global_names.push(s.clone());
        self.global_const.push(false);
        self.global_ids.insert(s, id);
        id
    }

    pub fn global_value(&self, name: &str) -> Option<&Value> {
        self.global_ids.get(name).map(|id| &self.globals[*id as usize]).filter(|v| !matches!(v, Value::Undef))
    }

    /// Is global `name` one of the builtins (or the prelude's)?
    pub(crate) fn is_base_global(&self, name: &str) -> bool {
        self.global_ids.get(name).is_some_and(|id| (*id as usize) < self.base_globals && !matches!(self.globals[*id as usize], Value::Undef))
    }

    pub fn set_global(&mut self, name: &str, v: Value) {
        let id = self.global_id(name);
        if self.any_embedded.get() {
            self.unembed(id);
        }
        self.globals[id as usize] = v;
    }

    /// Compiled code is about to hold the value of constant global `g`. False: it must not.
    pub fn embed_global(&self, g: u32) -> bool {
        let mut e = self.embedded.borrow_mut();
        if e.in_functions.contains(&g) || e.writes.get(&g).is_some_and(|n| *n >= MAX_EMBED_WRITES) {
            return false;
        }
        e.live.insert(g);
        self.any_embedded.set(true);
        true
    }

    /// Global `g` is about to change: forget compiled code that holds its value.
    #[cold]
    fn unembed(&mut self, g: u32) {
        let e = self.embedded.get_mut();
        if e.live.remove(&g) {
            *e.writes.entry(g).or_default() += 1;
            self.any_embedded.set(!e.live.is_empty());
            self.epoch += 1;
        }
    }

    /// A function being defined writes into global `g`.
    pub(crate) fn written_in_function(&mut self, g: u32) {
        self.unembed(g);
        self.embedded.get_mut().in_functions.insert(g);
    }

    pub fn def_builtin(&mut self, name: &str, f: Builtin) -> u32 {
        let fid = self.builtin_fid(name);
        self.fns[fid as usize].builtin = Some(f);
        fid
    }

    /// Function id of an existing builtin, whatever the user has bound to its name.
    pub fn builtin_id(&self, name: &str) -> Option<u32> {
        self.fn_by_name.get(name).copied()
    }

    /// Function id for a standard-library function name, creating an empty one if needed.
    pub fn builtin_fid(&mut self, name: &str) -> u32 {
        if let Some(f) = self.fn_by_name.get(name) {
            return *f;
        }
        // a standard-library function defined in Tuar
        if let Some(Value::Func(f)) = self.global_value(name) {
            let f = *f;
            self.fn_by_name.insert(Rc::from(name), f);
            return f;
        }
        let fid = self.fns.len() as u32;
        let s: Sym = Rc::from(name);
        self.fns.push(Function::new(s.clone(), true));
        self.fn_by_name.insert(s, fid);
        self.set_global(name, Value::Func(fid));
        fid
    }

    pub fn flush_out(&mut self) {
        if !self.capture && !self.out.is_empty() && self.out_sink.is_some() {
            let out = std::mem::take(&mut self.out);
            (self.out_sink.as_mut().unwrap())(&out);
            self.out = out;
            self.out.clear();
            return;
        }
        if !self.capture && !self.out.is_empty() {
            let mut so = std::io::stdout().lock();
            let _ = so.write_all(&self.out);
            let _ = so.flush();
            self.out.clear();
        }
    }

    pub fn write_out(&mut self, s: &str) {
        self.out.extend_from_slice(s.as_bytes());
        if self.out.len() > (1 << 16) || (self.flush_lines && s.contains('\n')) {
            self.flush_out();
        }
    }

    /// The file being run, for the stack frames of code lowered now (empty while the standard
    /// library loads).
    pub fn file_sym(&mut self) -> Sym {
        if self.base_mode {
            return self.no_file.clone();
        }
        if *self.file_cached != *self.file {
            self.file_cached = Rc::from(self.file.as_str());
        }
        self.file_cached.clone()
    }

    pub fn err(&self, msg: impl Into<String>) -> Ctrl {
        Ctrl::Err(Box::new(TuarError::new(msg, self.line)))
    }

    /// `InterruptException` if Ctrl-C was pressed (see [`INTERRUPT`]).
    #[inline(always)]
    fn poll_interrupt(&self) -> Result<(), Ctrl> {
        if INTERRUPT.load(std::sync::atomic::Ordering::Relaxed) {
            return Err(self.interrupted());
        }
        Ok(())
    }

    #[cold]
    fn interrupted(&self) -> Ctrl {
        INTERRUPT.store(false, std::sync::atomic::Ordering::Relaxed);
        self.err("InterruptException:")
    }

    pub fn type_name_of(&self, v: &Value) -> String {
        self.types.value_type_name(v)
    }

    // ------------------------------------------------------------------------ top level

    /// Parse and run source code; returns the value of the last statement.
    pub fn run_source(&mut self, src: &str) -> Result<Value, TuarError> {
        let ast = tuar_syntax::parse_toplevel(src).map_err(|e| TuarError::new(format!("syntax: {}", e.msg), e.line))?;
        self.run_toplevel(&ast)
    }

    pub fn run_toplevel(&mut self, ast: &Expr) -> Result<Value, TuarError> {
        self.prescan_toplevel(ast);
        let mut last = Value::Nothing;
        let mut line = 0;
        for s in ast.args() {
            if let Expr::Line(l) = s {
                line = *l;
                continue;
            }
            last = self.run_stmt(s, line)?;
        }
        Ok(last)
    }

    pub(crate) fn run_stmt_pub(&mut self, s: &Expr, line: u32) -> Result<Value, TuarError> {
        self.run_stmt(s, line)
    }

    pub(crate) fn ctrl_to_error(&self, c: Ctrl) -> TuarError {
        match c {
            Ctrl::Err(e) => *e,
            Ctrl::Return(_) => TuarError::new("`return` outside of a function", self.line),
            _ => TuarError::new("break/continue outside of a loop", self.line),
        }
    }

    fn run_stmt(&mut self, s: &Expr, line: u32) -> Result<Value, TuarError> {
        self.line = line;
        match s {
            Expr::Node(h, a) if h == "toplevel" => {
                let mut last = Value::Nothing;
                let mut l = line;
                for x in a {
                    if let Expr::Line(n) = x {
                        l = *n;
                        continue;
                    }
                    last = self.run_stmt(x, l)?;
                }
                Ok(last)
            }
            // (`function (x) ... end` is an anonymous function: lowered below)
            Expr::Node(h, a) if h == "function" && !(a.len() == 2 && (a[0].is_head("tuple") || a[0].is_head("..."))) => {
                if a.len() == 1 {
                    let name = a[0].as_sym().unwrap_or("?").to_string();
                    let key = self.def_key(&name);
                    let fid = self.user_fid(&key, &name, line)?;
                    return Ok(Value::Func(fid));
                }
                self.define_method(&a[0], &a[1], line)
            }
            Expr::Node(h, a) if h == "=" && is_method_def(&a[0]) => self.define_method(&a[0], &a[1], line),
            Expr::Node(h, a) if h == "struct" => self.define_struct(a, line),
            Expr::Node(h, a) if h == "abstract" => self.define_abstract(&a[0], line),
            Expr::Node(h, a) if h == "macrocall" && a[0].as_sym() == Some("Core.@doc") => match &a[2] {
                // a docstring for a name or a signature `f(x)`: nothing to run
                Expr::Sym(_) => Ok(Value::Nothing),
                Expr::Node(h2, _) if matches!(h2.as_str(), "call" | "." | "where" | "::") => Ok(Value::Nothing),
                s => self.run_stmt(s, line),
            },
            // `Base.@ccallable function f(...)::R`: an export of a library compiled ahead of time
            // (`tuar build`); here, the plain definition
            Expr::Node(h, a) if h == "macrocall" && is_ccallable(&a[0]) => match a[1..].iter().rfind(|x| !matches!(x, Expr::Line(_))) {
                Some(def) => self.run_stmt(def, line),
                None => Ok(Value::Nothing),
            },
            Expr::Node(h, a) if h == "macro" => crate::meta::define_macro(self, a, line),
            Expr::Node(h, a) if h == "macrocall" && crate::meta::find_macro(self, &a[0]).is_some() => {
                let (f, m) = crate::meta::find_macro(self, &a[0]).unwrap();
                let e = crate::meta::expand(self, f, m, &a[1..], line)?;
                self.prescan_toplevel(&Expr::node("toplevel", vec![e.clone()]));
                self.run_stmt(&e, line)
            }
            Expr::Node(h, a) if h == "macrocall" && macro_is(&a[0], "@enum") => self.define_enum(&a[1..], line),
            Expr::Node(h, a) if h == "macrocall" && macro_is(&a[0], "@generated") && a[1..].iter().any(|x| x.is_head("function") || x.is_head("=")) => {
                let def = a[1..].iter().find(|x| x.is_head("function") || x.is_head("=")).unwrap();
                crate::meta::define_generated(self, def, line)
            }
            // `@deprecate old new`: `old` calls `new` (Julia's warning is off by default)
            Expr::Node(h, a) if h == "macrocall" && macro_is(&a[0], "@deprecate") => {
                let xs: Vec<&Expr> = a[1..].iter().filter(|x| !matches!(x, Expr::Line(_))).collect();
                let (Some(old), Some(new)) = (xs.first(), xs.get(1)) else { return Err(TuarError::new("@deprecate needs an old and a new name", line)) };
                let (sig, body) = if old.is_head("call") || old.is_head("where") {
                    ((*old).clone(), (*new).clone())
                } else {
                    let splat = |n: &str| Expr::node("...", vec![Expr::sym(n)]);
                    let params = Expr::node("parameters", vec![splat("kwargs")]);
                    (Expr::node("call", vec![(*old).clone(), params.clone(), splat("args")]), Expr::node("call", vec![(*new).clone(), params, splat("args")]))
                };
                self.define_method(&sig, &body, line)
            }
            // `@static if cond ... end`: only the branch taken exists
            Expr::Node(h, a) if h == "macrocall" && macro_is(&a[0], "@static") => match a[1..].iter().find(|x| !matches!(x, Expr::Line(_))) {
                Some(s) => self.run_stmt(s, line),
                None => Ok(Value::Nothing),
            },
            // a block at top level is its statements (which may be definitions)
            Expr::Node(h, a) if h == "block" => {
                let mut last = Value::Nothing;
                let mut l = line;
                for x in a {
                    if let Expr::Line(n) = x {
                        l = *n;
                        continue;
                    }
                    last = self.run_stmt(x, l)?;
                }
                Ok(last)
            }
            Expr::Node(h, a) if (h == "if" || h == "elseif") && a[1..].iter().any(has_definition) => {
                let c = self.run_stmt(&a[0], line)?;
                match c {
                    Value::Bool(true) => self.run_stmt(&a[1], line),
                    Value::Bool(false) => match a.get(2) {
                        Some(e) => self.run_stmt(e, line),
                        None => Ok(Value::Nothing),
                    },
                    v => Err(self.ctrl_to_error(self.non_boolean(&v))),
                }
            }
            Expr::Node(h, a) if h == "macrocall" && macro_is(&a[0], "@kwdef") => match a[1..].iter().find(|x| x.is_head("struct")) {
                Some(def) => {
                    let (def, ctor) = kwdef(def).ok_or_else(|| TuarError::new("@kwdef: invalid struct definition", line))?;
                    self.run_stmt(&def, line)?;
                    self.define_method(&ctor.0, &ctor.1, line)?;
                    Ok(Value::Nothing)
                }
                None => Err(TuarError::new("@kwdef needs a struct definition", line)),
            },
            Expr::Node(h, a) if h == "const" => {
                if self.base_mode {
                    if let Expr::Node(_, b) = &a[0] {
                        if let Some(n) = b[0].as_sym() {
                            if self.global_value(n).is_some() {
                                return Ok(Value::Nothing);
                            }
                        }
                    }
                }
                let v = self.run_stmt(&a[0], line)?;
                if let Expr::Node(_, b) = &a[0] {
                    if let Some(n) = b[0].as_sym() {
                        let k = self.key_of(n);
                        let id = self.global_id(&k);
                        self.global_const[id as usize] = true;
                    }
                }
                Ok(v)
            }
            Expr::Node(h, a) if h == "module" => self.run_module(a, line),
            Expr::Node(h, a) if h == "using" || h == "import" => self.run_using(h, a, line),
            Expr::Node(h, a) if h == "export" => {
                self.run_export(a);
                Ok(Value::Nothing)
            }
            Expr::Node(h, _) if h == "public" => Ok(Value::Nothing),
            _ => {
                // `import X` inside a block (a `@testset`, a `let`) still loads `X` for the
                // block's code, which is lowered before it runs
                let mut imports = Vec::new();
                nested_imports(s, &mut imports);
                for imp in imports {
                    if let Expr::Node(h, a) = imp {
                        self.run_using(h, a, line)?;
                    }
                }
                let lam = {
                    let mut lw = Lowerer::new(self);
                    lw.lower_thunk(s, line)?
                };
                let lam = Rc::new(lam);
                let saved_top = std::mem::replace(&mut self.top_depth, self.depth + 1);
                let r = self.invoke(&lam, &mut Vec::new(), &[], &[], 0);
                self.top_depth = saved_top;
                match r {
                    Ok(v) => Ok(v),
                    Err(Ctrl::Err(e)) => Err(*e),
                    Err(Ctrl::Return(v)) => Ok(v),
                    Err(_) => Err(TuarError::new("break/continue outside of a loop", line)),
                }
            }
        }
    }

    /// `@enum Name a b=3 c` (or with a block): a struct with the constants.
    fn define_enum(&mut self, a: &[Expr], line: u32) -> Result<Value, TuarError> {
        let mut items: Vec<&Expr> = Vec::new();
        for x in a {
            match x {
                Expr::Line(_) => {}
                Expr::Node(h, b) if h == "block" => items.extend(b.iter().filter(|e| !matches!(e, Expr::Line(_)))),
                e => items.push(e),
            }
        }
        let bad = || TuarError::new("invalid @enum definition", line);
        let name = match items.first() {
            Some(Expr::Sym(s)) => s.clone(),
            Some(Expr::Node(h, b)) if h == "::" => b[0].as_sym().ok_or_else(bad)?.to_string(),
            _ => return Err(bad()),
        };
        let mut members: Vec<(String, i64)> = Vec::new();
        let mut next = 0;
        for x in &items[1..] {
            let (n, v) = match x {
                Expr::Sym(s) => (s.clone(), next),
                Expr::Node(h, b) if (h == "=" || h == "kw") && b.len() == 2 => {
                    let v = self.run_stmt(&b[1], line)?;
                    (b[0].as_sym().ok_or_else(bad)?.to_string(), v.as_i64().ok_or_else(bad)?)
                }
                _ => return Err(bad()),
            };
            next = v + 1;
            members.push((n, v));
        }
        let vals = members.iter().map(|m| m.1.to_string()).collect::<Vec<_>>().join(", ");
        let names = members.iter().map(|m| format!(":{}", m.0)).collect::<Vec<_>>().join(", ");
        let mut src = format!(
            "struct {name} <: Enum\n    _enum::Int\n    {name}(x::Int) = x in ({vals},) ? new(x) : throw(ArgumentError(\"invalid value for Enum {name}: $x\"))\nend\n\
             Base.show(io::IO, x::{name}) = print(io, ({names},)[findfirst(==(x._enum), [{vals}])])\n\
             Base.isless(a::{name}, b::{name}) = a._enum < b._enum\n\
             Base.instances(::Type{{{name}}}) = ({},)\n\
             Base.Symbol(x::{name}) = ({names},)[findfirst(==(x._enum), [{vals}])]\n",
            members.iter().map(|m| format!("{name}({})", m.1)).collect::<Vec<_>>().join(", ")
        );
        // (`Symbol(x)` is built in)
        src = src.lines().filter(|l| !l.starts_with("Base.Symbol")).map(|l| format!("{l}\n")).collect();
        for (n, v) in &members {
            src.push_str(&format!("const {n} = {name}({v})\n"));
        }
        let ast = tuar_syntax::parse_toplevel(&src).map_err(|e| TuarError::new(e.msg, line))?;
        self.run_toplevel(&ast)?;
        Ok(Value::Nothing)
    }

    pub(crate) fn define_method_pub(&mut self, sig: &Expr, body: &Expr, line: u32) -> Result<Value, TuarError> {
        self.define_method(sig, body, line)
    }

    /// The function bound to global `key` (displayed as `name`), creating it if needed.
    fn user_fid(&mut self, key: &str, name: &str, line: u32) -> Result<u32, TuarError> {
        match self.global_value(key).cloned() {
            Some(Value::Func(f)) => Ok(f),
            Some(Value::Type(t)) => match *t {
                Type::Struct(id) => Ok(self.types.structs[id as usize].ctor),
                Type::Abstract(id) => Ok(match self.types.abstracts[id as usize].ctor {
                    Some(f) => f,
                    None => {
                        let fid = self.fns.len() as u32;
                        self.fns.push(Function::new(Rc::from(name), self.base_mode));
                        self.types.abstracts[id as usize].ctor = Some(fid);
                        fid
                    }
                }),
                // `Array(x::MyType) = ...`: a function that `construct` asks for a struct
                Type::Array(None, _) => Ok(match self.fn_by_name.get("#toarray") {
                    Some(f) => *f,
                    None => {
                        let fid = self.fns.len() as u32;
                        self.fns.push(Function::new(Rc::from("#toarray"), false));
                        self.fn_by_name.insert(Rc::from("#toarray"), fid);
                        fid
                    }
                }),
                ref t if crate::builtins::to_methods(t).is_some() => {
                    let to = crate::builtins::to_methods(t).unwrap();
                    Ok(match self.fn_by_name.get(to) {
                        Some(f) => *f,
                        None => {
                            let fid = self.fns.len() as u32;
                            self.fns.push(Function::new(Rc::from(to), false));
                            self.fn_by_name.insert(Rc::from(to), fid);
                            fid
                        }
                    })
                }
                _ => Err(TuarError::new(format!("cannot add methods to type `{name}`"), line)),
            },
            Some(_) => Err(TuarError::new(format!("cannot define function `{name}`: it is already a variable"), line)),
            None => {
                let fid = self.fns.len() as u32;
                self.fns.push(Function::new(Rc::from(name), self.base_mode));
                self.set_global(key, Value::Func(fid));
                Ok(fid)
            }
        }
    }

    fn define_method(&mut self, sig_e: &Expr, body: &Expr, line: u32) -> Result<Value, TuarError> {
        let mut sig = crate::lower::parse_signature(sig_e, line)?;
        // `hash(x::T, h::UInt)`: Tuar's hashes are Int64; Dict and Set do not call it
        if sig.name == "hash" && !self.base_mode {
            for p in sig.params.iter_mut() {
                if p.ty.as_ref().and_then(|t| t.as_sym()) == Some("UInt") {
                    p.ty = Some(Expr::sym("Int"));
                }
            }
            crate::warn::warn(self, line, "`hash` methods are not used by `Dict` and `Set` yet: they compare structs field by field.".into());
        }
        // `P{T}(x) where T = ...`: a method of P's hidden `#curly#` function, with the parameters'
        // types as its first arguments
        if !sig.curly.is_empty() {
            if let Some(Value::Type(t)) = self.global_value_in(&sig.name).cloned() {
                if let Type::Struct(id) = *t {
                    let name = format!("#curly#{id}");
                    let mut params: Vec<crate::lower::ParamSpec> = sig
                        .curly
                        .iter()
                        .map(|e| crate::lower::ParamSpec { name: None, ty: Some(Expr::node("curly", vec![Expr::sym("Type"), e.clone()])), default: None, vararg: false, pattern: None })
                        .collect();
                    params.append(&mut sig.params);
                    sig.params = params;
                    sig.name = name;
                    sig.qual = Some(Expr::sym("Base"));
                }
            }
        }
        // `Base.f(...)` extends the standard library's `f`; `M.f(...)` module M's; plain `f(...)`
        // the current module's own `f` (or one it imported)
        let key = match &sig.qual {
            Some(q) => match self.module_of_expr(q) {
                Some(m) if !q.as_sym().is_some_and(|s| crate::lower::is_known_module(s)) => self.member_key(m, &sig.name),
                _ => sig.name.clone(),
            },
            None if !self.base_mode && self.cur_module == crate::modules::MAIN && self.is_tuar_stdlib_name(&sig.name) && !self.modules[0].shadows.contains(sig.name.as_str()) => {
                // a standard-library function: a method for a type of the program's own extends
                // it, anything else is the program's own function of that name
                let mut owns = false;
                for p in &sig.params {
                    if let Some(t) = &p.ty {
                        if let Ok(t) = self.resolve_type(t, &[], line) {
                            owns |= self.involves_user_type(&t);
                        }
                    }
                }
                if owns || self.modules[0].imports.contains_key(sig.name.as_str()) { self.def_key(&sig.name) } else { self.def_var_key(&sig.name) }
            }
            None => self.def_key(&sig.name),
        };
        // A standard-library function that is not loaded yet: a method for one of the user's own
        // types extends it (load it first); otherwise the user's definition owns the name.
        if !self.base_mode && key == sig.name && self.lazy.contains_key(sig.name.as_str()) {
            let mut owns = false;
            for p in &sig.params {
                if let Some(t) = &p.ty {
                    if let Ok(t) = self.resolve_type(t, &[], line) {
                        owns |= self.involves_user_type(&t);
                    }
                }
            }
            if owns {
                self.load_stdlib_name(&sig.name)?;
            } else {
                self.lazy.remove(sig.name.as_str());
            }
        }
        let fid = self.user_fid(&key, &sig.name, line)?;
        let mut where_vars = Vec::new();
        for (v, bound) in &sig.where_vars {
            let b = match bound {
                Some(b) => Some(self.resolve_type(b, &where_vars, line)?),
                None => None,
            };
            where_vars.push((v.clone(), b));
        }
        // A parameter typed `Union{A, B, ...}` gives one method per member (Tuar has no union
        // type; per-member methods dispatch the same way, `Union{A, B}` being more specific
        // than any common supertype of A and B).
        let mut options: Vec<Vec<Type>> = Vec::new();
        for p in &sig.params {
            options.push(match &p.ty {
                Some(Expr::Node(h, a)) if h == "curly" && a[0].as_sym() == Some("Union") && a.len() > 1 => {
                    let mut ts = Vec::new();
                    for m in &a[1..] {
                        let t = self.resolve_type(m, &where_vars, line)?;
                        if !ts.contains(&t) {
                            ts.push(t);
                        }
                    }
                    ts
                }
                // also through an alias (`const Num = Union{A, B}`) or a bound (`T <: Union{A, B}`)
                Some(t) => match self.resolve_type(t, &where_vars, line)? {
                    Type::Union(ts) if !ts.is_empty() => ts,
                    t => vec![t],
                },
                None => vec![Type::Any],
            });
        }
        let mut combos: Vec<Vec<Type>> = vec![Vec::new()];
        for opts in &options {
            combos = combos.iter().flat_map(|c| opts.iter().map(move |t| [c.clone(), vec![t.clone()]].concat())).collect();
        }
        let types = combos[0].clone();
        // closed dispatch: extending a standard-library function needs one of your own types
        if self.fns[fid as usize].base && !self.base_mode {
            let owns = combos.iter().all(|ts| ts.iter().any(|t| self.involves_user_type(t)));
            if !owns {
                let tys = types.iter().map(|t| format!("::{}", self.types.type_name(t))).collect::<Vec<_>>().join(", ");
                return Err(TuarError::new(
                    format!(
                        "Tuar has closed dispatch: `{}` belongs to the standard library, so methods can only be added for your own types (tried `{}({tys})`). Define a new function name instead.",
                        sig.name, sig.name
                    ),
                    line,
                ));
            }
        }
        // optional positional arguments → one method per arity
        let nreq = sig.params.iter().take_while(|p| p.default.is_none()).count();
        let total = sig.params.len();
        for k in nreq..=total {
            let (params, body_e): (Vec<crate::lower::ParamSpec>, Expr) = if k == total {
                let mut params = clone_params(&sig.params);
                let prelude = crate::lower::static_params(&mut params, &sig.where_vars, &sig.kwtypes, body);
                (params, crate::lower::with_prelude(prelude, body))
            } else {
                // f(a, b=2) with 1 arg → f(a, 2); a default may use a `where` parameter
                // bound by the arguments given (`f(x::T, e=T(1)) where {T}`)
                let mut params = clone_params(&sig.params[..k]);
                let mut call = vec![Expr::Sym(sig.name.clone())];
                let probe = Expr::node("block", sig.params[k..].iter().map(|p| p.default.clone().unwrap()).collect());
                let prelude = crate::lower::static_params(&mut params, &sig.where_vars, &sig.kwtypes, &probe);
                for p in &params {
                    call.push(Expr::Sym(p.name.clone().unwrap_or_default()));
                }
                for p in &sig.params[k..] {
                    call.push(p.default.clone().unwrap());
                }
                if !sig.kwparams.is_empty() {
                    let kws = sig
                        .kwparams
                        .iter()
                        .map(|(n, _)| match n.strip_suffix("...") {
                            Some(r) => Expr::node("...", vec![Expr::Sym(r.to_string())]),
                            None => Expr::node("kw", vec![Expr::Sym(n.to_string()), Expr::Sym(n.to_string())]),
                        })
                        .collect();
                    call.insert(1, Expr::node("parameters", kws));
                }
                (params, crate::lower::with_prelude(prelude, &Expr::node("call", call)))
            };
            for types in &combos {
                let (lam, _caps) = {
                    let mut lw = Lowerer::new(self);
                    lw.lower_lambda_ret(&sig.name, &params, &sig.kwparams, &body_e, if k == total { sig.ret.as_ref() } else { None }, line)?
                };
                let m = Method::new(types[..k].to_vec(), params.last().is_some_and(|p| p.vararg), Rc::new(lam));
                let f = &mut self.fns[fid as usize];
                if let Some(existing) = f.methods.iter_mut().find(|x| x.sig == m.sig && x.vararg == m.vararg) {
                    *existing = m;
                } else {
                    f.methods.push(m);
                }
            }
        }
        self.epoch += 1;
        Ok(Value::Func(fid))
    }

    fn involves_user_type(&self, t: &Type) -> bool {
        match t {
            Type::Struct(_) | Type::StructP(..) | Type::Abstract(_) => true,
            Type::Array(Some(e), _) | Type::TypeOf(e) | Type::TypeSub(e) => self.involves_user_type(e),
            Type::Param(_, ps) => ps.iter().flatten().any(|t| self.involves_user_type(t)),
            Type::Tuple(Some(ts)) => ts.iter().any(|t| self.involves_user_type(t)),
            _ => false,
        }
    }

    fn define_struct(&mut self, a: &[Expr], line: u32) -> Result<Value, TuarError> {
        let mutable = matches!(a[0], Expr::Bool(true));
        let mut name_e = &a[1];
        let mut supertype = None;
        let mut builtin_super = None;
        if name_e.is_head("<:") {
            // (the parameters may appear in the supertype)
            let mut vars: Vec<(String, Option<Type>)> = Vec::new();
            if name_e.args()[0].is_head("curly") {
                for p in &name_e.args()[0].args()[1..] {
                    let p = if p.is_head("<:") { &p.args()[0] } else { p };
                    vars.extend(p.as_sym().map(|s| (s.to_string(), None)));
                }
            }
            let sup = self.resolve_type(&name_e.args()[1], &vars, line)?;
            match sup {
                Type::Abstract(id) => supertype = Some(id),
                Type::Any => {}
                t if is_builtin_abstract(&t) => builtin_super = Some(t),
                _ => return Err(TuarError::new("a struct's supertype must be an abstract type", line)),
            }
            name_e = &name_e.args()[0];
        }
        let mut params: Vec<(String, Option<Type>)> = Vec::new();
        if name_e.is_head("curly") {
            for p in &name_e.args()[1..] {
                match p {
                    Expr::Sym(s) => params.push((s.clone(), None)),
                    Expr::Node(h, b) if h == "<:" => params.push((b[0].as_sym().unwrap_or("?").to_string(), None)),
                    _ => {}
                }
            }
            name_e = &name_e.args()[0];
        }
        let name = name_e.as_sym().ok_or_else(|| TuarError::new("invalid struct name", line))?.to_string();
        let key = self.def_var_key(&name);
        let mut fields = Vec::new();
        let mut ftypes = Vec::new();
        let mut annotations: Vec<Option<Expr>> = Vec::new();
        let mut inner: Vec<Expr> = Vec::new();
        for f in a[2].args() {
            // `const x::T` in a mutable struct, a documented field
            let f = match f {
                Expr::Node(h, b) if h == "const" => &b[0],
                Expr::Node(h, b) if h == "macrocall" && b[0].as_sym() == Some("Core.@doc") && b.len() > 2 && (b[2].is_head("::") || b[2].as_sym().is_some()) => &b[2],
                f => f,
            };
            match f {
                Expr::Line(_) => {}
                Expr::Sym(s) => {
                    fields.push(Rc::from(s.as_str()));
                    ftypes.push(Type::Any);
                    annotations.push(None);
                }
                Expr::Node(h, b) if h == "::" => {
                    fields.push(Rc::from(b[0].as_sym().unwrap_or("?")));
                    annotations.push(Some(b[1].clone()));
                    ftypes.push(self.resolve_type(&b[1], &params, line)?);
                }
                Expr::Str(_) => {}
                Expr::Node(h, b) if (h == "function" || h == "=") && b.len() == 2 && is_method_def(&b[0]) => inner.push(f.clone()),
                Expr::Node(h, b) if h == "macrocall" && b[0].as_sym() == Some("Core.@doc") && b.len() > 2 => match &b[2] {
                    e @ Expr::Node(h, c) if (h == "function" || h == "=") && c.len() == 2 && is_method_def(&c[0]) => inner.push(e.clone()),
                    _ => {}
                },
                _ => return Err(TuarError::new("unsupported statement in a struct definition", line)),
            }
        }
        // identical redefinition (e.g. re-running a file in the REPL) is a no-op
        if let Some(Value::Type(t)) = self.global_value(&key).cloned() {
            if let Type::Struct(id) = *t {
                let d = &self.types.structs[id as usize];
                if d.fields == fields && d.types == ftypes && d.mutable == mutable {
                    return Ok(Value::Nothing);
                }
                return Err(TuarError::new(format!("invalid redefinition of struct `{name}`"), line));
            }
        }
        let sid = self.types.structs.len() as u32;
        set_supertype(true, sid, supertype);
        if name.starts_with("_Ragged") {
            crate::tier::set_ragged(&name, sid);
        }
        if name.starts_with("_Tuples") {
            crate::tier::set_tuples(&name, sid);
        }
        if let Some(t) = builtin_super {
            if let (Type::Array(..), Some(p)) = (&t, a[1].args().get(1).filter(|s| s.is_head("curly")).and_then(|s| s.args().get(1)).and_then(Expr::as_sym)) {
                if let Some(k) = params.iter().position(|(q, _)| q == p) {
                    self.types.super_elt.insert(sid, k);
                }
            }
            self.types.builtin_super.insert((true, sid), t);
        }
        let ctor = self.fns.len() as u32;
        self.fns.push(Function::new(Rc::from(name.as_str()), self.base_mode));
        // where each type parameter shows in the fields
        let mut convs = Vec::new();
        for (k, (p, _)) in params.iter().enumerate() {
            let is_p = |e: &Expr| e.as_sym() == Some(p);
            for (i, t) in annotations.iter().enumerate() {
                let how = match t {
                    Some(e) if is_p(e) => Some(ParamOf::Type),
                    Some(Expr::Node(h, b)) if h == "curly" && b.len() > 1 => match b[0].as_sym() {
                        Some("Vector" | "Matrix" | "Array" | "AbstractVector" | "AbstractMatrix" | "AbstractArray" | "Set") if is_p(&b[1]) => Some(ParamOf::Elt),
                        Some("Dict" | "AbstractDict") if is_p(&b[1]) => Some(ParamOf::Key),
                        Some("Dict" | "AbstractDict") if b.len() > 2 && is_p(&b[2]) => Some(ParamOf::Val),
                        Some("Union" | "Tuple" | "NamedTuple" | "Pair" | "Ref" | "Ptr" | "Dict" | "AbstractDict") => None,
                        Some(_) => b[1..].iter().position(is_p).map(ParamOf::Nth),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(how) = how {
                    convs.push((k, i, how));
                }
            }
        }
        set_struct_params(sid, (0..params.len()).map(|k| convs.iter().filter(|c| c.0 == k).min_by_key(|c| matches!(c.2, ParamOf::Nth(_))).map(|c| (c.1, c.2))).collect());
        set_struct_conversions(sid, convs);
        let n = fields.len();
        let lam = Lambda {
            name: Rc::from(name.as_str()),
            nparams: n,
            vararg: false,
            capture_slots: vec![],
            kwparams: vec![],
            kwrest: None,
            nslots: n,
            body: Node::NewStruct(sid, n),
            inout: false,
            inout_own: 0,
            inout_deps: Vec::new(),
            inout_rebound: 0,
            slot_names: fields.clone(),
            line,
            file: self.file_sym(),
            self_ref: false,
            field_suspects: Vec::new(),
            with: None,
            tier: Default::default(),
        };
        // With inner constructors there is no default constructor: `new(...)` in their bodies
        // calls a hidden field-wise constructor instead.
        let new_name = format!("#new#{key}");
        // (`P{T}(...)` calls it too, so that `P(x) = P{T}(x)` does not come back to itself.)
        let lam = Rc::new(lam);
        let newf = self.fns.len() as u32;
        let mut f = Function::new(Rc::from(name.as_str()), self.base_mode);
        f.methods.push(Method::new(vec![Type::Any; n], false, lam.clone()));
        self.fns.push(f);
        if inner.is_empty() {
            self.fns[ctor as usize].methods.push(Method::new(vec![Type::Any; n], false, lam));
        } else {
            self.set_global(&new_name, Value::Func(newf));
        }
        // compiled code holds immutable structs of Float64 / Int64 / Bool fields unboxed
        let layout: Option<Vec<crate::tier::Kind>> = if mutable {
            None
        } else {
            ftypes
                .iter()
                .map(|t| match t {
                    Type::Float64 => Some(crate::tier::Kind::Float),
                    Type::Int64 => Some(crate::tier::Kind::Int),
                    Type::Bool => Some(crate::tier::Kind::Bool),
                    _ => None,
                })
                .collect()
        };
        let ad_layout: Option<Vec<crate::tier::Kind>> = if mutable || layout.is_some() {
            None
        } else {
            // a field declared with a parameter `T<:Real` (`μ::T`, `Σ::Matrix{T}`) holds floats in
            // the structs that derivative code builds; other values are refused there
            let head = if a[1].is_head("<:") { &a[1].args()[0] } else { &a[1] };
            let real = |s: &str| {
                head.is_head("curly")
                    && head.args()[1..].iter().any(|p| {
                        p.is_head("<:") && p.args()[0].as_sym() == Some(s) && matches!(p.args()[1].as_sym(), Some("Real" | "Number" | "AbstractFloat"))
                    })
            };
            let is_param = |e: &Expr| e.as_sym().is_some_and(real);
            let of_param = |e: &Expr| match e {
                e if is_param(e) => Some(crate::tier::Kind::Float),
                Expr::Node(h, b) if h == "curly" && b.len() == 2 && is_param(&b[1]) => match b[0].as_sym() {
                    Some("Vector" | "AbstractVector") => Some(crate::tier::Kind::VecF),
                    Some("Matrix" | "AbstractMatrix") => Some(crate::tier::Kind::MatF),
                    _ => None,
                },
                _ => None,
            };
            ftypes
                .iter()
                .zip(&annotations)
                .map(|(t, a)| match t {
                    _ if a.as_ref().and_then(of_param).is_some() => a.as_ref().and_then(of_param),
                    Type::Struct(d) if !self.types.structs[*d as usize].mutable => Some(crate::tier::Kind::Struct(*d)),
                    Type::Float64 => Some(crate::tier::Kind::Float),
                    Type::Int64 => Some(crate::tier::Kind::Int),
                    Type::Bool => Some(crate::tier::Kind::Bool),
                    Type::Array(Some(e), Some(1)) if **e == Type::Float64 => Some(crate::tier::Kind::VecF),
                    Type::Array(Some(e), Some(1)) if **e == Type::Int64 => Some(crate::tier::Kind::VecI),
                    Type::Array(Some(e), Some(1)) if **e == Type::Bool => Some(crate::tier::Kind::VecB),
                    Type::Array(Some(e), Some(2)) if **e == Type::Float64 => Some(crate::tier::Kind::MatF),
                    Type::Array(Some(e), Some(2)) if **e == Type::Int64 => Some(crate::tier::Kind::MatI),
                    Type::Array(Some(e), Some(3)) if **e == Type::Float64 => Some(crate::tier::Kind::Arr3F),
                    Type::Array(Some(e), Some(3)) if **e == Type::Int64 => Some(crate::tier::Kind::Arr3I),
                    _ => None,
                })
                .collect()
        };
        crate::tier::set_struct_layout(sid, layout);
        crate::tier::set_struct_ad_layout(sid, ad_layout);
        self.types.structs.push(StructDef { name: Rc::from(name.as_str()), fields, types: ftypes, mutable, supertype, ctor, newf });
        self.set_global(&key, Value::Type(Rc::new(Type::Struct(sid))));
        self.epoch += 1;
        for f in &inner {
            let f = rename_new(f, &new_name, sid);
            let (sig, body) = (&f.args()[0], &f.args()[1]);
            self.define_method(sig, body, line)?;
        }
        Ok(Value::Nothing)
    }

    fn define_abstract(&mut self, e: &Expr, line: u32) -> Result<Value, TuarError> {
        let (name_e, sup) = if e.is_head("<:") { (&e.args()[0], Some(&e.args()[1])) } else { (e, None) };
        let name_e = if name_e.is_head("curly") { &name_e.args()[0] } else { name_e };
        let name = name_e.as_sym().ok_or_else(|| TuarError::new("invalid abstract type name", line))?.to_string();
        let key = self.def_var_key(&name);
        // (the parameters may appear in the supertype: `abstract type A{T} <: AbstractVector{T}`)
        let mut vars: Vec<(String, Option<Type>)> = Vec::new();
        if e.is_head("<:") && e.args()[0].is_head("curly") {
            for p in &e.args()[0].args()[1..] {
                let p = if p.is_head("<:") { &p.args()[0] } else { p };
                vars.extend(p.as_sym().map(|s| (s.to_string(), None)));
            }
        }
        let mut builtin_super = None;
        let supertype = match sup {
            Some(s) => match self.resolve_type(s, &vars, line)? {
                Type::Abstract(id) => Some(id),
                t if is_builtin_abstract(&t) => {
                    builtin_super = Some(t);
                    None
                }
                _ => None,
            },
            None => None,
        };
        if let Some(Value::Type(_)) = self.global_value(&key) {
            return Ok(Value::Nothing);
        }
        let id = self.types.abstracts.len() as u32;
        set_supertype(false, id, supertype);
        if let Some(t) = builtin_super {
            self.types.builtin_super.insert((false, id), t);
        }
        self.types.abstracts.push(AbstractDef { name: Rc::from(name.as_str()), supertype, ctor: None });
        self.set_global(&key, Value::Type(Rc::new(Type::Abstract(id))));
        Ok(Value::Nothing)
    }

    /// Resolve a type expression. `vars` are `where` type variables (with optional upper bound).
    pub fn resolve_type(&mut self, e: &Expr, vars: &[(String, Option<Type>)], line: u32) -> Result<Type, TuarError> {
        self.resolve_type_inner(e, vars, line, false).map(|t| t.unwrap_or(Type::Any))
    }

    /// Returns `None` for an unconstrained type variable (meaningful in eltype position).
    /// The parameter of `Val{x}` (`None`: a type variable).
    fn val_param(&mut self, e: &Expr, vars: &[(String, Option<Type>)], line: u32) -> Result<Option<ValP>, TuarError> {
        Ok(Some(match e {
            Expr::Int(i) => ValP::Int(*i),
            Expr::Float(x) => ValP::Float(x.to_bits()),
            Expr::Bool(b) => ValP::Bool(*b),
            Expr::Char(c) => ValP::Char(*c),
            Expr::Nothing => ValP::Nothing,
            Expr::Sym(s) if s == "nothing" => ValP::Nothing,
            Expr::Sym(s) if vars.iter().any(|(v, _)| v == s) => return Ok(None),
            Expr::Node(h, a) if (h == "inert" || h == "quote") && a.len() == 1 && a[0].as_sym().is_some() => ValP::Sym(Rc::from(a[0].as_sym().unwrap())),
            Expr::Node(h, a) if h == "tuple" => {
                let mut ps = Vec::with_capacity(a.len());
                for x in a {
                    match self.val_param(x, vars, line)? {
                        Some(p) => ps.push(p),
                        None => return Ok(None),
                    }
                }
                ValP::Tuple(ps)
            }
            _ => match self.resolve_type_inner(e, vars, line, false)? {
                Some(t) => ValP::Type(Box::new(t)),
                None => return Ok(None),
            },
        }))
    }

    fn resolve_type_inner(&mut self, e: &Expr, vars: &[(String, Option<Type>)], line: u32, param: bool) -> Result<Option<Type>, TuarError> {
        match e {
            Expr::Sym(s) => {
                if let Some((_, b)) = vars.iter().find(|(v, _)| v == s) {
                    return Ok(if param { None } else { Some(b.clone().unwrap_or(Type::Any)) });
                }
                let t = match s.as_str() {
                    "Any" => Type::Any,
                    "Nothing" => Type::Nothing,
                    "Missing" => Type::Missing,
                    "Pair" => Type::Param(Gen::Pair, vec![]),
                    "Dict" | "AbstractDict" => Type::Param(Gen::Dict, vec![]),
                    "Set" | "AbstractSet" => Type::Param(Gen::Set, vec![]),
                    "Ref" | "RefValue" => Type::Param(Gen::Ref, vec![]),
                    // Tuar has no packed bit arrays: `falses`/`trues` make Bool arrays
                    "BitVector" => Type::Array(Some(Box::new(Type::Bool)), Some(1)),
                    "BitMatrix" => Type::Array(Some(Box::new(Type::Bool)), Some(2)),
                    "BitArray" => Type::Array(Some(Box::new(Type::Bool)), None),
                    "Bool" => Type::Bool,
                    "Int" | "Int64" => Type::Int64,
                    "Float64" => Type::Float64,
                    "Char" => Type::Char,
                    "String" => Type::String,
                    "Symbol" => Type::Symbol,
                    "Number" => Type::Number,
                    "Real" => Type::Real,
                    "Integer" => Type::Integer,
                    "Signed" => Type::Signed,
                    "Unsigned" => Type::Unsigned,
                    "BigInt" => Type::BigInt,
                    "BigFloat" => Type::BigFloat,
                    "UInt" | "UInt8" | "UInt16" | "UInt32" | "UInt64" | "UInt128" | "Int8" | "Int16" | "Int32" | "Int128" => Type::Fix(IW::of_name(s).unwrap()),
                    "AbstractFloat" => Type::AbstractFloat,
                    "AbstractString" => Type::AbstractString,
                    "AbstractArray" => Type::Array(None, None),
                    "AbstractVecOrMat" | "VecOrMat" | "DenseVecOrMat" => self.types.union(vec![Type::Array(None, Some(1)), Type::Array(None, Some(2))]),
                    "AbstractVector" | "Vector" | "DenseVector" => Type::Array(None, Some(1)),
                    "AbstractMatrix" | "Matrix" | "DenseMatrix" => Type::Array(None, Some(2)),
                    "Array" | "DenseArray" => Type::Array(None, None),
                    "Tuple" => Type::Tuple(None),
                    "NamedTuple" => Type::NamedTuple,
                    "NTuple" | "Dims" => Type::Tuple(None),
                    "Module" => Type::Symbol,
                    "BitInteger" => Type::Integer,
                    "Function" => Type::Function,
                    "AbstractRange" | "UnitRange" | "StepRange" | "StepRangeLen" | "OrdinalRange" => Type::Range,
                    "DataType" | "Type" => Type::DataType,
                    "Float32" | "Float16" => {
                        return Err(TuarError::new(format!("`{s}` is not part of Tuar's numeric tower (Bool, Int8 ... Int128, UInt8 ... UInt128, BigInt, Float64, BigFloat)"), line))
                    }
                    _ => {
                        let k = self.key_of(s);
                        if k == *s || self.global_value(&k).is_none() {
                            self.load_stdlib_name(s)?;
                        }
                        match self.global_value_in(s) {
                            Some(Value::Type(t)) => {
                                // `::Colon`: dispatch on a function's type, as `::typeof(f)`
                                if matches!(**t, Type::FnOf(_)) {
                                    PARAM_DISPATCH.store(true, std::sync::atomic::Ordering::Relaxed);
                                }
                                (**t).clone()
                            }
                            _ => return Err(TuarError::new(format!("UndefVarError: type `{s}` not defined"), line)),
                        }
                    }
                };
                Ok(Some(t))
            }
            Expr::Node(h, a) if h == "curly" => {
                // `Base.RefValue{Int}`: a standard-library type by its qualified name
                let base = match &a[0] {
                    Expr::Node(d, q) if d == "." && q.len() == 2 && q[0].as_sym().is_some_and(crate::lower::is_known_module) && q[1].is_head("inert") => {
                        let t = q[1].args()[0].as_sym().unwrap_or("");
                        crate::lower::qualified_name(q[0].as_sym().unwrap_or(""), t).unwrap_or(t)
                    }
                    e => e.as_sym().unwrap_or(""),
                };
                if base.is_empty() {
                    return Err(TuarError::new(format!("unsupported type expression `{}`", tuar_syntax::sexpr::sexpr(e)), line));
                }
                if base == "Val" && a.len() == 2 && self.global_value_in("Val").is_some_and(|v| matches!(v, Value::Type(t) if **t == Type::Val(None))) {
                    return Ok(Some(Type::Val(self.val_param(&a[1], vars, line)?)));
                }
                // `SVector{3}`, `SVector{N, T}`, `SMatrix{2, 2, Float64, 4}`
                if let Some(Value::Type(t)) = self.global_value_in(base) {
                    if let Type::SArr(Some(nd), None, None) = **t {
                        let nd = nd as usize;
                        let ints: Option<Vec<usize>> = a[1..].iter().take(nd).map(|p| if let Expr::Int(n) = p { usize::try_from(*n).ok() } else { None }).collect();
                        let dims = ints.filter(|d| d.len() == nd);
                        let elt = match a.get(nd + 1) {
                            Some(p) => self.resolve_type_inner(p, vars, line, true)?.map(Box::new),
                            None => None,
                        };
                        return Ok(Some(Type::SArr(Some(nd as u8), dims, elt)));
                    }
                }
                // `Tuple{Int, Vararg{Int}}`: Tuar's tuple types have a fixed length (taking it as any
                // tuple would make `f(::Tuple{Int, Vararg{Int}})` replace `f(::Tuple)`)
                let is_vararg = |p: &Expr| p.as_sym() == Some("Vararg") || (p.is_head("curly") && p.args()[0].as_sym() == Some("Vararg"));
                // ... but `Tuple{Vararg{T}}` alone is any tuple, and `Tuple{Vararg{T, N}}` is `NTuple{N, T}`
                if base == "Tuple" && a.len() == 2 && is_vararg(&a[1]) {
                    let v = a[1].args();
                    return Ok(Some(match (v.get(1), v.get(2)) {
                        (Some(t), Some(Expr::Int(n))) => match self.resolve_type_inner(t, vars, line, true)? {
                            Some(t) => Type::Tuple(Some(vec![t; uz((*n).max(0))])),
                            None => Type::Tuple(None),
                        },
                        _ => Type::Tuple(None),
                    }));
                }
                if base == "Tuple" && a[1..].iter().any(is_vararg) {
                    return Err(TuarError::new("`Vararg` in tuple types is not supported yet", line));
                }
                // `Dims{N}` = `NTuple{N, Int}`
                if base == "Dims" && a.len() == 2 {
                    return Ok(Some(Type::Tuple(match a[1] {
                        Expr::Int(n) => Some(vec![Type::Int64; uz(n.max(0))]),
                        _ => None,
                    })));
                }
                let ps: Vec<Option<Type>> = a[1..]
                    .iter()
                    .map(|p| match p {
                        Expr::Int(_) => Ok(None),
                        // `Vector{<:Real}`: an element type bounded above (`Type{<:Real}` in the slot)
                        Expr::Node(h, b) if h == "<:" => match b.first() {
                            Some(b) if matches!(base, "Vector" | "AbstractVector" | "Matrix" | "AbstractMatrix" | "Array" | "AbstractArray" | "Pair") => {
                                Ok(self.resolve_type_inner(b, vars, line, false)?.filter(|u| *u != Type::Any).map(|u| Type::TypeSub(Box::new(u))))
                            }
                            _ => Ok(None),
                        },
                        // `Vector{T}` with `T <: Real`
                        Expr::Sym(s) if matches!(base, "Vector" | "AbstractVector" | "Matrix" | "AbstractMatrix" | "Array" | "AbstractArray" | "Pair") && vars.iter().any(|(v, _)| v == s) => {
                            let bound = vars.iter().find(|(v, _)| v == s).and_then(|(_, b)| b.clone());
                            Ok(bound.filter(|u| *u != Type::Any).map(|u| Type::TypeSub(Box::new(u))))
                        }
                        _ => self.resolve_type_inner(p, vars, line, true),
                    })
                    .collect::<Result<_, _>>()?;
                let int_param = |i: usize| -> Option<u8> {
                    match a.get(i) {
                        Some(Expr::Int(n)) => Some(*n as u8),
                        _ => None,
                    }
                };
                let elt = |i: usize| ps.get(i).cloned().flatten().map(Box::new);
                Ok(Some(match base {
                    "Vector" | "AbstractVector" => Type::Array(elt(0), Some(1)),
                    "Matrix" | "AbstractMatrix" => Type::Array(elt(0), Some(2)),
                    "Array" | "AbstractArray" => Type::Array(elt(0), int_param(2)),
                    "AbstractVecOrMat" | "VecOrMat" | "DenseVecOrMat" => {
                        let (v, m) = (Type::Array(elt(0), Some(1)), Type::Array(elt(0), Some(2)));
                        self.types.union(vec![v, m])
                    }
                    "NTuple" => Type::Tuple(match (int_param(1), ps.get(1).cloned().flatten()) {
                        (Some(n), Some(t)) => Some(vec![t; n as usize]),
                        _ => None,
                    }),
                    "Tuple" => Type::Tuple(if ps.iter().all(|p| p.is_some()) { Some(ps.into_iter().flatten().collect()) } else { None }),
                    "UnitRange" | "AbstractRange" | "StepRange" => Type::Range,
                    "Type" => match (&a[1], ps.first().cloned().flatten()) {
                        (Expr::Node(h, b), _) if h == "<:" && b.len() == 1 => match self.resolve_type_inner(&b[0], vars, line, false)? {
                            Some(Type::Any) | None => Type::DataType,
                            Some(t) => Type::TypeSub(Box::new(t)),
                        },
                        (_, Some(t)) => Type::TypeOf(Box::new(t)),
                        // a type variable, with its bound
                        (e, None) => match vars.iter().find(|(v, _)| e.as_sym() == Some(v)) {
                            Some((_, Some(b))) if *b != Type::Any => Type::TypeSub(Box::new(b.clone())),
                            _ => Type::DataType,
                        },
                    },
                    "Pair" => Type::Param(Gen::Pair, ps),
                    "Dict" | "AbstractDict" => Type::Param(Gen::Dict, ps),
                    "Set" | "AbstractSet" => Type::Param(Gen::Set, ps),
                    "Ref" | "RefValue" => Type::Param(Gen::Ref, ps),
                    "Ptr" => Type::Param(Gen::Ptr, ps),
                    "BitArray" => Type::Array(Some(Box::new(Type::Bool)), int_param(1)),
                    "Union" => {
                        let mut ts = Vec::with_capacity(a.len() - 1);
                        for m in &a[1..] {
                            ts.push(self.resolve_type_inner(m, vars, line, false)?.unwrap_or(Type::Any));
                        }
                        self.types.union(ts)
                    }
                    _ => {
                        let k = self.key_of(base);
                        if k == base || self.global_value(&k).is_none() {
                            self.load_stdlib_name(base)?;
                        }
                        match self.global_value_in(base).cloned() {
                            Some(Value::Type(t)) => match *t {
                                Type::Struct(id) if struct_params(id).is_some() => {
                                    // `S{<:B}`: a parameter bounded above (`Type{<:B}` in the slot)
                                    let mut ps = ps;
                                    for (i, e) in a[1..].iter().enumerate() {
                                        if let Expr::Node(h, b) = e {
                                            if h == "<:" && b.len() == 1 {
                                                if let Some(u) = self.resolve_type_inner(&b[0], vars, line, false)?.filter(|u| *u != Type::Any) {
                                                    ps[i] = Some(Type::TypeSub(Box::new(u)));
                                                }
                                            }
                                        }
                                    }
                                    if ps.iter().any(|p| p.is_some()) {
                                        PARAM_DISPATCH.store(true, std::sync::atomic::Ordering::Relaxed);
                                        Type::StructP(id, ps)
                                    } else {
                                        (*t).clone()
                                    }
                                }
                                _ => (*t).clone(),
                            },
                            _ => return Err(TuarError::new(format!("UndefVarError: type `{base}` not defined"), line)),
                        }
                    }
                }))
            }
            // `typeof(f)` of a function
            Expr::Node(h, a) if h == "call" && a.len() == 2 && a[0].as_sym() == Some("typeof") => {
                let f = match &a[1] {
                    Expr::Sym(s) => {
                        if self.global_value_in(s).is_none() {
                            self.load_stdlib_name(s)?;
                        }
                        self.global_value_in(s).cloned()
                    }
                    Expr::Node(h, p) if h == "." => match p.get(1) {
                        Some(Expr::Node(q, n)) if q == "inert" => {
                            let name = n[0].as_sym().unwrap_or("").to_string();
                            let known = p[0].as_sym().is_some_and(|s| crate::lower::is_known_module(s));
                            let key = match self.module_of_expr(&p[0]) {
                                Some(m) if !known => self.member_key(m, &name),
                                _ => name,
                            };
                            self.global_value(&key).cloned()
                        }
                        _ => None,
                    },
                    _ => None,
                };
                match f {
                    Some(Value::Func(f)) => {
                        PARAM_DISPATCH.store(true, std::sync::atomic::Ordering::Relaxed);
                        Ok(Some(Type::FnOf(f)))
                    }
                    Some(Value::Type(t)) => Ok(Some(Type::TypeOf(Box::new((*t).clone())))),
                    Some(v) => Ok(Some(type_of_simple(&v))),
                    None => Err(TuarError::new("invalid type expression: `typeof` of something not defined", line)),
                }
            }
            // `MIME"text/plain"`
            Expr::Node(h, a) if h == "macrocall" && a[0].as_sym() == Some("@MIME_str") => {
                let t = a.iter().find_map(|x| if let Expr::Str(s) = x { Some(mime_type(s)) } else { None }).unwrap_or("_MIMEOther");
                self.resolve_type_inner(&Expr::sym(t), &[], line, false)
            }
            Expr::Node(h, a) if h == "." => {
                // Base.Float64 etc.; `M.T` is module M's T
                match a.get(1) {
                    Some(Expr::Node(ih, n)) if ih == "inert" => {
                        let alias = || a[0].as_sym().and_then(|s| self.module_aliases.get(s).copied());
                        if let (Some(m), Some(tn)) = (self.module_of_expr(&a[0]).or_else(alias), n[0].as_sym()) {
                            if !a[0].as_sym().is_some_and(|s| crate::lower::is_known_module(s)) {
                                let k = self.member_key(m, tn);
                                if k != tn {
                                    return match self.global_value(&k) {
                                        Some(Value::Type(t)) => Ok(Some((**t).clone())),
                                        _ => Err(TuarError::new(format!("UndefVarError: type `{tn}` not defined in `{}`", self.modules[m].name), line)),
                                    };
                                }
                            }
                        }
                        // (`CHOLMOD.Factor`: the name Tuar has for the module's type)
                        let named = match (a[0].as_sym(), n[0].as_sym()) {
                            (Some(m), Some(t)) => crate::lower::qualified_name(m, t).map(Expr::sym),
                            _ => None,
                        };
                        self.resolve_type_inner(named.as_ref().unwrap_or(&n[0]), vars, line, param)
                    }
                    _ => Err(TuarError::new("invalid type expression", line)),
                }
            }
            _ => Err(TuarError::new(format!("invalid type expression `{}`", tuar_syntax::sexpr::sexpr(e)), line)),
        }
    }

    // ---------------------------------------------------------------------------- calls

    pub fn call_value(&mut self, f: &Value, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        self.call_value_cached(f, args, kw, None)
    }

    /// `f!(x, ...)`: on return `args[k]` holds the new value of each argument `k` in `mask`, the
    /// callee's in-out set (`inout_mask_of`). The call decides, not the callee's name: an
    /// anonymous closure called as `latent!(X, ...)` writes `X` back too.
    fn call_inout(&mut self, f: &Value, args: &mut Vec<Value>, kw: &[(Sym, Value)], mask: u64) -> R {
        match f {
            Value::Func(fid) => self.call_fid_ext(*fid, args, kw, None, mask),
            Value::Closure(c) => {
                let c = c.clone();
                self.invoke(&c.lambda, args, kw, &c.captures, mask)
            }
            Value::Struct(_) | Value::MStruct(_) => {
                // `(s::S)(x, ...)`: the method gets the object first, so `x` is its second argument
                if let Some(Value::Func(fid)) = self.global_value("#functor").cloned() {
                    args.insert(0, f.clone());
                    let m = self.dispatch(fid, args);
                    if m != NO_METHOD {
                        let lam = self.fns[fid as usize].methods[m as usize].lambda.clone();
                        let r = self.invoke(&lam, args, kw, &[], 2);
                        if !args.is_empty() {
                            args.remove(0);
                        }
                        return r;
                    }
                    args.remove(0);
                }
                self.call_value(f, args, kw)
            }
            _ => self.call_value(f, args, kw),
        }
    }

    /// The in-out set of calling `f` as `f!(...)` (bit k: argument k is written back).
    pub fn inout_mask_of(&mut self, f: &Value) -> u64 {
        match f {
            Value::Func(fid) => self.inout_mask(*fid),
            Value::Closure(c) if c.lambda.inout => self.lambda_inout_mask(&c.lambda.clone()),
            _ => 1,
        }
    }

    /// The in-out set of a `!` function (bit k: its argument k is written back): the first
    /// argument, and every other that one of its methods changes (`Lambda::inout_own`), directly
    /// or by passing it on to an in-out position of another call (`Lambda::inout_deps`), found
    /// together for the functions those calls reach (a fixpoint). Cached until a method is defined.
    pub fn inout_mask(&mut self, fid: u32) -> u64 {
        let (e, m) = self.fns[fid as usize].inout_cache.get();
        if e == self.epoch.wrapping_add(1) {
            return m;
        }
        // load the standard library functions the dependencies name
        let mut seen = vec![fid];
        let mut i = 0;
        while i < seen.len() {
            let g = seen[i];
            i += 1;
            let deps: Vec<crate::lower::DepCallee> = self.fns[g as usize].methods.iter().flat_map(|m| m.lambda.inout_deps.iter().map(|d| d.callee)).collect();
            for d in deps {
                if let crate::lower::DepCallee::Global(gl) = d {
                    if matches!(self.globals[gl as usize], Value::Undef) {
                        let _ = self.global_lazy(gl);
                    }
                }
                if let Some(h) = self.dep_fid(d) {
                    if !seen.contains(&h) {
                        seen.push(h);
                    }
                }
            }
        }
        self.inout_mask_ro(fid)
    }

    /// `inout_mask` without loading anything (a dependency on a function not defined yet is
    /// assumed to change the argument; such a result is not cached).
    pub fn inout_mask_ro(&self, fid: u32) -> u64 {
        let stamp = self.epoch.wrapping_add(1);
        let (e, m) = self.fns[fid as usize].inout_cache.get();
        if e == stamp {
            return m;
        }
        let mut undefined = false;
        let mut order = vec![fid];
        let mut i = 0;
        while i < order.len() {
            let g = order[i];
            i += 1;
            let deps: Vec<crate::lower::DepCallee> = self.fns[g as usize].methods.iter().flat_map(|m| m.lambda.inout_deps.iter().map(|d| d.callee)).collect();
            for d in deps {
                if let crate::lower::DepCallee::Global(gl) = d {
                    undefined |= matches!(self.globals[gl as usize], Value::Undef);
                }
                if let Some(h) = self.dep_fid(d) {
                    if !order.contains(&h) && self.fns[h as usize].inout_cache.get().0 != stamp {
                        order.push(h);
                    }
                }
            }
        }
        let mut masks: Vec<u64> = order
            .iter()
            .map(|&g| {
                let f = &self.fns[g as usize];
                f.methods.iter().fold(crate::lower::is_inout(&f.name) as u64, |m, x| m | x.lambda.inout_own)
            })
            .collect();
        loop {
            let mut changed = false;
            for (k, &g) in order.iter().enumerate() {
                let lams: Vec<Rc<Lambda>> = self.fns[g as usize].methods.iter().map(|m| m.lambda.clone()).collect();
                for lam in lams {
                    for d in &lam.inout_deps {
                        let cm = match self.dep_fid(d.callee) {
                            Some(h) => match order.iter().position(|&x| x == h) {
                                Some(j) => masks[j],
                                None => self.fns[h as usize].inout_cache.get().1,
                            },
                            None => u64::MAX,
                        };
                        if d.pos < 64 && cm >> d.pos & 1 != 0 && masks[k] >> d.param & 1 == 0 {
                            masks[k] |= 1 << d.param;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                break;
            }
        }
        if !undefined {
            for (g, m) in order.iter().zip(&masks) {
                self.fns[*g as usize].inout_cache.set((stamp, *m));
            }
        }
        masks[0]
    }

    /// The in-out set of a `!` closure (as `inout_mask`, for one lambda).
    fn lambda_inout_mask(&mut self, lam: &Rc<Lambda>) -> u64 {
        let mut m = lam.inout_own;
        for d in &lam.inout_deps {
            let cm = match self.dep_fid(d.callee) {
                Some(h) => self.inout_mask(h),
                None => u64::MAX,
            };
            if d.pos < 64 && cm >> d.pos & 1 != 0 {
                m |= 1 << d.param;
            }
        }
        m
    }

    /// `inout_mask_of` a closure, without loading anything.
    pub fn closure_inout_mask_ro(&self, lam: &Lambda) -> u64 {
        if !lam.inout {
            return 1;
        }
        lam.inout_deps.iter().fold(lam.inout_own, |m, d| {
            let cm = self.dep_fid(d.callee).map_or(u64::MAX, |h| self.inout_mask_ro(h));
            if d.pos < 64 && cm >> d.pos & 1 != 0 { m | 1 << d.param } else { m }
        })
    }

    /// The in-out set of the function `lam` is a method of (`inout_mask_ro`); 0 if `lam` is not
    /// a `!` function's method.
    pub fn inout_mask_of_lambda(&self, lam: &Lambda) -> u64 {
        if !lam.inout {
            return 0;
        }
        let p = lam as *const Lambda;
        match self.fns.iter().position(|f| f.methods.iter().any(|m| Rc::as_ptr(&m.lambda) == p)) {
            Some(fid) => self.inout_mask_ro(fid as u32),
            // a closure (`lambda_inout_mask`, without loading anything)
            None => {
                let mut m = lam.inout_own | 1;
                for d in &lam.inout_deps {
                    let cm = self.dep_fid(d.callee).map_or(u64::MAX, |h| self.inout_mask_ro(h));
                    if d.pos < 64 && cm >> d.pos & 1 != 0 {
                        m |= 1 << d.param;
                    }
                }
                m
            }
        }
    }

    /// The function an in-out dependency calls, if it is a known one.
    fn dep_fid(&self, d: crate::lower::DepCallee) -> Option<u32> {
        match d {
            crate::lower::DepCallee::Func(f) => Some(f),
            crate::lower::DepCallee::Global(g) => match &self.globals[g as usize] {
                Value::Func(f) => Some(*f),
                _ => None,
            },
            crate::lower::DepCallee::Unknown => None,
        }
    }

    /// `f(x)` from a builtin (map, sum, sort by, ...) without allocating an argument vector.
    pub fn call1(&mut self, f: &Value, x: Value) -> R {
        let mut a = self.argpool.pop().unwrap_or_default();
        a.push(x);
        let r = self.call_value_cached(f, &mut a, &[], None);
        self.recycle_args(a);
        r
    }

    /// `f(x, y)` from a builtin, without allocating an argument vector.
    pub fn call2(&mut self, f: &Value, x: Value, y: Value) -> R {
        let mut a = self.argpool.pop().unwrap_or_default();
        a.push(x);
        a.push(y);
        let r = self.call_value_cached(f, &mut a, &[], None);
        self.recycle_args(a);
        r
    }

    fn call_value_cached(&mut self, f: &Value, args: &mut Vec<Value>, kw: &[(Sym, Value)], cache: Option<&CallCache>) -> R {
        match f {
            Value::Func(fid) => self.call_fid(*fid, args, kw, cache),
            Value::Closure(c) => {
                let c = c.clone();
                let lam = &c.lambda;
                if self.jit_mode != crate::tier::JitMode::Off && kw.is_empty() && !lam.inout && !lam.vararg && args.len() == lam.nparams {
                    let (key, caps) = (arg_key(args), c.kind_id());
                    if key != 0 && caps != 1 {
                        let n = args.len();
                        args.extend(c.captures.iter().cloned());
                        if let Some(r) = self.tier_call_closure(&c, key, caps, args) {
                            return r;
                        }
                        args.truncate(n);
                    }
                }
                self.invoke(&c.lambda, args, kw, &c.captures, c.lambda.inout as u64)
            }
            Value::Type(t) => {
                if let Type::Struct(id) = **t {
                    let ctor = self.types.structs[id as usize].ctor;
                    return self.call_fid(ctor, args, kw, cache);
                }
                if let Type::Abstract(id) = **t {
                    if let Some(ctor) = self.types.abstracts[id as usize].ctor {
                        return self.call_fid(ctor, args, kw, cache);
                    }
                }
                let t = t.clone();
                crate::builtins::construct(self, &t, args, kw)
            }
            Value::Foreign(o) => match crate::foreign::hooks() {
                Some(h) => h.call(self, o, args, kw),
                None => Err(self.err("cannot call a foreign object: no interop runtime is loaded")),
            },
            other => {
                // `(f::T)(x) = ...`: methods of the hidden `#functor` function, the object first
                if let Some(Value::Func(fid)) = self.global_value("#functor").cloned() {
                    args.insert(0, other.clone());
                    if self.dispatch(fid, args) != NO_METHOD {
                        return self.call_fid(fid, args, kw, None);
                    }
                    args.remove(0);
                }
                let t = self.type_name_of(other);
                Err(self.err(format!("MethodError: objects of type {t} are not callable")))
            }
        }
    }

    pub fn call_fid(&mut self, fid: u32, args: &mut Vec<Value>, kw: &[(Sym, Value)], cache: Option<&CallCache>) -> R {
        self.call_fid_ext(fid, args, kw, cache, 0)
    }

    /// `call_fid`; `out` (an in-out call's set, `inout_mask`): on return `args[k]` holds the new
    /// value of each argument `k` in it.
    fn call_fid_ext(&mut self, fid: u32, args: &mut Vec<Value>, kw: &[(Sym, Value)], cache: Option<&CallCache>, out: u64) -> R {
        if out > 1 && self.fns[fid as usize].methods.iter().all(|m| !m.lambda.inout) {
            // a builtin changes only its first argument: hand the others back as they were
            let kept: Vec<(usize, Value)> = (1..64.min(args.len())).filter(|k| out >> k & 1 != 0).map(|k| (k, args[k].clone())).collect();
            let r = self.call_fid_ext(fid, args, kw, cache, 1);
            for (k, v) in kept {
                if args.len() <= k {
                    args.resize(k + 1, Value::Nothing);
                    args[k] = v;
                }
            }
            return r;
        }
        let f = &self.fns[fid as usize];
        if f.methods.is_empty() {
            if let Some(b) = f.builtin {
                if f.missing != 0 && is_missing_call(f.missing, args) {
                    return Ok(Value::Missing);
                }
                if has_foreign(args, kw) {
                    return self.call_builtin_foreign(fid, b, args, kw);
                }
                if crate::gpu::any(args) {
                    return self.call_builtin_gpu(fid, b, args, kw);
                }
                if has_static(args) {
                    return self.call_builtin_static(fid, b, args, kw);
                }
                if crate::ints::has_ext(args) {
                    return self.call_builtin_ints(fid, b, args, kw);
                }
                if !self.types.builtin_super.is_empty() && args.iter().any(|a| self.is_array_like(a)) {
                    return self.call_builtin_array_like(fid, b, args, kw);
                }
                if self.prof.is_some() {
                    return self.call_builtin_profiled(fid, b, args, kw);
                }
                return b(self, args, kw);
            }
            let name = f.name.clone();
            return Err(self.err(format!("UndefVarError: function `{name}` has no methods")));
        }
        let key = arg_key(args);
        let mut t0_only = false;
        let m = match cache {
            Some(c) if key != 0 && c.key.get() == key && c.fid.get() == fid && c.epoch.get() == self.epoch => {
                t0_only = c.t0.get();
                c.method.get()
            }
            _ => {
                let m = self.dispatch(fid, args);
                if let Some(c) = cache {
                    if key != 0 {
                        c.key.set(key);
                        c.fid.set(fid);
                        c.epoch.set(self.epoch);
                        c.method.set(m);
                        c.t0.set(false);
                    }
                }
                m
            }
        };
        if m == NO_METHOD {
            if let Some(b) = self.fns[fid as usize].builtin {
                let k = self.fns[fid as usize].missing;
                if k != 0 && is_missing_call(k, args) {
                    return Ok(Value::Missing);
                }
                if has_foreign(args, kw) {
                    return self.call_builtin_foreign(fid, b, args, kw);
                }
                if crate::gpu::any(args) {
                    return self.call_builtin_gpu(fid, b, args, kw);
                }
                if has_static(args) {
                    return self.call_builtin_static(fid, b, args, kw);
                }
                if crate::ints::has_ext(args) {
                    return self.call_builtin_ints(fid, b, args, kw);
                }
                if !self.types.builtin_super.is_empty() && args.iter().any(|a| self.is_array_like(a)) {
                    return self.call_builtin_array_like(fid, b, args, kw);
                }
                if self.prof.is_some() {
                    return self.call_builtin_profiled(fid, b, args, kw);
                }
                return b(self, args, kw);
            }
            if has_foreign(args, kw) {
                let name = self.fns[fid as usize].name.clone();
                if let Some(r) = crate::foreign::fallback(self, &name, args, kw) {
                    return r;
                }
            }
            return Err(self.method_error(fid, args));
        }
        if !t0_only && self.jit_mode != crate::tier::JitMode::Off && key != 0 && kw.is_empty() {
            self.tier_failed = false;
            if let Some(r) = self.tier_call(fid, m, key, args, out) {
                return r;
            }
            if self.tier_failed {
                if let Some(c) = cache {
                    c.t0.set(true);
                }
            }
        }
        let lam = self.fns[fid as usize].methods[m as usize].lambda.clone();
        let out = if out == 0 { lam.inout as u64 } else { out };
        self.invoke(&lam, args, kw, &[], out)
    }

    /// A builtin called with an array on the GPU.
    #[inline(never)]
    fn call_builtin_gpu(&mut self, fid: u32, b: Builtin, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        let name = self.fns[fid as usize].name.clone();
        if crate::gpu::knows(&name, args) {
            return crate::gpu::builtin(self, &name, args, kw);
        }
        // (`println(x)`, `typeof(x)`, `(x, y)`: any value will do)
        match b(self, args, kw) {
            Err(Ctrl::Err(e)) if e.msg.starts_with("MethodError") => Err(self.err(crate::gpu::no_version(&name))),
            r => r,
        }
    }

    /// The name of function `fid` if it is a builtin.
    pub fn builtin_name(&self, fid: u32) -> Option<Sym> {
        let f = &self.fns[fid as usize];
        f.builtin.map(|_| f.name.clone())
    }

    /// `b[idx...]`
    fn getindex_of(&self, b: &Value, idx: &[Value]) -> R {
        match b {
            Value::Gpu(a) => crate::gpu::getindex(self, a, idx),
            // (indices on the GPU: so is the result)
            Value::Arr(a) if crate::gpu::any(idx) => crate::gpu::getindex(self, &crate::gpu::put(self, a)?, idx),
            b => crate::index::getindex(b, idx).map_err(|m| self.err(m)),
        }
    }

    /// A builtin called with a foreign argument: if it fails, the object's owner gets a go
    /// (`length(x)`, `x + 1`, `sum(x)` on a Julia object call Julia's).
    #[inline(never)]
    fn call_builtin_foreign(&mut self, fid: u32, b: Builtin, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        let saved = args.clone();
        match b(self, args, kw) {
            Err(Ctrl::Err(e)) => {
                let name = self.fns[fid as usize].name.clone();
                match crate::foreign::fallback(self, &name, &saved, kw) {
                    Some(r) => r,
                    None => Err(Ctrl::Err(e)),
                }
            }
            r => r,
        }
    }

    /// A builtin called with fixed-size arrays: they are passed as ordinary arrays, and an array
    /// result is fixed-size again when the first array argument was and the builtin keeps the
    /// kind (`v + w`, `2v`, `m * v`, `inv(m)`, `map(f, v)`; not `collect(v)` or `[1 2; 3 4] * v`).
    /// `zeros(SVector{2, Float64})` and the like are `zeros(Float64, 2)` made fixed-size.
    #[inline(never)]
    fn call_builtin_static(&mut self, fid: u32, b: Builtin, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        let name = self.fns[fid as usize].name.clone();
        if STATIC_AS_IS.contains(&&*name) {
            return b(self, args, kw);
        }
        if let Some(Value::Type(t)) = args.first() {
            if let Type::SArr(_, Some(dims), elt) = &**t {
                if args.len() == 1 && matches!(&*name, "zeros" | "ones" | "rand" | "randn") {
                    let (dims, elt) = (dims.clone(), elt.clone());
                    args.clear();
                    args.push(Value::Type(Rc::new(elt.map_or(Type::Float64, |e| *e))));
                    args.extend(dims.iter().map(|d| Value::Int(*d as i64)));
                    return Ok(match b(self, args, kw)? {
                        Value::Arr(a) => Value::SArr(a),
                        v => v,
                    });
                }
            }
        }
        if !args.iter().any(|a| matches!(a, Value::SArr(_))) {
            return b(self, args, kw);
        }
        if kw.is_empty() {
            if let Some(v) = crate::builtins::static_fast(&name, args) {
                return Ok(v);
            }
        }
        let first_static = matches!(args.iter().find(|a| matches!(a, Value::Arr(_) | Value::SArr(_) | Value::Range(_))), Some(Value::SArr(_)));
        for a in args.iter_mut() {
            if let Value::SArr(x) = a {
                *a = Value::Arr(x.clone());
            }
        }
        let r = b(self, args, kw)?;
        Ok(match r {
            Value::Arr(a) if first_static && STATIC_KEEPS.contains(&&*name) => Value::SArr(a),
            r => r,
        })
    }

    /// A builtin called with a fixed-size integer, `BigInt` or `BigFloat` (value or type): `ints::builtin` first.
    #[inline(never)]
    fn call_builtin_ints(&mut self, fid: u32, b: Builtin, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        let name = self.fns[fid as usize].name.clone();
        if let Some(r) = crate::ints::builtin(self, &name, args, kw) {
            return r;
        }
        b(self, args, kw)
    }

    /// Is `v` of a program's own type declared as an array (`struct S <: AbstractMatrix{Float64}`)?
    pub fn is_array_like(&self, v: &Value) -> bool {
        let id = match v {
            Value::Struct(s) => s.def,
            Value::MStruct(s) => s.borrow().def,
            _ => return false,
        };
        self.types.builtin_super_of(true, id).is_some_and(|t| self.types.subtype(&t, &Type::Array(None, None)))
    }

    /// The elements of a program's own array type, from its `size` and `getindex` methods, as an
    /// ordinary array (`None`: not such a type, or it lacks the methods).
    pub fn array_like_values(&mut self, v: &Value) -> Result<Option<Value>, Ctrl> {
        if !self.is_array_like(v) || !self.has_method("size", &[type_of_simple(v)]) {
            return Ok(None);
        }
        let Value::Tuple(dims) = self.call_global("size", &mut vec![v.clone()])? else { return Ok(None) };
        let dims: Vec<usize> = dims.iter().filter_map(|d| d.as_i64().and_then(|d| usize::try_from(d).ok())).collect();
        let sig = |n: usize| std::iter::once(type_of_simple(v)).chain(std::iter::repeat_n(Type::Int64, n)).collect::<Vec<_>>();
        let cartesian = self.has_method("getindex", &sig(dims.len()));
        if !cartesian && !self.has_method("getindex", &sig(1)) {
            return Ok(None);
        }
        let n: usize = dims.iter().product();
        let mut vals = Vec::with_capacity(n);
        for k in 0..n {
            let mut args = vec![v.clone()];
            if cartesian {
                let mut r = k;
                for d in &dims {
                    args.push(Value::Int((r % d) as i64 + 1));
                    r /= d;
                }
            } else {
                args.push(Value::Int(k as i64 + 1));
            }
            vals.push(self.call_global("getindex", &mut args)?);
        }
        Ok(Some(Value::arr(Array::from_values(vals, dims))))
    }

    /// `size(A, d)`, `length(A)`, `axes(A)`, ... of a program's own array type, from its `size(A)`
    /// (its elements are not needed).
    fn array_like_shape(&mut self, fid: u32, args: &[Value]) -> Result<Option<Value>, Ctrl> {
        let name = self.fns[fid as usize].name.clone();
        let (Some(v), true) = (args.first(), args.len() == 1 || args.len() == 2) else { return Ok(None) };
        if (&*name == "size" && args.len() == 1) || !self.is_array_like(v) || !self.has_method("size", &[type_of_simple(v)]) {
            return Ok(None);
        }
        let Value::Tuple(dims) = self.call_global("size", &mut vec![v.clone()])? else { return Ok(None) };
        let dims: Vec<i64> = dims.iter().filter_map(|d| d.as_i64()).collect();
        let upto = |n: i64| Value::Range(Rc::new(Range::int(1, 1, n)));
        if let Some(d) = args.get(1) {
            let Some(d) = d.as_i64().filter(|d| *d >= 1) else { return Ok(None) };
            let n = usize::try_from(d - 1).ok().and_then(|k| dims.get(k)).copied().unwrap_or(1);
            return Ok(match &*name {
                "size" | "lastindex" => Some(Value::Int(n)),
                "firstindex" => Some(Value::Int(1)),
                "axes" => Some(upto(n)),
                _ => None,
            });
        }
        let n: i64 = dims.iter().product();
        Ok(Some(match &*name {
            "length" | "lastindex" => Value::Int(n),
            "firstindex" => Value::Int(1),
            "ndims" => Value::Int(dims.len() as i64),
            "axes" => Value::tuple(dims.iter().map(|n| upto(*n)).collect()),
            "eachindex" => upto(n),
            "isempty" => Value::Bool(n == 0),
            _ => return Ok(None),
        }))
    }

    /// A builtin called with a program's own array type (`is_array_like`): Julia's generic
    /// `AbstractArray` methods see its elements, so the builtin gets them as an ordinary array.
    /// Builtins about the value itself (`USER_ARRAY_AS_IS`) get it as it is, and its elements only
    /// when they have no method for it (`d[1:2, :]`); in-place `f!` builtins always as it is.
    #[inline(never)]
    fn call_builtin_array_like(&mut self, fid: u32, b: Builtin, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        let name = self.fns[fid as usize].name.clone();
        if name.ends_with('!') && &*name != "!" || name.starts_with('#') {
            return b(self, args, kw);
        }
        if matches!(&*name, "size" | "length" | "ndims" | "axes" | "eachindex" | "firstindex" | "lastindex" | "isempty") {
            if let Some(r) = self.array_like_shape(fid, args)? {
                return Ok(r);
            }
        }
        if let ("eltype", [Value::Struct(_) | Value::MStruct(_)]) = (&*name, &args[..]) {
            let def = match &args[0] {
                Value::Struct(s) => s.def,
                Value::MStruct(s) => s.borrow().def,
                _ => unreachable!(),
            };
            let elt = match self.types.builtin_super_of(true, def) {
                Some(Type::Array(Some(e), _)) => *e,
                _ => Type::Any,
            };
            return Ok(Value::Type(Rc::new(elt)));
        }
        let mut failed = None;
        if USER_ARRAY_AS_IS.contains(&&*name) {
            let saved = args.clone();
            match b(self, args, kw) {
                Err(Ctrl::Err(e)) if e.msg.starts_with("MethodError") => failed = Some(e),
                r => return r,
            }
            *args = saved;
        }
        // (`x in v`: only the collection)
        let first = matches!(&*name, "in" | "∈" | "∉") as usize;
        let shows = matches!(&*name, "print" | "println" | "show" | "display" | "repr" | "string" | "sprint" | "printstyled" | "write");
        let mut any = false;
        for i in first..args.len() {
            // (a type with a `show` method of its own is printed by it)
            if shows && self.is_array_like(&args[i]) && self.has_method("show", &[Type::Any, type_of_simple(&args[i])]) {
                continue;
            }
            if let Some(a) = self.array_like_values(&args[i])? {
                args[i] = a;
                any = true;
            }
        }
        match failed {
            _ if any => self.call_fid(fid, args, kw, None),
            Some(e) => Err(Ctrl::Err(e)),
            None => b(self, args, kw),
        }
    }

    #[inline(never)]
    fn call_builtin_profiled(&mut self, fid: u32, b: Builtin, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        let name = self.fns[fid as usize].name.clone();
        self.prof.as_mut().unwrap().enter(crate::prof::Where::Builtin, fid as usize, || name.to_string());
        let r = b(self, args, kw);
        self.prof.as_mut().unwrap().exit();
        r
    }

    pub fn method_error(&self, fid: u32, args: &[Value]) -> Ctrl {
        let f = &self.fns[fid as usize];
        let tys = args.iter().map(|a| format!("::{}", self.type_name_of(a))).collect::<Vec<_>>().join(", ");
        let mut msg = format!("MethodError: no method matching {}({tys})", f.name);
        if f.base {
            let usage = match f.name.as_ref() {
                "lm" => "Use lm(@formula(y ~ x), df) with a DataFrame, or lm(X, y) with a matrix and response vector.",
                "glm" => "Use glm(@formula(y ~ x), df, family) or glm(X, y, family). Pass a distribution instance such as Poisson() as the family.",
                "brm" => "Use brm(@formula(y ~ x), data; family = gaussian()) with a DataFrame or named tuple of columns.",
                "canonicallink" => "GLM families include Normal(), Bernoulli(), Binomial(), Poisson(), Gamma(), Geometric(), InverseGaussian(), and NegativeBinomial().",
                _ => "",
            };
            if !usage.is_empty() {
                msg.push('\n');
                msg.push_str(usage);
            }
        }
        if !f.methods.is_empty() {
            msg.push_str("\n\nClosest candidates are:");
            for m in &f.methods {
                let s = m.sig.iter().map(|t| format!("::{}", self.types.type_name(t))).collect::<Vec<_>>().join(", ");
                msg.push_str(&format!("\n  {}({s})", f.name));
            }
        }
        self.err(msg)
    }

    /// Most specific applicable method, or NO_METHOD.
    pub(crate) fn dispatch(&self, fid: u32, args: &[Value]) -> u32 {
        let f = &self.fns[fid as usize];
        let mut best: Option<usize> = None;
        for (i, m) in f.methods.iter().enumerate() {
            let n = m.sig.len();
            let arity_ok = if m.vararg { args.len() + 1 >= n } else { args.len() == n };
            if !arity_ok {
                continue;
            }
            let ok = args.iter().enumerate().all(|(k, a)| {
                let t = if k < n { &m.sig[k] } else { &m.sig[n - 1] };
                self.types.isa(a, t)
            });
            if !ok {
                continue;
            }
            best = match best {
                None => Some(i),
                Some(b) => {
                    if self.more_specific(&m.sig, &f.methods[b].sig) {
                        Some(i)
                    } else {
                        Some(b)
                    }
                }
            };
        }
        best.map(|b| b as u32).unwrap_or(NO_METHOD)
    }

    /// `dispatch` on argument types instead of values (types must be concrete).
    pub fn dispatch_types(&self, fid: u32, tys: &[Type]) -> Option<u32> {
        let f = &self.fns[fid as usize];
        let mut best: Option<usize> = None;
        for (i, m) in f.methods.iter().enumerate() {
            let n = m.sig.len();
            let arity_ok = if m.vararg { tys.len() + 1 >= n } else { tys.len() == n };
            if !arity_ok {
                continue;
            }
            // `f(::Type{T})`: the types say a type was passed, not which
            // (nor, for a parametric struct, its parameters)
            if tys.iter().enumerate().any(|(k, t)| match if k < n { &m.sig[k] } else { &m.sig[n - 1] } {
                Type::TypeOf(_) | Type::TypeSub(_) => *t == Type::DataType,
                Type::StructP(i, _) => *t == Type::Struct(*i),
                Type::FnOf(_) => *t == Type::Function,
                _ => false,
            }) {
                return None;
            }
            let ok = tys.iter().enumerate().all(|(k, t)| self.types.subtype(t, if k < n { &m.sig[k] } else { &m.sig[n - 1] }));
            if !ok {
                continue;
            }
            best = match best {
                Some(b) if !self.more_specific(&m.sig, &f.methods[b].sig) => Some(b),
                _ => Some(i),
            };
        }
        best.map(|b| b as u32)
    }

    fn more_specific(&self, a: &[Type], b: &[Type]) -> bool {
        a.len() >= b.len() && a.iter().zip(b).all(|(x, y)| self.types.subtype(x, y)) && a != b
    }

    /// Run `lam`. `out`: in-out arguments (bit k: argument k), handed back in `args[k]` on
    /// return, as the parameter's final value (as the value passed in, for a parameter the body
    /// reassigns, `Lambda::inout_rebound`).
    pub fn invoke(&mut self, lam: &Rc<Lambda>, args: &mut Vec<Value>, kw: &[(Sym, Value)], caps: &[Value], out: u64) -> R {
        // (not into a vararg tuple)
        let fixed = if lam.vararg { lam.nparams - 1 } else { lam.nparams }.min(64);
        let out = out & if fixed == 64 { u64::MAX } else { (1u64 << fixed) - 1 };
        let kept: Vec<(usize, Value)> = if out & lam.inout_rebound != 0 {
            (0..fixed.min(args.len())).filter(|k| (out & lam.inout_rebound) >> k & 1 != 0).map(|k| (k, args[k].clone())).collect()
        } else {
            Vec::new()
        };
        if self.depth > MAX_DEPTH {
            return Err(self.err("StackOverflowError: recursion too deep"));
        }
        self.poll_interrupt()?;
        let base = self.stack.len();
        let np = lam.nparams;
        if lam.vararg {
            if args.len() + 1 < np {
                return Err(self.err(format!("MethodError: {} needs at least {} arguments", lam.name, np - 1)));
            }
            let rest: Vec<Value> = args.drain(np - 1..).collect();
            self.stack.append(args);
            self.stack.push(Value::tuple(rest));
        } else {
            if args.len() != np {
                return Err(self.err(format!("MethodError: {} takes {} arguments, got {}", lam.name, np, args.len())));
            }
            self.stack.append(args);
        }
        self.stack.resize(base + lam.nslots.max(np), Value::Undef);
        for (i, s) in lam.capture_slots.iter().enumerate() {
            self.stack[base + *s as usize] = caps[i].clone();
        }
        let saved_self = if lam.self_ref { Some(std::mem::replace(&mut self.self_closure, Value::Closure(Rc::new(Closure::new(lam.clone(), caps.to_vec()))))) } else { None };
        if let Some(p) = &mut self.prof {
            p.enter(crate::prof::Where::T0, Rc::as_ptr(lam) as usize, || if lam.line > 0 { format!("{} (line {})", lam.name, lam.line) } else { lam.name.to_string() });
        }
        let saved_base = self.base;
        let saved_line = self.line;
        let saved_lam = std::mem::replace(&mut self.cur_lam, if lam.field_suspects.is_empty() { None } else { Some(lam.clone()) });
        self.base = base;
        self.line = lam.line;
        self.depth += 1;
        let mut r: R = Ok(Value::Nothing);
        // keyword arguments
        let mut rest: Vec<(Sym, Value)> = Vec::new();
        for (k, v) in kw {
            if !lam.kwparams.iter().any(|p| p.name == *k) {
                if lam.kwrest.is_some() {
                    rest.push((k.clone(), v.clone()));
                } else {
                    r = Err(self.err(format!("MethodError: {} got unsupported keyword argument \"{k}\"", lam.name)));
                }
            }
        }
        if let Some(s) = lam.kwrest {
            let (names, vals) = rest.into_iter().unzip();
            self.stack[base + s as usize] = Value::NamedTuple(Rc::new((names, vals)));
        }
        if r.is_ok() {
            for p in &lam.kwparams {
                let v = match kw.iter().find(|(k, _)| *k == p.name) {
                    Some((_, v)) => Ok(v.clone()),
                    None => match &p.default {
                        Some(d) => self.eval(d),
                        None => Err(self.err(format!("UndefKeywordError: keyword argument `{}` not assigned", p.name))),
                    },
                };
                match v {
                    Ok(v) => self.stack[base + p.slot as usize] = v,
                    Err(e) => {
                        r = Err(e);
                        break;
                    }
                }
            }
        }
        if r.is_ok() {
            r = self.eval(&lam.body);
        }
        let r = match r {
            Ok(v) | Err(Ctrl::Return(v)) => Ok(v),
            Err(Ctrl::Err(mut e)) => {
                e.trace.push((lam.name.clone(), self.line, lam.file.clone()));
                Err(Ctrl::Err(e))
            }
            Err(_) => Err(self.err("syntax: break or continue outside a loop")),
        };
        if out != 0 {
            args.clear();
            let hi = 64 - out.leading_zeros() as usize;
            for k in 0..hi {
                args.push(if out >> k & 1 != 0 { std::mem::replace(&mut self.stack[base + k], Value::Nothing) } else { Value::Nothing });
            }
            for (k, v) in kept {
                args[k] = v;
            }
        }
        self.stack.truncate(base);
        self.base = saved_base;
        self.line = saved_line;
        self.cur_lam = saved_lam;
        self.depth -= 1;
        if let Some(v) = saved_self {
            self.self_closure = v;
        }
        if let Some(p) = &mut self.prof {
            p.exit();
        }
        r
    }

    fn eval_args(&mut self, args: &[Arg]) -> Result<Vec<Value>, Ctrl> {
        let mut out = Vec::with_capacity(args.len());
        for a in args {
            let v = self.eval(&a.node)?;
            if a.splat {
                self.splat_into(v, &mut out)?;
            } else {
                out.push(v);
            }
        }
        Ok(out)
    }

    fn splat_into(&mut self, v: Value, out: &mut Vec<Value>) -> Result<(), Ctrl> {
        match v {
            Value::Tuple(t) => out.extend(t.iter().cloned()),
            Value::Arr(a) | Value::SArr(a) => out.extend(a.to_values()),
            Value::Range(r) => out.extend((0..r.len()).map(|i| r.get(i))),
            Value::NamedTuple(nt) => out.extend(nt.1.iter().cloned()),
            v @ (Value::Dict(_) | Value::Pair(_) | Value::Struct(_) | Value::MStruct(_) | Value::Str(_)) => {
                let src = self.iter_source(v)?;
                out.extend((0..src.len()).map(|i| src.get(i)));
            }
            other => out.push(other),
        }
        Ok(())
    }

    pub(crate) fn lv_slot(&mut self, lv: LValue) -> &mut Value {
        match lv {
            LValue::Local(s) => &mut self.stack[self.base + s as usize],
            LValue::Global(g) => {
                if self.any_embedded.get() {
                    self.unembed(g);
                }
                &mut self.globals[g as usize]
            }
        }
    }

    fn assign(&mut self, lv: LValue, v: Value) -> Result<(), Ctrl> {
        if let LValue::Global(g) = lv {
            if self.global_const[g as usize] && !matches!(self.globals[g as usize], Value::Undef) {
                let name = self.global_names[g as usize].clone();
                return Err(self.err(format!("invalid assignment to constant `{name}`")));
            }
        }
        if let LValue::Global(g) = lv {
            // compiled code treats function and type bindings as constants
            if matches!(self.globals[g as usize], Value::Func(_) | Value::Type(_)) {
                self.epoch += 1;
            }
        }
        *self.lv_slot(lv) = v;
        Ok(())
    }

    /// Run standard-library statement group `k` (parsing just its lines) if not done yet.
    pub fn load_stmt(&mut self, k: u32) -> Result<(), TuarError> {
        if self.stmt_loaded[k as usize] {
            return Ok(());
        }
        self.stmt_loaded[k as usize] = true;
        // methods of a standard-library type not loaded yet (`MvNormal(μ, F::Cholesky)`, loaded
        // with `Cholesky`): its definition first, the first statement defining it, or the struct
        // would replace the function these methods create
        for d in STDLIB_STMTS[k as usize].4 {
            if STDLIB_TYPES.contains(d) && self.global_value(d).is_none() {
                if let Some(&first) = self.lazy.get(*d).and_then(|l| l.first()) {
                    if first != k && STDLIB_STMTS[first as usize].4.contains(d) {
                        self.load_stmt(first)?;
                    }
                }
            }
        }
        // while a type is being defined, only the types its definition names are loaded. Methods wait
        // until it exists: its supertype brings `f(::Super, ::Other)`, which brings Other and `f(::This,
        // ::Other)`
        let (_, _, _, _, defines, mentions) = STDLIB_STMTS[k as usize];
        let method = defines.iter().any(|d| self.stmt_defining.contains(d)) || !defines.iter().any(|d| STDLIB_TYPES.contains(d));
        if !self.stmt_defining.is_empty() && (method || mentions.iter().any(|t| self.stmt_defining.contains(t))) {
            self.stmt_waiting.push(k);
            return Ok(());
        }
        let defining = self.stmt_defining.len();
        for d in STDLIB_STMTS[k as usize].4 {
            if STDLIB_TYPES.contains(d) && self.global_value(d).is_none() {
                self.stmt_defining.push(d);
            }
        }
        let (fi, start, end, line, _, _) = STDLIB_STMTS[k as usize];
        let (file, src, _, _) = STDLIB[fi as usize];
        let text = &src[start as usize..end as usize];
        let (base, cur) = (std::mem::replace(&mut self.base_mode, true), self.line);
        let module = std::mem::replace(&mut self.cur_module, crate::modules::MAIN);
        let r = tuar_syntax::parse_toplevel_at(text, line).map_err(|e| TuarError::new(format!("syntax: {}", e.msg), e.line)).and_then(|ast| self.run_toplevel(&ast));
        self.cur_module = module;
        self.base_mode = base;
        self.line = cur;
        self.epoch += 1;
        self.stmt_defining.truncate(defining);
        r.map_err(|e| TuarError::new(format!("internal error loading the standard library ({file}:{}): {}", e.line, e.msg), self.line))?;
        if self.stmt_defining.is_empty() {
            for k in std::mem::take(&mut self.stmt_waiting) {
                self.stmt_loaded[k as usize] = false;
                self.load_stmt(k)?;
            }
        }
        // a function that exists now has all its methods for non-library types too
        for d in STDLIB_STMTS[k as usize].4 {
            if self.lazy.contains_key(*d) {
                self.load_stdlib_name(d)?;
            }
        }
        Ok(())
    }

    /// Load all of standard-library file `i` (building the precompiled image).
    pub fn load_stdlib(&mut self, i: usize) -> Result<(), TuarError> {
        for k in 0..STDLIB_STMTS.len() {
            if STDLIB_STMTS[k].0 as usize == i {
                self.load_stmt(k as u32)?;
            }
        }
        let loaded = &self.stmt_loaded;
        self.lazy.retain(|_, v| v.iter().any(|k| !loaded[*k as usize]));
        Ok(())
    }

    /// If `name` is defined by the standard library and not loaded yet, load what it needs (true
    /// if anything was loaded).
    pub fn load_stdlib_name(&mut self, name: &str) -> Result<bool, TuarError> {
        let Some(list) = self.lazy.remove(name) else { return Ok(false) };
        let t = Instant::now();
        self.load_depth += 1;
        let mut r = Ok(());
        for &k in &list {
            r = self.load_stmt(k);
            if r.is_err() {
                break;
            }
        }
        self.load_depth -= 1;
        r?;
        // a function whose methods all mention standard-library types: it exists (empty) now,
        // and gets its methods with the types
        if self.global_value(name).is_none() && !STDLIB_TYPES.contains(&name) {
            let base = std::mem::replace(&mut self.base_mode, true);
            self.builtin_fid(name);
            self.base_mode = base;
        }
        if self.load_depth == 0 && std::env::var_os("TUAR_STDLIB_TIMES").is_some() {
            let n = self.stmt_loaded.iter().filter(|x| **x).count();
            eprintln!("loaded `{name}` in {:.3} ms ({n} of {} standard-library statements loaded)", t.elapsed().as_secs_f64() * 1e3, STDLIB_STMTS.len());
        }
        Ok(true)
    }

    /// Before compiling a method: load the standard-library files that define names it (or user
    /// functions it calls) refers to, so the compiler sees them as known functions and types.
    pub fn preload_for_jit(&mut self, fid: u32, m: u32) {
        if self.lazy.is_empty() {
            return;
        }
        let lam = crate::tier::lambda_of(self, fid, m);
        self.preload_lambda(&lam);
    }

    /// `preload_for_jit` for a function passed as an argument.
    pub fn preload_value(&mut self, v: &Value) {
        if self.lazy.is_empty() {
            return;
        }
        match v {
            Value::Func(f) => {
                let lams: Vec<Rc<Lambda>> = self.fns[*f as usize].methods.iter().map(|m| m.lambda.clone()).collect();
                for l in lams {
                    self.preload_lambda(&l);
                }
            }
            Value::Closure(c) => {
                self.preload_lambda(&c.lambda);
                for x in &c.captures {
                    self.preload_value(x);
                }
            }
            _ => {}
        }
    }

    /// `preload_for_jit` for a lambda (a method body or a closure's).
    pub fn preload_lambda(&mut self, lam: &Rc<Lambda>) {
        if self.lazy.is_empty() {
            return;
        }
        let mut todo = vec![lam.clone()];
        let mut seen: std::collections::HashSet<*const Lambda> = std::collections::HashSet::new();
        let mut funcs: Vec<u32> = Vec::new();
        loop {
            let Some(lam) = todo.pop() else {
                // loading a type can add methods to functions already walked (`logpdf(::Poisson)`
                // arrives with `Poisson`): walk those too
                for &f in &funcs {
                    todo.extend(self.fns[f as usize].methods.iter().map(|m| m.lambda.clone()).filter(|l| !seen.contains(&Rc::as_ptr(l))));
                }
                if todo.is_empty() {
                    break;
                }
                continue;
            };
            if !seen.insert(Rc::as_ptr(&lam)) {
                continue;
            }
            let mut globals = Vec::new();
            fn walk(n: &Node, out: &mut Vec<u32>) {
                match n {
                    Node::Global(g) => out.push(*g),
                    Node::MakeClosure { lam, .. } => walk(&lam.body, out),
                    _ => {}
                }
                n.for_each_child(&mut |c| walk(c, out));
            }
            walk(&lam.body, &mut globals);
            for p in &lam.kwparams {
                if let Some(d) = &p.default {
                    walk(d, &mut globals);
                }
            }
            for g in globals {
                if let Value::Undef = &self.globals[g as usize] {
                    let name = self.global_names[g as usize].clone();
                    let _ = self.load_stdlib_name(&name);
                }
                // a function just loaded needs what it uses too
                if let Value::Func(f) = &self.globals[g as usize] {
                    let f = *f;
                    if !funcs.contains(&f) {
                        funcs.push(f);
                    }
                    todo.extend(self.fns[f as usize].methods.iter().map(|m| m.lambda.clone()));
                }
            }
        }
    }

    #[cold]
    fn global_lazy(&mut self, g: u32) -> R {
        let name = self.global_names[g as usize].clone();
        // Main's own binding of a standard-library name, before it is assigned
        if let Some(n) = name.strip_prefix(crate::modules::SHADOW) {
            if self.modules[0].shadows.contains(n) {
                let n = n.to_string();
                let id = self.global_id(&n);
                return match &self.globals[id as usize] {
                    Value::Undef => self.global_lazy(id),
                    v => Ok(v.clone()),
                };
            }
        }
        match self.load_stdlib_name(&name) {
            Ok(true) if !matches!(self.globals[g as usize], Value::Undef) => Ok(self.globals[g as usize].clone()),
            Ok(_) => Err(self.undef_global(g)),
            Err(e) => Err(e.into()),
        }
    }

    /// Call the function bound to global `name` (a function defined in Tuar or a builtin).
    pub fn call_global(&mut self, name: &str, args: &mut Vec<Value>) -> R {
        self.call_global_kw(name, args, &[])
    }

    pub fn call_global_kw(&mut self, name: &str, args: &mut Vec<Value>, kw: &[(Sym, Value)]) -> R {
        match self.global_value(name) {
            Some(Value::Func(f)) => {
                let f = *f;
                self.call_fid(f, args, kw, None)
            }
            _ => Err(self.err(format!("UndefVarError: `{name}` not defined"))),
        }
    }

    /// Does function `name` (if defined) have a method for these argument types?
    pub fn has_method(&mut self, name: &str, tys: &[Type]) -> bool {
        match self.global_value(name) {
            Some(Value::Func(f)) => {
                let f = *f;
                self.dispatch_types(f, tys).is_some()
            }
            _ => false,
        }
    }

    fn undef_global(&self, g: u32) -> Ctrl {
        let name = &self.global_names[g as usize];
        let name = name.strip_prefix(crate::modules::SHADOW).unwrap_or(name);
        self.err(format!("UndefVarError: `{name}` not defined"))
    }

    // ------------------------------------------------------------------------------ eval

    /// Evaluate a node. The common node kinds are handled here with a small stack frame (this
    /// function recurses for every node); everything else is in `eval_cold`.
    pub fn eval(&mut self, n: &Node) -> R {
        match n {
            Node::Const(v) => Ok(v.clone()),
            Node::Local(s) => {
                let v = &self.stack[self.base + *s as usize];
                if let Value::Undef = v {
                    return Err(self.undef_local());
                }
                Ok(v.clone())
            }
            Node::SetLocal(s, v) => {
                let x = self.eval(v)?;
                set_scalar(&mut self.stack[self.base + *s as usize], x.clone());
                Ok(x)
            }
            Node::Global(g) => {
                let v = &self.globals[*g as usize];
                if let Value::Undef = v {
                    return self.global_lazy(*g);
                }
                Ok(v.clone())
            }
            Node::Line(l) => {
                self.line = *l;
                Ok(Value::Nothing)
            }
            Node::Block(ns) => {
                // each statement value is dropped before the next statement runs (so an array
                // assigned by one statement is still uniquely referenced in the next)
                let Some((last, init)) = ns.split_last() else { return Ok(Value::Nothing) };
                for x in init {
                    self.eval(x)?;
                }
                self.eval(last)
            }
            Node::If(c, t, e) => {
                if self.cond(c)? {
                    self.eval(t)
                } else {
                    self.eval(e)
                }
            }
            Node::And(a, b) => {
                if !self.cond(a)? {
                    return Ok(Value::Bool(false));
                }
                self.eval(b)
            }
            Node::Or(a, b) => {
                if self.cond(a)? {
                    return Ok(Value::Bool(true));
                }
                self.eval(b)
            }
            Node::Bin(op, fid, a, b) => {
                let x = self.eval(a)?;
                let y = self.eval(b)?;
                if let Some(v) = bin_fast(*op, &x, &y) {
                    return Ok(v);
                }
                self.binop(*op, *fid, x, y)
            }
            Node::Return(v) => {
                let x = self.eval(v)?;
                Err(Ctrl::Return(x))
            }
            Node::ForRange { slot, start, step, stop, body } => self.for_range(*slot, start, step.as_deref(), stop, body),
            Node::While(c, body) => self.eval_while(c, body),
            Node::Call { f, args, kw, cache } => self.eval_call(f, args, kw, cache),
            Node::Index(base, idx) => self.eval_index(base, idx),
            Node::SetIndex { target, idx, val, broadcast } => self.eval_setindex(*target, idx, val, *broadcast),
            Node::GetField(obj, field, cache) => self.eval_getfield(obj, field, cache),
            _ => self.eval_cold(n),
        }
    }

    #[cold]
    #[inline(never)]
    fn undef_local(&self) -> Ctrl {
        self.err("UndefVarError: local variable used before assignment")
    }

    #[inline(never)]
    fn eval_while(&mut self, c: &Node, body: &Node) -> R {
        while self.cond(c)? {
            self.poll_interrupt()?;
            match self.eval(body) {
                Ok(_) | Err(Ctrl::Continue) => {}
                Err(Ctrl::Break) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(Value::Nothing)
    }

    /// A call site: arguments are evaluated into a recycled vector (no allocation per call).
    #[inline(never)]
    fn eval_call(&mut self, f: &Node, args: &[Arg], kw: &[(Sym, Node)], cache: &CallCache) -> R {
        let fv = self.eval(f)?;
        let mut argv = self.argpool.pop().unwrap_or_default();
        for a in args {
            match self.eval(&a.node) {
                Ok(v) if !a.splat => argv.push(v),
                Ok(v) => self.splat_into(v, &mut argv)?,
                Err(e) => {
                    self.recycle_args(argv);
                    return Err(e);
                }
            }
        }
        let kwv = if kw.is_empty() { Vec::new() } else { self.eval_kw(kw)? };
        let r = self.call_value_cached(&fv, &mut argv, &kwv, Some(cache));
        self.recycle_args(argv);
        r
    }

    #[inline]
    fn recycle_args(&mut self, mut v: Vec<Value>) {
        if v.capacity() > 0 && v.capacity() <= 64 && self.argpool.len() < 64 {
            v.clear();
            self.argpool.push(v);
        }
    }

    #[inline(never)]
    fn eval_index(&mut self, base: &Node, idx: &[Node]) -> R {
        let is_struct = |it: &Self, s: u32| matches!(it.stack[it.base + s as usize], Value::Struct(_) | Value::MStruct(_) | Value::Foreign(_) | Value::Dict(_) | Value::Cell(_) | Value::Pair(_) | Value::Type(_));
        if let Node::Local(s) = *base
            && !is_struct(self, s)
        {
            if let [i] = idx {
                let i = self.eval(i)?;
                let b = &self.stack[self.base + s as usize];
                if let (Value::Arr(a), Value::Int(k)) = (b, &i) {
                    if *k >= 1 && uz(*k) <= a.len() {
                        return Ok(a.get(uz(*k) - 1));
                    }
                }
                if let Some(iv) = self.cartesian(b, std::slice::from_ref(&i)) {
                    return self.getindex_of(b, &iv);
                }
                return self.getindex_of(b, std::slice::from_ref(&i));
            }
            let mut iv = Vec::with_capacity(idx.len());
            for x in idx {
                iv.push(self.eval(x)?);
            }
            self.colon_indices(&mut iv);
            let b = &self.stack[self.base + s as usize];
            if let Some(iv) = self.cartesian(b, &iv) {
                return self.getindex_of(b, &iv);
            }
            return self.getindex_of(b, &iv);
        }
        let b = self.eval(base)?;
        let mut iv = Vec::with_capacity(idx.len());
        for x in idx {
            iv.push(self.eval(x)?);
        }
        self.getindex_value(&b, iv)
    }

    #[inline(never)]
    fn eval_setindex(&mut self, target: LValue, idx: &[Node], val: &Node, broadcast: bool) -> R {
        let v = self.eval(val)?;
        let is_struct = matches!(self.lv_slot(target), Value::Struct(_) | Value::MStruct(_) | Value::Dict(_) | Value::Cell(_));
        if let [i] = idx
            && !is_struct
        {
            let i = self.eval(i)?;
            let line = self.line;
            if is_cartesian(&i) {
                let b = self.lv_slot(target).clone();
                if let Some(iv) = self.cartesian(&b, std::slice::from_ref(&i)) {
                    drop(b);
                    let slot = self.lv_slot(target);
                    crate::index::setindex(slot, &iv, v.clone(), broadcast).map_err(|m| Ctrl::Err(Box::new(TuarError::new(m, line))))?;
                    return Ok(v);
                }
            }
            let slot = self.lv_slot(target);
            crate::index::setindex(slot, std::slice::from_ref(&i), v.clone(), broadcast).map_err(|m| Ctrl::Err(Box::new(TuarError::new(m, line))))?;
            return Ok(v);
        }
        let mut iv = Vec::with_capacity(idx.len());
        for x in idx {
            iv.push(self.eval(x)?);
        }
        let line = self.line;
        let slot = self.lv_slot(target);
        if let (Value::Dict(_) | Value::Cell(_), false) = (&*slot, broadcast) {
            // (no user code runs: the variable may be moved out)
            let mut x = std::mem::replace(slot, Value::Nothing);
            let r = self.set_index_value(&mut x, iv, v.clone(), false);
            *self.lv_slot(target) = x;
            r?;
            return Ok(v);
        }
        if let (Value::Struct(_) | Value::MStruct(_), false) = (&*slot, broadcast) {
            // (a local is moved out meanwhile, so that its arrays stay unique)
            let mut obj = match target {
                LValue::Local(_) => std::mem::replace(slot, Value::Nothing),
                LValue::Global(_) => slot.clone(),
            };
            let r = self.setindex_struct(&mut obj, iv, v.clone());
            match target {
                LValue::Local(_) => *self.lv_slot(target) = obj,
                LValue::Global(_) if r.is_ok() => self.assign(target, obj)?,
                _ => {}
            }
            r?;
            return Ok(v);
        }
        // `A[I, J] = S`, `A .= S` with an array of the program's or library's own type (a sparse
        // or triangular matrix): its values
        let vals = match &v {
            Value::Struct(_) | Value::MStruct(_) if matches!(slot, Value::Arr(_)) && (broadcast || iv.iter().any(|i| !matches!(i, Value::Int(_)))) => self.array_like_values(&v)?,
            _ => None,
        };
        if iv.iter().any(is_cartesian) {
            let b = self.lv_slot(target).clone();
            if let Some(x) = self.cartesian(&b, &iv) {
                iv = x;
            }
        }
        let slot = self.lv_slot(target);
        crate::index::setindex(slot, &iv, vals.unwrap_or_else(|| v.clone()), broadcast).map_err(|m| Ctrl::Err(Box::new(TuarError::new(m, line))))?;
        Ok(v)
    }

    /// `x[i...] = v` on a struct: `setindex!(x, v, i...)`, in-out (`x` takes its result).
    fn setindex_struct(&mut self, x: &mut Value, idx: Vec<Value>, v: Value) -> Result<(), Ctrl> {
        let fid = match self.global_value("setindex!") {
            Some(Value::Func(f)) => *f,
            _ => return Err(self.err("no setindex! method")),
        };
        let mut args = vec![std::mem::replace(x, Value::Nothing), v];
        args.extend(idx);
        self.colon_values(&mut args[2..]);
        let r = self.call_fid(fid, &mut args, &[], None);
        if let Some(y) = args.into_iter().next() {
            *x = y;
        }
        r.map(|_| ())
    }

    /// `x[i...]` for any indexable value.
    pub fn getindex_value(&mut self, b: &Value, iv: Vec<Value>) -> R {
        match b {
            Value::Foreign(_) => {
                let mut args = vec![b.clone()];
                args.extend(iv);
                crate::foreign::fallback(self, "getindex", &args, &[]).unwrap_or_else(|| Err(self.err("cannot index a foreign object: no interop runtime is loaded")))
            }
            Value::Struct(_) | Value::MStruct(_) => {
                let fid = self.builtin_fid("getindex");
                let mut args = vec![b.clone()];
                args.extend(iv);
                // `x[2:3]`, `x[[1, 3]]`, `x[:]` on the program's own `AbstractArray` with no method for
                // them: Julia's generic `getindex`, on its elements (only integer indices reach its own)
                if self.is_array_like(b) && args[1..].iter().any(|i| !matches!(i, Value::Int(_) | Value::Fix(..))) && self.dispatch(fid, &args) == NO_METHOD {
                    if let Some(a) = self.array_like_values(b)? {
                        return self.getindex_value(&a, args.split_off(1));
                    }
                }
                self.colon_values(&mut args[1..]);
                self.call_fid(fid, &mut args, &[], None)
            }
            // `T[a, b]` where `T` is a variable
            Value::Type(t) => crate::builtins::typed_vector(self, &t.clone(), iv),
            Value::Dict(d) => crate::dict::dict_get(self, d, &iv),
            Value::Cell(c) if iv.is_empty() => {
                let v = crate::value::cell_get(c);
                if let Value::Undef = v {
                    return Err(self.err("UndefRefError: access to undefined reference"));
                }
                Ok(v)
            }
            Value::Pair(p) => match iv[..] {
                [Value::Int(1)] => Ok(p.0.clone()),
                [Value::Int(2)] => Ok(p.1.clone()),
                _ => Err(self.err("BoundsError: attempt to access Pair at an index other than 1 or 2")),
            },
            _ => {
                let mut iv = iv;
                self.colon_indices(&mut iv);
                if let Some(x) = self.cartesian(b, &iv) {
                    iv = x;
                }
                self.getindex_of(b, &iv)
            }
        }
    }

    /// The other way: a literal `:` index as methods for a program's own types see it, `(:)`, whose
    /// type is `Colon`.
    fn colon_values(&mut self, iv: &mut [Value]) {
        for v in iv.iter_mut() {
            if matches!(v, Value::Sym(s) if &**s == ":") {
                *v = Value::Func(self.builtin_fid(":"));
            }
        }
    }

    /// `(:)` passed as a value (`I = (:, 2); A[I...]`, `view(A, :, j)`) indexes like a literal `:`.
    fn colon_indices(&mut self, iv: &mut [Value]) {
        if iv.iter().any(|v| matches!(v, Value::Func(_))) {
            let colon = self.builtin_fid(":");
            for v in iv.iter_mut() {
                if matches!(v, Value::Func(f) if *f == colon) {
                    *v = Value::Sym(Rc::from(":"));
                }
            }
        }
    }

    // ------------------------------------------------------------------ nested assignment

    /// `Node::SetPath`: evaluate the values and indices, move the root variable's value out, modify
    /// it, put it back.
    #[inline(never)]
    fn eval_set_path(&mut self, root: &PathRoot, steps: &[PathStep], op: &PathOp) -> R {
        let r = self.eval_set_path_inner(root, steps, op)?;
        if let PathOp::Call { f, after, .. } = op {
            if !after.is_empty() {
                let fv = self.eval(f)?;
                let mask = self.inout_mask_of(&fv);
                for (pos, n) in after {
                    if mask >> pos & 1 != 0 {
                        self.eval(n)?;
                    }
                }
            }
        }
        Ok(r)
    }

    fn eval_set_path_inner(&mut self, root: &PathRoot, steps: &[PathStep], op: &PathOp) -> R {
        let mut act = match op {
            PathOp::Index { val, .. } => Act::Index(Vec::new(), self.eval(val)?, matches!(op, PathOp::Index { broadcast: true, .. })),
            PathOp::Field { field, val } => Act::Field(field.clone(), self.eval(val)?),
            PathOp::Broadcast { val } => Act::Broadcast(self.eval(val)?),
            PathOp::Call { f, rest, kw, places, .. } => {
                let fv = self.eval(f)?;
                let mask = self.inout_mask_of(&fv);
                let mut args = vec![Value::Nothing];
                for (k, a) in rest.iter().enumerate() {
                    let pos = k as u32 + 1;
                    if !a.splat && pos < 64 && mask >> pos & 1 != 0 && places.iter().any(|p| p.pos == pos) {
                        args.push(Value::Nothing);
                        continue;
                    }
                    let v = self.eval(&a.node)?;
                    if a.splat {
                        self.splat_into(v, &mut args)?;
                    } else {
                        args.push(v);
                    }
                }
                let kw = self.eval_kw(kw)?;
                self.inout_exclusive(&fv, places, mask)?;
                // user code may look at the container being modified: it then gets a copy of the
                // element instead of the element itself
                let is_fn = |v: &Value| matches!(v, Value::Func(_) | Value::Closure(_));
                let plain = matches!(fv, Value::Func(f) if self.fns[f as usize].methods.is_empty()) && !args.iter().any(is_fn) && !kw.iter().any(|(_, v)| is_fn(v));
                Act::Call(fv, args, kw, plain, places.clone(), mask)
            }
            PathOp::Replace { val } => Act::Replace(self.eval(val)?),
        };
        let mut sv = Vec::with_capacity(steps.len());
        for s in steps {
            sv.push(match s {
                PathStep::Field(f) => Step::Field(f.clone()),
                PathStep::Index(ns) => Step::Index(self.eval_all(ns)?, false),
                PathStep::View(ns) => Step::Index(self.eval_all(ns)?, true),
            });
        }
        if let (PathOp::Index { idx, .. }, Act::Index(iv, ..)) = (op, &mut act) {
            *iv = self.eval_all(idx)?;
        }
        match root {
            PathRoot::Var(lv) => {
                if let Value::Undef = self.lv_slot(*lv) {
                    match lv {
                        LValue::Global(g) => drop(self.global_lazy(*g)?),
                        LValue::Local(_) => return Err(self.undef_local()),
                    }
                }
                let slot = self.lv_slot(*lv);
                // shared objects are modified in place (and user code may read the variable)
                if matches!(slot, Value::MStruct(_) | Value::Cell(_) | Value::Foreign(_)) {
                    let mut cur = slot.clone();
                    return self.modify(&mut cur, &sv, &mut act);
                }
                let mut cur = std::mem::replace(slot, Value::Nothing);
                if let (LValue::Local(s), Some(lam)) = (lv, &self.cur_lam) {
                    if lam.field_suspects.contains(s) {
                        let lam = lam.clone();
                        let fields: Vec<&str> = sv.iter().map_while(|st| if let Step::Field(f) = st { Some(&**f) } else { None }).collect();
                        let more = fields.len() < sv.len();
                        crate::warn::lost_field_write(self, &lam, *s, &cur, &fields, more);
                    }
                }
                let r = self.modify(&mut cur, &sv, &mut act);
                *self.lv_slot(*lv) = cur;
                r
            }
            PathRoot::Value(n, name) => {
                let mut cur = self.eval(n)?;
                let before = cur.clone();
                let r = self.modify(&mut cur, &sv, &mut act)?;
                if !same_object(&before, &cur) {
                    return Err(self.err(if name.is_empty() {
                        "nested assignment needs a variable (or a field of a mutable struct) at its root: Tuar arrays are values".to_string()
                    } else if matches!(op, PathOp::Call { .. } | PathOp::Replace { .. }) {
                        format!("cannot modify `{name}` inside a closure: Tuar closures capture variables by value, so this would change only the closure's copy (return the new value, or use a `Ref`)")
                    } else {
                        format!("cannot assign into `{name}[...]` inside a closure: Tuar closures capture variables by value, so this would change only the closure's copy (return the new array instead)")
                    }));
                }
                Ok(r)
            }
        }
    }

    /// `#mpath_set(root, fields, val, idx...)` and `#mfield_set(root, fields, field, val)`:
    /// `root.f.g[idx...] = val` and `root.f.g.field = val` for a mutable struct `root` (`fields` a
    /// tuple of the field names on the way), as `SetPath` does them. Compiled code's nested
    /// assignments.
    pub(crate) fn mpath_set(&mut self, a: &[Value], field: bool) -> R {
        // (`r[] = v` of a `Ref`)
        if let ([Value::Cell(c), Value::Tuple(fs), Value::Sym(f), v], true) = (a, field)
            && fs.is_empty()
            && &**f == crate::value::REF_FIELD
        {
            crate::dict::cell_set(self, c, v.clone())?;
            return Ok(Value::Nothing);
        }
        let (root, fs) = match a {
            [r @ Value::MStruct(_), Value::Tuple(fs), ..] if a.len() >= 3 => (r, fs),
            _ => return Err(self.err("nested assignment into a value that is not a mutable struct")),
        };
        let mut sv = Vec::with_capacity(fs.len());
        for f in fs.iter() {
            let Value::Sym(f) = f else { return Err(self.err("nested assignment: a field name is not a symbol")) };
            sv.push(Step::Field(f.clone()));
        }
        let mut act = match (field, &a[2..]) {
            (true, [Value::Sym(f), v]) => Act::Field(f.clone(), v.clone()),
            (false, [v, idx @ ..]) => Act::Index(idx.to_vec(), v.clone(), false),
            _ => return Err(self.err("nested assignment: wrong arguments")),
        };
        let mut cur = root.clone();
        self.modify(&mut cur, &sv, &mut act)?;
        Ok(Value::Nothing)
    }

    fn eval_all(&mut self, ns: &[Node]) -> Result<Vec<Value>, Ctrl> {
        let mut out = Vec::with_capacity(ns.len());
        for n in ns {
            out.push(self.eval(n)?);
        }
        Ok(out)
    }

    /// Apply `act` to the place that `steps` lead to inside `cur`.
    fn modify(&mut self, cur: &mut Value, steps: &[Step], act: &mut Act) -> R {
        let Some((step, rest)) = steps.split_first() else { return self.act(cur, act) };
        // may the child be moved out while it is modified? (an in-out call may run user code)
        let movable = |v: &Value| match v {
            Value::MStruct(_) | Value::Cell(_) | Value::Foreign(_) => false,
            Value::Struct(_) => matches!(rest.first(), Some(Step::Field(_))),
            _ => !matches!(act, Act::Call(_, _, _, false, ..)),
        };
        match step {
            Step::Field(f) => {
                let def = match &*cur {
                    Value::Struct(s) => Some(s.def),
                    Value::MStruct(s) => Some(s.borrow().def),
                    _ => None,
                };
                let pos = def.and_then(|d| self.types.structs[d as usize].fields.iter().position(|x| x == f));
                match (&mut *cur, pos) {
                    (Value::MStruct(s), Some(i)) => {
                        let s = s.clone();
                        let was = crate::value::shape(&s.borrow().fields[i]);
                        let mut child = {
                            let mut b = s.borrow_mut();
                            let m = movable(&b.fields[i]);
                            if m { std::mem::replace(&mut b.fields[i], Value::Nothing) } else { b.fields[i].clone() }
                        };
                        let r = self.modify(&mut child, rest, act);
                        let def = s.borrow().def;
                        let t = &self.types.structs[def as usize].types[i];
                        if *t != Type::Any && !self.types.isa(&child, t) {
                            let t = t.clone();
                            child = crate::builtins::convert_to(self, &t, child)?;
                        }
                        crate::value::note_write(was, &child);
                        s.borrow_mut().fields[i] = child;
                        r
                    }
                    (Value::Struct(s), Some(i)) => {
                        let m = movable(&s.fields[i]);
                        let was = crate::value::shape(&s.fields[i]);
                        let sv = Rc::make_mut(s);
                        let mut child = if m { std::mem::replace(&mut sv.fields[i], Value::Nothing) } else { sv.fields[i].clone() };
                        let r = self.modify(&mut child, rest, act);
                        crate::value::note_write(was, &child);
                        if let Value::Struct(s) = cur {
                            Rc::make_mut(s).fields[i] = child;
                        }
                        r
                    }
                    (Value::NamedTuple(nt), _) if nt.0.iter().any(|k| k == f) => {
                        let i = nt.0.iter().position(|k| k == f).unwrap();
                        let was = crate::value::shape(&nt.1[i]);
                        let mut child = std::mem::replace(&mut Rc::make_mut(nt).1[i], Value::Nothing);
                        let r = self.modify(&mut child, rest, act);
                        if let Value::NamedTuple(nt) = cur {
                            { crate::value::note_write(was, &child); Rc::make_mut(nt).1[i] = child; }
                        }
                        r
                    }
                    _ => {
                        // a derived property (`df.x`): getproperty, modify, setproperty!
                        let mut child = self.getfield(cur, f)?;
                        let before = child.clone();
                        let r = self.modify(&mut child, rest, act)?;
                        if !same_object(&before, &child) {
                            drop(before);
                            self.set_field_value(cur, f, child)?;
                        }
                        Ok(r)
                    }
                }
            }
            Step::Index(idx, view) => {
                match &mut *cur {
                    Value::Arr(a) if matches!(a.data, ArrData::Any(_)) => {
                        let p = match crate::index::scalar_position(a, idx) {
                            Ok(p) => p,
                            Err(m) => return Err(self.err(m)),
                        };
                        if let Some(p) = p {
                            let ArrData::Any(d) = &mut Rc::make_mut(a).data else { unreachable!() };
                            let mut child = if movable(&d[p]) { std::mem::replace(&mut d[p], Value::Nothing) } else { d[p].clone() };
                            let r = self.modify(&mut child, rest, act);
                            if let Value::Arr(a) = cur {
                                if let ArrData::Any(d) = &mut Rc::make_mut(a).data {
                                    d[p] = child;
                                }
                            }
                            return r;
                        }
                    }
                    Value::Tuple(t) => {
                        if let [Value::Int(i)] = idx[..] {
                            if i >= 1 && uz(i) <= t.len() {
                                let i = uz(i) - 1;
                                let was = crate::value::shape(&t[i]);
                                let mut child = std::mem::replace(&mut Rc::make_mut(t)[i], Value::Nothing);
                                let r = self.modify(&mut child, rest, act);
                                if let Value::Tuple(t) = cur {
                                    { crate::value::note_write(was, &child); Rc::make_mut(t)[i] = child; }
                                }
                                return r;
                            }
                        }
                    }
                    // `nt[:a][i] = v` is `nt.a[i] = v`
                    Value::NamedTuple(nt) => {
                        let pos = match &idx[..] {
                            [Value::Sym(k)] => nt.0.iter().position(|x| x == k),
                            [Value::Int(i)] if *i >= 1 && uz(*i) <= nt.1.len() => Some(uz(*i) - 1),
                            _ => None,
                        };
                        if let Some(i) = pos {
                            let was = crate::value::shape(&nt.1[i]);
                        let mut child = std::mem::replace(&mut Rc::make_mut(nt).1[i], Value::Nothing);
                            let r = self.modify(&mut child, rest, act);
                            if let Value::NamedTuple(nt) = cur {
                                { crate::value::note_write(was, &child); Rc::make_mut(nt).1[i] = child; }
                            }
                            return r;
                        }
                    }
                    Value::Dict(d) => {
                        if let [k] = &idx[..] {
                            let Some(p) = d.find(k) else { return Err(crate::dict::key_error(self, k)) };
                            let mut child = {
                                let d = Rc::make_mut(d);
                                if movable(d.val_at(p)) { std::mem::replace(d.val_at_mut(p), Value::Nothing) } else { d.val_at(p).clone() }
                            };
                            let r = self.modify(&mut child, rest, act);
                            if let Value::Dict(d) = cur {
                                // (found again: the modification cannot have moved it)
                                *Rc::make_mut(d).val_at_mut(p) = child;
                            }
                            return r;
                        }
                    }
                    Value::Cell(c) if idx.is_empty() => {
                        let c = c.clone();
                        let (was, mut child) = {
                            let mut b = c.borrow_mut();
                            let m = movable(&b.fields[0]);
                            (crate::value::shape(&b.fields[0]), if m { std::mem::replace(&mut b.fields[0], Value::Nothing) } else { b.fields[0].clone() })
                        };
                        let r = self.modify(&mut child, rest, act);
                        crate::value::note_write(was, &child);
                        c.borrow_mut().fields[0] = child;
                        return r;
                    }
                    _ => {}
                }
                // a slice, or a struct with its own `getindex`
                let mut child = self.getindex_value(cur, idx.clone())?;
                let is_struct = matches!(cur, Value::Struct(_) | Value::MStruct(_));
                if !*view && !is_struct {
                    // `sort!(x[2:3])` changes the slice, not `x`, as in Julia
                    return self.modify(&mut child, rest, act);
                }
                let before = child.clone();
                let r = self.modify(&mut child, rest, act)?;
                if !same_object(&before, &child) {
                    drop(before);
                    self.set_index_value(cur, idx.clone(), child, false)?;
                }
                Ok(r)
            }
        }
    }

    fn act(&mut self, cur: &mut Value, act: &mut Act) -> R {
        match act {
            Act::Index(idx, v, broadcast) => {
                self.set_index_value(cur, std::mem::take(idx), v.clone(), *broadcast)?;
                Ok(v.clone())
            }
            Act::Field(f, v) => {
                self.set_field_value(cur, f, v.clone())?;
                Ok(v.clone())
            }
            Act::Broadcast(v) => {
                let vals = match v {
                    Value::Struct(_) | Value::MStruct(_) if matches!(cur, Value::Arr(_)) => self.array_like_values(v)?,
                    _ => None,
                };
                crate::index::broadcast_assign(cur, vals.unwrap_or_else(|| v.clone())).map_err(|m| self.err(m))?;
                Ok(cur.clone())
            }
            Act::Call(f, args, kw, _, places, mask) => {
                let mask = *mask;
                let moved = |p: &InoutPlace| p.pos > 0 && p.pos < 64 && mask >> p.pos & 1 != 0;
                let ps: Vec<InoutPlace> = places.iter().filter(|p| moved(p)).cloned().collect();
                for p in &ps {
                    match self.take_place(p.lv) {
                        Ok(v) => args[p.pos as usize] = v,
                        Err(e) => {
                            for q in &ps {
                                if q.pos == p.pos {
                                    break;
                                }
                                let v = std::mem::replace(&mut args[q.pos as usize], Value::Nothing);
                                *self.lv_slot(q.lv) = v;
                            }
                            return Err(e);
                        }
                    }
                }
                args[0] = std::mem::replace(cur, Value::Nothing);
                let f = f.clone();
                let r = self.call_inout(&f, args, kw, mask);
                if !args.is_empty() {
                    *cur = std::mem::replace(&mut args[0], Value::Nothing);
                }
                for p in &ps {
                    if let Some(v) = args.get_mut(p.pos as usize) {
                        let v = std::mem::replace(v, Value::Nothing);
                        *self.lv_slot(p.lv) = v;
                    }
                }
                r
            }
            Act::Replace(v) => {
                *cur = std::mem::replace(v, Value::Nothing);
                Ok(Value::Nothing)
            }
        }
    }

    /// Move a variable's value out for an in-out call.
    pub(crate) fn take_place(&mut self, lv: LValue) -> R {
        let cur = std::mem::replace(self.lv_slot(lv), Value::Nothing);
        if let Value::Undef = cur {
            *self.lv_slot(lv) = cur;
            if let LValue::Global(g) = lv {
                if let Ok(v) = self.global_lazy(g) {
                    let _ = v;
                    return Ok(std::mem::replace(self.lv_slot(lv), Value::Nothing));
                }
            }
            let name = match lv {
                LValue::Global(g) => format!("`{}`", self.global_names[g as usize]),
                LValue::Local(_) => "variable passed to a `!` function".into(),
            };
            return Err(self.err(format!("UndefVarError: {name} not defined")));
        }
        Ok(cur)
    }

    /// Are two parts of one variable certainly different places: elements of an array or `Dict` at
    /// different integer indices (`axs[1]` and `axs[2]`), or different fields of a struct? A type
    /// with its own `getindex` or `getproperty` may map both to one place, so there it is not.
    /// Only asked about calls that would otherwise be an error.
    fn disjoint_places(&mut self, p: &InoutPlace, q: &InoutPlace) -> bool {
        let Some(lv) = p.root else { return false };
        let mut cur = self.lv_slot(lv).clone();
        for (a, b) in p.path.iter().zip(q.path.iter()) {
            match (a, b) {
                (PathKey::Field(x), PathKey::Field(y)) => {
                    let (def, fields) = match &cur {
                        Value::Struct(s) => (s.def, s.fields.clone()),
                        Value::MStruct(s) => (s.borrow().def, s.borrow().fields.clone()),
                        _ => return false,
                    };
                    let pos = |f: &Sym| self.types.structs[def as usize].fields.iter().position(|n| n == f);
                    let (Some(i), Some(j)) = (pos(x), pos(y)) else { return false };
                    if self.has_method("getproperty", &[type_of_simple(&cur), Type::Symbol]) {
                        return false;
                    }
                    if i != j {
                        return true;
                    }
                    cur = fields[i].clone();
                }
                (PathKey::Index(x), PathKey::Index(y)) if x.len() == y.len() && matches!(cur, Value::Arr(_) | Value::Dict(_)) => {
                    let int = |k: &KeyIndex| match k {
                        KeyIndex::Int(i) => Some(*i),
                        KeyIndex::Var(LValue::Local(s)) => if let Value::Int(i) = self.stack[self.base + *s as usize] { Some(i) } else { None },
                        KeyIndex::Var(LValue::Global(g)) => if let Value::Int(i) = self.globals[*g as usize] { Some(i) } else { None },
                        KeyIndex::Unknown => None,
                    };
                    let Some(i) = x.iter().map(int).collect::<Option<Vec<i64>>>() else { return false };
                    let Some(j) = y.iter().map(int).collect::<Option<Vec<i64>>>() else { return false };
                    if i != j {
                        return true;
                    }
                    match self.getindex_value(&cur, i.into_iter().map(Value::Int).collect()) {
                        Ok(v) => cur = v,
                        Err(_) => return false,
                    }
                }
                _ => return false,
            }
        }
        false
    }

    /// No place may be in two in-out arguments of one call (Julia would alias them; Tuar's in-out
    /// arguments are each the caller's own).
    fn inout_exclusive(&mut self, f: &Value, places: &[InoutPlace], mask: u64) -> Result<(), Ctrl> {
        if mask & (mask - 1) == 0 {
            return Ok(());
        }
        let ps: Vec<&InoutPlace> = places.iter().filter(|p| p.pos < 64 && mask >> p.pos & 1 != 0 && p.root.is_some()).collect();
        for (i, p) in ps.iter().enumerate() {
            if let Some(q) = ps[..i].iter().find(|q| q.root == p.root && !self.disjoint_places(q, p)) {
                let name = p.name.clone();
                let fname = match f {
                    Value::Func(fid) => self.fns[*fid as usize].name.to_string(),
                    Value::Closure(c) => c.lambda.name.to_string(),
                    _ => "the function".into(),
                };
                return Err(self.err(format!(
                    "`{name}` is passed to two in-out arguments of `{fname}` ({} and {}): each in-out argument must be a different variable (pass a copy to one of them)",
                    q.pos + 1,
                    p.pos + 1
                )));
            }
        }
        Ok(())
    }

    /// `x[i...] = v` (or `.= v`) where `x` is in `slot`.
    pub fn set_index_value(&mut self, slot: &mut Value, idx: Vec<Value>, v: Value, broadcast: bool) -> Result<(), Ctrl> {
        match slot {
            Value::Struct(_) | Value::MStruct(_) if !broadcast => self.setindex_struct(slot, idx, v),
            Value::Dict(d) => crate::dict::dict_set(self, d, &idx, v),
            Value::Cell(c) if idx.is_empty() => crate::dict::cell_set(self, &c.clone(), v),
            _ => {
                let idx = self.cartesian(slot, &idx).unwrap_or(idx);
                crate::index::setindex(slot, &idx, v, broadcast).map_err(|m| self.err(m))
            }
        }
    }

    /// The indices `iv` into the array `b` with every `CartesianIndex` written out, and an array of
    /// them (`A[findall(A .> 0)]`) as positions (`None`: there are none, or one is out of bounds).
    fn cartesian(&self, b: &Value, iv: &[Value]) -> Option<Vec<Value>> {
        if !iv.iter().any(is_cartesian) {
            return None;
        }
        let at = |v: &Value| -> Option<Vec<i64>> {
            let Value::Struct(s) = v else { return None };
            if &*self.types.structs[s.def as usize].name != "CartesianIndex" {
                return None;
            }
            let Value::Tuple(t) = s.fields.first()? else { return None };
            t.iter().map(|x| x.as_i64()).collect()
        };
        if let ([Value::Arr(ix)], Value::Arr(a)) = (iv, b) {
            let mut pos = Vec::with_capacity(ix.len());
            for k in 0..ix.len() {
                let c = at(&ix.get(k))?;
                if c.len() != a.dims.len() {
                    return None;
                }
                let (mut p, mut stride) = (0, 1);
                for (i, d) in c.iter().zip(a.dims.iter()) {
                    if *i < 1 || *i > *d as i64 {
                        return None;
                    }
                    p += (i - 1) * stride;
                    stride *= *d as i64;
                }
                pos.push(p + 1);
            }
            let data = crate::value::ArrData::I64(pos);
            return Some(vec![Value::arr(Array { dims: ix.dims.clone(), data })]);
        }
        let mut out = Vec::with_capacity(iv.len() + 1);
        for v in iv {
            match at(v) {
                Some(c) => out.extend(c.into_iter().map(Value::Int)),
                None => out.push(v.clone()),
            }
        }
        Some(out)
    }

    /// `x.f = v` where `x` is in `slot`.
    fn set_field_value(&mut self, slot: &mut Value, field: &Sym, v: Value) -> Result<(), Ctrl> {
        if let Some(r) = self.setproperty_hook(slot, field, &v) {
            let (_, x) = r?;
            if let Some(x) = x {
                *slot = x;
            }
            return Ok(());
        }
        self.set_field(slot, field, v).map(|_| ())
    }

    /// `x.f`, with an inline cache of the field position for structs.
    #[inline(never)]
    fn eval_getfield(&mut self, obj: &Node, field: &Sym, cache: &Cell<u64>) -> R {
        let o = self.eval(obj)?;
        if let Value::Struct(s) = &o {
            let c = cache.get();
            if c >> 32 == s.def as u64 + 1 {
                return Ok(s.fields[(c & 0xffff_ffff) as usize].clone());
            }
            if let Some(i) = self.types.structs[s.def as usize].fields.iter().position(|f| f == field) {
                cache.set(((s.def as u64 + 1) << 32) | i as u64);
                return Ok(s.fields[i].clone());
            }
        }
        self.getfield(&o, field)
    }

    #[inline(never)]
    fn eval_cold(&mut self, n: &Node) -> R {
        match n {
            Node::SetGlobal(g, v) => {
                let x = self.eval(v)?;
                self.assign(LValue::Global(*g), x.clone())?;
                Ok(x)
            }
            Node::Not(a) => {
                let v = self.eval(a)?;
                match v {
                    Value::Bool(b) => Ok(Value::Bool(!b)),
                    other => {
                        let fid = self.builtin_fid("!");
                        self.call_fid(fid, &mut vec![other], &[], None)
                    }
                }
            }
            Node::ForIter { pat, iter, body } => {
                let it = self.eval(iter)?;
                if matches!(it, Value::Struct(_) | Value::MStruct(_)) && self.has_iterate(&it) {
                    // a user-defined iterator, one element at a time
                    let mut next = self.iterate(&it, None)?;
                    while let Some((x, state)) = next {
                        self.poll_interrupt()?;
                        self.bind_pattern(pat, x)?;
                        match self.eval(body) {
                            Ok(_) | Err(Ctrl::Continue) => {}
                            Err(Ctrl::Break) => break,
                            Err(e) => return Err(e),
                        }
                        next = self.iterate(&it, Some(state))?;
                    }
                    return Ok(Value::Nothing);
                }
                let items = self.iter_source(it)?;
                let n = items.len();
                for i in 0..n {
                    self.poll_interrupt()?;
                    let x = items.get(i);
                    self.bind_pattern(pat, x)?;
                    match self.eval(body) {
                        Ok(_) | Err(Ctrl::Continue) => {}
                        Err(Ctrl::Break) => break,
                        Err(e) => return Err(e),
                    }
                }
                Ok(Value::Nothing)
            }
            Node::Break => Err(Ctrl::Break),
            Node::Continue => Err(Ctrl::Continue),
            Node::Neg(fid, a) => match self.eval(a)? {
                Value::Int(i) => Ok(Value::Int(i.wrapping_neg())),
                Value::Float(x) => Ok(Value::Float(-x)),
                other => self.call_fid(*fid, &mut vec![other], &[], None),
            },
            Node::CallInout { f, args, kw, places, after } => {
                let fv = self.eval(f)?;
                let mask = self.inout_mask_of(&fv);
                let moved = |p: &InoutPlace| p.pos < 64 && mask >> p.pos & 1 != 0;
                let mut argv = Vec::with_capacity(args.len());
                for (k, a) in args.iter().enumerate() {
                    if !a.splat && places.iter().any(|p| p.pos as usize == k && moved(p)) {
                        argv.push(Value::Nothing);
                        continue;
                    }
                    let v = self.eval(&a.node)?;
                    if a.splat {
                        self.splat_into(v, &mut argv)?;
                    } else {
                        argv.push(v);
                    }
                }
                let kwv = if kw.is_empty() { Vec::new() } else { self.eval_kw(kw)? };
                self.inout_exclusive(&fv, places, mask)?;
                for p in places.iter().filter(|p| moved(p)) {
                    argv[p.pos as usize] = self.take_place(p.lv)?;
                }
                let r = self.call_inout(&fv, &mut argv, &kwv, mask);
                for p in places.iter().filter(|p| moved(p)) {
                    if let Some(v) = argv.get_mut(p.pos as usize) {
                        let v = std::mem::replace(v, Value::Nothing);
                        *self.lv_slot(p.lv) = v;
                    }
                }
                r.and_then(|r| {
                    for (pos, n) in after {
                        if mask >> pos & 1 != 0 {
                            self.eval(n)?;
                        }
                    }
                    Ok(r)
                })
            }
            Node::Tuple(args) => Ok(Value::tuple(self.eval_args(args)?)),
            Node::NamedTuple(names, vals) => {
                let mut vs = Vec::with_capacity(vals.len());
                for v in vals {
                    vs.push(self.eval(v)?);
                }
                Ok(Value::NamedTuple(Rc::new((names.clone(), vs))))
            }
            Node::Vect(args) => {
                let vals = self.eval_args(args)?;
                let n = vals.len();
                let mut a = Array::from_values(vals, vec![n]);
                if let (0, ArrData::Any(d)) = (n, &mut a.data) {
                    // `[]` is a `Vector{Any}`, whatever is pushed into it
                    d.t = Some(Rc::new(Type::Any));
                }
                Ok(Value::arr(a))
            }
            Node::HCat(xs) => {
                let mut vals = Vec::with_capacity(xs.len());
                for x in xs {
                    vals.push(self.eval(x)?);
                }
                crate::builtins::hcat_values(self, vals)
            }
            Node::VCat(rows) => {
                let mut rv = Vec::with_capacity(rows.len());
                for r in rows {
                    let mut vals = Vec::with_capacity(r.len());
                    for x in r {
                        vals.push(self.eval(x)?);
                    }
                    rv.push(if vals.len() == 1 { vals.pop().unwrap() } else { crate::builtins::hcat_values(self, vals)? });
                }
                crate::builtins::vcat_values(self, rv)
            }
            Node::TypedVect(t, elts) => {
                let tv = self.eval(t)?;
                let mut vals = Vec::with_capacity(elts.len());
                for x in elts {
                    vals.push(self.eval(x)?);
                }
                match tv {
                    Value::Type(t) => crate::builtins::typed_vector(self, &t, vals),
                    _ => Err(self.err("typed array literal needs a type")),
                }
            }
            Node::Comprehension { specs, filter, body, flatten } => self.comprehension(specs, filter.as_deref(), body, *flatten),
            Node::SetField { obj, field, val, target } => {
                let o = self.eval(obj)?;
                let v = self.eval(val)?;
                if let Some(r) = self.setproperty_hook(&o, field, &v) {
                    let (_, x) = r?;
                    if let (Some(lv), Some(x)) = (target, x) {
                        self.assign(*lv, x)?;
                    }
                    return Ok(v);
                }
                self.set_field(&o, field, v)
            }
            Node::SetPath { root, steps, op } => self.eval_set_path(root, steps, op),
            Node::Release(slots, x) => {
                let r = self.eval(x);
                for s in slots {
                    self.stack[self.base + *s as usize] = Value::Undef;
                }
                r
            }
            Node::SelfClosure => Ok(self.self_closure.clone()),
            Node::SiblingClosure(g, i) => {
                let (Value::Closure(c), Some(lams)) = (&self.self_closure, g.lams.get()) else {
                    return Err(self.err("internal error: local function group used outside its members"));
                };
                Ok(Value::Closure(Rc::new(Closure::new(lams[*i as usize].clone(), c.captures.clone()))))
            }
            Node::MakeClosure { lam, captures } => {
                let mut caps = Vec::with_capacity(captures.len());
                for c in captures {
                    caps.push(self.eval(c)?);
                }
                Ok(Value::Closure(Rc::new(Closure::new(lam.clone(), caps))))
            }
            Node::StrCat(parts) => {
                let mut s = String::new();
                for p in parts {
                    let v = self.eval(p)?;
                    s.push_str(&crate::builtins::print_string(self, &v)?);
                }
                Ok(Value::str(&s))
            }
            Node::Broadcast { f, op, args, kw } => {
                let fv = self.eval(f)?;
                let mut av = Vec::with_capacity(args.len());
                for a in args {
                    av.push(self.eval(a)?);
                }
                let kwv = if kw.is_empty() { Vec::new() } else { self.eval_kw(kw)? };
                crate::broadcast::broadcast_kw(self, &fv, *op, av, &kwv)
            }
            Node::BroadcastAssign { target, val } => {
                let mut v = self.eval(val)?;
                let lv = *target;
                let line = self.line;
                if crate::gpu::used() {
                    let slot = self.lv_slot(lv).clone();
                    match (&slot, &v) {
                        (Value::Gpu(_), _) => {
                            let r = crate::gpu::builtin(self, "_bassign", &mut vec![v, slot], &[])?;
                            *self.lv_slot(lv) = r.clone();
                            return Ok(r);
                        }
                        (_, Value::Gpu(_)) => v = crate::gpu::builtin(self, "cpu", &mut vec![v.clone()], &[])?,
                        _ => {}
                    }
                }
                let vals = match &v {
                    Value::Struct(_) | Value::MStruct(_) if matches!(self.lv_slot(lv), Value::Arr(_)) => self.array_like_values(&v)?,
                    _ => None,
                };
                let slot = self.lv_slot(lv);
                crate::index::broadcast_assign(slot, vals.unwrap_or(v)).map_err(|m| Ctrl::Err(Box::new(TuarError::new(m, line))))?;
                // the value of `x .= v` is `x`
                Ok(slot.clone())
            }
            Node::Destructure { targets, val } => {
                let v = self.eval(val)?;
                let items = self.iter_source(v.clone())?;
                if items.len() < targets.len() {
                    return Err(self.err(format!("BoundsError: cannot destructure {} values into {} variables", items.len(), targets.len())));
                }
                for (i, t) in targets.iter().enumerate() {
                    self.assign(*t, items.get(i))?;
                }
                Ok(v)
            }
            Node::TypeAssert(v, t, convert) => {
                let x = self.eval(v)?;
                if self.types.isa(&x, t) {
                    return Ok(x);
                }
                if !convert {
                    let (want, got) = (self.types.type_name(t), self.type_name_of(&x));
                    return Err(self.err(format!("TypeError: in typeassert, expected {want}, got a value of type {got}")));
                }
                crate::builtins::convert_to(self, t, x)
            }
            Node::Try { body, var, catch, finally } => {
                let r = self.eval(body);
                let r = match (r, catch) {
                    (Err(Ctrl::Err(e)), Some(catch)) => {
                        self.caught.clone_from(&e.trace);
                        if self.depth == self.top_depth {
                            let file = self.file_sym();
                            self.caught.push((Rc::from("top-level scope"), self.line, file));
                        }
                        if let Some(v) = var {
                            let ev = match e.value.clone() {
                                Some(v) => v,
                                None => crate::builtins::error_value(self, &e.msg),
                            };
                            self.assign(*v, ev)?;
                        }
                        self.eval(catch)
                    }
                    (other, _) => other,
                };
                if let Some(f) = finally {
                    self.eval(f)?;
                }
                r
            }
            Node::CCall(c) => crate::ffi::call(self, c),
            Node::Measure(kind, b) => self.measure(*kind, b),
            Node::Bench { elapsed, body, setup, opts } => self.bench(*elapsed, body, setup.as_deref(), opts),
            Node::CodeIr { native, f, args } => {
                let fv = self.eval(f)?;
                let argv = self.eval_args(args)?;
                let s = self.code_ir(&fv, &argv, *native)?;
                self.write_out(&s);
                if !s.ends_with('\n') {
                    self.write_out("\n");
                }
                Ok(Value::Nothing)
            }
            Node::Assert(c, msg) => {
                if self.cond(c)? {
                    Ok(Value::Nothing)
                } else {
                    Err(self.err(msg.clone()))
                }
            }
            Node::Show(text, v) => {
                let x = self.eval(v)?;
                let s = crate::builtins::show_string(self, &x)?;
                self.write_out(&format!("{text} = {s}\n"));
                Ok(x)
            }
            Node::Const(_)
            | Node::Local(_)
            | Node::SetLocal(..)
            | Node::Global(_)
            | Node::Line(_)
            | Node::Block(_)
            | Node::If(..)
            | Node::And(..)
            | Node::Or(..)
            | Node::While(..)
            | Node::ForRange { .. }
            | Node::Return(_)
            | Node::Bin(..)
            | Node::Call { .. }
            | Node::Index(..)
            | Node::SetIndex { .. }
            | Node::GetField(..) => unreachable!("handled in eval"),
            Node::NewStruct(def, n) => {
                let mutable = self.types.structs[*def as usize].mutable;
                let mut fields = Vec::with_capacity(*n);
                for i in 0..*n {
                    let v = std::mem::replace(&mut self.stack[self.base + i], Value::Nothing);
                    let t = &self.types.structs[*def as usize].types[i];
                    if *t == Type::Any || self.types.isa(&v, t) {
                        fields.push(v);
                    } else {
                        let t = t.clone();
                        fields.push(crate::builtins::convert_to(self, &t, v)?);
                    }
                }
                let sv = StructVal { def: *def, fields };
                Ok(if mutable { Value::MStruct(Rc::new(std::cell::RefCell::new(sv))) } else { Value::Struct(Rc::new(sv)) })
            }
            Node::TypeVal(t) => Ok(Value::Type(Rc::new(t.clone()))),
        }
    }

    /// `o.field = v` for a field of a mutable struct.
    fn set_field(&mut self, o: &Value, field: &Sym, v: Value) -> R {
        match o {
            Value::MStruct(s) => {
                let def = s.borrow().def;
                let d = &self.types.structs[def as usize];
                let Some(i) = d.fields.iter().position(|f| f == field) else {
                    let name = d.name.clone();
                    return Err(self.err(format!("type {name} has no field {field}")));
                };
                let t = d.types[i].clone();
                let v = crate::builtins::convert_to(self, &t, v)?;
                let was = crate::value::shape(&s.borrow().fields[i]);
                crate::value::note_write(was, &v);
                s.borrow_mut().fields[i] = v.clone();
                Ok(v)
            }
            Value::Struct(s) => {
                let name = self.types.structs[s.def as usize].name.clone();
                Err(self.err(format!("setfield!: immutable struct of type {name} cannot be changed (use `mutable struct`, or build a new value)")))
            }
            Value::Cell(c) if &**field == "x" => {
                crate::dict::cell_set(self, c, v.clone())?;
                Ok(v)
            }
            other => {
                let t = self.type_name_of(other);
                Err(self.err(format!("cannot set field `{field}` of a value of type {t}")))
            }
        }
    }

    fn eval_kw(&mut self, kw: &[(Sym, Node)]) -> Result<Vec<(Sym, Value)>, Ctrl> {
        let mut out: Vec<(Sym, Value)> = Vec::with_capacity(kw.len());
        // `f(; a = 1, kw...)`: a name given again later takes the later value
        let set = |out: &mut Vec<(Sym, Value)>, k: Sym, v: Value| match out.iter_mut().find(|(n, _)| *n == k) {
            Some(x) => x.1 = v,
            None => out.push((k, v)),
        };
        let mut splat = false;
        for (k, n) in kw {
            if &**k == "..." {
                splat = true;
                // `f(; kw...)`: the pairs of a named tuple
                match self.eval(n)? {
                    Value::NamedTuple(nt) => nt.0.iter().zip(&nt.1).for_each(|(k, v)| set(&mut out, k.clone(), v.clone())),
                    // `f(; name => value)`
                    Value::Pair(p) if matches!(p.0, Value::Sym(_)) => {
                        let Value::Sym(k) = &p.0 else { unreachable!() };
                        set(&mut out, k.clone(), p.1.clone())
                    }
                    // `f(; pairs...)`: a vector or tuple of `:name => value`
                    other => {
                        let pairs = match &other {
                            Value::Arr(_) | Value::Tuple(_) => crate::builtins::values_of(self, &other)?,
                            _ => vec![],
                        };
                        let named = !pairs.is_empty() && pairs.iter().all(|p| matches!(p, Value::Pair(p) if matches!(p.0, Value::Sym(_))));
                        let none = matches!(&other, Value::Arr(a) if a.len() == 0) || matches!(&other, Value::Tuple(t) if t.is_empty());
                        if named || none {
                            for p in &pairs {
                                let Value::Pair(p) = p else { unreachable!() };
                                let Value::Sym(k) = &p.0 else { unreachable!() };
                                set(&mut out, k.clone(), p.1.clone());
                            }
                            continue;
                        }
                        let t = self.type_name_of(&other);
                        return Err(self.err(format!("cannot splat a value of type {t} as keyword arguments")));
                    }
                }
                continue;
            }
            let v = self.eval(n)?;
            if splat { set(&mut out, k.clone(), v) } else { out.push((k.clone(), v)) }
        }
        Ok(out)
    }

    #[inline]
    fn cond(&mut self, c: &Node) -> Result<bool, Ctrl> {
        let v = self.eval(c)?;
        if let Value::Bool(b) = v {
            // nothing to drop
            std::mem::forget(v);
            return Ok(b);
        }
        Err(self.non_boolean(&v))
    }

    #[cold]
    #[inline(never)]
    fn non_boolean(&self, v: &Value) -> Ctrl {
        let t = self.type_name_of(v);
        self.err(format!("TypeError: non-boolean ({t}) used in boolean context"))
    }

    #[inline(never)]
    fn for_range(&mut self, slot: u32, start: &Node, step: Option<&Node>, stop: &Node, body: &Node) -> R {
        let a = self.eval(start)?;
        let s = match step {
            Some(s) => Some(self.eval(s)?),
            None => None,
        };
        let b = self.eval(stop)?;
        let slot = slot as usize;
        if let (Value::Int(a), Value::Int(b)) = (&a, &b) {
            let step = match s {
                None => 1,
                Some(Value::Int(k)) => k,
                Some(other) => return self.for_generic_range(slot, Value::Int(*a), Some(other), Value::Int(*b), body),
            };
            if step == 0 {
                return Err(self.err("ArgumentError: step cannot be zero"));
            }
            let (a, b) = (*a, *b);
            let mut i = a;
            while (step > 0 && i <= b) || (step < 0 && i >= b) {
                self.poll_interrupt()?;
                set_scalar(&mut self.stack[self.base + slot], Value::Int(i));
                match self.eval(body) {
                    Ok(_) | Err(Ctrl::Continue) => {}
                    Err(Ctrl::Break) => break,
                    Err(e) => return Err(e),
                }
                i += step;
            }
            return Ok(Value::Nothing);
        }
        self.for_generic_range(slot, a, s, b, body)
    }

    fn for_generic_range(&mut self, slot: usize, a: Value, s: Option<Value>, b: Value, body: &Node) -> R {
        let fid = self.builtin_fid(":");
        let mut args = match s {
            Some(s) => vec![a, s, b],
            None => vec![a, b],
        };
        let r = self.call_fid(fid, &mut args, &[], None)?;
        let items = self.iter_source(r)?;
        for i in 0..items.len() {
            self.poll_interrupt()?;
            self.stack[self.base + slot] = items.get(i);
            match self.eval(body) {
                Ok(_) | Err(Ctrl::Continue) => {}
                Err(Ctrl::Break) => break,
                Err(e) => return Err(e),
            }
        }
        Ok(Value::Nothing)
    }

    fn bind_pattern(&mut self, p: &Pattern, v: Value) -> Result<(), Ctrl> {
        match p {
            Pattern::Slot(s) => {
                self.stack[self.base + *s as usize] = v;
                Ok(())
            }
            Pattern::Tuple(ps) => {
                let items = self.iter_source(v)?;
                if items.len() < ps.len() {
                    return Err(self.err("BoundsError: not enough values to destructure"));
                }
                for (i, q) in ps.iter().enumerate() {
                    self.bind_pattern(q, items.get(i))?;
                }
                Ok(())
            }
        }
    }

    /// Does `x` have an `iterate` method of its own?
    fn has_iterate(&mut self, x: &Value) -> bool {
        self.has_method("iterate", &[type_of_simple(x)])
    }

    /// At most `n` elements of `x` (which may be an endless iterator of the program's own).
    pub fn take_values(&mut self, x: &Value, n: usize) -> Result<Vec<Value>, Ctrl> {
        if !self.has_iterate(x) {
            return crate::builtins::values_of(self, x);
        }
        let mut out = Vec::new();
        let mut next = if n == 0 { None } else { self.iterate(x, None)? };
        while let Some((v, state)) = next {
            out.push(v);
            next = if out.len() < n { self.iterate(x, Some(state))? } else { None };
        }
        Ok(out)
    }

    /// `iterate(x[, state])`: the next element and state.
    fn iterate(&mut self, x: &Value, state: Option<Value>) -> Result<Option<(Value, Value)>, Ctrl> {
        let mut args = vec![x.clone()];
        args.extend(state);
        match self.call_global("iterate", &mut args)? {
            Value::Nothing => Ok(None),
            Value::Tuple(t) if t.len() == 2 => Ok(Some((t[0].clone(), t[1].clone()))),
            _ => Err(self.err("iterate must return `nothing` or a tuple (element, state)")),
        }
    }

    pub fn iter_source(&mut self, v: Value) -> Result<IterSource, Ctrl> {
        Ok(match v {
            Value::Dict(d) => IterSource::Vals(Rc::new(d.items())),
            Value::Pair(p) => IterSource::Vals(Rc::new(vec![p.0.clone(), p.1.clone()])),
            Value::Struct(_) | Value::MStruct(_) if self.has_iterate(&v) => {
                let mut out = Vec::new();
                let mut next = self.iterate(&v, None)?;
                while let Some((x, state)) = next {
                    self.poll_interrupt()?;
                    out.push(x);
                    next = self.iterate(&v, Some(state))?;
                }
                IterSource::Vals(Rc::new(out))
            }
            Value::Arr(a) | Value::SArr(a) => IterSource::Arr(a),
            Value::Range(r) => IterSource::Range(r),
            Value::Tuple(t) => IterSource::Vals(t),
            Value::NamedTuple(nt) => IterSource::Vals(Rc::new(nt.1.clone())),
            Value::Str(s) => IterSource::Vals(Rc::new(s.chars().map(Value::Char).collect())),
            Value::Int(_) | Value::Float(_) | Value::Bool(_) => IterSource::Vals(Rc::new(vec![v])),
            Value::Foreign(_) => {
                // iterate over the owner's `collect(x)`, converted to Tuar values
                let c = crate::foreign::fallback(self, "collect", std::slice::from_ref(&v), &[]).unwrap_or_else(|| Err(self.err("cannot iterate a foreign object: no interop runtime is loaded")))?;
                if let Value::Foreign(_) = c {
                    return Err(self.err("cannot iterate over a foreign object whose `collect` is not convertible to Tuar values"));
                }
                return self.iter_source(c);
            }
            Value::Struct(_) if self.has_method("_components", &[type_of_simple(&v)]) => {
                match self.call_global("_components", &mut vec![v])? {
                    Value::Tuple(t) => IterSource::Vals(t),
                    _ => return Err(self.err("internal error: _components must return a tuple")),
                }
            }
            other => {
                if let Some(Value::Arr(a)) = self.array_like_values(&other)? {
                    return Ok(IterSource::Arr(a));
                }
                let t = self.type_name_of(&other);
                return Err(self.err(format!("MethodError: no method matching iterate(::{t})")));
            }
        })
    }

    fn comprehension(&mut self, specs: &[(Pattern, Node)], filter: Option<&Node>, body: &Node, flatten: bool) -> R {
        let mut sources = Vec::with_capacity(specs.len());
        for (_, it) in specs {
            let v = self.eval(it)?;
            sources.push(self.iter_source(v)?);
        }
        let dims: Vec<usize> = sources.iter().map(|s| s.len()).collect();
        let total: usize = dims.iter().product();
        let mut out = Vec::with_capacity(total);
        let mut idx = vec![0usize; specs.len()];
        if total > 0 {
            'outer: loop {
                for (k, (p, _)) in specs.iter().enumerate() {
                    let x = sources[k].get(idx[k]);
                    self.bind_pattern(p, x)?;
                }
                let keep = match filter {
                    Some(f) => self.cond(f)?,
                    None => true,
                };
                if keep {
                    let v = self.eval(body)?;
                    if flatten {
                        let src = self.iter_source(v)?;
                        for k in 0..src.len() {
                            out.push(src.get(k));
                        }
                    } else {
                        out.push(v);
                    }
                }
                // first index varies fastest (column-major)
                let mut k = 0;
                loop {
                    idx[k] += 1;
                    if idx[k] < dims[k] {
                        break;
                    }
                    idx[k] = 0;
                    k += 1;
                    if k == dims.len() {
                        break 'outer;
                    }
                }
            }
        }
        // (over one array, the result has its shape)
        let shape = match &sources[..] {
            _ if filter.is_some() || flatten => vec![out.len()],
            [IterSource::Arr(a)] => a.dims.clone(),
            [_] => vec![out.len()],
            _ => dims,
        };
        Ok(Value::arr(Array::from_collected(out, shape)))
    }

    /// `x.name` for a struct without that field: `getproperty(x, :name)` if it has a method
    /// (Julia's derived properties, e.g. `cholesky(A).L`).
    fn getproperty_fallback(&mut self, o: &Value, field: &str) -> Option<R> {
        let fid = match self.global_value("getproperty") {
            Some(Value::Func(f)) => *f,
            _ => return None,
        };
        let tys = [type_of_simple(o), Type::Symbol];
        let m = self.dispatch_types(fid, &tys)?;
        // (the generic `getproperty(x, s) = getfield(x, s)` would only come back here)
        if self.fns[fid as usize].methods[m as usize].sig.first() == Some(&Type::Any) {
            return None;
        }
        Some(self.call_fid(fid, &mut vec![o.clone(), Value::Sym(Rc::from(field))], &[], None))
    }

    /// `x.name = v` for a struct without that field, or an immutable one: `setproperty!(x, :name,
    /// v)` if it has a method, called in-out (the variable `x` takes the updated value, returned
    /// second).
    fn setproperty_hook(&mut self, o: &Value, field: &str, v: &Value) -> Option<Result<(Value, Option<Value>), Ctrl>> {
        let def = match o {
            Value::Struct(s) => s.def,
            Value::MStruct(s) => s.borrow().def,
            _ => return None,
        };
        let d = &self.types.structs[def as usize];
        if d.mutable && d.fields.iter().any(|f| &**f == field) {
            return None;
        }
        let fid = match self.global_value("setproperty!") {
            Some(Value::Func(f)) => *f,
            _ => return None,
        };
        let tys = [type_of_simple(o), Type::Symbol, type_of_simple(v)];
        self.dispatch_types(fid, &tys)?;
        let mut args = vec![o.clone(), Value::Sym(Rc::from(field)), v.clone()];
        let r = self.call_fid(fid, &mut args, &[], None);
        Some(r.map(|r| (r, args.into_iter().next())))
    }

    pub fn getfield(&mut self, o: &Value, field: &str) -> R {
        match o {
            Value::Struct(s) => {
                let d = &self.types.structs[s.def as usize];
                match d.fields.iter().position(|f| &**f == field) {
                    Some(i) => Ok(s.fields[i].clone()),
                    None => {
                        let name = d.name.clone();
                        if let Some(r) = self.getproperty_fallback(o, field) {
                            return r;
                        }
                        Err(self.err(format!("type {name} has no field {field}")))
                    }
                }
            }
            Value::MStruct(s) => {
                let r = {
                    let s = s.borrow();
                    let d = &self.types.structs[s.def as usize];
                    d.fields.iter().position(|f| &**f == field).map(|i| s.fields[i].clone()).ok_or_else(|| d.name.clone())
                };
                match r {
                    Ok(v) => Ok(v),
                    Err(name) => {
                        if let Some(r) = self.getproperty_fallback(o, field) {
                            return r;
                        }
                        Err(self.err(format!("type {name} has no field {field}")))
                    }
                }
            }
            Value::Pair(p) if field == "first" => Ok(p.0.clone()),
            Value::Pair(p) if field == "second" => Ok(p.1.clone()),
            Value::Cell(c) if field == "x" => Ok(crate::value::cell_get(c)),
            Value::NamedTuple(nt) => match nt.0.iter().position(|f| &**f == field) {
                Some(i) => Ok(nt.1[i].clone()),
                None => Err(self.err(format!("type NamedTuple has no field {field}"))),
            },
            Value::Foreign(f) => match crate::foreign::hooks() {
                Some(h) => h.getproperty(self, f, field),
                None => Err(self.err("cannot access a foreign object: no interop runtime is loaded")),
            },
            Value::Range(r) => match (field, &**r) {
                ("start", Range::Int { start, .. }) => Ok(Value::Int(*start)),
                ("stop", Range::Int { stop, .. }) => Ok(Value::Int(*stop)),
                ("step", Range::Int { step, .. }) => Ok(Value::Int(*step)),
                _ => Err(self.err(format!("range has no field {field}"))),
            },
            // a module held in a variable
            Value::Sym(s) if &**s == "Main" || self.find_module(s).is_some() => {
                let m = self.find_module(s).unwrap_or(crate::modules::MAIN);
                let key = self.member_key(m, field);
                match self.global_value(&key) {
                    Some(v) => Ok(v.clone()),
                    None => Err(self.err(format!("UndefVarError: `{field}` not defined in `{s}`"))),
                }
            }
            other => {
                let t = self.type_name_of(other);
                Err(self.err(format!("type {t} has no field {field}")))
            }
        }
    }

    #[inline(never)]
    pub fn binop(&mut self, op: BinOp, fid: u32, x: Value, y: Value) -> R {
        use BinOp::*;
        match (&x, &y) {
            (Value::Int(a), Value::Int(b)) => {
                let (a, b) = (*a, *b);
                Ok(match op {
                    Add => Value::Int(a.wrapping_add(b)),
                    Sub => Value::Int(a.wrapping_sub(b)),
                    Mul => Value::Int(a.wrapping_mul(b)),
                    Div => Value::Float(a as f64 / b as f64),
                    Pow => {
                        if b < 0 {
                            if a == 1 {
                                return Ok(Value::Int(1));
                            }
                            if a == -1 {
                                return Ok(Value::Int(if b % 2 == 0 { 1 } else { -1 }));
                            }
                            return Err(self.err(neg_pow_error(b)));
                        }
                        Value::Int(a.wrapping_pow(b as u32))
                    }
                    Rem => {
                        if b == 0 {
                            return Err(self.err("DivideError: integer division error"));
                        }
                        Value::Int(a.wrapping_rem(b))
                    }
                    IntDiv => {
                        if b == 0 {
                            return Err(self.err("DivideError: integer division error"));
                        }
                        Value::Int(a.wrapping_div(b))
                    }
                    Lt => Value::Bool(a < b),
                    Le => Value::Bool(a <= b),
                    Gt => Value::Bool(a > b),
                    Ge => Value::Bool(a >= b),
                    Eq | Egal => Value::Bool(a == b),
                    Ne | NotEgal => Value::Bool(a != b),
                })
            }
            (Value::Float(a), Value::Float(b)) => self.float_op(op, *a, *b, false),
            (Value::Int(a), Value::Float(b)) => {
                if matches!(op, Egal | NotEgal) {
                    return Ok(Value::Bool(op == NotEgal));
                }
                self.float_op(op, *a as f64, *b, false)
            }
            (Value::Float(a), Value::Int(b)) => {
                if matches!(op, Egal | NotEgal) {
                    return Ok(Value::Bool(op == NotEgal));
                }
                if op == Pow {
                    return Ok(Value::Float(pow_int(*a, *b)));
                }
                self.float_op(op, *a, *b as f64, false)
            }
            _ => {
                if matches!(op, Egal | NotEgal) {
                    let same = crate::builtins::egal(&x, &y);
                    return Ok(Value::Bool(same == (op == Egal)));
                }
                if matches!(x, Value::Missing) || matches!(y, Value::Missing) {
                    return Ok(Value::Missing);
                }
                if op == Ne {
                    let eq = self.builtin_fid("==");
                    let r = self.call_fid(eq, &mut vec![x, y], &[], None)?;
                    return Ok(match r {
                        Value::Bool(b) => Value::Bool(!b),
                        other => other,
                    });
                }
                self.call_fid(fid, &mut vec![x, y], &[], None)
            }
        }
    }

    fn float_op(&mut self, op: BinOp, a: f64, b: f64, _: bool) -> R {
        use BinOp::*;
        Ok(match op {
            Add => Value::Float(a + b),
            Sub => Value::Float(a - b),
            Mul => Value::Float(a * b),
            Div => Value::Float(a / b),
            Pow => {
                if a < 0.0 && b.fract() != 0.0 && b.is_finite() {
                    return Err(self.err(format!(
                        "DomainError with {}:\nExponentiation yielding a complex result requires a complex argument.",
                        tuar_syntax::fmt::fmt_float(a)
                    )));
                }
                Value::Float(crate::jmath::pow(a, b))
            }
            Rem => Value::Float(a % b),
            IntDiv => Value::Float((a / b).trunc()),
            Lt => Value::Bool(a < b),
            Le => Value::Bool(a <= b),
            Gt => Value::Bool(a > b),
            Ge => Value::Bool(a >= b),
            Eq => Value::Bool(a == b),
            Ne => Value::Bool(a != b),
            Egal => Value::Bool(a.to_bits() == b.to_bits()),
            NotEgal => Value::Bool(a.to_bits() != b.to_bits()),
        })
    }

    /// Format an error with its Tuar stack trace, Julia style.
    pub fn format_error(&self, e: &TuarError) -> String {
        let mut s = format!("ERROR: {}", e.msg);
        let mut frames = e.trace.clone();
        if frames.is_empty() || frames.last().map(|f| &*f.0) != Some("top-level scope") {
            frames.push((Rc::from("top-level scope"), e.line, Rc::from(self.file.as_str())));
        }
        s.push_str("\nStacktrace:");
        for (k, (name, file, line)) in self.trace_rows(&frames).iter().enumerate() {
            s.push_str(&format!("\n [{}] {name}\n   @ {file}:{line}", k + 1));
        }
        s
    }

    /// Stack frames as printed: (function, file, line). Consecutive identical frames (deep
    /// recursion) are shown once, as Julia does.
    pub fn trace_rows(&self, frames: &[Frame]) -> Vec<(String, String, u32)> {
        let mut rows = Vec::new();
        let mut i = 0;
        while i < frames.len() {
            let mut n = 1;
            while i + n < frames.len() && frames[i + n] == frames[i] {
                n += 1;
            }
            let (name, line, file) = &frames[i];
            let rep = if n > 1 { format!(" (repeats {n} times)") } else { String::new() };
            let file = if !file.is_empty() {
                file.to_string()
            } else {
                self.stdlib_file_of(name, *line).map_or_else(|| self.file.to_string(), |f| format!("stdlib/{f}"))
            };
            rows.push((format!("{name}{rep}"), file, *line));
            i += n;
        }
        rows
    }

    /// The standard-library file of a stack frame: one whose loaded statement defines `name` and
    /// spans `line` (frames carry only a function name and a line).
    fn stdlib_file_of(&self, name: &str, line: u32) -> Option<&'static str> {
        STDLIB_STMTS.iter().enumerate().find_map(|(k, &(fi, start, end, first, defines, _))| {
            if !self.stmt_loaded[k] || line < first || !defines.contains(&name) {
                return None;
            }
            let (file, src, _, _) = STDLIB[fi as usize];
            let last = first + src[start as usize..end as usize].matches('\n').count() as u32;
            (line <= last).then_some(file)
        })
    }
}

/// An evaluated step of a nested place.
enum Step {
    Field(Sym),
    /// indices; write a slice back? (`@view`)
    Index(Vec<Value>, bool),
}

/// What a nested assignment does at its place.
enum Act {
    Index(Vec<Value>, Value, bool),
    Field(Sym, Value),
    Broadcast(Value),
    /// function, arguments (the place's value goes first), keywords, runs no user code, the
    /// other place arguments, the in-out set
    Call(Value, Vec<Value>, Vec<(Sym, Value)>, bool, Vec<InoutPlace>, u64),
    /// replace the value (an in-out argument's write-back)
    Replace(Value),
}

/// Is `b` still the value `a` was (nothing was replaced or updated)?
fn same_object(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Arr(x), Value::Arr(y)) => Rc::ptr_eq(x, y),
        (Value::Tuple(x), Value::Tuple(y)) => Rc::ptr_eq(x, y),
        (Value::NamedTuple(x), Value::NamedTuple(y)) => Rc::ptr_eq(x, y),
        (Value::Struct(x), Value::Struct(y)) => Rc::ptr_eq(x, y),
        (Value::Dict(x), Value::Dict(y)) => Rc::ptr_eq(x, y),
        _ => crate::builtins::egal(a, b),
    }
}

/// Store a value into a slot, skipping the (out-of-line) drop of the old value when it owns
/// nothing.
#[inline(always)]
fn set_scalar(slot: &mut Value, v: Value) {
    let old = std::mem::replace(slot, v);
    if matches!(old, Value::Undef | Value::Nothing | Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Char(_) | Value::Func(_)) {
        std::mem::forget(old);
    }
}

/// The common cases of `binop` (same results), small enough to inline into `eval`.
#[inline(always)]
fn bin_fast(op: BinOp, x: &Value, y: &Value) -> Option<Value> {
    use BinOp::*;
    match (x, y) {
        (Value::Int(a), Value::Int(b)) => {
            let (a, b) = (*a, *b);
            Some(match op {
                Add => Value::Int(a.wrapping_add(b)),
                Sub => Value::Int(a.wrapping_sub(b)),
                Mul => Value::Int(a.wrapping_mul(b)),
                Lt => Value::Bool(a < b),
                Le => Value::Bool(a <= b),
                Gt => Value::Bool(a > b),
                Ge => Value::Bool(a >= b),
                Eq | Egal => Value::Bool(a == b),
                Ne | NotEgal => Value::Bool(a != b),
                Rem if b != 0 => Value::Int(a.wrapping_rem(b)),
                _ => return None,
            })
        }
        (Value::Float(a), Value::Float(b)) => float_fast(op, *a, *b),
        (Value::Int(a), Value::Float(b)) => float_fast(op, *a as f64, *b),
        (Value::Float(a), Value::Int(b)) if op != Pow => float_fast(op, *a, *b as f64),
        _ => None,
    }
}

#[inline(always)]
fn float_fast(op: BinOp, a: f64, b: f64) -> Option<Value> {
    use BinOp::*;
    Some(match op {
        Add => Value::Float(a + b),
        Sub => Value::Float(a - b),
        Mul => Value::Float(a * b),
        Div => Value::Float(a / b),
        Lt => Value::Bool(a < b),
        Le => Value::Bool(a <= b),
        Gt => Value::Bool(a > b),
        Ge => Value::Bool(a >= b),
        Eq => Value::Bool(a == b),
        Ne => Value::Bool(a != b),
        _ => return None,
    })
}

/// Julia's `x^n` for integer n (compensated power by squaring).
/// Julia's DomainError for a computed negative power of an integer (`x^p` with `p < 0` not a literal).
pub fn neg_pow_error(p: impl std::fmt::Display) -> String {
    format!(
        "DomainError with {p}:\nCannot raise an integer x to a negative power {p}.\nMake x or {p} a float by adding a zero decimal (e.g., 2.0^{p} or 2^{p}.0 instead of 2^{p})or write 1/x^{q}, float(x)^{p}, x^float({p}) or (x//1)^{p}.",
        q = p.to_string().trim_start_matches('-')
    )
}

pub fn pow_int(x: f64, n: i64) -> f64 {
    crate::jmath::pow_int(x, n)
}

/// The `using`/`import` statements inside `e`, outside function bodies.
fn nested_imports<'e>(e: &'e Expr, out: &mut Vec<&'e Expr>) {
    let Expr::Node(h, a) = e else { return };
    match h.as_str() {
        "using" | "import" => out.push(e),
        "function" | "->" | "macro" | "module" | "quote" | "struct" | "inert" => {}
        "=" if is_method_def(&a[0]) => {}
        _ => a.iter().for_each(|x| nested_imports(x, out)),
    }
}

/// Does a top-level branch define something (so that it must run as top-level statements)?
fn has_definition(e: &Expr) -> bool {
    match e {
        Expr::Node(h, a) => match h.as_str() {
            "function" | "struct" | "abstract" | "macro" | "module" | "using" | "import" | "const" | "export" => true,
            "=" => is_method_def(&a[0]),
            "block" | "if" | "elseif" | "toplevel" => a.iter().any(has_definition),
            "macrocall" => a[1..].iter().any(has_definition) || macro_is(&a[0], "@enum"),
            _ => false,
        },
        _ => false,
    }
}

/// `@ccallable` or `Base.@ccallable` (parsed as `(. Base (inert @ccallable))`).
fn is_ccallable(m: &Expr) -> bool {
    // (and annotations that change nothing in Tuar: `@inline f(x) = ...` is a definition)
    ["@ccallable", "@inline", "@noinline", "@propagate_inbounds", "@pure", "@inbounds", "@assume_effects"].iter().any(|n| macro_is(m, n))
}

/// Is `m` the macro `name`, plain or qualified (`Base.@kwdef`)?
pub(crate) fn macro_is(m: &Expr, name: &str) -> bool {
    match m {
        Expr::Sym(s) => s == name,
        Expr::Node(h, a) if h == "." => matches!(a.last(), Some(Expr::Node(q, y)) if (q == "inert" || q == "quote") && y.first().and_then(|e| e.as_sym()) == Some(name)),
        _ => false,
    }
}

/// `@kwdef struct S; a::T = x; b; end`: the struct without the defaults, and the signature and
/// body of its keyword constructor `S(; a = x, b) = S(a, b)`.
fn kwdef(def: &Expr) -> Option<(Expr, (Expr, Expr))> {
    let a = def.args();
    let mut fields = Vec::new();
    let (mut params, mut names) = (vec![], vec![Expr::Nothing]);
    for f in a[2].args() {
        // a documented field: `"doc" a::T = x`
        let (doc, inner) = match f {
            Expr::Node(h, b) if h == "macrocall" && b[0].as_sym() == Some("Core.@doc") && b.len() > 2 => (Some(b), &b[2]),
            f => (None, f),
        };
        let (field, default) = match inner {
            Expr::Node(h, b) if h == "=" && !is_method_def(&b[0]) => (b[0].clone(), Some(b[1].clone())),
            e => (e.clone(), None),
        };
        let name = match &field {
            Expr::Sym(s) => Some(s.clone()),
            Expr::Node(h, b) if h == "::" => Some(b[0].as_sym()?.to_string()),
            _ => None,
        };
        if let Some(n) = name {
            params.push(match default {
                Some(d) => Expr::node("kw", vec![Expr::sym(&n), d]),
                None => Expr::sym(&n),
            });
            names.push(Expr::sym(&n));
        }
        fields.push(match doc {
            Some(b) => Expr::node("macrocall", vec![b[0].clone(), b[1].clone(), field]),
            None => field,
        });
    }
    let mut name = &a[1];
    while name.is_head("<:") || name.is_head("curly") {
        name = &name.args()[0];
    }
    names[0] = name.clone();
    let sig = Expr::node("call", vec![name.clone(), Expr::node("parameters", params)]);
    let s = Expr::node("struct", vec![a[0].clone(), a[1].clone(), Expr::node("block", fields)]);
    Some((s, (sig, Expr::node("call", names))))
}

/// A built-in type that user types may declare as their supertype.
fn is_builtin_abstract(t: &Type) -> bool {
    matches!(t, Type::Number | Type::Real | Type::Integer | Type::AbstractFloat | Type::AbstractString | Type::Array(..) | Type::Param(..) | Type::Function)
}

fn is_method_def(lhs: &Expr) -> bool {
    match lhs {
        Expr::Node(h, a) if h == "call" => !matches!(a.first(), Some(Expr::Node(ih, _)) if ih == "curly") || true,
        Expr::Node(h, a) if h == "where" => is_method_def(&a[0]),
        Expr::Node(h, a) if h == "::" && a.len() == 2 => a[0].is_head("call"),
        _ => false,
    }
}

/// Replace calls to `new(...)` with calls to `new_name(...)`, and `new{T}(...)` with
/// `#param_new(sid, (T,), ...)` (inner constructors).
fn rename_new(e: &Expr, new_name: &str, sid: u32) -> Expr {
    match e {
        Expr::Node(h, a) if h == "call" && a.first().and_then(|x| x.as_sym()) == Some("new") => {
            let mut a: Vec<Expr> = a.iter().map(|x| rename_new(x, new_name, sid)).collect();
            a[0] = Expr::Sym(new_name.to_string());
            Expr::Node(h.clone(), a)
        }
        Expr::Node(h, a) if h == "call" && a.first().is_some_and(|f| f.is_head("curly") && f.args()[0].as_sym() == Some("new")) => {
            let types = Expr::node("tuple", a[0].args()[1..].to_vec());
            let mut v = vec![Expr::sym("#param_new"), Expr::Int(sid as i64), types];
            v.extend(a[1..].iter().map(|x| rename_new(x, new_name, sid)));
            Expr::Node(h.clone(), v)
        }
        Expr::Node(h, a) => Expr::Node(h.clone(), a.iter().map(|x| rename_new(x, new_name, sid)).collect()),
        _ => e.clone(),
    }
}

fn clone_params(p: &[crate::lower::ParamSpec]) -> Vec<crate::lower::ParamSpec> {
    p.iter()
        .map(|x| crate::lower::ParamSpec { name: x.name.clone(), ty: x.ty.clone(), default: x.default.clone(), vararg: x.vararg, pattern: x.pattern.clone() })
        .collect()
}

/// Cheap type key of the arguments for inline caches and tier slots; 0 means "don't cache".
/// Up to 4 arguments are packed (16 bits each, the count in the top bits); 5 to 16 arguments get
/// an interned id with 15 in the top bits (functions with many parameters compile too).
fn arg_key(args: &[Value]) -> u64 {
    if args.len() <= 4 {
        let k = arg_key_packed(args);
        if k != 0 || !args.iter().any(param_struct) {
            return k;
        }
    }
    if args.len() > 16 {
        return 0;
    }
    thread_local! {
        static LONG_KEYS: std::cell::RefCell<crate::value::FastMap<(u8, [u32; 16]), u64>> = Default::default();
    }
    // one code per argument: its packed code, or (a struct whose methods dispatch on its
    // parameters) its type's interned id above the 16-bit codes
    let mut codes = [0u32; 16];
    for (i, a) in args.iter().enumerate() {
        codes[i] = if param_struct(a) {
            0x10000 + struct_type_id(a)
        } else {
            match arg_key_packed(std::slice::from_ref(a)) {
                0 => return 0,
                k => (k & 0xffff) as u32,
            }
        };
    }
    LONG_KEYS.with(|m| {
        let mut m = m.borrow_mut();
        let n = m.len() as u64;
        *m.entry((args.len() as u8, codes)).or_insert((15u64 << 60) | (n + 1))
    })
}

/// A parametric struct while some method dispatches on struct parameters: its definition does
/// not tell the method, its type (`P{Int64}`, from the field values) does.
fn param_struct(v: &Value) -> bool {
    PARAM_DISPATCH.load(std::sync::atomic::Ordering::Relaxed) && has_params(v)
}

/// Does compiled code for these arguments depend on more than `arg_key` says: what the fields of
/// a struct hold (two `EpidemicData`s with different rate closures must not share compiled code)?
pub(crate) fn needs_fine_key(args: &[Value]) -> bool {
    args.iter().any(|a| match a {
        Value::MStruct(_) => true,
        Value::Struct(s) => crate::tier::struct_layout(s.def).is_none(),
        _ => false,
    })
}

/// `arg_key` for a tier slot when `needs_fine_key`: structs by their type and kind (computing the
/// kind looks at every field, so only calls that may run compiled code pay for it).
pub(crate) fn arg_key_fine(args: &[Value]) -> u64 {
    if args.len() > 16 {
        return 0;
    }
    thread_local! {
        static FINE: std::cell::RefCell<crate::value::FastMap<(u32, Option<crate::tier::Kind>), u32>> = Default::default();
        static FINE_KEYS: std::cell::RefCell<crate::value::FastMap<(u8, [u32; 16]), u64>> = Default::default();
    }
    let mut codes = [0u32; 16];
    for (i, a) in args.iter().enumerate() {
        codes[i] = match a {
            Value::Struct(_) | Value::MStruct(_) => {
                let t = struct_type_id(a);
                let k = crate::tier::Kind::of(a);
                0x10000 + FINE.with(|m| {
                    let mut m = m.borrow_mut();
                    let n = m.len() as u32;
                    *m.entry((t, k)).or_insert(n)
                })
            }
            a if param_struct(a) => 0x10000 + struct_type_id(a),
            a => match arg_key_packed(std::slice::from_ref(a)) {
                0 => return 0,
                k => (k & 0xffff) as u32,
            },
        };
    }
    FINE_KEYS.with(|m| {
        let mut m = m.borrow_mut();
        let n = m.len() as u64;
        *m.entry((args.len() as u8, codes)).or_insert((14u64 << 60) | (n + 1))
    })
}

/// Interned id of the type of struct `v` (kept per object: see `value::ObjCache`).
fn struct_type_id(v: &Value) -> u32 {
    thread_local! {
        static TYPES: std::cell::RefCell<std::collections::HashMap<Type, u32>> = Default::default();
        static CACHE: std::cell::RefCell<crate::value::ObjCache<u32>> = Default::default();
    }
    if let Some(id) = CACHE.with(|c| c.borrow_mut().get(v)) {
        return id;
    }
    let t = match v {
        Value::Struct(s) => crate::value::struct_type(s.def, &s.fields),
        Value::MStruct(s) => {
            let s = s.borrow();
            crate::value::struct_type(s.def, &s.fields)
        }
        _ => unreachable!(),
    };
    let id = TYPES.with(|m| {
        let mut m = m.borrow_mut();
        let n = m.len() as u32;
        *m.entry(t).or_insert(n)
    });
    CACHE.with(|c| c.borrow_mut().put(v, id));
    id
}

fn arg_key_packed(args: &[Value]) -> u64 {
    let mut key = 0u64;
    for (i, a) in args.iter().enumerate() {
        let t: u64 = match a {
            Value::Nothing => 1,
            Value::Bool(_) => 2,
            Value::Int(_) => 3,
            Value::Float(_) => 4,
            Value::Char(_) => 5,
            Value::Str(_) => 6,
            Value::Arr(a) => match (&a.data, a.dims.len()) {
                (ArrData::F64(_), 1) => 8,
                (ArrData::F64(_), 2) => 9,
                (ArrData::I64(_), 1) => 10,
                (ArrData::I64(_), 2) => 11,
                (ArrData::Bool(_), 1) => 12,
                _ => return 0,
            },
            Value::Range(r) => match **r {
                Range::Int { .. } => 14,
                Range::Float { .. } => 15,
            },
            // functions, types and closures by which they are: compiled code is particular to them
            Value::Func(_) | Value::Type(_) | Value::Val(_) | Value::Sym(_) | Value::Closure(_) => match crate::tier::Kind::of(a).map(crate::tier::kind_code) {
                Some(code) if code != 0 => code as u64,
                _ => return 0,
            },
            // (methods on `P{Int}`: the struct does not tell the method)
            Value::Struct(_) | Value::MStruct(_) if PARAM_DISPATCH.load(std::sync::atomic::Ordering::Relaxed) && has_params(a) => return 0,
            // (by definition: enough to choose the method; compiled code is particular to what the
            // fields hold too, which `arg_key_fine` adds for the tier slot)
            Value::Struct(s) => 100 + s.def as u64,
            Value::MStruct(s) => 100 + s.borrow().def as u64,
            // tuples by their interned kind (one id per element-kind list)
            Value::Tuple(_) => match crate::tier::Kind::of(a) {
                Some(crate::tier::Kind::Tuple(id)) if id < 0x2000 => 0xc000 | id as u64,
                _ => return 0,
            },
            // fixed-size arrays by their interned kind (dimensions and element kind)
            Value::SArr(_) => match crate::tier::Kind::of(a) {
                Some(crate::tier::Kind::SArr(id)) if id < 0x1000 => 0xe000 | id as u64,
                _ => return 0,
            },
            // named tuples by their interned kind (names and element kinds)
            Value::NamedTuple(_) => match crate::tier::Kind::of(a) {
                Some(crate::tier::Kind::NTuple(id)) if id < 0x1000 => 0xf000 | id as u64,
                _ => return 0,
            },
            _ => return 0,
        };
        // (the fourth code shares its top bits with the count, 0x4: the ranges 0.., 0x6000..
        // and 0xc000.. stay apart; tuples are 0xc000.., fixed-size arrays 0xe000.., named tuples
        // 0xf000..)
        if t > 0xffff || (0x2000..0x6000).contains(&t) {
            return 0;
        }
        key |= t << (16 * i);
    }
    key | ((args.len() as u64) << 60)
}

/// Has some method dispatched on a parametric struct's parameters?
static PARAM_DISPATCH: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn has_params(v: &Value) -> bool {
    match v {
        Value::Struct(s) => struct_params(s.def).is_some(),
        Value::MStruct(s) => struct_params(s.borrow().def).is_some(),
        _ => false,
    }
}

/// Random-access view over something iterable.
pub enum IterSource {
    Arr(Rc<Array>),
    Range(Rc<Range>),
    Vals(Rc<Vec<Value>>),
}

impl IterSource {
    pub fn len(&self) -> usize {
        match self {
            IterSource::Arr(a) => a.len(),
            IterSource::Range(r) => r.len(),
            IterSource::Vals(v) => v.len(),
        }
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, i: usize) -> Value {
        match self {
            IterSource::Arr(a) => a.get(i),
            IterSource::Range(r) => r.get(i),
            IterSource::Vals(v) => v[i].clone(),
        }
    }
}

/// Is the result of a builtin of kind `k` (`Function::missing`) `missing`?
fn is_missing_call(k: u8, args: &[Value]) -> bool {
    let missing = |v: &Value| matches!(v, Value::Missing);
    if k == 1 {
        return args.iter().any(missing);
    }
    args.iter().any(|v| matches!(v, Value::Arr(a) if matches!(&a.data, ArrData::Any(d) if d.iter().any(missing))))
}

/// Builtins whose array result is fixed-size when their first array argument is.
const STATIC_KEEPS: &[&str] = &[
    "+", "-", "*", "/", "\\", "map", "inv", "transpose", "adjoint", "reverse", "sort", "cumsum", "cumprod", "abs", "zero", "one", "vcat", "hcat", "copy", "normalize", "cross",
    "setindex", "push", "#static", "round", "floor", "ceil", "kron", "diag",
];

/// Builtins that take a program's own array type (`Interp::is_array_like`) as the value it is, not as its elements:
/// identity, type and field queries, the `AbstractArray` interface itself, and keys or elements of
/// other containers. (In-place `f!` builtins also do.)
const USER_ARRAY_AS_IS: &[&str] = &[
    "typeof", "isa", "===", "!==", "≡", "objectid", "isbits", "isimmutable", "sizeof", "summary", "deepcopy", "hash", "fill", "Pair", "=>", "Ref",
    "tuple", "identity", "typeassert", "convert", "get", "getkey", "haskey", "error", "throw", "nameof", "fieldnames", "propertynames", "fieldcount",
    "getfield", "getproperty", "hasfield", "hasproperty", "Some", "something", "ifelse", "isnothing", "ismissing", "size", "getindex", "iterate",
    "IndexStyle",
];

/// Builtins that take any value as it is (printing, types, identity, containers): they get
/// fixed-size arrays unchanged.
const STATIC_AS_IS: &[&str] = &[
    "typeof", "isa", "show", "print", "println", "display", "repr", "string", "sprint", "summary", "===", "!==", "≡", "hash", "objectid", "isbits", "isimmutable",
    "push!", "pushfirst!", "insert!", "setindex!", "fill", "fill!", "Pair", "=>", "Ref", "tuple", "identity", "typeassert", "convert", "#typeparam", "#static", "#getindex", "get", "get!",
    "haskey", "in", "∈", "∉", "error", "throw", "@assert", "printstyled", "write", "nameof", "fieldnames", "propertynames", "Some", "something", "ifelse", "#typed_array",
];

/// Is an argument a fixed-size array, or a fixed-size array type (`zeros(SVector{2, Float64})`)?
fn has_static(args: &[Value]) -> bool {
    args.iter().any(|v| matches!(v, Value::SArr(_))) || matches!(args.first(), Some(Value::Type(t)) if matches!(**t, Type::SArr(..)))
}

/// Does any argument refer to another runtime's object?
#[inline]
fn has_foreign(args: &[Value], kw: &[(Sym, Value)]) -> bool {
    args.iter().any(|v| matches!(v, Value::Foreign(_))) || kw.iter().any(|(_, v)| matches!(v, Value::Foreign(_)))
}

/// Does one of the standard library's files stand for the package `name`?
pub fn stdlib_provides(name: &str) -> bool {
    STDLIB.iter().any(|(_, _, ms, _)| ms.contains(&name))
}

/// May `v` be a `CartesianIndex`, or an array of them (`Interp::cartesian` decides)?
#[inline]
fn is_cartesian(v: &Value) -> bool {
    match v {
        Value::Struct(_) => true,
        Value::Arr(a) => matches!(a.data, crate::value::ArrData::Any(..)) && a.len() > 0 && matches!(a.get(0), Value::Struct(_)),
        _ => false,
    }
}
