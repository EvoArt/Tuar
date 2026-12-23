//! Modules and packages (docs/packages.md).
//!
//! The standard library's globals are stored under their plain names, and so are Main's, unless
//! Main defines a variable, type or function with a standard-library name (`lines = 5`): that one is
//! Main's own, under the key `Main.lines`, and the standard library keeps its `lines` (as in Julia,
//! where they are different modules' bindings). A global `x` owned by module `M`
//! is stored under the key `M.x` (`M.Sub.x` in a submodule). Resolving a name inside a module, at
//! lowering time: explicit imports (`import A: x`, `using A: x`), then the module's own names, then
//! the exports of the modules it `using`s, then the standard library (the plain name).
//!
//! Function bodies are lowered when they are defined, so a module's own names must be known before
//! any of its code runs: the body is pre-scanned (with literal `include("file.jl")`s expanded
//! inline) for the names it defines.

use crate::interp::{Interp, TuarError};
use crate::value::{Sym, Value};
use tuar_syntax::Expr;
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::rc::Rc;

pub const MAIN: usize = 0;

/// Standard libraries with their own namespace use the package loader without a project or disk.
const EMBEDDED_MODULES: &[(&str, &str, &str)] = &[(
    "PracticalProbability",
    "<stdlib>/practical_probability/PracticalProbability.tuar",
    include_str!("stdlib/practical_probability/PracticalProbability.tuar"),
)];

fn embedded_module(name: &str) -> Option<(&'static str, &'static str)> {
    EMBEDDED_MODULES.iter().find(|(module, _, _)| *module == name).map(|&(_, file, src)| (file, src))
}

pub(crate) fn is_embedded_source(file: &str) -> bool {
    Path::new(file).starts_with("<stdlib>")
}

fn embedded_include(path: &Path) -> Option<&'static str> {
    let file = path.strip_prefix("<stdlib>/practical_probability").ok()?.to_str()?;
    Some(match file {
        "atoms.tuar" => include_str!("stdlib/practical_probability/atoms.tuar"),
        "expr.tuar" => include_str!("stdlib/practical_probability/expr.tuar"),
        "graph.tuar" => include_str!("stdlib/practical_probability/graph.tuar"),
        "facts.tuar" => include_str!("stdlib/practical_probability/facts.tuar"),
        "rules.tuar" => include_str!("stdlib/practical_probability/rules.tuar"),
        "eventrules.tuar" => include_str!("stdlib/practical_probability/eventrules.tuar"),
        "admg.tuar" => include_str!("stdlib/practical_probability/admg.tuar"),
        "printing.tuar" => include_str!("stdlib/practical_probability/printing.tuar"),
        "numeric.tuar" => include_str!("stdlib/practical_probability/numeric.tuar"),
        "odds.tuar" => include_str!("stdlib/practical_probability/odds.tuar"),
        "tables.tuar" => include_str!("stdlib/practical_probability/tables.tuar"),
        "assume.tuar" => include_str!("stdlib/practical_probability/assume.tuar"),
        "linalg.tuar" => include_str!("stdlib/practical_probability/linalg.tuar"),
        "lp.tuar" => include_str!("stdlib/practical_probability/lp.tuar"),
        "markovchain.tuar" => include_str!("stdlib/practical_probability/markovchain.tuar"),
        "expectation.tuar" => include_str!("stdlib/practical_probability/expectation.tuar"),
        "information.tuar" => include_str!("stdlib/practical_probability/information.tuar"),
        "search.tuar" => include_str!("stdlib/practical_probability/search.tuar"),
        "diagrams.tuar" => include_str!("stdlib/practical_probability/diagrams.tuar"),
        "dagdraw.tuar" => include_str!("stdlib/practical_probability/dagdraw.tuar"),
        "markovplot.tuar" => include_str!("stdlib/practical_probability/markovplot.tuar"),
        "adjustment.tuar" => include_str!("stdlib/practical_probability/adjustment.tuar"),
        "experiments.tuar" => include_str!("stdlib/practical_probability/experiments.tuar"),
        "samples.tuar" => include_str!("stdlib/practical_probability/samples.tuar"),
        _ => return None,
    })
}

pub struct Module {
    pub name: Sym,
    /// Prefix of the global keys this module owns: "" for Main, "M." for `M`, "M.Sub." for `M.Sub`.
    pub prefix: String,
    pub parent: usize,
    /// Names the module defines (functions, types, constants, globals).
    pub own: HashSet<Sym>,
    /// `using X` (whole modules, for their exports).
    pub usings: Vec<usize>,
    /// `import X: a` / `using X: a`: local name -> global key.
    pub imports: HashMap<Sym, String>,
    /// Module names visible here: itself, its submodules, packages it loaded.
    pub modules: HashMap<Sym, usize>,
    pub exports: Vec<Sym>,
    /// Main only: standard-library names it defines for itself (keys `Main.x`).
    pub shadows: HashSet<Sym>,
}

impl Module {
    pub fn main() -> Module {
        Module {
            name: Rc::from("Main"),
            prefix: String::new(),
            parent: MAIN,
            own: HashSet::new(),
            usings: Vec::new(),
            imports: HashMap::new(),
            modules: HashMap::new(),
            exports: Vec::new(),
            shadows: HashSet::new(),
        }
    }
}

/// Prefix of the keys of Main's own bindings of standard-library names.
pub const SHADOW: &str = "Main.";

/// One statement of a module body after `include` expansion, with the file it came from.
struct Item {
    file: Rc<str>,
    line: u32,
    stmt: Expr,
}

impl Interp {
    // ------------------------------------------------------------------ name resolution

    /// Global key that `name` refers to in module `m`, or `None` for the plain (standard-library or
    /// Main) name.
    pub(crate) fn resolve_key(&self, m: usize, name: &str) -> Option<String> {
        self.resolve_key_depth(m, name, 0)
    }

    fn resolve_key_depth(&self, m: usize, name: &str, depth: u32) -> Option<String> {
        let md = &self.modules[m];
        if let Some(k) = md.imports.get(name) {
            return Some(k.clone());
        }
        if m == MAIN && md.shadows.contains(name) {
            return Some(format!("{SHADOW}{name}"));
        }
        if md.own.contains(name) {
            return Some(format!("{}{name}", md.prefix));
        }
        if depth > 16 {
            return None;
        }
        for &u in &md.usings {
            if self.modules[u].exports.iter().any(|e| &**e == name) {
                // exported by `u`: whatever `u` means by it (its own, or re-exported)
                return Some(self.resolve_key_depth(u, name, depth + 1).unwrap_or_else(|| name.to_string()));
            }
        }
        None
    }

    fn plain_module(&self) -> bool {
        // (the standard library sees its own names only)
        self.base_mode || self.cur_module == MAIN && self.modules[MAIN].usings.is_empty() && self.modules[MAIN].imports.is_empty() && self.modules[MAIN].shadows.is_empty()
    }

    /// A module's name as Julia prints it (`Main.M`, a package's plain name).
    pub fn module_name(&self, m: usize) -> String {
        let name = self.modules[m].name.to_string();
        if m == MAIN || self.packages.values().any(|p| *p == m) {
            return name;
        }
        format!("{}.{name}", self.module_name(self.modules[m].parent))
    }

    /// Is `name` defined by the standard library (loaded or not)?
    pub fn is_stdlib_name(&self, name: &str) -> bool {
        self.is_tuar_stdlib_name(name) || self.is_base_global(name)
    }

    /// Is `name` defined by the part of the standard library written in Tuar, or a builtin Julia
    /// programs commonly define a function of the same name of?
    pub(crate) fn is_tuar_stdlib_name(&self, name: &str) -> bool {
        static NAMES: std::sync::OnceLock<HashSet<&'static str>> = std::sync::OnceLock::new();
        let names = NAMES.get_or_init(|| crate::interp::STDLIB_STMTS.iter().flat_map(|s| s.4.iter().copied()).collect());
        names.contains(name) || crate::dict::SOFT.contains(&name) || crate::ffi_builtins::SOFT.contains(&name)
    }

    /// Key for defining global variable or type `name` in the current module: in Main, a
    /// standard-library name becomes Main's own binding.
    pub(crate) fn def_var_key(&mut self, name: &str) -> String {
        if !self.base_mode && self.cur_module == MAIN && !self.modules[MAIN].imports.contains_key(name) && self.is_stdlib_name(name) {
            self.modules[MAIN].shadows.insert(Rc::from(name));
            return format!("{SHADOW}{name}");
        }
        self.def_key(name)
    }

    /// Set a variable of the program (an embedder's assignment).
    pub fn set_user_global(&mut self, name: &str, v: Value) {
        let k = self.def_var_key(name);
        self.set_global(&k, v);
    }

    /// Global slot for reading `name` in the current module (the lowerer's lookup).
    pub fn global_ref(&mut self, name: &str) -> u32 {
        if let Some(k) = name.strip_prefix(crate::meta::GREF) {
            let k = k.to_string();
            return self.global_id(&k);
        }
        if self.plain_module() {
            return self.global_id(name);
        }
        match self.resolve_key(self.cur_module, name) {
            Some(k) => self.global_id(&k),
            None => self.global_id(name),
        }
    }

    /// The key `name` refers to in the current module (plain name when it is not a module's).
    pub(crate) fn key_of(&self, name: &str) -> String {
        if let Some(k) = name.strip_prefix(crate::meta::GREF) {
            return k.to_string();
        }
        if self.plain_module() {
            return name.to_string();
        }
        self.resolve_key(self.cur_module, name).unwrap_or_else(|| name.to_string())
    }

    /// Key for defining (assigning) global `name` in the current module: one of its own names,
    /// unless it was imported (`import Base: show` then `show(...) = ...` extends `Base.show`).
    pub(crate) fn def_key(&mut self, name: &str) -> String {
        if self.base_mode {
            return name.to_string();
        }
        let m = self.cur_module;
        if let Some(k) = self.modules[m].imports.get(name) {
            return k.clone();
        }
        if m == MAIN && self.modules[MAIN].shadows.contains(name) {
            return format!("{SHADOW}{name}");
        }
        if m == MAIN {
            // Main: plain names, as always; recorded so they beat exports of `using`d packages
            if !self.modules[MAIN].own.contains(name) {
                self.modules[MAIN].own.insert(Rc::from(name));
            }
            return name.to_string();
        }
        if !self.modules[m].own.contains(name) {
            self.modules[m].own.insert(Rc::from(name));
        }
        format!("{}{name}", self.modules[m].prefix)
    }

    pub fn global_def(&mut self, name: &str) -> u32 {
        if self.base_mode {
            return self.global_id(name);
        }
        let k = self.def_var_key(name);
        self.global_id(&k)
    }

    /// Value of global `name` as seen from the current module.
    pub fn global_value_in(&self, name: &str) -> Option<&Value> {
        let k = self.key_of(name);
        match self.global_value(&k) {
            // not assigned yet: still the standard library's
            None if k.len() > name.len() && k.strip_prefix(SHADOW) == Some(name) => self.global_value(name),
            v => v,
        }
    }

    /// A module visible by `name` from the current module.
    pub fn find_module(&self, name: &str) -> Option<usize> {
        let mut m = self.cur_module;
        loop {
            if let Some(&x) = self.modules[m].modules.get(name) {
                return Some(x);
            }
            if m == MAIN {
                break;
            }
            m = self.modules[m].parent;
        }
        self.packages.get(name).copied()
    }

    /// The module a (possibly dotted) expression names: `M`, `A.B`.
    pub fn module_of_expr(&self, e: &Expr) -> Option<usize> {
        match e {
            // (`const M = SomeModule`: another name for it)
            Expr::Sym(s) => self.find_module(s).or_else(|| match self.global_value_in(s) {
                Some(Value::Sym(_)) => self.module_aliases.get(s).copied(),
                _ => None,
            }),
            Expr::Node(h, a) if h == "." && a.len() == 2 => {
                let outer = self.module_of_expr(&a[0])?;
                let Expr::Node(ih, n) = &a[1] else { return None };
                if ih != "inert" {
                    return None;
                }
                let name = n.first()?.as_sym()?;
                self.modules[outer].modules.get(name).copied()
            }
            _ => None,
        }
    }

    /// Key of `name` inside module `m` (`M.x`): its own, imported or `using`d binding, else the
    /// standard library's.
    pub fn member_key(&self, m: usize, name: &str) -> String {
        self.resolve_key(m, name).unwrap_or_else(|| name.to_string())
    }

    // ------------------------------------------------------------------ module definitions

    fn new_module(&mut self, name: &str, parent: usize) -> usize {
        let key = format!("{}{name}", self.modules[parent].prefix);
        if let Some(&m) = self.modules[parent].modules.get(name) {
            if self.modules[m].prefix == format!("{key}.") {
                return m;
            }
        }
        let id = self.modules.len();
        let mut md = Module::main();
        md.name = Rc::from(name);
        md.prefix = format!("{key}.");
        md.parent = parent;
        md.modules.insert(Rc::from(name), id);
        self.modules.push(md);
        self.modules[parent].modules.insert(Rc::from(name), id);
        id
    }

    /// `module M ... end` at top level (or inside another module).
    pub(crate) fn run_module(&mut self, a: &[Expr], line: u32) -> Result<Value, TuarError> {
        let name = a[1].as_sym().ok_or_else(|| TuarError::new("invalid module name", line))?.to_string();
        let m = self.new_module(&name, self.cur_module);
        let file: Rc<str> = Rc::from(self.file.as_str());
        let mut items = Vec::new();
        self.expand_includes(a[2].args(), &file, line, &mut items, 0)?;
        let stmts: Vec<&Expr> = items.iter().map(|i| &i.stmt).collect();
        let mut names = Vec::new();
        prescan(&stmts, &mut names);
        for n in names {
            self.modules[m].own.insert(Rc::from(n.as_str()));
        }
        let saved_mod = std::mem::replace(&mut self.cur_module, m);
        let saved_file = self.file.clone();
        let mut r = Ok(Value::Nothing);
        for it in &items {
            if *self.file != *it.file {
                self.file = it.file.to_string();
            }
            r = self.run_stmt_pub(&it.stmt, it.line);
            if r.is_err() {
                break;
            }
        }
        // `__init__()` runs once the module is loaded, as in Julia
        if r.is_ok() && self.modules[m].own.contains("__init__") {
            let k = format!("{}__init__", self.modules[m].prefix);
            if let Some(Value::Func(f)) = self.global_value(&k).cloned() {
                r = self.call_fid(f, &mut Vec::new(), &[], None).map_err(|c| self.ctrl_to_error(c));
            }
        }
        let r = r.map_err(|e| self.annotate_file(e));
        self.cur_module = saved_mod;
        self.file = saved_file;
        r.map(|_| Value::Nothing)
    }

    /// Add the file name to an error raised in a file other than the one being run, once.
    fn annotate_file(&self, e: TuarError) -> TuarError {
        if e.msg.contains("\n  in ") {
            return e;
        }
        TuarError::new(format!("{}\n  in {}:{}", e.msg, self.file, e.line), e.line)
    }

    fn expand_includes(&mut self, stmts: &[Expr], file: &Rc<str>, mut line: u32, out: &mut Vec<Item>, depth: u32) -> Result<(), TuarError> {
        if depth > 64 {
            return Err(TuarError::new("include nested too deeply", line));
        }
        for s in stmts {
            if let Expr::Line(l) = s {
                line = *l;
                continue;
            }
            if let Some(path) = literal_include(s) {
                let dir = Path::new(&**file).parent().map(Path::to_path_buf).unwrap_or_default();
                let full: PathBuf = dir.join(path);
                let src = if let Some(src) = embedded_include(&full) {
                    std::borrow::Cow::Borrowed(src)
                } else {
                    std::borrow::Cow::Owned(std::fs::read_to_string(&full)
                        .map_err(|e| TuarError::new(format!("SystemError: opening file \"{}\": {e}", full.display()), line))?)
                };
                let full_s: Rc<str> = Rc::from(full.display().to_string().as_str());
                let ast = tuar_syntax::parse_toplevel(&src).map_err(|e| TuarError::new(format!("syntax: {}\n  in {}:{}", e.msg, full_s, e.line), line))?;
                self.expand_includes(ast.args(), &full_s, 1, out, depth + 1)?;
                continue;
            }
            if s.is_head("toplevel") {
                self.expand_includes(s.args(), file, line, out, depth)?;
                continue;
            }
            out.push(Item { file: file.clone(), line, stmt: s.clone() });
        }
        Ok(())
    }

    /// Record the names a top-level block defines as the current module's own.
    pub(crate) fn prescan_toplevel(&mut self, ast: &Expr) {
        if self.base_mode {
            return;
        }
        let stmts: Vec<&Expr> = ast.args().iter().collect();
        let mut names = Vec::new();
        prescan(&stmts, &mut names);
        let m = self.cur_module;
        for n in names {
            if !self.modules[m].imports.contains_key(n.as_str()) {
                self.modules[m].own.insert(Rc::from(n.as_str()));
            }
        }
        // a variable or type of the program with a standard-library name is the program's
        // throughout, also in functions defined before it
        if m == MAIN {
            let mut vars = Vec::new();
            stmts.iter().for_each(|s| prescan_vars(s, &mut vars));
            for n in vars {
                if self.is_stdlib_name(&n) {
                    self.def_var_key(&n);
                }
            }
        }
    }

    // --------------------------------------------------------------------- using / export

    pub(crate) fn run_export(&mut self, names: &[Expr]) {
        let m = self.cur_module;
        for n in names {
            if let Some(s) = n.as_sym() {
                if !self.modules[m].exports.iter().any(|e| &**e == s) {
                    self.modules[m].exports.push(Rc::from(s));
                }
            }
        }
    }

    /// `using X`, `using X: a, b`, `import X`, `import X: a`, `using .Sub`, `import Base.show`.
    pub(crate) fn run_using(&mut self, head: &str, a: &[Expr], line: u32) -> Result<Value, TuarError> {
        for p in a {
            let (path_e, names): (&Expr, &[Expr]) = if p.is_head(":") { (&p.args()[0], &p.args()[1..]) } else { (p, &[]) };
            let path: Vec<&str> = path_e.args().iter().filter_map(|x| x.as_sym()).collect();
            if path.is_empty() {
                continue;
            }
            self.apply_replacement(path[0], line)?;
            // `import Base.show` / `import X.f`: one name, like `import Base: show`
            let (path, single): (Vec<&str>, Option<&str>) = if names.is_empty() && head == "import" && path.len() >= 2 && path[0] != "." {
                let known = crate::lower::is_known_module(path[0]);
                let is_module = !known && self.locate_module_path(&path, line).is_ok();
                if is_module { (path, None) } else { (path[..path.len() - 1].to_vec(), Some(path[path.len() - 1])) }
            } else {
                (path, None)
            };
            let first = path[0];
            if crate::lower::is_known_module(first) {
                // Tuar's standard library (`Base`, `Base.Iterators`, `Statistics`, ...): names are
                // already visible; `using X: a` / `import X: a` still bind `a` (CSV.read is
                // `_CSV_read`)
                for n in names.iter().filter_map(|x| x.args().first().and_then(|y| y.as_sym())).chain(single) {
                    let k = crate::lower::qualified_name(first, n).unwrap_or(n).to_string();
                    if k != n || self.cur_module != MAIN {
                        self.modules[self.cur_module].imports.insert(Rc::from(n), k);
                    }
                }
                continue;
            }
            let m = self.locate_module_path(&path, line)?;
            let cur = self.cur_module;
            if names.is_empty() && single.is_none() {
                let last = *path.last().unwrap();
                if last != "." {
                    self.modules[cur].modules.insert(Rc::from(last), m);
                }
                if head == "using" && !self.modules[cur].usings.contains(&m) && m != cur {
                    self.modules[cur].usings.push(m);
                }
            } else {
                for n in names.iter().filter_map(|x| x.args().first().and_then(|y| y.as_sym())).chain(single) {
                    if let Some(&sub) = self.modules[m].modules.get(n) {
                        self.modules[cur].modules.insert(Rc::from(n), sub);
                        continue;
                    }
                    let k = self.member_key(m, n);
                    self.modules[cur].imports.insert(Rc::from(n), k);
                }
            }
        }
        Ok(Value::Nothing)
    }

    /// The module a `using` path names, loading a package if needed: `X`, `X.Sub`, `.Sub`, `..P`.
    fn locate_module_path(&mut self, path: &[&str], line: u32) -> Result<usize, TuarError> {
        let mut i = 0;
        let mut m = if path[0] == "." {
            // relative: one dot is the current module, each further dot its parent
            let mut m = self.cur_module;
            i = 1;
            while i < path.len() && path[i] == "." {
                m = self.modules[m].parent;
                i += 1;
            }
            m
        } else {
            let first = path[0];
            i = 1;
            match self.find_module(first) {
                Some(m) => m,
                None => self.load_package(first, line)?,
            }
        };
        while i < path.len() {
            m = match self.modules[m].modules.get(path[i]) {
                Some(&x) => x,
                None => return Err(TuarError::new(format!("UndefVarError: module `{}` not defined in `{}`", path[i], self.modules[m].name), line)),
            };
            i += 1;
        }
        Ok(m)
    }

    /// The file whose project resolves packages: the entry script, else the current file.
    fn project_file(&self) -> &str {
        if self.entry_file.is_empty() { &self.file } else { &self.entry_file }
    }

    /// If a `Project.toml` asks for package `name` to be replaced (`crate::pkg::replacement`), make
    /// the replacement what `name` means from now on: Tuar's standard library, or another package.
    fn apply_replacement(&mut self, name: &str, line: u32) -> Result<(), TuarError> {
        if name == "." || crate::lower::is_known_module(name) || embedded_module(name).is_some() || self.find_module(name).is_some() {
            return Ok(());
        }
        if self.loading_packages.is_empty() {
            self.pkg_start = Some(start_dir(self.project_file()));
        }
        let start = self.pkg_start.clone().unwrap_or_else(|| start_dir(self.project_file()));
        let loader = (!self.loading_packages.is_empty()).then(|| PathBuf::from(&self.file));
        let Some(r) = crate::pkg::replacement(name, &start, loader.as_deref()) else { return Ok(()) };
        if let Some(rest) = r.strip_prefix("stdlib") {
            let target = rest.strip_prefix(':').unwrap_or(name).trim();
            if rest.starts_with(':') && embedded_module(target).is_some() {
                let m = self.load_package(target, line)?;
                self.packages.insert(name.to_string(), m);
                return Ok(());
            }
            let provided = crate::lower::KNOWN_MODULES.contains(&target) || crate::interp::STDLIB.iter().any(|(_, _, ms, _)| ms.contains(&target));
            if !rest.is_empty() && !rest.starts_with(':') || !provided {
                return Err(TuarError::new(format!("Project.toml asks for `{name}` to be replaced by \"{r}\", but Tuar's standard library has no module `{target}`"), line));
            }
            crate::lower::add_known_module(name);
            crate::lower::add_known_module(target);
            return Ok(());
        }
        let m = self.load_package(r.trim(), line)?;
        self.packages.insert(name.to_string(), m);
        // `name` is a trigger only now that it is bound
        self.load_extensions(line)
    }

    /// Load an embedded standard library or the `src/<name>.jl` entry in the Julia environment.
    pub fn load_package(&mut self, name: &str, line: u32) -> Result<usize, TuarError> {
        if let Some(&m) = self.packages.get(name) {
            return Ok(m);
        }
        if self.loading_packages.iter().any(|p| p == name) {
            return Err(TuarError::new(format!("circular package dependency: {} -> {name}", self.loading_packages.join(" -> ")), line));
        }
        // every package, dependencies included, resolves through the environment found from the
        // script that started loading (Julia's active environment)
        if self.loading_packages.is_empty() {
            self.pkg_start = Some(start_dir(self.project_file()));
        }
        let times = std::env::var_os("TUAR_STDLIB_TIMES").is_some().then(crate::clock::Instant::now);
        let (entry, src) = if let Some((entry, src)) = embedded_module(name) {
            (entry.to_string(), std::borrow::Cow::Borrowed(src))
        } else {
            let start = self.pkg_start.clone().unwrap_or_else(|| start_dir(self.project_file()));
            let entry = self.package_entry(name, &start).map_err(|msg| TuarError::new(msg, line))?;
            // a binary library: what its artifact holds, not Julia's code for loading it
            let src = if name.ends_with("_jll") {
                crate::jll::module_source(name, &entry, &start).map_err(|msg| TuarError::new(msg, line))?
            } else {
                std::fs::read_to_string(&entry).map_err(|e| TuarError::new(format!("SystemError: opening file \"{}\": {e}", entry.display()), line))?
            };
            (entry.display().to_string(), std::borrow::Cow::Owned(src))
        };
        let ast = tuar_syntax::parse_toplevel(&src).map_err(|e| TuarError::new(format!("syntax: {}\n  in {entry}:{}", e.msg, e.line), line))?;
        let parsed = times.map(|t| t.elapsed());
        self.loading_packages.push(name.to_string());
        let saved_mod = std::mem::replace(&mut self.cur_module, MAIN);
        let saved_file = std::mem::replace(&mut self.file, entry.clone());
        let saved_line = self.line;
        let mut r = Ok(Value::Nothing);
        let mut l = 1;
        for s in ast.args() {
            if let Expr::Line(n) = s {
                l = *n;
                continue;
            }
            // a package file is `module X ... end` (plus, at most, comments and docstrings)
            let s = match s {
                Expr::Node(h, b) if h == "macrocall" && b[0].as_sym() == Some("Core.@doc") && b.len() > 2 => &b[2],
                _ => s,
            };
            r = if s.is_head("module") { self.run_module(s.args(), l) } else { self.run_stmt_pub(s, l) };
            if r.is_err() {
                break;
            }
        }
        let r = r.map_err(|e| self.annotate_file(e));
        self.cur_module = saved_mod;
        self.file = saved_file;
        self.line = saved_line;
        self.loading_packages.pop();
        let e = r.err();
        if let Some(e) = e {
            return Err(TuarError::new(format!("loading package `{name}` failed: {}", e.msg), line));
        }
        let Some(&m) = self.modules[MAIN].modules.get(name) else {
            return Err(TuarError::new(format!("package `{name}`: {entry} does not define `module {name}`"), line));
        };
        self.packages.insert(name.to_string(), m);
        if let (Some(t), Some(p)) = (times, parsed) {
            let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
            eprintln!("loaded package `{name}`: found and parsed in {:.3} ms, ran in {:.3} ms", ms(p), ms(t.elapsed() - p));
        }
        if Path::new(&entry).is_file() {
            if let Some(root) = Path::new(&entry).parent().and_then(Path::parent) {
                self.pkg_roots.push((name.to_string(), root.to_path_buf()));
            }
        }
        self.load_extensions(line)?;
        Ok(m)
    }

    /// The file that defines package `name`: a loaded package's extension, else the package's
    /// `src/<name>.jl` in the environment.
    fn package_entry(&self, name: &str, start: &Path) -> Result<PathBuf, String> {
        for (_, root) in &self.pkg_roots {
            if crate::pkg::extensions(root).iter().any(|(e, _)| e == name) {
                if let Some(f) = ext_file(root, name) {
                    return Ok(f);
                }
            }
        }
        crate::pkg::find_package(name, start)
    }

    /// Load every package extension (`[extensions]` in a loaded package's Project.toml) whose
    /// trigger packages are all loaded, as Julia does.
    fn load_extensions(&mut self, line: u32) -> Result<(), TuarError> {
        if !self.loading_packages.is_empty() {
            return Ok(());
        }
        loop {
            let next = self.pkg_roots.iter().flat_map(|(_, root)| crate::pkg::extensions(root).into_iter().map(move |e| (root, e))).find(|(root, (ext, triggers))| {
                !self.packages.contains_key(ext) && !triggers.is_empty() && triggers.iter().all(|t| self.packages.contains_key(t)) && ext_file(root, ext).is_some()
            });
            let Some((_, (ext, _))) = next else { return Ok(()) };
            self.load_package(&ext, line)?;
        }
    }
}

/// An extension's file in its package: `ext/<name>.jl` or `ext/<name>/<name>.jl`.
fn ext_file(root: &Path, name: &str) -> Option<PathBuf> {
    [root.join("ext").join(format!("{name}.jl")), root.join("ext").join(name).join(format!("{name}.jl"))].into_iter().find(|f| f.is_file())
}

/// Directory to start searching for a project from: the script's, else the working directory.
fn start_dir(file: &str) -> PathBuf {
    let p = Path::new(file);
    if p.is_file() {
        if let Some(d) = p.parent() {
            if d.as_os_str().is_empty() {
                return std::env::current_dir().unwrap_or_default();
            }
            return d.to_path_buf();
        }
    }
    std::env::current_dir().unwrap_or_default()
}

fn literal_include(s: &Expr) -> Option<&str> {
    match s {
        Expr::Node(h, a) if h == "call" && a.len() == 2 && a[0].as_sym() == Some("include") => match &a[1] {
            Expr::Str(p) => Some(p.as_str()),
            _ => None,
        },
        _ => None,
    }
}

/// Names a module-level statement list defines: functions, types, constants, assigned globals.
fn prescan(stmts: &[&Expr], out: &mut Vec<String>) {
    for s in stmts {
        prescan_one(s, out);
    }
}

/// The variables and types (not functions) a top-level statement defines.
fn prescan_vars(s: &Expr, out: &mut Vec<String>) {
    match s {
        Expr::Node(h, a) if h == "=" && a.len() == 2 => match &a[0] {
            Expr::Node(h2, _) if h2 == "call" || h2 == "where" || (h2 == "::" && a[0].args()[0].is_head("call")) => {}
            lhs => crate::lower::collect_lhs(lhs, out),
        },
        Expr::Node(h, a) if matches!(h.as_str(), "const" | "global" | "block" | "toplevel") => a.iter().for_each(|x| prescan_vars(x, out)),
        Expr::Node(h, a) if h == "struct" => out.extend(type_name(&a[1])),
        Expr::Node(h, a) if h == "abstract" => out.extend(type_name(&a[0])),
        Expr::Node(h, a) if h == "macrocall" => a[1..].iter().for_each(|x| prescan_vars(x, out)),
        Expr::Node(h, a) if h == "if" || h == "elseif" => a[1..].iter().for_each(|x| prescan_vars(x, out)),
        _ => {}
    }
}

fn prescan_one(s: &Expr, out: &mut Vec<String>) {
    match s {
        Expr::Node(h, a) if h == "function" => {
            if a.len() == 1 {
                if let Some(n) = a[0].as_sym() {
                    out.push(n.to_string());
                }
            } else if let Some(n) = sig_name(&a[0]) {
                out.push(n);
            }
        }
        Expr::Node(h, a) if h == "=" && a.len() == 2 => match &a[0] {
            Expr::Sym(n) => out.push(n.clone()),
            Expr::Node(h2, b) if h2 == "::" && b.len() == 2 => {
                if let Some(n) = b[0].as_sym() {
                    out.push(n.to_string());
                } else if let Some(n) = sig_name(&a[0]) {
                    out.push(n);
                }
            }
            Expr::Node(h2, _) if h2 == "tuple" => crate::lower::collect_lhs(&a[0], out),
            lhs => {
                if let Some(n) = sig_name(lhs) {
                    out.push(n);
                }
            }
        },
        Expr::Node(h, a) if h == "const" || h == "global" => {
            for x in a {
                prescan_one(x, out);
            }
        }
        Expr::Node(h, a) if h == "struct" => {
            if let Some(n) = type_name(&a[1]) {
                out.push(n);
            }
        }
        Expr::Node(h, a) if h == "abstract" || h == "primitive" => {
            if let Some(n) = type_name(&a[0]) {
                out.push(n);
            }
        }
        Expr::Node(h, a) if h == "macro" => {
            let n = match &a[0] {
                Expr::Node(_, c) => c.first().and_then(|x| x.as_sym()),
                e => e.as_sym(),
            };
            out.extend(n.map(|n| format!("@{n}")));
        }
        Expr::Node(h, a) if h == "macrocall" && a[0].as_sym() == Some("Core.@doc") && a.len() > 2 => prescan_one(&a[2], out),
        // (and annotations: `@inline f(x) = ...` defines `f`, also for code above it)
        Expr::Node(h, a)
            if h == "macrocall"
                && ["@kwdef", "@generated", "@inline", "@noinline", "@propagate_inbounds", "@pure", "@inbounds", "@assume_effects", "@ccallable"]
                    .iter()
                    .any(|m| crate::interp::macro_is(&a[0], m)) =>
        {
            for x in &a[1..] {
                prescan_one(x, out);
            }
        }
        Expr::Node(h, a) if h == "block" || h == "toplevel" => {
            for x in a {
                prescan_one(x, out);
            }
        }
        Expr::Node(h, a) if h == "if" || h == "elseif" => {
            for x in &a[1..] {
                prescan_one(x, out);
            }
        }
        _ => {}
    }
}

/// `f(x) where T`, `f(x)::R`, `f(x)`: the unqualified function name (`Base.f` defines no name).
fn sig_name(sig: &Expr) -> Option<String> {
    let mut s = sig;
    loop {
        match s {
            Expr::Node(h, a) if h == "where" => s = &a[0],
            Expr::Node(h, a) if h == "::" && a.len() == 2 && (a[0].is_head("call") || a[0].is_head("where")) => s = &a[0],
            _ => break,
        }
    }
    match s {
        Expr::Node(h, a) if h == "call" => a[0].as_sym().map(str::to_string),
        _ => None,
    }
}

fn type_name(e: &Expr) -> Option<String> {
    let mut e = e;
    loop {
        match e {
            Expr::Node(h, a) if h == "<:" || h == "curly" => e = &a[0],
            Expr::Sym(s) => return Some(s.clone()),
            _ => return None,
        }
    }
}
