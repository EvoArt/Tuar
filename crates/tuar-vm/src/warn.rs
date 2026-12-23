//! Warnings, given when a function is defined, about code that silently computes something else than
//! in Julia because Tuar's arrays are values (PLAN.md decision 4):
//!
//! - a function that changes an argument in place, where the caller will not see the change: one
//!   not called `f!` (a `!` function writes back every argument it changes, `Lambda::inout_own`);
//! - writing through a variable bound to a view, which in Tuar is a copy of the slice.
//!
//! The checks are conservative: a parameter that is reassigned or returned is never reported, and a
//! field write (`p.x = v`) never is, since mutable structs are shared as in Julia. `TUAR_WARN=0`
//! silences the warnings.
use crate::interp::Interp;
use crate::lower::{ParamSpec, collect_lhs, view_of};
use std::collections::HashSet;
use tuar_syntax::Expr;

///
/// Returns the parameters (by position, which is also their slot) written into through a field
/// (`p.a[i] = v`) and not returned: whether such a write reaches the caller depends on the value
/// (a mutable struct is shared; an immutable struct or a NamedTuple is not), so it is checked
/// when it happens, by [`lost_field_write`].
pub fn check_function(it: &mut Interp, name: &str, params: &[ParamSpec], body: &Expr, line: u32) -> Vec<u32> {
    if name.starts_with('@') {
        return Vec::new();
    }
    let mut ck = Check { it, writes: Vec::new(), field_writes: Vec::new(), views: HashSet::new(), view_writes: Vec::new() };
    ck.walk(body, false);
    let (writes, view_writes) = (std::mem::take(&mut ck.writes), std::mem::take(&mut ck.view_writes));
    let field_writes = std::mem::take(&mut ck.field_writes);
    let mut assigned = Vec::new();
    plain_assignments(body, &mut assigned);
    let anonymous = name.starts_with('#');
    let inout = crate::lower::is_inout(name);
    let mut suspects = Vec::new();
    for (k, p) in params.iter().enumerate() {
        let Some(pname) = &p.name else { continue };
        if inout || p.vararg || assigned.contains(pname) || is_returned(body, pname) {
            continue;
        }
        if field_writes.contains(pname) {
            suspects.push(k as u32);
        }
        if !writes.contains(pname) || !may_be_array(p.ty.as_ref()) {
            continue;
        }
        let what = if anonymous { "this function".to_string() } else { format!("`{name}`") };
        let fix = if anonymous {
            format!("Return `{pname}` instead, or call the function by a name ending in `!` (as `f!(...)`), which writes the change back.")
        } else {
            format!("Rename it `{name}!` (Tuar writes back the arguments a `!` function changes) or return `{pname}`.")
        };
        warn(it, line, format!("{what} changes its argument `{pname}` in place, but Tuar passes arrays by value, so the caller's array is unchanged. {fix}"));
    }
    for v in view_writes {
        warn(it, line, format!("`{v}` is a view in Julia but a copy in Tuar: writing to `{v}` does not change the array it was taken from. Index that array directly."));
    }
    suspects
}

/// A nested assignment `p.a.b[i] = v` (or `.=`, or `push!(p.a, x)`) whose root `p` is the
/// parameter in `slot` of the running function `lam`, which holds `root` and follows `fields`
/// (the leading field steps; `more` if an index step follows them). If the path reaches no shared
/// object (a mutable struct or `Ref`), the write changes only the function's copy of `p`: say so.
pub fn lost_field_write(it: &mut Interp, lam: &crate::lower::Lambda, slot: u32, root: &crate::value::Value, fields: &[&str], more: bool) {
    use crate::value::Value;
    if fields.is_empty() || more {
        return;
    }
    let shared = |v: &Value| matches!(v, Value::MStruct(_) | Value::Cell(_) | Value::Foreign(_));
    let what = match root {
        Value::Struct(s) => format!("an immutable `{}`", it.types.structs[s.def as usize].name),
        Value::NamedTuple(_) => "a NamedTuple".to_string(),
        _ => return,
    };
    let mut cur = root.clone();
    for f in fields {
        let next = match &cur {
            Value::Struct(s) => it.types.structs[s.def as usize].fields.iter().position(|x| &**x == *f).map(|i| s.fields[i].clone()),
            Value::NamedTuple(nt) => nt.0.iter().position(|x| &**x == *f).map(|i| nt.1[i].clone()),
            _ => None,
        };
        match next {
            Some(v) if shared(&v) => return,
            Some(v) => cur = v,
            None => return,
        }
    }
    let Some(p) = lam.slot_names.get(slot as usize) else { return };
    let path = format!("{p}.{}", fields.join("."));
    let who = if lam.name.starts_with('#') { "this function".to_string() } else { format!("`{}`", lam.name) };
    let fix = match root {
        Value::Struct(s) => format!("Make `{}` a `mutable struct` (shared, as in Julia), or return `{p}`.", it.types.structs[s.def as usize].name),
        _ => format!("Return `{p}`, or hold the array in a `mutable struct` or a `Ref`."),
    };
    let (file, line) = (lam.file.to_string(), lam.line);
    let saved = std::mem::replace(&mut it.file, file);
    warn(it, line, format!("{who} changes `{path}` in place, but `{p}` is {what}, which Tuar passes by value, so the caller's `{p}` is unchanged. {fix}"));
    it.file = saved;
}

/// Record a warning (and print it, unless `TUAR_WARN=0` or the embedder collects output).
pub fn warn(it: &mut Interp, line: u32, msg: String) {
    if crate::modules::is_embedded_source(&it.file) {
        return;
    }
    let file = it.file.clone();
    let w = (msg, line);
    if it.warnings.contains(&w) {
        return;
    }
    if !it.capture && std::env::var("TUAR_WARN").map_or(true, |v| v != "0") {
        it.flush_out();
        eprintln!("┌ Warning: {}\n└ @ {file}:{line}", w.0);
    }
    it.warnings.push(w);
}

struct Check<'a> {
    it: &'a mut Interp,
    /// variables changed in place
    writes: Vec<String>,
    /// variables changed in place through a field (`p.a[i] = v`)
    field_writes: Vec<String>,
    /// variables bound to views
    views: HashSet<String>,
    view_writes: Vec<String>,
}

impl Check<'_> {
    fn walk(&mut self, e: &Expr, views: bool) {
        let Expr::Node(h, a) = e else { return };
        match h.as_str() {
            // (nested functions are checked on their own)
            "->" | "function" | "comprehension" | "generator" | "quote" | "inert" => return,
            "do" => return self.walk(&a[0], views),
            "macrocall" if crate::interp::macro_is(&a[0], "@views") => return a[1..].iter().for_each(|x| self.walk(x, true)),
            "=" if a[0].is_head("call") || a[0].is_head("where") => return,
            "=" => {
                if let (Expr::Sym(v), rhs) = (&a[0], &a[1]) {
                    if view_of(rhs).is_some() || (views && rhs.is_head("ref") && rhs.args()[1..].iter().any(is_slice)) {
                        self.views.insert(v.clone());
                    }
                }
                self.target(&a[0], false);
            }
            _ if h.ends_with('=') && a.len() == 2 && !matches!(h.as_str(), "==" | "<=" | ">=" | "!=" | "===" | "!==") => self.target(&a[0], h.starts_with('.')),
            "call" => {
                if let Some(Expr::Sym(f)) = a.first() {
                    if crate::lower::is_inout(f) {
                        // `shuffle!(rng, v)`, `filter!(f, v)`, `map!(f, v, x)` change their second argument
                        let rest = if matches!(f.as_str(), "shuffle!" | "rand!" | "randn!" | "randexp!" | "filter!" | "map!") && a.len() > 2 { &a[2..] } else { &a[1..] };
                        // `push!(p.a, x)`
                        if let Some(x) = rest.iter().find(|x| !x.is_head("parameters")) {
                            if let (Some(root), true, false) = field_root(x) {
                                self.field_writes.push(root.to_string());
                            }
                        }
                        // `f!(x)`, and `f!(view(x, i))`, `f!(@view x[i])`, `@views f!(x[i:j])`,
                        // which write back to `x`
                        let arg = rest.iter().find(|x| !x.is_head("parameters"));
                        let root = match arg {
                            Some(e) => match view_of(e) {
                                Some(v) => v.first(),
                                None if views && e.is_head("ref") && e.args()[1..].iter().any(is_slice) => e.args().first(),
                                None => Some(e),
                            },
                            None => None,
                        };
                        if let Some(Expr::Sym(x)) = root {
                            // a standard-library function that changes arrays (a user's may be
                            // given a mutable struct)
                            let base = match self.it.global_value(f) {
                                Some(crate::value::Value::Func(id)) => self.it.fns[*id as usize].base,
                                _ => false,
                            };
                            if base {
                                self.write(x);
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        a.iter().for_each(|x| self.walk(x, views));
    }

    fn write(&mut self, v: &str) {
        self.writes.push(v.to_string());
        if self.views.contains(v) && !self.view_writes.iter().any(|w| w == v) {
            self.view_writes.push(v.to_string());
        }
    }

    /// An assignment's left-hand side: `p[i]`, `p[i][j]`, `p .= ...`.
    fn target(&mut self, lhs: &Expr, broadcast: bool) {
        match lhs {
            Expr::Sym(s) if broadcast => self.write(s),
            Expr::Node(h, _) if h == "ref" || (h == "." && broadcast) => match field_root(lhs) {
                // (`r[] = v` and `r[][i] = v` change a `Ref`, shared as in Julia)
                (_, _, true) => {}
                (Some(s), false, _) => self.write(s),
                (Some(s), true, _) => self.field_writes.push(s.to_string()),
                (None, ..) => {}
            },
            Expr::Node(h, a) if h == "tuple" => a.iter().for_each(|x| self.target(x, false)),
            _ => {}
        }
    }
}

/// The variable at the root of a place such as `p.a[i][j]`, whether the path goes through a field,
/// and whether it goes through a `Ref` (`r[]`).
fn field_root(e: &Expr) -> (Option<&str>, bool, bool) {
    let (mut cur, mut field, mut via_ref) = (e, false, false);
    loop {
        match cur {
            Expr::Node(h, a) if h == "ref" => {
                via_ref |= a.len() == 1;
                cur = &a[0];
            }
            Expr::Node(h, a) if h == "." && a.len() == 2 && (a[1].is_head("inert") || a[1].is_head("quote")) => {
                field = true;
                cur = &a[0];
            }
            Expr::Sym(s) => return (Some(s.as_str()), field, via_ref),
            _ => return (None, field, via_ref),
        }
    }
}

fn is_slice(i: &Expr) -> bool {
    i.as_sym() == Some(":") || (i.is_head("call") && i.args()[0].as_sym() == Some(":"))
}

/// Could a parameter with this annotation be an array (or dictionary)?
fn may_be_array(t: Option<&Expr>) -> bool {
    let Some(t) = t else { return true };
    let name = match t {
        Expr::Sym(s) => s.as_str(),
        Expr::Node(h, a) if h == "curly" => a[0].as_sym().unwrap_or(""),
        _ => "",
    };
    ["Vector", "Matrix", "Array", "AbstractVector", "AbstractMatrix", "AbstractArray", "DenseArray", "VecOrMat", "Dict", "AbstractDict", "Set", "AbstractSet"].contains(&name)
}

/// Variables assigned plainly (`p = ...`): from then on `p` is not the caller's array.
fn plain_assignments(e: &Expr, out: &mut Vec<String>) {
    let Expr::Node(h, a) = e else { return };
    match h.as_str() {
        "->" | "function" => {}
        "=" | "+=" | "-=" | "*=" | "/=" | "^=" => {
            collect_lhs(&a[0], out);
            plain_assignments(&a[1], out);
        }
        "for" => {
            // loop variables shadow the parameter
            let specs: Vec<&Expr> = if a[0].is_head("block") { a[0].stmts().collect() } else { vec![&a[0]] };
            specs.iter().for_each(|s| collect_lhs(&s.args()[0], out));
            plain_assignments(&a[1], out);
        }
        _ => a.iter().for_each(|x| plain_assignments(x, out)),
    }
}

/// Is variable `p` (one of) the function's results?
fn is_returned(body: &Expr, p: &str) -> bool {
    fn mentions(e: &Expr, p: &str) -> bool {
        match e {
            Expr::Sym(s) => s == p,
            Expr::Node(h, a) if h == "tuple" || h == "parameters" => a.iter().any(|x| mentions(x, p)),
            Expr::Node(h, a) if h == "=" || h == "kw" => a.last().is_some_and(|x| mentions(x, p)),
            // a constructor's argument
            Expr::Node(h, a) if h == "call" => {
                let ctor = match &a[0] {
                    Expr::Sym(f) => f == "new" || f.starts_with(char::is_uppercase),
                    Expr::Node(h, _) => h == "curly",
                    _ => false,
                };
                (ctor || a[0].as_sym().is_some_and(crate::lower::is_inout)) && a[1..].iter().any(|x| mentions(x, p))
            }
            _ => false,
        }
    }
    fn last(e: &Expr, p: &str) -> bool {
        match e {
            Expr::Node(h, a) if h == "block" => a.iter().rfind(|x| !matches!(x, Expr::Line(_))).is_some_and(|x| last(x, p)),
            Expr::Node(h, a) if h == "if" || h == "elseif" => a[1..].iter().any(|x| last(x, p)),
            Expr::Node(h, a) if h == "let" || h == "try" => a.iter().any(|x| last(x, p)),
            Expr::Node(h, a) if h == "return" => a.first().is_some_and(|x| mentions(x, p)),
            Expr::Node(h, a) if h == "macrocall" => a.last().is_some_and(|x| last(x, p)),
            e => mentions(e, p),
        }
    }
    fn returns(e: &Expr, p: &str) -> bool {
        match e {
            Expr::Node(h, _) if h == "->" || h == "function" => false,
            Expr::Node(h, a) if h == "return" => a.first().is_some_and(|x| mentions(x, p)),
            Expr::Node(_, a) => a.iter().any(|x| returns(x, p)),
            _ => false,
        }
    }
    last(body, p) || returns(body, p)
}
