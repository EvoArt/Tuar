//! Warnings, given when a function is defined, about code that silently computes something else than
//! in Julia because Tuar's arrays are values (PLAN.md decision 4):
//!
//! - a function that changes an argument in place, where the caller will not see the change: one
//!   not called `f!`, or `f!` changing an argument other than its first;
//! - writing through a variable bound to a view, which in Tuar is a copy of the slice.
//!
//! The checks are conservative: a parameter that is reassigned or returned is never reported, and a
//! field write (`p.x = v`) never is, since mutable structs are shared as in Julia. `TUAR_WARN=0`
//! silences the warnings.
use crate::interp::Interp;
use crate::lower::{ParamSpec, collect_lhs, view_of};
use std::collections::HashSet;
use tuar_syntax::Expr;

pub fn check_function(it: &mut Interp, name: &str, params: &[ParamSpec], body: &Expr, line: u32) {
    if name.starts_with('@') {
        return;
    }
    let mut ck = Check { it, writes: Vec::new(), views: HashSet::new(), view_writes: Vec::new() };
    ck.walk(body, false);
    let (writes, view_writes) = (std::mem::take(&mut ck.writes), std::mem::take(&mut ck.view_writes));
    let mut assigned = Vec::new();
    plain_assignments(body, &mut assigned);
    let anonymous = name.starts_with('#');
    let inout = crate::lower::is_inout(name);
    for (k, p) in params.iter().enumerate() {
        let Some(pname) = &p.name else { continue };
        if !writes.contains(pname) || (inout && k == 0) || p.vararg || assigned.contains(pname) || !may_be_array(p.ty.as_ref()) || is_returned(body, pname) {
            continue;
        }
        let what = if anonymous { "this function".to_string() } else { format!("`{name}`") };
        let fix = if inout {
            "Only the first argument of a `!` function is written back: make it the first, or return it.".to_string()
        } else if anonymous {
            format!("Return `{pname}` instead.")
        } else {
            format!("Rename it `{name}!` (Tuar writes the first argument back) or return `{pname}`.")
        };
        warn(it, line, format!("{what} changes its argument `{pname}` in place, but Tuar passes arrays by value, so the caller's array is unchanged. {fix}"));
    }
    for v in view_writes {
        warn(it, line, format!("`{v}` is a view in Julia but a copy in Tuar: writing to `{v}` does not change the array it was taken from. Index that array directly."));
    }
}

/// Record a warning (and print it, unless `TUAR_WARN=0` or the embedder collects output).
pub fn warn(it: &mut Interp, line: u32, msg: String) {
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
                        if let Some(Expr::Sym(x)) = a[1..].iter().find(|x| !x.is_head("parameters")) {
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
            Expr::Node(h, a) if h == "ref" => {
                let mut root = &a[0];
                while root.is_head("ref") {
                    root = &root.args()[0];
                }
                // (`r[] = v` is a `Ref`, shared as in Julia)
                if let (Expr::Sym(s), true) = (root, a.len() > 1) {
                    self.write(s);
                }
            }
            Expr::Node(h, a) if h == "tuple" => a.iter().for_each(|x| self.target(x, false)),
            _ => {}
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
