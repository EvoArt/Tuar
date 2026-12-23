//! Metaprogramming: code as values (`Expr`, `QuoteNode`, `LineNumberNode`), quoting with
//! interpolation, `eval`, user macros with hygiene, and printing expressions as Julia code.
//!
//! A quoted expression is kept as a template; evaluating the quote builds an `Expr` value from it
//! (a fresh one each time: `Expr` is mutable), with the values of its `$` interpolations. A macro is
//! a function called while its call is lowered, on the arguments as `Expr` values; what it returns
//! is turned back into syntax and lowered in place of the call.
//!
//! Hygiene: in the expansion, variables that the macro's own (not `esc`aped) code assigns get fresh
//! names, and its other names refer to the globals of the module that defines the macro.
use crate::builtins::{Kw, nargs, no_method};
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R, TuarError};
use crate::value::*;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use tuar_syntax::Expr;

/// Names starting with this refer to the global with the key after it, in any module.
pub const GREF: &str = "#gref#";

type Res<T> = Result<T, TuarError>;

fn struct_def(it: &Interp, name: &str) -> u32 {
    match it.global_value(name) {
        Some(Value::Type(t)) => match **t {
            Type::Struct(id) => id,
            _ => u32::MAX,
        },
        _ => u32::MAX,
    }
}

pub fn make_expr(it: &Interp, head: &str, args: Vec<Value>) -> Value {
    let def = struct_def(it, "Expr");
    let n = args.len();
    let args = Value::arr(Array { dims: vec![n], data: ArrData::Any(AnyVec::typed(args, &Type::Any)) });
    Value::MStruct(Rc::new(std::cell::RefCell::new(StructVal { def, fields: vec![Value::Sym(Rc::from(head)), args] })))
}

fn make_struct(it: &Interp, name: &str, fields: Vec<Value>) -> Value {
    Value::Struct(Rc::new(StructVal { def: struct_def(it, name), fields }))
}

/// The head and arguments of an `Expr` value.
pub fn expr_parts(it: &Interp, v: &Value) -> Option<(String, Vec<Value>)> {
    let Value::MStruct(s) = v else { return None };
    let s = s.borrow();
    if &*it.types.structs[s.def as usize].name != "Expr" || s.fields.len() != 2 {
        return None;
    }
    match (&s.fields[0], &s.fields[1]) {
        (Value::Sym(h), Value::Arr(a)) => Some((h.to_string(), a.to_values())),
        _ => None,
    }
}

// -------------------------------------------------------------------------- syntax <-> values

/// A syntax tree as a value. `subst` gives the values of `$` interpolations, in order.
fn to_value(it: &Interp, e: &Expr, depth: u32, subst: &mut std::vec::IntoIter<Value>, file: &str) -> Value {
    match e {
        Expr::Int(i) => Value::Int(*i),
        Expr::Float(x) => Value::Float(*x),
        Expr::UInt(u, bits) => crate::ints::fix(*u as u128, crate::ints::uw_of_bits(*bits)),
        Expr::Str(s) => Value::str(s),
        Expr::Char(c) => Value::Char(*c),
        Expr::Bool(b) => Value::Bool(*b),
        Expr::Nothing => Value::Nothing,
        Expr::Sym(s) => Value::Sym(Rc::from(s.as_str())),
        Expr::Line(l) => make_struct(it, "LineNumberNode", vec![Value::Int(*l as i64), Value::Sym(Rc::from(file))]),
        Expr::Node(h, a) if h == "$" && a.len() == 1 => {
            if depth == 1 {
                return subst.next().unwrap_or(Value::Nothing);
            }
            let x = to_value(it, &a[0], depth - 1, subst, file);
            make_expr(it, "$", vec![x])
        }
        Expr::Node(h, a) if h == "inert" && a.len() == 1 => {
            let x = to_value(it, &a[0], depth, subst, file);
            make_struct(it, "QuoteNode", vec![x])
        }
        Expr::Node(h, a) => {
            let depth = if h == "quote" { depth + 1 } else { depth };
            let mut out = Vec::with_capacity(a.len());
            for x in a {
                // `$(xs...)` splices
                match x {
                    Expr::Node(d, b) if d == "$" && depth == 1 && b.len() == 1 && b[0].is_head("...") => match subst.next() {
                        Some(Value::Arr(v)) => out.extend(v.to_values()),
                        Some(Value::Tuple(v)) => out.extend(v.iter().cloned()),
                        Some(v) => out.push(v),
                        None => {}
                    },
                    _ => out.push(to_value(it, x, depth, subst, file)),
                }
            }
            if h == "macrocall" && !matches!(a.get(1), Some(Expr::Line(_))) && !out.is_empty() {
                out.insert(1, make_struct(it, "LineNumberNode", vec![Value::Int(0), Value::Sym(Rc::from(file))]));
            }
            make_expr(it, h, out)
        }
    }
}

/// The interpolated expressions of a quote, in the order `to_value` takes their values.
pub fn interpolations<'e>(e: &'e Expr, depth: u32, out: &mut Vec<&'e Expr>) {
    let Expr::Node(h, a) = e else { return };
    if h == "$" && a.len() == 1 {
        if depth == 1 {
            out.push(if a[0].is_head("...") { &a[0].args()[0] } else { &a[0] });
        } else {
            interpolations(&a[0], depth - 1, out);
        }
        return;
    }
    let depth = if h == "quote" { depth + 1 } else { depth };
    a.iter().for_each(|x| interpolations(x, depth, out));
}

pub fn quote_value(it: &Interp, e: &Expr, values: Vec<Value>) -> Value {
    let file = it.file.clone();
    to_value(it, e, 1, &mut values.into_iter(), &file)
}

/// A value as syntax: what `eval` runs and macros return. Values that have no syntax of their own
/// (arrays, functions, ...) become references to hidden globals.
pub fn from_value(it: &mut Interp, v: &Value) -> Expr {
    if let Some((h, args)) = expr_parts(it, v) {
        let mut out: Vec<Expr> = args.iter().map(|x| from_value(it, x)).collect();
        if h == "macrocall" {
            out.retain(|x| !matches!(x, Expr::Line(_)));
        }
        return Expr::Node(h, out);
    }
    match v {
        Value::Int(i) => Expr::Int(*i),
        Value::Float(x) => Expr::Float(*x),
        Value::Fix(b, w) if !w.signed() && w.bits() <= 64 => Expr::UInt(b.get() as u64, w.bits() as u8),
        Value::Bool(b) => Expr::Bool(*b),
        Value::Str(s) => Expr::Str(s.to_string()),
        Value::Char(c) => Expr::Char(*c),
        Value::Nothing => Expr::Nothing,
        Value::Sym(s) => Expr::Sym(s.to_string()),
        Value::Struct(s) if &*it.types.structs[s.def as usize].name == "LineNumberNode" => Expr::Line(s.fields[0].as_i64().unwrap_or(0).max(0) as u32),
        Value::Struct(s) if &*it.types.structs[s.def as usize].name == "QuoteNode" => {
            let x = s.fields[0].clone();
            Expr::node("inert", vec![from_value(it, &x)])
        }
        // a module, by name
        _ => {
            let name = format!("{GREF}#const{}", it.globals.len());
            it.set_global(&name[GREF.len()..], v.clone());
            Expr::Sym(name)
        }
    }
}

// ------------------------------------------------------------------------------------ macros

/// The macro a macro call names, as (function, module it was defined in).
pub fn find_macro(it: &mut Interp, name: &Expr) -> Option<(u32, usize)> {
    // a macro the standard library defines (`@model`), loaded on first use
    let short = match name {
        Expr::Sym(s) => Some(s.as_str()),
        Expr::Node(h, a) if h == "." && a.len() == 2 => match &a[1] {
            Expr::Node(q, y) if (q == "inert" || q == "quote") && y.len() == 1 => y[0].as_sym(),
            e => e.as_sym(),
        },
        _ => None,
    };
    if let Some(s) = short.filter(|s| s.starts_with('@')).map(str::to_string) {
        let _ = it.load_stdlib_name(&s);
    }
    if it.macro_modules.is_empty() {
        return None;
    }
    let key = match name {
        Expr::Sym(s) => match s.strip_prefix(GREF) {
            Some(k) => k.to_string(),
            None => it.key_of(s),
        },
        Expr::Node(h, a) if h == "." && a.len() == 2 => {
            let m = it.module_of_expr(&a[0])?;
            let n = match &a[1] {
                Expr::Node(q, y) if (q == "inert" || q == "quote") && y.len() == 1 => y[0].as_sym()?,
                e => e.as_sym()?,
            };
            it.member_key(m, n)
        }
        _ => return None,
    };
    match it.global_value(&key) {
        Some(Value::Func(f)) => it.macro_modules.get(f).map(|m| (*f, *m)),
        _ => None,
    }
}

/// Expand a call of user macro `(fid, module)`.
pub fn expand(it: &mut Interp, fid: u32, module: usize, args: &[Expr], line: u32) -> Res<Expr> {
    let file = it.file.clone();
    let here = it.module_name(it.cur_module);
    let mut vals = vec![make_struct(it, "LineNumberNode", vec![Value::Int(line as i64), Value::Sym(Rc::from(file.as_str()))]), Value::Sym(Rc::from(here.as_str()))];
    for a in args.iter().filter(|a| !matches!(a, Expr::Line(_))) {
        vals.push(quote_value(it, a, vec![]));
    }
    let saved = it.line;
    let r = it.call_fid(fid, &mut vals, &[], None);
    it.line = saved;
    let v = r.map_err(|c| it.ctrl_to_error(c))?;
    let e = from_value(it, &v);
    Ok(hygienic(it, &e, module))
}

/// Apply hygiene to a macro's result.
fn hygienic(it: &mut Interp, e: &Expr, module: usize) -> Expr {
    let mut locals = HashSet::new();
    let mut globals = HashSet::new();
    assigned(e, &mut locals, &mut globals);
    let mut names = HashMap::new();
    for n in locals.difference(&globals) {
        it.gensym += 1;
        names.insert(n.clone(), format!("#{}#{n}", it.gensym));
    }
    rename(it, e, &names, module)
}

/// Variables the macro's own code assigns or declares.
fn assigned(e: &Expr, out: &mut HashSet<String>, globals: &mut HashSet<String>) {
    let Expr::Node(h, a) = e else { return };
    let mut lhs = |e: &Expr, out: &mut HashSet<String>| {
        let mut v = Vec::new();
        crate::lower::collect_lhs(e, &mut v);
        out.extend(v);
    };
    match h.as_str() {
        "escape" | "inert" | "quote" => return,
        // a definition's name is the module's (or the caller's, when escaped)
        "function" | "=" if a[0].is_head("call") || a[0].is_head("where") || (a[0].is_head("::") && a[0].args()[0].is_head("call")) => params(&a[0], out),
        "=" | "+=" | "-=" | "*=" | "/=" | "^=" | "÷=" | "%=" | "|=" | "&=" => lhs(&a[0], out),
        "->" => {
            let ps: Vec<&Expr> = if a[0].is_head("tuple") { a[0].args().iter().collect() } else { vec![&a[0]] };
            ps.iter().for_each(|p| param(p, out));
        }
        "local" => a.iter().for_each(|x| lhs(if x.is_head("=") { &x.args()[0] } else { x }, out)),
        "global" => {
            for x in a {
                let mut v = Vec::new();
                crate::lower::collect_lhs(if x.is_head("=") { &x.args()[0] } else { x }, &mut v);
                globals.extend(v);
            }
        }
        "try" => {
            if let Some(Expr::Sym(v)) = a.get(1) {
                out.insert(v.clone());
            }
        }
        // `(a = 1,)` and keyword arguments assign nothing
        "tuple" | "call" | "parameters" => {
            for x in a {
                if x.is_head("=") || x.is_head("kw") {
                    assigned(&x.args()[1], out, globals);
                } else {
                    assigned(x, out, globals);
                }
            }
            return;
        }
        _ => {}
    }
    a.iter().for_each(|x| assigned(x, out, globals));
}

fn params(sig: &Expr, out: &mut HashSet<String>) {
    match sig {
        Expr::Node(h, a) if h == "where" => {
            params(&a[0], out);
            for v in &a[1..] {
                param(if v.is_head("<:") { &v.args()[0] } else { v }, out);
            }
        }
        Expr::Node(h, a) if h == "::" => params(&a[0], out),
        Expr::Node(h, a) if h == "call" => a[1..].iter().for_each(|p| param(p, out)),
        _ => {}
    }
}

fn param(p: &Expr, out: &mut HashSet<String>) {
    match p {
        Expr::Sym(s) => {
            out.insert(s.clone());
        }
        Expr::Node(h, a) if h == "kw" || h == "=" || h == "..." || (h == "::" && a.len() == 2) => param(&a[0], out),
        Expr::Node(h, a) if h == "parameters" || h == "tuple" => a.iter().for_each(|x| param(x, out)),
        _ => {}
    }
}

fn rename(it: &Interp, e: &Expr, names: &HashMap<String, String>, module: usize) -> Expr {
    match e {
        Expr::Sym(s) => {
            if let Some(n) = names.get(s) {
                return Expr::Sym(n.clone());
            }
            if module != crate::modules::MAIN && !s.starts_with('#') {
                let k = it.member_key(module, s);
                if k != *s {
                    return Expr::Sym(format!("{GREF}{k}"));
                }
            }
            e.clone()
        }
        Expr::Node(h, a) if h == "escape" && a.len() == 1 => unescape(&a[0]),
        Expr::Node(h, _) if h == "inert" || h == "quote" => e.clone(),
        Expr::Node(h, a) if h == "kw" && a.len() == 2 => {
            let k = if let Expr::Sym(_) = a[0] { a[0].clone() } else { rename(it, &a[0], names, module) };
            Expr::Node(h.clone(), vec![k, rename(it, &a[1], names, module)])
        }
        // keyword parameters keep their names (callers use them)
        Expr::Node(h, a) if h == "tuple" => Expr::Node(
            h.clone(),
            a.iter()
                .map(|x| match x {
                    Expr::Node(h2, b) if h2 == "=" && b.len() == 2 => Expr::Node(h2.clone(), vec![b[0].clone(), rename(it, &b[1], names, module)]),
                    x => rename(it, x, names, module),
                })
                .collect(),
        ),
        Expr::Node(h, a) => Expr::Node(h.clone(), a.iter().map(|x| rename(it, x, names, module)).collect()),
        _ => e.clone(),
    }
}

fn unescape(e: &Expr) -> Expr {
    match e {
        Expr::Node(h, a) if h == "escape" && a.len() == 1 => unescape(&a[0]),
        Expr::Node(h, a) => Expr::Node(h.clone(), a.iter().map(unescape).collect()),
        _ => e.clone(),
    }
}

/// Define `macro name(args...) body end`.
pub fn define_macro(it: &mut Interp, a: &[Expr], line: u32) -> Res<Value> {
    let (name, args) = match &a[0] {
        Expr::Sym(s) => (s.clone(), Vec::new()),
        Expr::Node(h, c) if h == "call" => (c[0].as_sym().unwrap_or("?").to_string(), c[1..].to_vec()),
        _ => return Err(TuarError::new("invalid macro definition", line)),
    };
    let mname = format!("@{name}");
    let mut sig = vec![Expr::Sym(mname.clone()), Expr::sym("__source__"), Expr::sym("__module__")];
    sig.extend(args);
    let f = it.define_method_pub(&Expr::node("call", sig), a.get(1).unwrap_or(&Expr::Nothing), line)?;
    if let Value::Func(fid) = f {
        let m = it.cur_module;
        it.macro_modules.insert(fid, m);
    }
    Ok(f)
}

// --------------------------------------------------------------------------------- printing

/// Julia code for an expression, as `string(::Expr)` prints it (common forms).
pub fn code(it: &Interp, v: &Value) -> String {
    let mut p = Printer { it, out: String::new(), indent: 0 };
    p.value(v);
    p.out
}

/// The same for a syntax tree.
pub fn code_of(it: &Interp, e: &Expr) -> String {
    code(it, &quote_value(it, e, vec![]))
}

struct Printer<'a> {
    it: &'a Interp,
    out: String,
    indent: usize,
}

const ASSIGN: &[&str] = &["=", "+=", "-=", "*=", "/=", "^=", "÷=", "%=", "|=", "&=", ".=", ".+=", ".-=", ".*=", "./=", "//="];

impl Printer<'_> {
    fn s(&mut self, t: &str) {
        self.out.push_str(t);
    }
    fn nl(&mut self) {
        self.out.push('\n');
        for _ in 0..self.indent {
            self.out.push(' ');
        }
    }
    fn prec(&self, v: &Value) -> Option<u8> {
        let (h, a) = expr_parts(self.it, v)?;
        match h.as_str() {
            "call" if a.len() >= 3 => match &a[0] {
                Value::Sym(s) if tuar_syntax::parser::op_prec(s).is_some() => tuar_syntax::parser::op_prec(s).map(|p| p as u8),
                _ => None,
            },
            "&&" => tuar_syntax::parser::op_prec("&&").map(|p| p as u8).or(Some(4)),
            "||" => tuar_syntax::parser::op_prec("||").map(|p| p as u8).or(Some(3)),
            "comparison" => tuar_syntax::parser::op_prec("==").map(|p| p as u8),
            "if" | "->" => Some(1),
            h if ASSIGN.contains(&h) => Some(0),
            _ => None,
        }
    }
    fn value(&mut self, v: &Value) {
        if let Some((h, a)) = expr_parts(self.it, v) {
            return self.expr(&h, &a);
        }
        match v {
            Value::Sym(s) => self.s(s),
            Value::Struct(st) if &*self.it.types.structs[st.def as usize].name == "QuoteNode" => match &st.fields[0] {
                Value::Sym(s) if tuar_syntax::parser::op_prec(s).is_none() => {
                    self.s(":");
                    self.s(s);
                }
                x => {
                    self.s(":(");
                    self.value(&x.clone());
                    self.s(")");
                }
            },
            Value::Struct(st) if &*self.it.types.structs[st.def as usize].name == "LineNumberNode" => {
                let t = format!("#= {}:{} =#", self.it.types.print_str(&st.fields[1]), self.it.types.show(&st.fields[0]));
                self.s(&t);
            }
            v => {
                let t = self.it.types.show(v);
                self.s(&t);
            }
        }
    }
    fn list(&mut self, a: &[Value], sep: &str) {
        for (i, x) in a.iter().enumerate() {
            if i > 0 {
                self.s(sep);
            }
            self.arg(x);
        }
    }
    fn arg(&mut self, v: &Value) {
        match expr_parts(self.it, v) {
            Some((h, a)) if (h == "kw" || h == "=") && a.len() == 2 => {
                self.value(&a[0]);
                self.s(" = ");
                self.value(&a[1]);
            }
            _ => self.value(v),
        }
    }
    fn args(&mut self, a: &[Value]) {
        let (mut pos, mut kws) = (Vec::new(), Vec::new());
        for x in a {
            match expr_parts(self.it, x) {
                Some((h, k)) if h == "parameters" => kws = k,
                _ => pos.push(x.clone()),
            }
        }
        self.s("(");
        self.list(&pos, ", ");
        if !kws.is_empty() {
            self.s("; ");
            self.list(&kws, ", ");
        }
        self.s(")");
    }
    fn operand(&mut self, v: &Value, p: u8, tight: bool) {
        let paren = self.prec(v).is_some_and(|q| q < p || (q == p && tight));
        if paren {
            self.s("(");
        }
        self.value(v);
        if paren {
            self.s(")");
        }
    }
    fn callee(&mut self, v: &Value) {
        let paren = expr_parts(self.it, v).is_some_and(|(h, _)| !matches!(h.as_str(), "." | "curly" | "ref" | "call" | "$"));
        if paren {
            self.s("(");
        }
        self.value(v);
        if paren {
            self.s(")");
        }
    }
    fn block_body(&mut self, v: &Value) {
        self.indent += 4;
        let stmts = match expr_parts(self.it, v) {
            Some((h, a)) if h == "block" => a,
            _ => vec![v.clone()],
        };
        for x in &stmts {
            self.nl();
            self.value(x);
        }
        self.indent -= 4;
    }
    fn expr(&mut self, h: &str, a: &[Value]) {
        match h {
            "call" if !a.is_empty() => {
                if let Value::Sym(f) = &a[0] {
                    let f = f.to_string();
                    if let Some(p) = tuar_syntax::parser::op_prec(&f) {
                        let p = p as u8;
                        if a.len() == 3 || (a.len() > 3 && matches!(f.as_str(), "+" | "*")) {
                            let sep = if f == ":" { ":".to_string() } else { format!(" {f} ") };
                            let right = matches!(f.as_str(), "^" | "=>" | "→");
                            for (i, x) in a[1..].iter().enumerate() {
                                if i > 0 {
                                    self.s(&sep);
                                }
                                self.operand(x, p, if right { i == 0 } else { i > 0 });
                            }
                            return;
                        }
                        if a.len() == 2 && matches!(f.as_str(), "-" | "+" | "!" | "~" | "√") {
                            self.s(&f);
                            let paren = self.prec(&a[1]).is_some();
                            if paren {
                                self.s("(");
                            }
                            self.value(&a[1]);
                            if paren {
                                self.s(")");
                            }
                            return;
                        }
                        if f == ":" && a.len() == 4 {
                            return self.list(&a[1..], ":");
                        }
                    }
                    if f == "!" && a.len() == 2 {
                        self.s("!");
                        let paren = self.prec(&a[1]).is_some();
                        self.s(if paren { "(" } else { "" });
                        self.value(&a[1]);
                        self.s(if paren { ")" } else { "" });
                        return;
                    }
                }
                self.callee(&a[0]);
                self.args(&a[1..]);
            }
            "." if a.len() == 2 => {
                self.callee(&a[0]);
                self.s(".");
                match (&a[1], expr_parts(self.it, &a[1])) {
                    (_, Some((t, args))) if t == "tuple" => self.args(&args),
                    (Value::Struct(s), _) if &*self.it.types.structs[s.def as usize].name == "QuoteNode" => {
                        let x = s.fields[0].clone();
                        self.value(&x);
                    }
                    (x, _) => self.value(&x.clone()),
                }
            }
            "ref" if !a.is_empty() => {
                self.callee(&a[0]);
                self.s("[");
                self.list(&a[1..], ", ");
                self.s("]");
            }
            "curly" if !a.is_empty() => {
                self.callee(&a[0]);
                self.s("{");
                self.list(&a[1..], ", ");
                self.s("}");
            }
            "tuple" => {
                self.args(a);
                if a.len() == 1 && !matches!(expr_parts(self.it, &a[0]), Some((h, _)) if h == "parameters") {
                    self.out.pop();
                    self.s(",)");
                }
            }
            "vect" => {
                self.s("[");
                self.list(a, ", ");
                self.s("]");
            }
            "hcat" | "vcat" | "row" => {
                let (open, close) = if h == "row" { ("", "") } else { ("[", "]") };
                self.s(open);
                self.list(a, if h == "vcat" { "; " } else { " " });
                self.s(close);
            }
            "::" => {
                if a.len() == 2 {
                    self.callee(&a[0]);
                }
                self.s("::");
                if let Some(t) = a.last() {
                    self.value(&t.clone());
                }
            }
            "<:" | ">:" if a.len() == 2 => {
                self.value(&a[0]);
                self.s(&format!(" {h} "));
                self.value(&a[1]);
            }
            "..." => {
                self.callee(&a[0]);
                self.s("...");
            }
            "$" if a.len() == 1 => {
                self.s("$");
                self.callee(&a[0]);
            }
            "kw" if a.len() == 2 => self.arg(&Value::clone(&make_expr(self.it, "kw", a.to_vec()))),
            "&&" | "||" if a.len() == 2 => {
                let p = if h == "&&" { 4 } else { 3 };
                self.operand(&a[0], p, true);
                self.s(&format!(" {h} "));
                self.operand(&a[1], p, false);
            }
            "comparison" => self.list(a, " "),
            "->" if a.len() == 2 => {
                self.value(&a[0]);
                self.s("->");
                self.s("begin");
                self.block_body(&a[1]);
                self.nl();
                self.s("end");
            }
            _ if ASSIGN.contains(&h) && a.len() == 2 => {
                self.value(&a[0]);
                self.s(&format!(" {h} "));
                match expr_parts(self.it, &a[1]) {
                    // `f(x) = body`
                    Some((b, stmts)) if b == "block" && stmts.len() == 1 => self.value(&stmts[0]),
                    _ => self.value(&a[1]),
                }
            }
            "block" | "quote" => {
                self.s(if h == "block" { "begin" } else { "quote" });
                let b = if h == "quote" && a.len() == 1 { a[0].clone() } else { make_expr(self.it, "block", a.to_vec()) };
                self.block_body(&b);
                self.nl();
                self.s("end");
            }
            "if" | "elseif" => {
                self.s(h);
                self.s(" ");
                self.value(&a[0]);
                self.block_body(&a[1]);
                match a.get(2) {
                    Some(e) if expr_parts(self.it, e).is_some_and(|(h, _)| h == "elseif") => {
                        self.nl();
                        self.value(&e.clone());
                    }
                    Some(e) => {
                        self.nl();
                        self.s("else");
                        self.block_body(&e.clone());
                    }
                    None => {}
                }
                if h == "if" {
                    self.nl();
                    self.s("end");
                }
            }
            "for" | "while" | "function" | "let" | "macro" if a.len() >= 2 => {
                self.s(h);
                self.s(" ");
                self.arg(&a[0]);
                self.block_body(&a[1]);
                self.nl();
                self.s("end");
            }
            "return" => {
                self.s("return");
                if let Some(x) = a.first() {
                    self.s(" ");
                    self.value(&x.clone());
                }
            }
            "break" | "continue" => self.s(h),
            "global" | "local" | "const" => {
                self.s(h);
                self.s(" ");
                self.list(a, ", ");
            }
            "where" if a.len() >= 2 => {
                self.value(&a[0]);
                self.s(" where ");
                if a.len() > 2 {
                    self.s("{");
                }
                self.list(&a[1..], ", ");
                if a.len() > 2 {
                    self.s("}");
                }
            }
            "string" => {
                self.s("\"");
                for x in a {
                    match x {
                        Value::Str(t) => {
                            let r = tuar_syntax::fmt::repr_str(t);
                            self.s(&r[1..r.len() - 1]);
                        }
                        x => {
                            self.s("$(");
                            self.value(x);
                            self.s(")");
                        }
                    }
                }
                self.s("\"");
            }
            "macrocall" if !a.is_empty() => {
                self.value(&a[0]);
                for x in &a[1..] {
                    self.s(" ");
                    self.value(x);
                }
            }
            "generator" if a.len() >= 2 => {
                self.value(&a[0]);
                self.s(" for ");
                self.list(&a[1..], ", ");
            }
            "comprehension" if a.len() == 1 => {
                self.s("[");
                self.value(&a[0]);
                self.s("]");
            }
            "'" if a.len() == 1 => {
                self.callee(&a[0]);
                self.s("'");
            }
            _ => {
                self.s("$(Expr(:");
                self.s(h);
                for x in a {
                    self.s(", ");
                    let t = self.it.types.show(x);
                    self.s(&t);
                }
                self.s("))");
            }
        }
    }
}

/// How `show` and `print` show code values (`None`: not one).
pub fn show_code(it: &Interp, v: &Value, print: bool) -> Option<String> {
    let name = match v {
        Value::MStruct(s) => it.types.structs[s.borrow().def as usize].name.clone(),
        Value::Struct(s) => it.types.structs[s.def as usize].name.clone(),
        _ => return None,
    };
    match &*name {
        "Expr" => {
            let (h, _) = expr_parts(it, v)?;
            let c = code(it, v);
            Some(match (print, h.as_str()) {
                (true, _) => c,
                (false, "block") => format!("quote{}", c.strip_prefix("begin").unwrap_or(&c)),
                _ => format!(":({c})"),
            })
        }
        "QuoteNode" => {
            let c = code(it, v);
            Some(if print { c } else { format!(":({c})") })
        }
        "LineNumberNode" => {
            let c = code(it, v);
            Some(if print { c } else { format!(":({c})") })
        }
        _ => None,
    }
}

// ------------------------------------------------------------------------- @generated functions

/// A `@generated` function: its generator, run once per tuple of argument types, returns the
/// body of the method for those types. That method is defined as a hidden function in the
/// defining module, with the `where` variables as its first parameters, and cached.
pub struct Generated {
    name: String,
    module: usize,
    /// a closure: (where variables..., argument types...) -> code
    generator: Value,
    statics: Vec<String>,
    /// the generated method's parameters, after the `where` variables: the original ones without
    /// types (destructuring kept)
    params: Vec<Expr>,
    nfixed: usize,
    vararg: bool,
    cache: HashMap<String, Value>,
}

/// One parameter of a `@generated` signature: (name, vararg, parameter for the method that calls
/// the generator, parameter for the generated method).
fn gen_param(it: &mut Interp, p: &Expr) -> Option<(String, bool, Expr, Expr)> {
    let mut fresh = |it: &mut Interp| {
        it.gensym += 1;
        format!("#garg{}", it.gensym)
    };
    match p {
        Expr::Sym(s) => Some((s.clone(), false, p.clone(), p.clone())),
        Expr::Node(h, a) if h == "::" && a.len() == 1 => {
            let g = fresh(it);
            Some((g.clone(), false, Expr::node("::", vec![Expr::sym(&g), a[0].clone()]), Expr::sym(&g)))
        }
        Expr::Node(h, a) if h == "::" => {
            let (n, va, s, g) = gen_param(it, &a[0])?;
            Some((n, va, Expr::node("::", vec![s, a[1].clone()]), g))
        }
        Expr::Node(h, a) if h == "..." => {
            let (n, _, s, g) = gen_param(it, &a[0])?;
            Some((n, true, Expr::node("...", vec![s]), Expr::node("...", vec![g])))
        }
        Expr::Node(h, a) if h == "kw" || h == "=" => {
            let (n, va, s, g) = gen_param(it, &a[0])?;
            Some((n, va, Expr::node(h, vec![s, a[1].clone()]), g))
        }
        Expr::Node(h, _) if h == "tuple" => {
            let g = fresh(it);
            Some((g.clone(), false, Expr::sym(&g), p.clone()))
        }
        Expr::Node(h, a) if h == "macrocall" => gen_param(it, a[1..].iter().find(|x| !matches!(x, Expr::Line(_)))?),
        _ => None,
    }
}

/// `@generated function f(x::T, ...) where {T} body end`
pub fn define_generated(it: &mut Interp, def: &Expr, line: u32) -> Res<Value> {
    let bad = |m: &str| TuarError::new(format!("@generated: {m}"), line);
    let (sig, body) = match def {
        Expr::Node(h, a) if (h == "function" || h == "=") && a.len() == 2 => (&a[0], &a[1]),
        _ => return Err(bad("needs a function definition")),
    };
    // the call under `where` clauses and a return type; the where variables, outermost last
    let mut statics: Vec<String> = Vec::new();
    let mut s = sig;
    let mut wraps: Vec<(String, Vec<Expr>)> = Vec::new();
    loop {
        match s {
            Expr::Node(h, a) if h == "where" || (h == "::" && a.len() == 2 && (a[0].is_head("call") || a[0].is_head("where"))) => {
                if h == "where" {
                    for v in &a[1..] {
                        match v {
                            Expr::Sym(n) => statics.push(n.clone()),
                            Expr::Node(h2, b) if h2 == "<:" || h2 == ">:" => statics.extend(b[0].as_sym().map(String::from)),
                            _ => {}
                        }
                    }
                }
                wraps.push((h.clone(), a[1..].to_vec()));
                s = &a[0];
            }
            _ => break,
        }
    }
    let Expr::Node(h, call) = s else { return Err(bad("invalid signature")) };
    if h != "call" || call.is_empty() {
        return Err(bad("invalid signature"));
    }
    // `(f::F)(args...)`: the object is the first parameter
    let functor = call[0].is_head("::");
    let mut new_call = Vec::new();
    let (mut names, mut gparams, mut nfixed, mut vararg) = (Vec::new(), Vec::new(), 0, false);
    for (i, p) in call.iter().enumerate() {
        if (i == 0 && !functor) || p.is_head("parameters") {
            new_call.push(p.clone());
            continue;
        }
        let (n, va, sp, gp) = gen_param(it, p).ok_or_else(|| bad(&format!("unsupported parameter `{}`", code_of(it, p))))?;
        if va {
            vararg = true;
        } else {
            nfixed += 1;
        }
        names.push(n);
        new_call.push(sp);
        gparams.push(gp);
    }
    let name = match &call[0] {
        Expr::Sym(n) => n.clone(),
        Expr::Node(h, x) if h == "." => x.last().and_then(|e| if let Expr::Node(_, y) = e { y.first().and_then(|z| z.as_sym()) } else { e.as_sym() }).unwrap_or("f").to_string(),
        _ => "functor".to_string(),
    };
    // the generator: argument names stand for the arguments' types
    let gen_params: Vec<Expr> = statics.iter().chain(names.iter()).map(|n| Expr::sym(n)).collect();
    let generator = eval_expr(it, it.cur_module, &Expr::node("->", vec![Expr::node("tuple", gen_params), body.clone()])).map_err(|c| it.ctrl_to_error(c))?;
    let id = it.generated.len();
    it.generated.push(Generated { name, module: it.cur_module, generator, statics: statics.clone(), params: gparams, nfixed, vararg, cache: HashMap::new() });
    // the method: `#gencall(id, (where variables...), (arguments...))`
    if it.global_value("#gencall").is_none() {
        let f = it.builtin_fid("#gencall");
        it.set_global("#gencall", Value::Func(f));
    }
    let args: Vec<Expr> = names
        .iter()
        .enumerate()
        .map(|(i, n)| if vararg && i == names.len() - 1 { Expr::node("...", vec![Expr::sym(n)]) } else { Expr::sym(n) })
        .collect();
    let statics_t = Expr::node("tuple", statics.iter().map(|n| Expr::sym(n)).collect());
    let gbody = Expr::call(&format!("{GREF}#gencall"), vec![Expr::Int(id as i64), statics_t, Expr::node("tuple", args)]);
    let mut new_sig = Expr::Node("call".into(), new_call);
    for (h, rest) in wraps.into_iter().rev() {
        let mut a = vec![new_sig];
        a.extend(rest);
        new_sig = Expr::Node(h, a);
    }
    it.define_method_pub(&new_sig, &gbody, line)
}

/// `#gencall(id, (where variables...), (arguments...))`: run `@generated` function `id`.
fn b_gencall(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let id = uz(crate::builtins::to_i64(it, &a[0])?);
    let (Value::Tuple(statics), Value::Tuple(args)) = (&a[1], &a[2]) else { return Err(it.err("internal error: #gencall")) };
    let (statics, args) = (statics.to_vec(), args.to_vec());
    let (nfixed, vararg) = (it.generated[id].nfixed, it.generated[id].vararg);
    let mut types = Vec::with_capacity(nfixed + 1);
    for v in &args[..nfixed.min(args.len())] {
        types.push(crate::builtins::b_typeof(it, &mut vec![v.clone()], &[])?);
    }
    if vararg {
        let mut rest = Vec::new();
        for v in &args[nfixed.min(args.len())..] {
            rest.push(crate::builtins::b_typeof(it, &mut vec![v.clone()], &[])?);
        }
        types.push(Value::tuple(rest));
    }
    let mut key = String::new();
    for v in statics.iter().chain(types.iter()) {
        key.push_str(&crate::builtins::show_string(it, v)?);
        key.push('\u{1}');
    }
    let f = match it.generated[id].cache.get(&key) {
        Some(f) => f.clone(),
        None => {
            let generator = it.generated[id].generator.clone();
            let mut gargs: Vec<Value> = statics.iter().cloned().chain(types).collect();
            let code = it.call_value(&generator, &mut gargs, &[])?;
            let body = from_value(it, &code);
            let g = &it.generated[id];
            let fname = format!("#{}#generated{}", g.name, g.cache.len() + 1);
            let mut params: Vec<Expr> = vec![Expr::sym(&fname)];
            params.extend(g.statics.iter().map(|n| Expr::sym(n)));
            params.extend(g.params.iter().cloned());
            let module = g.module;
            let def = Expr::node("function", vec![Expr::Node("call".into(), params), body]);
            let f = eval_expr(it, module, &def)?;
            it.generated[id].cache.insert(key, f.clone());
            f
        }
    };
    let mut cargs: Vec<Value> = statics;
    cargs.extend(args);
    it.call_value(&f, &mut cargs, &[])
}

// --------------------------------------------------------------------------------- builtins

/// `#quote(k, values...)`: the `Expr` of template `k`.
fn b_quote(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let k = uz(crate::builtins::to_i64(it, &a[0])?);
    let e = it.quotes[k].clone();
    let vals = a.split_off(1);
    Ok(quote_value(it, &e, vals))
}

fn module_arg(it: &Interp, v: &Value) -> Option<usize> {
    match v {
        Value::Int(m) => Some(uz(*m)),
        Value::Sym(s) => {
            let mut m = crate::modules::MAIN;
            for part in s.split('.').filter(|p| *p != "Main") {
                m = it.modules[m].modules.get(part).copied().or_else(|| it.packages.get(part).copied())?;
            }
            Some(m)
        }
        _ => None,
    }
}

pub fn eval_expr(it: &mut Interp, m: usize, e: &Expr) -> R {
    let (saved, line) = (std::mem::replace(&mut it.cur_module, m), it.line);
    let block = Expr::node("toplevel", vec![e.clone()]);
    it.prescan_toplevel(&block);
    let r = it.run_stmt_pub(e, line);
    it.cur_module = saved;
    it.line = line;
    r.map_err(|mut e| {
        // (the frames of the code `eval` ran)
        e.trace.retain(|f| &*f.0 != "top-level scope");
        Ctrl::Err(Box::new(e))
    })
}

/// `#eval(module, x)`
fn b_eval(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "eval", a, 2, 2)?;
    let Some(m) = module_arg(it, &a[0]) else { return Err(no_method(it, "eval", a)) };
    let x = a.pop().unwrap();
    let e = from_value(it, &x);
    eval_expr(it, m, &e)
}

/// `Base.include(m, path)`: run a file's statements in module `m`.
pub fn include_in(it: &mut Interp, a: &mut Vec<Value>) -> R {
    let (Some(m), Value::Str(path)) = (module_arg(it, &a[0]), a[1].clone()) else { return Err(no_method(it, "include", a)) };
    let full = std::path::Path::new(&it.file).parent().map(|p| p.to_path_buf()).unwrap_or_default().join(&*path);
    let src = std::fs::read_to_string(&full).map_err(|e| it.err(format!("SystemError: opening file \"{}\": {e}", full.display())))?;
    let ast = tuar_syntax::parse_toplevel(&src).map_err(|e| it.err(format!("syntax: {}\n  in {}:{}", e.msg, full.display(), e.line)))?;
    let saved = std::mem::replace(&mut it.file, full.display().to_string());
    let mut r = Ok(Value::Nothing);
    for s in ast.stmts() {
        r = eval_expr(it, m, s);
        if r.is_err() {
            break;
        }
    }
    it.file = saved;
    r
}

fn b_parse_code(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some(Value::Str(s)) = a.first() else { return Err(no_method(it, "Meta.parse", a)) };
    let ast = tuar_syntax::parse_toplevel(s).map_err(|e| it.err(format!("ParseError: {}", e.msg)))?;
    let stmts: Vec<Expr> = ast.stmts().cloned().collect();
    let e = match stmts.len() {
        0 => return Ok(Value::Nothing),
        1 => stmts.into_iter().next().unwrap(),
        _ => Expr::node("toplevel", stmts),
    };
    Ok(quote_value(it, &e, vec![]))
}

/// `Meta.isexpr(x, head[, n])`
fn b_isexpr(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "Meta.isexpr", a, 2, 3)?;
    let Some((h, args)) = expr_parts(it, &a[0]) else { return Ok(Value::Bool(false)) };
    let head = match &a[1] {
        Value::Sym(s) => **s == *h,
        v => crate::builtins::values_of(it, &v.clone())?.iter().any(|s| matches!(s, Value::Sym(s) if **s == *h)),
    };
    Ok(Value::Bool(head && a.get(2).is_none_or(|n| n.as_i64() == Some(args.len() as i64))))
}

fn b_expr(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some(Value::Sym(h)) = a.first().cloned() else { return Err(no_method(it, "Expr", a)) };
    let args = a.split_off(1);
    Ok(make_expr(it, &h, args))
}

fn b_gensym(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    it.gensym += 1;
    let tag = match a.first() {
        Some(Value::Sym(s)) => s.to_string(),
        Some(Value::Str(s)) => s.to_string(),
        _ => String::new(),
    };
    Ok(Value::Sym(Rc::from(format!("##{tag}#{}", it.gensym).as_str())))
}

fn b_esc(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "esc", a, 1, 1)?;
    let x = a.pop().unwrap();
    Ok(make_expr(it, "escape", vec![x]))
}

/// `macroexpand(m, x)`
fn b_macroexpand(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "macroexpand", a, 2, 2)?;
    let m = module_arg(it, &a[0]).unwrap_or(0);
    let x = a[1].clone();
    let e = from_value(it, &x);
    let saved = std::mem::replace(&mut it.cur_module, m);
    let r = expand_all(it, &e);
    it.cur_module = saved;
    let e = r?;
    Ok(quote_value(it, &e, vec![]))
}

fn expand_all(it: &mut Interp, e: &Expr) -> Result<Expr, Ctrl> {
    if let Expr::Node(h, a) = e {
        if h == "macrocall" {
            if let Some((f, m)) = find_macro(it, &a[0]) {
                let x = expand(it, f, m, &a[1..], it.line)?;
                return expand_all(it, &x);
            }
        }
        let mut out = Vec::with_capacity(a.len());
        for x in a {
            out.push(expand_all(it, x)?);
        }
        return Ok(Expr::Node(h.clone(), out));
    }
    Ok(e.clone())
}

/// `names(m)`: what module `m` exports.
fn b_names(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "names", a, 1, 1)?;
    let Some(m) = module_arg(it, &a[0]) else { return Err(no_method(it, "names", a)) };
    let mut v: Vec<Sym> = it.modules[m].exports.clone();
    v.push(it.modules[m].name.clone());
    v.sort();
    Ok(Value::arr(Array::vec_any(v.into_iter().map(Value::Sym).collect())))
}

pub fn register(it: &mut Interp) {
    for (name, f) in [
        ("#quote", b_quote as crate::interp::Builtin),
        ("#eval", b_eval),
        ("_meta_parse", b_parse_code),
        ("_meta_isexpr", b_isexpr),
        ("#Expr", b_expr),
        ("gensym", b_gensym),
        ("esc", b_esc),
        ("macroexpand", b_macroexpand),
        ("names", b_names),
        ("#gencall", b_gencall),
    ] {
        it.def_builtin(name, f);
    }
}
