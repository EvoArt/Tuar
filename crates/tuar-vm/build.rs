//! Index the standard-library files written in Tuar (`src/stdlib/*.tuar`) statement by statement, so the
//! runtime parses and runs only what a program uses:
//!
//! - every top-level statement (statements sharing a line form one group) with its byte range,
//!   first line, the names it defines, and the standard-library types its signature mentions;
//! - loading a type loads its definition and every method whose signature mentions it
//!   (`logpdf(d::Normal, x)`, `show(io, d::Normal)`); loading a function name loads its methods
//!   that mention no standard-library type. A method on a type can only be called once a value of
//!   the type exists, so dispatch always sees every method that could apply.
use tuar_syntax::Expr;
use std::collections::HashSet;
use std::fmt::Write;

/// (file, modules accepted by `using`)
const FILES: &[(&str, &[&str])] = &[("distributions.tuar", &["Distributions", "StatsFuns"]), ("linalg.tuar", &["LinearAlgebra"]), ("sparse.tuar", &["SparseArrays"]), ("dataframes.tuar", &["DataFrames", "CSV", "Tables"]), ("models.tuar", &["GLM", "StatsModels"]), ("display.tuar", &[]), ("brms.tuar", &["PracticalBayesianRegression", "brms"]), ("ppl.tuar", &["PPL", "PracticalBayes", "Turing"]), ("plotting.tuar", &[]), ("base.tuar", &[]), ("cartesian.tuar", &[]), ("delimited.tuar", &["DelimitedFiles"]), ("dates.tuar", &["Dates"]), ("base64.tuar", &["Base64"]), ("pkg.tuar", &["Pkg"]), ("intervals.tuar", &[]), ("splines.tuar", &[]), ("ml.tuar", &["ML"]), ("mltrees.tuar", &[]), ("mlextra.tuar", &[]), ("bart.tuar", &[]), ("gp.tuar", &[]), ("gpu.tuar", &[]), ("mlnets.tuar", &[]), ("autodiff.tuar", &["ForwardDiff"]), ("test.tuar", &["Test"])];

fn sym(e: &Expr) -> Option<&str> {
    match e {
        Expr::Sym(s) => Some(s),
        Expr::Node(h, a) if h == "curly" || h == "<:" || h == "where" || h == "::" => sym(&a[0]),
        _ => None,
    }
}

/// The call of a method definition's left-hand side (under `where` / return-type annotations).
fn def_call(e: &Expr) -> Option<&Expr> {
    match e {
        Expr::Node(h, a) if h == "function" || h == "=" => {
            let mut lhs = &a[0];
            while let Expr::Node(h, b) = lhs {
                if h == "where" || h == "::" {
                    lhs = &b[0];
                } else {
                    break;
                }
            }
            match lhs {
                Expr::Node(h, _) if h == "call" => Some(lhs),
                _ => None,
            }
        }
        Expr::Node(h, a) if h == "macrocall" && a.len() > 2 => def_call(&a[2]),
        _ => None,
    }
}

/// Names a top-level statement defines.
fn defined(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Node(h, a) if h == "struct" => out.extend(sym(&a[1]).map(String::from)),
        Expr::Node(h, a) if h == "abstract" => out.extend(sym(&a[0]).map(String::from)),
        Expr::Node(h, a) if h == "const" => defined(&a[0], out),
        // `macro m(...)` defines `@m`
        Expr::Node(h, a) if h == "macro" => out.extend(sym(&a[0]).or_else(|| match &a[0] { Expr::Node(c, x) if c == "call" => sym(&x[0]), _ => None }).map(|s| format!("@{s}"))),
        Expr::Node(h, a) if (h == "function" || h == "=") && def_call(e).is_none() => {
            if let Expr::Sym(s) = &a[0] {
                out.push(s.clone());
            }
        }
        Expr::Node(h, a) if h == "macrocall" && a.len() > 2 => defined(&a[2], out),
        _ => {
            if let Some(Expr::Node(_, c)) = def_call(e) {
                // `Base.show(...)` defines no new name
                out.extend(c.first().and_then(sym).map(String::from));
            }
        }
    }
}

/// Every symbol under `::` annotations (and `where` bounds) of an expression.
fn annotated(e: &Expr, out: &mut Vec<String>) {
    if let Expr::Node(h, a) = e {
        if h == "::" {
            let t = a.last().unwrap();
            all_syms(t, out);
        }
        for x in a {
            annotated(x, out);
        }
    }
}

fn all_syms(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Sym(s) => out.push(s.clone()),
        Expr::Node(_, a) => a.iter().for_each(|x| all_syms(x, out)),
        _ => {}
    }
}

/// Standard-library types the signature of a method definition mentions.
fn sig_types(e: &Expr, types: &HashSet<String>, out: &mut Vec<String>) {
    let mut lhs = match e {
        Expr::Node(h, a) if h == "function" || h == "=" => &a[0],
        Expr::Node(h, a) if h == "macrocall" && a.len() > 2 => return sig_types(&a[2], types, out),
        _ => return,
    };
    let mut syms = Vec::new();
    while let Expr::Node(h, b) = lhs {
        if h == "where" {
            b[1..].iter().for_each(|x| all_syms(x, &mut syms));
            lhs = &b[0];
        } else if h == "::" {
            lhs = &b[0];
        } else {
            break;
        }
    }
    if let Expr::Node(h, c) = lhs {
        if h == "call" {
            // (from the callee on: `(net::Network1)(x)` belongs to `Network1`)
            c.iter().for_each(|x| annotated(x, &mut syms));
        }
    }
    let mut syms: Vec<String> = syms.into_iter().filter(|s| types.contains(s)).collect();
    // `SparseMatrixCSC + UniformScaling` is needed only once there are sparse matrices, not
    // whenever a program uses `I`
    if syms.iter().any(|s| s == "SparseMatrixCSC") {
        syms.retain(|s| s == "SparseMatrixCSC");
    }
    out.extend(syms);
}

fn types_defined(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::Node(h, a) if h == "struct" => out.extend(sym(&a[1]).map(String::from)),
        Expr::Node(h, a) if h == "abstract" => out.extend(sym(&a[0]).map(String::from)),
        // a documented type: `"""..."""` before `struct T`
        Expr::Node(h, a) if h == "macrocall" => a[1..].iter().for_each(|x| types_defined(x, out)),
        _ => {}
    }
}

fn main() {
    let dir = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/stdlib");
    let srcs: Vec<(String, Expr)> = FILES
        .iter()
        .map(|(file, _)| {
            let path = dir.join(file);
            println!("cargo:rerun-if-changed={}", path.display());
            let src = std::fs::read_to_string(&path).unwrap();
            let ast = tuar_syntax::parse_toplevel(&src).unwrap_or_else(|e| panic!("{file}:{}: {}", e.line, e.msg));
            (src, ast)
        })
        .collect();
    let mut types = HashSet::new();
    for (_, ast) in &srcs {
        ast.args().iter().for_each(|s| types_defined(s, &mut types));
    }
    let mut code = String::from("/// (file, source, modules accepted by `using`, names it defines)\npub static STDLIB: &[(&str, &str, &[&str], &[&str])] = &[\n");
    let mut stmts = String::from(
        "/// Top-level statement groups: (file, byte start, byte end, first line, names defined, standard-library types in the signature)\npub static STDLIB_STMTS: &[(u16, u32, u32, u32, &[&str], &[&str])] = &[\n",
    );
    for (fi, ((file, modules), (src, ast))) in FILES.iter().zip(&srcs).enumerate() {
        // byte offset of the start of each line (1-based)
        let mut line_start = vec![0usize, 0];
        for (i, b) in src.bytes().enumerate() {
            if b == b'\n' {
                line_start.push(i + 1);
            }
        }
        line_start.push(src.len());
        let mut groups: Vec<(u32, Vec<String>, Vec<String>)> = Vec::new();
        let mut line = 0;
        let mut all = Vec::new();
        for s in ast.args() {
            if let Expr::Line(n) = s {
                line = *n;
                continue;
            }
            let mut d = Vec::new();
            defined(s, &mut d);
            let mut t = Vec::new();
            sig_types(s, &types, &mut t);
            all.extend(d.iter().cloned());
            match groups.last_mut() {
                Some(g) if g.0 == line => {
                    g.1.extend(d);
                    g.2.extend(t);
                }
                _ => groups.push((line, d, t)),
            }
        }
        for (k, (l, d, t)) in groups.iter().enumerate() {
            let start = line_start[*l as usize];
            let end = groups.get(k + 1).map_or(src.len(), |g| line_start[g.0 as usize]);
            let mut d = d.clone();
            d.sort();
            d.dedup();
            let mut t: Vec<String> = t.iter().filter(|x| !d.contains(x)).cloned().collect();
            t.sort();
            t.dedup();
            let _ = writeln!(stmts, "    ({fi}, {start}, {end}, {l}, &{d:?}, &{t:?}),");
        }
        all.sort();
        all.dedup();
        let _ = writeln!(code, "    ({file:?}, include_str!({:?}), &{modules:?}, &{all:?}),", dir.join(file).display().to_string());
    }
    code.push_str("];\n");
    stmts.push_str("];\n");
    let mut tys: Vec<&String> = types.iter().collect();
    tys.sort();
    let _ = writeln!(code, "{stmts}\n/// Types the standard-library files define.\npub static STDLIB_TYPES: &[&str] = &{tys:?};");
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("stdlib_index.rs");
    std::fs::write(out, code).unwrap();
}
