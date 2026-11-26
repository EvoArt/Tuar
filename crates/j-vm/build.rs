//! Index the standard-library files written in J (`src/stdlib/*.j`): for each file, the names it
//! defines at top level. The runtime loads a file the first time one of its names is used (or on
//! `using <Module>`), so start-up does not pay for parsing the whole standard library.
use j_syntax::Expr;
use std::fmt::Write;

/// (file, modules that load it)
const FILES: &[(&str, &[&str])] = &[("distributions.j", &["Distributions", "StatsFuns"]), ("linalg.j", &["LinearAlgebra"])];

fn sym(e: &Expr) -> Option<&str> {
    match e {
        Expr::Sym(s) => Some(s),
        Expr::Node(h, a) if h == "curly" || h == "<:" || h == "where" || h == "::" => sym(&a[0]),
        _ => None,
    }
}

/// Name defined by a top-level statement (None for methods of qualified functions like `Base.show`).
fn defined(e: &Expr, out: &mut Vec<String>) {
    match e {
        Expr::Node(h, a) if h == "struct" => out.extend(sym(&a[1]).map(String::from)),
        Expr::Node(h, a) if h == "abstract" => out.extend(sym(&a[0]).map(String::from)),
        Expr::Node(h, a) if h == "const" => defined(&a[0], out),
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
                Expr::Node(h, b) if h == "call" => out.extend(sym(&b[0]).map(String::from)),
                Expr::Sym(s) => out.push(s.clone()),
                _ => {}
            }
        }
        Expr::Node(h, a) if h == "macrocall" && a.len() > 2 => defined(&a[2], out),
        _ => {}
    }
}

fn main() {
    let dir = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("src/stdlib");
    let mut code = String::from("/// (file, source, modules that load it, names it defines)\npub static STDLIB: &[(&str, &str, &[&str], &[&str])] = &[\n");
    for (file, modules) in FILES {
        let path = dir.join(file);
        println!("cargo:rerun-if-changed={}", path.display());
        let src = std::fs::read_to_string(&path).unwrap();
        let ast = j_syntax::parse_toplevel(&src).unwrap_or_else(|e| panic!("{file}:{}: {}", e.line, e.msg));
        let mut names = Vec::new();
        for s in ast.args() {
            defined(s, &mut names);
        }
        names.sort();
        names.dedup();
        let _ = writeln!(code, "    ({file:?}, include_str!({:?}), &{modules:?}, &{names:?}),", path.display().to_string());
    }
    code.push_str("];\n");
    let out = std::path::Path::new(&std::env::var("OUT_DIR").unwrap()).join("stdlib_index.rs");
    std::fs::write(out, code).unwrap();
}
