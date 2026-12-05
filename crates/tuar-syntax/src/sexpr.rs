//! Normalised S-expression printer; must agree with `tools/syntax/sexpr.jl`.
use crate::expr::Expr;
use crate::fmt::{fmt_float, repr_char, repr_str};

pub fn sexpr(e: &Expr) -> String {
    let mut s = String::new();
    write(e, &mut s);
    s
}

fn write(e: &Expr, out: &mut String) {
    match e {
        Expr::Int(i) => out.push_str(&i.to_string()),
        Expr::UInt(u, bits) => out.push_str(&format!("0x{u:0w$x}", w = (*bits / 4) as usize)),
        Expr::Float(x) => out.push_str(&fmt_float(*x)),
        Expr::Str(s) => out.push_str(&repr_str(s)),
        Expr::Char(c) => out.push_str(&repr_char(*c)),
        Expr::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Expr::Nothing => out.push_str("nothing"),
        Expr::Sym(s) => out.push_str(s),
        Expr::Line(_) => {}
        Expr::Node(h, args) => {
            out.push('(');
            out.push_str(h);
            for a in args {
                if matches!(a, Expr::Line(_)) {
                    continue;
                }
                out.push(' ');
                write(a, out);
            }
            out.push(')');
        }
    }
}
