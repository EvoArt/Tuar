//! Derivatives of the one-argument built-in functions, as small expressions in `x` and `y = f(x)`
//! so that reverse mode, forward mode and broadcasts share them (`Gen::expr` evaluates one on
//! scalars or elementwise on arrays). Conventions follow ChainRules.jl; at a kink the derivative
//! is the one-sided value used there (`abs` is handled separately: zero at zero).
use tuar_vm::lower::BinOp;
use std::f64::consts::{LN_2, LN_10, PI};

#[derive(Clone, Debug)]
pub enum E {
    X,
    Y,
    C(f64),
    Neg(Box<E>),
    Bin(BinOp, Box<E>, Box<E>),
    /// A call of a one-argument built-in.
    Call(&'static str, Box<E>),
}

impl E {
    pub fn uses_x(&self) -> bool {
        match self {
            E::X => true,
            E::Y | E::C(_) => false,
            E::Neg(a) | E::Call(_, a) => a.uses_x(),
            E::Bin(_, a, b) => a.uses_x() || b.uses_x(),
        }
    }
    pub fn uses_y(&self) -> bool {
        match self {
            E::Y => true,
            E::X | E::C(_) => false,
            E::Neg(a) | E::Call(_, a) => a.uses_y(),
            E::Bin(_, a, b) => a.uses_y() || b.uses_y(),
        }
    }
}

fn c(x: f64) -> E {
    E::C(x)
}
fn neg(a: E) -> E {
    E::Neg(Box::new(a))
}
fn add(a: E, b: E) -> E {
    E::Bin(BinOp::Add, Box::new(a), Box::new(b))
}
fn sub(a: E, b: E) -> E {
    E::Bin(BinOp::Sub, Box::new(a), Box::new(b))
}
fn mul(a: E, b: E) -> E {
    E::Bin(BinOp::Mul, Box::new(a), Box::new(b))
}
fn div(a: E, b: E) -> E {
    E::Bin(BinOp::Div, Box::new(a), Box::new(b))
}
fn call(f: &'static str, a: E) -> E {
    E::Call(f, Box::new(a))
}
fn x2() -> E {
    mul(E::X, E::X)
}

/// d/dx f(x) for the built-in `name`, if Tuar has a rule for it.
pub fn d1(name: &str) -> Option<E> {
    use E::{X, Y};
    let two_over_sqrtpi = 2.0 / PI.sqrt();
    Some(match name {
        "sqrt" | "√" => div(c(0.5), Y),
        // (scalar `abs` is handled separately; this is `abs.`: zero at zero, as `sign`)
        "abs" => call("sign", X),
        "float" => c(1.0),
        "sign" => c(0.0),
        "abs2" => mul(c(2.0), X),
        "cbrt" => div(c(1.0 / 3.0), mul(Y, Y)),
        "exp" => Y,
        "inv" => neg(mul(Y, Y)),
        "exp2" => mul(Y, c(LN_2)),
        "exp10" => mul(Y, c(LN_10)),
        "expm1" => add(Y, c(1.0)),
        "log" => div(c(1.0), X),
        "log2" => div(c(1.0 / LN_2), X),
        "log10" => div(c(1.0 / LN_10), X),
        "log1p" => div(c(1.0), add(c(1.0), X)),
        "sin" => call("cos", X),
        "cos" => neg(call("sin", X)),
        "tan" => add(c(1.0), mul(Y, Y)),
        "asin" => div(c(1.0), call("sqrt", sub(c(1.0), x2()))),
        "acos" => neg(div(c(1.0), call("sqrt", sub(c(1.0), x2())))),
        "atan" => div(c(1.0), add(c(1.0), x2())),
        "sinh" => call("cosh", X),
        "cosh" => call("sinh", X),
        "tanh" => sub(c(1.0), mul(Y, Y)),
        "asinh" => div(c(1.0), call("sqrt", add(x2(), c(1.0)))),
        "acosh" => div(c(1.0), call("sqrt", sub(x2(), c(1.0)))),
        "atanh" => div(c(1.0), sub(c(1.0), x2())),
        "sinpi" => mul(c(PI), call("cospi", X)),
        "cospi" => neg(mul(c(PI), call("sinpi", X))),
        "deg2rad" => c(PI / 180.0),
        "rad2deg" => c(180.0 / PI),
        "loggamma" | "lgamma" => call("digamma", X),
        "gamma" => mul(Y, call("digamma", X)),
        "digamma" => call("trigamma", X),
        "erf" => mul(c(two_over_sqrtpi), call("exp", neg(x2()))),
        "erfc" => neg(mul(c(two_over_sqrtpi), call("exp", neg(x2())))),
        "erfcx" => sub(mul(mul(c(2.0), X), Y), c(two_over_sqrtpi)),
        "erfinv" => mul(c(PI.sqrt() / 2.0), call("exp", mul(Y, Y))),
        "erfcinv" => neg(mul(c(PI.sqrt() / 2.0), call("exp", mul(Y, Y)))),
        // log(1 + x) - x and log(x) - x + 1
        "log1pmx" => neg(div(X, add(c(1.0), X))),
        "logmxp1" => sub(div(c(1.0), X), c(1.0)),
        // log(1 - exp(x)): -exp(x) / (1 - exp(x)) = -1 / expm1(-x)
        "log1mexp" => div(c(-1.0), call("expm1", neg(X))),
        // log(1 + exp(x)): its derivative is the logistic function (no overflow for large x)
        "log1pexp" => call("logistic", X),
        "logistic" => mul(Y, sub(c(1.0), Y)),
        "logit" => div(c(1.0), mul(X, sub(c(1.0), X))),
        _ => return None,
    })
}
