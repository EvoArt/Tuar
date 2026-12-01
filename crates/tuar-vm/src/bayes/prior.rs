//! Scalar priors: a closed set of families with hand-written log-density kernels and derivatives
//! (PracticalBayesianRegression.jl's `ScalarPrior`). The sampling density uses only the kernel
//! (constants cannot move the sampler; a Student-t's two `loggamma` calls would otherwise be paid
//! on every gradient); `lnorm` adds the normalising constant back for reported quantities.
//!
//! From Tuar a prior arrives as `[kind, a, b, c]` (Float64 vector); the kinds are the constants
//! below, mirrored in `stdlib/brms.tuar` (`_PRIOR_KINDS`).
use crate::jmath::{log, log1p};
use crate::specfun::{log1pexp, logbeta, loggamma, logistic};

pub const FLAT: u8 = 0;
pub const NORMAL: u8 = 1; // a = mu, b = sigma
pub const STUDENT: u8 = 2; // a = nu, b = mu, c = sigma
pub const CAUCHY: u8 = 3; // a = mu, b = sigma
pub const EXPONENTIAL: u8 = 4; // a = rate
pub const GAMMA: u8 = 5; // a = shape, b = rate
pub const INVGAMMA: u8 = 6; // a = shape, b = scale
pub const LOGNORMAL: u8 = 7; // a = mu, b = sigma
pub const BETA: u8 = 8; // a, b
pub const UNIFORM: u8 = 9; // a = lower, b = upper
pub const LOGISTIC: u8 = 10; // a = mu, b = scale
pub const LAPLACE: u8 = 11; // a = mu, b = scale

#[derive(Clone, Copy, Debug)]
pub struct Prior {
    pub kind: u8,
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

const HALF_LOG_2PI: f64 = 0.918_938_533_204_672_8;

impl Prior {
    pub const FLAT: Prior = Prior { kind: FLAT, a: 0.0, b: 0.0, c: 0.0 };

    pub fn from_slice(v: &[f64]) -> Result<Prior, String> {
        if v.is_empty() {
            return Ok(Prior::FLAT);
        }
        let kind = v[0] as u8;
        if kind > LAPLACE || v[0] != kind as f64 {
            return Err(format!("unknown prior kind {}", v[0]));
        }
        let g = |i: usize| v.get(i).copied().unwrap_or(0.0);
        Ok(Prior { kind, a: g(1), b: g(2), c: g(3) })
    }

    pub fn is_flat(&self) -> bool {
        self.kind == FLAT
    }

    /// The log density without its normalising constant.
    #[inline]
    pub fn kernel(&self, x: f64) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        match self.kind {
            NORMAL => {
                let r = (x - a) / b;
                -r * r / 2.0
            }
            STUDENT => {
                let r = (x - b) / c;
                -(a + 1.0) / 2.0 * log1p(r * r / a)
            }
            CAUCHY => {
                let r = (x - a) / b;
                -log1p(r * r)
            }
            EXPONENTIAL => -a * x,
            GAMMA => (a - 1.0) * log(x) - b * x,
            INVGAMMA => -(a + 1.0) * log(x) - b / x,
            LOGNORMAL => {
                let lx = log(x);
                let r = (lx - a) / b;
                -r * r / 2.0 - lx
            }
            BETA => (a - 1.0) * log(x) + (b - 1.0) * log1p(-x),
            UNIFORM => {
                if a <= x && x <= b {
                    0.0
                } else {
                    f64::NEG_INFINITY
                }
            }
            LOGISTIC => {
                let z = (x - a) / b;
                -z - 2.0 * log1pexp(-z)
            }
            LAPLACE => -(x - a).abs() / b,
            _ => 0.0,
        }
    }

    /// (kernel, d kernel / dx)
    #[inline]
    pub fn kernel_grad(&self, x: f64) -> (f64, f64) {
        if self.kind == FLAT {
            return (0.0, 0.0);
        }
        let (a, b, c) = (self.a, self.b, self.c);
        let d = match self.kind {
            NORMAL => -(x - a) / (b * b),
            STUDENT => {
                let e = x - b;
                -(a + 1.0) * e / (a * c * c + e * e)
            }
            CAUCHY => {
                let e = x - a;
                -2.0 * e / (b * b + e * e)
            }
            EXPONENTIAL => -a,
            GAMMA => (a - 1.0) / x - b,
            INVGAMMA => -(a + 1.0) / x + b / (x * x),
            LOGNORMAL => -(1.0 + (log(x) - a) / (b * b)) / x,
            BETA => (a - 1.0) / x - (b - 1.0) / (1.0 - x),
            UNIFORM => 0.0,
            LOGISTIC => {
                let z = (x - a) / b;
                (2.0 * logistic(-z) - 1.0) / b
            }
            LAPLACE => -(x - a).signum() / b,
            _ => 0.0,
        };
        (self.kernel(x), d)
    }

    /// The normalising constant (what `kernel` leaves out).
    pub fn lnorm(&self) -> f64 {
        let (a, b, c) = (self.a, self.b, self.c);
        match self.kind {
            NORMAL | LOGNORMAL => -log(b) - HALF_LOG_2PI,
            STUDENT => loggamma((a + 1.0) / 2.0) - loggamma(a / 2.0) - log(a * std::f64::consts::PI) / 2.0 - log(c),
            CAUCHY => -log(std::f64::consts::PI) - log(b),
            EXPONENTIAL => log(a),
            GAMMA | INVGAMMA => a * log(b) - loggamma(a),
            BETA => -logbeta(a, b),
            UNIFORM => -log(b - a),
            LOGISTIC => -log(b),
            LAPLACE => -log(2.0 * b),
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn grads_match_finite_differences() {
        let ps = [
            Prior { kind: NORMAL, a: 0.3, b: 2.0, c: 0.0 },
            Prior { kind: STUDENT, a: 3.0, b: 0.5, c: 2.5 },
            Prior { kind: CAUCHY, a: 0.0, b: 1.5, c: 0.0 },
            Prior { kind: EXPONENTIAL, a: 2.0, b: 0.0, c: 0.0 },
            Prior { kind: GAMMA, a: 2.0, b: 0.1, c: 0.0 },
            Prior { kind: INVGAMMA, a: 0.4, b: 0.3, c: 0.0 },
            Prior { kind: LOGNORMAL, a: 0.1, b: 0.7, c: 0.0 },
            Prior { kind: BETA, a: 2.0, b: 3.0, c: 0.0 },
            Prior { kind: LOGISTIC, a: 0.2, b: 1.3, c: 0.0 },
        ];
        for p in ps {
            let x = 0.37;
            let (_, d) = p.kernel_grad(x);
            let h = 1e-6;
            let fd = (p.kernel(x + h) - p.kernel(x - h)) / (2.0 * h);
            assert!((d - fd).abs() < 1e-6 * (1.0 + d.abs()), "kind {} {d} {fd}", p.kind);
        }
    }
}
