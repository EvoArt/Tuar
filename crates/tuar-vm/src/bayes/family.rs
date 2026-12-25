//! Response families: per-observation log-likelihood and its derivatives with respect to the
//! linear predictor of the mean (`e`) and the auxiliary parameters on their link scales
//! (PracticalBayesianRegression.jl's `families.jl`).
//!
//! A kernel splits its work into `pre` (functions of the auxiliary parameters only: `exp(-log σ)`,
//! `loggamma(shape)`, ...), run once per gradient because the auxiliary parameters are scalars,
//! and `ll_grad`, run per observation. Data-only constants (`log y!`, binomial coefficients) are
//! left out of `ll_grad` and supplied by `ll_const`, so the sampling density is unnormalised (as
//! Stan's `lp__`) while `log_lik` is the full log density.
//!
//! `x1`, `x2` are per-observation data computed once when the model is built: binomial trials,
//! `log y` for the positive families, `(log(1 - y), logit y)` for beta.
use crate::jmath::{exp, log, log1p, Fma};
use crate::specfun::{erfcx, loggamma, logistic, Special};

pub const HALF_LOG_2PI: f64 = 0.918_938_533_204_672_8;

/// The value and derivatives at one observation: (log-lik, d/d e, d/d aux1, d/d aux2).
pub type Out = (f64, f64, f64, f64);

/// `F`: the FMA strategy for exp, log, loggamma, ... (`jmath::Fma`); the gradient's AVX2 copy
/// runs the kernels with `HardFma`, so they call the FMA copies of those functions directly.
pub(crate) trait Kernel {
    /// number of auxiliary parameters (sigma, shape, nu, ...)
    const NAUX: usize;
    fn pre<F: Special>(aux: &[f64]) -> [f64; 6];
    fn ll_grad<F: Special>(y: f64, x1: f64, x2: f64, e: f64, p: &[f64; 6]) -> Out;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fam {
    Gaussian,
    Student,
    Lognormal,
    BernoulliLogit,
    BernoulliProbit,
    BinomialLogit,
    PoissonLog,
    NegBinomialLog,
    GammaLog,
    ExponentialLog,
    BetaLogit,
    WeibullLog,
}

impl Fam {
    pub fn parse(name: &str, link: &str) -> Option<Fam> {
        use Fam::*;
        Some(match (name, link) {
            ("gaussian", "identity") => Gaussian,
            ("student", "identity") => Student,
            ("lognormal", "identity") => Lognormal,
            ("bernoulli", "logit") => BernoulliLogit,
            ("bernoulli", "probit") => BernoulliProbit,
            ("binomial", "logit") => BinomialLogit,
            ("poisson", "log") => PoissonLog,
            ("negbinomial", "log") => NegBinomialLog,
            ("gamma", "log") => GammaLog,
            ("exponential", "log") => ExponentialLog,
            ("beta", "logit") => BetaLogit,
            ("weibull", "log") => WeibullLog,
            _ => return None,
        })
    }

    pub fn naux(self) -> usize {
        use Fam::*;
        match self {
            Gaussian => Gauss::NAUX,
            Student => StudentT::NAUX,
            Lognormal => LogNorm::NAUX,
            BernoulliLogit => BernLogit::NAUX,
            BernoulliProbit => BernProbit::NAUX,
            BinomialLogit => BinomLogit::NAUX,
            PoissonLog => PoisLog::NAUX,
            NegBinomialLog => NegBinLog::NAUX,
            GammaLog => GamLog::NAUX,
            ExponentialLog => ExpLog::NAUX,
            BetaLogit => BetaLgt::NAUX,
            WeibullLog => WeibLog::NAUX,
        }
    }

    /// `Kernel::pre` of the family.
    pub fn pre(self, aux: &[f64]) -> [f64; 6] {
        use crate::jmath::Auto;
        match self {
            Fam::Gaussian => Gauss::pre::<Auto>(aux),
            Fam::Student => StudentT::pre::<Auto>(aux),
            Fam::Lognormal => LogNorm::pre::<Auto>(aux),
            Fam::BernoulliLogit => BernLogit::pre::<Auto>(aux),
            Fam::BernoulliProbit => BernProbit::pre::<Auto>(aux),
            Fam::BinomialLogit => BinomLogit::pre::<Auto>(aux),
            Fam::PoissonLog => PoisLog::pre::<Auto>(aux),
            Fam::NegBinomialLog => NegBinLog::pre::<Auto>(aux),
            Fam::GammaLog => GamLog::pre::<Auto>(aux),
            Fam::ExponentialLog => ExpLog::pre::<Auto>(aux),
            Fam::BetaLogit => BetaLgt::pre::<Auto>(aux),
            Fam::WeibullLog => WeibLog::pre::<Auto>(aux),
        }
    }

    /// Lower bound of each auxiliary parameter: its natural value is `lb + exp(u)`.
    pub fn aux_lb(self, k: usize) -> f64 {
        if self == Fam::Student && k == 1 {
            1.0 // nu
        } else {
            0.0
        }
    }

    /// Per-observation data (x1, x2) from the response and the trials.
    pub fn xdata(self, y: &[f64], trials: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = y.len();
        match self {
            Fam::BinomialLogit => (trials.to_vec(), vec![0.0; n]),
            Fam::Lognormal | Fam::GammaLog | Fam::WeibullLog => (y.iter().map(|&v| log(v)).collect(), vec![0.0; n]),
            Fam::BetaLogit => (y.iter().map(|&v| log1p(-v)).collect(), y.iter().map(|&v| log(v) - log1p(-v)).collect()),
            _ => (vec![0.0; n], vec![0.0; n]),
        }
    }

    /// The data-only constant of observation (y, x1) that `ll_grad` leaves out.
    pub fn ll_const(self, y: f64, x1: f64) -> f64 {
        match self {
            Fam::Gaussian => -HALF_LOG_2PI,
            Fam::Student => -log(std::f64::consts::PI) / 2.0,
            Fam::Lognormal => -x1 - HALF_LOG_2PI,
            Fam::BinomialLogit => loggamma(x1 + 1.0) - loggamma(y + 1.0) - loggamma(x1 - y + 1.0),
            Fam::PoissonLog | Fam::NegBinomialLog => -loggamma(y + 1.0),
            Fam::BetaLogit => -(log(y) + log1p(-y)),
            _ => 0.0,
        }
    }
}

#[inline(always)]
fn logaddexp<F: Fma>(a: f64, b: f64) -> f64 {
    let m = a.max(b);
    m + F::log1p(F::exp(-(a - b).abs()))
}

// log1pexp(e) and logistic(e) sharing one exp(-|e|)
#[inline(always)]
fn log1pexp_logistic<F: Fma>(e: f64) -> (f64, f64) {
    let x = F::exp(-e.abs());
    let l = e.max(0.0) + F::log1p(x);
    let s = if e >= 0.0 { 1.0 / (1.0 + x) } else { x / (1.0 + x) };
    (l, s)
}

/// log Φ(z), as `normlogcdf` in distributions.tuar
#[inline]
pub(crate) fn normlogcdf<F: Fma>(z: f64) -> f64 {
    const INVSQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    if z < -1.0 {
        F::log(erfcx(-z * INVSQRT2) / 2.0) - z * z / 2.0
    } else {
        F::log1p(-libm::erfc(z * INVSQRT2) / 2.0)
    }
}

pub struct Gauss;
impl Kernel for Gauss {
    const NAUX: usize = 1;
    #[inline(always)]
    fn pre<F: Special>(a: &[f64]) -> [f64; 6] {
        [a[0], F::exp(-a[0]), 0.0, 0.0, 0.0, 0.0]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, _: f64, _: f64, e: f64, p: &[f64; 6]) -> Out {
        let is = p[1];
        let r = (y - e) * is;
        let r2 = r * r;
        (-r2 / 2.0 - p[0], r * is, r2 - 1.0, 0.0)
    }
}

pub struct LogNorm;
impl Kernel for LogNorm {
    const NAUX: usize = 1;
    #[inline(always)]
    fn pre<F: Special>(a: &[f64]) -> [f64; 6] {
        Gauss::pre::<F>(a)
    }
    #[inline(always)]
    fn ll_grad<F: Special>(_: f64, ly: f64, _: f64, e: f64, p: &[f64; 6]) -> Out {
        Gauss::ll_grad::<F>(ly, 0.0, 0.0, e, p)
    }
}

/// sigma (log), nu = 1 + exp(u)
pub struct StudentT;
impl Kernel for StudentT {
    const NAUX: usize = 2;
    #[inline(always)]
    fn pre<F: Special>(a: &[f64]) -> [f64; 6] {
        let (ls, ln) = (a[0], a[1]);
        let en = F::exp(ln);
        let nu = 1.0 + en;
        let c0 = F::loggamma((nu + 1.0) / 2.0) - F::loggamma(nu / 2.0) - F::log(nu) / 2.0 - ls;
        let d0 = (F::digamma((nu + 1.0) / 2.0) - F::digamma(nu / 2.0)) / 2.0 - 1.0 / (2.0 * nu);
        [F::exp(-ls), nu, en, c0, d0, 0.0]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, _: f64, _: f64, mu: f64, p: &[f64; 6]) -> Out {
        let (is, nu, en, c0, d0) = (p[0], p[1], p[2], p[3], p[4]);
        let e = y - mu;
        let r2 = (e * is) * (e * is);
        let q = nu + r2;
        let l1 = F::log1p(r2 / nu);
        let v = c0 - (nu + 1.0) / 2.0 * l1;
        let g_mu = (nu + 1.0) * e * is * is / q;
        let g_ls = -1.0 + (nu + 1.0) * r2 / q;
        let dnu = d0 - l1 / 2.0 + (nu + 1.0) * r2 / (2.0 * nu * q);
        (v, g_mu, g_ls, dnu * en)
    }
}

pub struct BernLogit;
impl Kernel for BernLogit {
    const NAUX: usize = 0;
    #[inline(always)]
    fn pre<F: Special>(_: &[f64]) -> [f64; 6] {
        [0.0; 6]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, _: f64, _: f64, e: f64, _: &[f64; 6]) -> Out {
        let (l, s) = log1pexp_logistic::<F>(e);
        (y * e - l, y - s, 0.0, 0.0)
    }
}

/// one log-cdf and one exp per observation: y is 0 or 1, so only one tail is needed
pub struct BernProbit;
impl Kernel for BernProbit {
    const NAUX: usize = 0;
    #[inline(always)]
    fn pre<F: Special>(_: &[f64]) -> [f64; 6] {
        [0.0; 6]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, _: f64, _: f64, e: f64, _: &[f64; 6]) -> Out {
        let s = if y > 0.0 { e } else { -e };
        let lc = normlogcdf::<F>(s);
        let r = F::exp(-s * s / 2.0 - HALF_LOG_2PI - lc);
        (lc, if y > 0.0 { r } else { -r }, 0.0, 0.0)
    }
}

/// x1 = trials
pub struct BinomLogit;
impl Kernel for BinomLogit {
    const NAUX: usize = 0;
    #[inline(always)]
    fn pre<F: Special>(_: &[f64]) -> [f64; 6] {
        [0.0; 6]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, t: f64, _: f64, e: f64, _: &[f64; 6]) -> Out {
        let (l, s) = log1pexp_logistic::<F>(e);
        (y * e - t * l, y - t * s, 0.0, 0.0)
    }
}

pub struct PoisLog;
impl Kernel for PoisLog {
    const NAUX: usize = 0;
    #[inline(always)]
    fn pre<F: Special>(_: &[f64]) -> [f64; 6] {
        [0.0; 6]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, _: f64, _: f64, e: f64, _: &[f64; 6]) -> Out {
        let m = F::exp(e);
        (y * e - m, y - m, 0.0, 0.0)
    }
}

/// mean mu (log link), shape phi (log): variance mu + mu²/phi
pub struct NegBinLog;
impl Kernel for NegBinLog {
    const NAUX: usize = 1;
    #[inline(always)]
    fn pre<F: Special>(a: &[f64]) -> [f64; 6] {
        let phi = F::exp(a[0]);
        [a[0], phi, F::loggamma(phi), F::digamma(phi), 0.0, 0.0]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, _: f64, _: f64, e: f64, p: &[f64; 6]) -> Out {
        let (lp, phi, lg, dg) = (p[0], p[1], p[2], p[3]);
        let lmp = logaddexp::<F>(e, lp); // log(mu + phi)
        let mu = F::exp(e);
        // loggamma(y + phi) - loggamma(phi) and the digamma difference: for small counts the
        // finite sums beat two special-function calls
        let (lgd, dgd) = if y < 8.0 {
            let (mut a, mut b) = (0.0, 0.0);
            let mut k = 0.0;
            while k < y {
                a += F::log(phi + k);
                b += 1.0 / (phi + k);
                k += 1.0;
            }
            (a, b)
        } else {
            (F::loggamma(y + phi) - lg, F::digamma(y + phi) - dg)
        };
        let v = lgd + phi * (lp - lmp) + y * (e - lmp);
        let g_e = phi * (y - mu) / (mu + phi);
        let dphi = dgd + lp - lmp + 1.0 - (y + phi) / (mu + phi);
        (v, g_e, dphi * phi, 0.0)
    }
}

/// mean mu (log link), shape alpha (log); x1 = log y
pub struct GamLog;
impl Kernel for GamLog {
    const NAUX: usize = 1;
    #[inline(always)]
    fn pre<F: Special>(a: &[f64]) -> [f64; 6] {
        let al = F::exp(a[0]);
        [a[0], al, F::loggamma(al), F::digamma(al), 0.0, 0.0]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, ly: f64, _: f64, e: f64, p: &[f64; 6]) -> Out {
        let (la, a, lg, dg) = (p[0], p[1], p[2], p[3]);
        let q = y * F::exp(-e);
        let v = a * (la - e) - lg + (a - 1.0) * ly - a * q;
        (v, a * (q - 1.0), a * (la + 1.0 - e - dg + ly - q), 0.0)
    }
}

pub struct ExpLog;
impl Kernel for ExpLog {
    const NAUX: usize = 0;
    #[inline(always)]
    fn pre<F: Special>(_: &[f64]) -> [f64; 6] {
        [0.0; 6]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(y: f64, _: f64, _: f64, e: f64, _: &[f64; 6]) -> Out {
        let q = y * F::exp(-e);
        (-e - q, q - 1.0, 0.0, 0.0)
    }
}

/// mean mu (logit), precision phi (log); x1 = log(1 - y), x2 = logit(y)
pub struct BetaLgt;
impl Kernel for BetaLgt {
    const NAUX: usize = 1;
    #[inline(always)]
    fn pre<F: Special>(a: &[f64]) -> [f64; 6] {
        let phi = F::exp(a[0]);
        [phi, F::loggamma(phi), F::digamma(phi), 0.0, 0.0, 0.0]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(_: f64, l1y: f64, lgt: f64, e: f64, p: &[f64; 6]) -> Out {
        let (phi, lg, dg) = (p[0], p[1], p[2]);
        let mu = F::logistic(e);
        let a = mu * phi;
        let b = phi - a;
        let v = lg - F::loggamma(a) - F::loggamma(b) + phi * (l1y + mu * lgt);
        let (da, db) = (F::digamma(a), F::digamma(b));
        let dmu = phi * (db - da + lgt);
        let dphi = dg - mu * da - (1.0 - mu) * db + l1y + mu * lgt;
        (v, dmu * mu * (1.0 - mu), dphi * phi, 0.0)
    }
}

/// mean mu (log), shape k (log); x1 = log y. brms: lambda = mu / Gamma(1 + 1/k).
pub struct WeibLog;
impl Kernel for WeibLog {
    const NAUX: usize = 1;
    #[inline(always)]
    fn pre<F: Special>(a: &[f64]) -> [f64; 6] {
        let k = F::exp(a[0]);
        [a[0], k, F::loggamma(1.0 + 1.0 / k), F::digamma(1.0 + 1.0 / k), 0.0, 0.0]
    }
    #[inline(always)]
    fn ll_grad<F: Special>(_: f64, ly: f64, _: f64, e: f64, p: &[f64; 6]) -> Out {
        let (lk, k, lg1, dg1) = (p[0], p[1], p[2], p[3]);
        let llam = e - lg1;
        let d = ly - llam;
        let z = F::exp(k * d);
        let v = lk - k * llam + (k - 1.0) * ly - z;
        let dllam = k * (z - 1.0);
        let dk = 1.0 / k + d - z * d + dllam * dg1 / (k * k);
        (v, dllam, dk * k, 0.0)
    }
}

/// The mean of the response given the linear predictor and the natural auxiliary values
/// (brms `posterior_epred`); `t` = trials.
pub fn mean(fam: Fam, e: f64, aux: &[f64], t: f64) -> f64 {
    match fam {
        Fam::Gaussian | Fam::Student => e,
        Fam::Lognormal => exp(e + aux[0] * aux[0] / 2.0),
        Fam::BernoulliLogit | Fam::BetaLogit => logistic(e),
        Fam::BernoulliProbit => libm::erfc(-e * std::f64::consts::FRAC_1_SQRT_2) / 2.0,
        Fam::BinomialLogit => t * logistic(e),
        _ => exp(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::jmath::Auto;
    fn check<K: Kernel>(y: f64, x1: f64, x2: f64, e: f64, aux: &[f64]) {
        let p = K::pre::<Auto>(aux);
        let (_, ge, g1, g2) = K::ll_grad::<Auto>(y, x1, x2, e, &p);
        let h = 1e-6;
        let f = |e: f64, aux: &[f64]| K::ll_grad::<Auto>(y, x1, x2, e, &K::pre::<Auto>(aux)).0;
        let fe = (f(e + h, aux) - f(e - h, aux)) / (2.0 * h);
        assert!((ge - fe).abs() < 1e-5 * (1.0 + fe.abs()), "d/de {ge} vs {fe}");
        for (k, g) in [g1, g2].into_iter().enumerate().take(K::NAUX) {
            let mut ap = aux.to_vec();
            let mut am = aux.to_vec();
            ap[k] += h;
            am[k] -= h;
            let fd = (f(e, &ap) - f(e, &am)) / (2.0 * h);
            assert!((g - fd).abs() < 1e-5 * (1.0 + fd.abs()), "d/daux{k} {g} vs {fd}");
        }
    }
    #[test]
    fn kernels_match_finite_differences() {
        check::<Gauss>(1.3, 0.0, 0.0, 0.4, &[0.2]);
        check::<StudentT>(1.3, 0.0, 0.0, 0.4, &[0.2, 1.1]);
        check::<LogNorm>(2.0, log(2.0), 0.0, 0.4, &[-0.3]);
        check::<BernLogit>(1.0, 0.0, 0.0, 0.4, &[]);
        check::<BernLogit>(0.0, 0.0, 0.0, -2.4, &[]);
        check::<BernProbit>(1.0, 0.0, 0.0, -1.7, &[]);
        check::<BernProbit>(0.0, 0.0, 0.0, 0.6, &[]);
        check::<BinomLogit>(3.0, 10.0, 0.0, 0.4, &[]);
        check::<PoisLog>(3.0, 0.0, 0.0, 0.4, &[]);
        check::<NegBinLog>(3.0, 0.0, 0.0, 0.4, &[0.5]);
        check::<NegBinLog>(30.0, 0.0, 0.0, 2.4, &[0.5]);
        check::<GamLog>(2.5, log(2.5), 0.0, 0.4, &[0.5]);
        check::<ExpLog>(2.5, 0.0, 0.0, 0.4, &[]);
        check::<BetaLgt>(0.3, log1p(-0.3), log(0.3) - log1p(-0.3), 0.4, &[1.5]);
        check::<WeibLog>(2.5, log(2.5), 0.0, 0.4, &[0.3]);
    }
}
