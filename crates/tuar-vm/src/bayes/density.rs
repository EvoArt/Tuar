//! The log posterior of a regression model, up to a constant, on the unconstrained scale, with a
//! closed-form gradient (PracticalBayesianRegression.jl's `GLMDensity`, ported).
//!
//! Every model here has the structure
//!
//! ```text
//! eta = offset + Intercept + Xc * b + sum over group terms of Z * r[group]
//! r   = diag(sd) * L * z          (z ~ N(0, 1): non-centred, as brms)
//! ```
//!
//! and a likelihood that is a sum over observations of a function of (y_i, eta_i, aux). So the
//! gradient is `w = d loglik / d eta` per observation (family.rs), `sum(w)` for the intercept,
//! `Xc' w` for `b`, scatter-adds per group level for `r`, and a few q × q products back through
//! `sd`, the Cholesky factor `L` of the correlation matrix and `z`, including a closed-form reverse
//! pass through Stan's `cholesky_factor_corr` transform (`corr_value_grad`). No AD runs while
//! sampling, and an evaluation allocates nothing (scratch space is a per-chain `Work`).
//!
//! What is computed is Stan's `lp__` convention: Jacobians included, every term that cannot move
//! with θ left out (prior normalisers, `log y!`, the z prior's ½ log 2π).
//!
//! Layout of θ: `[Intercept] [b...]`, then per group term `[log sd (q)] [corr (q(q-1)/2)]
//! [z (q × J, column-major)]`, then the auxiliary parameters `u` (natural value `lb + exp(u)`).
use super::family::{self, Fam, Kernel};
use super::prior::Prior;
use crate::jmath::{exp, log, log1p, Auto};
#[cfg(target_arch = "x86_64")]
use crate::jmath::HardFma;
use crate::specfun::Special;

pub struct Group {
    /// level of each observation (0-based)
    pub idx: Vec<usize>,
    pub nlev: usize,
    pub q: usize,
    /// Z transposed: q × n, observation i's row at `i * q`
    pub zt: Vec<f64>,
    /// `(1 | g)`: Z is a column of ones
    pub unit: bool,
    pub correlated: bool,
    pub sd_priors: Vec<Prior>,
    pub lkj: f64,
    // θ offsets (set by `Model::layout`)
    pub sd0: usize,
    pub corr0: usize,
    pub ncorr: usize,
    pub z0: usize,
}

pub struct Model {
    pub fam: Fam,
    pub n: usize,
    pub y: Vec<f64>,
    pub x1: Vec<f64>,
    pub x2: Vec<f64>,
    pub trials: Vec<f64>,
    pub wts: Vec<f64>,
    /// any weight other than 1
    pub weighted: bool,
    pub offset: Vec<f64>,
    pub has_offset: bool,
    pub intercept: bool,
    pub int_prior: Prior,
    /// centred population-level design without the intercept column, n × k column-major
    pub xc: Vec<f64>,
    pub k: usize,
    pub means: Vec<f64>,
    pub b_priors: Vec<Prior>,
    pub any_b_prior: bool,
    pub groups: Vec<Group>,
    pub aux_priors: Vec<Prior>,
    pub prior_only: bool,
    /// the likelihood on the GPU (gpu.rs)
    pub gpu: bool,
    // θ layout
    pub b0: usize,
    pub aux0: usize,
    pub dim: usize,
}

pub struct GWork {
    m: Vec<f64>, // L z      (q × J)
    pub(super) r: Vec<f64>, // diag(sd) M
    pub(super) g: Vec<f64>, // d loglik / d r, then d / d M
    l: Vec<f64>, // Cholesky factor of the correlation matrix (q × q)
    a: Vec<f64>, // d loglik / d L
    gc: Vec<f64>,
}

pub struct Work {
    pub eta: Vec<f64>,
    pub w: Vec<f64>,
    gs: Vec<GWork>,
    pub dev: Option<super::gpu::Device>,
}

impl Model {
    /// Assign θ offsets; returns the dimension.
    pub fn layout(&mut self) -> usize {
        let mut o = self.intercept as usize;
        self.b0 = o;
        o += self.k;
        for g in &mut self.groups {
            g.sd0 = o;
            o += g.q;
            g.ncorr = if g.correlated && g.q > 1 { g.q * (g.q - 1) / 2 } else { 0 };
            g.corr0 = o;
            o += g.ncorr;
            g.z0 = o;
            o += g.q * g.nlev;
        }
        self.aux0 = o;
        o += self.fam.naux();
        self.any_b_prior = self.b_priors.iter().any(|p| !p.is_flat());
        self.weighted = self.wts.iter().any(|&w| w != 1.0);
        self.dim = o;
        o
    }

    pub fn work(&self) -> Work {
        Work {
            eta: vec![0.0; self.n],
            w: vec![0.0; self.n],
            gs: self
                .groups
                .iter()
                .map(|g| {
                    let qj = g.q * g.nlev;
                    let mut l = vec![0.0; g.q * g.q];
                    for i in 0..g.q {
                        l[i + i * g.q] = 1.0;
                    }
                    GWork { m: vec![0.0; qj], r: vec![0.0; qj], g: vec![0.0; qj], l, a: vec![0.0; g.q * g.q], gc: vec![0.0; g.ncorr] }
                })
                .collect(),
            dev: None,
        }
    }

    /// `work`, with the model's data on the GPU if it is to be fitted there.
    pub fn work_dev(&self) -> Result<Work, String> {
        let mut ws = self.work();
        if self.gpu && !self.prior_only {
            ws.dev = super::gpu::Device::new(self)?;
        }
        Ok(ws)
    }

    /// Number of constrained (reported) values per draw.
    pub fn n_constrained(&self) -> usize {
        let mut p = self.intercept as usize + self.k;
        for g in &self.groups {
            p += g.q + if g.correlated { g.q * (g.q - 1) / 2 } else { 0 };
        }
        p += self.fam.naux();
        for g in &self.groups {
            p += g.q * g.nlev;
        }
        p
    }

    /// eta (into `ws.eta`) and each group's `r`.
    #[inline]
    pub fn eta(&self, ws: &mut Work, th: &[f64]) {
        let a = if self.intercept { th[0] } else { 0.0 };
        let eta = &mut ws.eta;
        if self.has_offset {
            for (e, o) in eta.iter_mut().zip(&self.offset) {
                *e = o + a;
            }
        } else {
            eta.fill(a);
        }
        let n = self.n;
        for kk in 0..self.k {
            let bk = th[self.b0 + kk];
            let col = &self.xc[kk * n..(kk + 1) * n];
            for (e, x) in eta.iter_mut().zip(col) {
                *e += x * bk;
            }
        }
        for (gb, gw) in self.groups.iter().zip(ws.gs.iter_mut()) {
            group_forward(gb, gw, th);
            let (q, r) = (gb.q, &gw.r);
            if gb.unit {
                for (e, &j) in eta.iter_mut().zip(&gb.idx) {
                    *e += r[j];
                }
            } else {
                for i in 0..n {
                    let j = gb.idx[i];
                    let mut s = 0.0;
                    for kq in 0..q {
                        s += gb.zt[i * q + kq] * r[kq + j * q];
                    }
                    eta[i] += s;
                }
            }
        }
    }

    /// The log density (up to a constant) at θ, its gradient written into `g`.
    ///
    /// Compiled twice: for the baseline x86-64 that `tuar` targets, and with AVX2 and FMA, chosen at
    /// run time. The second copy vectorises the observation loops and runs the kernels with
    /// `HardFma`: their exp, log, loggamma, digamma, ... are the FMA copies, called (or inlined)
    /// with no CPU check per call (the baseline copy uses `Auto`, the public functions, each of
    /// which checks). All copies give identical results: no operation is reordered or contracted (LLVM fuses `a*b+c`
    /// only when asked), the explicit accumulators fix the summation order, and `jmath::fma` is
    /// correctly rounded either way.
    pub fn logdensity_grad(&self, ws: &mut Work, th: &[f64], g: &mut [f64]) -> f64 {
        #[cfg(target_arch = "x86_64")]
        if has_avx2_fma() && !BASELINE.load(std::sync::atomic::Ordering::Relaxed) {
            // SAFETY: the CPU has AVX2 and FMA (checked at run time).
            return unsafe { self.lg_avx2(ws, th, g) };
        }
        self.lg_body::<Auto>(ws, th, g)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn lg_avx2(&self, ws: &mut Work, th: &[f64], g: &mut [f64]) -> f64 {
        self.lg_body::<HardFma>(ws, th, g)
    }

    #[inline(always)]
    fn lg_body<F: Special>(&self, ws: &mut Work, th: &[f64], g: &mut [f64]) -> f64 {
        g.fill(0.0);
        let naux = self.fam.naux();
        let aux = &th[self.aux0..self.aux0 + naux];
        let mut xw = None;
        let (ll, sw, ga) = if let Some(dev) = &mut ws.dev {
            for (gb, gw) in self.groups.iter().zip(ws.gs.iter_mut()) {
                group_forward(gb, gw, th);
            }
            match dev.eval(self, th, &mut ws.gs) {
                Ok(s) => {
                    xw = Some(s.xw);
                    (s.ll, s.w, s.aux)
                }
                Err(e) => {
                    dev.failed.get_or_insert(e);
                    return f64::NEG_INFINITY;
                }
            }
        } else if self.prior_only {
            self.eta(ws, th);
            ws.w.fill(0.0);
            (0.0, 0.0, [0.0, 0.0])
        } else {
            self.eta(ws, th);
            self.obs_loop::<F>(ws, aux)
        };
        let mut lp = ll;
        let w = &ws.w;
        if self.intercept {
            let (v, d) = self.int_prior.kernel_grad(th[0]);
            g[0] += sw + d;
            lp += v;
        }
        let n = self.n;
        for kk in 0..self.k {
            g[self.b0 + kk] += match &xw {
                Some(xw) => xw[kk],
                None => dot(&self.xc[kk * n..(kk + 1) * n], w),
            };
            if self.any_b_prior {
                let (v, d) = self.b_priors[kk].kernel_grad(th[self.b0 + kk]);
                g[self.b0 + kk] += d;
                lp += v;
            }
        }
        for (gb, gw) in self.groups.iter().zip(ws.gs.iter_mut()) {
            if xw.is_none() {
                group_sums(gb, gw, w);
            }
            lp += group_pullback(gb, gw, th, g);
        }
        for k in 0..naux {
            let i = self.aux0 + k;
            let u = th[i];
            let e = F::exp(u);
            let x = self.fam.aux_lb(k) + e;
            let (v, d) = self.aux_priors[k].kernel_grad(x);
            g[i] += ga[k] + d * e + 1.0; // +1: log-Jacobian of exp
            lp += v + u;
        }
        if lp.is_nan() {
            f64::NEG_INFINITY
        } else {
            lp
        }
    }

    #[inline(always)]
    fn obs_loop<F: Special>(&self, ws: &mut Work, aux: &[f64]) -> (f64, f64, [f64; 2]) {
        if self.weighted {
            self.obs_loop_w::<F, true>(ws, aux)
        } else {
            self.obs_loop_w::<F, false>(ws, aux)
        }
    }

    #[inline(always)]
    fn obs_loop_w<F: Special, const W: bool>(&self, ws: &mut Work, aux: &[f64]) -> (f64, f64, [f64; 2]) {
        use family::*;
        let (y, x1, x2, wt, eta, w) = (&self.y[..], &self.x1[..], &self.x2[..], &self.wts[..], &ws.eta[..], &mut ws.w[..]);
        match self.fam {
            Fam::Gaussian => obs::<Gauss, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::Student => obs::<StudentT, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::Lognormal => obs::<LogNorm, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::BernoulliLogit => obs::<BernLogit, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::BernoulliProbit => obs::<BernProbit, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::BinomialLogit => obs::<BinomLogit, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::PoissonLog => obs::<PoisLog, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::NegBinomialLog => obs::<NegBinLog, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::GammaLog => obs::<GamLog, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::ExponentialLog => obs::<ExpLog, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::BetaLogit => obs::<BetaLgt, F, W>(y, x1, x2, wt, eta, w, aux),
            Fam::WeibullLog => obs::<WeibLog, F, W>(y, x1, x2, wt, eta, w, aux),
        }
    }

    /// Pointwise log-likelihood (normalised, i.e. with the data constants) at θ.
    pub fn loglik_obs(&self, ws: &mut Work, th: &[f64], out: &mut [f64]) {
        use family::*;
        self.eta(ws, th);
        let aux = &th[self.aux0..self.aux0 + self.fam.naux()];
        let f = match self.fam {
            Fam::Gaussian => vals::<Gauss>,
            Fam::Student => vals::<StudentT>,
            Fam::Lognormal => vals::<LogNorm>,
            Fam::BernoulliLogit => vals::<BernLogit>,
            Fam::BernoulliProbit => vals::<BernProbit>,
            Fam::BinomialLogit => vals::<BinomLogit>,
            Fam::PoissonLog => vals::<PoisLog>,
            Fam::NegBinomialLog => vals::<NegBinLog>,
            Fam::GammaLog => vals::<GamLog>,
            Fam::ExponentialLog => vals::<ExpLog>,
            Fam::BetaLogit => vals::<BetaLgt>,
            Fam::WeibullLog => vals::<WeibLog>,
        };
        f(&self.y, &self.x1, &self.x2, &ws.eta, aux, out);
        for i in 0..self.n {
            out[i] = self.wts[i] * (out[i] + self.fam.ll_const(self.y[i], self.x1[i]));
        }
    }

    /// Natural values of the auxiliary parameters.
    pub fn aux_values(&self, th: &[f64]) -> Vec<f64> {
        (0..self.fam.naux()).map(|k| self.fam.aux_lb(k) + exp(th[self.aux0 + k])).collect()
    }

    /// The reported parameters at θ: b_Intercept (`Intercept - means'b`), b, then per group the
    /// sds and correlations, then the auxiliary parameters, then per group r (coefficient outer,
    /// level inner).
    pub fn constrain(&self, ws: &mut Work, th: &[f64], out: &mut Vec<f64>) {
        out.clear();
        if self.intercept {
            let mut a = th[0];
            for kk in 0..self.k {
                a -= self.means[kk] * th[self.b0 + kk];
            }
            out.push(a);
        }
        out.extend_from_slice(&th[self.b0..self.b0 + self.k]);
        for (gb, gw) in self.groups.iter().zip(ws.gs.iter_mut()) {
            group_forward(gb, gw, th);
            for kq in 0..gb.q {
                out.push(exp(th[gb.sd0 + kq]));
            }
            if gb.correlated {
                let q = gb.q;
                for j in 1..q {
                    for i in 0..j {
                        let mut s = 0.0;
                        for kq in 0..q {
                            s += gw.l[i + kq * q] * gw.l[j + kq * q];
                        }
                        out.push(s);
                    }
                }
            }
        }
        out.extend(self.aux_values(th));
        for (gb, gw) in self.groups.iter().zip(ws.gs.iter()) {
            for kq in 0..gb.q {
                for j in 0..gb.nlev {
                    out.push(gw.r[kq + j * gb.q]);
                }
            }
        }
    }
}

/// The observation loop: log-likelihood, w = d/d eta per observation, and the sums of w and of the
/// auxiliary derivatives. Four observations per step with four independent accumulators for each
/// sum: a single running sum is bound by the latency of floating-point addition (one add every 4
/// cycles), which made this loop, `sum(w)` and `X'w` several times slower than they need be.
/// `W = false`: unweighted, the weights are the constant 1 (the multiplications fold away).
#[inline(always)]
fn obs<K: Kernel, F: Special, const W: bool>(y: &[f64], x1: &[f64], x2: &[f64], wts: &[f64], eta: &[f64], w: &mut [f64], aux: &[f64]) -> (f64, f64, [f64; 2]) {
    let p = K::pre::<F>(aux);
    let n = y.len();
    let (y, x1, x2, wts, eta, w) = (&y[..n], &x1[..n], &x2[..n], &wts[..n], &eta[..n], &mut w[..n]);
    let mut acc = [[0.0f64; 4]; 4]; // ll, sum w, aux1, aux2
    let m = n - n % 4;
    let mut i = 0;
    while i < m {
        for j in 0..4 {
            let (v, gm, g1, g2) = K::ll_grad::<F>(y[i + j], x1[i + j], x2[i + j], eta[i + j], &p);
            let wt = if W { wts[i + j] } else { 1.0 };
            let wg = if W { wt * gm } else { gm };
            w[i + j] = wg;
            acc[0][j] += if W { wt * v } else { v };
            acc[1][j] += wg;
            if K::NAUX > 0 {
                acc[2][j] += if W { wt * g1 } else { g1 };
            }
            if K::NAUX > 1 {
                acc[3][j] += if W { wt * g2 } else { g2 };
            }
        }
        i += 4;
    }
    for i in m..n {
        let (v, gm, g1, g2) = K::ll_grad::<F>(y[i], x1[i], x2[i], eta[i], &p);
        let wt = if W { wts[i] } else { 1.0 };
        let wg = if W { wt * gm } else { gm };
        w[i] = wg;
        acc[0][0] += if W { wt * v } else { v };
        acc[1][0] += wg;
        acc[2][0] += if W { wt * g1 } else { g1 };
        acc[3][0] += if W { wt * g2 } else { g2 };
    }
    let s = |a: [f64; 4]| (a[0] + a[1]) + (a[2] + a[3]);
    (s(acc[0]), s(acc[1]), [s(acc[2]), s(acc[3])])
}

/// Dot product with eight independent accumulators (vectorised by LLVM).
#[inline]
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0.0f64; 8];
    let mut ca = a.chunks_exact(8);
    let mut cb = b.chunks_exact(8);
    for (x, y) in (&mut ca).zip(&mut cb) {
        for j in 0..8 {
            acc[j] += x[j] * y[j];
        }
    }
    let mut s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
    for (x, y) in ca.remainder().iter().zip(cb.remainder()) {
        s += x * y;
    }
    s
}

fn vals<K: Kernel>(y: &[f64], x1: &[f64], x2: &[f64], eta: &[f64], aux: &[f64], out: &mut [f64]) {
    let p = K::pre::<Auto>(aux);
    for i in 0..y.len() {
        out[i] = K::ll_grad::<Auto>(y[i], x1[i], x2[i], eta[i], &p).0;
    }
}

// --------------------------------------------------------------------------- group-level terms

#[inline]
fn group_forward(gb: &Group, gw: &mut GWork, th: &[f64]) {
    let (q, nj) = (gb.q, gb.nlev);
    let z = &th[gb.z0..gb.z0 + q * nj];
    if gb.ncorr > 0 {
        cholcorr(&mut gw.l, &th[gb.corr0..gb.corr0 + gb.ncorr], q);
        // M = L z
        for j in 0..nj {
            for k in 0..q {
                let mut s = 0.0;
                for i in 0..=k {
                    s += gw.l[k + i * q] * z[j * q + i];
                }
                gw.m[k + j * q] = s;
            }
        }
    } else {
        gw.m.copy_from_slice(z);
    }
    for k in 0..q {
        let s = exp(th[gb.sd0 + k]);
        for j in 0..nj {
            gw.r[k + j * q] = s * gw.m[k + j * q];
        }
    }
}

#[inline]
/// Σ Z w by level, into `gw.g`.
fn group_sums(gb: &Group, gw: &mut GWork, w: &[f64]) {
    let q = gb.q;
    let gg = &mut gw.g;
    gg.fill(0.0);
    if gb.unit {
        for (&j, wi) in gb.idx.iter().zip(w) {
            gg[j] += wi;
        }
    } else {
        for (i, &j) in gb.idx.iter().enumerate() {
            let wi = w[i];
            for k in 0..q {
                gg[k + j * q] += gb.zt[i * q + k] * wi;
            }
        }
    }
}

/// From the sums in `gw.g` back to the group's parameters; returns its priors' part of the density.
#[inline]
fn group_pullback(gb: &Group, gw: &mut GWork, th: &[f64], g: &mut [f64]) -> f64 {
    let (q, nj) = (gb.q, gb.nlev);
    let gg = &mut gw.g;
    let mut lp = 0.0;
    for k in 0..q {
        // r[k, :] = sd_k M[k, :], sd_k = exp(u_k)
        let u = th[gb.sd0 + k];
        let s = exp(u);
        let mut dsd = 0.0;
        for j in 0..nj {
            dsd += gg[k + j * q] * gw.m[k + j * q];
        }
        let (v, d) = gb.sd_priors[k].kernel_grad(s);
        g[gb.sd0 + k] += s * (dsd + d) + 1.0; // +1: log-Jacobian of exp
        lp += v + u;
        for j in 0..nj {
            gg[k + j * q] *= s; // now d loglik / d M
        }
    }
    let z = &th[gb.z0..gb.z0 + q * nj];
    if gb.ncorr > 0 {
        let l = &gw.l;
        // d / d z = L' dM
        for j in 0..nj {
            for i in 0..q {
                let mut s = 0.0;
                for k in i..q {
                    s += l[k + i * q] * gg[k + j * q];
                }
                g[gb.z0 + j * q + i] += s;
            }
        }
        // d / d L = dM z'
        let a = &mut gw.a;
        a.fill(0.0);
        for j in 0..nj {
            for i in 0..q {
                let zi = z[j * q + i];
                for k in 0..q {
                    a[k + i * q] += gg[k + j * q] * zi;
                }
            }
        }
        lp += corr_value_grad(&mut gw.gc, &gw.a, &th[gb.corr0..gb.corr0 + gb.ncorr], q, gb.lkj);
        for (n, v) in gw.gc.iter().enumerate() {
            g[gb.corr0 + n] += v;
        }
    } else {
        for (i, v) in gg.iter().enumerate() {
            g[gb.z0 + i] += v;
        }
    }
    // standard-normal prior on z (kernel)
    for (i, &zk) in z.iter().enumerate() {
        g[gb.z0 + i] -= zk;
        lp -= zk * zk / 2.0;
    }
    lp
}

/// Force the baseline copy of the gradient (`_brm_simd(false)`), for A/B benchmarks.
pub static BASELINE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_avx2_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let f = std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma");
            S.store(if f { 1 } else { 2 }, Ordering::Relaxed);
            f
        }
    }
}

/// tanh from Tuar's own exp/expm1 (the platform's libm differs between Windows and Linux in the last
/// bit, and draws should be the same everywhere)
#[inline]
fn tanh(x: f64) -> f64 {
    if x.abs() > 22.0 {
        return x.signum();
    }
    let e = crate::jmath::expm1(2.0 * x.abs());
    (e / (e + 2.0)).copysign(x)
}

/// Stan's `cholesky_factor_corr` transform: u → tanh(u) (canonical partial correlations) → rows
/// of the lower Cholesky factor L (q × q, column-major).
#[inline]
pub fn cholcorr(l: &mut [f64], u: &[f64], q: usize) {
    l.fill(0.0);
    l[0] = 1.0;
    let mut k = 0;
    for i in 1..q {
        let mut t = 1.0f64;
        for j in 0..i {
            let z = tanh(u[k]);
            k += 1;
            l[i + j * q] = z * t.sqrt();
            t *= 1.0 - z * z;
        }
        l[i + i * q] = t.sqrt();
    }
}

/// Value of logjac(u) + lkj(L(u)) (kernel), and into `gc` the gradient w.r.t. u of
/// `sum(A .* L(u)) + logjac(u) + lkj(L(u))`, with `A` = d loglik / d L (lower triangle).
///
/// Per row i (m = i entries, 0-based): z_j = tanh(u_j), a_j = log(1 - z_j²), t_0 = 1,
/// t_{j+1} = t_j (1 - z_j²), L_ij = z_j √t_j, L_ii = √t_m, and with c_i = q - i - 1 + 2η - 2
/// F = Σ_j A_ij L_ij + A_ii L_ii + Σ_j a_j + ½ Σ_{j≥1} log t_j + (c_i / 2) log t_m;
/// dF/da_l = 1 + (m - 1 - l)/2 + c_i/2 + ½ Σ_{j>l} A_ij L_ij + A_ii L_ii / 2;
/// dF/du_l = A_il √t_l (1 - z_l²) - 2 z_l dF/da_l. (Derivation: PracticalBayesianRegression.jl.)
#[inline]
pub fn corr_value_grad(gc: &mut [f64], a: &[f64], u: &[f64], q: usize, eta: f64) -> f64 {
    let mut val = 0.0;
    let mut k0 = 0;
    for i in 1..q {
        let m = i;
        let c = (q - i - 1) as f64 + 2.0 * eta - 2.0;
        let mut t = 1.0f64;
        for j in 0..m {
            gc[k0 + j] = t;
            let z = tanh(u[k0 + j]);
            val += log1p(-z * z);
            if j >= 1 {
                val += log(t) / 2.0;
            }
            t *= 1.0 - z * z;
        }
        let lii = t.sqrt();
        val += c * log(t) / 2.0;
        let mut suffix = a[i + i * q] * lii / 2.0;
        for l in (0..m).rev() {
            let kl = k0 + l;
            let z = tanh(u[kl]);
            let st = gc[kl].sqrt();
            let dfda = 1.0 + (m - 1 - l) as f64 / 2.0 + c / 2.0 + suffix;
            gc[kl] = a[i + l * q] * st * (1.0 - z * z) - 2.0 * z * dfda;
            suffix += a[i + l * q] * z * st / 2.0;
        }
        k0 += m;
    }
    val
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bayes::prior::{self, Prior};

    fn model(fam: Fam, correlated: bool) -> Model {
        let n = 40;
        let mut r = crate::rng::Xoshiro::from_seed(3);
        let x: Vec<f64> = (0..n).map(|_| r.normal()).collect();
        let idx: Vec<usize> = (0..n).map(|i| i % 5).collect();
        let y: Vec<f64> = match fam {
            Fam::Gaussian | Fam::Student => (0..n).map(|_| r.normal()).collect(),
            Fam::PoissonLog | Fam::NegBinomialLog => (0..n).map(|i| (i % 4) as f64).collect(),
            Fam::BernoulliLogit | Fam::BernoulliProbit => (0..n).map(|i| (i % 2) as f64).collect(),
            Fam::BinomialLogit => (0..n).map(|i| (i % 5) as f64).collect(),
            Fam::BetaLogit => (0..n).map(|i| 0.1 + 0.8 * (i as f64) / n as f64).collect(),
            _ => (0..n).map(|i| 0.5 + i as f64 / 10.0).collect(),
        };
        let trials = vec![6.0; n];
        let (x1, x2) = fam.xdata(&y, &trials);
        let q = 2;
        let mut zt = vec![0.0; q * n];
        for i in 0..n {
            zt[i * q] = 1.0;
            zt[i * q + 1] = x[i];
        }
        let t3 = Prior { kind: prior::STUDENT, a: 3.0, b: 0.0, c: 2.5 };
        let mut m = Model {
            fam,
            n,
            y,
            x1,
            x2,
            trials,
            wts: vec![1.0; n],
            weighted: false,
            offset: vec![0.1; n],
            has_offset: true,
            intercept: true,
            int_prior: t3,
            xc: x.clone(),
            k: 1,
            means: vec![0.0],
            b_priors: vec![Prior { kind: prior::NORMAL, a: 0.0, b: 1.0, c: 0.0 }],
            any_b_prior: true,
            groups: vec![Group { idx, nlev: 5, q, zt, unit: false, correlated, sd_priors: vec![t3; q], lkj: 1.5, sd0: 0, corr0: 0, ncorr: 0, z0: 0 }],
            aux_priors: vec![t3; fam.naux()],
            prior_only: false,
            gpu: false,
            b0: 0,
            aux0: 0,
            dim: 0,
        };
        m.layout();
        m
    }

    #[test]
    fn gradient_matches_finite_differences() {
        for fam in [Fam::Gaussian, Fam::Student, Fam::PoissonLog, Fam::NegBinomialLog, Fam::BernoulliLogit, Fam::BernoulliProbit, Fam::BinomialLogit, Fam::GammaLog, Fam::BetaLogit, Fam::WeibullLog] {
            for correlated in [false, true] {
                let m = model(fam, correlated);
                let mut ws = m.work();
                let mut r = crate::rng::Xoshiro::from_seed(7);
                let th: Vec<f64> = (0..m.dim).map(|_| 0.5 * r.normal()).collect();
                let mut g = vec![0.0; m.dim];
                m.logdensity_grad(&mut ws, &th, &mut g);
                let mut gd = vec![0.0; m.dim];
                for i in 0..m.dim {
                    let h = 1e-6;
                    let (mut tp, mut tm) = (th.clone(), th.clone());
                    tp[i] += h;
                    tm[i] -= h;
                    let fp = m.logdensity_grad(&mut ws, &tp, &mut gd);
                    let fm = m.logdensity_grad(&mut ws, &tm, &mut gd);
                    let fd = (fp - fm) / (2.0 * h);
                    assert!((g[i] - fd).abs() < 1e-5 * (1.0 + fd.abs()), "{fam:?} corr={correlated} θ[{i}]: {} vs {fd}", g[i]);
                }
            }
        }
    }
}
