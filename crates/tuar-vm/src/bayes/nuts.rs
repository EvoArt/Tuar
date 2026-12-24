//! The No-U-Turn sampler, following Stan's `base_nuts` transition line by line (multinomial
//! sampling, the generalised U-turn criterion with the two extra checks across merged subtrees,
//! divergence at ΔH > 1000) and Stan's windowed adaptation (75 / 25-doubling / 50 buffers,
//! diagonal or dense metric regularised towards 1e-3 with weight 5/(n+5), dual averaging
//! restarted after each metric update). Ported from PracticalBayesianRegression.jl's `nuts.jl`.
//!
//! Every buffer a transition needs lives in one arena allocated once per chain (one set per tree
//! depth), so a transition allocates nothing and the only per-step cost besides O(d) vector work
//! is the gradient.
//!
//! A log density that cannot be evaluated (outside the support, a failed solve) returns -Inf or
//! NaN; the step then counts as divergent and the point is never accepted, as Stan's "proposal
//! rejected".
//!
//! `Settings::steps > 0` replaces the tree by fixed-length HMC (`hmc_transition`): that many
//! leapfrog steps and one accept/reject of the end point, with the same adaptation.
use crate::jmath::{exp, log};
use crate::rng::Xoshiro;

const MAX_DELTA_H: f64 = 1000.0;

// top-level buffers (index into the arena, each of length d)
const ZX: usize = 0; // must be 0 and ZG 1: the gradient call splits the arena there
const ZG: usize = 1;
const ZP: usize = 2;
const TMP: usize = 3;
const PROP_X: usize = 4;
const PROP_G: usize = 5;
const FWD_X: usize = 6;
const FWD_P: usize = 7;
const FWD_G: usize = 8;
const BCK_X: usize = 9;
const BCK_P: usize = 10;
const BCK_G: usize = 11;
const SAMP_X: usize = 12;
const SAMP_G: usize = 13;
const P_FWD_BCK: usize = 14;
const PS_FWD_BCK: usize = 15;
const P_FWD_FWD: usize = 16;
const PS_FWD_FWD: usize = 17;
const P_BCK_FWD: usize = 18;
const PS_BCK_FWD: usize = 19;
const P_BCK_BCK: usize = 20;
const PS_BCK_BCK: usize = 21;
const RHO: usize = 22;
const RHO_FWD: usize = 23;
const RHO_BCK: usize = 24;
const RHO_EXT: usize = 25;
const NTOP: usize = 26;
// per-depth buffers
const L_P_INIT_END: usize = 0;
const L_PS_INIT_END: usize = 1;
const L_RHO_INIT: usize = 2;
const L_P_FINAL_BEG: usize = 3;
const L_PS_FINAL_BEG: usize = 4;
const L_RHO_FINAL: usize = 5;
const L_RHO_EXT: usize = 6;
const L_PROP_X: usize = 7;
const L_PROP_G: usize = 8;
const NLEV: usize = 9;

/// Per-draw diagnostics, Stan's names: lp__, accept_stat__, stepsize__, treedepth__,
/// n_leapfrog__, divergent__, energy__.
pub const STAT_NAMES: [&str; 7] = ["lp__", "accept_stat__", "stepsize__", "treedepth__", "n_leapfrog__", "divergent__", "energy__"];

#[derive(Clone, Debug)]
pub struct Settings {
    pub nwarm: usize,
    pub nkeep: usize,
    pub thin: usize,
    pub delta: f64,
    pub max_depth: usize,
    pub dense: bool,
    /// keep the unit metric: warm-up adapts the step size only
    pub unit: bool,
    /// leapfrog steps per transition of fixed-length HMC; 0 for NUTS
    pub steps: usize,
    /// draw the number of steps uniformly from 1..=steps at each transition
    pub jitter: bool,
}

pub struct ChainOut {
    /// d × nkeep, column per draw (unconstrained)
    pub draws: Vec<f64>,
    /// 7 × nkeep, see STAT_NAMES
    pub stats: Vec<f64>,
    pub warmup_s: f64,
    pub sample_s: f64,
    pub stepsize: f64,
    /// the adapted inverse metric (diagonal, or d × d)
    pub inv_metric: Vec<f64>,
}

struct Nuts<'a, F: FnMut(&[f64], &mut [f64]) -> f64> {
    f: &'a mut F,
    rng: &'a mut Xoshiro,
    d: usize,
    a: Vec<f64>,
    lp: f64,
    minv: Vec<f64>,
    dense: bool,
    minv_d: Vec<f64>, // d × d inverse metric (column-major)
    u: Vec<f64>,      // its upper Cholesky factor
    eps: f64,
    max_depth: usize,
    steps: usize,
    jitter: bool,
    prop_lp: f64,
    n_leapfrog: usize,
    sum_metro: f64,
    divergent: bool,
    h0: f64,
}

#[inline]
fn lse(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        b
    } else if b == f64::NEG_INFINITY {
        a
    } else {
        let m = a.max(b);
        m + log(exp(a - m) + exp(b - m))
    }
}

impl<'a, F: FnMut(&[f64], &mut [f64]) -> f64> Nuts<'a, F> {
    #[inline]
    fn r(&self, b: usize) -> std::ops::Range<usize> {
        b * self.d..(b + 1) * self.d
    }
    #[inline]
    fn copy(&mut self, dst: usize, src: usize) {
        let s = self.r(src);
        self.a.copy_within(s, dst * self.d);
    }
    #[inline]
    fn dot(&self, x: usize, y: usize) -> f64 {
        let d = self.d;
        let (xs, ys) = (&self.a[x * d..x * d + d], &self.a[y * d..y * d + d]);
        let mut s = 0.0;
        for i in 0..d {
            s += xs[i] * ys[i];
        }
        s
    }
    fn fill0(&mut self, b: usize) {
        let r = self.r(b);
        self.a[r].fill(0.0);
    }
    /// out = x + y (elementwise)
    fn sum_into(&mut self, out: usize, x: usize, y: usize) {
        let d = self.d;
        for i in 0..d {
            self.a[out * d + i] = self.a[x * d + i] + self.a[y * d + i];
        }
    }
    fn add_into(&mut self, out: usize, x: usize) {
        let d = self.d;
        for i in 0..d {
            self.a[out * d + i] += self.a[x * d + i];
        }
    }
    /// out = M⁻¹ p
    fn psharp(&mut self, out: usize, p: usize) {
        let d = self.d;
        if self.dense {
            for i in 0..d {
                let mut s = 0.0;
                for j in 0..d {
                    s += self.minv_d[i + j * d] * self.a[p * d + j];
                }
                self.a[TMP * d + i] = s;
            }
            self.copy(out, TMP);
        } else {
            for i in 0..d {
                self.a[out * d + i] = self.minv[i] * self.a[p * d + i];
            }
        }
    }
    fn kin(&mut self, p: usize) -> f64 {
        let d = self.d;
        // TMP is psharp's scratch, so use RHO_EXT (not live during step-size search)
        self.psharp(RHO_EXT, p);
        let _ = d;
        self.dot(p, RHO_EXT) / 2.0
    }
    fn draw_p(&mut self) {
        let d = self.d;
        if self.dense {
            // Minv = U'U, so p = U⁻¹ u with u ~ N(0, I) has covariance M
            for i in 0..d {
                self.a[ZP * d + i] = self.rng.normal();
            }
            for i in (0..d).rev() {
                let mut s = self.a[ZP * d + i];
                for j in i + 1..d {
                    s -= self.u[i + j * d] * self.a[ZP * d + j];
                }
                self.a[ZP * d + i] = s / self.u[i + i * d];
            }
        } else {
            for i in 0..d {
                self.a[ZP * d + i] = self.rng.normal() / self.minv[i].sqrt();
            }
        }
    }
    fn grad(&mut self) -> f64 {
        let d = self.d;
        let (lo, hi) = self.a.split_at_mut(d);
        let lp = (self.f)(&lo[..d], &mut hi[..d]);
        if lp.is_nan() {
            f64::NEG_INFINITY
        } else {
            lp
        }
    }
    fn leap(&mut self, eps: f64) -> f64 {
        let d = self.d;
        for i in 0..d {
            self.a[ZP * d + i] += eps / 2.0 * self.a[ZG * d + i];
        }
        self.psharp(TMP, ZP);
        for i in 0..d {
            self.a[ZX * d + i] += eps * self.a[TMP * d + i];
        }
        let lp = self.grad();
        for i in 0..d {
            self.a[ZP * d + i] += eps / 2.0 * self.a[ZG * d + i];
        }
        self.lp = lp;
        lp
    }
    #[inline]
    fn lev(&self, depth: usize, j: usize) -> usize {
        NTOP + (depth - 1) * NLEV + j
    }
    fn criterion(&self, ps_minus: usize, ps_plus: usize, rho: usize) -> bool {
        self.dot(ps_plus, rho) > 0.0 && self.dot(ps_minus, rho) > 0.0
    }

    /// Stan's build_tree: writes the subtree's proposal into PROP_*, its begin/end momenta and
    /// p_sharps, adds its momentum to `rho`. Returns (valid, log-sum-weight).
    #[allow(clippy::too_many_arguments)]
    fn build(&mut self, depth: usize, ps_beg: usize, ps_end: usize, rho: usize, p_beg: usize, p_end: usize, sgn: f64) -> (bool, f64) {
        let d = self.d;
        if depth == 0 {
            let lp = self.leap(sgn * self.eps);
            self.n_leapfrog += 1;
            self.psharp(ps_beg, ZP);
            let mut h = -lp + self.dot(ZP, ps_beg) / 2.0;
            if h.is_nan() {
                h = f64::INFINITY;
            }
            if h - self.h0 > MAX_DELTA_H {
                self.divergent = true;
            }
            let lsw = self.h0 - h;
            self.sum_metro += if self.h0 - h > 0.0 { 1.0 } else { exp(self.h0 - h) };
            self.copy(PROP_X, ZX);
            self.copy(PROP_G, ZG);
            self.prop_lp = lp;
            self.copy(ps_end, ps_beg);
            for i in 0..d {
                let p = self.a[ZP * d + i];
                self.a[rho * d + i] += p;
            }
            self.copy(p_beg, ZP);
            self.copy(p_end, ZP);
            return (!self.divergent, lsw);
        }
        let l = |j| self.lev(depth, j);
        let (p_init_end, ps_init_end, rho_init, p_final_beg, ps_final_beg, rho_final, rho_ext, lprop_x, lprop_g) =
            (l(L_P_INIT_END), l(L_PS_INIT_END), l(L_RHO_INIT), l(L_P_FINAL_BEG), l(L_PS_FINAL_BEG), l(L_RHO_FINAL), l(L_RHO_EXT), l(L_PROP_X), l(L_PROP_G));
        // initial subtree
        self.fill0(rho_init);
        let (ok, lsw_init) = self.build(depth - 1, ps_beg, ps_init_end, rho_init, p_beg, p_init_end, sgn);
        if !ok {
            return (false, 0.0);
        }
        // keep the initial subtree's proposal while the final one is built
        self.copy(lprop_x, PROP_X);
        self.copy(lprop_g, PROP_G);
        let lp_init = self.prop_lp;
        self.fill0(rho_final);
        let (ok, lsw_final) = self.build(depth - 1, ps_final_beg, ps_end, rho_final, p_final_beg, p_end, sgn);
        if !ok {
            return (false, 0.0);
        }
        // multinomial choice between the two subtrees' proposals
        let lsw_sub = lse(lsw_init, lsw_final);
        let take_final = lsw_final > lsw_sub || self.rng.next_f64() < exp(lsw_final - lsw_sub);
        if !take_final {
            self.copy(PROP_X, lprop_x);
            self.copy(PROP_G, lprop_g);
            self.prop_lp = lp_init;
        }
        self.sum_into(rho_ext, rho_init, rho_final);
        self.add_into(rho, rho_ext);
        let mut persist = self.criterion(ps_beg, ps_end, rho_ext);
        self.sum_into(rho_ext, rho_init, p_final_beg);
        persist &= self.criterion(ps_beg, ps_final_beg, rho_ext);
        self.sum_into(rho_ext, rho_final, p_init_end);
        persist &= self.criterion(ps_init_end, ps_end, rho_ext);
        (persist, lsw_sub)
    }

    fn copy_ps(&mut self, dst: (usize, usize, usize), src: (usize, usize, usize)) {
        self.copy(dst.0, src.0);
        self.copy(dst.1, src.1);
        self.copy(dst.2, src.2);
    }

    /// One transition from (z, lp): (treedepth, n_leapfrog, accept_stat, divergent, energy).
    fn transition(&mut self) -> (usize, usize, f64, bool, f64) {
        if self.steps > 0 {
            return self.hmc_transition();
        }
        let d = self.d;
        const Z: (usize, usize, usize) = (ZX, ZP, ZG);
        const FWD: (usize, usize, usize) = (FWD_X, FWD_P, FWD_G);
        const BCK: (usize, usize, usize) = (BCK_X, BCK_P, BCK_G);
        self.draw_p();
        let lp0 = self.lp;
        self.copy_ps(FWD, Z);
        self.copy_ps(BCK, Z);
        self.copy(SAMP_X, ZX);
        self.copy(SAMP_G, ZG);
        let mut lp_samp = lp0;
        self.psharp(RHO_EXT, ZP);
        for b in [P_FWD_BCK, P_FWD_FWD, P_BCK_FWD, P_BCK_BCK, RHO] {
            self.copy(b, ZP);
        }
        for b in [PS_FWD_BCK, PS_FWD_FWD, PS_BCK_FWD, PS_BCK_BCK] {
            self.copy(b, RHO_EXT);
        }
        let mut lsw = 0.0;
        self.h0 = -lp0 + self.dot(ZP, PS_FWD_BCK) / 2.0;
        self.n_leapfrog = 0;
        self.sum_metro = 0.0;
        self.divergent = false;
        let mut depth = 0;
        while depth < self.max_depth {
            self.fill0(RHO_FWD);
            self.fill0(RHO_BCK);
            let (valid, lsw_sub);
            if self.rng.next_f64() > 0.5 {
                // extend forward from the forward end
                self.copy_ps(Z, FWD);
                self.lp = f64::NAN;
                self.copy(RHO_BCK, RHO);
                self.copy(P_BCK_FWD, P_FWD_BCK);
                self.copy(PS_BCK_FWD, PS_FWD_BCK);
                (valid, lsw_sub) = self.build(depth, PS_FWD_BCK, PS_FWD_FWD, RHO_FWD, P_FWD_BCK, P_FWD_FWD, 1.0);
                self.copy_ps(FWD, Z);
            } else {
                self.copy_ps(Z, BCK);
                self.copy(RHO_FWD, RHO);
                self.copy(P_FWD_BCK, P_BCK_FWD);
                self.copy(PS_FWD_BCK, PS_BCK_FWD);
                (valid, lsw_sub) = self.build(depth, PS_BCK_FWD, PS_BCK_BCK, RHO_BCK, P_BCK_FWD, P_BCK_BCK, -1.0);
                self.copy_ps(BCK, Z);
            }
            if !valid {
                break;
            }
            depth += 1;
            if lsw_sub > lsw || self.rng.next_f64() < exp(lsw_sub - lsw) {
                self.copy(SAMP_X, PROP_X);
                self.copy(SAMP_G, PROP_G);
                lp_samp = self.prop_lp;
            }
            lsw = lse(lsw, lsw_sub);
            self.sum_into(RHO, RHO_BCK, RHO_FWD);
            let mut persist = self.criterion(PS_BCK_BCK, PS_FWD_FWD, RHO);
            self.sum_into(RHO_EXT, RHO_BCK, P_FWD_BCK);
            persist &= self.criterion(PS_BCK_BCK, PS_FWD_BCK, RHO_EXT);
            self.sum_into(RHO_EXT, RHO_FWD, P_BCK_FWD);
            persist &= self.criterion(PS_BCK_FWD, PS_FWD_FWD, RHO_EXT);
            if !persist {
                break;
            }
        }
        self.copy(ZX, SAMP_X);
        self.copy(ZG, SAMP_G);
        self.lp = lp_samp;
        let acc = if self.n_leapfrog > 0 { self.sum_metro / self.n_leapfrog as f64 } else { 0.0 };
        let _ = d;
        (depth, self.n_leapfrog, acc, self.divergent, self.h0)
    }

    /// One transition of fixed-length HMC. A trajectory that diverges stops there and is rejected.
    fn hmc_transition(&mut self) -> (usize, usize, f64, bool, f64) {
        self.draw_p();
        let lp0 = self.lp;
        self.copy(SAMP_X, ZX);
        self.copy(SAMP_G, ZG);
        self.h0 = -lp0 + self.kin(ZP);
        let n = if self.jitter { 1 + ((self.rng.next_f64() * self.steps as f64) as usize).min(self.steps - 1) } else { self.steps };
        let (mut h, mut taken, mut divergent) = (self.h0, 0, false);
        while taken < n && !divergent {
            let lp = self.leap(self.eps);
            taken += 1;
            h = -lp + self.kin(ZP);
            divergent = !(h - self.h0 <= MAX_DELTA_H);
        }
        let acc = if divergent { 0.0 } else { exp(self.h0 - h).min(1.0) };
        if self.rng.next_f64() >= acc {
            self.copy(ZX, SAMP_X);
            self.copy(ZG, SAMP_G);
            self.lp = lp0;
        }
        (0, taken, acc, divergent, self.h0)
    }

    /// Stan's init_stepsize: double or halve until the one-step acceptance crosses 0.8.
    fn init_stepsize(&mut self) {
        let x0: Vec<f64> = self.a[self.r(ZX)].to_vec();
        let g0: Vec<f64> = self.a[self.r(ZG)].to_vec();
        let lp0 = self.lp;
        let d = self.d;
        let accept = |s: &mut Self, eps: f64| -> f64 {
            s.a[0..d].copy_from_slice(&x0);
            s.a[d..2 * d].copy_from_slice(&g0);
            s.lp = lp0;
            s.draw_p();
            let h0 = -lp0 + s.kin(ZP);
            let lp = s.leap(eps);
            let h = -lp + s.kin(ZP);
            if h.is_finite() {
                h0 - h
            } else {
                f64::NEG_INFINITY
            }
        };
        let mut eps = self.eps;
        if eps == 0.0 || eps.is_nan() || eps > 1e7 {
            return;
        }
        let l08 = log(0.8);
        let dir = if accept(self, eps) > l08 { 1 } else { -1 };
        for _ in 0..200 {
            let dh = accept(self, eps);
            if dir == 1 && !(dh > l08) {
                break;
            }
            if dir == -1 && !(dh < l08) {
                break;
            }
            eps = if dir == 1 { 2.0 * eps } else { eps / 2.0 };
            if eps > 1e7 || eps < 1e-12 {
                break;
            }
        }
        self.a[0..d].copy_from_slice(&x0);
        self.a[d..2 * d].copy_from_slice(&g0);
        self.lp = lp0;
        self.eps = eps;
    }
}

struct DualAvg {
    mu: f64,
    lebar: f64,
    hbar: f64,
    k: usize,
    delta: f64,
}
impl DualAvg {
    fn new(eps: f64, delta: f64) -> DualAvg {
        DualAvg { mu: log(10.0 * eps), lebar: 0.0, hbar: 0.0, k: 0, delta }
    }
    fn update(&mut self, accept: f64) -> f64 {
        self.k += 1;
        let m = self.k as f64;
        let eta = 1.0 / (m + 10.0);
        self.hbar = (1.0 - eta) * self.hbar + eta * (self.delta - accept);
        let le = self.mu - m.sqrt() / 0.05 * self.hbar;
        let w = crate::jmath::pow(m, -0.75);
        self.lebar = w * le + (1.0 - w) * self.lebar;
        exp(le)
    }
}

/// Upper Cholesky factor of a symmetric positive-definite d × d matrix (column-major).
fn chol_upper(c: &[f64], d: usize) -> Option<Vec<f64>> {
    let mut u = vec![0.0; d * d];
    for j in 0..d {
        let mut s = c[j + j * d];
        for k in 0..j {
            s -= u[k + j * d] * u[k + j * d];
        }
        if !(s > 0.0) {
            return None;
        }
        let ujj = s.sqrt();
        u[j + j * d] = ujj;
        for i in j + 1..d {
            let mut s = c[j + i * d];
            for k in 0..j {
                s -= u[k + j * d] * u[k + i * d];
            }
            u[j + i * d] = s / ujj;
        }
    }
    Some(u)
}

/// Stan's windowed warm-up: dual averaging of the step size and the metric estimated over
/// windows (init_buffer 75, term_buffer 50, base window 25 doubling). One `update` per warm-up
/// transition, in order.
struct Adapt {
    d: usize,
    nwarm: usize,
    delta: f64,
    dense: bool,
    it: usize,
    ib: usize,
    tb: usize,
    w0: usize,
    win_end: usize,
    win_size: usize,
    n_w: usize,
    wmean: Vec<f64>,
    wm2: Vec<f64>,
    wcov: Vec<f64>,
    da: DualAvg,
}

impl Adapt {
    fn new(d: usize, s: &Settings, eps: f64) -> Adapt {
        let nwarm = s.nwarm;
        let (mut ib, mut tb, mut w0) = (75usize, 50usize, 25usize);
        if nwarm < 20 || s.unit {
            ib = nwarm;
            tb = 0;
            w0 = 0;
        } else if ib + tb + w0 > nwarm {
            ib = (0.15 * nwarm as f64).round() as usize;
            tb = (0.1 * nwarm as f64).round() as usize;
            w0 = nwarm - ib - tb;
        }
        Adapt {
            d,
            nwarm,
            delta: s.delta,
            dense: s.dense,
            it: 0,
            ib,
            tb,
            w0,
            win_end: ib + w0,
            win_size: w0,
            n_w: 0,
            wmean: vec![0.0; d],
            wm2: vec![0.0; d],
            wcov: vec![0.0; if s.dense { d * d } else { 0 }],
            da: DualAvg::new(eps, s.delta),
        }
    }

    /// After warm-up transition number `self.it + 1`, with its acceptance statistic.
    fn update<F: FnMut(&[f64], &mut [f64]) -> f64>(&mut self, st: &mut Nuts<F>, acc: f64) {
        self.it += 1;
        let (it, d, nwarm, tb) = (self.it, self.d, self.nwarm, self.tb);
        st.eps = self.da.update(acc);
        if !(self.w0 > 0 && self.ib < it && it <= nwarm - tb) {
            return;
        }
        self.n_w += 1;
        let n_w = self.n_w;
        let x = &st.a[0..d];
        if self.dense {
            // Welford covariance: M2 += (x - mean_old)(x - mean_new)'
            let mut wdel = vec![0.0; d];
            for i in 0..d {
                wdel[i] = x[i] - self.wmean[i];
                self.wmean[i] += wdel[i] / n_w as f64;
            }
            for j in 0..d {
                let xj = x[j] - self.wmean[j];
                for i in 0..d {
                    self.wcov[i + j * d] += wdel[i] * xj;
                }
            }
        } else {
            for i in 0..d {
                let del = x[i] - self.wmean[i];
                self.wmean[i] += del / n_w as f64;
                self.wm2[i] += del * (x[i] - self.wmean[i]);
            }
        }
        if it == self.win_end {
            // new metric (Stan's regularisation towards 1e-3), restart the step size
            let nf = n_w as f64;
            let sh = nf / (nf + 5.0);
            let reg = 1e-3 * (5.0 / (nf + 5.0));
            if self.dense {
                let mut c = vec![0.0; d * d];
                let den = (n_w.max(2) - 1) as f64;
                for j in 0..d {
                    for i in 0..d {
                        c[i + j * d] = sh * (self.wcov[i + j * d] + self.wcov[j + i * d]) / 2.0 / den;
                    }
                    c[j + j * d] += reg;
                }
                if let Some(u) = chol_upper(&c, d) {
                    st.minv_d = c;
                    st.u = u;
                }
                self.wcov.fill(0.0);
            } else {
                for i in 0..d {
                    let v = if n_w > 1 { self.wm2[i] / (nf - 1.0) } else { 1.0 };
                    st.minv[i] = sh * v + reg;
                }
            }
            self.n_w = 0;
            self.wmean.fill(0.0);
            self.wm2.fill(0.0);
            st.init_stepsize();
            self.da = DualAvg::new(st.eps, self.delta);
            self.win_size *= 2;
            let mut next_end = self.win_end + self.win_size;
            // stretch the last window to the terminal buffer
            if next_end + 2 * self.win_size > nwarm - tb {
                next_end = nwarm - tb;
            }
            self.win_end = next_end;
        }
    }
}

/// The state a Gibbs block's NUTS sampler keeps between sweeps, as one `Vector{Float64}` so Tuar
/// code can carry it as a value: settings, iteration, step size, dual averaging, the warm-up
/// windows and the metric. Everything else is rebuilt at each step (the other blocks may have
/// changed the log density since the last one).
pub struct StepState {
    pub s: Settings,
    pub iter: usize,
    eps: f64,
    minv: Vec<f64>,
    minv_d: Vec<f64>,
    u: Vec<f64>,
    ad: Option<Adapt>,
}

const HDR: usize = 20;

impl StepState {
    pub fn new(d: usize, s: Settings) -> StepState {
        let (minv_d, u) = if s.dense {
            let mut eye = vec![0.0; d * d];
            for i in 0..d {
                eye[i + i * d] = 1.0;
            }
            (eye.clone(), eye)
        } else {
            (Vec::new(), Vec::new())
        };
        StepState { s, iter: 0, eps: 1.0, minv: vec![1.0; d], minv_d, u, ad: None }
    }

    pub fn to_vec(&self) -> Vec<f64> {
        let d = self.minv.len();
        let mut v = vec![0.0; HDR];
        v[0] = d as f64;
        v[1] = self.s.nwarm as f64;
        v[2] = self.s.delta;
        v[3] = self.s.max_depth as f64;
        v[4] = if self.s.unit { 2.0 } else { self.s.dense as u8 as f64 };
        v[5] = self.iter as f64;
        v[6] = self.eps;
        v[19] = if self.s.jitter { -(self.s.steps as f64) } else { self.s.steps as f64 };
        v.extend_from_slice(&self.minv);
        v.extend_from_slice(&self.minv_d);
        v.extend_from_slice(&self.u);
        if let Some(a) = &self.ad {
            v[7] = 1.0;
            for (k, x) in [a.da.mu, a.da.lebar, a.da.hbar, a.da.k as f64, a.it as f64, a.ib as f64, a.tb as f64, a.w0 as f64, a.win_end as f64, a.win_size as f64, a.n_w as f64]
                .into_iter()
                .enumerate()
            {
                v[8 + k] = x;
            }
            v.extend_from_slice(&a.wmean);
            v.extend_from_slice(&a.wm2);
            v.extend_from_slice(&a.wcov);
        }
        v
    }

    pub fn from_vec(v: &[f64]) -> Option<StepState> {
        if v.len() < HDR {
            return None;
        }
        let d = v[0] as usize;
        let dense = v[4] == 1.0;
        let s = Settings { nwarm: v[1] as usize, nkeep: 0, thin: 1, delta: v[2], max_depth: v[3] as usize, dense, unit: v[4] == 2.0, steps: v[19].abs() as usize, jitter: v[19] < 0.0 };
        let dd = if dense { d * d } else { 0 };
        let mut p = HDR;
        let mut take = |n: usize| -> Option<Vec<f64>> {
            let x = v.get(p..p + n)?.to_vec();
            p += n;
            Some(x)
        };
        let minv = take(d)?;
        let minv_d = take(dd)?;
        let u = take(dd)?;
        let ad = if v[7] != 0.0 {
            let (wmean, wm2, wcov) = (take(d)?, take(d)?, take(dd)?);
            Some(Adapt {
                d,
                nwarm: s.nwarm,
                delta: s.delta,
                dense,
                it: v[12] as usize,
                ib: v[13] as usize,
                tb: v[14] as usize,
                w0: v[15] as usize,
                win_end: v[16] as usize,
                win_size: v[17] as usize,
                n_w: v[18] as usize,
                wmean,
                wm2,
                wcov,
                da: DualAvg { mu: v[8], lebar: v[9], hbar: v[10], k: v[11] as usize, delta: s.delta },
            })
        } else {
            None
        };
        Some(StepState { s, iter: v[5] as usize, eps: v[6], minv, minv_d, u, ad })
    }
}

/// One NUTS transition from `x` for a Gibbs block, warm-up included while `iter < nwarm`. The
/// first call finds the initial step size. Returns the new point and the transition's statistics
/// (Stan's `STAT_NAMES`).
pub fn step<F: FnMut(&[f64], &mut [f64]) -> f64>(f: &mut F, x: &[f64], rng: &mut Xoshiro, ss: &mut StepState) -> Result<(Vec<f64>, [f64; 7]), String> {
    let d = x.len();
    let nbuf = NTOP + (ss.s.max_depth + 1) * NLEV;
    let mut st = Nuts {
        f,
        rng,
        d,
        a: vec![0.0; nbuf * d],
        lp: 0.0,
        minv: std::mem::take(&mut ss.minv),
        dense: ss.s.dense,
        minv_d: std::mem::take(&mut ss.minv_d),
        u: std::mem::take(&mut ss.u),
        eps: ss.eps,
        max_depth: ss.s.max_depth,
        steps: ss.s.steps,
        jitter: ss.s.jitter,
        prop_lp: 0.0,
        n_leapfrog: 0,
        sum_metro: 0.0,
        divergent: false,
        h0: 0.0,
    };
    st.a[0..d].copy_from_slice(x);
    st.lp = st.grad();
    let restore = |ss: &mut StepState, st: Nuts<F>| {
        ss.minv = st.minv;
        ss.minv_d = st.minv_d;
        ss.u = st.u;
        ss.eps = st.eps;
    };
    if !st.lp.is_finite() {
        let msg = if ss.iter == 0 { "the log density is not finite at the initial values" } else { "the log density is not finite at the current values" };
        restore(ss, st);
        return Err(msg.into());
    }
    if ss.iter == 0 {
        st.init_stepsize();
        if ss.s.nwarm > 0 {
            ss.ad = Some(Adapt::new(d, &ss.s, st.eps));
        }
    }
    let (dep, nl, acc, div, en) = st.transition();
    ss.iter += 1;
    if ss.iter <= ss.s.nwarm {
        if let Some(ad) = ss.ad.as_mut() {
            ad.update(&mut st, acc);
        }
        if ss.iter == ss.s.nwarm {
            if let Some(ad) = ss.ad.take() {
                st.eps = exp(ad.da.lebar);
            }
        }
    }
    let xn = st.a[0..d].to_vec();
    let stats = [st.lp, acc, st.eps, dep as f64, nl as f64, div as u8 as f64, en];
    restore(ss, st);
    Ok((xn, stats))
}

/// Run one chain on `f(x, g) -> log density` (gradient written into g) from `x0`.
pub fn chain<F: FnMut(&[f64], &mut [f64]) -> f64>(f: &mut F, x0: &[f64], rng: &mut Xoshiro, s: &Settings) -> Result<ChainOut, String> {
    let d = x0.len();
    let nbuf = NTOP + (s.max_depth + 1) * NLEV;
    let mut st = Nuts {
        f,
        rng,
        d,
        a: vec![0.0; nbuf * d],
        lp: 0.0,
        minv: vec![1.0; d],
        dense: s.dense,
        minv_d: Vec::new(),
        u: Vec::new(),
        eps: 1.0,
        max_depth: s.max_depth,
        steps: s.steps,
        jitter: s.jitter,
        prop_lp: 0.0,
        n_leapfrog: 0,
        sum_metro: 0.0,
        divergent: false,
        h0: 0.0,
    };
    if s.dense {
        let mut eye = vec![0.0; d * d];
        for i in 0..d {
            eye[i + i * d] = 1.0;
        }
        st.minv_d = eye.clone();
        st.u = eye;
    }
    st.a[0..d].copy_from_slice(x0);
    st.lp = st.grad();
    if !st.lp.is_finite() {
        return Err("the log density is not finite at the initial values".into());
    }
    let t0 = crate::clock::Instant::now();
    st.init_stepsize();
    let mut ad = Adapt::new(d, s, st.eps);
    for _ in 1..=s.nwarm {
        let (_, _, acc, _, _) = st.transition();
        ad.update(&mut st, acc);
    }
    if s.nwarm > 0 {
        st.eps = exp(ad.da.lebar);
    }
    let warmup_s = t0.elapsed().as_secs_f64();
    let t1 = crate::clock::Instant::now();
    let nkeep = s.nkeep;
    let mut draws = vec![0.0; d * nkeep];
    let mut stats = vec![0.0; 7 * nkeep];
    for k in 0..nkeep {
        let mut res = (0, 0, 0.0, false, 0.0);
        for _ in 0..s.thin.max(1) {
            res = st.transition();
        }
        draws[k * d..(k + 1) * d].copy_from_slice(&st.a[0..d]);
        let (dep, nl, acc, div, en) = res;
        stats[k * 7..k * 7 + 7].copy_from_slice(&[st.lp, acc, st.eps, dep as f64, nl as f64, div as u8 as f64, en]);
    }
    let sample_s = t1.elapsed().as_secs_f64();
    let inv_metric = if s.dense { st.minv_d.clone() } else { st.minv.clone() };
    Ok(ChainOut { draws, stats, warmup_s, sample_s, stepsize: st.eps, inv_metric })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn samples_a_correlated_gaussian() {
        // N(μ, Σ) with Σ = [1 0.8; 0.8 1] (precision P), mean (1, -2)
        let p = [1.0 / 0.36, -0.8 / 0.36, -0.8 / 0.36, 1.0 / 0.36];
        let mu = [1.0, -2.0];
        let mut f = |x: &[f64], g: &mut [f64]| {
            let r = [x[0] - mu[0], x[1] - mu[1]];
            g[0] = -(p[0] * r[0] + p[2] * r[1]);
            g[1] = -(p[1] * r[0] + p[3] * r[1]);
            -(r[0] * (p[0] * r[0] + p[2] * r[1]) + r[1] * (p[1] * r[0] + p[3] * r[1])) / 2.0
        };
        // (steps of one length can bring a Gaussian's trajectories back to where they began, so
        // those runs draw the length)
        for (dense, steps, jitter) in [(false, 0, false), (true, 0, false), (false, 10, true), (true, 4, true)] {
            let mut rng = Xoshiro::from_seed(11);
            let s = Settings { nwarm: 1000, nkeep: 4000, thin: 1, delta: 0.8, max_depth: 10, dense, unit: false, steps, jitter };
            let out = chain(&mut f, &[0.0, 0.0], &mut rng, &s).unwrap();
            let n = s.nkeep as f64;
            let m0 = (0..s.nkeep).map(|k| out.draws[2 * k]).sum::<f64>() / n;
            let m1 = (0..s.nkeep).map(|k| out.draws[2 * k + 1]).sum::<f64>() / n;
            let v0 = (0..s.nkeep).map(|k| (out.draws[2 * k] - m0).powi(2)).sum::<f64>() / n;
            let c01 = (0..s.nkeep).map(|k| (out.draws[2 * k] - m0) * (out.draws[2 * k + 1] - m1)).sum::<f64>() / n;
            assert!((m0 - 1.0).abs() < 0.1 && (m1 + 2.0).abs() < 0.1, "means {m0} {m1}");
            assert!((v0 - 1.0).abs() < 0.15 && (c01 - 0.8).abs() < 0.15, "var {v0} cov {c01}");
        }
    }
}

#[cfg(test)]
mod overhead {
    use super::*;
    /// Sampler cost per leapfrog step on a standard normal (the gradient is nearly free):
    /// `cargo test --release -p tuar-vm --lib nuts_overhead -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn nuts_overhead() {
        for d in [5usize, 50, 500] {
            let mut f = |x: &[f64], g: &mut [f64]| {
                let mut s = 0.0;
                for i in 0..x.len() {
                    g[i] = -x[i];
                    s -= x[i] * x[i] / 2.0;
                }
                s
            };
            let mut rng = Xoshiro::from_seed(1);
            let s = Settings { nwarm: 1000, nkeep: 1000, thin: 1, delta: 0.8, max_depth: 10, dense: false, unit: false, steps: 0, jitter: false };
            let t = crate::clock::Instant::now();
            let out = chain(&mut f, &vec![0.5; d], &mut rng, &s).unwrap();
            let nl: f64 = (0..s.nkeep).map(|k| out.stats[k * 7 + 4]).sum::<f64>() / s.nkeep as f64;
            let el = t.elapsed().as_secs_f64();
            println!("d {d}: {:.3} s, {:.1} leapfrog/draw, {:.0} ns per leapfrog (sampling only)", el, nl, out.sample_s / (nl * s.nkeep as f64) * 1e9);
        }
    }
}
