//! The likelihood of a regression model on the GPU (`brm(...; gpu = true)`).
//!
//! The data live there. Each evaluation sends θ's part of the linear predictor (the coefficients,
//! each group's effects `r`, the auxiliary values), runs one kernel over the observations and
//! fetches sums: the log-likelihood, Σw, the auxiliary derivatives and Σ Z w per group level
//! (w = d loglik / d eta), with `Xc' w` from cuBLAS. Priors, the transforms of the group effects
//! and NUTS itself stay on the CPU (density.rs), so an evaluation costs a few transfers of some
//! numbers and the kernel: worth it from some tens of thousands of observations.
use super::density::{GWork, Model};
use super::family::Fam;
use crate::gpu::cuda::{self, Cuda, KArg, Mem};
use std::fmt::Write;
use std::rc::Rc;

pub struct Device {
    c: Rc<Cuda>,
    y: Rc<Mem>,
    x1: Rc<Mem>,
    x2: Rc<Mem>,
    wts: Rc<Mem>,
    offset: Rc<Mem>,
    xc: Rc<Mem>,
    /// each group term's level (as a number) and Z' by observation
    gs: Vec<(Rc<Mem>, Rc<Mem>)>,
    w: Rc<Mem>,
    src: String,
    blocks: usize,
    /// the log-likelihood was not computed: why
    pub failed: Option<String>,
}

/// The sums over the observations.
pub struct Sums {
    pub ll: f64,
    pub w: f64,
    pub aux: [f64; 2],
    pub xw: Vec<f64>,
}

/// v, gm, g1 and g2 of an observation from y, x1, x2, e and p, as each `Kernel::ll_grad` (family.rs)
fn code(f: Fam) -> &'static str {
    match f {
        Fam::Gaussian => "double r = (y - e) * p[1], r2 = r * r; v = -r2 / 2 - p[0]; gm = r * p[1]; g1 = r2 - 1;",
        Fam::Lognormal => "double r = (x1 - e) * p[1], r2 = r * r; v = -r2 / 2 - p[0]; gm = r * p[1]; g1 = r2 - 1;",
        Fam::Student => {
            "double is = p[0], nu = p[1], d = y - e, r2 = (d * is) * (d * is), q = nu + r2, l1 = log1p(r2 / nu);
v = p[3] - (nu + 1) / 2 * l1; gm = (nu + 1) * d * is * is / q; g1 = -1 + (nu + 1) * r2 / q;
g2 = (p[4] - l1 / 2 + (nu + 1) * r2 / (2 * nu * q)) * p[2];"
        }
        Fam::BernoulliLogit => "double x = exp(-fabs(e)); v = y * e - (fmax(e, 0.0) + log1p(x)); gm = y - (e >= 0 ? 1 / (1 + x) : x / (1 + x));",
        Fam::BernoulliProbit => {
            "double s = y > 0 ? e : -e, c = 0.7071067811865476;
v = s < -1 ? log(erfcx(-s * c) / 2) - s * s / 2 : log1p(-erfc(s * c) / 2);
gm = exp(-s * s / 2 - 0.9189385332046728 - v); if (!(y > 0)) gm = -gm;"
        }
        Fam::BinomialLogit => "double x = exp(-fabs(e)); v = y * e - x1 * (fmax(e, 0.0) + log1p(x)); gm = y - x1 * (e >= 0 ? 1 / (1 + x) : x / (1 + x));",
        Fam::PoissonLog => "double m = exp(e); v = y * e - m; gm = y - m;",
        Fam::NegBinomialLog => {
            "double lp = p[0], phi = p[1], lmp = fmax(e, lp) + log1p(exp(-fabs(e - lp))), mu = exp(e), a = 0, b = 0;
if (y < 8) { for (double k = 0; k < y; k += 1) { a += log(phi + k); b += 1 / (phi + k); } }
else { a = lgamma(y + phi) - p[2]; b = digamma_(y + phi) - p[3]; }
v = a + phi * (lp - lmp) + y * (e - lmp); gm = phi * (y - mu) / (mu + phi);
g1 = (b + lp - lmp + 1 - (y + phi) / (mu + phi)) * phi;"
        }
        Fam::GammaLog => "double la = p[0], a = p[1], q = y * exp(-e); v = a * (la - e) - p[2] + (a - 1) * x1 - a * q; gm = a * (q - 1); g1 = a * (la + 1 - e - p[3] + x1 - q);",
        Fam::ExponentialLog => "double q = y * exp(-e); v = -e - q; gm = q - 1;",
        Fam::BetaLogit => {
            "double phi = p[0], mu = 1 / (1 + exp(-e)), a = mu * phi, b = phi - a, da = digamma_(a), db = digamma_(b);
v = p[1] - lgamma(a) - lgamma(b) + phi * (x1 + mu * x2); gm = phi * (db - da + x2) * mu * (1 - mu);
g1 = (p[2] - mu * da - (1 - mu) * db + x1 + mu * x2) * phi;"
        }
        Fam::WeibullLog => {
            "double k = p[1], ll = e - p[2], d = x1 - ll, z = exp(k * d), dl = k * (z - 1);
v = p[0] - k * ll + (k - 1) * x1 - z; gm = dl; g1 = (1 / k + d - z * d + dl * p[3] / (k * k)) * k;"
        }
    }
}

/// Numbers sent before the coefficients: the intercept and `Fam::pre`.
const HEAD: usize = 7;

fn source(m: &Model, blocks: usize) -> String {
    let mut b = String::from("extern \"C\" __global__ void k(double* out, double* w, long long n, const double* t, const double* ys, const double* x1s, const double* x2s, const double* wts, const double* off, const double* xc");
    for g in 0..m.groups.len() {
        let _ = write!(b, ", const double* lev{g}, const double* zt{g}");
    }
    b += ") {\n__shared__ double sh[4][256];\ndouble acc[4] = {0, 0, 0, 0};\nconst double* p = t + 1;\n";
    b += "for (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < n; i += (long long)gridDim.x * 256) {\n";
    b += "double e = t[0], y = ys[i], x1 = x1s[i], x2 = x2s[i], v, gm, g1 = 0, g2 = 0;\n";
    if m.has_offset {
        b += "e += off[i];\n";
    }
    if m.k > 0 {
        let _ = writeln!(b, "for (int j = 0; j < {}; j++) e += xc[i + j * n] * t[{HEAD} + j];", m.k);
    }
    let mut r = HEAD + m.k;
    for (g, gb) in m.groups.iter().enumerate() {
        let _ = writeln!(b, "long long j{g} = {} * (long long)lev{g}[i];", gb.q);
        if gb.unit {
            let _ = writeln!(b, "e += t[{r} + j{g}];");
        } else {
            let _ = writeln!(b, "for (int q = 0; q < {0}; q++) e += zt{g}[i * {0} + q] * t[{r} + j{g} + q];", gb.q);
        }
        r += gb.q * gb.nlev;
    }
    let _ = writeln!(b, "{{ {} }}", code(m.fam));
    if m.weighted {
        b += "{ double u = wts[i]; v *= u; gm *= u; g1 *= u; g2 *= u; }\n";
    }
    b += "w[i] = gm; acc[0] += v; acc[1] += gm; acc[2] += g1; acc[3] += g2;\n";
    let mut r = 4 * blocks;
    for (g, gb) in m.groups.iter().enumerate() {
        if gb.unit {
            let _ = writeln!(b, "atomicAdd(&out[{r} + j{g}], gm);");
        } else {
            let _ = writeln!(b, "for (int q = 0; q < {0}; q++) atomicAdd(&out[{r} + j{g} + q], gm * zt{g}[i * {0} + q]);", gb.q);
        }
        r += gb.q * gb.nlev;
    }
    b += "}\nint h = threadIdx.x;\nfor (int a = 0; a < 4; a++) sh[a][h] = acc[a];\n";
    b += "for (int s = 128; s > 0; s /= 2) { __syncthreads(); if (h < s) for (int a = 0; a < 4; a++) sh[a][h] += sh[a][h + s]; }\n";
    b += "if (h == 0) for (int a = 0; a < 4; a++) out[(long long)blockIdx.x * 4 + a] = sh[a][0];\n}\n";
    crate::gpu::preamble(&b) + &b
}

impl Device {
    /// The model's data on the GPU, or nothing if the CPU stands in for one (`TUAR_GPU=host`).
    pub fn new(m: &Model) -> Result<Option<Device>, String> {
        let Some(c) = crate::gpu::cuda_device()? else { return Ok(None) };
        let blocks = m.n.div_ceil(256).clamp(1, 512);
        let mut gs = vec![];
        for g in &m.groups {
            let idx: Vec<f64> = g.idx.iter().map(|&j| j as f64).collect();
            gs.push((c.upload(&idx)?, c.upload(if g.unit { &[] } else { &g.zt })?));
        }
        let some = |on: bool, x: &[f64]| c.upload(if on { x } else { &[] });
        Ok(Some(Device {
            y: c.upload(&m.y)?,
            x1: c.upload(&m.x1)?,
            x2: c.upload(&m.x2)?,
            wts: some(m.weighted, &m.wts)?,
            offset: some(m.has_offset, &m.offset)?,
            xc: c.upload(&m.xc)?,
            gs,
            w: c.alloc(m.n)?,
            src: source(m, blocks),
            blocks,
            failed: None,
            c,
        }))
    }

    /// The sums at θ, with each group's effects `r` in `gws` already, and Σ Z w by level put there.
    pub(super) fn eval(&self, m: &Model, th: &[f64], gws: &mut [GWork]) -> Result<Sums, String> {
        let c = &self.c;
        let naux = m.fam.naux();
        let mut t = vec![if m.intercept { th[0] } else { 0.0 }];
        t.extend(m.fam.pre(&th[m.aux0..m.aux0 + naux]));
        t.extend(&th[m.b0..m.b0 + m.k]);
        gws.iter().for_each(|g| t.extend(&g.r));
        let t = c.upload(&t)?;
        let len = 4 * self.blocks + gws.iter().map(|g| g.r.len()).sum::<usize>();
        let out = c.zeros(len)?;
        let mut args: Vec<KArg> = vec![KArg::Ptr(out.ptr), KArg::Ptr(self.w.ptr), KArg::I(m.n as i64)];
        args.extend([&t, &self.y, &self.x1, &self.x2, &self.wts, &self.offset, &self.xc].map(|p| KArg::Ptr(p.ptr)));
        args.extend(self.gs.iter().flat_map(|(a, b)| [KArg::Ptr(a.ptr), KArg::Ptr(b.ptr)]));
        c.run(&self.src, &args, self.blocks, 256)?;
        let xw = if m.k > 0 && m.n > 0 {
            let r = c.gemm(true, false, m.k, 1, m.n, self.xc.ptr, self.w.ptr)?;
            c.download(r.ptr, m.k)?
        } else {
            vec![0.0; m.k]
        };
        let o = c.download(out.ptr, len)?;
        let sum = |a: usize| (0..self.blocks).map(|b| o[b * 4 + a]).sum::<f64>();
        let mut at = 4 * self.blocks;
        for g in gws {
            let n = g.g.len();
            g.g.copy_from_slice(&o[at..at + n]);
            at += n;
        }
        Ok(Sums { ll: sum(0), w: sum(1), aux: [sum(2), sum(3)], xw })
    }
}
