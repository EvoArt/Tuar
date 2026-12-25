//! Training the library's networks on the GPU (`NeuralNet(...; gpu = true)`).
//!
//! The same steps as `Net` in mlkern.rs, with the same mini-batches and the same units dropped, so
//! that the two can be compared. The data and the weights stay on the device: a step sends nothing
//! and waits for nothing, and an epoch sends the order of the observations and fetches its loss.
//! Each layer is a matrix product (cuBLAS) and one kernel. The biases are the last row of the
//! weights, (inputs + 1) × units, and the inputs have a last row of ones, so the products take care
//! of them too.
use super::cuda::{Cuda, KArg, Mem, Ptr};
use crate::mlkern::{cox_of, Spec, Trainer};
use std::rc::Rc;

const GENERATOR: u64 = 48271;
const MODULUS: u64 = 2147483647;
fn advance(seed: u64, mut by: usize) -> u64 {
    let (mut s, mut a) = (seed, GENERATOR);
    while by > 0 {
        if by & 1 == 1 {
            s = s * a % MODULUS;
        }
        a = a * a % MODULUS;
        by >>= 1;
    }
    s
}

/// Activations and their derivatives (codes as `_ACT_NAMES` in mlnets.tuar) for numbers of type R.
macro_rules! activations {
    () => {
        "__device__ R logistic_(R z) { return R(1) / (R(1) + exp(-z)); }
__device__ R act_(I a, R z) {
switch (a) {
case 0: return z;
case 1: return tanh(z);
case 2: return z > 0 ? z : R(0);
case 3: return logistic_(z);
case 4: return z > 0 ? z + log1p(exp(-z)) : log1p(exp(z));
case 5: return z * R(0.5) * erfc(R(-0.7071067811865476) * z);
default: return z * logistic_(z);
}
}
__device__ R dact_(I a, R z) {
switch (a) {
case 0: return 1;
case 1: { R h = tanh(z); return R(1) - h * h; }
case 2: return z > 0 ? R(1) : R(0);
case 3: { R h = logistic_(z); return h * (R(1) - h); }
case 4: return logistic_(z);
case 5: return R(0.5) * erfc(R(-0.7071067811865476) * z) + z * R(0.3989422804014327) * exp(R(-0.5) * z * z);
default: { R s = logistic_(z); return s + z * s * (R(1) - s); }
}
}
"
    };
}
pub(super) use activations;
/// Whether dropout keeps the element `k`: the generator of `Net::forward` in mlkern.rs, moved on
/// `k + 1` steps from the state `s`.
const KEEPS: &str = "__device__ bool keeps_(unsigned long long s, I k, double keep) {
unsigned long long a = 48271, m = 2147483647;
for (I by = k + 1; by > 0; by >>= 1) {
if (by & 1) s = s * a % m;
a = a * a % m;
}
return (double)s < keep * 2147483647.0;
}
";
/// The observations' inputs, a row of ones below them.
const GATHER: &str = "extern \"C\" __global__ void k(R* h, const R* x, const unsigned* obs, I p, I b, I seed, double keep) {
for (I i = (I)blockIdx.x * 256 + threadIdx.x; i < (p + 1) * b; i += (I)gridDim.x * 256) {
I c = i / (p + 1), r = i - c * (p + 1);
R v = r < p ? x[(I)obs[c] * p + r] : R(1);
if (keep < 1 && r < p) v = keeps_(seed, c * p + r, keep) ? v / R(keep) : R(0);
h[i] = v;
}
}
";
const ACTIVATE: &str = "extern \"C\" __global__ void k(R* h, const R* z, I a, I p, I b, I seed, double keep) {
for (I i = (I)blockIdx.x * 256 + threadIdx.x; i < (p + 1) * b; i += (I)gridDim.x * 256) {
I c = i / (p + 1), r = i - c * (p + 1);
R v = r < p ? act_(a, z[c * p + r]) : R(1);
if (keep < 1 && r < p) v = keeps_(seed, c * p + r, keep) ? v / R(keep) : R(0);
h[i] = v;
}
}
";
/// Errors through a layer's activation, and the dropout after it.
const BACK: &str = "extern \"C\" __global__ void k(R* d, const R* z, I a, I p, I b, I seed, double keep) {
for (I i = (I)blockIdx.x * 256 + threadIdx.x; i < p * b; i += (I)gridDim.x * 256) {
R v = d[i] * dact_(a, z[i]);
if (keep < 1) v = keeps_(seed, i, keep) ? v / R(keep) : R(0);
d[i] = v;
}
}
";
/// Derivatives of the loss by output, and its sum, added to the block's place in `out`.
const LOSS: &str = "extern \"C\" __global__ void k(double* out, R* d, const R* f, const R* y, const R* wt, const R* off, const unsigned* obs, I loss, I q, I b, I weighted, I shifted, double tau) {
__shared__ double sh[256];
double total = 0;
for (I c = (I)blockIdx.x * 256 + threadIdx.x; c < b; c += (I)gridDim.x * 256) {
I o = obs[c];
double l = 0;
const R* fc = f + c * q;
const R* yc = y + o * q;
R* dc = d + c * q;
if (loss == 0) {
for (I j = 0; j < q; j++) { R u = fc[j] - yc[j]; dc[j] = u; l += 0.5 * (u * u); }
} else if (loss == 1) {
R m = fc[0], e = 0;
for (I j = 1; j < q; j++) if (fc[j] > m) m = fc[j];
for (I j = 0; j < q; j++) e += exp(fc[j] - m);
R le = log(e);
for (I j = 0; j < q; j++) { l -= yc[j] * (fc[j] - m - le); dc[j] = exp(fc[j] - m) / e - yc[j]; }
} else if (loss == 2) {
double e = (double)fc[0] + (shifted ? off[o] : R(0)), m = exp(e);
l = m - yc[0] * e;
dc[0] = R(m) - yc[0];
} else {
dc[0] = (yc[0] < fc[0] ? R(1) : R(0)) - R(tau);
l = (fc[0] - yc[0]) * dc[0];
}
if (weighted) { l *= wt[o]; for (I j = 0; j < q; j++) dc[j] *= wt[o]; }
total += l;
}
int h = threadIdx.x;
sh[h] = total;
for (int s = 128; s > 0; s /= 2) { __syncthreads(); if (h < s) sh[h] += sh[h + s]; }
if (h == 0) out[blockIdx.x] += sh[0];
}
";
const ADAM: &str = "extern \"C\" __global__ void k(R* w, R* m, R* v, const R* g, const R* decay, I n, double scale, double lr, double c1, double c2) {
for (I i = (I)blockIdx.x * 256 + threadIdx.x; i < n; i += (I)gridDim.x * 256) {
R u = g[i] * R(scale);
R mi = R(0.9) * m[i] + R(0.1) * u, vi = R(0.999) * v[i] + R(0.001) * u * u;
m[i] = mi;
v[i] = vi;
w[i] -= R(lr) * ((mi * R(c1)) / (sqrt(vi * R(c2)) + R(1e-8)) + decay[i] * w[i]);
}
}
";
/// Blocks a kernel over the elements is split into at most, and the places for sums of the loss.
const BLOCKS: usize = 512;

pub(crate) struct Net<'v> {
    c: Rc<Cuda>,
    single: bool,
    /// the kernels, written out for the type of the numbers
    code: [String; 5],
    sizes: Vec<usize>,
    acts: &'v [i64],
    drops: &'v [f64],
    seed: u64,
    /// per layer: the state its dropout started from
    starts: Vec<i64>,
    loss: i64,
    tau: f64,
    lr: f64,
    batch: usize,
    /// observations (or events) the held-out loss is a mean over
    some: f64,
    /// on the host, for Cox's likelihood
    y_: &'v [f64],
    w_: &'v [f64],
    offset_: &'v [f64],
    event_: &'v [f64],
    x: Rc<Mem>,
    y: Rc<Mem>,
    wt: Rc<Mem>,
    offset: Rc<Mem>,
    decay: Rc<Mem>,
    /// weights, Adam's two moments and the gradient; the weights kept
    w: Rc<Mem>,
    m: Rc<Mem>,
    v: Rc<Mem>,
    g: Rc<Mem>,
    kept: Option<Rc<Mem>>,
    /// per layer: outputs with a row of ones, before the activation, errors
    h: Vec<Rc<Mem>>,
    z: Vec<Rc<Mem>>,
    d: Vec<Rc<Mem>>,
    valid: Option<Rc<Mem>>,
}

impl<'v> Net<'v> {
    /// The network and its data on the GPU; nothing if the CPU stands in for one.
    pub fn new(s: &Spec<'v>, w: &[f64], sizes: Vec<usize>, batch: usize, some: f64) -> Result<Option<Net<'v>>, String> {
        let Some(c) = super::cuda_device()? else { return Ok(None) };
        let get = |n: &str| s.floats(n).map_err(|_| format!("internal error: no `{n}`"));
        let int = |n: &str| s.int(n).map_err(|_| format!("internal error: no `{n}`"));
        let num = |n: &str| s.num(n).map_err(|_| format!("internal error: no `{n}`"));
        let single = int("single")? != 0;
        let real = if single { "typedef float R;\n" } else { "typedef double R;\n" };
        let code = [GATHER, ACTIVATE, BACK, LOSS, ADAM].map(|k| format!("typedef long long I;\n{real}{}{KEEPS}{k}", activations!()));
        let up = |x: &[f64]| if single { c.upload_as(&x.iter().map(|x| *x as f32).collect::<Vec<f32>>()) } else { c.upload(x) };
        let words = |n: usize| if single { n.div_ceil(2) } else { n };
        let acts = s.ints("acts").map_err(|_| "internal error: no `acts`")?;
        let chunk = batch.max(CHECK);
        let space = |ones: usize| sizes.iter().map(|q| c.alloc(words((q + ones) * chunk))).collect::<Result<Vec<_>, _>>();
        let np = w.len();
        Ok(Some(Net {
            x: up(get("X")?)?,
            y: up(get("Y")?)?,
            wt: up(get("w")?)?,
            offset: up(get("offset")?)?,
            decay: up(&turned(get("decay")?, &sizes, true))?,
            w: up(&turned(w, &sizes, true))?,
            m: c.zeros(words(np))?,
            v: c.zeros(words(np))?,
            g: c.alloc(words(np))?,
            kept: None,
            h: space(1)?,
            z: space(0)?,
            d: space(0)?,
            valid: None,
            starts: vec![0; sizes.len()],
            seed: int("seed")?.clamp(1, MODULUS as i64 - 1) as u64,
            loss: int("loss")?,
            tau: num("tau")?,
            lr: num("rate")?,
            y_: get("Y")?,
            w_: get("w")?,
            offset_: get("offset")?,
            event_: get("event")?,
            drops: get("drops")?,
            single,
            code,
            sizes,
            acts,
            batch,
            some,
            c,
        }))
    }
    fn run(&self, k: usize, args: &[KArg], elements: usize) -> Result<(), String> {
        self.c.run(&self.code[k], args, elements.div_ceil(256).min(BLOCKS), 256)
    }
    fn at(&self, p: Ptr, n: usize) -> Ptr {
        p + (n * if self.single { 4 } else { 8 }) as Ptr
    }
    fn host(&self, p: Ptr, n: usize) -> Result<Vec<f64>, String> {
        if self.single { Ok(self.c.download_as::<f32>(p, n)?.iter().map(|x| *x as f64).collect()) } else { self.c.download(p, n) }
    }
    /// The rate at which layer l's inputs are kept, and the state its draws start from.
    fn dropout(&mut self, l: usize, b: usize, training: bool) -> (f64, i64) {
        if !training || self.drops.get(l).is_none_or(|d| *d == 0.0) {
            return (1.0, 0);
        }
        let s = self.seed;
        self.starts[l] = s as i64;
        self.seed = advance(s, self.sizes[l] * b);
        (1.0 - self.drops[l], s as i64)
    }
    /// The outputs for `b` observations, whose numbers are at `obs`, in the last `z`.
    fn forward(&mut self, obs: Ptr, b: usize, training: bool) -> Result<(), String> {
        let (keep, seed) = self.dropout(0, b, training);
        let p = self.sizes[0];
        self.run(0, &[KArg::Ptr(self.h[0].ptr), KArg::Ptr(self.x.ptr), KArg::Ptr(obs), KArg::I(p as i64), KArg::I(b as i64), KArg::I(seed), KArg::F(keep)], (p + 1) * b)?;
        let mut off = 0;
        for l in 0..self.acts.len() {
            let (p, q) = (self.sizes[l], self.sizes[l + 1]);
            self.c.gemm_into(self.single, true, false, q, b, p + 1, self.at(self.w.ptr, off), p + 1, self.h[l].ptr, p + 1, self.z[l + 1].ptr, q)?;
            if l + 1 < self.acts.len() {
                let (keep, seed) = self.dropout(l + 1, b, training);
                self.run(1, &[KArg::Ptr(self.h[l + 1].ptr), KArg::Ptr(self.z[l + 1].ptr), KArg::I(self.acts[l]), KArg::I(q as i64), KArg::I(b as i64), KArg::I(seed), KArg::F(keep)], (q + 1) * b)?;
            }
            off += (p + 1) * q;
        }
        Ok(())
    }
    /// Adds the loss of the outputs to `out`, or gives it (Cox's); its derivatives go to the last `d`.
    fn compare(&self, out: Ptr, obs: Ptr, which: &[u32]) -> Result<f64, String> {
        let (l, b) = (self.acts.len(), which.len());
        let (z, d, q) = (self.z[l].ptr, self.d[l].ptr, self.sizes[l]);
        if self.loss == 4 {
            let (loss, events, g) = cox_of(self.y_, self.w_, self.event_, self.offset_, which, &self.host(z, b)?);
            let g: Vec<f64> = g.iter().map(|g| -g).collect();
            if self.single {
                self.c.send(d, &g.iter().map(|x| *x as f32).collect::<Vec<f32>>())?;
            } else {
                self.c.send(d, &g)?;
            }
            return Ok(if events > 0.0 { loss * events } else { 0.0 });
        }
        let args = [
            KArg::Ptr(out),
            KArg::Ptr(d),
            KArg::Ptr(z),
            KArg::Ptr(self.y.ptr),
            KArg::Ptr(self.wt.ptr),
            KArg::Ptr(self.offset.ptr),
            KArg::Ptr(obs),
            KArg::I(self.loss),
            KArg::I(q as i64),
            KArg::I(b as i64),
            KArg::I(!self.w_.is_empty() as i64),
            KArg::I(!self.offset_.is_empty() as i64),
            KArg::F(self.tau),
        ];
        self.run(3, &args, b)?;
        Ok(0.0)
    }
    /// The gradient of the summed loss, from the errors in the last `d`.
    fn backward(&self, b: usize) -> Result<(), String> {
        let mut off: usize = self.sizes.windows(2).map(|s| (s[0] + 1) * s[1]).sum();
        for l in (0..self.acts.len()).rev() {
            let (p, q) = (self.sizes[l], self.sizes[l + 1]);
            off -= (p + 1) * q;
            let e = self.d[l + 1].ptr;
            self.c.gemm_into(self.single, false, true, p + 1, q, b, self.h[l].ptr, p + 1, e, q, self.at(self.g.ptr, off), p + 1)?;
            if l > 0 {
                let d = self.d[l].ptr;
                self.c.gemm_into(self.single, false, false, p, b, q, self.at(self.w.ptr, off), p + 1, e, q, d, p)?;
                let keep = 1.0 - self.drops[l];
                self.run(2, &[KArg::Ptr(d), KArg::Ptr(self.z[l].ptr), KArg::I(self.acts[l - 1]), KArg::I(p as i64), KArg::I(b as i64), KArg::I(self.starts[l]), KArg::F(keep)], p * b)?;
            }
        }
        Ok(())
    }
    fn weights(&self) -> usize {
        self.sizes.windows(2).map(|s| (s[0] + 1) * s[1]).sum()
    }
}

/// Observations run through the network together when only the loss is wanted.
const CHECK: usize = 8192;

/// Weights with each layer's biases last (`false`), or below the inputs' weights (`true`).
fn turned(w: &[f64], sizes: &[usize], below: bool) -> Vec<f64> {
    let mut out = vec![0.0; w.len()];
    let mut off = 0;
    for s in sizes.windows(2) {
        let (p, q) = (s[0], s[1]);
        for j in 0..q {
            for k in 0..=p {
                let flat = off + if k < p { k + j * p } else { p * q + j };
                let here = off + k + j * (p + 1);
                if below { out[here] = w[flat] } else { out[flat] = w[here] }
            }
        }
        off += (p + 1) * q;
    }
    out
}

impl Trainer for Net<'_> {
    fn epoch(&mut self, order: &[u32], step: &mut i32) -> Result<f64, String> {
        let obs = self.c.upload_as(order)?;
        let out = self.c.zeros(BLOCKS)?;
        let np = self.weights();
        let mut total = 0.0;
        for (i, which) in order.chunks(self.batch).enumerate() {
            let (at, b) = (obs.ptr + (i * self.batch * 4) as Ptr, which.len());
            self.forward(at, b, true)?;
            total += self.compare(out.ptr, at, which)?;
            self.backward(b)?;
            *step += 1;
            let c = |beta: f64| KArg::F(1.0 / (1.0 - beta.powi(*step)));
            let p = |m: &Rc<Mem>| KArg::Ptr(m.ptr);
            self.run(4, &[p(&self.w), p(&self.m), p(&self.v), p(&self.g), p(&self.decay), KArg::I(np as i64), KArg::F(1.0 / b as f64), KArg::F(self.lr), c(0.9), c(0.999)], np)?;
        }
        Ok(total + self.c.download(out.ptr, BLOCKS)?.iter().sum::<f64>())
    }
    fn held_out(&mut self, valid: &[u32]) -> Result<f64, String> {
        let obs = match &self.valid {
            Some(v) => v.clone(),
            None => self.valid.insert(self.c.upload_as(valid)?).clone(),
        };
        let out = self.c.zeros(BLOCKS)?;
        let chunk = self.batch.max(CHECK);
        let mut f = vec![];
        for (i, which) in valid.chunks(chunk).enumerate() {
            let at = obs.ptr + (i * chunk * 4) as Ptr;
            self.forward(at, which.len(), false)?;
            if self.loss == 4 {
                f.extend(self.host(self.z[self.acts.len()].ptr, which.len())?);
            } else {
                self.compare(out.ptr, at, which)?;
            }
        }
        if self.loss == 4 {
            return Ok(cox_of(self.y_, self.w_, self.event_, self.offset_, valid, &f).0);
        }
        Ok(self.c.download(out.ptr, BLOCKS)?.iter().sum::<f64>() / self.some)
    }
    fn keep(&mut self) -> Result<(), String> {
        let np = self.weights();
        self.kept = Some(self.c.copy(self.w.ptr, if self.single { np.div_ceil(2) } else { np })?);
        Ok(())
    }
    fn result(&self) -> Result<Vec<f64>, String> {
        let w = self.kept.as_ref().unwrap_or(&self.w);
        Ok(turned(&self.host(w.ptr, self.weights())?, &self.sizes, false))
    }
}
