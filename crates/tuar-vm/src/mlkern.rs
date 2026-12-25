//! Kernels of the machine learning library (`stdlib/ml.tuar`): mini-batch backpropagation with
//! Adam, and coordinate descent for the elastic net. Trees are in mltrees.rs.
//!
//! They are Rust because the compiler for Tuar code has no loops on vectors wider than two
//! numbers. Hot loops are plain Rust compiled twice, once for AVX2 and FMA (`wide!`, chosen at
//! run time); matrix products are faer's.
use crate::builtins::{nargs, to_f64, to_i64};
use crate::interp::{Ctrl, Interp, R};
use crate::value::*;
use faer::linalg::matmul::{matmul, triangular};
use faer::{Accum, MatMut, MatRef, Par};

pub type Kw<'a> = &'a [(Sym, Value)];

/// `wide!(name = body(args) -> ret)`: `name` runs `body`, which must be `#[inline(always)]`,
/// compiled for AVX2 and FMA where the CPU has them.
macro_rules! wide {
    ($name:ident = $body:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)?) => {
        #[allow(clippy::too_many_arguments)]
        fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn hard($($a: $t),*) $(-> $r)? {
                    $body($($a),*)
                }
                if crate::bayes::density::has_avx2_fma() {
                    // SAFETY: the CPU has AVX2 and FMA (checked at run time).
                    return unsafe { hard($($a),*) };
                }
            }
            $body($($a),*)
        }
    };
}

pub(crate) use wide;

/// The named tuple of arguments a kernel with many of them takes.
pub struct Spec<'v> {
    it: &'v Interp,
    of: &'v (Vec<Sym>, Vec<Value>),
}
pub fn spec<'v>(it: &'v Interp, v: &'v Value) -> Result<Spec<'v>, Ctrl> {
    match v {
        Value::NamedTuple(of) => Ok(Spec { it, of }),
        _ => Err(it.err("machine learning kernel: expected a named tuple")),
    }
}
impl<'v> Spec<'v> {
    pub fn get(&self, name: &str) -> Result<&'v Value, Ctrl> {
        self.of.0.iter().position(|k| &**k == name).map(|i| &self.of.1[i]).ok_or_else(|| self.it.err(format!("machine learning kernel: no `{name}`")))
    }
    fn wrong(&self, name: &str) -> Ctrl {
        self.it.err(format!("machine learning kernel: `{name}` has the wrong type"))
    }
    pub fn floats(&self, name: &str) -> Result<&'v [f64], Ctrl> {
        match self.get(name)? {
            Value::Arr(a) => match &a.data {
                ArrData::F64(d) => Ok(d),
                _ => Err(self.wrong(name)),
            },
            _ => Err(self.wrong(name)),
        }
    }
    pub fn ints(&self, name: &str) -> Result<&'v [i64], Ctrl> {
        match self.get(name)? {
            Value::Arr(a) => match &a.data {
                ArrData::I64(d) => Ok(d),
                _ => Err(self.wrong(name)),
            },
            _ => Err(self.wrong(name)),
        }
    }
    pub fn num(&self, name: &str) -> Result<f64, Ctrl> {
        self.get(name)?.as_f64().ok_or_else(|| self.wrong(name))
    }
    pub fn int(&self, name: &str) -> Result<i64, Ctrl> {
        match self.get(name)? {
            Value::Int(i) => Ok(*i),
            Value::Bool(b) => Ok(*b as i64),
            _ => Err(self.wrong(name)),
        }
    }
    pub fn check(&self, ok: bool) -> Result<(), Ctrl> {
        if ok { Ok(()) } else { Err(self.it.err("machine learning kernel: arguments of inconsistent sizes")) }
    }
}

pub fn floats<'v>(it: &mut Interp, v: &'v Value) -> Result<&'v [f64], Ctrl> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Ok(d),
            _ => Err(it.err("machine learning kernel: expected Float64 numbers")),
        },
        _ => Err(it.err("machine learning kernel: expected an array")),
    }
}
pub fn ints<'v>(it: &mut Interp, v: &'v Value) -> Result<&'v [i64], Ctrl> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::I64(d) => Ok(d),
            _ => Err(it.err("machine learning kernel: expected integers")),
        },
        _ => Err(it.err("machine learning kernel: expected an array")),
    }
}
fn check(it: &mut Interp, ok: bool) -> Result<(), Ctrl> {
    if ok { Ok(()) } else { Err(it.err("machine learning kernel: arguments of inconsistent sizes")) }
}
pub fn vf(v: Vec<f64>) -> Value {
    Value::arr(Array::vec_f64(v))
}
pub fn vi(v: Vec<i64>) -> Value {
    Value::arr(Array::vec_i64(v))
}

// ---------------------------------------------------------------------------------- numerics

/// exp, to about 1 ulp, in a form that compiles to vector code.
#[inline(always)]
pub fn vexp(x: f64) -> f64 {
    const MAGIC: f64 = 6755399441055744.0; // 1.5 * 2^52: adding it leaves round(x) in the low bits
    let x = x.clamp(-708.0, 709.0);
    let t = x * std::f64::consts::LOG2_E + MAGIC;
    let k = t - MAGIC;
    let r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    let mut p = 1.0 / 6227020800.0;
    for c in [
        1.0 / 479001600.0,
        1.0 / 39916800.0,
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    p * f64::from_bits((t.to_bits() << 52).wrapping_add(1023 << 52))
}
#[inline(always)]
pub fn vlogistic(x: f64) -> f64 {
    1.0 / (1.0 + vexp(-x))
}
#[inline(always)]
fn axpy_body(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}
wide!(axpy = axpy_body(y: &mut [f64], a: f64, x: &[f64]));

fn mat(d: &[f64], m: usize, n: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(&d[..m * n], m, n)
}
fn mat_mut(d: &mut [f64], m: usize, n: usize) -> MatMut<'_, f64> {
    MatMut::from_column_major_slice_mut(&mut d[..m * n], m, n)
}

// ---------------------------------------------------------------------------------- networks

/// Float32 or Float64: networks train in either.
trait Real: faer::traits::ComplexField + Copy + Send + Sync + PartialOrd + 'static
    + std::ops::Add<Output = Self> + std::ops::Sub<Output = Self> + std::ops::Mul<Output = Self> + std::ops::Div<Output = Self> + std::ops::AddAssign + std::ops::MulAssign {
    fn of(x: f64) -> Self;
    fn f(self) -> f64;
    fn vexp(self) -> Self;
    fn root(self) -> Self;
    fn act(h: &mut [Self], z: &[Self], act: i64);
    fn dact(d: &mut [Self], z: &[Self], h: &[Self], act: i64);
    fn adam(w: &mut [Self], m: &mut [Self], v: &mut [Self], g: &[Self], decay: &[Self], c: [Self; 4]);
}
/// exp for Float32, to about 1 ulp, in a form that compiles to vector code.
#[inline(always)]
fn vexpf(x: f32) -> f32 {
    const MAGIC: f32 = 12582912.0;
    let x = x.clamp(-87.0, 88.0);
    let t = x * std::f32::consts::LOG2_E + MAGIC;
    let k = t - MAGIC;
    let r = (x - k * 0.693359375) + k * 2.12194440e-4;
    let mut p = 1.0 / 5040.0;
    for c in [1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0] {
        p = p * r + c;
    }
    p * f32::from_bits((t.to_bits() << 23).wrapping_add(127 << 23))
}

/// The activation with code `act` (see `_ACT_NAMES` in mlnets.tuar) of z, and its derivative.
pub fn activation(z: f64, act: f64) -> f64 {
    let mut h = [0.0];
    act_body(&mut h, &[z], act as i64);
    h[0]
}
pub fn dactivation(z: f64, act: f64) -> f64 {
    let mut d = [1.0];
    dact_body(&mut d, &[z], &[activation(z, act)], act as i64);
    d[0]
}
/// Outputs `h` of the activation with code `act` (see `_ACT_NAMES` in mlnets.tuar) for inputs `z`.
#[inline(always)]
fn act_body<T: Real>(h: &mut [T], z: &[T], act: i64) {
    let (zero, one, two) = (T::of(0.0), T::of(1.0), T::of(2.0));
    let it = h.iter_mut().zip(z);
    match act {
        0 => h.copy_from_slice(z),
        1 => it.for_each(|(h, z)| *h = one - two / ((two * *z).vexp() + one)),
        2 => it.for_each(|(h, z)| *h = if *z > zero { *z } else { zero }),
        3 => it.for_each(|(h, z)| *h = one / (one + (zero - *z).vexp())),
        4 => it.for_each(|(h, z)| *h = T::of(crate::specfun::log1pexp(z.f()))),
        5 => it.for_each(|(h, z)| *h = T::of(z.f() * 0.5 * libm::erfc(-std::f64::consts::FRAC_1_SQRT_2 * z.f()))),
        _ => it.for_each(|(h, z)| *h = *z / (one + (zero - *z).vexp())),
    }
}
/// Errors `d` times the derivative of the activation.
#[inline(always)]
fn dact_body<T: Real>(d: &mut [T], z: &[T], h: &[T], act: i64) {
    let (zero, one) = (T::of(0.0), T::of(1.0));
    let it = d.iter_mut().zip(z).zip(h);
    match act {
        0 => {}
        1 => it.for_each(|((d, _), h)| *d *= one - *h * *h),
        2 => it.for_each(|((d, z), _)| *d = if *z > zero { *d } else { zero }),
        3 => it.for_each(|((d, _), h)| *d *= *h * (one - *h)),
        4 => it.for_each(|((d, z), _)| *d *= one / (one + (zero - *z).vexp())),
        5 => it.for_each(|((d, z), _)| {
            let z = z.f();
            *d *= T::of(0.5 * libm::erfc(-std::f64::consts::FRAC_1_SQRT_2 * z) + z * 0.3989422804014327 * vexp(-0.5 * z * z))
        }),
        _ => it.for_each(|((d, z), h)| {
            let s = one / (one + (zero - *z).vexp());
            *d *= s + *h * (one - s)
        }),
    }
}
/// c: the scale of the gradient, the learning rate, and Adam's two bias corrections. The averages of a
/// weight whose gradient stays 0 (a dead unit's) would shrink into the denormal numbers, on which
/// arithmetic is many times slower: numbers with no effect on a step count as 0 before that.
#[inline(always)]
fn adam_body<T: Real>(w: &mut [T], m: &mut [T], v: &mut [T], g: &[T], decay: &[T], c: [T; 4]) {
    let [scale, lr, c1, c2] = c;
    let (least, tiny) = (T::of(1.0e-16), T::of(1.0e-35));
    let some = |x: T, least: T| if x < least && x > T::of(0.0) - least { T::of(0.0) } else { x };
    let (b1, a1, b2, a2, eps) = (T::of(0.9), T::of(0.1), T::of(0.999), T::of(0.001), T::of(1.0e-8));
    for ((((w, m), v), g), d) in w.iter_mut().zip(m).zip(v).zip(g).zip(decay) {
        let u = some(*g * scale, least);
        *m = some(b1 * *m + a1 * u, tiny);
        *v = some(b2 * *v + a2 * u * u, tiny);
        *w = *w - lr * ((*m * c1) / ((*v * c2).root() + eps) + *d * *w);
    }
}
macro_rules! real {
    ($t:ty, $exp:ident, $act:ident, $dact:ident, $adam:ident) => {
        wide!($act = act_body(h: &mut [$t], z: &[$t], act: i64));
        wide!($dact = dact_body(d: &mut [$t], z: &[$t], h: &[$t], act: i64));
        wide!($adam = adam_body(w: &mut [$t], m: &mut [$t], v: &mut [$t], g: &[$t], decay: &[$t], c: [$t; 4]));
        impl Real for $t {
            #[inline(always)]
            fn of(x: f64) -> $t {
                x as $t
            }
            #[inline(always)]
            fn f(self) -> f64 {
                self as f64
            }
            #[inline(always)]
            fn vexp(self) -> $t {
                $exp(self)
            }
            #[inline(always)]
            fn root(self) -> $t {
                self.sqrt()
            }
            fn act(h: &mut [$t], z: &[$t], act: i64) {
                $act(h, z, act)
            }
            fn dact(d: &mut [$t], z: &[$t], h: &[$t], act: i64) {
                $dact(d, z, h, act)
            }
            fn adam(w: &mut [$t], m: &mut [$t], v: &mut [$t], g: &[$t], decay: &[$t], c: [$t; 4]) {
                $adam(w, m, v, g, decay, c)
            }
        }
    };
}
real!(f64, vexp, act64, dact64, adam64);
real!(f32, vexpf, act32, dact32, adam32);
fn tmat<T: Real>(d: &[T], m: usize, n: usize) -> MatRef<'_, T> {
    MatRef::from_column_major_slice(&d[..m * n], m, n)
}
fn tmat_mut<T: Real>(d: &mut [T], m: usize, n: usize) -> MatMut<'_, T> {
    MatMut::from_column_major_slice_mut(&mut d[..m * n], m, n)
}

/// What a network's outputs are compared with. Weights have mean 1.
struct Truth<'v, T> {
    /// inputs and outputs, observations in columns (Cox: y holds the times)
    x: Vec<T>,
    y: Vec<T>,
    loss: i64,
    tau: f64,
    w: &'v [f64],
    offset: &'v [f64],
    event: &'v [f64],
    times: &'v [f64],
}
/// Cox's partial likelihood with the observations `obs` as the risk set, their scores being `f` + offset:
/// minus its log per event, the number (or weight) of events, and its derivatives by f.
pub(crate) fn cox_of(times: &[f64], w: &[f64], event: &[f64], offset: &[f64], obs: &[u32], f: &[f64]) -> (f64, f64, Vec<f64>) {
    let b = obs.len();
    let at = |v: &[f64], or: f64| obs.iter().map(|i| v.get(*i as usize).copied().unwrap_or(or)).collect::<Vec<f64>>();
    let (y, w, event, offset) = (at(times, 0.0), at(w, 1.0), at(event, 0.0), at(offset, 0.0));
    let f: Vec<f64> = f.iter().zip(&offset).map(|(f, o)| f + o).collect();
    let events: f64 = w.iter().zip(&event).map(|(w, e)| w * e).sum();
    let (mut g, mut h) = (vec![0.0; b], vec![0.0; b]);
    let rows = by_time(&y);
    let loss = crate::mltrees::cox(&crate::mltrees::Cases { y: &y, w: &w, event: &event, rows }, &f, Some((&mut g, &mut h)));
    (loss, events, g)
}
/// A network's shape and the space for one mini-batch: per layer, units × observations.
struct Net<'v, T> {
    sizes: Vec<usize>,
    acts: &'v [i64],
    drops: &'v [f64],
    h: Vec<Vec<T>>,
    z: Vec<Vec<T>>,
    d: Vec<Vec<T>>,
    seed: i64,
    /// per layer with dropout: 0 for an input dropped, or else what its value is multiplied by
    masks: Vec<Vec<T>>,
}
impl<'v, T: Real> Net<'v, T> {
    fn new(s: &Spec<'v>, batch: usize) -> Result<(Net<'v, T>, Truth<'v, T>), Ctrl> {
        let (size, acts, drops) = (s.ints("sizes")?, s.ints("acts")?, s.floats("drops")?);
        s.check(size.len() == acts.len() + 1 && drops.len() == acts.len() && !acts.is_empty() && size.iter().all(|s| *s > 0))?;
        let sizes: Vec<usize> = size.iter().map(|s| *s as usize).collect();
        let space = || sizes.iter().map(|s| vec![T::of(0.0); s * batch]).collect::<Vec<_>>();
        let (x, y) = (s.floats("X")?, s.floats("Y")?);
        let (p, q) = (sizes[0], sizes[acts.len()]);
        let n = x.len() / p;
        let t = Truth {
            x: x.iter().map(|x| T::of(*x)).collect(),
            y: y.iter().map(|x| T::of(*x)).collect(),
            loss: s.int("loss")?,
            tau: s.num("tau")?,
            w: s.floats("w")?,
            offset: s.floats("offset")?,
            event: s.floats("event")?,
            times: y,
        };
        let fits = |v: &[f64]| v.is_empty() || v.len() == n;
        s.check(x.len() == n * p && y.len() == n * q && fits(t.w) && fits(t.offset) && (t.loss != 4 || t.event.len() == n) && (t.loss < 2 || q == 1))?;
        Ok((Net { h: space(), z: space(), d: space(), acts, drops, seed: 1, masks: vec![vec![]; sizes.len()], sizes }, t))
    }
    fn weights(&self) -> usize {
        self.sizes.windows(2).map(|s| (s[0] + 1) * s[1]).sum()
    }
    /// The outputs for the observations `obs` (columns of x, from 0), in the last `h`.
    fn forward(&mut self, w: &[T], t: &Truth<T>, obs: &[u32], training: bool) {
        let (b, layers, s) = (obs.len(), self.acts.len(), &self.sizes);
        for (h, i) in self.h[0].chunks_exact_mut(s[0]).zip(obs) {
            let i = *i as usize * s[0];
            h.copy_from_slice(&t.x[i..i + s[0]]);
        }
        let mut off = 0;
        for l in 0..layers {
            let (p, q) = (s[l], s[l + 1]);
            if training && self.drops[l] > 0.0 {
                let keep = 1.0 - self.drops[l];
                let (below, scale) = (keep * 2147483647.0, T::of(1.0 / keep));
                self.masks[l].resize(p * b, scale);
                for (h, m) in self.h[l][..p * b].iter_mut().zip(&mut self.masks[l]) {
                    self.seed = (self.seed * 48271) % 2147483647;
                    *m = if (self.seed as f64) < below { scale } else { T::of(0.0) };
                    *h *= *m;
                }
            }
            let z = &mut self.z[l + 1][..q * b];
            matmul(tmat_mut(z, q, b), Accum::Replace, tmat(&w[off..], p, q).transpose(), tmat(&self.h[l], p, b), T::of(1.0), Par::Seq);
            let bias = &w[off + p * q..off + p * q + q];
            for z in z.chunks_exact_mut(q) {
                for (z, b) in z.iter_mut().zip(bias) {
                    *z += *b;
                }
            }
            T::act(&mut self.h[l + 1][..q * b], z, self.acts[l]);
            off += (p + 1) * q;
        }
    }
    /// The summed loss of the outputs for `obs`, and in the last `d` its derivatives.
    fn compare(&mut self, t: &Truth<T>, obs: &[u32]) -> f64 {
        let layers = self.acts.len();
        let q = self.sizes[layers];
        let mut total = 0.0;
        let (one, zero) = (T::of(1.0), T::of(0.0));
        if t.loss == 4 {
            // Cox's partial likelihood, with the batch as the risk set
            let f: Vec<f64> = self.h[layers][..obs.len()].iter().map(|f| f.f()).collect();
            let (loss, events, g) = cox_of(t.times, t.w, t.event, t.offset, obs, &f);
            self.d[layers].iter_mut().zip(&g).for_each(|(d, g)| *d = T::of(-g));
            return if events > 0.0 { loss * events } else { 0.0 };
        }
        for ((d, f), i) in self.d[layers].chunks_exact_mut(q).zip(self.h[layers].chunks_exact(q)).zip(obs) {
            let i = *i as usize;
            let y = &t.y[i * q..(i + 1) * q];
            let mut loss = 0.0;
            match t.loss {
                0 => {
                    for ((d, f), y) in d.iter_mut().zip(f).zip(y) {
                        *d = *f - *y;
                        loss += 0.5 * (*d * *d).f();
                    }
                }
                1 => {
                    let m = f.iter().fold(T::of(f64::NEG_INFINITY), |m, v| if *v > m { *v } else { m });
                    let e = f.iter().fold(zero, |s, v| s + (*v - m).vexp());
                    let l = T::of(crate::jmath::log(e.f()));
                    for ((d, f), y) in d.iter_mut().zip(f).zip(y) {
                        loss = loss - (*y * (*f - m - l)).f();
                        *d = (*f - m).vexp() / e - *y;
                    }
                }
                2 => {
                    let e = f[0].f() + t.offset.get(i).copied().unwrap_or(0.0);
                    let m = vexp(e);
                    loss = m - y[0].f() * e;
                    d[0] = T::of(m) - y[0];
                }
                _ => {
                    let below = if y[0] < f[0] { one } else { zero };
                    d[0] = below - T::of(t.tau);
                    loss = ((f[0] - y[0]) * d[0]).f();
                }
            }
            if let Some(w) = t.w.get(i) {
                loss *= w;
                d.iter_mut().for_each(|d| *d *= T::of(*w));
            }
            total += loss;
        }
        total
    }
    /// The summed loss over the observations `obs` and, in `g`, its gradient. Layer l's weights are
    /// inputs × units, then its biases.
    fn gradient(&mut self, g: &mut [T], w: &[T], t: &Truth<T>, obs: &[u32]) -> f64 {
        self.forward(w, t, obs, true);
        let total = self.compare(t, obs);
        let (b, layers, s) = (obs.len(), self.acts.len(), &self.sizes);
        let mut off = w.len();
        for l in (0..layers).rev() {
            let (p, q) = (s[l], s[l + 1]);
            off -= (p + 1) * q;
            let (before, after) = self.d.split_at_mut(l + 1);
            let e = &mut after[0][..q * b];
            T::dact(e, &self.z[l + 1][..q * b], &self.h[l + 1][..q * b], self.acts[l]);
            let (gw, gb) = g[off..off + (p + 1) * q].split_at_mut(p * q);
            matmul(tmat_mut(gw, p, q), Accum::Replace, tmat(&self.h[l], p, b), tmat(e, q, b).transpose(), T::of(1.0), Par::Seq);
            gb.fill(T::of(0.0));
            for e in e.chunks_exact(q) {
                for (g, e) in gb.iter_mut().zip(e) {
                    *g += *e;
                }
            }
            if l > 0 {
                let d = &mut before[l][..p * b];
                matmul(tmat_mut(d, p, b), Accum::Replace, tmat(&w[off..], p, q), tmat(e, q, b), T::of(1.0), Par::Seq);
                // through dropout; h loses its scale, as the activation's derivative needs its own output
                if self.drops[l] > 0.0 {
                    let keep = T::of(1.0 - self.drops[l]);
                    for ((d, h), m) in d.iter_mut().zip(&mut self.h[l]).zip(&self.masks[l]) {
                        *d *= *m;
                        *h *= keep;
                    }
                }
            }
        }
        total
    }
}

/// `_nn_grad(w, order, data)`: (gradient, summed loss) over the observations `order`, the columns of
/// `data.X` (inputs) and `data.Y` (outputs). `data` is as for `_nn_fit`.
pub fn b_nn_grad(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_nn_grad", a, 3, 3)?;
    let (w, order) = (floats(it, &a[0])?, ints(it, &a[1])?);
    let s = spec(it, &a[2])?;
    let (mut net, t) = Net::<f64>::new(&s, order.len())?;
    let n = t.x.len() / net.sizes[0];
    s.check(w.len() == net.weights() && order.iter().all(|i| *i >= 1 && *i as usize <= n))?;
    let mut g = vec![0.0; w.len()];
    let obs: Vec<u32> = order.iter().map(|i| *i as u32 - 1).collect();
    let loss = net.gradient(&mut g, w, &t, &obs);
    Ok(Value::tuple(vec![vf(g), Value::Float(loss)]))
}

/// `_nn_fit(w, data)`: weights trained from `w` by Adam (Kingma & Ba 2015) on mini-batches, with
/// decoupled weight decay (AdamW), which leaves the biases (decay 0) alone. `data` has the inputs X
/// and outputs Y (observations in columns), the network's `sizes`, `acts` and `drops`, `loss` (0
/// half squared error, 1 cross-entropy of the softmax, 2 Poisson with log link, 3 the pinball loss
/// of quantile `tau`, 4 Cox's partial likelihood), weights `w`, `offset`, `event`, `held` (1: kept
/// for early stopping), `epochs`, `batch`, `rate`, `decay`, `patience`, `single` (Float32) and
/// `seed`; `gpu` trains it there (gpu/nn.rs). Returns (weights, training loss and loss of the rows held out after each epoch, epoch
/// kept).
pub fn b_nn_fit(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_nn_fit", a, 2, 2)?;
    let w = floats(it, &a[0])?;
    let s = spec(it, &a[1])?;
    if s.int("single")? != 0 { nn_fit::<f32>(w, &s) } else { nn_fit::<f64>(w, &s) }
}
/// A network being trained, on the CPU or the GPU.
pub(crate) trait Trainer {
    /// One pass over the observations in this order, `step` counting the mini-batches: the summed loss.
    fn epoch(&mut self, order: &[u32], step: &mut i32) -> Result<f64, String>;
    /// The mean loss of the observations held out (always the same ones).
    fn held_out(&mut self, valid: &[u32]) -> Result<f64, String>;
    /// The weights are the best so far.
    fn keep(&mut self) -> Result<(), String>;
    /// The weights kept last, or else the present ones.
    fn result(&self) -> Result<Vec<f64>, String>;
}
struct OnCpu<'v, T> {
    net: Net<'v, T>,
    t: Truth<'v, T>,
    w: Vec<T>,
    m: Vec<T>,
    v: Vec<T>,
    g: Vec<T>,
    decay: Vec<T>,
    kept: Vec<T>,
    batch: usize,
    lr: f64,
    some: f64,
}
/// Observations run through the network together when only the loss is wanted.
const CHECK: usize = 256;
impl<T: Real> Trainer for OnCpu<'_, T> {
    fn epoch(&mut self, order: &[u32], step: &mut i32) -> Result<f64, String> {
        let mut total = 0.0;
        for obs in order.chunks(self.batch) {
            total += self.net.gradient(&mut self.g, &self.w, &self.t, obs);
            *step += 1;
            let c = |beta: f64| T::of(1.0 / (1.0 - beta.powi(*step)));
            T::adam(&mut self.w, &mut self.m, &mut self.v, &self.g, &self.decay, [T::of(1.0 / obs.len() as f64), T::of(self.lr), c(0.9), c(0.999)]);
        }
        Ok(total)
    }
    fn held_out(&mut self, valid: &[u32]) -> Result<f64, String> {
        let (net, t, w) = (&mut self.net, &self.t, &self.w);
        if t.loss == 4 {
            let mut f = Vec::with_capacity(valid.len());
            for obs in valid.chunks(CHECK) {
                net.forward(w, t, obs, false);
                f.extend(net.h[net.acts.len()][..obs.len()].iter().map(|h| h.f()));
            }
            return Ok(cox_of(t.times, t.w, t.event, t.offset, valid, &f).0);
        }
        let mut total = 0.0;
        for obs in valid.chunks(CHECK) {
            net.forward(w, t, obs, false);
            total += net.compare(t, obs);
        }
        Ok(total / self.some)
    }
    fn keep(&mut self) -> Result<(), String> {
        self.kept.clone_from(&self.w);
        Ok(())
    }
    fn result(&self) -> Result<Vec<f64>, String> {
        Ok(if self.kept.is_empty() { &self.w } else { &self.kept }.iter().map(|w| w.f()).collect())
    }
}
fn nn_fit<T: Real>(w: &[f64], s: &Spec) -> R {
    let held = s.ints("held")?;
    let which = |k: i64| (0..held.len() as u32).filter(|i| held[*i as usize] == k).collect::<Vec<u32>>();
    let (mut order, valid) = (which(0), which(1));
    let batch = (s.int("batch")?.max(1) as usize).min(order.len().max(1));
    let (mut net, t) = Net::<T>::new(s, if s.int("gpu")? != 0 { 1 } else { batch.max(CHECK) })?;
    let decay = s.floats("decay")?;
    let np = net.weights();
    s.check(!order.is_empty() && w.len() == np && decay.len() == np && held.len() == t.x.len() / net.sizes[0])?;
    let (epochs, patience, lr, seed) = (s.int("epochs")?.max(0) as usize, s.int("patience")?.max(1) as usize, s.num("rate")?, s.int("seed")?);
    let mut rng = crate::par::Rng::new(seed, 1);
    net.seed = seed.clamp(1, 2147483646);
    // what a mean loss is a mean over: observations, or events for Cox's
    let size = |rows: &[u32]| rows.iter().map(|i| t.w.get(*i as usize).copied().unwrap_or(1.0) * if t.loss == 4 { t.event[*i as usize] } else { 1.0 }).sum::<f64>();
    let (all, some) = (size(&order), size(&valid));
    let up = |e: String| s.it.err(e);
    // (no network here: the CPU stands in for a GPU)
    let there = if s.int("gpu")? != 0 { crate::gpu::nn::Net::new(s, w, net.sizes.clone(), batch, some).map_err(up)? } else { None };
    let mut by: Box<dyn Trainer> = match there {
        Some(n) => Box::new(n),
        None => {
            if s.int("gpu")? != 0 {
                net = Net::<T>::new(s, batch.max(CHECK))?.0;
                net.seed = seed.clamp(1, 2147483646);
            }
            let single = |v: &[f64]| v.iter().map(|x| T::of(*x)).collect::<Vec<T>>();
            let zeros = || vec![T::of(0.0); np];
            Box::new(OnCpu { net, t, w: single(w), m: zeros(), v: zeros(), g: zeros(), decay: single(decay), kept: vec![], batch, lr, some })
        }
    };
    let (mut tl, mut vl) = (Vec::with_capacity(epochs), Vec::new());
    let mut best = (f64::INFINITY, epochs);
    let mut step = 0;
    for e in 1..=epochs {
        for i in (1..order.len()).rev() {
            order.swap(i, rng.below(i + 1));
        }
        let total = by.epoch(&order, &mut step).map_err(up)?;
        tl.push(total / all);
        if !total.is_finite() {
            best.1 = e;
            break;
        }
        if !valid.is_empty() {
            let l = by.held_out(&valid).map_err(up)?;
            vl.push(l);
            if l < best.0 {
                best = (l, e);
                by.keep().map_err(up)?;
            } else if e - best.1.min(e) >= patience {
                break;
            }
        }
    }
    Ok(Value::tuple(vec![vf(by.result().map_err(up)?), vf(tl), vf(vl), Value::Int(best.1 as i64)]))
}

/// `_cox(time, event, w, f)`: minus the log partial likelihood (Breslow's for ties) per event at the
/// scores f, its negative gradient and its diagonal Hessian.
pub fn b_cox(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_cox", a, 4, 4)?;
    let (y, event, w, f) = (floats(it, &a[0])?, floats(it, &a[1])?, floats(it, &a[2])?, floats(it, &a[3])?);
    let n = y.len();
    check(it, [event.len(), w.len(), f.len()] == [n; 3])?;
    let (mut g, mut h) = (vec![0.0; n], vec![0.0; n]);
    let loss = crate::mltrees::cox(&crate::mltrees::Cases { y, w, event, rows: by_time(y) }, f, Some((&mut g, &mut h)));
    Ok(Value::tuple(vec![Value::Float(loss), vf(g), vf(h)]))
}
fn by_time(y: &[f64]) -> Vec<u32> {
    let mut rows: Vec<u32> = (0..y.len() as u32).collect();
    rows.sort_by(|i, j| y[*i as usize].total_cmp(&y[*j as usize]));
    rows
}
/// `_weighted_quantile(y, w, τ)`
pub fn b_weighted_quantile(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_weighted_quantile", a, 3, 3)?;
    let (y, w, t) = (floats(it, &a[0])?, floats(it, &a[1])?, to_f64(it, &a[2])?);
    check(it, y.len() == w.len())?;
    let mut v: Vec<(f64, f64)> = y.iter().copied().zip(w.iter().copied()).collect();
    Ok(Value::Float(crate::mltrees::weighted_quantile(&mut v, t)))
}

// ------------------------------------------------------------------------- nearest neighbours

/// Squared distances of the point q from `d.len()` points, stored feature by feature.
#[inline(always)]
fn distances_body(d: &mut [f64], a: &[f64], stride: usize, q: &[f64]) {
    d.fill(0.0);
    for (j, q) in q.iter().enumerate() {
        for (d, a) in d.iter_mut().zip(&a[j * stride..]) {
            let u = a - q;
            *d += u * u;
        }
    }
}
wide!(distances = distances_body(d: &mut [f64], a: &[f64], stride: usize, q: &[f64]));

/// `_knn_search(A, Q, k)`: the k rows of A (rows × features) nearest to each row of Q, nearest first:
/// (row numbers, distances), k per row of Q.
pub fn b_knn_search(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_knn_search", a, 3, 3)?;
    let (x, qs, k) = (floats(it, &a[0])?, floats(it, &a[1])?, to_i64(it, &a[2])?.max(1) as usize);
    let shape = |v: &Value| if let Value::Arr(v) = v { v.dims.clone() } else { vec![] };
    let (da, dq) = (shape(&a[0]), shape(&a[1]));
    check(it, da.len() == 2 && dq.len() == 2 && da[1] == dq[1] && k <= da[0])?;
    let (n, p, m) = (da[0], da[1], dq[0]);
    const B: usize = 512;
    const SOME: usize = 16;
    let parts = crate::par::map(m.div_ceil(SOME), |c| {
        let mut out = Vec::with_capacity(SOME * k);
        let mut d = [0.0; B];
        for i in c * SOME..((c + 1) * SOME).min(m) {
            let q: Vec<f64> = (0..p).map(|j| qs[j * m + i]).collect();
            let mut best = vec![(f64::INFINITY, 0i64); k];
            for from in (0..n).step_by(B) {
                let some = B.min(n - from);
                distances(&mut d[..some], &x[from..], n, &q);
                for (r, d) in d[..some].iter().enumerate() {
                    if *d < best[k - 1].0 {
                        let mut t = k - 1;
                        while t > 0 && best[t - 1].0 > *d {
                            best[t] = best[t - 1];
                            t -= 1;
                        }
                        best[t] = (*d, (from + r) as i64 + 1);
                    }
                }
            }
            out.extend(best);
        }
        out
    });
    let (d, idx): (Vec<f64>, Vec<i64>) = parts.concat().into_iter().map(|(d, i)| (d.sqrt(), i)).unzip();
    Ok(Value::tuple(vec![vi(idx), vf(d)]))
}

// ------------------------------------------------------------------------------- elastic net

/// Coordinate descent for ½ b'A b - b'c + λ (α|b|₁ + (1 - α)|b|²/2), given g = c - A b, which is kept
/// up to date. After each full pass, only the nonzero coefficients are cycled until they settle.
#[inline(always)]
fn gram_cd_body(b: &mut [f64], g: &mut [f64], a: &[f64], lam: f64, alpha: f64, tol: f64) {
    let p = b.len();
    let mut full = true;
    for _ in 0..1000000 {
        let mut most: f64 = 0.0;
        for j in 0..p {
            let col = &a[j * p..(j + 1) * p];
            let v = col[j];
            if (full || b[j] != 0.0) && v > 0.0 {
                let s = g[j] + v * b[j];
                // (+ 0.0: never -0.0)
                let u = (s.abs() - lam * alpha).max(0.0).copysign(s) / (v + lam * (1.0 - alpha)) + 0.0;
                let d = u - b[j];
                if d != 0.0 {
                    b[j] = u;
                    axpy_body(g, -d, col);
                    most = most.max(v * d * d);
                }
            }
        }
        if most < tol {
            if full {
                return;
            }
            full = true;
        } else {
            full = false;
        }
    }
}
wide!(gram_cd = gram_cd_body(b: &mut [f64], g: &mut [f64], a: &[f64], lam: f64, alpha: f64, tol: f64));

/// C = V'V for the n × s matrix V.
fn cross(v: &[f64], n: usize, s: usize) -> Vec<f64> {
    let mut c = vec![0.0; s * s];
    let m = mat(v, n, s);
    use triangular::BlockStructure::{Rectangular, TriangularLower};
    triangular::matmul(mat_mut(&mut c, s, s), TriangularLower, Accum::Replace, m.transpose(), Rectangular, m, Rectangular, 1.0, Par::Seq);
    for j in 0..s {
        for i in 0..j {
            c[i + j * s] = c[j + i * s];
        }
    }
    c
}
/// X' u for each of the q columns of u
fn tmul(x: &[f64], u: &[f64], n: usize, p: usize, q: usize) -> Vec<f64> {
    let mut c = vec![0.0; p * q];
    matmul(mat_mut(&mut c, p, q), Accum::Replace, mat(x, n, p).transpose(), mat(u, n, q), 1.0, Par::Seq);
    c
}

/// `_enet_gauss(X, y, λs, α, tol)`: the coefficients (columns × λs) of the regression of y on X, both
/// with means 0, along decreasing λs. Changes below √tol of a standard deviation of y count as
/// converged. Once the fit is almost perfect, later λs keep its coefficients.
pub fn b_enet_gauss(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_enet_gauss", a, 5, 5)?;
    let (x, y, lambdas) = (floats(it, &a[0])?, floats(it, &a[1])?, floats(it, &a[2])?);
    let (alpha, tol) = (to_f64(it, &a[3])?, to_f64(it, &a[4])?);
    let n = y.len();
    check(it, n > 0 && x.len() % n == 0)?;
    let p = x.len() / n;
    let mut gram = cross(x, n, p);
    let mut c = tmul(x, y, n, p, 1);
    gram.iter_mut().chain(&mut c).for_each(|v| *v /= n as f64);
    let null = y.iter().map(|v| v * v).sum::<f64>() / n as f64;
    let (mut b, mut g) = (vec![0.0; p], c.clone());
    let mut out = Vec::with_capacity(p * lambdas.len());
    let mut done = null == 0.0;
    for lam in lambdas {
        if !done {
            gram_cd(&mut b, &mut g, &gram, *lam, alpha, tol * null);
            // the mean squared residual: null - b'(c + g), as g = c - A b
            let rss = null - b.iter().zip(&c).zip(&g).map(|((b, c), g)| b * (c + g)).sum::<f64>();
            done = *lam > 0.0 && rss < 1e-3 * null;
        }
        out.extend_from_slice(&b);
    }
    Ok(Value::arr(Array { dims: vec![p, lambdas.len()], data: ArrData::F64(out) }))
}

/// The loss of a penalised regression other than least squares.
#[derive(Clone, Copy, PartialEq)]
enum Family {
    Logistic,
    Multinomial,
    Poisson,
    Cox,
}
/// The weights and working residuals of the quadratic approximation of the loss in output `k` at the
/// linear predictors e (n × q). `share`: the observations' weights, which sum to 1.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn working_body(w: &mut [f64], r: &mut [f64], root: &mut [f64], e: &[f64], y: &[f64], share: &[f64], fam: Family, q: usize, k: usize) {
    let n = y.len();
    if fam == Family::Poisson {
        for ((((w, r), e), y), s) in w.iter_mut().zip(r).zip(e).zip(y).zip(share) {
            let m = vexp(*e).max(1e-12);
            *r = (y - m) / m;
            *w = m * s;
        }
    } else {
        if q == 1 {
            for (r, e) in r.iter_mut().zip(e) {
                *r = vlogistic(*e);
            }
        } else {
            for i in 0..n {
                let m = (0..q).fold(f64::NEG_INFINITY, |m, l| m.max(e[l * n + i]));
                let s: f64 = (0..q).map(|l| vexp(e[l * n + i] - m)).sum();
                r[i] = vexp(e[k * n + i] - m) / s;
            }
        }
        let class = if q == 1 { 2.0 } else { k as f64 + 1.0 };
        for (((w, r), y), s) in w.iter_mut().zip(r).zip(y).zip(share) {
            let v = (*r * (1.0 - *r)).max(1e-5);
            *r = (if *y == class { 1.0 } else { 0.0 } - *r) / v;
            *w = v * s;
        }
    }
    for (root, w) in root.iter_mut().zip(w) {
        *root = w.sqrt();
    }
}
wide!(working_glm = working_body(w: &mut [f64], r: &mut [f64], root: &mut [f64], e: &[f64], y: &[f64], share: &[f64], fam: Family, q: usize, k: usize));

#[inline(always)]
fn times_body(out: &mut [f64], x: &[f64], y: &[f64]) {
    for ((o, x), y) in out.iter_mut().zip(x).zip(y) {
        *o = x * y;
    }
}
wide!(times = times_body(out: &mut [f64], x: &[f64], y: &[f64]));

/// Mean log loss of the linear predictors e (n × q) for the classes y
fn log_loss(e: &[f64], y: &[f64], share: &[f64], q: usize) -> f64 {
    let n = y.len();
    let mut t = 0.0;
    for i in 0..n {
        t += share[i] * if q == 1 {
            crate::specfun::log1pexp(if y[i] == 2.0 { -e[i] } else { e[i] })
        } else {
            let m = (0..q).fold(f64::NEG_INFINITY, |m, l| m.max(e[l * n + i]));
            let s: f64 = (0..q).map(|l| vexp(e[l * n + i] - m)).sum();
            crate::jmath::log(s) + m - e[(y[i] as usize - 1) * n + i]
        };
    }
    t
}

/// `_enet_class(X, y, K, b0, B, λs, α, tol, enough, w, offset, event)`: logistic (K = 2, one output) or
/// multinomial regression of the classes y (1.0 ... K), Poisson regression of counts (K = -1) or
/// Cox regression of the times y (K = -2, no intercept, `event` 1 where the time is not censored),
/// along decreasing λs from the intercepts b0 and coefficients B (columns × outputs): (intercepts,
/// outputs × λs; coefficients, columns × outputs × λs, flat). `w` are weights that sum to 1, over
/// which the columns of X have mean 0. Later λs keep the coefficients once the log loss is below
/// `enough`.
///
/// The outputs in turn get glmnet's partial Newton steps: a weighted least squares problem solved
/// by coordinate descent on its cross-products. Only an active set of columns takes part: those
/// ever nonzero and those the strong rule (Tibshirani et al. 2012) lets in. A column left out that
/// violates the optimality conditions at the solution joins it, and the fit is repeated.
pub fn b_enet_class(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_enet_class", a, 12, 12)?;
    let (x, y, k) = (floats(it, &a[0])?, floats(it, &a[1])?, to_i64(it, &a[2])?);
    let (mut b0, mut b, lambdas) = (floats(it, &a[3])?.to_vec(), floats(it, &a[4])?.to_vec(), floats(it, &a[5])?);
    let (alpha, tol, enough) = (to_f64(it, &a[6])?, to_f64(it, &a[7])?, to_f64(it, &a[8])?);
    let (share, offset, event) = (floats(it, &a[9])?, floats(it, &a[10])?, floats(it, &a[11])?);
    let fam = match k {
        -2 => Family::Cox,
        -1 => Family::Poisson,
        2 => Family::Logistic,
        _ => Family::Multinomial,
    };
    let k = k.max(1) as usize;
    let classes = matches!(fam, Family::Logistic | Family::Multinomial);
    let (n, q) = (y.len(), if fam == Family::Multinomial { k } else { 1 });
    check(it, share.len() == n && (offset.is_empty() || offset.len() == n) && (fam != Family::Cox || event.len() == n))?;
    check(it, n > 0 && (k >= 2 || !classes) && x.len() % n == 0 && b0.len() == q && b.len() == x.len() / n * q && (!classes || y.iter().all(|y| *y >= 1.0 && *y <= k as f64)))?;
    let p = x.len() / n;
    let col = |j: usize| &x[j * n..(j + 1) * n];
    let mut e = vec![0.0; n * q];
    matmul(mat_mut(&mut e, n, q), Accum::Replace, mat(x, n, p), mat(&b, p, q), 1.0, Par::Seq);
    for (e, b0) in e.chunks_exact_mut(n).zip(&b0) {
        e.iter_mut().for_each(|e| *e += b0);
        e.iter_mut().zip(offset).for_each(|(e, o)| *e += o);
    }
    let cases = crate::mltrees::Cases { y, w: share, event, rows: if fam == Family::Cox { by_time(y) } else { Vec::new() } };
    let events: f64 = share.iter().zip(event).map(|(w, e)| w * e).sum();
    let working = |w: &mut [f64], r: &mut [f64], root: &mut [f64], e: &[f64], y: &[f64], o: usize| {
        if fam == Family::Cox {
            // glmnet's: the diagonal of the Hessian. Per unit of weight, as the other losses
            crate::mltrees::cox(&cases, e, Some((r, w)));
            let _ = events;
            for ((w, r), root) in w.iter_mut().zip(r).zip(root) {
                *r /= *w;
                *root = w.sqrt();
            }
        } else {
            working_glm(w, r, root, e, y, share, fam, q, o);
        }
    };
    let (mut w, mut r, mut root) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut u = vec![0.0; n * q]; // (class indicator - probability) / n
    let mut active: Vec<Vec<bool>> = (0..q).map(|o| (0..p).map(|j| b[o * p + j] != 0.0).collect()).collect();
    let mut grad: Option<(Vec<f64>, f64)> = None; // X'u and λ at the last solution
    let (mut b0s, mut bs) = (Vec::with_capacity(q * lambdas.len()), Vec::with_capacity(p * q * lambdas.len()));
    let (mut v, mut ends) = (Vec::new(), vec![0.0; 2 * n]);
    let mut done = false;
    // With one output these are Newton steps, which square the error: after a step d, what is left
    // is of the order of d², so it is d⁴ that has to be below tol (100 for the constant).
    // (Cox's use only the diagonal of the Hessian, so are not Newton steps)
    let newton = q == 1 && fam != Family::Cox;
    let near = if newton { (0.1 * tol.sqrt()).max(tol) } else { tol };
    let mut fresh = false; // w, r and root belong to e (one output)
    for lam in lambdas {
        if !done {
            if let Some((g, last)) = &grad {
                for (o, active) in active.iter_mut().enumerate() {
                    for (j, on) in active.iter_mut().enumerate() {
                        *on |= g[o * p + j].abs() >= alpha * (2.0 * lam - last);
                    }
                }
            }
            loop {
                for _ in 0..1000 {
                    let mut most: f64 = 0.0;
                    for o in 0..q {
                        let set: Vec<usize> = (0..p).filter(|j| active[o][*j]).collect();
                        let s = set.len();
                        if !fresh {
                            working(&mut w, &mut r, &mut root, &e, y, o);
                        }
                        fresh = false;
                        let sw: f64 = w.iter().sum();
                        let rbar = if fam == Family::Cox { 0.0 } else { w.iter().zip(&r).map(|(w, r)| w * r).sum::<f64>() / sw };
                        v.resize(n * s, 0.0);
                        for (v, j) in v.chunks_exact_mut(n).zip(&set) {
                            times(v, col(*j), &root);
                        }
                        // Σ w x and Σ w x r of each column x
                        ends[..n].copy_from_slice(&root);
                        times(&mut ends[n..], &root, &r);
                        let mut sx = tmul(&v, &ends, n, s, 2);
                        let mut g = sx.split_off(s);
                        if fam == Family::Cox {
                            sx.fill(0.0); // no intercept to centre by
                        }
                        g.iter_mut().zip(&sx).for_each(|(g, s)| *g -= s * rbar);
                        let mut gram = cross(&v[..n * s], n, s);
                        for c in 0..s {
                            axpy(&mut gram[c * s..(c + 1) * s], -sx[c] / sw, &sx);
                        }
                        let old: Vec<f64> = set.iter().map(|j| b[o * p + j]).collect();
                        let mut new = old.clone();
                        gram_cd(&mut new, &mut g, &gram, *lam, alpha, 0.1 * tol);
                        let e = &mut e[o * n..(o + 1) * n];
                        let mut d = rbar;
                        for (c, j) in set.iter().enumerate() {
                            let change = new[c] - old[c];
                            if change != 0.0 {
                                b[o * p + j] = new[c];
                                d -= change * sx[c] / sw;
                                most = most.max(change * change);
                                axpy(e, change, col(*j));
                            }
                        }
                        b0[o] += d;
                        most = most.max(d * d);
                        e.iter_mut().for_each(|e| *e += d);
                    }
                    if most < near {
                        break;
                    }
                }
                for (o, u) in u.chunks_exact_mut(n).enumerate() {
                    working(&mut w, &mut r, &mut root, &e, y, o);
                    for ((u, w), r) in u.iter_mut().zip(&w).zip(&r) {
                        *u = w * r;
                    }
                }
                fresh = q == 1;
                let g = tmul(x, &u, n, p, q);
                let mut missed = false;
                for (o, active) in active.iter_mut().enumerate() {
                    for (j, on) in active.iter_mut().enumerate() {
                        if !*on && g[o * p + j].abs() > lam * alpha {
                            *on = true;
                            missed = true;
                        }
                    }
                }
                if !missed {
                    grad = Some((g, *lam));
                    break;
                }
            }
            // (log loss is at least the mean of 1 - p, the sum of u over the classes seen: a cheap no)
            let least: f64 = if q == 1 { u.iter().map(|u| u.abs()).sum() } else { u.iter().map(|u| u.max(0.0)).sum() };
            done = *lam > 0.0 && least < enough && log_loss(&e, y, share, q) < enough;
        }
        b0s.extend_from_slice(&b0);
        bs.extend_from_slice(&b);
    }
    Ok(Value::tuple(vec![Value::arr(Array { dims: vec![q, lambdas.len()], data: ArrData::F64(b0s) }), vf(bs)]))
}

#[cfg(test)]
mod tests {
    #[test]
    fn exp_is_accurate() {
        let mut x = -700.0;
        while x < 700.0 {
            let (a, b) = (super::vexp(x), f64::exp(x));
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * b, "{x}: {a} {b}");
            let y = (x / 8.1) as f32;
            assert!((super::vexpf(y) - y.exp()).abs() <= 4.0 * f32::EPSILON * y.exp(), "{y}: {} {}", super::vexpf(y), y.exp());
            x += 0.0317;
        }
        assert!(super::vexp(f64::NAN).is_nan());
    }
}
