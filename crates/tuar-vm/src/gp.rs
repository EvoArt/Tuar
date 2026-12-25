//! Gaussian processes (Rasmussen & Williams 2006, "GPML"): the marginal likelihood of the covariance's
//! parameters with its gradient, its maximisation, and predictions, for a normal response and, by
//! Laplace's approximation, for two classes (probit) and counts (log link).
//!
//! The covariance is sd² k(r) + 1, with r the distance after dividing each column by its length scale;
//! the 1 is a normal prior on the intercept (the caller standardises the response).
//!
//! Matrices are kept as square tiles of their lower triangle and worked on a tile at a time by all
//! threads. The tiles are always the same size, so results do not depend on how many there are.
//! With `gpu = true` they are on the GPU instead (gpu/gp.rs); what uses them is the same (`Matrix`).
//!
//! `_kern`, `_kernrev` and `_kerntan` are the covariance of a GP inside a model and its derivatives.
use crate::builtins::nargs;
use crate::gpu::gp::Dense;
use crate::interp::{Ctrl, Interp, R};
use crate::jmath::Auto;
use crate::mlkern::{Kw, floats, spec, vexp, vf, wide};
use crate::par;
use crate::value::*;
use faer::linalg::matmul::matmul;
use faer::linalg::triangular_solve::solve_lower_triangular_in_place as solve_lower;
use faer::{Accum, MatMut, MatRef, Par, Side};

const LOG_2PI: f64 = 1.837877066409345483560659472811;

// ------------------------------------------------------------------------------ covariances

/// k(r) and its derivative with respect to r²
#[inline(always)]
fn shape(kind: i64, r2: f64) -> (f64, f64) {
    match kind {
        // squared exponential
        0 => {
            let e = vexp(-0.5 * r2);
            (e, -0.5 * e)
        }
        // Matérn, 5/2, 3/2, 1/2
        1 => {
            let s = (5.0 * r2).sqrt();
            let e = vexp(-s);
            ((1.0 + s + s * s / 3.0) * e, -5.0 / 6.0 * (1.0 + s) * e)
        }
        2 => {
            let s = (3.0 * r2).sqrt();
            let e = vexp(-s);
            ((1.0 + s) * e, -1.5 * e)
        }
        _ => {
            let s = r2.sqrt();
            let e = vexp(-s);
            (e, -0.5 * e / s.max(1e-150))
        }
    }
}
/// Points as columns, each divided by its length scale (one for all columns, or one for each)
pub(crate) struct Points {
    pub p: usize,
    pub n: usize,
    pub x: Vec<f64>,
}
impl Points {
    fn new(x: &[f64], n: usize, ell: &[f64]) -> Points {
        let p = x.len() / n;
        let x = (0..p).flat_map(|j| x[j * n..(j + 1) * n].iter().map(move |v| v / ell[if ell.len() == 1 { 0 } else { j }])).collect();
        Points { p, n, x }
    }
    fn col(&self, j: usize, from: usize, to: usize) -> &[f64] {
        &self.x[j * self.n + from..j * self.n + to]
    }
}
#[inline(always)]
fn add_sq_body(r2: &mut [f64], x: &[f64], z: f64) {
    for (r, x) in r2.iter_mut().zip(x) {
        *r += (x - z) * (x - z);
    }
}
wide!(add_sq = add_sq_body(r2: &mut [f64], x: &[f64], z: f64));
#[inline(always)]
fn shapes_body(kind: i64, r2: &mut [f64], slope: bool) {
    // (one loop for each kind, so that each is vector code)
    macro_rules! of {
        ($k:literal) => {
            if slope { r2.iter_mut().for_each(|r| *r = shape($k, *r).1) } else { r2.iter_mut().for_each(|r| *r = shape($k, *r).0) }
        };
    }
    match kind {
        0 => of!(0),
        1 => of!(1),
        2 => of!(2),
        _ => of!(3),
    }
}
wide!(shapes = shapes_body(kind: i64, r2: &mut [f64], slope: bool));
#[inline(always)]
fn sum_sq_body(c: &[f64], x: &[f64], z: f64) -> f64 {
    // (four sums, for vector code)
    let mut s = [0.0; 4];
    let (cs, xs) = (c.chunks_exact(4), x.chunks_exact(4));
    let rest: f64 = cs.remainder().iter().zip(xs.remainder()).map(|(c, x)| c * (x - z) * (x - z)).sum();
    for (c, x) in cs.zip(xs) {
        for l in 0..4 {
            s[l] += c[l] * (x[l] - z) * (x[l] - z);
        }
    }
    s[0] + s[1] + s[2] + s[3] + rest
}
wide!(sum_sq = sum_sq_body(c: &[f64], x: &[f64], z: f64) -> f64);

/// k (or its slope in r²) between rows from..to of a and row j of b
fn column(kind: i64, a: &Points, from: usize, to: usize, b: &Points, j: usize, slope: bool, out: &mut [f64]) {
    out.fill(0.0);
    for k in 0..a.p {
        add_sq(out, a.col(k, from, to), b.x[k * b.n + j]);
    }
    shapes(kind, out, slope);
}

// ------------------------------------------------------------------------------------ tiles

/// A symmetric n × n matrix, or a triangular factor of one, and what a likelihood does with them.
/// Errors are the GPU's.
pub(crate) trait Matrix: Sized {
    /// what the matrices are on
    type On;
    /// sd² k(r) + 1 between all rows
    fn cov(on: &Self::On, pts: &Points, kernel: i64, sd2: f64) -> Result<Self, String>;
    /// For K: the factor of I + √W K √W. None: not positive definite
    fn factor(&self, sw: &[f64]) -> Result<Option<Self>, String>;
    /// The symmetric matrix times v
    fn times(&self, v: &[f64]) -> Result<Vec<f64>, String>;
    /// For a factor L: L⁻¹ b in place
    fn forward(&self, b: &mut Vec<f64>) -> Result<(), String>;
    /// For a factor L: L'⁻¹ b in place
    fn backward(&self, b: &mut Vec<f64>) -> Result<(), String>;
    /// For a factor L: (L L')⁻¹
    fn inverse(&self) -> Result<Self, String>;
    fn diag(&self) -> Result<Vec<f64>, String>;
    /// For (L L')⁻¹: with M as in `Slopes`, Σ M ∘ k'(r²) (x - x')² for each column of x, and Σ M ∘ k
    fn slopes(self, s: &Slopes) -> Result<(Vec<f64>, f64), String>;
    fn tiles(self) -> Result<Tiles, String>;
}
/// M = (α α' - √W B⁻¹ √W + u v' + v u') / 2, for B⁻¹ and the pairs (u, v) of `moved` (if any)
pub(crate) struct Slopes<'a> {
    pub pts: &'a Points,
    pub kernel: i64,
    pub alpha: &'a [f64],
    pub sw: &'a [f64],
    pub moved: &'a [(f64, f64)],
}

pub(crate) const TILE: usize = 96;
/// The lower triangle of a symmetric or triangular matrix, in tiles: tile (i, j), i ≥ j, by columns
pub(crate) struct Tiles {
    pub n: usize,
    pub k: usize,
    t: Vec<Vec<f64>>,
}
fn place(i: usize, j: usize) -> usize {
    i * (i + 1) / 2 + j
}
fn grid(k: usize) -> Vec<(usize, usize)> {
    (0..k).flat_map(|i| (0..=i).map(move |j| (i, j))).collect()
}
fn tile(d: &[f64], m: usize, n: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(d, m, n)
}
fn tile_mut(d: &mut [f64], m: usize, n: usize) -> MatMut<'_, f64> {
    MatMut::from_column_major_slice_mut(d, m, n)
}
impl Tiles {
    pub fn len(n: usize, i: usize) -> usize {
        TILE.min(n - i * TILE)
    }
    pub fn size(&self, i: usize) -> usize {
        Tiles::len(self.n, i)
    }
    pub fn at(&self, i: usize, j: usize) -> &[f64] {
        &self.t[place(i, j)]
    }
    pub fn build(n: usize, f: impl Fn(usize, usize) -> Vec<f64> + Sync + Send) -> Tiles {
        let k = n.div_ceil(TILE);
        let at = grid(k);
        Tiles { n, k, t: par::map(at.len(), |q| f(at[q].0, at[q].1)) }
    }
    /// The Cholesky factor, in place. None: not positive definite.
    fn cholesky(mut self) -> Option<Tiles> {
        let at = grid(self.k);
        let n = self.n;
        for c in 0..self.k {
            let m = self.size(c);
            let d = tile(self.at(c, c), m, m).llt(Side::Lower).ok()?;
            let l = &mut self.t[place(c, c)];
            for j in 0..m {
                for i in 0..m {
                    l[i + j * m] = if i >= j { d.L()[(i, j)] } else { 0.0 };
                }
            }
            let l = std::mem::take(&mut self.t[place(c, c)]);
            // the tiles below: X L' = A
            let below = par::map(self.k - c - 1, |i| {
                let i = c + 1 + i;
                let r = self.size(i);
                let mut a = self.at(i, c).to_vec();
                solve_lower(tile(&l, m, m), tile_mut(&mut a, r, m).transpose_mut(), Par::Seq);
                a
            });
            self.t[place(c, c)] = l;
            par::chunks(&mut self.t, 1, |q, t| {
                let (i, j) = at[q];
                if j > c {
                    let (r, s) = (Tiles::len(n, i), Tiles::len(n, j));
                    matmul(tile_mut(&mut t[0], r, s), Accum::Add, tile(&below[i - c - 1], r, m), tile(&below[j - c - 1], s, m).transpose(), -1.0, Par::Seq);
                }
            });
            for (i, b) in below.into_iter().enumerate() {
                self.t[place(c + 1 + i, c)] = b;
            }
        }
        Some(self)
    }
    /// For a factor L: L⁻¹ B in place, B n × m
    fn solve(&self, b: &mut [f64], m: usize) {
        let n = self.n;
        let mut done: Vec<Vec<f64>> = Vec::with_capacity(self.k);
        for i in 0..self.k {
            let r = self.size(i);
            let mut x = vec![0.0; r * m];
            for c in 0..m {
                x[c * r..(c + 1) * r].copy_from_slice(&b[c * n + i * TILE..c * n + i * TILE + r]);
            }
            for (j, d) in done.iter().enumerate() {
                matmul(tile_mut(&mut x, r, m), Accum::Add, tile(self.at(i, j), r, TILE), tile(d, TILE, m), -1.0, Par::Seq);
            }
            solve_lower(tile(self.at(i, i), r, r), tile_mut(&mut x, r, m), Par::Seq);
            for c in 0..m {
                b[c * n + i * TILE..c * n + i * TILE + r].copy_from_slice(&x[c * r..(c + 1) * r]);
            }
            done.push(x);
        }
    }
}
impl Matrix for Tiles {
    type On = ();
    fn cov(_: &(), pts: &Points, kernel: i64, sd2: f64) -> Result<Tiles, String> {
        let n = pts.n;
        Ok(Tiles::build(n, |i, j| {
            let (r, s) = (Tiles::len(n, i), Tiles::len(n, j));
            let mut t = vec![0.0; r * s];
            for (c, t) in t.chunks_exact_mut(r).enumerate() {
                column(kernel, pts, i * TILE, i * TILE + r, pts, j * TILE + c, false, t);
                t.iter_mut().for_each(|v| *v = sd2 * *v + 1.0);
            }
            t
        }))
    }
    fn factor(&self, sw: &[f64]) -> Result<Option<Tiles>, String> {
        Ok(Tiles::build(self.n, |i, j| {
            let r = self.size(i);
            let mut t = self.at(i, j).to_vec();
            for (c, t) in t.chunks_exact_mut(r).enumerate() {
                let s = sw[j * TILE + c];
                t.iter_mut().zip(&sw[i * TILE..]).for_each(|(v, w)| *v *= s * w);
                if i == j {
                    t[c] += 1.0;
                }
            }
            t
        })
        .cholesky())
    }
    fn times(&self, v: &[f64]) -> Result<Vec<f64>, String> {
        let at = grid(self.k);
        let parts = par::map(at.len(), |q| {
            let (i, j) = at[q];
            let (r, s) = (self.size(i), self.size(j));
            let a = tile(&self.t[q], r, s);
            let (mut x, mut y) = (vec![0.0; r], vec![0.0; if i == j { 0 } else { s }]);
            matmul(tile_mut(&mut x, r, 1), Accum::Replace, a, tile(&v[j * TILE..j * TILE + s], s, 1), 1.0, Par::Seq);
            if i != j {
                matmul(tile_mut(&mut y, s, 1), Accum::Replace, a.transpose(), tile(&v[i * TILE..i * TILE + r], r, 1), 1.0, Par::Seq);
            }
            (x, y)
        });
        let mut out = vec![0.0; self.n];
        for ((x, y), (i, j)) in parts.iter().zip(at) {
            out[i * TILE..].iter_mut().zip(x).for_each(|(o, x)| *o += x);
            out[j * TILE..].iter_mut().zip(y).for_each(|(o, y)| *o += y);
        }
        Ok(out)
    }
    fn forward(&self, b: &mut Vec<f64>) -> Result<(), String> {
        self.solve(b, 1);
        Ok(())
    }
    fn backward(&self, b: &mut Vec<f64>) -> Result<(), String> {
        for i in (0..self.k).rev() {
            let r = self.size(i);
            let (head, x) = b.split_at_mut(i * TILE);
            let x = &mut x[..r];
            faer::linalg::triangular_solve::solve_upper_triangular_in_place(tile(self.at(i, i), r, r).transpose(), tile_mut(x, r, 1), Par::Seq);
            for j in 0..i {
                matmul(tile_mut(&mut head[j * TILE..(j + 1) * TILE], TILE, 1), Accum::Add, tile(self.at(i, j), r, TILE).transpose(), tile(x, r, 1), -1.0, Par::Seq);
            }
        }
        Ok(())
    }
    fn inverse(&self) -> Result<Tiles, String> {
        let (n, k) = (self.n, self.k);
        // W = L⁻¹, by columns of tiles
        let cols = par::map(k, |j| {
            let s = self.size(j);
            let mut w: Vec<Vec<f64>> = Vec::with_capacity(k - j);
            for i in j..k {
                let r = self.size(i);
                let mut x = vec![0.0; r * s];
                if i == j {
                    (0..s).for_each(|q| x[q * (s + 1)] = 1.0);
                }
                for (q, d) in w.iter().enumerate() {
                    let c = self.size(j + q);
                    matmul(tile_mut(&mut x, r, s), Accum::Add, tile(self.at(i, j + q), r, c), tile(d, c, s), -1.0, Par::Seq);
                }
                solve_lower(tile(self.at(i, i), r, r), tile_mut(&mut x, r, s), Par::Seq);
                w.push(x);
            }
            w
        });
        Ok(Tiles::build(n, |i, j| {
            let (r, s) = (Tiles::len(n, i), Tiles::len(n, j));
            let mut x = vec![0.0; r * s];
            for q in i..k {
                let c = Tiles::len(n, q);
                matmul(tile_mut(&mut x, r, s), Accum::Add, tile(&cols[i][q - i], c, r).transpose(), tile(&cols[j][q - j], c, s), 1.0, Par::Seq);
            }
            x
        }))
    }
    fn diag(&self) -> Result<Vec<f64>, String> {
        Ok((0..self.k).flat_map(|c| (0..self.size(c)).map(move |i| self.at(c, c)[i * (self.size(c) + 1)])).collect())
    }
    fn slopes(mut self, s: &Slopes) -> Result<(Vec<f64>, f64), String> {
        let Slopes { pts, kernel, alpha, sw, moved } = *s;
        let (n, p) = (pts.n, pts.p);
        par::chunks(&mut self.t, 1, |q, t| {
            let (i, j) = pair(q);
            let m = Tiles::len(n, i);
            for (c, t) in t[0].chunks_exact_mut(m).enumerate() {
                let c = j * TILE + c;
                for (r, v) in t.iter_mut().enumerate() {
                    let r = i * TILE + r;
                    *v = 0.5 * (alpha[r] * alpha[c] - sw[r] * sw[c] * *v);
                    if !moved.is_empty() {
                        *v += 0.5 * (moved[r].0 * moved[c].1 + moved[c].0 * moved[r].1);
                    }
                }
            }
        });
        // (the lower triangle: a pair of rows counts twice)
        let parts = par::map(self.t.len(), |at| {
            let (i, j) = pair(at);
            let m = self.size(i);
            let mut g = vec![0.0; p + 1];
            let (mut k0, mut c) = (vec![0.0; m], vec![0.0; m]);
            for (col, t) in self.t[at].chunks_exact(m).enumerate() {
                let z = j * TILE + col;
                let from = if i == j { col } else { 0 };
                let (k0, c, t) = (&mut k0[from..], &mut c[from..], &t[from..]);
                let (lo, hi) = (i * TILE + from, i * TILE + m);
                column(kernel, pts, lo, hi, pts, z, false, k0);
                column(kernel, pts, lo, hi, pts, z, true, c);
                let twice = |q: usize| if i == j && q == 0 { 1.0 } else { 2.0 };
                g[p] += k0.iter().zip(t).enumerate().map(|(q, (k, t))| twice(q) * k * t).sum::<f64>();
                c.iter_mut().zip(t).enumerate().for_each(|(q, (c, t))| *c *= t * twice(q));
                for (d, g) in g[..p].iter_mut().enumerate() {
                    *g += sum_sq(c, pts.col(d, lo, hi), pts.x[d * n + z]);
                }
            }
            g
        });
        let mut g = parts.iter().fold(vec![0.0; p + 1], |mut a, g| {
            a.iter_mut().zip(g).for_each(|(a, g)| *a += g);
            a
        });
        let k = g.pop().unwrap_or(0.0);
        Ok((g, k))
    }
    fn tiles(self) -> Result<Tiles, String> {
        Ok(self)
    }
}

// ------------------------------------------------------------------------------- likelihood

struct Data<'a> {
    x: &'a [f64],
    n: usize,
    y: &'a [f64],
    /// added to the process (exposures of counts)
    offset: &'a [f64],
    /// observations each row stands for
    w: &'a [f64],
    /// 0: normal, 1: probit (y is 0 or 1), 2: counts
    kind: i64,
    kernel: i64,
}
/// Parameters: the logs of the length scales, of sd, and (normal response) of the noise's standard
/// deviation
struct At<M> {
    value: f64,
    grad: Vec<f64>,
    /// K⁻¹ of the process's mean at the rows, the square roots of the likelihood's curvature there, and
    /// the factor of I + √W K √W
    alpha: Vec<f64>,
    sw: Vec<f64>,
    l: M,
    f: Vec<f64>,
}
impl Data<'_> {
    fn w(&self, i: usize) -> f64 {
        self.w.get(i).copied().unwrap_or(1.0)
    }
    /// log p(y | f) and its first three derivatives in f, for row i
    fn point(&self, i: usize, f: f64) -> [f64; 4] {
        let e = f + self.offset.get(i).copied().unwrap_or(0.0);
        let w = self.w(i);
        let d = if self.kind == 1 {
            let s = 2.0 * self.y[i] - 1.0;
            let z = s * e;
            // φ(z) / Φ(z)
            let r = if z < 5.0 { (2.0 / std::f64::consts::PI).sqrt() / crate::specfun::erfcx(-z * std::f64::consts::FRAC_1_SQRT_2) } else { (-0.5 * (z * z + LOG_2PI)).exp() };
            let c = r * (z + r);
            [crate::bayes::family::normlogcdf::<Auto>(z), s * r, -c, s * (c * (2.0 * r + z) - r)]
        } else {
            let mu = vexp(e);
            [self.y[i] * e - mu - <Auto as crate::specfun::Special>::loggamma(self.y[i] + 1.0), self.y[i] - mu, -mu, -mu]
        };
        d.map(|v| v * w)
    }
    /// The log marginal likelihood at theta, with its gradient if `slope`. `start`: values of the
    /// process to look for its mode from.
    fn at<M: Matrix>(&self, on: &M::On, theta: &[f64], start: &[f64], slope: bool) -> Result<Option<At<M>>, String> {
        let (n, p) = (self.n, self.x.len() / self.n);
        let q = theta.len() - 1 - (self.kind == 0) as usize;
        let ell: Vec<f64> = theta[..q].iter().map(|t| t.exp()).collect();
        let sd2 = (2.0 * theta[q]).exp();
        let pts = Points::new(self.x, n, &ell);
        let k = M::cov(on, &pts, self.kernel, sd2)?;
        let logdiag = |l: &M| l.diag().map(|d| d.iter().map(|d| crate::jmath::log(*d)).sum::<f64>());
        macro_rules! some {
            ($x:expr) => {
                match $x {
                    Some(x) => x,
                    None => return Ok(None),
                }
            };
        }
        let (value, alpha, sw, l, f, push);
        if self.kind == 0 {
            let s2 = (2.0 * theta[q + 1]).exp();
            sw = (0..n).map(|i| (self.w(i) / s2).sqrt()).collect::<Vec<f64>>();
            l = some!(k.factor(&sw)?);
            let mut b: Vec<f64> = self.y.iter().zip(&sw).map(|(y, s)| y * s).collect();
            l.forward(&mut b)?;
            let quad: f64 = b.iter().map(|b| b * b).sum();
            l.backward(&mut b)?;
            alpha = b.iter().zip(&sw).map(|(b, s)| b * s).collect::<Vec<f64>>();
            value = -0.5 * quad - logdiag(&l)? + sw.iter().map(|s| s.ln()).sum::<f64>() - 0.5 * n as f64 * LOG_2PI;
            f = vec![];
            push = None;
        } else {
            // the mode of the process given y (GPML, algorithm 3.1)
            let psi = |a: &[f64], f: &[f64]| -0.5 * a.iter().zip(f).map(|(a, f)| a * f).sum::<f64>() + (0..n).map(|i| self.point(i, f[i])[0]).sum::<f64>();
            let mut a = vec![0.0; n];
            let mut m = vec![0.0; n];
            let mut best = psi(&a, &m);
            if start.len() == n {
                let m2 = k.times(start)?;
                let v = psi(start, &m2);
                if v > best {
                    (a, m, best) = (start.to_vec(), m2, v);
                }
            }
            let mut found = None;
            for _ in 0..60 {
                let d: Vec<[f64; 4]> = (0..n).map(|i| self.point(i, m[i])).collect();
                let s: Vec<f64> = d.iter().map(|d| (-d[2]).max(0.0).sqrt()).collect();
                let lb = some!(k.factor(&s)?);
                let b: Vec<f64> = (0..n).map(|i| s[i] * s[i] * m[i] + d[i][1]).collect();
                let mut c: Vec<f64> = k.times(&b)?.iter().zip(&s).map(|(v, s)| v * s).collect();
                lb.forward(&mut c)?;
                lb.backward(&mut c)?;
                let new: Vec<f64> = (0..n).map(|i| b[i] - s[i] * c[i]).collect();
                // the full step, or half of it until it is one upwards
                let mut step = 1.0;
                let mut moved = false;
                let old = best;
                while step > 1e-6 {
                    let a2: Vec<f64> = a.iter().zip(&new).map(|(a, b)| a + step * (b - a)).collect();
                    let m2 = k.times(&a2)?;
                    let v = psi(&a2, &m2);
                    if v.is_finite() && v >= best - 1e-12 * best.abs() {
                        (a, m, best, moved) = (a2, m2, v, true);
                        break;
                    }
                    step *= 0.5;
                }
                if !moved || best - old < 1e-10 * (1.0 + best.abs()) {
                    found = Some(());
                    break;
                }
            }
            some!(found);
            let d: Vec<[f64; 4]> = (0..n).map(|i| self.point(i, m[i])).collect();
            sw = d.iter().map(|d| (-d[2]).max(0.0).sqrt()).collect::<Vec<f64>>();
            l = some!(k.factor(&sw)?);
            value = best - logdiag(&l)?;
            alpha = a;
            f = m;
            push = Some(d);
        }
        if !value.is_finite() {
            return Ok(None);
        }
        let mut grad = vec![0.0; theta.len()];
        if slope {
            // d value = Σ M ∘ dK with M = (α α' - R) / 2 + the change of the mode, R = √W B⁻¹ √W
            let r = l.inverse()?;
            let inv = r.diag()?;
            let moved = if let Some(d) = push {
                // half the change of -log |B| as the mode moves, through B⁻¹'s diagonal
                let s2: Vec<f64> = (0..n).map(|i| if sw[i] > 1e-10 { 0.5 * (1.0 - inv[i]) / (sw[i] * sw[i]) * d[i][3] } else { 0.0 }).collect();
                let c: Vec<f64> = k.times(&s2)?.iter().zip(&sw).map(|(v, s)| v * s).collect();
                let c = r.times(&c)?;
                (0..n).map(|i| (s2[i] - sw[i] * c[i], d[i][1])).collect::<Vec<(f64, f64)>>()
            } else {
                vec![]
            };
            drop(k);
            if self.kind == 0 {
                grad[q + 1] = (0..n).map(|i| alpha[i] * alpha[i] / (sw[i] * sw[i]) - inv[i]).sum();
            }
            let (g, t) = r.slopes(&Slopes { pts: &pts, kernel: self.kernel, alpha: &alpha, sw: &sw, moved: &moved })?;
            for d in 0..p {
                grad[if q == 1 { 0 } else { d }] -= 2.0 * sd2 * g[d];
            }
            grad[q] = 2.0 * sd2 * t;
        }
        Ok(Some(At { value, grad, alpha, sw, l, f }))
    }
}
/// The tile at place q
fn pair(q: usize) -> (usize, usize) {
    let mut i = ((2.0 * q as f64 + 0.25).sqrt() - 0.5) as usize;
    while place(i + 1, 0) <= q {
        i += 1;
    }
    while place(i, 0) > q {
        i -= 1;
    }
    (i, q - place(i, 0))
}

// ------------------------------------------------------------------------------- maximising

/// Normal priors on the logs of the parameters: means and standard deviations
struct Priors<'a> {
    mean: &'a [f64],
    sd: &'a [f64],
    /// the parameters to estimate
    free: Vec<bool>,
}
/// The maximum of the marginal likelihood times the priors from `theta`, by BFGS: the parameters, value
/// and number of evaluations
fn climb<M: Matrix>(d: &Data, on: &M::On, theta: &[f64], pr: &Priors, most: usize) -> Result<Option<(Vec<f64>, f64, usize)>, String> {
    let k = theta.len();
    let mut start: Vec<f64> = vec![];
    let mut eval = |t: &[f64]| {
        let Some(a) = d.at::<M>(on, t, &start, true)? else { return Ok::<_, String>(None) };
        let (mut v, mut g) = (a.value, a.grad);
        for i in 0..k {
            let z = (t[i] - pr.mean[i]) / pr.sd[i];
            v -= 0.5 * z * z;
            g[i] = if pr.free[i] { g[i] - z / pr.sd[i] } else { 0.0 };
        }
        if d.kind != 0 {
            start = a.alpha;
        }
        Ok((v.is_finite() && g.iter().all(|g| g.is_finite())).then_some((v, g)))
    };
    let mut x = theta.to_vec();
    let Some((mut v, mut g)) = eval(&x)? else { return Ok(None) };
    let mut h = vec![0.0; k * k];
    let reset = |h: &mut Vec<f64>, g: &[f64]| {
        h.fill(0.0);
        let size = g.iter().map(|g| g * g).sum::<f64>().sqrt().max(1.0);
        (0..k).for_each(|i| h[i * (k + 1)] = 1.0 / size);
    };
    reset(&mut h, &g);
    let mut calls = 1;
    while calls < most {
        let mut s: Vec<f64> = (0..k).map(|i| (0..k).map(|j| h[i * k + j] * g[j]).sum()).collect();
        let mut up: f64 = s.iter().zip(&g).map(|(s, g)| s * g).sum();
        if up <= 0.0 {
            reset(&mut h, &g);
            s = (0..k).map(|i| h[i * (k + 1)] * g[i]).collect();
            up = s.iter().zip(&g).map(|(s, g)| s * g).sum();
        }
        // done when even the predicted gain is nothing
        if up < 1e-5 {
            break;
        }
        let long = s.iter().fold(0.0f64, |a, s| a.max(s.abs()));
        let mut step = if long > 2.0 { 2.0 / long } else { 1.0 };
        let mut next = None;
        while step > 1e-8 && calls < most {
            let x2: Vec<f64> = x.iter().zip(&s).map(|(x, s)| (x + step * s).clamp(-12.0, 12.0)).collect();
            calls += 1;
            if let Some((v2, g2)) = eval(&x2)? {
                if v2 >= v + 1e-4 * step * up {
                    next = Some((x2, v2, g2));
                    break;
                }
            }
            step *= 0.4;
        }
        let Some((x2, v2, g2)) = next else { break };
        // BFGS on the function turned upside down
        let dx: Vec<f64> = x2.iter().zip(&x).map(|(a, b)| a - b).collect();
        let dg: Vec<f64> = g.iter().zip(&g2).map(|(a, b)| a - b).collect();
        let sy: f64 = dx.iter().zip(&dg).map(|(a, b)| a * b).sum();
        let gain = v2 - v;
        (x, v, g) = (x2, v2, g2);
        if sy > 1e-12 {
            let hy: Vec<f64> = (0..k).map(|i| (0..k).map(|j| h[i * k + j] * dg[j]).sum()).collect();
            let yhy: f64 = dg.iter().zip(&hy).map(|(a, b)| a * b).sum();
            for i in 0..k {
                for j in 0..k {
                    h[i * k + j] += (1.0 + yhy / sy) * dx[i] * dx[j] / sy - (hy[i] * dx[j] + dx[i] * hy[j]) / sy;
                }
            }
        }
        if gain < 1e-6 {
            break;
        }
    }
    Ok(Some((x, v, calls)))
}

fn state<M: Matrix>(a: Option<At<M>>) -> Result<Value, String> {
    let Some(a) = a else { return Ok(Value::Nothing) };
    let packed = a.l.tiles()?.t.concat();
    Ok(Value::tuple(vec![Value::Float(a.value), vf(a.grad), vf(a.alpha), vf(a.sw), vf(packed), vf(a.f)]))
}
/// The GPU, if `gpu` asks for it (and the CPU does not stand in for one)
fn device(s: &crate::mlkern::Spec) -> Result<Option<std::rc::Rc<crate::gpu::cuda::Cuda>>, String> {
    if s.int("gpu").is_ok_and(|g| g != 0) { crate::gpu::cuda_device() } else { Ok(None) }
}
fn data<'v>(s: &crate::mlkern::Spec<'v>) -> Result<Data<'v>, Ctrl> {
    let d = Data { x: s.floats("X")?, n: s.floats("y")?.len(), y: s.floats("y")?, offset: s.floats("offset")?, w: s.floats("w")?, kind: s.int("kind")?, kernel: s.int("kernel")? };
    let some = |v: &[f64]| v.is_empty() || v.len() == d.n;
    s.check(d.n > 0 && !d.x.is_empty() && d.x.len() % d.n == 0 && some(d.offset) && some(d.w) && (0..=2).contains(&d.kind))?;
    Ok(d)
}
/// `_gp_at((; X, y, w, offset, kind, kernel, theta, slope, gpu))`: the log marginal likelihood at `theta`:
/// (value, gradient, α, √W, packed factor, mode)
pub fn b_gp_at(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_gp_at", a, 1, 1)?;
    let s = spec(it, &a[0])?;
    let (d, theta) = (data(&s)?, s.floats("theta")?);
    let q = theta.len().wrapping_sub(1 + (d.kind == 0) as usize);
    s.check(q == 1 || q == d.x.len() / d.n)?;
    let slope = s.int("slope")? != 0;
    let v = device(&s).and_then(|c| match c {
        Some(c) => state(d.at::<Dense>(&c, theta, &[], slope)?),
        None => state(d.at::<Tiles>(&(), theta, &[], slope)?),
    });
    v.map_err(|e| it.err(e))
}
/// `_gp_fit((; X, y, w, offset, kind, kernel, starts, mean, sd, free, few, most, seed, gpu))`: the parameters
/// that maximise the marginal likelihood times normal priors on their logs, from the columns of
/// `starts`: (parameters, value, evaluations), or `nothing`. With more than `few` rows the best start
/// is found on that many of them, always on the CPU.
pub fn b_gp_fit(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_gp_fit", a, 1, 1)?;
    let s = spec(it, &a[0])?;
    let (d, starts, mean, sd) = (data(&s)?, s.floats("starts")?, s.floats("mean")?, s.floats("sd")?);
    let (few, most, seed) = (s.int("few")?.max(1) as usize, s.int("most")?.max(1) as usize, s.int("seed")?);
    let k = mean.len();
    let q = k.wrapping_sub(1 + (d.kind == 0) as usize);
    let free: Vec<bool> = s.ints("free")?.iter().map(|f| *f != 0).collect();
    s.check((q == 1 || q == d.x.len() / d.n) && sd.len() == k && free.len() == k && !starts.is_empty() && starts.len() % k == 0)?;
    let pr = Priors { mean, sd, free };
    let some = (d.n > few).then(|| {
        let mut rng = par::Rng::new(seed, 1);
        let mut rows: Vec<usize> = (0..d.n).collect();
        (0..few).for_each(|i| rows.swap(i, i + rng.below(d.n - i)));
        rows.truncate(few);
        let pick = |v: &[f64]| if v.is_empty() { vec![] } else { rows.iter().map(|i| v[*i]).collect::<Vec<f64>>() };
        (d.x.chunks_exact(d.n).flat_map(pick).collect::<Vec<f64>>(), pick(d.y), pick(d.offset), pick(d.w))
    });
    let first = match &some {
        Some((x, y, o, w)) => Data { x, n: few, y, offset: o, w, ..d },
        None => Data { ..d },
    };
    let tried = par::map(starts.len() / k, |i| climb::<Tiles>(&first, &(), &starts[i * k..(i + 1) * k], &pr, most).ok().flatten());
    let mut calls = 0;
    let mut best: Option<(Vec<f64>, f64)> = None;
    for (x, v, c) in tried.into_iter().flatten() {
        calls += c;
        if best.as_ref().is_none_or(|b| v > b.1) {
            best = Some((x, v));
        }
    }
    if let (Some(b), true) = (&best, some.is_some()) {
        let last = device(&s).and_then(|c| match c {
            Some(c) => climb::<Dense>(&d, &c, &b.0, &pr, most),
            None => climb::<Tiles>(&d, &(), &b.0, &pr, most),
        });
        best = last.map_err(|e| it.err(e))?.map(|(x, v, c)| {
            calls += c;
            (x, v)
        });
    }
    Ok(match best {
        Some((x, v)) => Value::tuple(vec![vf(x), Value::Float(v), Value::Int(calls as i64)]),
        None => Value::Nothing,
    })
}

/// `_gp_predict((; X, Z, theta, kernel, alpha, sw, l, full, gpu))`: mean of the process at the rows of Z
/// and its variance, or covariance if `full`.
pub fn b_gp_predict(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_gp_predict", a, 1, 1)?;
    let s = spec(it, &a[0])?;
    let (x, z, theta, alpha, sw, l) = (s.floats("X")?, s.floats("Z")?, s.floats("theta")?, s.floats("alpha")?, s.floats("sw")?, s.floats("l")?);
    let (kernel, full, q) = (s.int("kernel")?, s.int("full")? != 0, s.int("scales")?.max(1) as usize);
    let n = alpha.len();
    s.check(n > 0 && sw.len() == n && x.len() % n == 0 && theta.len() > q)?;
    let p = x.len() / n;
    s.check((q == 1 || q == p) && z.len() % p == 0)?;
    let m = z.len() / p;
    let at = grid(n.div_ceil(TILE));
    let mut rest = l;
    let mut t = Vec::with_capacity(at.len());
    for (i, j) in &at {
        let size = Tiles::len(n, *i) * Tiles::len(n, *j);
        s.check(rest.len() >= size)?;
        t.push(rest[..size].to_vec());
        rest = &rest[size..];
    }
    let l = Tiles { n, k: n.div_ceil(TILE), t };
    if m == 0 {
        return Ok(Value::tuple(vec![vf(vec![]), vf(vec![])]));
    }
    let ell: Vec<f64> = theta[..q].iter().map(|t| t.exp()).collect();
    let sd2 = (2.0 * theta[q]).exp();
    let (px, pz) = (Points::new(x, n, &ell), Points::new(z, m, &ell));
    if let Some(c) = device(&s).map_err(|e| it.err(e))? {
        let (mean, var) = crate::gpu::gp::predict(&c, &l, &px, &pz, kernel, sd2, alpha, sw, full).map_err(|e| it.err(e))?;
        let var = if full { Value::arr(Array { dims: vec![m, m], data: ArrData::F64(var) }) } else { vf(var) };
        return Ok(Value::tuple(vec![vf(mean), var]));
    }
    const SOME: usize = 64;
    // for some rows of Z at a time: their mean, and V = L⁻¹ √W K(X, Z)
    let parts = par::map(m.div_ceil(SOME), |c| {
        let (from, to) = (c * SOME, ((c + 1) * SOME).min(m));
        let mut v = vec![0.0; n * (to - from)];
        let mut mean = Vec::with_capacity(to - from);
        for (r, v) in v.chunks_exact_mut(n).enumerate() {
            column(kernel, &px, 0, n, &pz, from + r, false, v);
            v.iter_mut().for_each(|v| *v = sd2 * *v + 1.0);
            mean.push(v.iter().zip(alpha).map(|(v, a)| v * a).sum::<f64>());
            v.iter_mut().zip(sw).for_each(|(v, s)| *v *= s);
        }
        l.solve(&mut v, to - from);
        (mean, v)
    });
    let mean = parts.iter().flat_map(|p| p.0.iter().copied()).collect::<Vec<f64>>();
    if !full {
        let var = parts.iter().flat_map(|p| p.1.chunks_exact(n).map(|v| (sd2 + 1.0 - v.iter().map(|v| v * v).sum::<f64>()).max(0.0))).collect();
        return Ok(Value::tuple(vec![vf(mean), vf(var)]));
    }
    let v: Vec<f64> = parts.into_iter().flat_map(|p| p.1).collect();
    let cov = par::map(m, |j| {
        let mut c = vec![0.0; m];
        column(kernel, &pz, 0, m, &pz, j, false, &mut c);
        let vj = &v[j * n..(j + 1) * n];
        c.iter_mut().zip(v.chunks_exact(n)).for_each(|(c, vi)| *c = sd2 * *c + 1.0 - crate::bayes::density::dot(vi, vj));
        c
    });
    Ok(Value::tuple(vec![vf(mean), Value::arr(Array { dims: vec![m, m], data: ArrData::F64(cov.concat()) })]))
}

// ------------------------------------------------------------------------- inside a model

struct Pair {
    x: Points,
    z: Points,
    kind: i64,
    ell: Vec<f64>,
}
/// Two sets of points and what is between them: `(X, Z, ell, kind)`
fn two(it: &mut Interp, a: &[Value]) -> Result<Pair, Ctrl> {
    let size = |v: &Value| match v {
        Value::Arr(a) if a.dims.len() == 2 => (a.dims[0], a.dims[1]),
        Value::Arr(a) => (a.dims.iter().product(), 1),
        _ => (0, 0),
    };
    let ((n, p), (m, q)) = (size(&a[0]), size(&a[1]));
    let (x, z) = (floats(it, &a[0])?.to_vec(), floats(it, &a[1])?.to_vec());
    let ell = match &a[2] {
        Value::Float(l) => vec![*l],
        v => floats(it, v)?.to_vec(),
    };
    let kind = crate::builtins::to_i64(it, &a[3])?;
    if p != q || p == 0 || n == 0 || m == 0 || !(ell.len() == 1 || ell.len() == p) {
        return Err(it.err(format!("DimensionMismatch: a covariance between {n} rows of {p} columns and {m} rows of {q}, with {} length scales", ell.len())));
    }
    Ok(Pair { x: Points::new(&x, n, &ell), z: Points::new(&z, m, &ell), kind, ell })
}
/// `_kern(X, Z, ell, kind)`: the correlations k(r) between the rows of X and of Z
pub fn b_kern(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_kern", a, 4, 4)?;
    let c = two(it, a)?;
    let n = c.x.n;
    let mut out = vec![0.0; n * c.z.n];
    par::chunks(&mut out, n * TILE, |b, out| {
        for (j, out) in out.chunks_exact_mut(n).enumerate() {
            column(c.kind, &c.x, 0, n, &c.z, b * TILE + j, false, out);
        }
    });
    Ok(Value::arr(Array { dims: vec![n, c.z.n], data: ArrData::F64(out) }))
}
/// `_kernrev(S, X, Z, ell, kind)`: the gradient in ell of Σ S ∘ _kern(X, Z, ell, kind), as a vector
pub fn b_kernrev(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_kernrev", a, 5, 5)?;
    let c = two(it, &a[1..])?;
    let (n, p) = (c.x.n, c.x.p);
    let s = floats(it, &a[0])?;
    if s.len() != n * c.z.n {
        return Err(it.err("DimensionMismatch: _kernrev"));
    }
    let parts = par::map(c.z.n.div_ceil(TILE), |b| {
        let mut g = vec![0.0; p];
        let mut k = vec![0.0; n];
        for j in b * TILE..((b + 1) * TILE).min(c.z.n) {
            column(c.kind, &c.x, 0, n, &c.z, j, true, &mut k);
            k.iter_mut().zip(&s[j * n..]).for_each(|(k, s)| *k *= s);
            for (d, g) in g.iter_mut().enumerate() {
                *g += sum_sq(&k, c.x.col(d, 0, n), c.z.x[d * c.z.n + j]);
            }
        }
        g
    });
    let mut g = vec![0.0; c.ell.len()];
    for part in parts {
        for (d, v) in part.iter().enumerate() {
            let d = if c.ell.len() == 1 { 0 } else { d };
            g[d] -= 2.0 * v / c.ell[d];
        }
    }
    Ok(vf(g))
}
/// `_kerntan(t, X, Z, ell, kind)`: the change of `_kern(X, Z, ell, kind)` as ell changes by t
pub fn b_kerntan(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_kerntan", a, 5, 5)?;
    let c = two(it, &a[1..])?;
    let t = match &a[0] {
        Value::Float(t) => vec![*t],
        v => floats(it, v)?.to_vec(),
    };
    if t.len() != c.ell.len() {
        return Err(it.err("DimensionMismatch: _kerntan"));
    }
    let n = c.x.n;
    let mut out = vec![0.0; n * c.z.n];
    par::chunks(&mut out, n * TILE, |b, out| {
        let mut sq = vec![0.0; n];
        for (j, out) in out.chunks_exact_mut(n).enumerate() {
            let j = b * TILE + j;
            column(c.kind, &c.x, 0, n, &c.z, j, true, out);
            sq.fill(0.0);
            for d in 0..c.x.p {
                let e = if c.ell.len() == 1 { 0 } else { d };
                let z = c.z.x[d * c.z.n + j];
                sq.iter_mut().zip(c.x.col(d, 0, n)).for_each(|(s, x)| *s -= 2.0 * t[e] / c.ell[e] * (x - z) * (x - z));
            }
            out.iter_mut().zip(&sq).for_each(|(o, s)| *o *= s);
        }
    });
    Ok(Value::arr(Array { dims: vec![n, c.z.n], data: ArrData::F64(out) }))
}
