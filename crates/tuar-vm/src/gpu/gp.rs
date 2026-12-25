//! The matrices of a Gaussian process on the GPU (`GP(gpu = true)`): `Matrix` of gp.rs, whose
//! likelihood, search for the mode and maximisation are the same code for both.
//!
//! Matrices are n × n, and only the lower triangle is ever filled or read. An evaluation sends the
//! scaled rows and a few vectors, and fetches vectors: the matrices stay on the device.
use super::cuda::{Cuda, KArg, Mem};
use super::{KSLOPE, KVALUE};
use crate::gp::{Matrix, Points, Slopes, Tiles, TILE};
use std::rc::Rc;

pub struct Dense {
    c: Rc<Cuda>,
    n: usize,
    m: Rc<Mem>,
}

/// Threads of a block: each block does one column, its threads every `THREADS`-th row
const THREADS: usize = 128;
/// r² between rows a of x and b of z, and the s that `KVALUE` and `KSLOPE` use
const DISTANCE: &str = "double r2 = 0;
for (int d = 0; d < p; d++) { double e = x[a + d * n] - z[b + d * m]; r2 += e * e; }
double s = sqrt((n4 == 1 ? 5.0 : n4 == 2 ? 3.0 : 1.0) * r2);
";
/// The sum of every thread's `t`, for the block
const TOTAL: &str = "__shared__ double sh[128];
sh[h] = t;
for (int w = 64; w > 0; w /= 2) { __syncthreads(); if (h < w) sh[h] += sh[h + w]; }
if (h == 0) out[blockIdx.x] = sh[0];
}
";
fn kernel(args: &str, parts: &[&str]) -> String {
    format!("extern \"C\" __global__ void k({args}) {{\nint h = threadIdx.x;\n{}", parts.concat())
}
fn i(x: usize) -> KArg {
    KArg::I(x as i64)
}
fn p(m: &Mem) -> KArg {
    KArg::Ptr(m.ptr)
}

impl Dense {
    /// The factor `t` on the device
    fn of(c: &Rc<Cuda>, t: &Tiles) -> Result<Dense, String> {
        let n = t.n;
        let mut x = vec![0.0; n * n];
        crate::par::chunks(&mut x, n * TILE, |j, x| {
            for (c, x) in x.chunks_exact_mut(n).enumerate() {
                for i in j..t.k {
                    let r = t.size(i);
                    x[i * TILE..i * TILE + r].copy_from_slice(&t.at(i, j)[c * r..(c + 1) * r]);
                }
            }
        });
        Ok(Dense { c: c.clone(), n, m: c.upload(&x)? })
    }
    fn solve(&self, trans: bool, b: &mut Vec<f64>) -> Result<(), String> {
        let x = self.c.upload(b)?;
        self.c.trsv_in(trans, self.n, self.m.ptr, x.ptr)?;
        *b = self.c.download(x.ptr, self.n)?;
        Ok(())
    }
}
impl Matrix for Dense {
    type On = Rc<Cuda>;
    fn cov(c: &Rc<Cuda>, pts: &Points, kind: i64, sd2: f64) -> Result<Dense, String> {
        let n = pts.n;
        let x = c.upload(&pts.x)?;
        let out = c.alloc(n * n)?;
        let src = kernel(
            "double* out, const double* x, long long n, long long p, long long n4, double sd2",
            &["const double* z = x;\nlong long m = n;\nint b = blockIdx.x;\nfor (int a = b + h; a < n; a += blockDim.x) {\n", DISTANCE, "out[a + b * n] = sd2 * (", KVALUE, ") + 1;\n}\n}\n"],
        );
        c.run(&src, &[p(&out), p(&x), i(n), i(pts.p), KArg::I(kind), KArg::F(sd2)], n, THREADS)?;
        Ok(Dense { c: c.clone(), n, m: out })
    }
    fn factor(&self, sw: &[f64]) -> Result<Option<Dense>, String> {
        let (c, n) = (&self.c, self.n);
        let (s, out) = (c.upload(sw)?, c.alloc(n * n)?);
        let src = kernel(
            "double* out, const double* k, const double* s, long long n",
            &["int b = blockIdx.x;\nfor (int a = b + h; a < n; a += blockDim.x) out[a + b * n] = s[a] * s[b] * k[a + b * n] + (a == b ? 1.0 : 0.0);\n}\n"],
        );
        c.run(&src, &[p(&out), p(&self.m), p(&s), i(n)], n, THREADS)?;
        Ok(c.potrf_in(n, out.ptr)?.then(|| Dense { c: c.clone(), n, m: out }))
    }
    fn times(&self, v: &[f64]) -> Result<Vec<f64>, String> {
        let x = self.c.upload(v)?;
        let y = self.c.symv(self.n, self.m.ptr, x.ptr)?;
        self.c.download(y.ptr, self.n)
    }
    fn forward(&self, b: &mut Vec<f64>) -> Result<(), String> {
        self.solve(false, b)
    }
    fn backward(&self, b: &mut Vec<f64>) -> Result<(), String> {
        self.solve(true, b)
    }
    fn inverse(&self) -> Result<Dense, String> {
        let (c, n) = (&self.c, self.n);
        let w = c.zeros(n * n)?;
        let src = kernel("double* out, long long n", &["long long a = (long long)blockIdx.x * blockDim.x + h;\nif (a < n) out[a * (n + 1)] = 1;\n}\n"]);
        c.run(&src, &[p(&w), i(n)], n.div_ceil(THREADS), THREADS)?;
        c.trsm_in(false, n, n, self.m.ptr, w.ptr)?;
        Ok(Dense { c: c.clone(), n, m: c.syrk(n, n, w.ptr)? })
    }
    fn diag(&self) -> Result<Vec<f64>, String> {
        let (c, n) = (&self.c, self.n);
        let out = c.alloc(n)?;
        let src = kernel("double* out, const double* x, long long n", &["long long a = (long long)blockIdx.x * blockDim.x + h;\nif (a < n) out[a] = x[a * (n + 1)];\n}\n"]);
        c.run(&src, &[p(&out), p(&self.m), i(n)], n.div_ceil(THREADS), THREADS)?;
        c.download(out.ptr, n)
    }
    fn slopes(self, s: &Slopes) -> Result<(Vec<f64>, f64), String> {
        let (c, n, cols) = (&self.c, self.n, s.pts.p);
        let vector = |f: &dyn Fn(&(f64, f64)) -> f64| if s.moved.is_empty() { c.zeros(n) } else { c.upload(&s.moved.iter().map(f).collect::<Vec<f64>>()) };
        let (u, v) = (vector(&|m| m.0)?, vector(&|m| m.1)?);
        let (x, al, sw, out) = (c.upload(&s.pts.x)?, c.upload(s.alpha)?, c.upload(s.sw)?, c.alloc(n * cols)?);
        // Σ M ∘ k by columns, M ∘ k' in place of the matrix (a pair of rows counts twice)
        let src = kernel(
            "double* out, double* r, const double* x, const double* al, const double* sw, const double* u, const double* v, long long n, long long p, long long n4",
            &["const double* z = x;\nlong long m = n;\nint b = blockIdx.x;\ndouble t = 0;\nfor (int a = b + h; a < n; a += blockDim.x) {\n", DISTANCE,
              "double w = (a == b ? 0.5 : 1.0) * (al[a] * al[b] - sw[a] * sw[b] * r[a + b * n] + u[a] * v[b] + u[b] * v[a]);\nt += w * (", KVALUE, ");\nr[a + b * n] = w * (", KSLOPE, ");\n}\n", TOTAL],
        );
        c.run(&src, &[p(&out), p(&self.m), p(&x), p(&al), p(&sw), p(&u), p(&v), i(n), i(cols), KArg::I(s.kernel)], n, THREADS)?;
        let k = c.download(out.ptr, n)?.iter().sum();
        // then Σ of that times (x - x')² by columns, for each column of x
        let src = kernel(
            "double* out, const double* r, const double* x, long long n",
            &["int b = blockIdx.x % n;\nx += blockIdx.x / n * n;\ndouble t = 0;\nfor (int a = b + h; a < n; a += blockDim.x) { double e = x[a] - x[b]; t += r[a + b * n] * e * e; }\n", TOTAL],
        );
        c.run(&src, &[p(&out), p(&self.m), p(&x), i(n)], n * cols, THREADS)?;
        Ok((c.download(out.ptr, n * cols)?.chunks_exact(n).map(|g| g.iter().sum()).collect(), k))
    }
    fn tiles(self) -> Result<Tiles, String> {
        let n = self.n;
        let x = self.c.download(self.m.ptr, n * n)?;
        drop(self);
        Ok(Tiles::build(n, |i, j| {
            let (r, s) = (Tiles::len(n, i), Tiles::len(n, j));
            let mut t = Vec::with_capacity(r * s);
            for c in 0..s {
                let from = (j * TILE + c) * n + i * TILE;
                t.extend_from_slice(&x[from..from + r]);
                if i == j {
                    t[c * r..c * r + c].fill(0.0);
                }
            }
            t
        }))
    }
}

/// `_gp_predict` there: the mean of the process at the rows of `z`, and its variance, or covariance
/// if `full`.
#[allow(clippy::too_many_arguments)]
pub fn predict(c: &Rc<Cuda>, l: &Tiles, x: &Points, z: &Points, kind: i64, sd2: f64, alpha: &[f64], sw: &[f64], full: bool) -> Result<(Vec<f64>, Vec<f64>), String> {
    const SOME: usize = 2048;
    let (n, rows) = (x.n, z.n);
    let l = Dense::of(c, l)?;
    let (px, pz, al, sw) = (c.upload(&x.x)?, c.upload(&z.x)?, c.upload(alpha)?, c.upload(sw)?);
    let (mut mean, mut var) = (Vec::with_capacity(rows), vec![]);
    let some = if full { rows } else { SOME.min(rows) };
    let (v, out) = (c.alloc(n * some)?, c.alloc(some)?);
    for from in (0..rows).step_by(some) {
        let m = some.min(rows - from);
        // the means, and √W K(X, Z)
        let src = kernel(
            "double* out, double* v, const double* x, const double* z, const double* al, const double* sw, long long n, long long m, long long from, long long p, long long n4, double sd2",
            &["long long b = blockIdx.x + from;\ndouble t = 0;\nfor (int a = h; a < n; a += blockDim.x) {\n", DISTANCE, "double w = sd2 * (", KVALUE, ") + 1;\nt += w * al[a];\nv[a + blockIdx.x * n] = w * sw[a];\n}\n", TOTAL],
        );
        c.run(&src, &[p(&out), p(&v), p(&px), p(&pz), p(&al), p(&sw), i(n), i(rows), i(from), i(x.p), KArg::I(kind), KArg::F(sd2)], m, THREADS)?;
        mean.extend(c.download(out.ptr, m)?);
        c.trsm_in(false, n, m, l.m.ptr, v.ptr)?;
        if !full {
            let src = kernel("double* out, const double* v, long long n", &["double t = 0;\nfor (int a = h; a < n; a += blockDim.x) { double e = v[a + blockIdx.x * n]; t += e * e; }\n", TOTAL]);
            c.run(&src, &[p(&out), p(&v), i(n)], m, THREADS)?;
            var.extend(c.download(out.ptr, m)?.iter().map(|s| (sd2 + 1.0 - s).max(0.0)));
        }
    }
    if full {
        let (k, s) = (Dense::cov(c, z, kind, sd2)?, c.syrk(rows, n, v.ptr)?);
        let src = kernel("double* k, const double* s, long long n", &["int b = blockIdx.x;\nfor (int a = b + h; a < n; a += blockDim.x) k[a + b * n] -= s[a + b * n];\n}\n"]);
        c.run(&src, &[p(&k.m), p(&s), i(rows)], rows, THREADS)?;
        var = c.download(k.m.ptr, rows * rows)?;
        for b in 0..rows {
            for a in 0..b {
                var[a + b * rows] = var[b + a * rows];
            }
        }
    }
    Ok((mean, var))
}
