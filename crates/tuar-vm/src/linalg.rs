//! Dense linear algebra on Float64 matrices, via faer (pure Rust; no BLAS/LAPACK).
//!
//! These are the numerical kernels. The factorization objects (`Cholesky`, `LU`, `QR`, `Eigen`,
//! `SVD`), `I` and the functions built on them are Tuar code in `stdlib/linalg.tuar`.
//!
//! Results agree with Julia's (OpenBLAS/LAPACK) to rounding, not bit for bit.
use crate::builtins::{f64s, nargs, no_method, to_f64};
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R};
use crate::value::*;
use faer::linalg::solvers::{DenseSolveCore, Solve, SolveLstsq};
use faer::{Accum, Mat, MatRef, Par, Side};
use std::borrow::Cow;

/// A column-major Float64 matrix (borrowing the array's buffer when it is Float64).
pub struct M<'a> {
    pub m: usize,
    pub n: usize,
    pub d: Cow<'a, [f64]>,
}

impl M<'_> {
    fn view(&self) -> MatRef<'_, f64> {
        MatRef::from_column_major_slice(&self.d, self.m, self.n)
    }
    fn at(&self, i: usize, j: usize) -> f64 {
        self.d[i + j * self.m]
    }
    fn from_faer(a: MatRef<'_, f64>) -> M<'static> {
        let (m, n) = (a.nrows(), a.ncols());
        let mut d = Vec::with_capacity(m * n);
        for j in 0..n {
            match a.col(j).try_as_col_major() {
                Some(c) => d.extend_from_slice(c.as_slice()),
                None => d.extend((0..m).map(|i| a[(i, j)])),
            }
        }
        M { m, n, d: Cow::Owned(d) }
    }
    fn value(self) -> Value {
        Value::arr(Array { dims: vec![self.m, self.n], data: ArrData::F64(self.d.into_owned()) })
    }
}

fn vec_value(v: impl Into<Vec<f64>>) -> Value {
    Value::arr(Array::vec_f64(v.into()))
}

/// A matrix argument (a vector is an n×1 matrix); `vector` says whether it was a vector.
pub fn mat<'v>(it: &mut Interp, name: &str, v: &'v Value) -> Result<(M<'v>, bool), Ctrl> {
    let dims = match v {
        Value::Arr(a) => a.dims.clone(),
        Value::Range(r) => vec![r.len()],
        _ => return Err(no_method(it, name, std::slice::from_ref(v))),
    };
    let d: Cow<'v, [f64]> = match v {
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Cow::Borrowed(d.as_slice()),
            _ => Cow::Owned(f64s(it, v)?),
        },
        _ => Cow::Owned(f64s(it, v)?),
    };
    match dims[..] {
        [m] => Ok((M { m, n: 1, d }, true)),
        [m, n] => Ok((M { m, n, d }, false)),
        _ => Err(it.err(format!("{name}: expected a vector or a matrix"))),
    }
}

fn square<'v>(it: &mut Interp, name: &str, v: &'v Value) -> Result<M<'v>, Ctrl> {
    let (a, isvec) = mat(it, name, v)?;
    if isvec && a.m != 1 || a.m != a.n {
        return Err(it.err(format!("DimensionMismatch: matrix is not square: dimensions are ({}, {})", a.m, a.n)));
    }
    Ok(a)
}

fn matmul_into(a: MatRef<'_, f64>, b: MatRef<'_, f64>) -> Mat<f64> {
    let mut c = Mat::<f64>::zeros(a.nrows(), b.ncols());
    faer::linalg::matmul::matmul(c.as_mut(), Accum::Replace, a, b, 1.0, Par::Seq);
    c
}

/// `x * y` for vectors and matrices (an Int64 product stays Int64, as in Julia).
pub fn matmul(it: &mut Interp, x: &Value, y: &Value) -> R {
    let (a, xv) = mat(it, "*", x)?;
    let (b, yv) = mat(it, "*", y)?;
    if a.n != b.m || (xv && yv) {
        let dims = |m: &M, v: bool| if v { format!("({},)", m.m) } else { format!("({}, {})", m.m, m.n) };
        if xv && yv {
            return Err(no_method(it, "*", &[x.clone(), y.clone()]));
        }
        return Err(it.err(format!("DimensionMismatch: matrix A has dimensions {}, matrix B has dimensions {}", dims(&a, xv), dims(&b, yv))));
    }
    let ints = |v: &Value| matches!(v, Value::Arr(a) if matches!(a.data, ArrData::I64(_)));
    let dims = if yv { vec![a.m] } else { vec![a.m, b.n] };
    if ints(x) && ints(y) {
        let (Value::Arr(p), Value::Arr(q)) = (x, y) else { unreachable!() };
        let (ArrData::I64(p), ArrData::I64(q)) = (&p.data, &q.data) else { unreachable!() };
        let mut c = vec![0i64; a.m * b.n];
        for j in 0..b.n {
            for k in 0..a.n {
                let bkj = q[k + j * b.m];
                for i in 0..a.m {
                    c[i + j * a.m] = c[i + j * a.m].wrapping_add(p[i + k * a.m].wrapping_mul(bkj));
                }
            }
        }
        return Ok(Value::arr(Array { dims, data: ArrData::I64(c) }));
    }
    // a diagonal factor (`Diagonal(σ) * A`, `A * Diagonal(σ)`; `Diagonal` makes a dense matrix)
    // scales rows or columns instead: O(n²), not O(n³). The check stops at the first non-zero
    // off the diagonal, so it costs nothing on a dense matrix.
    if a.m == a.n && a.m > 1 && is_diagonal(&a) {
        let mut c = b.d.into_owned();
        for j in 0..b.n {
            for i in 0..b.m {
                c[i + j * b.m] *= a.at(i, i);
            }
        }
        return Ok(Value::arr(Array { dims, data: ArrData::F64(c) }));
    }
    if !yv && b.m == b.n && b.m > 1 && is_diagonal(&b) {
        let mut c = a.d.into_owned();
        for j in 0..a.n {
            let s = b.at(j, j);
            for i in 0..a.m {
                c[i + j * a.m] *= s;
            }
        }
        return Ok(Value::arr(Array { dims, data: ArrData::F64(c) }));
    }
    let c = M::from_faer(matmul_into(a.view(), b.view()).as_ref());
    Ok(Value::arr(Array { dims, data: ArrData::F64(c.d.into_owned()) }))
}

/// Is the square matrix diagonal (every entry off the diagonal zero)?
fn is_diagonal(a: &M) -> bool {
    (0..a.n).all(|j| (0..a.m).all(|i| i == j || a.at(i, j) == 0.0))
}

/// The outer product of two vectors, used by the matrix-vector pullback.
pub fn b_outer(it: &mut Interp, args: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "_outer", args, 2, 2)?;
    let (a, av) = mat(it, "_outer", &args[0])?;
    let (b, bv) = mat(it, "_outer", &args[1])?;
    if !av || !bv {
        return Err(no_method(it, "_outer", args));
    }
    let mut data = Vec::with_capacity(a.m * b.m);
    for &y in b.d.iter() {
        data.extend(a.d.iter().map(|&x| x * y));
    }
    Ok(Value::arr(Array { dims: vec![a.m, b.m], data: ArrData::F64(data) }))
}

/// x' * y (both vectors) computed as a 1-element array: the scalar, as Julia.
fn scalar_if_row_vec(x: &Value, y: &Value, r: Value) -> Value {
    let vec = |v: &Value| matches!(v, Value::Arr(a) if a.dims.len() == 1);
    match &r {
        Value::Arr(a) if vec(x) && vec(y) && a.len() == 1 => a.get(0),
        _ => r,
    }
}

/// `_tmul(A, B, C...)` = `A' * B * C ...` (what such products, `X'X` and `x'y` lower to):
/// A' is never formed, and a vector's adjoint is a row vector, so `x'y` and `x'A*x` are scalars.
pub fn b_tmul(it: &mut Interp, args: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    let numeric = |v: &Value| matches!(v, Value::Arr(a) if matches!(a.data, ArrData::F64(_) | ArrData::I64(_)) && a.dims.len() <= 2);
    let is_vec = |v: &Value| matches!(v, Value::Arr(a) if a.dims.len() == 1);
    let all_float = |vs: &[Value]| vs.iter().all(|v| matches!(v, Value::Arr(a) if matches!(a.data, ArrData::F64(_))));
    let rest: Vec<Value> = args.split_off(2.min(args.len()));
    let (a, b) = (args[0].clone(), args[1].clone());
    let fid = it.builtin_fid("*");
    let int = |v: &Value| matches!(v, Value::Arr(a) if matches!(a.data, ArrData::I64(_)));
    let mut acc = if is_vec(&a) && numeric(&b) && !(int(&a) && int(&b)) {
        // row vector a' times b
        let (av, _) = mat(it, "*", &a)?;
        let (bm, bv) = mat(it, "*", &b)?;
        if av.m != bm.m {
            return Err(it.err(format!("DimensionMismatch: first array has length {} which does not match the length of the second, {}", av.m, bm.m)));
        }
        if bv {
            Value::Float(av.d.iter().zip(bm.d.iter()).map(|(x, y)| x * y).sum())
        } else {
            let r = M::from_faer(matmul_into(bm.view().transpose(), av.view()).as_ref());
            Value::arr(Array { dims: vec![1, r.m], data: ArrData::F64(r.d.into_owned()) })
        }
    } else if numeric(&a) && numeric(&b) && all_float(&[a.clone()]) | all_float(&[b.clone()]) {
        let (am, _) = mat(it, "*", &a)?;
        let (bm, bv) = mat(it, "*", &b)?;
        if am.m != bm.m {
            return Err(it.err(format!("DimensionMismatch: matrix A has dimensions ({}, {}), matrix B has dimensions ({}, {})", am.n, am.m, bm.m, bm.n)));
        }
        let c = M::from_faer(matmul_into(am.view().transpose(), bm.view()).as_ref());
        let dims = if bv { vec![c.m] } else { vec![c.m, c.n] };
        Value::arr(Array { dims, data: ArrData::F64(c.d.into_owned()) })
    } else {
        // Int matrices, user types: adjoint, then *
        let at = it.call_global("adjoint", &mut vec![a.clone()])?;
        let r = it.call_fid(fid, &mut vec![at, b.clone()], &[], None)?;
        scalar_if_row_vec(&a, &b, r)
    };
    for x in rest {
        // a row (1×n) times a vector is a scalar, as Julia's adjoint-vector
        let row = matches!(&acc, Value::Arr(r) if r.dims.len() == 2 && r.dims[0] == 1) && is_vec(&args[0]);
        let r = it.call_fid(fid, &mut vec![acc, x.clone()], &[], None)?;
        acc = if row && is_vec(&x) { scalar_if_row_vec(&args[0], &x, r) } else { r };
    }
    Ok(acc)
}

/// Raise the exception struct `name(info)` with message `msg` (as Julia's `showerror`).
fn exception(it: &Interp, name: &str, info: i64, msg: String) -> Ctrl {
    let mut c = it.err(msg);
    if let (Ctrl::Err(e), Some(Value::Type(t))) = (&mut c, it.global_value(name)) {
        if let Type::Struct(def) = **t {
            e.value = Some(Value::Struct(std::rc::Rc::new(StructVal { def, fields: vec![Value::Int(info)] })));
        }
    }
    c
}

fn singular(it: &Interp, k: usize) -> Ctrl {
    exception(it, "SingularException", k as i64, format!("SingularException({k})"))
}

fn posdef(it: &Interp, k: i64) -> Ctrl {
    let what = if k < 0 { "Hermitian" } else { "positive definite" };
    exception(it, "PosDefException", k, format!("PosDefException: matrix is not {what}; Factorization failed."))
}

/// First zero on the diagonal of U (1-based), as LAPACK's `info`.
fn zero_pivot(u: MatRef<'_, f64>) -> Option<usize> {
    (0..u.nrows().min(u.ncols())).find(|&k| u[(k, k)] == 0.0).map(|k| k + 1)
}

fn is_triu(a: &M) -> bool {
    (0..a.n).all(|j| (j + 1..a.m).all(|i| a.at(i, j) == 0.0))
}

fn is_tril(a: &M) -> bool {
    (0..a.n).all(|j| (0..j.min(a.m)).all(|i| a.at(i, j) == 0.0))
}

fn is_symmetric(a: &M) -> bool {
    a.m == a.n && (0..a.n).all(|j| (j + 1..a.m).all(|i| a.at(i, j) == a.at(j, i)))
}

/// Solve `A x = B` for square A: triangular solves when A is triangular (as Julia), else LU.
fn solve_square(it: &Interp, a: &M, b: &M) -> Result<M<'static>, Ctrl> {
    let mut x = Mat::<f64>::from_fn(b.m, b.n, |i, j| b.at(i, j));
    if is_triu(a) || is_tril(a) {
        if let Some(k) = (0..a.n).find(|&k| a.at(k, k) == 0.0) {
            return Err(singular(it, k + 1));
        }
        if is_triu(a) {
            faer::linalg::triangular_solve::solve_upper_triangular_in_place(a.view(), x.as_mut(), Par::Seq);
        } else {
            faer::linalg::triangular_solve::solve_lower_triangular_in_place(a.view(), x.as_mut(), Par::Seq);
        }
        return Ok(M::from_faer(x.as_ref()));
    }
    let lu = a.view().partial_piv_lu();
    if let Some(k) = zero_pivot(lu.U()) {
        return Err(singular(it, k));
    }
    lu.solve_in_place(x.as_mut());
    Ok(M::from_faer(x.as_ref()))
}

/// `A \ B`: square systems by LU (or triangular substitution), others by least squares
/// (column-pivoted QR), as Julia.
pub fn b_ldiv(it: &mut Interp, args: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "\\", args, 2, 2)?;
    if let Some(s) = args[0].as_f64().filter(|_| !matches!(args[0], Value::Arr(_))) {
        // scalar \ x == x / scalar
        let y = args[1].clone();
        let fid = it.builtin_fid("/");
        return it.call_fid(fid, &mut vec![y, Value::Float(s)], &[], None);
    }
    let (a, _) = mat(it, "\\", &args[0])?;
    let (b, bvec) = mat(it, "\\", &args[1])?;
    if a.m != b.m {
        return Err(it.err(format!("DimensionMismatch: arguments must have the same number of rows")));
    }
    let x = if a.m == a.n {
        solve_square(it, &a, &b)?
    } else {
        let qr = a.view().col_piv_qr();
        let mut x = Mat::<f64>::from_fn(b.m, b.n, |i, j| b.at(i, j));
        qr.solve_lstsq_in_place(x.as_mut());
        M::from_faer(x.as_ref().subrows(0, a.n))
    };
    Ok(if bvec { vec_value(x.d) } else { x.value() })
}

/// `A / B = (B' \ A')'`
pub fn rdiv(it: &mut Interp, x: &Value, y: &Value) -> R {
    let (a, _) = mat(it, "/", x)?;
    let (b, _) = mat(it, "/", y)?;
    let at = transpose(&a);
    let bt = transpose(&b);
    let r = b_ldiv(it, &mut vec![bt.value(), at.value()], &[])?;
    let (r, _) = mat(it, "/", &r)?;
    Ok(transpose(&r).value())
}

fn transpose(a: &M) -> M<'static> {
    let mut d = Vec::with_capacity(a.m * a.n);
    for i in 0..a.m {
        for j in 0..a.n {
            d.push(a.at(i, j));
        }
    }
    M { m: a.n, n: a.m, d: d.into() }
}

pub fn inv(it: &mut Interp, v: &Value) -> R {
    let a = square(it, "inv", v)?;
    let lu = a.view().partial_piv_lu();
    if let Some(k) = zero_pivot(lu.U()) {
        return Err(singular(it, k));
    }
    Ok(M::from_faer(lu.inverse().as_ref()).value())
}

/// log|det A| and the sign of det A, from LU.
fn logabsdet_m(a: &M) -> (f64, f64) {
    if a.n == 0 {
        return (0.0, 1.0);
    }
    let lu = a.view().partial_piv_lu();
    let u = lu.U();
    let (fwd, _) = lu.P().arrays();
    // sign of the permutation: count cycles
    let mut seen = vec![false; a.n];
    let mut sign = 1.0;
    for s in 0..a.n {
        if !seen[s] {
            let mut len = 0;
            let mut k = s;
            while !seen[k] {
                seen[k] = true;
                k = fwd[k];
                len += 1;
            }
            if len % 2 == 0 {
                sign = -sign;
            }
        }
    }
    let mut l = 0.0;
    for k in 0..a.n {
        let d = u[(k, k)];
        if d < 0.0 {
            sign = -sign;
        }
        l += d.abs().ln();
    }
    (l, sign)
}

pub fn b_det(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "det", a, 1, 1)?;
    if let Some(x) = a[0].as_f64().filter(|_| !matches!(a[0], Value::Arr(_))) {
        return Ok(Value::Float(x));
    }
    let m = square(it, "det", &a[0])?;
    if m.n == 0 {
        return Ok(Value::Float(1.0));
    }
    // triangular: product of the diagonal (as Julia)
    if is_triu(&m) || is_tril(&m) {
        return Ok(Value::Float((0..m.n).map(|k| m.at(k, k)).product()));
    }
    let lu = m.view().partial_piv_lu();
    let (fwd, _) = lu.P().arrays();
    let mut seen = vec![false; m.n];
    let mut det = 1.0;
    for s in 0..m.n {
        if !seen[s] {
            let mut len = 0;
            let mut k = s;
            while !seen[k] {
                seen[k] = true;
                k = fwd[k];
                len += 1;
            }
            if len % 2 == 0 {
                det = -det;
            }
        }
    }
    for k in 0..m.n {
        det *= lu.U()[(k, k)];
    }
    Ok(Value::Float(det))
}

pub fn b_logabsdet(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "logabsdet", a, 1, 1)?;
    let m = square(it, "logabsdet", &a[0])?;
    let (l, s) = logabsdet_m(&m);
    Ok(Value::tuple(vec![Value::Float(l), Value::Float(s)]))
}

pub fn b_logdet(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "logdet", a, 1, 1)?;
    let m = square(it, "logdet", &a[0])?;
    let (l, s) = logabsdet_m(&m);
    if s < 0.0 {
        return Err(it.err("DomainError with -1.0:\nlogdet: the determinant is negative"));
    }
    Ok(Value::Float(l))
}

/// `_chol(A)` → (U, L); PosDefException as Julia.
pub fn b_chol(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "cholesky", a, 1, 1)?;
    let m = square(it, "cholesky", &a[0])?;
    if !is_symmetric(&m) {
        return Err(posdef(it, -1));
    }
    match m.view().llt(Side::Upper) {
        Ok(c) => {
            let l = M::from_faer(c.L());
            let u = transpose(&l);
            Ok(Value::tuple(vec![u.value(), l.value()]))
        }
        Err(faer::linalg::cholesky::llt::factor::LltError::NonPositivePivot { index }) => Err(posdef(it, index as i64 + 1)),
    }
}

/// `_lu(A)` → (L, U, p) with A[p, :] == L * U; SingularException as Julia (check=true).
pub fn b_lu(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "lu", a, 1, 2)?;
    let check = !matches!(a.get(1), Some(Value::Bool(false)));
    let m = square(it, "lu", &a[0])?;
    let lu = m.view().partial_piv_lu();
    if check {
        if let Some(k) = zero_pivot(lu.U()) {
            return Err(singular(it, k));
        }
    }
    let (fwd, _) = lu.P().arrays();
    let p: Vec<i64> = fwd.iter().map(|k| *k as i64 + 1).collect();
    Ok(Value::tuple(vec![M::from_faer(lu.L()).value(), M::from_faer(lu.U()).value(), Value::arr(Array::vec_i64(p))]))
}

/// `_qr(A)` → (Q thin, R) with the signs LAPACK's Householder QR gives.
pub fn b_qr(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "qr", a, 1, 1)?;
    let (m, _) = mat(it, "qr", &a[0])?;
    let qr = m.view().qr();
    let q = M::from_faer(qr.compute_thin_Q().as_ref());
    let r = M::from_faer(qr.thin_R());
    Ok(Value::tuple(vec![q.value(), r.value()]))
}

/// `_eigen(A, vectors)` → (values, vectors or nothing). Symmetric matrices use the symmetric
/// solver (ascending values); others the general one, sorted by value as Julia.
pub fn b_eigen(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "eigen", a, 1, 2)?;
    let want = !matches!(a.get(1), Some(Value::Bool(false)));
    let m = square(it, "eigen", &a[0])?;
    let fail = |it: &Interp| it.err("LAPACKException: eigenvalue computation did not converge");
    if is_symmetric(&m) {
        let e = m.view().self_adjoint_eigen(Side::Lower).map_err(|_| fail(it))?;
        let vals: Vec<f64> = (0..m.n).map(|k| e.S()[k]).collect();
        let vecs = if want { M::from_faer(e.U()).value() } else { Value::Nothing };
        return Ok(Value::tuple(vec![vec_value(vals), vecs]));
    }
    let e = m.view().eigen().map_err(|_| fail(it))?;
    let n = m.n;
    let s = e.S();
    if (0..n).any(|k| s[k].im != 0.0) {
        return Err(it.err("eigen: the matrix has complex eigenvalues (Tuar has no complex numbers yet)"));
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| s[i].re.total_cmp(&s[j].re));
    let vals: Vec<f64> = order.iter().map(|&k| s[k].re).collect();
    let vecs = if want {
        let u = e.U();
        let mut d = Vec::with_capacity(n * n);
        for &k in &order {
            // unit norm, as LAPACK
            let nrm = (0..n).map(|i| u[(i, k)].re * u[(i, k)].re).sum::<f64>().sqrt();
            d.extend((0..n).map(|i| u[(i, k)].re / nrm));
        }
        M { m: n, n, d: d.into() }.value()
    } else {
        Value::Nothing
    };
    Ok(Value::tuple(vec![vec_value(vals), vecs]))
}

/// `_svd(A)` → (U, S, V) (thin), singular values in decreasing order.
pub fn b_svd(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "svd", a, 1, 1)?;
    let (m, _) = mat(it, "svd", &a[0])?;
    let s = m.view().thin_svd().map_err(|_| it.err("LAPACKException: SVD did not converge"))?;
    let k = m.m.min(m.n);
    let vals: Vec<f64> = (0..k).map(|i| s.S()[i]).collect();
    Ok(Value::tuple(vec![M::from_faer(s.U()).value(), vec_value(vals), M::from_faer(s.V()).value()]))
}

pub fn b_svdvals(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "svdvals", a, 1, 1)?;
    let (m, _) = mat(it, "svdvals", &a[0])?;
    let s = m.view().singular_values().map_err(|_| it.err("LAPACKException: SVD did not converge"))?;
    Ok(vec_value(s))
}

pub fn b_tr(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "tr", a, 1, 1)?;
    let is_int = matches!(&a[0], Value::Arr(x) if matches!(x.data, ArrData::I64(_)));
    let m = square(it, "tr", &a[0])?;
    let t: f64 = (0..m.n).map(|k| m.at(k, k)).sum();
    Ok(if is_int { Value::Int(t as i64) } else { Value::Float(t) })
}

/// `diag(A[, k])`
pub fn b_diag(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "diag", a, 1, 2)?;
    let k = match a.get(1) {
        Some(v) => crate::builtins::to_i64(it, v)?,
        None => 0,
    };
    let Value::Arr(x) = &a[0] else { return Err(no_method(it, "diag", a)) };
    if x.dims.len() != 2 {
        return Err(no_method(it, "diag", a));
    }
    let (m, n) = (x.dims[0] as i64, x.dims[1] as i64);
    let (i0, j0) = if k >= 0 { (0, k) } else { (-k, 0) };
    let len = (m - i0).min(n - j0).max(0);
    let vals: Vec<Value> = (0..len).map(|t| x.get(((i0 + t) + (j0 + t) * m) as usize)).collect();
    let data = match &x.data {
        ArrData::F64(_) => ArrData::F64(vals.iter().map(|v| v.as_f64().unwrap()).collect()),
        ArrData::I64(_) => ArrData::I64(vals.iter().map(|v| v.as_i64().unwrap()).collect()),
        ArrData::Bool(_) => ArrData::Bool(vals.iter().map(|v| matches!(v, Value::Bool(true))).collect()),
        ArrData::Any(d) => ArrData::Any(d.with(vals)),
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    };
    Ok(Value::arr(Array { dims: vec![uz(len)], data }))
}

/// `diagm(v)`: square matrix with v on the diagonal.
pub fn b_diagm(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "diagm", a, 1, 1)?;
    let Value::Arr(x) = &a[0] else { return Err(no_method(it, "diagm", a)) };
    let n = x.len();
    let data = match &x.data {
        ArrData::I64(v) => {
            let mut d = vec![0i64; n * n];
            for (k, e) in v.iter().enumerate() {
                d[k * (n + 1)] = *e;
            }
            ArrData::I64(d)
        }
        _ => {
            let v = f64s(it, &a[0])?;
            let mut d = vec![0.0; n * n];
            for (k, e) in v.iter().enumerate() {
                d[k * (n + 1)] = *e;
            }
            ArrData::F64(d)
        }
    };
    Ok(Value::arr(Array { dims: vec![n, n], data }))
}

/// `triu(A[, k])`, `tril(A[, k])`
fn tri(it: &mut Interp, a: &mut Vec<Value>, upper: bool) -> R {
    let name = if upper { "triu" } else { "tril" };
    nargs(it, name, a, 1, 2)?;
    let k = match a.get(1) {
        Some(v) => crate::builtins::to_i64(it, v)?,
        None => 0,
    };
    let Value::Arr(x) = &a[0] else { return Err(no_method(it, name, a)) };
    if x.dims.len() != 2 {
        return Err(no_method(it, name, a));
    }
    let m = x.dims[0];
    let keep = |i: usize, j: usize| if upper { j as i64 - i as i64 >= k } else { j as i64 - i as i64 <= k };
    let mut y = (**x).clone();
    for idx in 0..y.len() {
        let (i, j) = (idx % m, idx / m);
        if !keep(i, j) {
            match &mut y.data {
                ArrData::F64(d) => d[idx] = 0.0,
                ArrData::I64(d) => d[idx] = 0,
                ArrData::Bool(d) => d[idx] = false,
                ArrData::Any(d) => d[idx] = Value::Int(0),
                ArrData::Gpu(_) => unreachable!("an array on the GPU"),
            }
        }
    }
    Ok(Value::arr(y))
}

pub fn b_triu(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    tri(it, a, true)
}
pub fn b_tril(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    tri(it, a, false)
}

pub fn b_issymmetric(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "issymmetric", a, 1, 1)?;
    if a[0].as_f64().is_some() && !matches!(a[0], Value::Arr(_)) {
        return Ok(Value::Bool(true));
    }
    let (m, v) = mat(it, "issymmetric", &a[0])?;
    Ok(Value::Bool(!v && is_symmetric(&m) || v && m.m == 1))
}

pub fn b_isposdef(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "isposdef", a, 1, 1)?;
    let (m, _) = mat(it, "isposdef", &a[0])?;
    Ok(Value::Bool(m.m == m.n && is_symmetric(&m) && m.view().llt(Side::Upper).is_ok()))
}

pub fn b_kron(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "kron", a, 2, 2)?;
    let (x, xv) = mat(it, "kron", &a[0])?;
    let (y, yv) = mat(it, "kron", &a[1])?;
    let (m, n) = (x.m * y.m, x.n * y.n);
    let mut d = vec![0.0; m * n];
    for j1 in 0..x.n {
        for i1 in 0..x.m {
            let s = x.at(i1, j1);
            for j2 in 0..y.n {
                for i2 in 0..y.m {
                    d[(i1 * y.m + i2) + (j1 * y.n + j2) * m] = s * y.at(i2, j2);
                }
            }
        }
    }
    Ok(if xv && yv { vec_value(d) } else { M { m, n, d: d.into() }.value() })
}

/// `_symmetric(A, upper)`: A with one triangle mirrored onto the other.
pub fn b_symmetric(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "Symmetric", a, 1, 2)?;
    let upper = !matches!(a.get(1), Some(Value::Bool(false)));
    let m = square(it, "Symmetric", &a[0])?;
    let n = m.n;
    let mut m = M { m: m.m, n, d: Cow::Owned(m.d.into_owned()) };
    let d = m.d.to_mut();
    for j in 0..n {
        for i in j + 1..n {
            if upper {
                d[i + j * n] = d[j + i * n];
            } else {
                d[j + i * n] = d[i + j * n];
            }
        }
    }
    Ok(m.value())
}

/// `opnorm(A)` (the 2-norm: largest singular value)
pub fn b_opnorm(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "opnorm", a, 1, 2)?;
    let (m, _) = mat(it, "opnorm", &a[0])?;
    let p = match a.get(1) {
        Some(v) => to_f64(it, v)?,
        None => 2.0,
    };
    let r = if p == 2.0 {
        m.view().singular_values().map_err(|_| it.err("LAPACKException: SVD did not converge"))?.first().copied().unwrap_or(0.0)
    } else if p == 1.0 {
        (0..m.n).map(|j| (0..m.m).map(|i| m.at(i, j).abs()).sum::<f64>()).fold(0.0, f64::max)
    } else if p == f64::INFINITY {
        (0..m.m).map(|i| (0..m.n).map(|j| m.at(i, j).abs()).sum::<f64>()).fold(0.0, f64::max)
    } else {
        return Err(it.err("ArgumentError: opnorm: p must be 1, 2 or Inf"));
    };
    Ok(Value::Float(r))
}

/// `_display_tri(A, upper)`: Julia's text/plain display of `UpperTriangular(A)` /
/// `LowerTriangular(A)` (structural zeros shown as ⋅).
pub fn b_display_tri(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "_display_tri", a, 2, 2)?;
    let upper = matches!(a[1], Value::Bool(true));
    let Value::Arr(x) = &a[0] else { return Err(no_method(it, "_display_tri", a)) };
    let t = format!("{}{{Float64, Matrix{{Float64}}}}", if upper { "UpperTriangular" } else { "LowerTriangular" });
    let mask = move |i: usize, j: usize| if upper { i > j } else { i < j };
    Ok(Value::str(&it.types.display_matrix(x, Some(&mask), Some(&t))))
}

/// `_display_string(x)`: what `display(x)` prints.
pub fn b_display_string(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    nargs(it, "_display_string", a, 1, 1)?;
    Ok(Value::str(&crate::builtins::display_string(it, &a[0])?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lu_permutation_convention() {
        // A[p, :] == L U
        let a = M { m: 3, n: 3, d: vec![1.0, 4.0, 7.0, 2.0, 5.0, 8.0, 3.0, 6.0, 10.0].into() };
        let lu = a.view().partial_piv_lu();
        let lu_prod = matmul_into(lu.L(), lu.U());
        let (fwd, _) = lu.P().arrays();
        for i in 0..3 {
            for j in 0..3 {
                assert!((lu_prod[(i, j)] - a.at(fwd[i], j)).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn qr_signs_like_lapack() {
        // LAPACK: R[1,1] = -sign(A[1,1]) * norm(A[:,1])
        let a = M { m: 3, n: 2, d: vec![1.0, 3.0, 5.0, 2.0, 4.0, 6.0].into() };
        let qr = a.view().qr();
        assert!(qr.thin_R()[(0, 0)] < 0.0);
    }
}
