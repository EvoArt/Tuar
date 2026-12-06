//! Matrix kernels behind the automatic differentiation's linear-algebra rules (see
//! docs/autodiff.md, "Linear algebra"): the Cholesky factor, triangular solves, and the pullbacks
//! that are cheaper as one kernel than as a chain of whole-matrix operations. Compiled code calls
//! them as runtime functions (`crates/tuar-jit/src/infer.rs`, `RT_NAMES`).
//!
//! - `_cholL(A)`: the lower Cholesky factor of the symmetric `A` (its lower triangle is read). A
//!   pivot that is not positive is stored as -1 and the factorisation goes on, so the result stays
//!   finite and a negative diagonal says `A` was not positive definite (`MvNormal` gives -Inf
//!   there instead of raising).
//! - `_lsolve(L, B)` = L \ B and `_lsolvet(L, B)` = L' \ B for a lower-triangular `L`, without the
//!   structure check of `\`.
//! - `_cholrev(L, L̄)`: the pullback of `_cholL` (Murray 2016, "Differentiation of the Cholesky
//!   decomposition"): sym(L⁻ᵀ Φ(Lᵀ tril(L̄)) L⁻¹), Φ = lower triangle with the diagonal halved.
//! - `_phi(A)`, `_sym(A)` = (A + A')/2, `_ltrilouter(A, B)` = tril(A B'), `_symadj(S, upper)`
//!   (pullback of `Symmetric`).
use crate::builtins::f64s;
use crate::interp::{Interp, R};
use crate::value::*;
use faer::{Mat, MatRef, Par, Side};

type Kw<'a> = &'a [(Sym, Value)];

pub fn register(it: &mut Interp) {
    let table: &[(&str, crate::interp::Builtin)] = &[
        ("_cholL", b_chol_l),
        ("_lsolve", b_lsolve),
        ("_lsolvet", b_lsolvet),
        ("_cholrev", b_cholrev),
        ("_phi", b_phi),
        ("_sym", b_sym),
        ("_ltrilouter", b_ltrilouter),
        ("_symadj", b_symadj),
        ("_cholcheck", b_cholcheck),
    ];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }
}

/// A Float64 matrix (a vector is one column) and whether it was a vector.
fn arg(it: &mut Interp, name: &str, v: &Value) -> Result<(Mat<f64>, bool), crate::interp::Ctrl> {
    let Value::Arr(a) = v else {
        return Err(it.err(format!("MethodError: {name} takes arrays")));
    };
    let (m, n, isvec) = match a.dims[..] {
        [m] => (m, 1, true),
        [m, n] => (m, n, false),
        _ => return Err(it.err(format!("{name}: expected a vector or a matrix"))),
    };
    let d = f64s(it, v)?;
    Ok((Mat::from_fn(m, n, |i, j| d[i + j * m]), isvec))
}

fn out(a: MatRef<'_, f64>, isvec: bool) -> Value {
    let (m, n) = (a.nrows(), a.ncols());
    let mut d = Vec::with_capacity(m * n);
    for j in 0..n {
        for i in 0..m {
            d.push(a[(i, j)]);
        }
    }
    let dims = if isvec { vec![m] } else { vec![m, n] };
    Value::arr(Array { dims, data: ArrData::F64(d) })
}

fn square(it: &mut Interp, name: &str, a: &Mat<f64>) -> Result<(), crate::interp::Ctrl> {
    if a.nrows() != a.ncols() {
        return Err(it.err(format!("DimensionMismatch: {name}: matrix is not square: dimensions are ({}, {})", a.nrows(), a.ncols())));
    }
    Ok(())
}

/// The lower factor by columns, pivots that are not positive stored as -1 (`A` not positive
/// definite; only reached when faer's factorisation fails).
fn chol_replacing(a: &Mat<f64>) -> Mat<f64> {
    let n = a.nrows();
    let mut l = Mat::<f64>::zeros(n, n);
    for j in 0..n {
        let mut s = a[(j, j)];
        for k in 0..j {
            s -= l[(j, k)] * l[(j, k)];
        }
        let ljj = if s > 0.0 { s.sqrt() } else { 1.0 };
        l[(j, j)] = if s > 0.0 { ljj } else { -1.0 };
        for i in j + 1..n {
            let mut t = a[(i, j)];
            for k in 0..j {
                t -= l[(i, k)] * l[(j, k)];
            }
            l[(i, j)] = t / ljj;
        }
    }
    l
}

fn b_chol_l(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (m, _) = arg(it, "_cholL", &a[0])?;
    square(it, "cholesky", &m)?;
    let l = match m.as_ref().llt(Side::Lower) {
        Ok(c) => {
            let mut l = c.L().to_owned();
            for j in 0..l.ncols() {
                for i in 0..j {
                    l[(i, j)] = 0.0;
                }
            }
            l
        }
        Err(_) => chol_replacing(&m),
    };
    Ok(out(l.as_ref(), false))
}

/// `_cholcheck(A, L)`: raise Julia's PosDefException for `cholesky(A)` when `A` is not symmetric
/// or `_cholL(A)` (= `L`) met a pivot that was not positive.
fn b_cholcheck(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (m, _) = arg(it, "_cholcheck", &a[0])?;
    let (l, _) = arg(it, "_cholcheck", &a[1])?;
    let n = m.nrows();
    let symmetric = n == m.ncols() && (0..n).all(|j| (j + 1..n).all(|i| m[(i, j)] == m[(j, i)]));
    let k = if !symmetric { Some(-1) } else { (0..n).find(|&k| l[(k, k)] < 0.0).map(|k| k as i64 + 1) };
    let Some(k) = k else { return Ok(Value::Nothing) };
    let what = if k < 0 { "Hermitian" } else { "positive definite" };
    let mut c = it.err(format!("PosDefException: matrix is not {what}; Factorization failed."));
    if let (crate::interp::Ctrl::Err(e), Some(Value::Type(t))) = (&mut c, it.global_value("PosDefException")) {
        if let Type::Struct(def) = **t {
            e.value = Some(Value::Struct(std::rc::Rc::new(StructVal { def, fields: vec![Value::Int(k)] })));
        }
    }
    Err(c)
}

/// L \ B (`trans`: L' \ B) for lower-triangular L.
fn lsolve(it: &mut Interp, a: &mut Vec<Value>, trans: bool) -> R {
    let name = if trans { "_lsolvet" } else { "_lsolve" };
    let (l, _) = arg(it, name, &a[0])?;
    let (mut b, isvec) = arg(it, name, &a[1])?;
    square(it, name, &l)?;
    if l.nrows() != b.nrows() {
        return Err(it.err("DimensionMismatch: arguments must have the same number of rows"));
    }
    if trans {
        faer::linalg::triangular_solve::solve_upper_triangular_in_place(l.as_ref().transpose(), b.as_mut(), Par::Seq);
    } else {
        faer::linalg::triangular_solve::solve_lower_triangular_in_place(l.as_ref(), b.as_mut(), Par::Seq);
    }
    Ok(out(b.as_ref(), isvec))
}

fn b_lsolve(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    lsolve(it, a, false)
}

fn b_lsolvet(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    lsolve(it, a, true)
}

/// Lower triangle with the diagonal halved.
fn phi(a: &mut Mat<f64>) {
    for j in 0..a.ncols() {
        for i in 0..a.nrows() {
            if i < j {
                a[(i, j)] = 0.0;
            } else if i == j {
                a[(i, j)] *= 0.5;
            }
        }
    }
}

fn sym(a: &mut Mat<f64>) {
    let n = a.nrows();
    for j in 0..n {
        for i in j + 1..n {
            let s = 0.5 * (a[(i, j)] + a[(j, i)]);
            a[(i, j)] = s;
            a[(j, i)] = s;
        }
    }
}

fn b_cholrev(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (l, _) = arg(it, "_cholrev", &a[0])?;
    let (mut lb, _) = arg(it, "_cholrev", &a[1])?;
    square(it, "_cholrev", &l)?;
    for j in 0..lb.ncols() {
        for i in 0..j.min(lb.nrows()) {
            lb[(i, j)] = 0.0;
        }
    }
    // P = Φ(Lᵀ L̄); Ā = sym(L⁻ᵀ P L⁻¹) = sym((L⁻ᵀ (L⁻ᵀ P)ᵀ)ᵀ)
    let mut p = l.as_ref().transpose() * lb.as_ref();
    phi(&mut p);
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(l.as_ref().transpose(), p.as_mut(), Par::Seq);
    let mut q = p.as_ref().transpose().to_owned();
    faer::linalg::triangular_solve::solve_upper_triangular_in_place(l.as_ref().transpose(), q.as_mut(), Par::Seq);
    sym(&mut q);
    Ok(out(q.as_ref(), false))
}

fn b_phi(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (mut m, _) = arg(it, "_phi", &a[0])?;
    phi(&mut m);
    Ok(out(m.as_ref(), false))
}

fn b_sym(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (mut m, _) = arg(it, "_sym", &a[0])?;
    square(it, "_sym", &m)?;
    sym(&mut m);
    Ok(out(m.as_ref(), false))
}

/// tril(A B') for vectors or matrices with the same number of columns.
fn b_ltrilouter(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (x, _) = arg(it, "_ltrilouter", &a[0])?;
    let (y, _) = arg(it, "_ltrilouter", &a[1])?;
    let mut p = x.as_ref() * y.as_ref().transpose();
    for j in 0..p.ncols() {
        for i in 0..j.min(p.nrows()) {
            p[(i, j)] = 0.0;
        }
    }
    Ok(out(p.as_ref(), false))
}

/// Pullback of `_symmetric(A, upper)`: the kept triangle gets s_ij + s_ji, the diagonal s_ii.
fn b_symadj(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (s, _) = arg(it, "_symadj", &a[0])?;
    let upper = !matches!(a.get(1), Some(Value::Bool(false)));
    let n = s.nrows();
    let r = Mat::<f64>::from_fn(n, s.ncols(), |i, j| {
        let keep = if upper { i <= j } else { i >= j };
        match (keep, i == j) {
            (true, true) => s[(i, j)],
            (true, false) => s[(i, j)] + s[(j, i)],
            _ => 0.0,
        }
    });
    Ok(out(r.as_ref(), false))
}
