//! Dense linear algebra. Phase 3 replaces this with faer; for now, small and correct.
use crate::builtins::f64s;
use crate::interp::{Interp, R};
use crate::value::*;

/// Matrix inverse by Gauss-Jordan elimination with partial pivoting.
pub fn inv(it: &mut Interp, v: &Value) -> R {
    let Value::Arr(a) = v else { return Err(it.err("inv needs a matrix")) };
    if a.dims.len() != 2 || a.dims[0] != a.dims[1] {
        return Err(it.err("DimensionMismatch: matrix is not square"));
    }
    let n = a.dims[0];
    let mut m = f64s(it, v)?;
    let mut inv: Vec<f64> = (0..n * n).map(|k| if k % (n + 1) == 0 { 1.0 } else { 0.0 }).collect();
    for c in 0..n {
        let p = (c..n).max_by(|&i, &j| m[i + c * n].abs().partial_cmp(&m[j + c * n].abs()).unwrap()).unwrap();
        if m[p + c * n] == 0.0 {
            return Err(it.err("SingularException: matrix is singular"));
        }
        if p != c {
            for j in 0..n {
                m.swap(p + j * n, c + j * n);
                inv.swap(p + j * n, c + j * n);
            }
        }
        let d = m[c + c * n];
        for j in 0..n {
            m[c + j * n] /= d;
            inv[c + j * n] /= d;
        }
        for i in 0..n {
            if i != c {
                let f = m[i + c * n];
                if f != 0.0 {
                    for j in 0..n {
                        m[i + j * n] -= f * m[c + j * n];
                        inv[i + j * n] -= f * inv[c + j * n];
                    }
                }
            }
        }
    }
    Ok(Value::arr(Array { dims: vec![n, n], data: ArrData::F64(inv) }))
}
