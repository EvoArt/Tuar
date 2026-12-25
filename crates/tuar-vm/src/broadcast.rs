//! Broadcasting (`f.(x)`, `a .+ b`). Not fused yet: nested dots allocate intermediates.
use crate::interp::{Interp, R};
use crate::lower::BinOp;
use crate::value::*;
use std::rc::Rc;

/// Shape of a broadcast argument; `None` = scalar.
fn shape_of(v: &Value) -> Option<Vec<usize>> {
    match v {
        Value::Arr(a) => Some(a.dims.clone()),
        Value::Range(r) => Some(vec![r.len()]),
        Value::Tuple(t) => Some(vec![t.len()]),
        _ => None,
    }
}

fn elem(v: &Value, i: usize) -> Value {
    match v {
        Value::Arr(a) => a.get(i),
        Value::Range(r) => r.get(i),
        Value::Tuple(t) => t[i].clone(),
        other => other.clone(),
    }
}

pub fn broadcast(it: &mut Interp, f: &Value, op: Option<BinOp>, args: Vec<Value>) -> R {
    broadcast_kw(it, f, op, args, &[])
}

pub fn broadcast_kw(it: &mut Interp, f: &Value, op: Option<BinOp>, mut args: Vec<Value>, kw: &[(Sym, Value)]) -> R {
    if crate::gpu::any(&args) {
        return crate::gpu::broadcast(it, f, op, args, kw);
    }
    // fixed-size arrays: the result is one when every array argument is (Julia gives a
    // `SizedVector` for `SVector .+ Vector`; Tuar an ordinary vector)
    if args.iter().any(|a| matches!(a, Value::SArr(_))) {
        let all = args.iter().all(|a| !matches!(a, Value::Arr(_) | Value::Range(_)));
        for a in args.iter_mut() {
            if let Value::SArr(x) = a {
                *a = Value::Arr(x.clone());
            }
        }
        return Ok(match broadcast_kw(it, f, op, args, kw)? {
            Value::Arr(a) if all => Value::SArr(a),
            r => r,
        });
    }
    // `Ref(x)`: `x` itself for every element
    if args.iter().any(|a| matches!(a, Value::Cell(_))) {
        let inner = |a: &Value| if let Value::Cell(c) = a { Some(crate::value::cell_get(c)) } else { None };
        if args.iter().all(|a| matches!(a, Value::Cell(_)) || shape_of(a).is_none()) {
            let mut plain: Vec<Value> = args.iter().map(|a| inner(a).unwrap_or_else(|| a.clone())).collect();
            return match (op, plain.len()) {
                (Some(op), 2) => {
                    let fid = it.builtin_fid(op.name());
                    let y = plain.pop().unwrap();
                    let x = plain.pop().unwrap();
                    it.binop(op, fid, x, y)
                }
                _ => it.call_value(f, &mut plain, kw),
            };
        }
        for a in args.iter_mut() {
            if let Some(x) = inner(a) {
                *a = Value::Tuple(Rc::new(vec![x]));
            }
        }
    }
    // a program's own array types are broadcast over like arrays
    if !it.types.builtin_super.is_empty() {
        for a in args.iter_mut().filter(|a| matches!(a, Value::Struct(_) | Value::MStruct(_))) {
            if let Some(x) = it.array_like_values(a)? {
                *a = x;
            }
        }
    }
    let op = if kw.is_empty() { op } else { None };
    // fast paths for Float64 arithmetic
    if let (Some(op), [a, b]) = (op, args.as_slice()) {
        if let Some(r) = fast_f64(op, a, b) {
            return Ok(r);
        }
    }
    let shapes: Vec<Option<Vec<usize>>> = args.iter().map(shape_of).collect();
    if shapes.iter().all(|s| s.is_none()) {
        let mut a = args;
        return match op {
            Some(op) => {
                let fid = it.builtin_fid(op.name());
                let y = a.pop().unwrap();
                let x = a.pop().unwrap();
                it.binop(op, fid, x, y)
            }
            None => it.call_value(f, &mut a, kw),
        };
    }
    // result shape: per-dimension max, each arg dim must be 1 or equal
    let nd = shapes.iter().flatten().map(|s| s.len()).max().unwrap_or(1);
    let mut out_dims = vec![1usize; nd];
    for s in shapes.iter().flatten() {
        for (k, &d) in s.iter().enumerate() {
            if out_dims[k] == 1 {
                out_dims[k] = d;
            } else if d != 1 && d != out_dims[k] {
                let ds: Vec<String> = shapes.iter().flatten().map(|s| format!("{:?}", s)).collect();
                return Err(it.err(format!("DimensionMismatch: arrays could not be broadcast to a common size; got dimensions {}", ds.join(" and "))));
            }
        }
    }
    let total: usize = out_dims.iter().product();
    // per-argument strides (0 along broadcast dimensions)
    let strides: Vec<Option<Vec<usize>>> = shapes
        .iter()
        .map(|s| {
            s.as_ref().map(|s| {
                let mut st = Vec::with_capacity(nd);
                let mut acc = 1;
                for k in 0..nd {
                    let d = s.get(k).copied().unwrap_or(1);
                    st.push(if d == 1 { 0 } else { acc });
                    acc *= d;
                }
                st
            })
        })
        .collect();
    let simple = shapes.iter().all(|s| s.as_ref().is_none_or(|s| s.iter().product::<usize>() == total));
    let fid = op.map(|op| it.builtin_fid(op.name()));
    let mut out = Vec::with_capacity(total);
    let mut ctr = vec![0usize; nd];
    let mut xs = Vec::with_capacity(args.len());
    for lin in 0..total {
        xs.clear();
        for (a, st) in args.iter().zip(&strides) {
            match st {
                None => xs.push(a.clone()),
                Some(st) => {
                    let idx = if simple { lin } else { ctr.iter().zip(st).map(|(c, s)| c * s).sum() };
                    xs.push(elem(a, idx));
                }
            }
        }
        let y = match (op, fid) {
            (Some(op), Some(fid)) if xs.len() == 2 => {
                let b = xs.pop().unwrap();
                let a = xs.pop().unwrap();
                it.binop(op, fid, a, b)?
            }
            _ => it.call_value(f, &mut xs, kw)?,
        };
        out.push(y);
        // advance the column-major counter
        for k in 0..nd {
            ctr[k] += 1;
            if ctr[k] < out_dims[k] {
                break;
            }
            ctr[k] = 0;
        }
    }
    // tuples (and scalars) broadcast to a tuple, as Julia
    if args.iter().all(|a| matches!(a, Value::Tuple(_)) || shape_of(a).is_none()) {
        return Ok(Value::tuple(out));
    }
    Ok(Value::arr(Array::from_values(out, out_dims)))
}

fn as_f64_slice(v: &Value) -> Option<&[f64]> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Some(d),
            _ => None,
        },
        _ => None,
    }
}

fn fast_f64(op: BinOp, a: &Value, b: &Value) -> Option<Value> {
    let f: fn(f64, f64) -> f64 = match op {
        BinOp::Add => |x, y| x + y,
        BinOp::Sub => |x, y| x - y,
        BinOp::Mul => |x, y| x * y,
        BinOp::Div => |x, y| x / y,
        BinOp::Pow => crate::jmath::pow,
        _ => return None,
    };
    let dims_of = |v: &Value| if let Value::Arr(a) = v { a.dims.clone() } else { vec![] };
    if op == BinOp::Pow {
        // Float64 operands only (an Int exponent is the scalar `x^n`), and no negative base with
        // a non-integer exponent (the scalar `^` raises the DomainError, as Julia and compiled
        // code do)
        let float = |v: &Value| matches!(v, Value::Float(_)) || matches!(v, Value::Arr(x) if matches!(x.data, ArrData::F64(_)));
        let any = |v: &Value, p: &dyn Fn(f64) -> bool| match as_f64_slice(v) {
            Some(s) => s.iter().any(|x| p(*x)),
            None => v.as_f64().is_some_and(p),
        };
        if !float(a) || !float(b) || (any(a, &|x| x < 0.0) && any(b, &|y| y.is_finite() && y.fract() != 0.0)) {
            return None;
        }
    }
    match (as_f64_slice(a), as_f64_slice(b)) {
        (Some(x), Some(y)) if x.len() == y.len() && dims_of(a) == dims_of(b) => {
            let d: Vec<f64> = x.iter().zip(y).map(|(p, q)| f(*p, *q)).collect();
            Some(Value::arr(Array { dims: dims_of(a), data: ArrData::F64(d) }))
        }
        (Some(x), None) => {
            let s = b.as_f64()?;
            if matches!(op, BinOp::Pow) && s < 0.0 {
                return None;
            }
            if !matches!(b, Value::Float(_) | Value::Int(_)) {
                return None;
            }
            let d: Vec<f64> = x.iter().map(|p| f(*p, s)).collect();
            Some(Value::arr(Array { dims: dims_of(a), data: ArrData::F64(d) }))
        }
        (None, Some(y)) => {
            if !matches!(a, Value::Float(_) | Value::Int(_)) {
                return None;
            }
            let s = a.as_f64()?;
            let d: Vec<f64> = y.iter().map(|q| f(s, *q)).collect();
            Some(Value::arr(Array { dims: dims_of(b), data: ArrData::F64(d) }))
        }
        _ => None,
    }
}
