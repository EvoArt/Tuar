//! Indexing (1-based, column-major) and indexed assignment with copy-on-write.
use crate::host::uz;
use crate::value::*;
use std::rc::Rc;

enum Spec {
    Scalar(usize),
    List(Vec<usize>),
}

fn arr_desc(a: &Array) -> String {
    let reg = TypeRegistry::default();
    let t = reg.type_name(&Type::Array(Some(Box::new(match &a.data {
        ArrData::F64(_) => Type::Float64,
        ArrData::I64(_) => Type::Int64,
        ArrData::Bool(_) => Type::Bool,
        ArrData::Any(_) => Type::Any,
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    })), Some(a.dims.len() as u8)));
    if a.dims.len() == 1 {
        format!("{}-element {t}", a.dims[0])
    } else {
        format!("{} {t}", a.dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("×"))
    }
}

pub fn bounds_err(a: &Array, idx: &[Value]) -> String {
    let reg = TypeRegistry::default();
    let s = idx.iter().map(|v| reg.show(v)).collect::<Vec<_>>().join(", ");
    format!("BoundsError: attempt to access {} at index [{s}]", arr_desc(a))
}

/// Resolve one index value against an axis of length `n`.
fn spec(v: &Value, n: usize) -> Result<Spec, String> {
    match v {
        Value::Int(i) => {
            if *i < 1 || uz(*i) > n {
                return Err(String::new());
            }
            Ok(Spec::Scalar(uz(*i) - 1))
        }
        Value::Fix(..) | Value::BigInt(_) => match crate::ints::to_i64(v) {
            Some(i) => spec(&Value::Int(i), n),
            None => Err(String::new()),
        },
        Value::Sym(s) if &**s == ":" => Ok(Spec::List((0..n).collect())),
        Value::Range(r) => {
            let mut out = Vec::with_capacity(r.len());
            for k in 0..r.len() {
                match r.get(k) {
                    Value::Int(i) if i >= 1 && uz(i) <= n => out.push(uz(i) - 1),
                    _ => return Err(String::new()),
                }
            }
            Ok(Spec::List(out))
        }
        Value::Arr(a) | Value::SArr(a) => match &a.data {
            ArrData::I64(v) => {
                let mut out = Vec::with_capacity(v.len());
                for &i in v {
                    if i < 1 || uz(i) > n {
                        return Err(String::new());
                    }
                    out.push(uz(i) - 1);
                }
                Ok(Spec::List(out))
            }
            ArrData::Bool(m) => {
                if m.len() != n {
                    return Err(String::new());
                }
                Ok(Spec::List(m.iter().enumerate().filter(|(_, b)| **b).map(|(i, _)| i).collect()))
            }
            // (an empty comprehension has element type `Any`)
            // or fixed-width integers
            ArrData::Any(v) if v.iter().all(|x| matches!(x, Value::Int(_) | Value::Fix(..))) => {
                let mut out = Vec::with_capacity(v.len());
                for x in v.iter() {
                    match if let Value::Int(i) = x { Some(*i) } else { crate::ints::to_i64(x) } {
                        Some(i) if i >= 1 && uz(i) <= n => out.push(uz(i) - 1),
                        _ => return Err(String::new()),
                    }
                }
                Ok(Spec::List(out))
            }
            _ => Err("ArgumentError: invalid index: arrays of this type cannot be used as indices".into()),
        },
        Value::Float(_) => Err("ArgumentError: invalid index: Float64 indices are not allowed (use an integer)".into()),
        Value::Bool(_) => Err("ArgumentError: invalid index: Bool indices are not allowed".into()),
        _ => Err("ArgumentError: invalid index".into()),
    }
}

fn select(a: &Array, positions: Vec<usize>, dims: Vec<usize>) -> Array {
    let data = match &a.data {
        ArrData::F64(v) => ArrData::F64(positions.iter().map(|&i| v[i]).collect()),
        ArrData::I64(v) => ArrData::I64(positions.iter().map(|&i| v[i]).collect()),
        ArrData::Bool(v) => ArrData::Bool(positions.iter().map(|&i| v[i]).collect()),
        ArrData::Any(v) => ArrData::Any(v.with(positions.iter().map(|&i| v[i].clone()).collect())),
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    };
    Array { dims, data }
}

/// The (0-based) position `a[idx...]` refers to, if it is one element.
pub fn scalar_position(a: &Array, idx: &[Value]) -> Result<Option<usize>, String> {
    let (pos, shape) = resolve(a, idx)?;
    Ok(if shape.is_none() { Some(pos[0]) } else { None })
}

/// Linear positions + result shape for an index tuple, or None for a scalar position.
fn resolve(a: &Array, idx: &[Value]) -> Result<(Vec<usize>, Option<Vec<usize>>), String> {
    let be = |m: String| if m.is_empty() { bounds_err(a, idx) } else { m };
    if idx.len() == 1 {
        return match spec(&idx[0], a.len()).map_err(be)? {
            Spec::Scalar(i) => Ok((vec![i], None)),
            Spec::List(l) => {
                let n = l.len();
                // logical-matrix or matrix-of-ints indexing keeps vector shape
                Ok((l, Some(vec![n])))
            }
        };
    }
    // multi-dimensional; trailing singleton dims allowed
    let nd = a.dims.len();
    let dim = |k: usize| if k < nd { a.dims[k] } else { 1 };
    if idx.len() < nd {
        // fewer indices than dims: last index spans the remaining dims
        let mut dims: Vec<usize> = (0..idx.len() - 1).map(dim).collect();
        dims.push((idx.len() - 1..nd).map(dim).product());
        let view = Array { dims, data: a.data.clone() };
        return resolve(&view, idx);
    }
    let mut specs = Vec::with_capacity(idx.len());
    for (k, v) in idx.iter().enumerate() {
        specs.push(spec(v, dim(k)).map_err(be)?);
    }
    let all_scalar = specs.iter().all(|s| matches!(s, Spec::Scalar(_)));
    let mut strides = Vec::with_capacity(idx.len());
    let mut st = 1;
    for k in 0..idx.len() {
        strides.push(st);
        st *= dim(k);
    }
    if all_scalar {
        let mut p = 0;
        for (k, s) in specs.iter().enumerate() {
            if let Spec::Scalar(i) = s {
                p += i * strides[k];
            }
        }
        return Ok((vec![p], None));
    }
    let lists: Vec<Vec<usize>> = specs
        .iter()
        .map(|s| match s {
            Spec::Scalar(i) => vec![*i],
            Spec::List(l) => l.clone(),
        })
        .collect();
    let shape: Vec<usize> = specs
        .iter()
        .zip(&lists)
        .filter(|(s, _)| matches!(s, Spec::List(_)))
        .map(|(_, l)| l.len())
        .collect();
    let total: usize = lists.iter().map(|l| l.len()).product();
    let mut out = Vec::with_capacity(total);
    if total > 0 {
        let mut ctr = vec![0usize; lists.len()];
        'outer: loop {
            let mut p = 0;
            for k in 0..lists.len() {
                p += lists[k][ctr[k]] * strides[k];
            }
            out.push(p);
            let mut k = 0;
            loop {
                ctr[k] += 1;
                if ctr[k] < lists[k].len() {
                    break;
                }
                ctr[k] = 0;
                k += 1;
                if k == lists.len() {
                    break 'outer;
                }
            }
        }
    }
    Ok((out, Some(shape)))
}

pub fn getindex(b: &Value, idx: &[Value]) -> Result<Value, String> {
    match b {
        // a fixed-size array: an element, or an ordinary array of several (`v[1:2]`); out of
        // bounds, StaticArrays reports its storage, a tuple
        Value::SArr(a) => {
            if let [Value::Int(i)] = idx {
                if *i < 1 || uz(*i) > a.len() {
                    let reg = TypeRegistry::default();
                    let t = reg.type_name(&a.eltype());
                    return Err(format!("BoundsError: attempt to access Tuple{{{}}} at index [{i}]", vec![t; a.len()].join(", ")));
                }
            }
            // `v[SVector(1, 2)]` is fixed-size too
            Ok(match getindex(&Value::Arr(a.clone()), idx)? {
                Value::Arr(x) if idx.iter().all(|i| matches!(i, Value::SArr(_) | Value::Int(_))) => Value::SArr(x),
                r => r,
            })
        }
        Value::Arr(a) => {
            // fast path: a[i]
            if let [Value::Int(i)] = idx {
                let i = *i;
                if i >= 1 && uz(i) <= a.len() {
                    return Ok(a.get(uz(i) - 1));
                }
                return Err(bounds_err(a, idx));
            }
            if let [Value::Int(i), Value::Int(j)] = idx {
                if a.dims.len() == 2 {
                    let (m, n) = (a.dims[0], a.dims[1]);
                    if *i >= 1 && uz(*i) <= m && *j >= 1 && uz(*j) <= n {
                        return Ok(a.get((uz(*i) - 1) + (uz(*j) - 1) * m));
                    }
                    return Err(bounds_err(a, idx));
                }
            }
            let (pos, shape) = resolve(a, idx)?;
            match shape {
                None => Ok(a.get(pos[0])),
                Some(s) => Ok(Value::arr(select(a, pos, s))),
            }
        }
        Value::Range(r) => {
            if let [Value::Int(i)] = idx {
                if *i >= 1 && *i <= r.count() {
                    return Ok(r.at(*i - 1));
                }
                return Err(format!("BoundsError: attempt to access {}-element range at index [{i}]", r.count()));
            }
            // a range of a range is a range
            if let (Range::Int { start, step, .. }, [Value::Range(q)]) = (&**r, idx) {
                if let Range::Int { start: qa, step: qs, stop: qb } = **q {
                    let n = r.count();
                    if q.len() == 0 || (qa >= 1 && qb >= 1 && qa <= n && qb <= n) {
                        return Ok(Value::Range(Rc::new(Range::int(start + step * (qa - 1), step * qs, start + step * (qb - 1)))));
                    }
                }
            }
            let a = Array::from_values((0..r.len()).map(|i| r.get(i)).collect(), vec![r.len()]);
            getindex(&Value::arr(a), idx)
        }
        Value::Tuple(t) => match idx {
            [Value::Int(i)] if *i >= 1 && uz(*i) <= t.len() => Ok(t[uz(*i) - 1].clone()),
            [Value::Int(i)] => Err(format!("BoundsError: attempt to access {}-element tuple at index [{i}]", t.len())),
            [Value::Range(r)] => {
                let mut out = Vec::new();
                for k in 0..r.len() {
                    match r.get(k) {
                        Value::Int(i) if i >= 1 && uz(i) <= t.len() => out.push(t[uz(i) - 1].clone()),
                        _ => return Err("BoundsError: tuple index out of range".into()),
                    }
                }
                Ok(Value::tuple(out))
            }
            _ => Err("invalid tuple index".into()),
        },
        Value::NamedTuple(nt) => match idx {
            [Value::Int(i)] if *i >= 1 && uz(*i) <= nt.1.len() => Ok(nt.1[uz(*i) - 1].clone()),
            [Value::Sym(s)] => nt.0.iter().position(|k| k == s).map(|i| nt.1[i].clone()).ok_or_else(|| format!("type NamedTuple has no field {s}")),
            _ => Err("invalid NamedTuple index".into()),
        },
        Value::Str(s) => match idx {
            [Value::Int(i)] => {
                let i = uz(*i);
                if i < 1 || i > s.len() {
                    return Err(format!("BoundsError: attempt to access {}-codeunit String at index [{i}]", s.len()));
                }
                if !s.is_char_boundary(i - 1) {
                    return Err(crate::builtins::str_index_err(s, i as i64));
                }
                s[i - 1..].chars().next().map(Value::Char).ok_or_else(|| "StringIndexError".into())
            }
            [Value::Range(r)] => {
                if r.len() == 0 {
                    return Ok(Value::str(""));
                }
                let (Value::Int(a), Value::Int(b)) = (r.get(0), r.get(r.len() - 1)) else { return Err("invalid string range".into()) };
                let (a, b) = (uz(a), uz(b));
                if a < 1 || b > s.len() {
                    return Err(format!("BoundsError: attempt to access {}-codeunit String at index [{a}:{b}]", s.len()));
                }
                for k in [a, b] {
                    if !s.is_char_boundary(k - 1) {
                        return Err(crate::builtins::str_index_err(s, k as i64));
                    }
                }
                let end = b - 1 + s[b - 1..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                Ok(Value::str(&s[a - 1..end]))
            }
            _ => Err("invalid string index".into()),
        },
        other => Err(format!("MethodError: no method matching getindex(::{})", TypeRegistry::default().value_type_name(other))),
    }
}

fn convert_err(v: &Value, to: &str) -> String {
    let t = TypeRegistry::default().value_type_name(v);
    format!("MethodError: Cannot `convert` an object of type {t} to an object of type {to}")
}

fn set_elem(data: &mut ArrData, i: usize, v: Value) -> Result<(), String> {
    match data {
        ArrData::F64(d) => match v {
            Value::Float(x) => d[i] = x,
            Value::Int(x) => d[i] = x as f64,
            Value::Bool(b) => d[i] = b as i64 as f64,
            ref x @ (Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_)) => d[i] = crate::ints::to_f64(x).unwrap(),
            other => return Err(convert_err(&other, "Float64")),
        },
        ArrData::I64(d) => match v {
            Value::Int(x) => d[i] = x,
            Value::Bool(b) => d[i] = b as i64,
            Value::Float(x) if x.fract() == 0.0 && x.abs() < 9.2e18 => d[i] = x as i64,
            Value::Float(x) => return Err(format!("InexactError: Int64({})", tuar_syntax::fmt::fmt_float(x))),
            ref x @ (Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_)) => d[i] = crate::ints::to_int_s(x).unwrap()?,
            other => return Err(convert_err(&other, "Int64")),
        },
        ArrData::Bool(d) => match v {
            Value::Bool(b) => d[i] = b,
            Value::Int(0) => d[i] = false,
            Value::Int(1) => d[i] = true,
            other => return Err(convert_err(&other, "Bool")),
        },
        ArrData::Any(d) => {
            // a declared element type: what can be checked without the type registry
            let v = match (d.t.as_deref(), v) {
                (Some(Type::String), v) if !matches!(v, Value::Str(_)) => return Err(convert_err(&v, "String")),
                (Some(Type::Symbol), v) if !matches!(v, Value::Sym(_)) => return Err(convert_err(&v, "Symbol")),
                (Some(Type::Char), v) if !matches!(v, Value::Char(_)) => return Err(convert_err(&v, "Char")),
                (Some(t @ (Type::Fix(_) | Type::BigInt | Type::BigFloat)), v) => crate::ints::convert_s(t, &v)?.ok_or_else(|| convert_err(&v, &TypeRegistry::default().type_name(t)))?,
                (Some(Type::Union(ts)), Value::Int(x)) if ts.contains(&Type::Float64) && !ts.contains(&Type::Int64) => Value::Float(x as f64),
                (_, v) => v,
            };
            d[i] = v
        }
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    }
    Ok(())
}

pub fn setindex(slot: &mut Value, idx: &[Value], v: Value, broadcast: bool) -> Result<(), String> {
    let Value::Arr(rc) = slot else {
        return match slot {
            Value::Undef => Err("UndefVarError: indexed assignment into an undefined variable".into()),
            Value::SArr(a) => {
                let t = TypeRegistry::default().type_name(&sarr_type(a));
                let ix = if idx.iter().all(|i| matches!(i, Value::Int(_))) { vec!["::Int"; idx.len()].join(", ") } else { "...".into() };
                Err(format!("setindex!(::{t}, value, {ix}) is not defined.\n Hint: Use `MArray` or `SizedArray` to create a mutable static array"))
            }
            other => Err(format!("MethodError: no method matching setindex!(::{}, ...) (only arrays support indexed assignment)", TypeRegistry::default().value_type_name(other))),
        };
    };
    // fast path: a[i] = v on a uniquely-owned array
    if let [Value::Int(i)] = idx {
        let i = *i;
        let n = rc.len();
        if i < 1 || uz(i) > n {
            return Err(bounds_err(rc, idx));
        }
        let a = Rc::make_mut(rc);
        return set_elem(&mut a.data, uz(i) - 1, v);
    }
    let (pos, shape) = resolve(rc, idx)?;
    let a = Rc::make_mut(rc);
    match shape {
        None => set_elem(&mut a.data, pos[0], v),
        Some(_) => match v {
            Value::Arr(src) => {
                if src.len() != pos.len() {
                    return Err(format!("DimensionMismatch: tried to assign {} elements to {} destinations", src.len(), pos.len()));
                }
                for (k, p) in pos.iter().enumerate() {
                    set_elem(&mut a.data, *p, src.get(k))?;
                }
                Ok(())
            }
            Value::Range(r) => {
                if r.len() != pos.len() {
                    return Err(format!("DimensionMismatch: tried to assign {} elements to {} destinations", r.len(), pos.len()));
                }
                for (k, p) in pos.iter().enumerate() {
                    set_elem(&mut a.data, *p, r.get(k))?;
                }
                Ok(())
            }
            scalar => {
                if !broadcast {
                    return Err("ArgumentError: indexed assignment with a single value to possibly many locations is not supported; perhaps use broadcasting `.=` instead?".into());
                }
                for p in pos {
                    set_elem(&mut a.data, p, scalar.clone())?;
                }
                Ok(())
            }
        },
    }
}

/// The same dimensions, up to trailing ones?
fn same_shape(a: &[usize], b: &[usize]) -> bool {
    (0..a.len().max(b.len())).all(|k| a.get(k).copied().unwrap_or(1) == b.get(k).copied().unwrap_or(1))
}

/// `x .= v`
pub fn broadcast_assign(slot: &mut Value, v: Value) -> Result<(), String> {
    let Value::Arr(rc) = slot else { return Err("`.=` needs an array on the left".into()) };
    let n = rc.len();
    let a = Rc::make_mut(rc);
    match v {
        Value::Arr(src) if !same_shape(&src.dims, &a.dims) => {
            // dimensions of size 1 repeat, as in a broadcast
            let nd = a.dims.len().max(src.dims.len());
            let dim = |d: &[usize], k: usize| d.get(k).copied().unwrap_or(1);
            if (0..nd).any(|k| dim(&src.dims, k) != 1 && dim(&src.dims, k) != dim(&a.dims, k)) {
                return Err(format!("DimensionMismatch: array could not be broadcast to match destination (sizes {:?} and {:?})", src.dims, a.dims));
            }
            for k in 0..n {
                let (mut rest, mut p, mut stride) = (k, 0, 1);
                for d in 0..nd {
                    let (m, i) = (dim(&src.dims, d), rest % dim(&a.dims, d));
                    rest /= dim(&a.dims, d);
                    if m != 1 {
                        p += i * stride;
                    }
                    stride *= m;
                }
                set_elem(&mut a.data, k, src.get(p))?;
            }
        }
        Value::Arr(src) => {
            for k in 0..n {
                set_elem(&mut a.data, k, src.get(k))?;
            }
        }
        Value::Range(r) => {
            if r.len() != n {
                return Err("DimensionMismatch".into());
            }
            for k in 0..n {
                set_elem(&mut a.data, k, r.get(k))?;
            }
        }
        scalar => {
            for k in 0..n {
                set_elem(&mut a.data, k, scalar.clone())?;
            }
        }
    }
    Ok(())
}
