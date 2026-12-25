//! Built-in functions (the Rust-implemented part of the standard library).
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R};
use crate::lower::BinOp;
use crate::value::*;
use tuar_syntax::fmt::fmt_float;
use std::rc::Rc;

pub type Kw<'a> = &'a [(Sym, Value)];

// ------------------------------------------------------------------------------------ helpers

pub fn kwarg<'a>(kw: Kw<'a>, name: &str) -> Option<&'a Value> {
    kw.iter().find(|(k, _)| &**k == name).map(|(_, v)| v)
}

pub fn nargs(it: &Interp, name: &str, a: &[Value], lo: usize, hi: usize) -> Result<(), Ctrl> {
    if a.len() < lo || a.len() > hi {
        let tys = a.iter().map(|x| format!("::{}", it.type_name_of(x))).collect::<Vec<_>>().join(", ");
        return Err(it.err(format!("MethodError: no method matching {name}({tys})")));
    }
    Ok(())
}

pub fn no_method(it: &Interp, name: &str, a: &[Value]) -> Ctrl {
    let tys = a.iter().map(|x| format!("::{}", it.type_name_of(x))).collect::<Vec<_>>().join(", ");
    it.err(format!("MethodError: no method matching {name}({tys})"))
}

pub fn to_f64(it: &Interp, v: &Value) -> Result<f64, Ctrl> {
    v.as_f64().ok_or_else(|| {
        let t = it.type_name_of(v);
        it.err(format!("MethodError: expected a number, got a value of type {t}"))
    })
}

pub fn to_i64(it: &Interp, v: &Value) -> Result<i64, Ctrl> {
    match v {
        Value::Int(i) => Ok(*i),
        Value::Bool(b) => Ok(*b as i64),
        Value::Float(x) if x.fract() == 0.0 => Ok(*x as i64),
        Value::Float(x) => Err(it.err(format!("InexactError: Int64({})", fmt_float(*x)))),
        Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_) => crate::ints::to_int_s(v).unwrap().map_err(|m| it.err(m)),
        other => {
            let t = it.type_name_of(other);
            Err(it.err(format!("MethodError: expected an integer, got a value of type {t}")))
        }
    }
}

/// Dimensions given as `f(3, 4)` or `f((3, 4))`.
pub fn dims_from(it: &Interp, a: &[Value]) -> Result<Vec<usize>, Ctrl> {
    let a = if let [Value::Tuple(t)] = a { t } else { a };
    let dims = a.iter().map(|x| to_i64(it, x).map(|i| uz(i.max(0)))).collect::<Result<Vec<_>, _>>()?;
    // more 8-byte elements than there are addresses for
    if dims.iter().try_fold(1usize, |n, d| n.checked_mul(*d)).is_none_or(|n| n > isize::MAX as usize / 8) && !dims.contains(&0) {
        return Err(it.err(format!("OutOfMemoryError: an array of size {} is too large", dims.iter().map(|d| d.to_string()).collect::<Vec<_>>().join("×"))));
    }
    Ok(dims)
}

/// All elements of an iterable value.
pub fn values_of(it: &mut Interp, v: &Value) -> Result<Vec<Value>, Ctrl> {
    let src = it.iter_source(v.clone())?;
    Ok((0..src.len()).map(|i| src.get(i)).collect())
}

/// Numeric elements as f64 (arrays, ranges, tuples).
pub fn f64s(it: &mut Interp, v: &Value) -> Result<Vec<f64>, Ctrl> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Ok(d.clone()),
            ArrData::I64(d) => Ok(d.iter().map(|x| *x as f64).collect()),
            ArrData::Bool(d) => Ok(d.iter().map(|x| *x as i64 as f64).collect()),
            ArrData::Any(d) => d.iter().map(|x| to_f64(it, x)).collect(),
            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
        },
        Value::Range(r) => Ok((0..r.len()).map(|i| r.get(i).as_f64().unwrap()).collect()),
        other => {
            let vals = values_of(it, other)?;
            vals.iter().map(|x| to_f64(it, x)).collect()
        }
    }
}

fn arr_f64(v: Vec<f64>, dims: Vec<usize>) -> Value {
    Value::arr(Array { dims, data: ArrData::F64(v) })
}

pub fn print_string(it: &mut Interp, v: &Value) -> Result<String, Ctrl> {
    if let Some(s) = crate::meta::show_code(it, v, true) {
        return Ok(s);
    }
    match v {
        Value::Str(_) | Value::Char(_) | Value::Sym(_) | Value::Fix(..) => Ok(it.types.print_str(v)),
        Value::Func(fid) => Ok(it.fns[*fid as usize].name.to_string()),
        // a `print` method of its own
        Value::Struct(_) | Value::MStruct(_) if it.has_method("print", &[Type::Any, type_of_simple(v)]) => {
            let io = new_iobuffer(it);
            it.call_global("print", &mut vec![io.clone(), v.clone()])?;
            Ok(take_iobuffer(&io))
        }
        _ => show_string(it, v),
    }
}

pub fn show_string(it: &mut Interp, v: &Value) -> Result<String, Ctrl> {
    if let Value::Func(fid) = v {
        // Julia shows a generic function as its name, qualified unless it is Base's (Julia 1.11)
        let f = &it.fns[*fid as usize];
        return Ok(if f.base { f.name.to_string() } else { format!("Main.{}", f.name) });
    }
    if let Some(s) = crate::meta::show_code(it, v, false) {
        return Ok(s);
    }
    if let Some(s) = user_show(it, v)? {
        return Ok(s);
    }
    with_custom(it, v, |it| it.types.show(v))
}

/// Run `f`, which shows `v`, with the forms of the objects inside `v` that have a `show` method (or
/// are functions) at hand.
fn with_custom(it: &mut Interp, v: &Value, f: impl FnOnce(&Interp) -> String) -> Result<String, Ctrl> {
    let mut map = std::collections::HashMap::new();
    collect_custom(it, v, &mut map, true)?;
    let saved = it.types.custom.replace(map);
    let s = f(it);
    it.types.custom.replace(saved);
    Ok(s)
}

fn collect_custom(it: &mut Interp, v: &Value, map: &mut std::collections::HashMap<usize, String>, top: bool) -> Result<(), Ctrl> {
    match v {
        Value::Struct(_) | Value::MStruct(_) => {
            let k = object_key(v).unwrap();
            if map.contains_key(&k) {
                return Ok(());
            }
            if !top {
                let s = match crate::meta::show_code(it, v, false) {
                    Some(s) => Some(s),
                    None => user_show(it, v)?,
                };
                if let Some(s) = s {
                    map.insert(k, s);
                    return Ok(());
                }
            }
            let fields = match v {
                Value::Struct(s) => s.fields.clone(),
                Value::MStruct(s) => s.borrow().fields.clone(),
                _ => vec![],
            };
            for x in &fields {
                collect_custom(it, x, map, false)?;
            }
        }
        Value::Func(_) => {
            let s = show_string(it, v)?;
            map.insert(object_key(v).unwrap(), s);
        }
        Value::Arr(a) => {
            if let ArrData::Any(d) = &a.data {
                for x in d {
                    collect_custom(it, x, map, false)?;
                }
            }
        }
        Value::Tuple(t) => {
            for x in t.iter() {
                collect_custom(it, x, map, false)?;
            }
        }
        Value::NamedTuple(nt) => {
            for x in &nt.1 {
                collect_custom(it, x, map, false)?;
            }
        }
        Value::Pair(p) => {
            collect_custom(it, &p.0, map, false)?;
            collect_custom(it, &p.1, map, false)?;
        }
        Value::Dict(d) => {
            for (k, x) in d.iter() {
                collect_custom(it, k, map, false)?;
                collect_custom(it, x, map, false)?;
            }
        }
        Value::Cell(c) => {
            let x = crate::value::cell_get(c);
            collect_custom(it, &x, map, false)?;
        }
        _ => {}
    }
    Ok(())
}

/// User-defined `show(io, x)` for structs: call it with a string buffer.
fn user_show(it: &mut Interp, v: &Value) -> Result<Option<String>, Ctrl> {
    if !matches!(v, Value::Struct(_) | Value::MStruct(_)) {
        return Ok(None);
    }
    let fid = it.builtin_fid("show");
    if it.fns[fid as usize].methods.is_empty() {
        return Ok(None);
    }
    let io = new_iobuffer(it);
    let mut args = vec![io.clone(), v.clone()];
    it.call_fid(fid, &mut args, &[], None)?;
    Ok(Some(take_iobuffer(&io)))
}

// IO buffers are mutable structs registered at startup: `data` (the contents), `ptr` (the byte
// index of the next read; writes append and move it to the end, as Julia's position) and `path`
// (`nothing`, or the file `close` writes `data` to: `open(path, "w")`).
fn new_iobuffer(it: &mut Interp) -> Value {
    let def = iobuffer_def(it);
    Value::MStruct(Rc::new(std::cell::RefCell::new(StructVal { def, fields: vec![Value::str(""), Value::Int(1), Value::Nothing] })))
}

fn iobuffer_def(it: &Interp) -> u32 {
    match it.global_value("IOBuffer") {
        Some(Value::Type(t)) => match **t {
            Type::Struct(id) => id,
            _ => 0,
        },
        _ => 0,
    }
}

/// `IOContext(io, :color => true, ...)`: an IOBuffer whose first field is the stream it writes
/// to, and whose second is its properties, a tuple of pairs (the last one set wins).
fn b_iocontext(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.is_empty() || !is_io(it, &a[0]) {
        return Err(no_method(it, "IOContext", a));
    }
    let io = a.remove(0);
    let mut props = Vec::new();
    for x in a.drain(..) {
        match &x {
            Value::Pair(_) => props.push(x),
            // the properties of another stream
            _ if is_io(it, &x) => props.extend(io_properties(&x)),
            _ => return Err(it.err("MethodError: IOContext takes a stream, then `:key => value` pairs or another stream")),
        }
    }
    let ctx = new_iobuffer(it);
    if let Value::MStruct(m) = &ctx {
        m.borrow_mut().fields[0] = io;
        m.borrow_mut().fields[1] = Value::tuple(props);
    }
    Ok(ctx)
}

/// All properties set on `io`, the innermost stream's first.
fn io_properties(io: &Value) -> Vec<Value> {
    let Value::MStruct(m) = io else { return Vec::new() };
    let m = m.borrow();
    let Value::Tuple(ps) = &m.fields[1] else { return Vec::new() };
    let mut out = io_properties(&m.fields[0]);
    out.extend(ps.iter().cloned());
    out
}

/// `get(io, :key, default)`
pub(crate) fn io_property(io: &Value, key: &Value) -> Option<Value> {
    io_properties(io).into_iter().rev().find_map(|p| match p {
        Value::Pair(p) if egal(&p.0, key) => Some(p.1.clone()),
        _ => None,
    })
}

fn take_iobuffer(io: &Value) -> String {
    match io {
        Value::MStruct(s) => match &s.borrow().fields[0] {
            Value::Str(s) => s.to_string(),
            inner @ Value::MStruct(_) => take_iobuffer(inner),
            _ => String::new(),
        },
        _ => String::new(),
    }
}

pub(crate) fn is_io(it: &Interp, v: &Value) -> bool {
    match v {
        Value::MStruct(s) => s.borrow().def == iobuffer_def(it),
        Value::Sym(s) => matches!(&**s, "stdout" | "stderr"),
        _ => false,
    }
}

fn io_write(it: &mut Interp, io: &Value, s: &str) {
    // an IOContext: to the stream it wraps
    if let Value::MStruct(m) = io {
        let inner = m.borrow().fields[0].clone();
        if !matches!(inner, Value::Str(_)) {
            return io_write(it, &inner, s);
        }
    }
    match io {
        Value::MStruct(m) => {
            let mut b = m.borrow_mut();
            let cur = match &b.fields[0] {
                Value::Str(x) => x.to_string(),
                _ => String::new(),
            };
            b.fields[0] = Value::str(&(cur + s));
            let n = b.fields[0].clone();
            if let Value::Str(x) = n {
                b.fields[1] = Value::Int(x.len() as i64 + 1);
            }
        }
        Value::Sym(n) if &**n == "stderr" && !it.capture => {
            it.flush_out();
            eprint!("{s}");
        }
        _ => it.write_out(s),
    }
}

pub fn egal(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Nothing, Value::Nothing) | (Value::Missing, Value::Missing) => true,
        (Value::Pair(x), Value::Pair(y)) => egal(&x.0, &y.0) && egal(&x.1, &y.1),
        (Value::Dict(x), Value::Dict(y)) => Rc::ptr_eq(x, y),
        (Value::Cell(x), Value::Cell(y)) => Rc::ptr_eq(x, y),
        (Value::Ptr(x), Value::Ptr(y)) => x.addr == y.addr && x.t == y.t,
        (Value::NamedTuple(x), Value::NamedTuple(y)) => x.0 == y.0 && x.1.iter().zip(&y.1).all(|(p, q)| egal(p, q)),
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => x.to_bits() == y.to_bits(),
        (Value::Fix(x, v), Value::Fix(y, w)) => x == y && v == w,
        // (Julia's BigInts and BigFloats are compared by identity)
        (Value::BigInt(x), Value::BigInt(y)) => Rc::ptr_eq(x, y),
        (Value::BigFloat(x), Value::BigFloat(y)) => Rc::ptr_eq(x, y),
        (Value::Char(x), Value::Char(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Sym(x), Value::Sym(y)) => x == y,
        (Value::Arr(x), Value::Arr(y)) => Rc::ptr_eq(x, y),
        (Value::Tuple(x), Value::Tuple(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| egal(p, q)),
        (Value::Struct(x), Value::Struct(y)) => x.def == y.def && x.fields.iter().zip(&y.fields).all(|(p, q)| egal(p, q)),
        (Value::MStruct(x), Value::MStruct(y)) => Rc::ptr_eq(x, y),
        (Value::Func(x), Value::Func(y)) => x == y,
        // (a closure is an immutable object of its captured values, as in Julia)
        (Value::Closure(x), Value::Closure(y)) => Rc::ptr_eq(x, y) || (Rc::ptr_eq(&x.lambda, &y.lambda) && x.captures.len() == y.captures.len() && x.captures.iter().zip(&y.captures).all(|(p, q)| egal(p, q))),
        (Value::Type(x), Value::Type(y)) => x == y,
        (Value::Val(x), Value::Val(y)) => x == y,
        // (immutable, compared by contents as Julia's bits types are)
        (Value::Gpu(x), Value::Gpu(y)) => Rc::ptr_eq(x, y),
        (Value::SArr(x), Value::SArr(y)) => x.dims == y.dims && (0..x.len()).all(|i| egal(&x.get(i), &y.get(i))),
        (Value::Range(x), Value::Range(y)) => x == y,
        (Value::Foreign(x), Value::Foreign(y)) => Rc::ptr_eq(x, y) || (x.rt == y.rt && x.id == y.id),
        _ => false,
    }
}

fn values_equal(it: &mut Interp, a: &Value, b: &Value) -> Result<bool, Ctrl> {
    if let Some(r) = crate::ints::num_eq(a, b) {
        return Ok(r);
    }
    Ok(match (a, b) {
        (Value::Int(_) | Value::Float(_) | Value::Bool(_), Value::Int(_) | Value::Float(_) | Value::Bool(_)) => match (a, b) {
            (Value::Int(x), Value::Int(y)) => x == y,
            _ => a.as_f64() == b.as_f64(),
        },
        (Value::Arr(_) | Value::SArr(_) | Value::Range(_), Value::Arr(_) | Value::SArr(_) | Value::Range(_)) => {
            let (da, db) = (dims_of(a), dims_of(b));
            if da != db {
                return Ok(false);
            }
            if let (Value::Range(p), Value::Range(q)) = (a, b) {
                if let (Range::Int { start, step, .. }, Range::Int { start: start2, step: step2, .. }) = (&**p, &**q) {
                    let n = p.count();
                    return Ok(n == q.count() && (n == 0 || start == start2 && (n == 1 || step == step2)));
                }
            }
            let (va, vb) = (values_of(it, a)?, values_of(it, b)?);
            for (x, y) in va.iter().zip(&vb) {
                if !values_equal(it, x, y)? {
                    return Ok(false);
                }
            }
            true
        }
        (Value::Tuple(x), Value::Tuple(y)) => {
            if x.len() != y.len() {
                return Ok(false);
            }
            for (p, q) in x.iter().zip(y.iter()) {
                if !values_equal(it, p, q)? {
                    return Ok(false);
                }
            }
            true
        }
        // (pointers of different types to one address are equal, not identical)
        (Value::Ptr(x), Value::Ptr(y)) => x.addr == y.addr,
        (Value::Struct(x), Value::Struct(y)) => {
            if x.def != y.def {
                return Ok(false);
            }
            for (p, q) in x.fields.iter().zip(&y.fields) {
                if !values_equal(it, p, q)? {
                    return Ok(false);
                }
            }
            true
        }
        (Value::Pair(x), Value::Pair(y)) => values_equal(it, &x.0, &y.0)? && values_equal(it, &x.1, &y.1)?,
        (Value::NamedTuple(x), Value::NamedTuple(y)) => {
            if x.0 != y.0 {
                return Ok(false);
            }
            for (p, q) in x.1.iter().zip(&y.1) {
                if !values_equal(it, p, q)? {
                    return Ok(false);
                }
            }
            true
        }
        (Value::MStruct(x), Value::MStruct(y)) if !Rc::ptr_eq(x, y) => match (crate::meta::expr_parts(it, a), crate::meta::expr_parts(it, b)) {
            (Some((h, p)), Some((g, q))) => {
                if h != g || p.len() != q.len() {
                    return Ok(false);
                }
                for (x, y) in p.iter().zip(&q) {
                    if !values_equal(it, x, y)? {
                        return Ok(false);
                    }
                }
                true
            }
            _ => false,
        },
        (Value::Dict(x), Value::Dict(y)) => {
            if x.set != y.set || x.len() != y.len() {
                return Ok(false);
            }
            for (k, v) in x.iter() {
                match y.get(k) {
                    Some(w) if x.set || values_equal(it, v, w)? => {}
                    _ => return Ok(false),
                }
            }
            true
        }
        _ => egal(a, b),
    })
}

/// `a == b` with `missing`: `missing` unless an element decides it.
fn equal_missing(it: &mut Interp, a: &Value, b: &Value) -> R {
    if matches!(a, Value::Missing) || matches!(b, Value::Missing) {
        return Ok(Value::Missing);
    }
    let has = |v: &Value| match v {
        Value::Arr(x) => matches!(&x.data, ArrData::Any(d) if d.iter().any(|e| matches!(e, Value::Missing))),
        Value::Tuple(t) => t.iter().any(|e| matches!(e, Value::Missing)),
        _ => false,
    };
    if has(a) || has(b) {
        if dims_of(a) != dims_of(b) {
            return Ok(Value::Bool(false));
        }
        let (va, vb) = (values_of(it, a)?, values_of(it, b)?);
        if va.len() != vb.len() {
            return Ok(Value::Bool(false));
        }
        let mut r = Value::Bool(true);
        for (x, y) in va.iter().zip(&vb) {
            match equal_missing(it, x, y)? {
                Value::Bool(false) => return Ok(Value::Bool(false)),
                Value::Missing => r = Value::Missing,
                _ => {}
            }
        }
        return Ok(r);
    }
    Ok(Value::Bool(values_equal(it, a, b)?))
}

fn dims_of(v: &Value) -> Vec<usize> {
    match v {
        Value::Arr(a) | Value::SArr(a) => a.dims.clone(),
        Value::Range(r) => vec![r.len()],
        _ => vec![],
    }
}

/// Julia `isless` ordering (NaN last, strings lexicographic, tuples lexicographic).
pub fn isless(it: &mut Interp, a: &Value, b: &Value) -> Result<bool, Ctrl> {
    if let Some(r) = crate::ints::isless(a, b) {
        return Ok(r);
    }
    Ok(match (a, b) {
        (Value::Int(x), Value::Int(y)) => x < y,
        (Value::Float(x), Value::Float(y)) => isless_f64(x, y).is_lt(),
        (Value::Missing, _) => false,
        (_, Value::Missing) => true,
        (Value::Pair(x), Value::Pair(y)) => isless(it, &x.0, &y.0)? || (crate::dict::isequal(&x.0, &y.0) && isless(it, &x.1, &y.1)?),
        (Value::Str(x), Value::Str(y)) => x < y,
        (Value::Sym(x), Value::Sym(y)) => x < y,
        (Value::Char(x), Value::Char(y)) => x < y,
        (Value::Bool(x), Value::Bool(y)) => !x & y,
        (Value::Tuple(x), Value::Tuple(y)) => {
            for (p, q) in x.iter().zip(y.iter()) {
                if isless(it, p, q)? {
                    return Ok(true);
                }
                if isless(it, q, p)? {
                    return Ok(false);
                }
            }
            x.len() < y.len()
        }
        // element by element, then the shorter first
        (Value::Arr(x), Value::Arr(y)) if x.dims.len() == 1 && y.dims.len() == 1 => {
            for i in 0..x.len().min(y.len()) {
                let (p, q) = (x.get(i), y.get(i));
                if isless(it, &p, &q)? {
                    return Ok(true);
                }
                if isless(it, &q, &p)? {
                    return Ok(false);
                }
            }
            x.len() < y.len()
        }
        _ => match (a.as_f64(), b.as_f64()) {
            (Some(x), Some(y)) => {
                if x.is_nan() {
                    false
                } else if y.is_nan() {
                    true
                } else {
                    x < y
                }
            }
            _ => {
                let fid = it.builtin_fid("isless");
                if it.fns[fid as usize].methods.is_empty() {
                    return Err(no_method(it, "isless", &[a.clone(), b.clone()]));
                }
                let r = it.call_fid(fid, &mut vec![a.clone(), b.clone()], &[], None)?;
                matches!(r, Value::Bool(true))
            }
        },
    })
}

// --------------------------------------------------------------------------------- conversion

pub fn convert_to(it: &mut Interp, t: &Type, v: Value) -> R {
    if it.types.isa(&v, t) {
        return Ok(v);
    }
    match (t, &v) {
        (Type::Float64 | Type::AbstractFloat, Value::Int(i)) => Ok(Value::Float(*i as f64)),
        (Type::Float64 | Type::AbstractFloat, Value::Bool(b)) => Ok(Value::Float(*b as i64 as f64)),
        (Type::Int64 | Type::Integer, Value::Float(x)) => {
            if x.fract() == 0.0 && x.abs() < 9.2e18 {
                Ok(Value::Int(*x as i64))
            } else {
                Err(it.err(format!("InexactError: Int64({})", fmt_float(*x))))
            }
        }
        (Type::Int64 | Type::Integer, Value::Bool(b)) => Ok(Value::Int(*b as i64)),
        (Type::Tuple(Some(ts)), Value::Tuple(xs)) if ts.len() == xs.len() => {
            let ys = ts.iter().zip(xs.iter()).map(|(t, x)| convert_to(it, t, x.clone())).collect::<Result<Vec<_>, _>>()?;
            Ok(Value::tuple(ys))
        }
        (Type::Fix(w), _) => crate::ints::to_fix(it, *w, &v),
        (Type::BigInt, _) => crate::ints::to_bigint(it, &v),
        (Type::BigFloat, _) => match crate::ints::convert_s(t, &v) {
            Ok(Some(x)) => Ok(x),
            Ok(None) => Err(no_method(it, "BigFloat", &[v.clone()])),
            Err(m) => Err(it.err(m)),
        },
        (Type::Unsigned, Value::Int(_) | Value::Bool(_)) => crate::ints::to_fix(it, IW::U64, &v),
        (Type::Integer | Type::Signed, Value::Fix(..) | Value::BigInt(_)) => Ok(v),
        (Type::Unsigned, Value::Fix(_, w)) if !w.signed() => Ok(v),
        (Type::Int64 | Type::Integer | Type::Signed, Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_)) => crate::ints::to_int(it, &v).unwrap(),
        (Type::AbstractFloat | Type::Real | Type::Number, Value::BigFloat(_)) => Ok(v),
        (Type::Float64 | Type::AbstractFloat, Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_)) => Ok(Value::Float(crate::ints::to_f64(&v).unwrap())),
        (Type::Bool, Value::Fix(b, _)) if b.get() <= 1 => Ok(Value::Bool(b.get() == 1)),
        (Type::Bool, Value::Int(0)) => Ok(Value::Bool(false)),
        (Type::Bool, Value::Int(1)) => Ok(Value::Bool(true)),
        // `convert(Union{Missing, Float64}, 1)`
        (Type::Union(ts), _) => {
            for t in ts {
                if !matches!(t, Type::Nothing | Type::Missing) {
                    if let Ok(x) = convert_to(it, t, v.clone()) {
                        return Ok(x);
                    }
                }
            }
            let (from, to) = (it.type_name_of(&v), it.types.type_name(t));
            Err(it.err(format!("MethodError: Cannot `convert` an object of type {from} to an object of type {to}")))
        }
        (Type::Param(g @ (Gen::Dict | Gen::Set), ps), Value::Dict(d)) if d.set == (*g == Gen::Set) => crate::dict::convert_dict(it, ps, &d.clone()),
        (Type::Param(Gen::Ptr | Gen::Cstring, _), Value::Ptr(_)) => crate::ffi::to_ptr(it, t, &v),
        (Type::Param(Gen::Pair, ps), Value::Pair(p)) => {
            let mut args = vec![p.0.clone(), p.1.clone()];
            crate::dict::construct(it, Gen::Pair, ps, &mut args, true)
        }
        (Type::Array(Some(e), _), Value::Arr(_) | Value::Range(_)) => {
            let vals = values_of(it, &v)?;
            let dims = dims_of(&v);
            let mut out = Vec::with_capacity(vals.len());
            for x in vals {
                out.push(convert_to(it, e, x)?);
            }
            Ok(Value::arr(typed_array(it, e, out, dims)?))
        }
        (Type::Array(None, _), Value::Range(_)) => {
            let vals = values_of(it, &v)?;
            let n = vals.len();
            Ok(Value::arr(Array::from_values(vals, vec![n])))
        }
        _ => {
            let from = it.type_name_of(&v);
            let to = it.types.type_name(t);
            Err(it.err(format!("MethodError: Cannot `convert` an object of type {from} to an object of type {to}")))
        }
    }
}

pub fn typed_array(it: &mut Interp, e: &Type, vals: Vec<Value>, dims: Vec<usize>) -> Result<Array, Ctrl> {
    let data = match e {
        Type::Float64 => ArrData::F64(vals.iter().map(|x| to_f64(it, x)).collect::<Result<_, _>>()?),
        Type::Int64 => ArrData::I64(vals.iter().map(|x| to_i64(it, x)).collect::<Result<_, _>>()?),
        Type::Bool => ArrData::Bool(vals.iter().map(|x| matches!(x, Value::Bool(true))).collect()),
        _ => ArrData::Any(AnyVec::typed(vals, e)),
    };
    Ok(Array { dims, data })
}

pub fn typed_vector(it: &mut Interp, t: &Type, vals: Vec<Value>) -> R {
    // `SA[1, 2.0]`
    if let Type::SArr(..) = t {
        return Ok(Value::SArr(Rc::new(Array::from_values(vals.clone(), vec![vals.len()]))));
    }
    let n = vals.len();
    let mut out = Vec::with_capacity(n);
    for v in vals {
        out.push(convert_to(it, t, v)?);
    }
    Ok(Value::arr(typed_array(it, t, out, vec![n])?))
}

fn filled(t: &Type, dims: Vec<usize>, v: f64) -> Array {
    let n: usize = dims.iter().product();
    let data = match t {
        Type::Int64 => ArrData::I64(vec![v as i64; n]),
        Type::Fix(w) => ArrData::Any(AnyVec::typed(vec![crate::ints::fix(v as i64 as u128, *w); n], t)),
        Type::BigInt => ArrData::Any(AnyVec::typed(vec![crate::ints::big((v as i64).into()); n], t)),
        Type::BigFloat => ArrData::Any(AnyVec::typed(vec![crate::ints::promote_to(&Value::Float(v), t); n], t)),
        Type::Bool => ArrData::Bool(vec![v != 0.0; n]),
        Type::Float64 | Type::AbstractFloat | Type::Real | Type::Number => ArrData::F64(vec![v; n]),
        Type::Any => ArrData::Any(AnyVec::typed(vec![if v == 0.0 { Value::Nothing } else { Value::Float(v) }; n], t)),
        Type::Union(ts) if ts.contains(&Type::Missing) => ArrData::Any(AnyVec::typed(vec![Value::Missing; n], t)),
        Type::Union(ts) if ts.contains(&Type::Nothing) => ArrData::Any(AnyVec::typed(vec![Value::Nothing; n], t)),
        Type::Param(Gen::Ptr, _) => ArrData::Any(AnyVec::typed(vec![crate::ffi::ptr_value(0, t.clone()); n], t)),
        _ => ArrData::Any(AnyVec::typed(vec![Value::Undef; n], t)),
    };
    Array { dims, data }
}

/// Calling a type: conversion (`Float64(3)`), struct construction, `Vector{T}(undef, n)`.
/// An array as a fixed-size one (`@SVector [1, 2]`, `SA[1 2; 3 4]`).
fn static_of(it: &mut Interp, v: Value) -> R {
    match v {
        Value::Arr(a) | Value::SArr(a) => Ok(Value::SArr(a)),
        Value::Tuple(t) => Ok(Value::SArr(Rc::new(Array::from_values(t.to_vec(), vec![t.len()])))),
        v => {
            let t = it.type_name_of(&v);
            Err(it.err(format!("MethodError: no fixed-size array from a {t}")))
        }
    }
}

fn b_static(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "#static", a, 1, 1)?;
    let v = a.pop().unwrap();
    static_of(it, v)
}

/// `SVector(1, 2, 3)`, `SVector{2, Int}(1.0, 2.0)`, `SVector((1, 2))`, `SVector{2}([1.0, 2.0])`,
/// `SMatrix{2, 2}(1, 2, 3, 4)` (column-major).
fn construct_static(it: &mut Interp, t: &Type, args: &mut Vec<Value>) -> R {
    let Type::SArr(nd, dims, elt) = t else { unreachable!() };
    let (vals, from_dims) = match args.as_slice() {
        [Value::Tuple(x)] => (x.to_vec(), None),
        [Value::Arr(a) | Value::SArr(a)] => (a.to_values(), Some(a.dims.clone())),
        _ => (std::mem::take(args), None),
    };
    let shape = match (dims, nd) {
        (Some(d), _) => d.clone(),
        (None, Some(1) | None) => vec![vals.len()],
        (None, _) => match from_dims {
            Some(d) => d,
            None => return Err(it.err(format!("DimensionMismatch: No precise constructor for {} found. Length of input was {}.", it.types.type_name(t), vals.len()))),
        },
    };
    if shape.iter().product::<usize>() != vals.len() {
        return Err(it.err(format!("DimensionMismatch: No precise constructor for {} found. Length of input was {}.", it.types.type_name(t), vals.len())));
    }
    let a = match elt {
        Some(e) => {
            let mut out = Vec::with_capacity(vals.len());
            for v in vals {
                out.push(convert_to(it, e, v)?);
            }
            typed_array(it, e, out, shape)?
        }
        None => Array::from_values(vals, shape),
    };
    Ok(Value::SArr(Rc::new(a)))
}

/// The function that holds the methods a program adds to the constructor of a built-in type
/// (`Base.Float64(x::MyType) = ...`), which `construct` asks for a struct.
pub fn to_methods(t: &Type) -> Option<&'static str> {
    Some(match t {
        Type::Float64 => "#toFloat64",
        Type::Int64 => "#toInt64",
        Type::Bool => "#toBool",
        Type::String => "#toString",
        Type::Symbol => "#toSymbol",
        Type::Tuple(None) => "#toTuple",
        _ => return None,
    })
}

pub fn construct(it: &mut Interp, t: &Type, args: &mut Vec<Value>, kw: Kw) -> R {
    if let Type::SArr(..) = t {
        return construct_static(it, t, args);
    }
    // `Vector(v)`, `Tuple(v)` of a fixed-size array: an ordinary one
    for a in args.iter_mut() {
        if let Value::SArr(x) = a {
            *a = Value::Arr(x.clone());
        }
    }
    // a method `Float64(x::MyType)` of the program or the library
    if let ([v @ (Value::Struct(_) | Value::MStruct(_))], Some(name)) = (args.as_slice(), to_methods(t)) {
        if let Some(f) = it.builtin_id(name) {
            if it.dispatch_types(f, &[type_of_simple(v)]).is_some() {
                return it.call_fid(f, args, kw, None);
            }
        }
    }
    match t {
        Type::Struct(id) => {
            let ctor = it.types.structs[*id as usize].ctor;
            it.call_fid(ctor, args, kw, None)
        }
        Type::StructP(id, ps) => {
            let ps = ps.clone();
            construct_param(it, *id, &ps, args, kw)
        }
        Type::Float64 | Type::Int64 | Type::Bool | Type::Fix(_) | Type::BigInt | Type::BigFloat => {
            nargs(it, &it.types.type_name(t), args, 1, 1)?;
            let v = args.pop().unwrap();
            // `Int(red)` of an `@enum`
            if let (Value::Struct(s), Type::Int64) = (&v, t) {
                if s.fields.len() == 1 && &*it.types.structs[s.def as usize].fields[0] == "_enum" {
                    return Ok(s.fields[0].clone());
                }
            }
            if let (Type::Int64, Value::Char(c)) = (t, &v) {
                return Ok(Value::Int(*c as i64));
            }
            convert_to(it, t, v)
        }
        // Julia: String(::String), String(::Symbol), String(::AbstractVector{Char}); anything else
        // is a MethodError (use `string(x)`).
        Type::String => match args.as_slice() {
            [Value::Str(s)] => Ok(Value::Str(s.clone())),
            [Value::Sym(s)] => Ok(Value::str(s)),
            // bytes of UTF-8 text
            [Value::Arr(x)] if x.eltype() == Type::Fix(IW::U8) => Ok(Value::str(&String::from_utf8_lossy(&array_bytes(x)))),
            [v @ Value::Arr(_)] => {
                let mut s = String::new();
                for c in values_of(it, v)? {
                    match c {
                        Value::Char(c) => s.push(c),
                        _ => return Err(no_method(it, "String", args)),
                    }
                }
                Ok(Value::str(&s))
            }
            _ => Err(no_method(it, "String", args)),
        },
        Type::Char => match args.as_slice() {
            [Value::Int(i)] => Ok(Value::Char(char::from_u32(*i as u32).unwrap_or('\u{fffd}'))),
            [x @ Value::Fix(..)] => Ok(Value::Char(char::from_u32(crate::ints::to_i64(x).unwrap_or(-1) as u32).unwrap_or('\u{fffd}'))),
            _ => Err(no_method(it, "Char", args)),
        },
        Type::Symbol => match args.as_slice() {
            [Value::Str(s)] => Ok(Value::Sym(Rc::from(&**s))),
            [Value::Sym(s)] => Ok(Value::Sym(s.clone())),
            [] => Err(no_method(it, "Symbol", args)),
            _ => Ok(Value::Sym(Rc::from(print_args(it, args)?.as_str()))),
        },
        Type::Param(g, ps) => {
            let ps = ps.clone();
            crate::dict::construct(it, *g, &ps, args, true)
        }
        Type::Missing if args.is_empty() => Ok(Value::Missing),
        Type::Nothing if args.is_empty() => Ok(Value::Nothing),
        // `Val(x)`, `Val{x}()`
        Type::Val(None) if args.len() == 1 => match ValP::of(&args[0]) {
            Some(p) => Ok(Value::Val(Rc::new(p))),
            None => {
                let t = it.type_name_of(&args[0]);
                Err(it.err(format!("TypeError: in Type, in parameter, expected Type, got a value of type {t}")))
            }
        },
        Type::Val(Some(p)) if args.is_empty() => Ok(Value::Val(Rc::new(p.clone()))),
        // `Vector{Int}()`
        Type::Array(Some(e), Some(1)) if args.is_empty() => Ok(Value::arr(filled(e, vec![0], 0.0))),
        Type::Array(e, nd) => {
            if matches!(args.first(), Some(Value::Sym(s)) if &**s == "undef") {
                let dims = dims_from(it, &args[1..])?;
                if let Some(n) = nd {
                    if dims.len() != *n as usize {
                        return Err(it.err("DimensionMismatch: wrong number of dimensions for array constructor"));
                    }
                }
                let e = e.as_deref().cloned().unwrap_or(Type::Any);
                return Ok(Value::arr(filled(&e, dims, 0.0)));
            }
            // `Vector{Union{Missing, T}}(missing, n)`
            if args.len() >= 2 && matches!(args[0], Value::Missing | Value::Nothing) {
                let e = e.as_deref().cloned().unwrap_or(Type::Any);
                let dims = dims_from(it, &args[1..])?;
                let n: usize = dims.iter().product();
                let x = args[0].clone();
                return Ok(Value::arr(Array { dims, data: ArrData::Any(AnyVec::typed(vec![x; n], &e)) }));
            }
            // `Matrix(I, m, n)`, `Matrix{Float64}(I, m, n)`
            if args.len() == 3 && matches!(&args[0], Value::Struct(st) if &*it.types.structs[st.def as usize].name == "UniformScaling") && matches!(nd, None | Some(2)) {
                let Value::Struct(st) = &args[0] else { unreachable!() };
                let lam = st.fields[0].clone();
                let zero = match &lam {
                    Value::Bool(_) => Value::Bool(false),
                    Value::Int(_) => Value::Int(0),
                    Value::Float(_) => Value::Float(0.0),
                    _ => return Err(no_method(it, "Array", args)),
                };
                let dims = dims_from(it, &args[1..])?;
                let (m, n) = (dims[0], dims[1]);
                let mut data = vec![zero; m * n];
                for i in 0..m.min(n) {
                    data[i + i * m] = lam.clone();
                }
                let a = Value::arr(Array::from_values(data, vec![m, n]));
                return match e {
                    Some(e) => convert_to(it, &Type::Array(Some(e.clone()), Some(2)), a),
                    None => Ok(a),
                };
            }
            if args.len() == 1 {
                let mut v = args.pop().unwrap();
                // a method `Array(x::MyType)`
                if let (Value::Struct(_), Some(f)) = (&v, it.builtin_id("#toarray")) {
                    if it.dispatch_types(f, &[type_of_simple(&v)]).is_some() {
                        return it.call_value(&Value::Func(f), &mut vec![v], &[]);
                    }
                }
                // `Matrix(df)`: a data frame's columns side by side
                if matches!(&v, Value::Struct(st) if &*it.types.structs[st.def as usize].name == "DataFrame") && matches!(nd, None | Some(2)) {
                    it.load_stdlib_name("_df_matrix").map_err(|e| Ctrl::Err(Box::new(e)))?;
                    v = it.call_global("_df_matrix", &mut vec![v])?;
                }
                return match e {
                    Some(e) => convert_to(it, &Type::Array(Some(e.clone()), *nd), v),
                    None => collect(it, &mut vec![v], &[]),
                };
            }
            Err(no_method(it, "Array", args))
        }
        Type::Tuple(_) => {
            let v = args.pop().unwrap_or(Value::tuple(vec![]));
            Ok(Value::tuple(values_of(it, &v)?))
        }
        // `NamedTuple(kw)` (keyword arguments are a NamedTuple in Tuar) and `NamedTuple()`
        Type::NamedTuple if matches!(args.as_slice(), [Value::NamedTuple(_)]) => Ok(args.pop().unwrap()),
        Type::NamedTuple if args.is_empty() => Ok(Value::NamedTuple(Rc::new((vec![], vec![])))),
        // `NamedTuple(d)`: from a Dict, or any collection of `Symbol => value` pairs
        Type::NamedTuple if args.len() == 1 => {
            let v = args.pop().unwrap();
            let (mut names, mut vals) = (Vec::new(), Vec::new());
            for p in values_of(it, &v)? {
                match p {
                    Value::Pair(kv) if matches!(kv.0, Value::Sym(_)) => {
                        let Value::Sym(k) = &kv.0 else { unreachable!() };
                        names.push(k.clone());
                        vals.push(kv.1.clone());
                    }
                    _ => return Err(it.err("NamedTuple(x): `x` must hold `Symbol => value` pairs")),
                }
            }
            Ok(Value::NamedTuple(Rc::new((names, vals))))
        }
        // `Colon()`
        Type::FnOf(f) if it.types.colon == Some(*f) => Ok(Value::Func(*f)),
        _ => {
            let n = it.types.type_name(t);
            Err(it.err(format!("cannot construct a value of type {n}")))
        }
    }
}

// ------------------------------------------------------------------------- concatenation

pub fn hcat_values(it: &mut Interp, vals: Vec<Value>) -> R {
    if vals.iter().all(|v| !matches!(v, Value::Arr(_) | Value::Range(_))) {
        let n = vals.len();
        return Ok(Value::arr(Array::from_values(vals, vec![1, n])));
    }
    // columns: each vector → one column, each matrix → its columns
    let mut cols: Vec<Vec<Value>> = Vec::new();
    let mut rows = None;
    for v in &vals {
        let (m, ncol, items) = match v {
            Value::Arr(a) if a.dims.len() == 2 => (a.dims[0], a.dims[1], a.to_values()),
            Value::Arr(a) => (a.len(), 1, a.to_values()),
            Value::Range(_) => {
                let items = values_of(it, v)?;
                (items.len(), 1, items)
            }
            scalar => (1, 1, vec![scalar.clone()]),
        };
        if *rows.get_or_insert(m) != m {
            return Err(it.err("ArgumentError: number of rows of each array must match"));
        }
        for j in 0..ncol {
            cols.push(items[j * m..(j + 1) * m].to_vec());
        }
    }
    let m = rows.unwrap_or(0);
    let n = cols.len();
    Ok(Value::arr(Array::from_values(cols.into_iter().flatten().collect(), vec![m, n])))
}

/// `NamedTuple{names}(values)`
fn b_namedtuple(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let names = values_of(it, &a[0])?;
    let vals = match &a[1] {
        Value::NamedTuple(nt) => {
            let mut out = Vec::new();
            for n in &names {
                match nt.0.iter().position(|k| matches!(n, Value::Sym(s) if s == k)) {
                    Some(i) => out.push(nt.1[i].clone()),
                    None => return Err(it.err("ArgumentError: names not found in the named tuple")),
                }
            }
            out
        }
        v => values_of(it, &v.clone())?,
    };
    let syms: Vec<Sym> = names.iter().filter_map(|n| if let Value::Sym(s) = n { Some(s.clone()) } else { None }).collect();
    if syms.len() != vals.len() {
        return Err(it.err("ArgumentError: wrong number of values for the named tuple"));
    }
    Ok(Value::NamedTuple(Rc::new((syms, vals))))
}

/// `isdefined(m, :x)` (a module, by name) or `isdefined(s, :field)`
fn b_isdefined(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "isdefined", a, 2, 2)?;
    let Value::Sym(name) = &a[1] else { return Err(no_method(it, "isdefined", a)) };
    let name = name.to_string();
    Ok(Value::Bool(match &a[0] {
        Value::Sym(m) => match it.find_module(m.rsplit('.').next().unwrap_or(m)) {
            Some(k) => {
                let key = it.member_key(k, &name);
                it.global_value(&key).is_some() || it.modules[k].modules.contains_key(name.as_str())
            }
            None if &**m == "Main" => it.global_value_in(&name).is_some() || it.is_stdlib_name(&name) || it.find_module(&name).is_some(),
            None => it.is_stdlib_name(&name),
        },
        v @ (Value::Struct(_) | Value::MStruct(_)) => {
            let (Type::Struct(d) | Type::StructP(d, _)) = type_of_simple(v) else { return Ok(Value::Bool(false)) };
            let i = it.types.structs[d as usize].fields.iter().position(|f| **f == *name);
            let field = |i: usize| match v {
                Value::Struct(s) => !matches!(s.fields[i], Value::Undef),
                Value::MStruct(s) => !matches!(s.borrow().fields[i], Value::Undef),
                _ => false,
            };
            i.is_some_and(field)
        }
        Value::NamedTuple(nt) => nt.0.iter().any(|k| **k == *name),
        _ => return Err(no_method(it, "isdefined", a)),
    }))
}

fn b_os_name(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::str(std::env::consts::OS))
}

/// The environment variables, as a dictionary (`ENV`: a snapshot).
fn b_env(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    let mut d = crate::dict::Dict::new(false, Type::String, Type::String);
    for (k, v) in crate::host::env_vars() {
        d.insert(Value::str(&k), Value::str(&v));
    }
    Ok(Value::Dict(Rc::new(d)))
}

pub fn vcat_values(it: &mut Interp, vals: Vec<Value>) -> R {
    // all vectors/scalars → vector
    let all_vecish = vals.iter().all(|v| match v {
        Value::Arr(a) => a.dims.len() == 1,
        _ => true,
    });
    if all_vecish {
        if let [Value::Arr(_)] = vals[..] {
            return Ok(vals.into_iter().next().unwrap());
        }
        let mut out = Vec::new();
        for v in &vals {
            match v {
                Value::Arr(_) | Value::Range(_) => out.extend(values_of(it, v)?),
                s => out.push(s.clone()),
            }
        }
        let n = out.len();
        return Ok(Value::arr(Array::from_values(out, vec![n])));
    }
    // stack rows of matrices
    let mut blocks = Vec::new();
    let mut ncols = None;
    for v in &vals {
        let (m, n, items) = match v {
            Value::Arr(a) if a.dims.len() == 2 => (a.dims[0], a.dims[1], a.to_values()),
            Value::Arr(a) => (1, a.len(), a.to_values()),
            s => (1, 1, vec![s.clone()]),
        };
        if *ncols.get_or_insert(n) != n {
            return Err(it.err("ArgumentError: number of columns of each array must match"));
        }
        blocks.push((m, items));
    }
    let n = ncols.unwrap_or(0);
    let total_m: usize = blocks.iter().map(|b| b.0).sum();
    let mut out = vec![Value::Nothing; total_m * n];
    let mut r0 = 0;
    for (m, items) in blocks {
        for j in 0..n {
            for i in 0..m {
                out[(r0 + i) + j * total_m] = items[i + j * m].clone();
            }
        }
        r0 += m;
    }
    Ok(Value::arr(Array::from_values(out, vec![total_m, n])))
}

// ------------------------------------------------------------------------------- arithmetic

fn elementwise(it: &mut Interp, op: BinOp, a: &Value, b: &Value) -> R {
    let (da, db) = (dims_of(a), dims_of(b));
    if da != db {
        return Err(it.err(format!(
            "DimensionMismatch: dimensions must match: a has dims {:?}, b has dims {:?}",
            da, db
        )));
    }
    let f = it.builtin_fid(op.name());
    crate::broadcast::broadcast(it, &Value::Func(f), Some(op), vec![a.clone(), b.clone()])
}

fn arith(it: &mut Interp, op: BinOp, a: &mut Vec<Value>) -> R {
    if a.len() != 2 {
        if a.len() == 1 && op == BinOp::Sub {
            return neg(it, a, &[]);
        }
        if a.len() == 1 && (op == BinOp::Add || op == BinOp::Mul) {
            return Ok(a.pop().unwrap());
        }
        if a.len() > 2 && (op == BinOp::Add || op == BinOp::Mul) {
            let fid = it.builtin_fid(op.name());
            let mut acc = a[0].clone();
            for x in a[1..].iter() {
                acc = it.binop(op, fid, acc, x.clone())?;
            }
            return Ok(acc);
        }
        return Err(no_method(it, op.name(), a));
    }
    let y = a.pop().unwrap();
    let x = a.pop().unwrap();
    let fid = it.builtin_fid(op.name());
    if op == BinOp::Eq {
        return equal_missing(it, &x, &y);
    }
    if matches!(x, Value::Missing) || matches!(y, Value::Missing) {
        return Ok(Value::Missing);
    }
    if matches!(x, Value::Int(_) | Value::Float(_)) && matches!(y, Value::Int(_) | Value::Float(_)) {
        return it.binop(op, fid, x, y);
    }
    if let Some(r) = crate::ints::binop(it, op, &x, &y) {
        return r;
    }
    match (&x, &y) {
        (Value::Bool(_), _) | (_, Value::Bool(_)) if x.as_f64().is_some() && y.as_f64().is_some() => {
            let p = if let Value::Bool(b) = x { Value::Int(b as i64) } else { x };
            let q = if let Value::Bool(b) = y { Value::Int(b as i64) } else { y };
            it.binop(op, fid, p, q)
        }
        (Value::Arr(_) | Value::Range(_), Value::Arr(_) | Value::Range(_)) => match op {
            BinOp::Add | BinOp::Sub => elementwise(it, op, &x, &y),
            BinOp::Mul => crate::linalg::matmul(it, &x, &y),
            BinOp::Div => crate::linalg::rdiv(it, &x, &y),
            _ => Err(no_method(it, op.name(), &[x, y])),
        },
        (Value::Arr(_) | Value::Range(_), _) if y.as_f64().is_some() && matches!(op, BinOp::Mul | BinOp::Div) => {
            crate::broadcast::broadcast(it, &Value::Func(fid), Some(op), vec![x, y])
        }
        (_, Value::Arr(_) | Value::Range(_)) if x.as_f64().is_some() && op == BinOp::Mul => {
            crate::broadcast::broadcast(it, &Value::Func(fid), Some(op), vec![x, y])
        }
        (Value::Str(p), Value::Str(q)) if op == BinOp::Mul => Ok(Value::str(&format!("{p}{q}"))),
        (Value::Str(_) | Value::Char(_), Value::Str(_) | Value::Char(_)) if op == BinOp::Mul => {
            let p = it.types.print_str(&x);
            let q = it.types.print_str(&y);
            Ok(Value::str(&format!("{p}{q}")))
        }
        (Value::Str(p), Value::Int(n)) if op == BinOp::Pow => Ok(Value::str(&p.repeat(uz((*n).max(0))))),
        (Value::Str(p), Value::Str(q)) => match op {
            BinOp::Lt => Ok(Value::Bool(p < q)),
            BinOp::Le => Ok(Value::Bool(p <= q)),
            BinOp::Gt => Ok(Value::Bool(p > q)),
            BinOp::Ge => Ok(Value::Bool(p >= q)),
            BinOp::Eq => Ok(Value::Bool(p == q)),
            _ => Err(no_method(it, op.name(), &[x, y])),
        },
        (Value::Char(c), Value::Char(d)) if op == BinOp::Sub => Ok(Value::Int(*c as i64 - *d as i64)),
        (Value::Char(p), Value::Char(q)) => match op {
            BinOp::Lt => Ok(Value::Bool(p < q)),
            BinOp::Le => Ok(Value::Bool(p <= q)),
            BinOp::Gt => Ok(Value::Bool(p > q)),
            BinOp::Ge => Ok(Value::Bool(p >= q)),
            BinOp::Eq => Ok(Value::Bool(p == q)),
            _ => Err(no_method(it, op.name(), &[x, y])),
        },
        (Value::Ptr(_), _) | (_, Value::Ptr(_)) if matches!(op, BinOp::Add | BinOp::Sub) => match crate::ffi_builtins::ptr_arith(it, op == BinOp::Add, &x, &y) {
            Some(r) => r,
            None => Err(no_method(it, op.name(), &[x, y])),
        },
        (Value::Char(c), Value::Int(i)) if op == BinOp::Add => Ok(Value::Char(char::from_u32((*c as i64 + i) as u32).unwrap_or('?'))),
        (Value::Char(c), Value::Int(i)) if op == BinOp::Sub => Ok(Value::Char(char::from_u32((*c as i64 - i) as u32).unwrap_or('?'))),
        _ => match op {
            BinOp::Eq => Ok(Value::Bool(values_equal(it, &x, &y)?)),
            BinOp::Lt => Ok(Value::Bool(isless(it, &x, &y)?)),
            BinOp::Gt => Ok(Value::Bool(isless(it, &y, &x)?)),
            BinOp::Le => Ok(Value::Bool(!isless(it, &y, &x)?)),
            BinOp::Ge => Ok(Value::Bool(!isless(it, &x, &y)?)),
            _ => Err(no_method(it, op.name(), &[x, y])),
        },
    }
}

macro_rules! arith_builtin {
    ($fname:ident, $op:expr) => {
        fn $fname(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
            arith(it, $op, a)
        }
    };
}
arith_builtin!(b_add, BinOp::Add);
arith_builtin!(b_sub, BinOp::Sub);
arith_builtin!(b_mul, BinOp::Mul);
arith_builtin!(b_div, BinOp::Div);
arith_builtin!(b_pow, BinOp::Pow);
arith_builtin!(b_rem, BinOp::Rem);
arith_builtin!(b_intdiv, BinOp::IntDiv);
arith_builtin!(b_lt, BinOp::Lt);
arith_builtin!(b_le, BinOp::Le);
arith_builtin!(b_gt, BinOp::Gt);
arith_builtin!(b_ge, BinOp::Ge);
arith_builtin!(b_eq, BinOp::Eq);

fn neg(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "-", a, 1, 2)?;
    if a.len() == 2 {
        return arith(it, BinOp::Sub, a);
    }
    if let Some(r) = crate::ints::unary(it, "-", &a[0]) {
        return r;
    }
    match a.pop().unwrap() {
        Value::Int(i) => Ok(Value::Int(-i)),
        Value::Float(x) => Ok(Value::Float(-x)),
        Value::Bool(b) => Ok(Value::Int(-(b as i64))),
        v @ (Value::Arr(_) | Value::Range(_)) => {
            let d = dims_of(&v);
            let vals = values_of(it, &v)?;
            let mut out = Vec::with_capacity(vals.len());
            for x in vals {
                out.push(neg(it, &mut vec![x], &[])?);
            }
            Ok(Value::arr(Array::from_values(out, d)))
        }
        other => Err(no_method(it, "-", &[other])),
    }
}

fn b_not(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "!", a, 1, 1)?;
    match &a[0] {
        Value::Bool(b) => Ok(Value::Bool(!b)),
        Value::Missing => Ok(Value::Missing),
        _ => Err(no_method(it, "!", a)),
    }
}

fn b_egal(_: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Bool(a.len() == 2 && egal(&a[0], &a[1])))
}

fn b_ne(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "!=", a, 2, 2)?;
    Ok(match equal_missing(it, &a[0], &a[1])? {
        Value::Bool(b) => Value::Bool(!b),
        v => v,
    })
}

fn b_isequal(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "isequal", a, 2, 2)?;
    let _ = it;
    Ok(Value::Bool(crate::dict::isequal(&a[0], &a[1])))
}

fn b_isless(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "isless", a, 2, 2)?;
    let (x, y) = (a[0].clone(), a[1].clone());
    if matches!(x, Value::Struct(_) | Value::MStruct(_)) {
        return Err(no_method(it, "isless", a));
    }
    Ok(Value::Bool(isless(it, &x, &y)?))
}

fn b_colon(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, ":", a, 2, 3)?;
    let (start, step, stop) = if a.len() == 2 { (&a[0], None, &a[1]) } else { (&a[0], Some(&a[1]), &a[2]) };
    if let Some(r) = crate::ints::range(it, start, step, stop) {
        return r;
    }
    let all_int = matches!(start, Value::Int(_)) && matches!(stop, Value::Int(_)) && step.is_none_or(|s| matches!(s, Value::Int(_)));
    if all_int {
        let s = step.map(|x| x.as_i64().unwrap()).unwrap_or(1);
        if s == 0 {
            return Err(it.err("ArgumentError: step cannot be zero"));
        }
        return Ok(Value::Range(Rc::new(Range::int(start.as_i64().unwrap(), s, stop.as_i64().unwrap()))));
    }
    // characters: a vector, as Tuar's ranges hold numbers only
    if let (Value::Char(from), Value::Char(to)) = (start, stop) {
        let by = match step {
            Some(s) => to_i64(it, s)?,
            None => 1,
        };
        if by == 0 {
            return Err(it.err("ArgumentError: step cannot be zero"));
        }
        let codes = Range::int(*from as i64, by, *to as i64);
        let chars: Vec<Value> = (0..codes.len())
            .filter_map(|i| codes.get(i).as_i64().and_then(|c| char::from_u32(c as u32)).map(Value::Char))
            .collect();
        let n = chars.len();
        return Ok(Value::arr(typed_array(it, &Type::Char, chars, vec![n])?));
    }
    let a0 = to_f64(it, start)?;
    let b0 = to_f64(it, stop)?;
    let s = match step {
        Some(s) => to_f64(it, s)?,
        None => 1.0,
    };
    if s == 0.0 {
        return Err(it.err("ArgumentError: range step cannot be zero"));
    }
    Ok(Value::Range(Rc::new(Range::float(a0, s, b0))))
}

// ----------------------------------------------------------------------------------- math

fn unary_float(it: &mut Interp, name: &str, a: &mut Vec<Value>, f: fn(f64) -> f64) -> R {
    nargs(it, name, a, 1, 1)?;
    let x = match &a[0] {
        Value::Int(i) => *i as f64,
        Value::Float(x) => *x,
        Value::Bool(b) => *b as i64 as f64,
        Value::Missing => return Ok(Value::Missing),
        // the matrix exponential
        Value::Arr(m) if name == "exp" && m.dims.len() == 2 && m.dims[0] == m.dims[1] => {
            it.load_stdlib_name("_expm")?;
            return it.call_global("_expm", a);
        }
        Value::Arr(_) | Value::Range(_) => {
            return Err(it.err(format!("MethodError: no method matching {name}(::{}). Use broadcasting: `{name}.(x)`", it.type_name_of(&a[0]))))
        }
        _ => return Err(no_method(it, name, a)),
    };
    let y = f(x);
    if y.is_nan() && !x.is_nan() {
        return Err(it.err(format!(
            "DomainError with {}:\n{name} was called with an argument outside its real domain.",
            fmt_float(x)
        )));
    }
    Ok(Value::Float(y))
}

/// One-argument Float64 math functions: (name, f, registered as a builtin here). A NaN result
/// for a non-NaN argument is a DomainError. Shared with the JIT so both tiers compute identically.
pub const MATH1: &[(&str, fn(f64) -> f64, bool)] = &[
    ("sqrt", |x| if x < 0.0 { f64::NAN } else { x.sqrt() }, true),
    ("√", |x| if x < 0.0 { f64::NAN } else { x.sqrt() }, true),
    ("cbrt", f64::cbrt, true),
    ("exp", crate::jmath::exp, true),
    ("exp2", crate::jmath::exp2, true),
    ("exp10", crate::jmath::exp10, true),
    ("expm1", crate::jmath::expm1, true),
    ("log2", crate::jmath::log2, true),
    ("log10", crate::jmath::log10, true),
    ("log1p", crate::jmath::log1p, true),
    ("sin", libm::sin, true),
    ("cos", libm::cos, true),
    ("tan", libm::tan, true),
    ("asin", libm::asin, true),
    ("acos", libm::acos, true),
    ("sinh", f64::sinh, true),
    ("cosh", f64::cosh, true),
    ("tanh", f64::tanh, true),
    ("asinh", f64::asinh, true),
    ("acosh", f64::acosh, true),
    ("atanh", f64::atanh, true),
    ("sinpi", |x| (std::f64::consts::PI * x).sin(), true),
    ("cospi", |x| (std::f64::consts::PI * x).cos(), true),
    ("deg2rad", f64::to_radians, true),
    ("rad2deg", f64::to_degrees, true),
    ("loggamma", |x| match crate::specfun::logabsgamma(x) {
        (y, 1) => y,
        _ => f64::NAN,
    }, true),
    ("lgamma", |x| crate::specfun::logabsgamma(x).0, true),
    ("gamma", libm::tgamma, true),
    ("digamma", crate::specfun::digamma, true),
    ("trigamma", crate::specfun::trigamma, true),
    ("erf", libm::erf, true),
    ("erfc", libm::erfc, true),
    ("erfinv", |x| if x.abs() > 1.0 { f64::NAN } else { crate::specfun::erfinv(x) }, true),
    ("erfcinv", crate::specfun::erfcinv, true),
    ("erfcx", crate::specfun::erfcx, true),
    ("log1pmx", crate::specfun::log1pmx, true),
    ("logmxp1", crate::specfun::logmxp1, true),
    ("log1mexp", crate::specfun::log1mexp, true),
    ("log1pexp", crate::specfun::log1pexp, true),
    ("logistic", crate::specfun::logistic, true),
    ("logit", |x| crate::jmath::log(x / (1.0 - x)), true),
    ("lstirling_asym", crate::specfun::lstirling_asym, true),
    ("log", crate::jmath::log, false),
    ("atan", libm::atan, false),
    ("inv", |x| 1.0 / x, false),
];

/// Two-argument Float64 functions compiled code calls natively (T0 registers them as builtins
/// elsewhere; both tiers use these same functions).
pub const MATH2: &[(&str, fn(f64, f64) -> f64)] = &[
    ("xlogy", crate::specfun::xlogy),
    ("xlog1py", crate::specfun::xlog1py),
    ("logbeta", crate::specfun::logbeta),
    // regularized incomplete gamma P(a, x) and Q(a, x), one at a time (compiled code has no tuples)
    ("_gamma_p", |a, x| crate::specfun::gamma_inc(a, x).0),
    ("_gamma_q", |a, x| crate::specfun::gamma_inc(a, x).1),
    // activations of the library's networks by number
    ("_nnact", crate::mlkern::activation),
    ("_nndact", crate::mlkern::dactivation),
];

/// Three-argument Float64 functions compiled code calls natively (and T0 builtins).
pub const MATH3: &[(&str, fn(f64, f64, f64) -> f64)] = &[
    ("_beta_p", |a, b, x| crate::specfun::beta_inc(a, b, x).0),
    ("_beta_q", |a, b, x| crate::specfun::beta_inc(a, b, x).1),
    ("gamma_inc_inv", crate::specfun::gamma_inc_inv),
    // x with I_x(a, b) = p, and with 1 - I_x(a, b) = q
    ("_beta_inv", |a, b, p| crate::specfun::beta_inc_inv(a, b, p, 1.0 - p)),
    ("_beta_cinv", |a, b, q| crate::specfun::beta_inc_inv(a, b, 1.0 - q, q)),
];

fn math2_builtin<const I: usize>(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, MATH2[I].0, a, 2, 2)?;
    let (x, y) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?);
    Ok(Value::Float((MATH2[I].1)(x, y)))
}

fn math3_builtin<const I: usize>(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, MATH3[I].0, a, 3, 3)?;
    let (x, y, z) = (to_f64(it, &a[0])?, to_f64(it, &a[1])?, to_f64(it, &a[2])?);
    Ok(Value::Float((MATH3[I].1)(x, y, z)))
}

/// T0 builtins for the `_`-prefixed MATH2/MATH3 entries (the others are registered elsewhere).
fn register_math23(it: &mut Interp) {
    macro_rules! reg2 {
        ($($i:literal)*) => { $(if $i < MATH2.len() && MATH2[$i].0.starts_with('_') { it.def_builtin(MATH2[$i].0, math2_builtin::<$i>); })* };
    }
    macro_rules! reg3 {
        ($($i:literal)*) => { $(if $i < MATH3.len() && (MATH3[$i].0.starts_with('_')) { it.def_builtin(MATH3[$i].0, math3_builtin::<$i>); })* };
    }
    reg2!(0 1 2 3 4 5 6 7);
    reg3!(0 1 2 3 4 5 6 7);
    assert!(MATH2.len() <= 8 && MATH3.len() <= 8, "extend register_math23");
}

fn math1_builtin<const I: usize>(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    unary_float(it, MATH1[I].0, a, MATH1[I].1)
}

/// Register every `MATH1` entry flagged as a builtin.
fn register_math1(it: &mut Interp) {
    macro_rules! reg {
        ($($i:literal)*) => {
            $(if $i < MATH1.len() && MATH1[$i].2 {
                it.def_builtin(MATH1[$i].0, math1_builtin::<$i>);
            })*
            assert!(MATH1.len() <= 64, "extend register_math1");
        };
    }
    reg!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63);
}


fn b_abs(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "abs", a, 1, 1)?;
    match &a[0] {
        Value::Int(i) => Ok(Value::Int(i.wrapping_abs())),
        Value::Float(x) => Ok(Value::Float(x.abs())),
        Value::Bool(b) => Ok(Value::Bool(*b)),
        _ => Err(no_method(it, "abs", a)),
    }
}

fn b_abs2(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "abs2", a, 1, 1)?;
    match &a[0] {
        Value::Int(i) => Ok(Value::Int(i * i)),
        Value::Float(x) => Ok(Value::Float(x * x)),
        _ => Err(no_method(it, "abs2", a)),
    }
}

fn b_sign(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "sign", a, 1, 1)?;
    match &a[0] {
        Value::Int(i) => Ok(Value::Int(i.signum())),
        Value::Float(x) => Ok(Value::Float(if *x == 0.0 || x.is_nan() { *x } else { x.signum() })),
        _ => Err(no_method(it, "sign", a)),
    }
}

fn rounding(it: &mut Interp, name: &str, a: &mut Vec<Value>, kw: Kw, f: fn(f64) -> f64) -> R {
    nargs(it, name, a, 1, 2)?;
    // floor(Int, x)
    if a.len() == 2 {
        if let Value::Type(t) = &a[0] {
            let x = to_f64(it, &a[1])?;
            let y = f(x);
            return match **t {
                Type::Int64 | Type::Integer => {
                    if !y.is_finite() || y.abs() > 9.2e18 {
                        // (the names are Julia 1.11's)
                        let x = fmt_float(x);
                        return Err(it.err(if name == "trunc" { format!("InexactError: round(Int64, {x}, RoundingMode{{:ToZero}}())") } else { format!("InexactError: Int64({x})") }));
                    }
                    Ok(Value::Int(y as i64))
                }
                _ => Ok(Value::Float(y)),
            };
        }
        return Err(no_method(it, name, a));
    }
    match &a[0] {
        Value::Int(i) => Ok(Value::Int(*i)),
        Value::Float(x) => {
            if let Some(d) = kwarg(kw, "digits") {
                let d = to_i64(it, d)?;
                return Ok(Value::Float(if x.is_finite() { round_digits(*x, d, f) } else { *x }));
            }
            if let Some(d) = kwarg(kw, "sigdigits") {
                let d = to_i64(it, d)?;
                if !x.is_finite() {
                    return Ok(Value::Float(*x));
                }
                // Julia's hidigit: 1 + floor(Int, log10(abs(x)))
                let h = if *x == 0.0 { 0 } else { 1 + crate::jmath::log10(x.abs()).floor() as i64 };
                return Ok(Value::Float(round_digits(*x, d - h, f)));
            }
            Ok(Value::Float(f(*x)))
        }
        _ => Err(no_method(it, name, a)),
    }
}

/// Julia's `_round_digits(x, r, digits, 10)` (base/floatfuncs.jl).
fn round_digits(x: f64, digits: i64, f: fn(f64) -> f64) -> f64 {
    use crate::jmath::{pow, pow_int};
    if digits >= 0 {
        let invstep = pow_int(10.0, digits);
        if invstep.is_finite() {
            let y = f(x * invstep) / invstep;
            return if y.is_finite() { y } else { x };
        }
        let s = pow(10.0, digits as f64 / 2.0);
        let y = f((x * s) * s) / s / s;
        if y.is_finite() { y } else { x }
    } else {
        let step = pow_int(10.0, -digits);
        let y = f(x / step) * step;
        if y.is_finite() {
            y
        } else if x > 0.0 {
            if f(0.5) == 1.0 && f(0.1) == 1.0 { f64::INFINITY } else { 0.0 }
        } else if x < 0.0 {
            if f(-0.1) == -1.0 { f64::NEG_INFINITY } else { -0.0 }
        } else {
            x
        }
    }
}

fn round_half_even(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        2.0 * (x / 2.0).round()
    } else {
        r
    }
}

macro_rules! round_builtin {
    ($fname:ident, $name:expr, $f:expr) => {
        fn $fname(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
            rounding(it, $name, a, kw, $f)
        }
    };
}
round_builtin!(b_floor, "floor", f64::floor);
round_builtin!(b_ceil, "ceil", f64::ceil);
round_builtin!(b_round, "round", round_half_even);
round_builtin!(b_trunc, "trunc", f64::trunc);

fn minmax_impl(it: &mut Interp, name: &str, a: &mut Vec<Value>, want_max: bool) -> R {
    if a.is_empty() {
        return Err(no_method(it, name, a));
    }
    if a.len() == 1 {
        return Err(it.err(format!("MethodError: no method matching {name}(::{}). Did you mean `{name}imum`?", it.type_name_of(&a[0]))));
    }
    let mut best = a[0].clone();
    for x in a[1..].iter() {
        // NaN propagates like Julia's min/max
        if let (Some(p), Some(q)) = (best.as_f64(), x.as_f64()) {
            if q.is_nan() {
                best = x.clone();
                continue;
            }
            if p.is_nan() {
                continue;
            }
            // Julia orders -0.0 below 0.0 in min/max
            if p == q && matches!((&best, x), (Value::Float(_), Value::Float(_))) {
                let take = if want_max { p.is_sign_negative() && !q.is_sign_negative() } else { q.is_sign_negative() && !p.is_sign_negative() };
                if take {
                    best = x.clone();
                }
                continue;
            }
        }
        let better = if want_max { isless(it, &best, x)? } else { isless(it, x, &best)? };
        if better {
            best = x.clone();
        }
    }
    // promote Int/Float mixtures
    if a.iter().any(|v| matches!(v, Value::Float(_))) {
        if let Value::Int(i) = best {
            return Ok(Value::Float(i as f64));
        }
    }
    Ok(best)
}

fn b_min(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    minmax_impl(it, "min", a, false)
}
fn b_max(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    minmax_impl(it, "max", a, true)
}

fn b_clamp(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "clamp", a, 3, 3)?;
    // scalars: Julia's ifelse(x > hi, hi, ifelse(x < lo, lo, x)) in the promoted type (as the JIT)
    match (&a[0], &a[1], &a[2]) {
        (Value::Int(x), Value::Int(lo), Value::Int(hi)) => return Ok(Value::Int(if x > hi { *hi } else if x < lo { *lo } else { *x })),
        (x, lo, hi) if matches!(x, Value::Int(_) | Value::Float(_)) && matches!(lo, Value::Int(_) | Value::Float(_)) && matches!(hi, Value::Int(_) | Value::Float(_)) => {
            let (x, lo, hi) = (x.as_f64().unwrap(), lo.as_f64().unwrap(), hi.as_f64().unwrap());
            return Ok(Value::Float(if x > hi { hi } else if x < lo { lo } else { x }));
        }
        _ => {}
    }
    let mut lo = vec![a[0].clone(), a[1].clone()];
    let x = minmax_impl(it, "max", &mut lo, true)?;
    let mut hi = vec![x, a[2].clone()];
    minmax_impl(it, "min", &mut hi, false)
}

fn int_fn(it: &mut Interp, name: &str, a: &[Value], f: fn(i64, i64) -> Option<i64>, ff: fn(f64, f64) -> f64) -> R {
    nargs(it, name, a, 2, 2)?;
    match (&a[0], &a[1]) {
        (Value::Int(x), Value::Int(y)) => f(*x, *y).map(Value::Int).ok_or_else(|| it.err("DivideError: integer division error")),
        _ => {
            let x = to_f64(it, &a[0])?;
            let y = to_f64(it, &a[1])?;
            Ok(Value::Float(ff(x, y)))
        }
    }
}

fn b_mod(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    int_fn(it, "mod", a, |x, y| if y == 0 { None } else { Some(x.rem_euclid(y) + if y < 0 && x.rem_euclid(y) != 0 { y } else { 0 }) }, |x, y| {
        let r = x % y;
        if r != 0.0 && (r < 0.0) != (y < 0.0) { r + y } else { r }
    })
}
fn b_fld(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    int_fn(it, "fld", a, |x, y| if y == 0 { None } else { Some(x.div_euclid(y) - if y < 0 && x.rem_euclid(y) != 0 { 1 } else { 0 }) }, |x, y| (x / y).floor())
}
fn b_cld(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    int_fn(it, "cld", a, |x, y| if y == 0 { None } else { Some(-((-x).div_euclid(y) - if y < 0 && (-x).rem_euclid(y) != 0 { 1 } else { 0 })) }, |x, y| (x / y).ceil())
}
fn b_gcd(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    int_fn(it, "gcd", a, |mut x, mut y| {
        while y != 0 {
            let t = y;
            y = x % y;
            x = t;
        }
        Some(x.abs())
    }, |_, _| f64::NAN)
}
fn b_lcm(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    int_fn(it, "lcm", a, |x, y| {
        let (mut p, mut q) = (x, y);
        while q != 0 {
            let t = q;
            q = p % q;
            p = t;
        }
        if p == 0 { Some(0) } else { Some((x / p * y).abs()) }
    }, |_, _| f64::NAN)
}

fn b_atan(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "atan", a, 1, 2)?;
    if a.len() == 2 {
        let y = to_f64(it, &a[0])?;
        let x = to_f64(it, &a[1])?;
        return Ok(Value::Float(y.atan2(x)));
    }
    unary_float(it, "atan", a, libm::atan)
}

fn b_log(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "log", a, 1, 2)?;
    if a.len() == 2 {
        let b = to_f64(it, &a[0])?;
        let x = to_f64(it, &a[1])?;
        if b <= 0.0 || x < 0.0 {
            return Err(it.err("DomainError: log was called with a negative real argument"));
        }
        return Ok(Value::Float(x.ln() / b.ln()));
    }
    unary_float(it, "log", a, MATH1.iter().find(|m| m.0 == "log").unwrap().1)
}

fn b_hypot(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "hypot", a, 2, 2)?;
    let x = to_f64(it, &a[0])?;
    let y = to_f64(it, &a[1])?;
    Ok(Value::Float(x.hypot(y)))
}

fn b_muladd(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "muladd", a, 3, 3)?;
    let x = to_f64(it, &a[0])?;
    let y = to_f64(it, &a[1])?;
    let z = to_f64(it, &a[2])?;
    Ok(Value::Float(crate::jmath::fma(x, y, z))) // Julia fuses muladd on CPUs with FMA
}

fn b_fma(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "fma", a, 3, 3)?;
    let x = to_f64(it, &a[0])?;
    let y = to_f64(it, &a[1])?;
    let z = to_f64(it, &a[2])?;
    Ok(Value::Float(crate::jmath::fma(x, y, z)))
}

fn pred(it: &mut Interp, name: &str, a: &[Value], fi: fn(i64) -> bool, ff: fn(f64) -> bool) -> R {
    nargs(it, name, a, 1, 1)?;
    match &a[0] {
        Value::Int(i) => Ok(Value::Bool(fi(*i))),
        Value::Bool(b) => Ok(Value::Bool(fi(*b as i64))),
        Value::Float(x) => Ok(Value::Bool(ff(*x))),
        _ => Err(no_method(it, name, a)),
    }
}

macro_rules! pred_builtin {
    ($fname:ident, $name:expr, $fi:expr, $ff:expr) => {
        fn $fname(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
            pred(it, $name, a, $fi, $ff)
        }
    };
}
pred_builtin!(b_isnan, "isnan", |_| false, f64::is_nan);
pred_builtin!(b_isinf, "isinf", |_| false, f64::is_infinite);
pred_builtin!(b_isfinite, "isfinite", |_| true, f64::is_finite);
pred_builtin!(b_iseven, "iseven", |i| i % 2 == 0, |x| x % 2.0 == 0.0);
pred_builtin!(b_isodd, "isodd", |i| i % 2 != 0, |x| x % 2.0 != 0.0);
pred_builtin!(b_iszero, "iszero", |i| i == 0, |x| x == 0.0);
pred_builtin!(b_isone, "isone", |i| i == 1, |x| x == 1.0);
pred_builtin!(b_isinteger, "isinteger", |_| true, |x| x.fract() == 0.0);

fn zero_like(it: &mut Interp, name: &str, a: &[Value], one: bool) -> R {
    nargs(it, name, a, 1, 1)?;
    let v = if one { 1 } else { 0 };
    match &a[0] {
        Value::Int(_) => Ok(Value::Int(v)),
        Value::Float(_) => Ok(Value::Float(v as f64)),
        Value::Bool(_) => Ok(Value::Bool(one)),
        Value::Type(t) => match **t {
            Type::Int64 | Type::Integer => Ok(Value::Int(v)),
            Type::Bool => Ok(Value::Bool(one)),
            _ => Ok(Value::Float(v as f64)),
        },
        Value::Arr(arr) if !one => Ok(Value::arr(filled(&arr.eltype(), arr.dims.clone(), 0.0))),
        _ => Err(no_method(it, name, a)),
    }
}
fn b_zero(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    zero_like(it, "zero", a, false)
}
fn b_one(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    // `one(A)` of a square matrix: the identity (with A's element type)
    if let [Value::Arr(m)] = a.as_slice() {
        if m.dims.len() == 2 && m.dims[0] == m.dims[1] {
            let n = m.dims[0];
            let one = |i: usize| (i % (n + 1) == 0) as i64;
            return Ok(Value::arr(match &m.data {
                ArrData::I64(_) => Array { dims: m.dims.clone(), data: ArrData::I64((0..n * n).map(one).collect()) },
                ArrData::Bool(_) => Array { dims: m.dims.clone(), data: ArrData::Bool((0..n * n).map(|i| one(i) == 1).collect()) },
                _ => Array { dims: m.dims.clone(), data: ArrData::F64((0..n * n).map(|i| one(i) as f64).collect()) },
            }));
        }
    }
    zero_like(it, "one", a, true)
}

fn b_float(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "float", a, 1, 1)?;
    match &a[0] {
        Value::Arr(_) | Value::Range(_) => {
            let d = dims_of(&a[0]);
            Ok(arr_f64(f64s(it, &a[0])?, d))
        }
        // `float(T)`: the type `float` of a `T` has
        Value::Type(t) if matches!(**t, Type::Int64 | Type::Float64 | Type::Bool | Type::Fix(_) | Type::Integer | Type::Real) => {
            Ok(Value::Type(Rc::new(Type::Float64)))
        }
        v => Ok(Value::Float(to_f64(it, v)?)),
    }
}

fn b_inv(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "inv", a, 1, 1)?;
    match &a[0] {
        Value::Arr(_) => crate::linalg::inv(it, &a[0]),
        v => Ok(Value::Float(1.0 / to_f64(it, v)?)),
    }
}

fn b_eps(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "eps", a, 0, 1)?;
    match a.first() {
        None | Some(Value::Type(_)) => Ok(Value::Float(f64::EPSILON)),
        Some(v) => {
            // Julia: 2^(exponent(x) - 52) for finite |x| >= floatmin, nextfloat(0.0) below that,
            // NaN for Inf and NaN (as the JIT's native eps)
            let e = (to_f64(it, v)?.to_bits() >> 52) & 0x7ff;
            Ok(Value::Float(if e == 0x7ff {
                f64::NAN
            } else if e >= 53 {
                f64::from_bits((e - 52) << 52)
            } else {
                f64::from_bits(1 << e.saturating_sub(1))
            }))
        }
    }
}

fn b_typemax(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.first() {
        Some(Value::Type(t)) => match **t {
            Type::Int64 => Ok(Value::Int(i64::MAX)),
            Type::Float64 => Ok(Value::Float(f64::INFINITY)),
            _ => Err(no_method(it, "typemax", a)),
        },
        _ => Err(no_method(it, "typemax", a)),
    }
}
fn b_typemin(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.first() {
        Some(Value::Type(t)) => match **t {
            Type::Int64 => Ok(Value::Int(i64::MIN)),
            Type::Float64 => Ok(Value::Float(f64::NEG_INFINITY)),
            _ => Err(no_method(it, "typemin", a)),
        },
        _ => Err(no_method(it, "typemin", a)),
    }
}

macro_rules! int_misc {
    ($fname:ident, $name:expr) => {
        fn $fname(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
            crate::ints::misc(it, $name, a)
        }
    };
}
int_misc!(b_bitstring, "bitstring");
int_misc!(b_count_zeros, "count_zeros");
int_misc!(b_leading_ones, "leading_ones");
int_misc!(b_trailing_ones, "trailing_ones");
int_misc!(b_isqrt, "isqrt");
int_misc!(b_unsigned, "unsigned");
int_misc!(b_signed, "signed");
int_misc!(b_widen, "widen");
int_misc!(b_invmod, "invmod");
int_misc!(b_precision, "precision");
int_misc!(b_setprecision, "setprecision");
int_misc!(b_exponent, "exponent");
int_misc!(b_signbit, "signbit");
fn b_bigconst(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    crate::bigfloat::b_bigconst(it, a)
}
fn b_intop(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    crate::ints::intop(it, a)
}

/// `sizeof(T)` of a bits type, `sizeof(x)` of a number, string or array of bits types (bytes).
fn b_sizeof(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "sizeof", a, 1, 1)?;
    fn of_type(t: &Type) -> Option<i64> {
        Some(match t {
            Type::Int64 | Type::Float64 => 8,
            Type::Bool => 1,
            Type::Char => 4,
            Type::Fix(w) => w.bits() as i64 / 8,
            Type::Nothing | Type::Missing => 0,
            _ => return None,
        })
    }
    let c_size = |t: &Type| crate::ffi::pointee_ctype(it, t).ok().map(|c| c.size() as i64);
    let n = match &a[0] {
        Value::Type(t) => of_type(t).or_else(|| c_size(t)),
        Value::Str(s) => Some(s.len() as i64),
        Value::Arr(x) => of_type(&x.eltype()).map(|e| e * x.len() as i64),
        v => of_type(&type_of_simple(v)).or_else(|| c_size(&type_of_simple(v))),
    };
    match n {
        Some(n) => Ok(Value::Int(n)),
        None => Err(no_method(it, "sizeof", a)),
    }
}

/// `big(x)`: `x` as a `BigInt` (`big(T)` of an integer type is `BigInt`; floats would be `BigFloat`).
fn b_big(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "big", a, 1, 1)?;
    match &a[0] {
        Value::Type(t) if matches!(**t, Type::Int64 | Type::Bool | Type::Integer | Type::Signed | Type::Unsigned | Type::Fix(_) | Type::BigInt) => Ok(Value::Type(Rc::new(Type::BigInt))),
        Value::Type(t) if matches!(**t, Type::Float64 | Type::AbstractFloat | Type::BigFloat) => Ok(Value::Type(Rc::new(Type::BigFloat))),
        Value::Float(x) => Ok(crate::bigfloat::big_float(*x)),
        Value::BigFloat(_) => Ok(a[0].clone()),
        v => crate::ints::to_bigint(it, v),
    }
}

fn b_factorial(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "factorial", a, 1, 1)?;
    let n = to_i64(it, &a[0])?;
    if !(0..=20).contains(&n) {
        return Err(it.err(format!("OverflowError: {n} is too large to look up in the table; consider using `factorial(big({n}))` instead")));
    }
    Ok(Value::Int((1..=n).product::<i64>().max(1)))
}

fn b_binomial(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "binomial", a, 2, 2)?;
    let n = to_i64(it, &a[0])?;
    let k = to_i64(it, &a[1])?;
    if k < 0 || k > n {
        return Ok(Value::Int(0));
    }
    let k = k.min(n - k);
    let mut r: i128 = 1;
    for i in 0..k {
        r = r * (n - i) as i128 / (i + 1) as i128;
    }
    if r > i64::MAX as i128 {
        return Err(it.err("OverflowError: binomial overflow"));
    }
    Ok(Value::Int(r as i64))
}

// ------------------------------------------------------------------------------- printing

fn print_args(it: &mut Interp, a: &[Value]) -> Result<String, Ctrl> {
    let mut s = String::new();
    for x in a {
        s.push_str(&print_string(it, x)?);
    }
    Ok(s)
}

fn b_print(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if let Some(io) = a.first().cloned() {
        if is_io(it, &io) {
            let s = print_args(it, &a[1..])?;
            io_write(it, &io, &s);
            return Ok(Value::Nothing);
        }
    }
    let s = print_args(it, a)?;
    it.write_out(&s);
    Ok(Value::Nothing)
}

/// `sleep(seconds)`: what has been printed so far appears first.
fn b_sleep(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "sleep", a, 1, 1)?;
    let s = to_f64(it, &a[0])?;
    if !(0.0..=1.0e9).contains(&s) {
        return Err(it.err("ArgumentError: the time to sleep must be zero or more seconds"));
    }
    it.flush_out();
    // (a browser's main thread cannot wait)
    #[cfg(not(target_arch = "wasm32"))]
    std::thread::sleep(std::time::Duration::from_secs_f64(s));
    Ok(Value::Nothing)
}

/// `flush(io)`: what has been printed so far appears now (only stdout is held back).
fn b_flush(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "flush", a, 1, 1)?;
    it.flush_out();
    Ok(Value::Nothing)
}

fn b_println(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if let Some(io) = a.first().cloned() {
        if is_io(it, &io) {
            let mut s = print_args(it, &a[1..])?;
            s.push('\n');
            io_write(it, &io, &s);
            return Ok(Value::Nothing);
        }
    }
    let mut s = print_args(it, a)?;
    s.push('\n');
    it.write_out(&s);
    Ok(Value::Nothing)
}

fn b_show(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "show", a, 1, 3)?;
    if a.len() == 3 {
        let (io, v) = (a[0].clone(), a[2].clone());
        let s = display_string(it, &v)?;
        io_write(it, &io, &s);
        return Ok(Value::Nothing);
    }
    if a.len() == 2 {
        let io = a[0].clone();
        let v = a[1].clone();
        let s = match v {
            // the default form (a `show` method calls this for its own type)
            Value::Struct(_) | Value::MStruct(_) => with_custom(it, &v, |it| it.types.show(&v))?,
            v => show_string(it, &v)?,
        };
        io_write(it, &io, &s);
        return Ok(Value::Nothing);
    }
    let s = show_string(it, &a[0])?;
    it.write_out(&s);
    Ok(Value::Nothing)
}

fn b_display(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "display", a, 1, 1)?;
    display_value(it, &a[0])?;
    Ok(Value::Nothing)
}

/// Display to the host's plot viewer when available, or write the text representation.
pub fn display_value(it: &mut Interp, v: &Value) -> Result<(), Ctrl> {
    if let Some(display) = it.plot_display && crate::docshow::is_plot(it, v) {
        let output = crate::docshow::render_plot(it, v, display.mode)?;
        if let Some(viewer) = display.viewer {
            return viewer(it, &output);
        }
        it.write_out(&output);
        return Ok(());
    }
    // a package's figure (it has an SVG form, but no Unicode, TikZ or CeTZ one)
    if let Some(display) = it.plot_display
        && display.mode == crate::docshow::DisplayMode::Svg
        && let Some(svg) = show_svg(it, v)?
    {
        if let Some(viewer) = display.viewer {
            return viewer(it, &svg);
        }
        it.write_out(&svg);
        return Ok(());
    }
    let s = display_string(it, v)?;
    it.write_out(&s);
    it.write_out("\n");
    Ok(())
}

/// `v` as SVG, if its type has a method `show(io, ::MIME"image/svg+xml", x)`.
pub fn show_svg(it: &mut Interp, v: &Value) -> Result<Option<String>, Ctrl> {
    show_mime(it, v, "image/svg+xml")
}

/// What `show(io, MIME"mime"(), v)` writes, if a method for that MIME type and `v` exists.
fn show_mime(it: &mut Interp, v: &Value, mime: &str) -> Result<Option<String>, Ctrl> {
    if !matches!(v, Value::Struct(_) | Value::MStruct(_)) {
        return Ok(None);
    }
    let Some(Value::Type(t)) = it.global_value(crate::interp::mime_type(mime)).cloned() else { return Ok(None) };
    let Type::Struct(def) = *t else { return Ok(None) };
    if !it.has_method("show", &[Type::Any, Type::Struct(def), type_of_simple(v)]) {
        return Ok(None);
    }
    let io = new_iobuffer(it);
    let mime = Value::Struct(Rc::new(StructVal { def, fields: vec![Value::str(mime)] }));
    it.call_global("show", &mut vec![io.clone(), mime, v.clone()])?;
    Ok(Some(take_iobuffer(&io)))
}

pub fn display_string(it: &mut Interp, v: &Value) -> Result<String, Ctrl> {
    // multi-line text/plain form defined by the standard library (Julia's 3-argument show)
    if matches!(v, Value::Struct(_)) && it.has_method("_show_plain", &[Type::Any, type_of_simple(v)]) {
        let io = new_iobuffer(it);
        it.call_global("_show_plain", &mut vec![io.clone(), v.clone()])?;
        return Ok(take_iobuffer(&io));
    }
    // `show(io, MIME"text/plain"(), x)`
    if let Some(s) = show_mime(it, v, "text/plain")? {
        return Ok(s);
    }
    if let Some(s) = crate::meta::show_code(it, v, false) {
        return Ok(s);
    }
    if let Some(s) = user_show(it, v)? {
        return Ok(s);
    }
    Ok(match v {
        Value::Func(fid) => {
            let f = &it.fns[*fid as usize];
            let n = f.methods.len() + f.builtin.is_some() as usize;
            format!("{} (generic function with {n} method{})", f.name, if n == 1 { "" } else { "s" })
        }
        Value::Closure(c) => format!("#{} (generic function with 1 method)", c.lambda.name.trim_start_matches('#')),
        _ => with_custom(it, v, |it| it.types.display(v))?,
    })
}

fn b_string(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    // `string(n; base = 16, pad = 2)`
    if !kw.is_empty() {
        if let Some(k) = kw.iter().find(|k| !matches!(&*k.0, "base" | "pad")) {
            return Err(it.err(format!("MethodError: string got an unsupported keyword argument \"{}\"", k.0)));
        }
        return match crate::ints::builtin(it, "string", a, kw) {
            Some(r) => r,
            None => Err(no_method(it, "string", a)),
        };
    }
    Ok(Value::str(&print_args(it, a)?))
}

fn b_repr(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "repr", a, 1, 1)?;
    Ok(Value::str(&show_string(it, &a[0])?))
}

fn b_iobuffer(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let b = new_iobuffer(it);
    // text: a string, or bytes that hold one
    let text = match a.as_slice() {
        [Value::Str(s)] => Some(Value::Str(s.clone())),
        [Value::Arr(x)] if x.eltype() == Type::Fix(IW::U8) => match String::from_utf8(array_bytes(x)) {
            Ok(s) => Some(Value::str(&s)),
            Err(_) => return Err(it.err("ArgumentError: IOBuffer holds text in Tuar: these bytes are not valid UTF-8")),
        },
        _ => None,
    };
    if let (Some(s), Value::MStruct(m)) = (text, &b) {
        m.borrow_mut().fields[0] = s;
    }
    Ok(b)
}

fn b_take(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "take!", a, 1, 1)?;
    let s = take_iobuffer(&a[0]);
    if let Value::MStruct(m) = &a[0] {
        m.borrow_mut().fields[0] = Value::str("");
        m.borrow_mut().fields[1] = Value::Int(1);
    }
    Ok(Value::str(&s))
}

fn b_sprint(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    // sprint(f, args...) = String(f(io, args...))
    if a.is_empty() {
        return Err(no_method(it, "sprint", a));
    }
    let f = a.remove(0);
    let io = new_iobuffer(it);
    // `context`: a pair, a tuple of them, or a stream
    let to = match kwarg(kw, "context") {
        None | Some(Value::Nothing) => io.clone(),
        Some(c) => {
            let mut v = vec![io.clone()];
            match c {
                Value::Tuple(ps) => v.extend(ps.iter().cloned()),
                c => v.push(c.clone()),
            }
            b_iocontext(it, &mut v, &[])?
        }
    };
    let mut args = vec![to];
    args.extend(a.drain(..));
    it.call_value(&f, &mut args, &[])?;
    Ok(Value::str(&take_iobuffer(&io)))
}

/// Minimal C-style formatting for `@printf` / `@sprintf`.
pub fn cformat(it: &mut Interp, fmt: &str, args: &[Value]) -> Result<String, Ctrl> {
    let mut out = String::new();
    let mut chars = fmt.chars().peekable();
    let mut ai = 0;
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        if chars.peek() == Some(&'%') {
            chars.next();
            out.push('%');
            continue;
        }
        let mut flags = String::new();
        while let Some(&f) = chars.peek() {
            if "-+ 0#".contains(f) {
                flags.push(f);
                chars.next();
            } else {
                break;
            }
        }
        // `*` takes the width or precision from the next argument
        let star = |it: &mut Interp, ai: &mut usize| -> Result<String, Ctrl> {
            let Some(v) = args.get(*ai) else { return Err(it.err("@printf: not enough arguments")) };
            *ai += 1;
            Ok(to_i64(it, v)?.max(0).to_string())
        };
        let mut width = String::new();
        if chars.peek() == Some(&'*') {
            chars.next();
            width = star(it, &mut ai)?;
        }
        while let Some(&d) = chars.peek() {
            if d.is_ascii_digit() {
                width.push(d);
                chars.next();
            } else {
                break;
            }
        }
        let mut prec: Option<usize> = None;
        if chars.peek() == Some(&'.') {
            chars.next();
            let mut p = String::new();
            if chars.peek() == Some(&'*') {
                chars.next();
                p = star(it, &mut ai)?;
            }
            while let Some(&d) = chars.peek() {
                if d.is_ascii_digit() {
                    p.push(d);
                    chars.next();
                } else {
                    break;
                }
            }
            prec = Some(p.parse().unwrap_or(0));
        }
        let conv = chars.next().unwrap_or('s');
        let Some(arg) = args.get(ai) else { return Err(it.err("@printf: not enough arguments")) };
        ai += 1;
        let body = match conv {
            'd' | 'i' => format!("{}", to_i64(it, arg).or_else(|_| to_f64(it, arg).map(|x| x.round() as i64))?),
            'f' | 'F' => format!("{:.*}", prec.unwrap_or(6), to_f64(it, arg)?),
            'e' | 'E' => {
                let x = to_f64(it, arg)?;
                let s = format!("{:.*e}", prec.unwrap_or(6), x);
                // C style exponent: e+05
                let (m, e) = s.split_once('e').unwrap();
                let ei: i32 = e.parse().unwrap();
                let r = format!("{m}e{}{:02}", if ei < 0 { '-' } else { '+' }, ei.abs());
                if conv == 'E' { r.to_uppercase() } else { r }
            }
            'g' | 'G' => {
                let x = to_f64(it, arg)?;
                let p = prec.unwrap_or(6).max(1);
                let e = if x == 0.0 { 0 } else { x.abs().log10().floor() as i32 };
                if e < -4 || e >= p as i32 {
                    let s = format!("{:.*e}", p - 1, x);
                    let (m, ex) = s.split_once('e').unwrap();
                    let m = if m.contains('.') { m.trim_end_matches('0').trim_end_matches('.') } else { m };
                    let ei: i32 = ex.parse().unwrap();
                    format!("{m}e{}{:02}", if ei < 0 { '-' } else { '+' }, ei.abs())
                } else {
                    let s = format!("{:.*}", (p as i32 - 1 - e).max(0) as usize, x);
                    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').to_string() } else { s }
                }
            }
            's' => {
                let s = print_string(it, arg)?;
                match prec {
                    Some(p) => s.chars().take(p).collect(),
                    None => s,
                }
            }
            'c' => print_string(it, arg)?,
            'x' => format!("{:x}", to_i64(it, arg)?),
            'X' => format!("{:X}", to_i64(it, arg)?),
            'o' => format!("{:o}", to_i64(it, arg)?),
            _ => return Err(it.err(format!("@printf: unsupported format %{conv}"))),
        };
        let body = if flags.contains('+') && !body.starts_with('-') && "dfeEgG".contains(conv) { format!("+{body}") } else { body };
        let w: usize = width.parse().unwrap_or(0);
        let len = body.chars().count();
        if len < w {
            if flags.contains('-') {
                out.push_str(&body);
                out.push_str(&" ".repeat(w - len));
            } else if flags.contains('0') && conv != 's' {
                let (sign, digits) = if body.starts_with('-') || body.starts_with('+') { body.split_at(1) } else { ("", body.as_str()) };
                out.push_str(sign);
                out.push_str(&"0".repeat(w - len));
                out.push_str(digits);
            } else {
                out.push_str(&" ".repeat(w - len));
                out.push_str(&body);
            }
        } else {
            out.push_str(&body);
        }
    }
    Ok(out)
}

fn b_printf(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (io, rest) = match a.first() {
        Some(v) if is_io(it, v) => (Some(v.clone()), &a[1..]),
        _ => (None, &a[..]),
    };
    let Some(Value::Str(fmt)) = rest.first() else { return Err(it.err("@printf: first argument must be a format string")) };
    let fmt = fmt.clone();
    let s = cformat(it, &fmt, &rest[1..])?;
    match io {
        Some(io) => io_write(it, &io, &s),
        None => it.write_out(&s),
    }
    Ok(Value::Nothing)
}

fn b_display_color(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Bool(crate::value::DISPLAY_COLOR.load(std::sync::atomic::Ordering::Relaxed)))
}

/// Terminal width for rich display; a very large width when unlimited.
fn b_display_width(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    let w = crate::value::DISPLAY_WIDTH.load(std::sync::atomic::Ordering::Relaxed);
    Ok(Value::Int(if w == 0 { 1 << 40 } else { w as i64 }))
}

fn b_sprintf(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some(Value::Str(fmt)) = a.first() else { return Err(it.err("@sprintf: first argument must be a format string")) };
    let fmt = fmt.clone();
    Ok(Value::str(&cformat(it, &fmt, &a[1..])?))
}

// ------------------------------------------------------------------------------ reflection

pub(crate) fn b_typeof(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "typeof", a, 1, 1)?;
    Ok(match &a[0] {
        Value::Range(r) => match **r {
            Range::Int { .. } => Value::Type(Rc::new(Type::Range)),
            Range::Float { .. } => Value::Type(Rc::new(Type::Range)),
        },
        v => Value::Type(Rc::new(type_of_simple(v))),
    })
}

/// Is the sum of this function over no elements known (compiled `sum(f, x)`)?
fn b_empty_sum_ok(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Bool(matches!(a.first(), Some(Value::Func(f)) if EMPTY_SUM_FNS.contains(&&*it.fns[*f as usize].name))))
}

fn b_isa(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "isa", a, 2, 2)?;
    match &a[1] {
        Value::Type(t) => Ok(Value::Bool(it.types.isa(&a[0], t))),
        _ => Err(it.err("TypeError: isa: second argument must be a type")),
    }
}

fn b_subtype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "<:", a, 2, 2)?;
    match (&a[0], &a[1]) {
        (Value::Type(x), Value::Type(y)) => Ok(Value::Bool(it.types.subtype(x, y))),
        _ => Err(no_method(it, "<:", a)),
    }
}

fn b_eltype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "eltype", a, 1, 1)?;
    Ok(Value::Type(Rc::new(match &a[0] {
        Value::Arr(x) => x.eltype(),
        Value::Range(r) => match **r {
            Range::Int { .. } => Type::Int64,
            Range::Float { .. } => Type::Float64,
        },
        Value::Str(_) => Type::Char,
        Value::Dict(d) if d.set => d.kt.clone(),
        Value::Dict(d) => Type::Param(Gen::Pair, vec![Some(d.kt.clone()), Some(d.vt.clone())]),
        Value::Tuple(t) => t.iter().map(type_of_simple).reduce(|a, b| typejoin(&a, &b)).unwrap_or(Type::Union(vec![])),
        Value::Type(t) => match &**t {
            Type::Array(Some(e), _) => (**e).clone(),
            Type::String | Type::AbstractString | Type::Char => Type::Char,
            // a number type is its own element type, as Julia's `eltype(::Type{<:Number})`
            n if it.types.subtype(n, &Type::Number) => n.clone(),
            _ => Type::Any,
        },
        v @ (Value::Int(_) | Value::Float(_) | Value::Bool(_)) => type_of_simple(v),
        _ => Type::Any,
    })))
}

fn b_fieldnames(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "fieldnames", a, 1, 1)?;
    match &a[0] {
        Value::Type(t) => match **t {
            Type::Struct(id) | Type::StructP(id, _) => Ok(Value::tuple(it.types.structs[id as usize].fields.iter().map(|f| Value::Sym(f.clone())).collect())),
            _ => Ok(Value::tuple(vec![])),
        },
        _ => Err(no_method(it, "fieldnames", a)),
    }
}

/// The struct a value or a type names (with its definition id), for the reflection builtins.
fn struct_id_of(v: &Value) -> Option<u32> {
    match v {
        Value::Type(t) => match **t {
            Type::Struct(id) | Type::StructP(id, _) => Some(id),
            _ => None,
        },
        Value::Struct(s) => Some(s.def),
        Value::MStruct(s) => Some(s.borrow().def),
        _ => None,
    }
}

fn sym_arg(it: &mut Interp, name: &str, v: &Value) -> Result<Sym, Ctrl> {
    match v {
        Value::Sym(s) => Ok(s.clone()),
        _ => Err(it.err(format!("{name}: field name must be a Symbol"))),
    }
}

fn b_fieldtypes(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "fieldtypes", a, 1, 1)?;
    match (&a[0], struct_id_of(&a[0])) {
        (Value::Type(_), Some(id)) => Ok(Value::tuple(it.types.structs[id as usize].types.iter().map(|t| Value::Type(Rc::new(t.clone()))).collect())),
        (Value::Type(_), None) => Ok(Value::tuple(vec![])),
        _ => Err(no_method(it, "fieldtypes", a)),
    }
}

fn b_fieldtype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "fieldtype", a, 2, 2)?;
    let f = sym_arg(it, "fieldtype", &a[1])?;
    let Some(id) = struct_id_of(&a[0]).filter(|_| matches!(a[0], Value::Type(_))) else { return Err(no_method(it, "fieldtype", a)) };
    let d = &it.types.structs[id as usize];
    match d.fields.iter().position(|x| *x == f) {
        Some(i) => Ok(Value::Type(Rc::new(d.types[i].clone()))),
        None => Err(it.err(format!("type {} has no field {f}", d.name))),
    }
}

fn b_hasfield(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "hasfield", a, 2, 2)?;
    let f = sym_arg(it, "hasfield", &a[1])?;
    Ok(Value::Bool(struct_id_of(&a[0]).filter(|_| matches!(a[0], Value::Type(_))).is_some_and(|id| it.types.structs[id as usize].fields.contains(&f))))
}

/// `getproperty(x, s)`: a field (a NamedTuple's or a struct's); a type's own `getproperty`
/// method, if it has one, is found by dispatch before this.
fn b_getproperty(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "getproperty", a, 2, 2)?;
    let name = sym_arg(it, "getproperty", &a[1])?;
    let o = a[0].clone();
    it.getfield(&o, &name)
}

fn b_hasproperty(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "hasproperty", a, 2, 2)?;
    let f = sym_arg(it, "hasproperty", &a[1])?;
    Ok(Value::Bool(match &a[0] {
        Value::NamedTuple(nt) => nt.0.contains(&f),
        v => struct_id_of(v).filter(|_| !matches!(v, Value::Type(_))).is_some_and(|id| it.types.structs[id as usize].fields.contains(&f)),
    }))
}

fn b_propertynames(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "propertynames", a, 1, 1)?;
    Ok(Value::tuple(match &a[0] {
        Value::NamedTuple(nt) => nt.0.iter().map(|f| Value::Sym(f.clone())).collect(),
        v => match struct_id_of(v).filter(|_| !matches!(v, Value::Type(_))) {
            Some(id) => it.types.structs[id as usize].fields.iter().map(|f| Value::Sym(f.clone())).collect(),
            None => vec![],
        },
    }))
}

/// `setfield!(x, s, v)` / `setproperty!(x, s, v)` on a mutable struct (shared, so the change is
/// seen everywhere); an immutable value cannot be changed in place.
fn b_setfield(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "setfield!", a, 3, 3)?;
    let f = sym_arg(it, "setfield!", &a[1])?;
    let v = a[2].clone();
    match &a[0] {
        Value::MStruct(s) => {
            let s = s.clone();
            let def = s.borrow().def;
            let (pos, t, name) = {
                let d = &it.types.structs[def as usize];
                (d.fields.iter().position(|x| *x == f), d.types.clone(), d.name.clone())
            };
            let Some(i) = pos else { return Err(it.err(format!("type {name} has no field {f}"))) };
            let v = if t[i] != Type::Any && !it.types.isa(&v, &t[i]) { convert_to(it, &t[i], v)? } else { v };
            let was = crate::value::shape(&s.borrow().fields[i]);
            crate::value::note_write(was, &v);
            s.borrow_mut().fields[i] = v.clone();
            Ok(v)
        }
        Value::Struct(s) => {
            let name = it.types.structs[s.def as usize].name.clone();
            Err(it.err(format!("setfield!: immutable struct of type {name} cannot be changed")))
        }
        _ => Err(no_method(it, "setfield!", a)),
    }
}

/// `Base.tail(t)` / `Base.front(t)`: a tuple without its first / last element.
fn b_tail(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "tail", a, 1, 1)?;
    match &a[0] {
        Value::Tuple(t) if !t.is_empty() => Ok(Value::tuple(t[1..].to_vec())),
        Value::Tuple(_) => Err(it.err("ArgumentError: Cannot call tail on an empty tuple.")),
        _ => Err(no_method(it, "tail", a)),
    }
}

fn b_front(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "front", a, 1, 1)?;
    match &a[0] {
        Value::Tuple(t) if !t.is_empty() => Ok(Value::tuple(t[..t.len() - 1].to_vec())),
        Value::Tuple(_) => Err(it.err("ArgumentError: Cannot call front on an empty tuple.")),
        _ => Err(no_method(it, "front", a)),
    }
}

/// `isconcretetype(T)`: whether values can have exactly this type (in Tuar's type system).
fn b_isconcretetype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "isconcretetype", a, 1, 1)?;
    fn concrete(t: &Type) -> bool {
        match t {
            Type::Nothing | Type::Missing | Type::Bool | Type::Int64 | Type::Float64 | Type::Fix(_) | Type::BigInt | Type::BigFloat | Type::Char | Type::String | Type::Symbol | Type::Range | Type::FnOf(_) | Type::Struct(_) | Type::DataType => true,
            Type::Array(Some(e), Some(_)) => concrete(e),
            Type::Tuple(Some(ts)) => ts.iter().all(concrete),
            Type::StructP(_, ps) => ps.iter().all(|p| p.as_ref().is_some_and(concrete)),
            Type::Param(_, ps) => !ps.is_empty() && ps.iter().all(|p| p.as_ref().is_some_and(concrete)),
            Type::TypeOf(_) => true,
            _ => false,
        }
    }
    match &a[0] {
        Value::Type(t) => Ok(Value::Bool(concrete(t))),
        _ => Ok(Value::Bool(false)),
    }
}

/// `Logging.with_logger(f, NullLogger())` mutes log messages while `f` runs (`_log_mute(±1)`).
fn b_log_mute(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_log_mute", a, 1, 1)?;
    if let Value::Int(d) = a[0] {
        it.log_muted += d as i32;
    }
    Ok(Value::Nothing)
}

fn b_getfield(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "getfield", a, 2, 2)?;
    let name = match &a[1] {
        Value::Sym(s) => s.clone(),
        _ => return Err(it.err("getfield: field name must be a Symbol")),
    };
    let o = a[0].clone();
    it.getfield(&o, &name)
}

fn b_error(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let s = print_args(it, a)?;
    Err(it.err(s))
}

fn b_throw(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "throw", a, 1, 1)?;
    let v = a.pop().unwrap();
    let msg = error_message(it, &v)?;
    let mut e = crate::interp::TuarError::new(msg, it.line);
    e.value = Some(v);
    Err(Ctrl::Err(Box::new(e)))
}

fn b_rethrow(it: &mut Interp, a: &mut Vec<Value>, k: Kw) -> R {
    if a.is_empty() {
        return Err(it.err("rethrow() without an argument is not supported in Tuar: use rethrow(e) with the caught exception"));
    }
    b_throw(it, a, k)
}

fn b_identity(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "identity", a, 1, 1)?;
    Ok(a.pop().unwrap())
}

fn b_time_ns(it: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Int(it.start.elapsed().as_nanos() as i64))
}

fn b_time(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    let t = crate::clock::since_epoch().map(|d| d.as_secs_f64()).unwrap_or(0.0);
    Ok(Value::Float(t))
}

fn b_include(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "include", a, 1, 2)?;
    if a.len() == 2 {
        return crate::meta::include_in(it, a);
    }
    let Value::Str(path) = &a[0] else { return Err(it.err("include: path must be a string")) };
    let base = std::path::Path::new(&it.file).parent().map(|p| p.to_path_buf()).unwrap_or_default();
    let full = base.join(&**path);
    let src = std::fs::read_to_string(&full).map_err(|e| it.err(format!("SystemError: opening file \"{}\": {e}", full.display())))?;
    let saved = std::mem::replace(&mut it.file, full.display().to_string());
    let saved_line = it.line;
    let r = it.run_source(&src);
    let file = std::mem::replace(&mut it.file, saved);
    it.line = saved_line;
    r.map_err(|mut e| {
        // an error outside any function (syntax, a definition) has no frame of its own yet
        if e.trace.last().map(|f| &*f.0) != Some("top-level scope") {
            e.trace.push((Rc::from("top-level scope"), e.line, Rc::from(file.as_str())));
        }
        Ctrl::Err(Box::new(e))
    })
}

fn b_exit(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let code = match a.first() {
        Some(v) => to_i64(it, v)? as i32,
        None => 0,
    };
    crate::ffi::run_finalizers(it, true);
    it.flush_out();
    crate::host::exit(code);
    Err(it.err("exit: there is no process to end here"))
}

// ---------------------------------------------------------------------------------- arrays

fn b_length(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "length", a, 1, 1)?;
    Ok(Value::Int(match &a[0] {
        Value::Arr(x) => x.len() as i64,
        Value::Range(r) => r.count(),
        Value::Tuple(t) => t.len() as i64,
        Value::NamedTuple(t) => t.0.len() as i64,
        Value::Str(s) => s.chars().count() as i64,
        Value::Int(_) | Value::Float(_) | Value::Bool(_) => 1,
        Value::Dict(d) => d.len() as i64,
        Value::Pair(_) => 2,
        _ => return Err(no_method(it, "length", a)),
    }))
}

/// `_run(words, wait, capture, quiet)`: run a program. Its exit code (0 without waiting), and what
/// it wrote if `capture`.
fn b_run(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_run", a, 4, 4)?;
    let words: Vec<String> = values_of(it, &a[0])?.iter().map(|w| if let Value::Str(s) = w { s.to_string() } else { it.types.print_str(w) }).collect();
    let on = |v: &Value| matches!(v, Value::Bool(true));
    let (wait, capture, quiet) = (on(&a[1]), on(&a[2]), on(&a[3]));
    let Some((program, rest)) = words.split_first() else { return Err(it.err("ArgumentError: cannot run an empty command")) };
    if cfg!(target_family = "wasm") {
        return Err(it.err("programs cannot be run here"));
    }
    use std::process::Stdio;
    it.flush_out();
    let mut c = std::process::Command::new(program);
    c.args(rest);
    if quiet {
        c.stdout(Stdio::null()).stderr(Stdio::null());
    }
    if capture {
        c.stdout(Stdio::piped());
    }
    let failed = |it: &mut Interp, e: std::io::Error| it.err(format!("IOError: could not spawn `{}`: {e}", words.join(" ")));
    let child = c.spawn().map_err(|e| failed(it, e))?;
    if !wait {
        return Ok(Value::tuple(vec![Value::Int(0), Value::str("")]));
    }
    let done = child.wait_with_output().map_err(|e| failed(it, e))?;
    Ok(Value::tuple(vec![Value::Int(done.status.code().unwrap_or(-1) as i64), Value::str(&String::from_utf8_lossy(&done.stdout))]))
}

/// `_pkg(command, words)`: the package manager.
fn b_pkg(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "Pkg", a, 2, 2)?;
    let Value::Str(command) = &a[0] else { return Err(no_method(it, "Pkg", a)) };
    let words: Vec<String> = values_of(it, &a[1])?.iter().map(|w| it.types.print_str(w)).collect();
    let Some(run) = crate::pkg::MANAGER.get() else { return Err(it.err("packages cannot be installed from here: use the `tuar` program")) };
    let here = std::env::current_dir().unwrap_or_default();
    let mut said = Vec::new();
    it.flush_out();
    let r = run(command, &words, &here, &mut |l| {
        eprintln!("{l}");
        said.push(l.to_string());
    });
    r.map_err(|e| it.err(e))?;
    Ok(Value::Nothing)
}

/// `_fetch_url(url, path)`: the file at `url`, saved as `path`.
fn b_fetch_url(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let (Some(Value::Str(url)), Some(Value::Str(path))) = (a.first(), a.get(1)) else { return Err(no_method(it, "download", a)) };
    let Some(get) = crate::pkg::FETCH.get() else { return Err(it.err("files cannot be downloaded from here: use the `tuar` program")) };
    let bytes = get(url).map_err(|e| it.err(e))?;
    std::fs::write(&**path, bytes).map_err(|e| it.err(format!("SystemError: opening file \"{path}\": {e}")))?;
    Ok(a[1].clone())
}

fn b_filesize(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "filesize", a, 1, 1)?;
    // (0 for a file that does not exist, as in Julia)
    Ok(Value::Int(std::fs::metadata(&*path_arg(it, "filesize", a)?).map_or(0, |m| m.len() as i64)))
}

/// `_showable(mime, x)`: is there a method `show(io, mime, x)`?
fn b_showable(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "showable", a, 2, 2)?;
    let tys = [Type::Any, type_of_simple(&a[0]), type_of_simple(&a[1])];
    Ok(Value::Bool(it.has_method("show", &tys)))
}

fn b_abspath(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "abspath", a, 1, 1)?;
    let Value::Str(p) = &a[0] else { return Err(no_method(it, "abspath", a)) };
    let full = std::path::absolute(&**p).map_err(|e| it.err(format!("SystemError: abspath {p:?}: {e}")))?;
    // `a/../b` and `a/.` are resolved in the text, as in Julia
    let mut out = std::path::PathBuf::new();
    for c in full.components() {
        match c {
            std::path::Component::ParentDir => {
                out.pop();
            }
            std::path::Component::CurDir => {}
            c => out.push(c),
        }
    }
    Ok(Value::str(&out.to_string_lossy()))
}

fn b_codeunits(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "codeunits", a, 1, 1)?;
    let Value::Str(s) = &a[0] else { return Err(no_method(it, "codeunits", a)) };
    bytes_value(it, s.as_bytes())
}

fn bytes_value(it: &mut Interp, b: &[u8]) -> R {
    let bytes: Vec<Value> = b.iter().map(|b| Value::Fix(Bits::new(*b as u128), IW::U8)).collect();
    Ok(Value::arr(typed_array(it, &Type::Fix(IW::U8), bytes, vec![b.len()])?))
}

fn b_ncodeunits(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.as_slice() {
        [Value::Str(s)] => Ok(Value::Int(s.len() as i64)),
        _ => Err(no_method(it, "ncodeunits", a)),
    }
}

/// Julia's BoundsError text for byte index `i` of `s`.
fn str_bounds_err(s: &str, i: i64) -> String {
    format!("BoundsError: attempt to access {}-codeunit String at index [{i}]", s.len())
}

/// Julia's `StringIndexError` text for a byte index `i` (1-based) inside a character of `s`.
pub(crate) fn str_index_err(s: &str, i: i64) -> String {
    let mut m = format!("StringIndexError: invalid index [{i}]");
    if i >= 1 && uz(i) <= s.len() {
        let p = str_thisind(s, i).unwrap_or(i);
        let c = |j: i64| s[uz(j) - 1..].chars().next().map(|c| c.escape_debug().to_string()).unwrap_or_default();
        let n = str_next(s, p, 1);
        if uz(n) <= s.len() {
            m += &format!(", valid nearby indices [{p}]=>'{}', [{n}]=>'{}'", c(p), c(n));
        } else {
            m += &format!(", valid nearby index [{p}]=>'{}'", c(p));
        }
    }
    m
}

fn str_isvalid(s: &str, i: i64) -> bool {
    i >= 1 && uz(i) <= s.len() && s.is_char_boundary(uz(i) - 1)
}

/// Julia's `thisind(s, i)`: the first byte of the character that byte `i` belongs to.
fn str_thisind(s: &str, i: i64) -> Result<i64, String> {
    let z = s.len() as i64;
    if i == 0 || i == z + 1 {
        return Ok(i);
    }
    if i < 1 || i > z {
        return Err(str_bounds_err(s, i));
    }
    let mut j = uz(i) - 1;
    while !s.is_char_boundary(j) {
        j -= 1;
    }
    Ok(j as i64 + 1)
}

/// `nextind(s, i, n)` for `0 <= i <= ncodeunits(s)` and `n >= 1` (past the end it counts bytes).
fn str_next(s: &str, mut i: i64, mut n: i64) -> i64 {
    let z = s.len() as i64;
    while n > 0 && i < z {
        i += 1;
        n -= str_isvalid(s, i) as i64;
    }
    i + n
}

/// `nextind`, `prevind`, `thisind` and `isvalid` on a string, as Julia's Base.
fn b_strind(it: &mut Interp, a: &mut Vec<Value>, name: &str) -> R {
    let (s, i, n) = match a.as_slice() {
        [Value::Str(s), Value::Int(i)] => (s.clone(), *i, 1),
        [Value::Str(s), Value::Int(i), Value::Int(n)] if name == "nextind" || name == "prevind" => (s.clone(), *i, *n),
        _ => return Err(no_method(it, name, a)),
    };
    let s: &str = &s;
    let z = s.len() as i64;
    let at = |i: i64| -> Result<i64, String> {
        if str_thisind(s, i)? == i { Ok(i) } else { Err(str_index_err(s, i)) }
    };
    let r = match name {
        "isvalid" => return Ok(Value::Bool(str_isvalid(s, i))),
        "thisind" => str_thisind(s, i),
        _ if n < 0 => Err(format!("ArgumentError: n cannot be negative: {n}")),
        "nextind" if !(0..=z).contains(&i) => Err(str_bounds_err(s, i)),
        "nextind" if n == 0 => at(i),
        "nextind" => Ok(str_next(s, i, n)),
        _ if !(1..=z + 1).contains(&i) => Err(str_bounds_err(s, i)),
        _ if n == 0 => at(i),
        _ => {
            let (mut i, mut n) = (i, n);
            while n > 0 && i > 1 {
                i -= 1;
                n -= str_isvalid(s, i) as i64;
            }
            Ok(i - n)
        }
    };
    r.map(Value::Int).map_err(|m| it.err(m))
}

fn b_nextind(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    b_strind(it, a, "nextind")
}
fn b_prevind(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    b_strind(it, a, "prevind")
}
fn b_thisind(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    b_strind(it, a, "thisind")
}
fn b_isvalid(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if let [Value::Type(t), x] = a.as_slice() {
        if **t == Type::Char {
            let n = to_i64(it, x)?;
            return Ok(Value::Bool(u32::try_from(n).is_ok_and(|n| char::from_u32(n).is_some())));
        }
    }
    b_strind(it, a, "isvalid")
}

fn b_textwidth(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.as_slice() {
        [Value::Str(s)] => Ok(Value::Int(crate::textwidth::str_width(s) as i64)),
        [Value::Char(c)] => Ok(Value::Int(crate::textwidth::char_width(*c) as i64)),
        _ => Err(no_method(it, "textwidth", a)),
    }
}

// ----------------------------------------------------------------------------- files

fn path_arg(it: &Interp, name: &str, a: &[Value]) -> Result<Rc<str>, Ctrl> {
    match a.first() {
        Some(Value::Str(p)) => Ok(p.clone()),
        _ => Err(no_method(it, name, a)),
    }
}

fn io_err(it: &Interp, what: &str, path: &str, e: std::io::Error) -> Ctrl {
    it.err(format!("SystemError: {what} \"{path}\": {e}"))
}

/// `catch_backtrace()`: the frames of the error last caught, as (function, file, line) tuples
/// (Julia gives instruction pointers; `Base.show_backtrace` and `showerror(io, e, bt)` print either).
fn b_catch_backtrace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "catch_backtrace", a, 0, 0)?;
    let rows = it.trace_rows(&it.caught.clone());
    let v: Vec<Value> = rows.into_iter().map(|(f, file, line)| Value::tuple(vec![Value::str(&f), Value::str(&file), Value::Int(line as i64)])).collect();
    Ok(Value::arr(Array::vec_any(v)))
}

pub(crate) fn read_text_file(it: &Interp, name: &str, path: &str) -> Result<String, Ctrl> {
    use std::io::ErrorKind;
    use std::path::Path;

    std::fs::read_to_string(path).map_err(|e| {
        let path = Path::new(path);
        let hint = match e.kind() {
            ErrorKind::NotFound if path.is_relative() => std::env::current_dir()
                .map(|cwd| format!(" Relative paths are resolved from {:?}.", cwd.display().to_string()))
                .unwrap_or_default(),
            ErrorKind::InvalidData => " The file must contain UTF-8 text.".into(),
            _ if path.is_dir() => " The path is a directory. Pass the path to a file.".into(),
            _ => String::new(),
        };
        it.err(format!("SystemError: {name} could not read {:?}: {e}.{hint}", path.display().to_string()))
    })
}

/// `tempname()`: a fresh path in the temporary directory (the file is not created), as Julia's.
fn b_tempname(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "tempname", a, 0, 0)?;
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNT: AtomicU64 = AtomicU64::new(0);
    let nanos = crate::clock::since_epoch().map_or(0, |d| d.subsec_nanos() as u64);
    let tag = (crate::host::pid() as u64) << 32 ^ nanos ^ COUNT.fetch_add(1, Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let p = temp_dir(it, "tempname")?.join(format!("jl_{:x}", tag & 0xFFFF_FFFF_FFFF));
    Ok(Value::str(&p.to_string_lossy()))
}

fn temp_dir(it: &Interp, f: &str) -> Result<std::path::PathBuf, Ctrl> {
    crate::host::temp_dir().ok_or_else(|| it.err(format!("{f}: there is no temporary directory here")))
}

fn b_tempdir(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "tempdir", a, 0, 0)?;
    let d = temp_dir(it, "tempdir")?;
    Ok(Value::str(d.to_string_lossy().trim_end_matches(['\\', '/'])))
}

fn b_isfile(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "isfile", a, 1, 1)?;
    Ok(Value::Bool(std::path::Path::new(&*path_arg(it, "isfile", a)?).is_file()))
}

fn b_rm(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "rm", a, 1, 1)?;
    let p = path_arg(it, "rm", a)?;
    std::fs::remove_file(&*p).map_err(|e| io_err(it, "unlink", &p, e))?;
    Ok(Value::Nothing)
}

/// `read(path, String)` (an IOBuffer has no read position in Tuar: use `String(take!(io))`)
fn b_read(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.as_slice() {
        [Value::Str(p), Value::Type(t)] if **t == Type::String => read_text_file(it, "read", p).map(|s| Value::str(&s)),
        // the bytes
        [Value::Str(p)] => {
            let b = std::fs::read(&**p).map_err(|e| io_err(it, "opening file", p, e))?;
            bytes_value(it, &b)
        }
        [io @ Value::MStruct(_), Value::Type(t)] if **t == Type::String && is_io(it, io) => {
            let (s, i) = io_read_state(io);
            set_io_ptr(io, s.len() + 1);
            Ok(Value::str(&s[(i - 1).min(s.len())..]))
        }
        _ => {
            let types = a.iter().map(|v| it.type_name_of(v)).collect::<Vec<_>>().join(", ");
            Err(it.err(format!("MethodError: read({types}). Use read(path, String) or read(io, String) for UTF-8 text.")))
        }
    }
}

/// An IOBuffer's contents and read position.
fn io_read_state(io: &Value) -> (String, usize) {
    match io {
        Value::MStruct(m) => {
            let b = m.borrow();
            let s = match &b.fields[0] {
                Value::Str(s) => s.to_string(),
                _ => String::new(),
            };
            let i = match b.fields.get(1) {
                Some(Value::Int(i)) => uz((*i).max(1)),
                _ => 1,
            };
            (s, i)
        }
        _ => (String::new(), 1),
    }
}

fn set_io_ptr(io: &Value, i: usize) {
    if let Value::MStruct(m) = io {
        if let Some(f) = m.borrow_mut().fields.get_mut(1) {
            *f = Value::Int(i as i64);
        }
    }
}

/// The next line of an IOBuffer (`None` at its end); without its line end unless `keep`.
fn io_readline(io: &Value, keep: bool) -> Option<String> {
    let (s, i) = io_read_state(io);
    if i > s.len() {
        return None;
    }
    let rest = &s[i - 1..];
    let (line, used) = match rest.find('\n') {
        Some(j) => (&rest[..=j], j + 1),
        None => (rest, rest.len()),
    };
    set_io_ptr(io, i + used);
    Some(if keep { line.to_string() } else { line.strip_suffix('\n').map(|l| l.strip_suffix('\r').unwrap_or(l)).unwrap_or(line).to_string() })
}

/// `readline(io; keep = false)`: the next line of an IOBuffer (`""` at its end, as Julia).
fn b_readline(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "readline", a, 1, 1)?;
    let keep = matches!(kwarg(kw, "keep"), Some(Value::Bool(true)));
    // `readline(path)`: a file's first line
    if let Value::Str(p) = &a[0] {
        let s = read_text_file(it, "readline", &p.to_string())?;
        let line = s.split_inclusive('\n').next().unwrap_or("");
        return Ok(Value::str(if keep { line } else { line.trim_end_matches('\n').trim_end_matches('\r') }));
    }
    if !is_io(it, &a[0]) || !matches!(a[0], Value::MStruct(_)) {
        return Err(no_method(it, "readline", a));
    }
    Ok(Value::str(&io_readline(&a[0], keep).unwrap_or_default()))
}

/// `eof(io)`: has an IOBuffer been read to its end?
fn b_eof(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "eof", a, 1, 1)?;
    if !is_io(it, &a[0]) || !matches!(a[0], Value::MStruct(_)) {
        return Err(no_method(it, "eof", a));
    }
    let (s, i) = io_read_state(&a[0]);
    Ok(Value::Bool(i > s.len()))
}

/// `readlines(path)`: the lines without their line ends.
fn b_readlines(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "readlines", a, 1, 1)?;
    if is_io(it, &a[0]) && matches!(a[0], Value::MStruct(_)) {
        let mut lines = Vec::new();
        while let Some(l) = io_readline(&a[0], false) {
            lines.push(Value::str(&l));
        }
        return Ok(Value::arr(Array { dims: vec![lines.len()], data: ArrData::Any(AnyVec::typed(lines, &Type::String)) }));
    }
    let p = path_arg(it, "readlines", a)?;
    let s = read_text_file(it, "readlines", &p)?;
    let lines: Vec<Value> = s.lines().map(Value::str).collect();
    Ok(Value::arr(Array { dims: vec![lines.len()], data: ArrData::Any(AnyVec::typed(lines, &Type::String)) }))
}

/// `write(path, s::String)`: the number of bytes written.
/// The bytes of a `Vector{UInt8}` (which Tuar stores as values).
fn array_bytes(x: &Array) -> Vec<u8> {
    (0..x.len()).map(|i| if let Value::Fix(b, _) = x.get(i) { b.get() as u8 } else { 0 }).collect()
}

fn b_write(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.as_slice() {
        // `write(io, s)`: text into an IOBuffer or stdout (the number of bytes)
        [io, Value::Str(_) | Value::Char(_)] if is_io(it, io) => {
            let (io, s) = (io.clone(), it.types.print_str(&a[1]));
            io_write(it, &io, &s);
            Ok(Value::Int(s.len() as i64))
        }
        // bytes to a file
        [Value::Str(p), Value::Arr(x)] if x.eltype() == Type::Fix(IW::U8) => {
            let b = array_bytes(x);
            std::fs::write(&**p, &b).map_err(|e| io_err(it, "opening file", p, e))?;
            Ok(Value::Int(b.len() as i64))
        }
        [Value::Str(p), Value::Str(s)] => {
            std::fs::write(&**p, s.as_bytes()).map_err(|e| io_err(it, "opening file", p, e))?;
            Ok(Value::Int(s.len() as i64))
        }
        _ => Err(no_method(it, "write", a)),
    }
}

fn b_size(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "size", a, 1, 2)?;
    let d = match &a[0] {
        Value::Arr(x) => x.dims.clone(),
        Value::Range(r) => vec![r.len()],
        Value::Tuple(t) => vec![t.len()],
        Value::Int(_) | Value::Float(_) => vec![],
        _ => return Err(no_method(it, "size", a)),
    };
    if a.len() == 2 {
        let k = to_i64(it, &a[1])?;
        if k < 1 {
            return Err(it.err("ArgumentError: dimension out of range"));
        }
        return Ok(Value::Int(d.get(uz(k) - 1).copied().unwrap_or(1) as i64));
    }
    Ok(Value::tuple(d.into_iter().map(|x| Value::Int(x as i64)).collect()))
}

fn b_ndims(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "ndims", a, 1, 1)?;
    Ok(Value::Int(match &a[0] {
        Value::Arr(x) => x.dims.len() as i64,
        Value::Range(_) => 1,
        _ => 0,
    }))
}

fn b_lastindex(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "lastindex", a, 1, 2)?;
    if a.len() == 2 {
        let mut args = vec![a[0].clone(), a[1].clone()];
        return b_size(it, &mut args, &[]);
    }
    match &a[0] {
        Value::Str(s) => {
            // index of the last character's first byte
            let n = s.char_indices().last().map(|(i, _)| i + 1).unwrap_or(0);
            Ok(Value::Int(n as i64))
        }
        _ => b_length(it, a, &[]),
    }
}

fn b_firstindex(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Int(1))
}

fn b_eachindex(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "eachindex", a, 1, 8)?;
    let n = match b_length(it, &mut vec![a[0].clone()], &[])? {
        Value::Int(n) => n,
        _ => 0,
    };
    for other in a[1..].iter() {
        let m = match b_length(it, &mut vec![other.clone()], &[])? {
            Value::Int(n) => n,
            _ => 0,
        };
        if m != n {
            return Err(it.err("DimensionMismatch: all inputs to eachindex must have the same indices"));
        }
    }
    Ok(Value::Range(Rc::new(Range::int(1, 1, n))))
}

fn b_axes(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "axes", a, 1, 2)?;
    let d = dims_of(&a[0]);
    if a.len() == 2 {
        let k = uz(to_i64(it, &a[1])?);
        return Ok(Value::Range(Rc::new(Range::int(1, 1, d.get(k - 1).copied().unwrap_or(1) as i64))));
    }
    Ok(Value::tuple(d.into_iter().map(|n| Value::Range(Rc::new(Range::int(1, 1, n as i64)))).collect()))
}

fn fill_impl(it: &mut Interp, name: &str, a: &mut Vec<Value>, v: f64) -> R {
    let (t, rest) = match a.first() {
        Some(Value::Type(t)) => ((**t).clone(), &a[1..]),
        _ => (Type::Float64, &a[..]),
    };
    let _ = name;
    let dims = dims_from(it, rest)?;
    Ok(Value::arr(filled(&t, dims, v)))
}

fn b_zeros(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    fill_impl(it, "zeros", a, 0.0)
}
fn b_ones(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    fill_impl(it, "ones", a, 1.0)
}
fn b_falses(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let dims = dims_from(it, a)?;
    Ok(Value::arr(filled(&Type::Bool, dims, 0.0)))
}
fn b_trues(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let dims = dims_from(it, a)?;
    Ok(Value::arr(filled(&Type::Bool, dims, 1.0)))
}

fn b_fill(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.is_empty() {
        return Err(no_method(it, "fill", a));
    }
    let v = a[0].clone();
    let dims = dims_from(it, &a[1..])?;
    let n: usize = dims.iter().product();
    let data = match v {
        Value::Float(x) => ArrData::F64(vec![x; n]),
        Value::Int(x) => ArrData::I64(vec![x; n]),
        Value::Bool(x) => ArrData::Bool(vec![x; n]),
        other => {
            let t = type_of_simple(&other);
            ArrData::Any(AnyVec::typed(vec![other; n], &t))
        }
    };
    Ok(Value::arr(Array { dims, data }))
}

fn b_fill_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "fill!", a, 2, 2)?;
    let v = a[1].clone();
    crate::index::broadcast_assign(&mut a[0], v).map_err(|m| it.err(m))?;
    Ok(a[0].clone())
}

fn b_similar(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "similar", a, 1, 8)?;
    let (et, dims) = match &a[0] {
        Value::Arr(x) => {
            let t = match a.get(1) {
                Some(Value::Type(t)) => (**t).clone(),
                _ => x.eltype(),
            };
            let rest = if matches!(a.get(1), Some(Value::Type(_))) { &a[2..] } else { &a[1..] };
            (t, if rest.is_empty() { x.dims.clone() } else { dims_from(it, rest)? })
        }
        Value::Range(r) => (Type::Float64, vec![r.len()]),
        _ => return Err(no_method(it, "similar", a)),
    };
    Ok(Value::arr(filled(&et, dims, 0.0)))
}

fn b_copy(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "copy", a, 1, 1)?;
    // value semantics: a copy is the same value (copy-on-write handles the rest)
    Ok(match &a[0] {
        Value::MStruct(s) => Value::MStruct(Rc::new(std::cell::RefCell::new(s.borrow().clone()))),
        Value::Range(_) => return collect(it, a, &[]),
        v => v.clone(),
    })
}

pub fn collect(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "collect", a, 1, 2)?;
    if a.len() == 2 {
        if let Value::Type(t) = &a[0] {
            let t = (**t).clone();
            let vals = values_of(it, &a[1])?;
            return typed_vector(it, &t, vals);
        }
    }
    match &a[0] {
        Value::Arr(_) => Ok(a[0].clone()),
        Value::Range(r) => Ok(Value::arr(match **r {
            Range::Int { .. } => Array::vec_i64((0..r.len()).map(|i| r.get(i).as_i64().unwrap()).collect()),
            Range::Float { .. } => Array::vec_f64((0..r.len()).map(|i| r.get(i).as_f64().unwrap()).collect()),
        })),
        Value::Str(s) => Ok(Value::arr(Array::vec_any(s.chars().map(Value::Char).collect()))),
        v => {
            let vals = values_of(it, v)?;
            let n = vals.len();
            Ok(Value::arr(Array::from_values(vals, vec![n])))
        }
    }
}

/// `T[...]` literals: convert elements to `T`, keeping the shape.
fn b_typed_array(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "#typed_array", a, 2, 2)?;
    let Value::Type(t) = &a[0] else { return Err(it.err("typed array literal needs a type")) };
    let t = (**t).clone();
    let v = a.pop().unwrap();
    // `SA[1 2; 3 4]`
    if let Type::SArr(..) = t {
        return static_of(it, v);
    }
    let r = convert_to(it, &Type::Array(Some(Box::new(t.clone())), None), v)?;
    // the element type is `T`, not the source's narrower one (`Any[x for x in xs]` of `Real`s)
    if let Value::Arr(x) = &r {
        if let ArrData::Any(d) = &x.data {
            if d.t.as_deref() != Some(&t) {
                let mut y = (**x).clone();
                y.data = ArrData::Any(AnyVec::typed(d.v.clone(), &t));
                return Ok(Value::arr(y));
            }
        }
    }
    Ok(r)
}

fn b_vec(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "vec", a, 1, 1)?;
    match a.pop().unwrap() {
        Value::Arr(x) => {
            let mut x = (*x).clone();
            x.dims = vec![x.len()];
            Ok(Value::arr(x))
        }
        v => collect(it, &mut vec![v], &[]),
    }
}

/// `:`, as the index syntax or as the function.
fn is_colon(it: &Interp, v: &Value) -> bool {
    matches!(v, Value::Sym(s) if &**s == ":") || matches!(v, Value::Func(f) if it.types.colon == Some(*f))
}

fn b_reshape(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.is_empty() {
        return Err(no_method(it, "reshape", a));
    }
    let src = collect(it, &mut vec![a[0].clone()], &[])?;
    let Value::Arr(x) = src else { return Err(no_method(it, "reshape", a)) };
    let n = x.len();
    // allow one `:` dimension
    let rest = &a[1..];
    let rest: Vec<Value> = if let [Value::Tuple(t)] = rest { t.to_vec() } else { rest.to_vec() };
    let mut dims = Vec::new();
    let mut colon = None;
    for (k, d) in rest.iter().enumerate() {
        match d {
            d if is_colon(it, d) => {
                colon = Some(k);
                dims.push(1);
            }
            v => dims.push(uz(to_i64(it, v)?)),
        }
    }
    if let Some(k) = colon {
        let p: usize = dims.iter().enumerate().filter(|(i, _)| *i != k).map(|(_, d)| *d).product();
        dims[k] = if p == 0 { 0 } else { n / p };
    }
    if dims.iter().product::<usize>() != n {
        return Err(it.err(format!("DimensionMismatch: new dimensions {:?} must be consistent with array length {n}", dims)));
    }
    let mut y = (*x).clone();
    y.dims = dims;
    Ok(Value::arr(y))
}

fn arr_mut<'a>(it: &Interp, v: &'a mut Value, name: &str) -> Result<&'a mut Array, Ctrl> {
    match v {
        Value::Arr(rc) => Ok(Rc::make_mut(rc)),
        other => {
            let t = it.type_name_of(other);
            Err(it.err(format!("MethodError: no method matching {name}(::{t}, ...)")))
        }
    }
}

fn push_value(it: &mut Interp, arr: &mut Array, v: Value) -> Result<(), Ctrl> {
    if arr.dims.len() != 1 {
        return Err(it.err("push! is only defined for vectors"));
    }
    let v = match &arr.data {
        ArrData::Any(AnyVec { t: Some(t), .. }) if **t != Type::Any => {
            let t = t.clone();
            convert_to(it, &t, v)?
        }
        _ => v,
    };
    match (&mut arr.data, v) {
        (ArrData::F64(d), Value::Float(x)) => d.push(x),
        (ArrData::F64(d), Value::Int(x)) => d.push(x as f64),
        (ArrData::I64(d), Value::Int(x)) => d.push(x),
        (ArrData::I64(d), Value::Float(x)) if x.fract() == 0.0 => d.push(x as i64),
        (ArrData::I64(_), Value::Float(x)) => return Err(it.err(format!("InexactError: Int64({})", fmt_float(x)))),
        (ArrData::I64(d), ref x @ (Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_))) => d.push(crate::ints::to_int_s(x).unwrap().map_err(|m| it.err(m))?),
        (ArrData::F64(d), ref x @ (Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_))) => d.push(crate::ints::to_f64(x).unwrap()),
        (ArrData::Bool(d), Value::Bool(x)) => d.push(x),
        (ArrData::Any(d), v) => d.push(v),
        (data, v) => {
            let et = match data {
                ArrData::F64(_) => "Float64",
                ArrData::I64(_) => "Int64",
                ArrData::Bool(_) => "Bool",
                ArrData::Any(_) => "Any",
                ArrData::Gpu(_) => unreachable!("an array on the GPU"),
            };
            let t = it.type_name_of(&v);
            return Err(it.err(format!("MethodError: Cannot `convert` an object of type {t} to an object of type {et}")));
        }
    }
    arr.dims[0] += 1;
    Ok(())
}

fn b_push(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() < 2 {
        return Err(no_method(it, "push!", a));
    }
    if let Value::Dict(_) = a[0] {
        return crate::dict::push_dict(it, a);
    }
    let items: Vec<Value> = a.drain(1..).collect();
    // an empty untyped vector `[]` adopts nothing: it stays Vector{Any}, as in Julia
    let arr = arr_mut(it, &mut a[0], "push!")?;
    for v in items {
        push_value(it, arr, v)?;
    }
    Ok(a[0].clone())
}

fn b_append(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "append!", a, 2, 2)?;
    let items = values_of(it, &a[1])?;
    let arr = arr_mut(it, &mut a[0], "append!")?;
    for v in items {
        push_value(it, arr, v)?;
    }
    a.truncate(1);
    Ok(a[0].clone())
}

fn b_pop(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if let Some(Value::Dict(_)) = a.first() {
        return crate::dict::pop_dict(it, a);
    }
    nargs(it, "pop!", a, 1, 1)?;
    let arr = arr_mut(it, &mut a[0], "pop!")?;
    if arr.len() == 0 {
        return Err(it.err("ArgumentError: array must be non-empty"));
    }
    let n = arr.len() - 1;
    let v = arr.get(n);
    match &mut arr.data {
        ArrData::F64(d) => {
            d.pop();
        }
        ArrData::I64(d) => {
            d.pop();
        }
        ArrData::Bool(d) => {
            d.pop();
        }
        ArrData::Any(d) => {
            d.pop();
        }
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    }
    arr.dims = vec![n];
    Ok(v)
}

/// `popat!(a, i[, default])`: remove element `i` and return it (`default` when `i` is out of range).
fn b_popat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "popat!", a, 2, 3)?;
    let Value::Int(i) = a[1] else { return Err(no_method(it, "popat!", a)) };
    let default = a.get(2).cloned();
    let arr = arr_mut(it, &mut a[0], "popat!")?;
    if i < 1 || uz(i) > arr.len() {
        return match default {
            Some(d) => Ok(d),
            None => {
                let m = crate::index::bounds_err(arr, &[Value::Int(i)]);
                Err(it.err(m))
            }
        };
    }
    let k = uz(i) - 1;
    let v = arr.get(k);
    match &mut arr.data {
        ArrData::F64(d) => {
            d.remove(k);
        }
        ArrData::I64(d) => {
            d.remove(k);
        }
        ArrData::Bool(d) => {
            d.remove(k);
        }
        ArrData::Any(d) => {
            d.remove(k);
        }
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    }
    arr.dims = vec![arr.len()];
    Ok(v)
}

fn b_popfirst(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "popfirst!", a, 1, 1)?;
    let arr = arr_mut(it, &mut a[0], "popfirst!")?;
    if arr.len() == 0 {
        return Err(it.err("ArgumentError: array must be non-empty"));
    }
    let v = arr.get(0);
    match &mut arr.data {
        ArrData::F64(d) => {
            d.remove(0);
        }
        ArrData::I64(d) => {
            d.remove(0);
        }
        ArrData::Bool(d) => {
            d.remove(0);
        }
        ArrData::Any(d) => {
            d.remove(0);
        }
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    }
    arr.dims = vec![arr.len()];
    Ok(v)
}

fn b_pushfirst(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "pushfirst!", a, 2, 2)?;
    let v = a.pop().unwrap();
    let mut vals = values_of(it, &a[0])?;
    vals.insert(0, v);
    let n = vals.len();
    let et = if let Value::Arr(x) = &a[0] { x.eltype() } else { Type::Any };
    a[0] = Value::arr(typed_array(it, &et, vals, vec![n])?);
    Ok(a[0].clone())
}

fn b_insert(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "insert!", a, 3, 3)?;
    let v = a.pop().unwrap();
    let i = uz(to_i64(it, &a[1])?);
    let mut vals = values_of(it, &a[0])?;
    if i < 1 || i > vals.len() + 1 {
        return Err(it.err("BoundsError: insert! index out of range"));
    }
    vals.insert(i - 1, v);
    let n = vals.len();
    let et = if let Value::Arr(x) = &a[0] { x.eltype() } else { Type::Any };
    a[0] = Value::arr(typed_array(it, &et, vals, vec![n])?);
    a.truncate(1);
    Ok(a[0].clone())
}

fn b_deleteat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "deleteat!", a, 2, 2)?;
    let mut vals = values_of(it, &a[0])?;
    let mut idx: Vec<usize> = match &a[1] {
        Value::Int(i) => vec![uz(*i)],
        other => values_of(it, other)?.iter().map(|v| uz(v.as_i64().unwrap_or(0))).collect(),
    };
    idx.sort_unstable();
    idx.dedup();
    for i in idx.iter().rev() {
        if *i < 1 || *i > vals.len() {
            return Err(it.err("BoundsError: deleteat! index out of range"));
        }
        vals.remove(i - 1);
    }
    let n = vals.len();
    let et = if let Value::Arr(x) = &a[0] { x.eltype() } else { Type::Any };
    a[0] = Value::arr(typed_array(it, &et, vals, vec![n])?);
    a.truncate(1);
    Ok(a[0].clone())
}

fn b_empty(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "empty!", a, 1, 1)?;
    if let Value::Dict(d) = &mut a[0] {
        Rc::make_mut(d).clear();
        return Ok(a[0].clone());
    }
    let et = if let Value::Arr(x) = &a[0] { x.eltype() } else { Type::Any };
    a[0] = Value::arr(typed_array(it, &et, vec![], vec![0])?);
    Ok(a[0].clone())
}

fn b_resize(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "resize!", a, 2, 2)?;
    let n = uz(to_i64(it, &a[1])?.max(0));
    let arr = arr_mut(it, &mut a[0], "resize!")?;
    match &mut arr.data {
        ArrData::F64(d) => d.resize(n, 0.0),
        ArrData::I64(d) => d.resize(n, 0),
        ArrData::Bool(d) => d.resize(n, false),
        ArrData::Any(d) => {
            let fill = match d.t.as_deref() {
                None | Some(Type::Any) => Value::Nothing,
                Some(Type::Union(ts)) if ts.contains(&Type::Missing) => Value::Missing,
                Some(Type::Union(ts)) if ts.contains(&Type::Nothing) => Value::Nothing,
                _ => Value::Undef,
            };
            d.resize(n, fill)
        }
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    }
    arr.dims = vec![n];
    a.truncate(1);
    Ok(a[0].clone())
}

/// Julia-style pairwise summation (accurate; matches Julia closely).
pub fn pairwise_sum(x: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.0;
    }
    if x.len() <= 1024 {
        // 4 accumulators, like Julia's @simd reduction, from the identity -0.0 (so that a sum of
        // -0.0s is -0.0)
        let mut acc = [-0.0f64; 4];
        let chunks = x.chunks_exact(4);
        let rem = chunks.remainder();
        for c in chunks {
            acc[0] += c[0];
            acc[1] += c[1];
            acc[2] += c[2];
            acc[3] += c[3];
        }
        let mut s = (acc[0] + acc[1]) + (acc[2] + acc[3]);
        for v in rem {
            s += v;
        }
        return s;
    }
    let mid = x.len() / 2;
    pairwise_sum(&x[..mid]) + pairwise_sum(&x[mid..])
}

/// Apply optional `f` to every element.
fn mapped(it: &mut Interp, a: &mut Vec<Value>, name: &str) -> Result<(Vec<Value>, Option<Vec<usize>>), Ctrl> {
    nargs(it, name, a, 1, 2)?;
    if a.len() == 2 {
        let f = a[0].clone();
        let vals = values_of(it, &a[1])?;
        let mut out = Vec::with_capacity(vals.len());
        for v in vals {
            out.push(it.call1(&f, v)?);
        }
        return Ok((out, None));
    }
    Ok((values_of(it, &a[0])?, Some(dims_of(&a[0]))))
}

/// What a function does with the `dims` keyword (`by_dims`).
#[derive(Clone, Copy, PartialEq)]
enum Dims {
    /// one value per slice along the dimensions, which become 1
    Reduce,
    /// a slice as long as the one given
    Keep,
}

/// `name(..., A; dims)`: the function without `dims` on each slice of the last argument along the
/// dimension or dimensions given (`None`: no `dims`).
fn by_dims(it: &mut Interp, a: &[Value], kw: Kw, name: &str, kind: Dims) -> Option<R> {
    let d = kwarg(kw, "dims")?.clone();
    let rest: Vec<(Sym, Value)> = kw.iter().filter(|(k, _)| &**k != "dims").cloned().collect();
    Some(by_dims_of(it, a, &rest, name, kind, d))
}

fn by_dims_of(it: &mut Interp, a: &[Value], kw: Kw, name: &str, kind: Dims, d: Value) -> R {
    let over: Vec<usize> = match &d {
        c if is_colon(it, c) => return it.call_global_kw(name, &mut a.to_vec(), kw),
        Value::Tuple(t) => t.iter().map(|x| to_i64(it, x).map(|x| uz(x.max(0)))).collect::<Result<_, _>>()?,
        x => vec![uz(to_i64(it, x)?.max(0))],
    };
    if over.contains(&0) || (kind == Dims::Keep && over.len() != 1) {
        return Err(it.err(format!("ArgumentError: {name}: invalid dims")));
    }
    let Some((last, first)) = a.split_last() else { return Err(no_method(it, name, a)) };
    let Value::Arr(x) = collect(it, &mut vec![last.clone()], &[])? else { return Err(no_method(it, name, a)) };
    let along: Vec<bool> = (0..x.dims.len()).map(|k| over.contains(&(k + 1))).collect();
    let odims: Vec<usize> = x.dims.iter().zip(&along).map(|(&n, &r)| if r { 1 } else { n }).collect();
    let nout: usize = odims.iter().product();
    // the elements of each slice, in order
    let mut at: Vec<Vec<usize>> = vec![Vec::new(); nout];
    for i in 0..x.len() {
        let (mut r, mut o, mut stride) = (i, 0, 1);
        for ((&n, &red), &on) in x.dims.iter().zip(&along).zip(&odims) {
            if !red {
                o += (r % n) * stride;
            }
            r /= n;
            stride *= on;
        }
        at[o].push(i);
    }
    let et = x.eltype();
    let mut out = vec![Value::Nothing; if kind == Dims::Keep { x.len() } else { nout }];
    for (o, idx) in at.iter().enumerate() {
        let slice = typed_array(it, &et, idx.iter().map(|&i| x.get(i)).collect(), vec![idx.len()])?;
        let mut args = first.to_vec();
        args.push(Value::arr(slice));
        let y = it.call_global_kw(name, &mut args, kw)?;
        match kind {
            Dims::Reduce => out[o] = y,
            Dims::Keep => {
                for (v, &i) in values_of(it, &y)?.into_iter().zip(idx) {
                    out[i] = v;
                }
            }
        }
    }
    if kind == Dims::Keep {
        return Ok(Value::arr(typed_array(it, &et, out, x.dims.clone())?));
    }
    Ok(Value::arr(Array::from_values(out, odims)))
}

/// `dims` of more than one dimension, or `:`.
fn many_dims(it: &Interp, kw: Kw) -> bool {
    kwarg(kw, "dims").is_some_and(|d| matches!(d, Value::Tuple(_)) || is_colon(it, d))
}

/// `dims` where Tuar has no version of the function with it: an error, not the wrong result.
fn no_dims(it: &Interp, kw: Kw, name: &str) -> Result<(), Ctrl> {
    match kwarg(kw, "dims") {
        Some(_) => Err(it.err(format!("ArgumentError: {name}: the `dims` keyword is not supported; use `map({name}, eachcol(A))` or `eachrow`"))),
        None => Ok(()),
    }
}

fn dims_kw(it: &mut Interp, kw: Kw) -> Result<Option<usize>, Ctrl> {
    match kwarg(kw, "dims") {
        Some(d) => Ok(Some(uz(to_i64(it, d)?))),
        None => Ok(None),
    }
}

/// The array a `dims` reduction works on: `A`, or `f.(A)` for `sum(f, A; dims)`.
fn dims_input(it: &mut Interp, a: &[Value]) -> R {
    match a {
        [f @ (Value::Func(_) | Value::Closure(_)), x] => crate::broadcast::broadcast_kw(it, f, None, vec![x.clone()], &[]),
        _ => Ok(a[0].clone()),
    }
}

/// Reduce a matrix along `dims` with `f` applied to each column/row vector.
fn reduce_dims(it: &mut Interp, v: &Value, dim: usize, f: &dyn Fn(&mut Interp, Vec<f64>) -> Result<f64, Ctrl>) -> R {
    let Value::Arr(arr) = v else { return Err(it.err("dims keyword needs an array")) };
    if arr.dims.len() != 2 {
        if arr.dims.len() == 1 && dim == 1 {
            let x = f64s(it, v)?;
            let r = f(it, x)?;
            return Ok(arr_f64(vec![r], vec![1]));
        }
        return Err(it.err("dims keyword is only supported for vectors and matrices"));
    }
    let x = f64s(it, v)?;
    let (m, n) = (arr.dims[0], arr.dims[1]);
    match dim {
        1 => {
            let mut out = Vec::with_capacity(n);
            for j in 0..n {
                out.push(f(it, x[j * m..(j + 1) * m].to_vec())?);
            }
            Ok(arr_f64(out, vec![1, n]))
        }
        2 => {
            let mut out = Vec::with_capacity(m);
            for i in 0..m {
                out.push(f(it, (0..n).map(|j| x[i + j * m]).collect())?);
            }
            Ok(arr_f64(out, vec![m, 1]))
        }
        _ => Err(it.err("dims must be 1 or 2")),
    }
}

/// `sum(A; dims)` (from `init` 0) and `maximum`/`minimum` (no `init`) of a vector or matrix of Ints
/// or Bools: sums are Ints, extremes have the elements' type.
fn ints_dims(v: &Value, dim: usize, init: Option<i64>, op: fn(i64, i64) -> i64) -> Option<Value> {
    let Value::Arr(a) = v else { return None };
    let (m, n) = match a.dims[..] {
        [m] if dim == 1 => (m, 1),
        [m, n] if dim == 1 || dim == 2 => (m, n),
        _ => return None,
    };
    let at = |i: usize| match &a.data {
        ArrData::I64(d) => d[i],
        ArrData::Bool(d) => d[i] as i64,
        _ => 0,
    };
    if !matches!(a.data, ArrData::I64(_) | ArrData::Bool(_)) {
        return None;
    }
    let (len, reduced) = if dim == 1 { (n, m) } else { (m, n) };
    if init.is_none() && reduced == 0 {
        return None;
    }
    let mut out: Vec<i64> = (0..len).map(|k| init.unwrap_or_else(|| at(if dim == 1 { k * m } else { k }))).collect();
    for j in 0..n {
        for i in 0..m {
            let o = &mut out[if dim == 1 { j } else { i }];
            *o = op(*o, at(i + j * m));
        }
    }
    let dims = match (a.dims.len(), dim) {
        (1, _) => vec![1],
        (_, 1) => vec![1, n],
        _ => vec![m, 1],
    };
    let data = match (&a.data, init) {
        (ArrData::Bool(_), None) => ArrData::Bool(out.into_iter().map(|x| x != 0).collect()),
        _ => ArrData::I64(out),
    };
    Some(Value::arr(Array { dims, data }))
}

fn b_sum(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if many_dims(it, kw) {
        return by_dims(it, a, kw, "sum", Dims::Reduce).unwrap();
    }
    if let Some(d) = dims_kw(it, kw)? {
        let v = dims_input(it, a)?;
        if let Some(s) = ints_dims(&v, d, Some(0), i64::wrapping_add) {
            return Ok(s);
        }
        return reduce_dims(it, &v, d, &|_, x| Ok(pairwise_sum(&x)));
    }
    if a.len() == 1 && kwarg(kw, "init").is_none() {
        if let Value::Arr(x) = &a[0] {
            match &x.data {
                ArrData::F64(d) => return Ok(Value::Float(pairwise_sum(d))),
                ArrData::I64(d) => return Ok(Value::Int(d.iter().fold(0i64, |s, v| s.wrapping_add(*v)))),
                ArrData::Bool(d) => return Ok(Value::Int(d.iter().filter(|b| **b).count() as i64)),
                _ => {}
            }
        }
        if let Value::Range(r) = &a[0] {
            if let Range::Int { start, stop, .. } = **r {
                let n = r.count();
                if n == 0 {
                    return Ok(Value::Int(0));
                }
                // halve the even one of the two factors, so that a sum too large wraps as a loop's does
                let ends = start.wrapping_add(stop);
                return Ok(Value::Int(if n % 2 == 0 { ends.wrapping_mul(n / 2) } else { (ends / 2).wrapping_mul(n) }));
            }
        }
    }
    // `sum(abs2, x)` and `sum(abs, x)` of floats, without a call per element
    if let ([Value::Func(f), Value::Arr(x)], None) = (&a[..], kwarg(kw, "init")) {
        if let (ArrData::F64(d), false) = (&x.data, x.len() == 0) {
            if Some(*f) == it.builtin_id("abs2") {
                return Ok(Value::Float(pairwise_sum(&d.iter().map(|v| v * v).collect::<Vec<_>>())));
            }
            if Some(*f) == it.builtin_id("abs") {
                return Ok(Value::Float(pairwise_sum(&d.iter().map(|v| v.abs()).collect::<Vec<_>>())));
            }
        }
    }
    let (vals, _) = mapped(it, a, "sum")?;
    if vals.is_empty() {
        return match kwarg(kw, "init") {
            Some(v) => Ok(v.clone()),
            None => empty_sum(it, a),
        };
    }
    if vals.iter().all(|v| matches!(v, Value::Float(_))) {
        let xs: Vec<f64> = vals.iter().map(|v| v.as_f64().unwrap()).collect();
        let s = Value::Float(pairwise_sum(&xs));
        let Some(init) = kwarg(kw, "init") else { return Ok(s) };
        let fid = it.builtin_fid("+");
        return it.binop(BinOp::Add, fid, init.clone(), s);
    }
    let fid = it.builtin_fid("+");
    let mut acc = match kwarg(kw, "init") {
        Some(v) => v.clone(),
        None => Value::Int(0),
    };
    let mut first = kwarg(kw, "init").is_none();
    for v in vals {
        if first {
            acc = if let Value::Bool(b) = v { Value::Int(b as i64) } else { crate::ints::widen_small(v) };
            first = false;
            continue;
        }
        acc = it.binop(BinOp::Add, fid, acc, crate::ints::widen_small(v))?;
    }
    Ok(acc)
}

/// Functions whose sum over no elements is known (Julia's `mapreduce_empty`).
pub const EMPTY_SUM_FNS: &[&str] = &["identity", "abs", "abs2"];
pub const EMPTY_SUM: &str = "ArgumentError: reducing over an empty collection is not allowed; consider supplying `init` to the reducer";

/// `sum(x)` / `sum(f, x)` of an empty `x` (same rule as compiled code, tuar-jit build.rs and fuse.rs).
fn empty_sum(it: &Interp, a: &[Value]) -> R {
    if a.len() == 2 {
        let known = match &a[0] {
            Value::Func(f) => EMPTY_SUM_FNS.contains(&&*it.fns[*f as usize].name),
            _ => false,
        };
        if !known {
            return Err(it.err(EMPTY_SUM));
        }
    }
    let float = match a.last() {
        Some(Value::Arr(x)) => matches!(x.data, ArrData::F64(_)),
        Some(Value::Range(r)) => matches!(**r, Range::Float { .. }),
        _ => false,
    };
    Ok(if float { Value::Float(0.0) } else { Value::Int(0) })
}

fn b_prod(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = by_dims(it, a, kw, "prod", Dims::Reduce) {
        return r;
    }
    let (vals, _) = mapped(it, a, "prod")?;
    let fid = it.builtin_fid("*");
    let mut acc = Value::Int(1);
    for (i, v) in vals.into_iter().enumerate() {
        let v = crate::ints::widen_small(v);
        acc = if i == 0 && crate::ints::is_ext(&v) { v } else { it.binop(BinOp::Mul, fid, acc, v)? };
    }
    Ok(acc)
}

fn extreme(it: &mut Interp, a: &mut Vec<Value>, kw: Kw, name: &str, want_max: bool) -> R {
    if let Some(d) = dims_kw(it, kw)? {
        let f: &dyn Fn(&mut Interp, Vec<f64>) -> Result<f64, Ctrl> = if want_max {
            &|_, x| Ok(x.iter().cloned().fold(f64::NEG_INFINITY, f64::max))
        } else {
            &|_, x| Ok(x.iter().cloned().fold(f64::INFINITY, f64::min))
        };
        let v = dims_input(it, a)?;
        if let Some(r) = ints_dims(&v, d, None, if want_max { i64::max } else { i64::min }) {
            return Ok(r);
        }
        return reduce_dims(it, &v, d, f);
    }
    if let Some(v) = range_extreme(a, kw, want_max) {
        return Ok(v);
    }
    let (mut vals, _) = mapped(it, a, name)?;
    // `init` (Julia: the reduction starts from it, so it is also the result for an empty collection)
    if let Some(init) = kwarg(kw, "init") {
        vals.insert(0, init.clone());
    }
    if vals.is_empty() {
        return Err(it.err(format!("ArgumentError: reducing over an empty collection is not allowed; consider supplying `init` to the reducer")));
    }
    let mut best = vals[0].clone();
    for v in &vals {
        if let Some(x) = v.as_f64() {
            if x.is_nan() {
                return Ok(v.clone());
            }
        }
        let better = if want_max { isless(it, &best, v)? } else { isless(it, v, &best)? };
        if better {
            best = v.clone();
        }
    }
    Ok(best)
}

fn b_maximum(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if many_dims(it, kw) {
        return by_dims(it, a, kw, "maximum", Dims::Reduce).unwrap();
    }
    extreme(it, a, kw, "maximum", true)
}
fn b_minimum(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if many_dims(it, kw) {
        return by_dims(it, a, kw, "minimum", Dims::Reduce).unwrap();
    }
    extreme(it, a, kw, "minimum", false)
}

/// The largest or smallest element of a range: its last or its first.
fn range_extreme(a: &[Value], kw: Kw, want_max: bool) -> Option<Value> {
    let ([Value::Range(r)], true) = (a, kw.is_empty()) else { return None };
    let up = match **r {
        Range::Int { step, .. } => step > 0,
        Range::Float { step, .. } => step > 0.0,
    };
    (r.count() > 0).then(|| r.at(if up == want_max { r.count() - 1 } else { 0 }))
}

fn b_extrema(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let lo = extreme(it, &mut a.clone(), kw, "extrema", false)?;
    let hi = extreme(it, a, kw, "extrema", true)?;
    Ok(Value::tuple(vec![lo, hi]))
}

/// The dimensions of the array that is the last argument, if it has several.
fn many_dimensions(a: &[Value]) -> Vec<usize> {
    match a.last() {
        Some(Value::Arr(x)) if x.dims.len() != 1 => x.dims.to_vec(),
        _ => Vec::new(),
    }
}

/// Position `k` of an array: a `CartesianIndex` if it has several dimensions.
fn position(it: &mut Interp, dims: &[usize], k: i64) -> R {
    if dims.is_empty() {
        return Ok(Value::Int(k));
    }
    let mut r = k - 1;
    let ix = dims.iter().map(|d| {
        let i = r % *d as i64;
        r /= *d as i64;
        Value::Int(i + 1)
    });
    let t = Value::tuple(ix.collect());
    it.load_stdlib_name("_cartesian").map_err(|e| Ctrl::Err(Box::new(e)))?;
    it.call_global("_cartesian", &mut vec![t])
}

fn arg_extreme(it: &mut Interp, a: &mut Vec<Value>, name: &str, want_max: bool, with_value: bool) -> R {
    let dims = many_dimensions(a);
    let (vals, _) = mapped(it, a, name)?;
    if vals.is_empty() {
        return Err(it.err("ArgumentError: collection must be non-empty"));
    }
    let mut bi = 0;
    for (i, v) in vals.iter().enumerate().skip(1) {
        if let Some(x) = v.as_f64() {
            if x.is_nan() {
                bi = i;
                break;
            }
        }
        let better = if want_max { isless(it, &vals[bi], v)? } else { isless(it, v, &vals[bi])? };
        if better {
            bi = i;
        }
    }
    let idx = position(it, &dims, bi as i64 + 1)?;
    if with_value {
        return Ok(Value::tuple(vec![vals[bi].clone(), idx]));
    }
    Ok(idx)
}

fn b_argmax(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    no_dims(it, kw, "argmax")?;
    arg_extreme(it, a, "argmax", true, false)
}
fn b_argmin(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    no_dims(it, kw, "argmin")?;
    arg_extreme(it, a, "argmin", false, false)
}
fn b_findmax(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    no_dims(it, kw, "findmax")?;
    arg_extreme(it, a, "findmax", true, true)
}
fn b_findmin(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    no_dims(it, kw, "findmin")?;
    arg_extreme(it, a, "findmin", false, true)
}

fn b_cumsum(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    cumulate(it, a, kw, "cumsum", "+", BinOp::Add)
}

fn b_cumprod(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    cumulate(it, a, kw, "cumprod", "*", BinOp::Mul)
}

/// `cumsum`/`cumprod`: running `op` over the elements, or along dimension `dims`
/// (keeping the array's shape).
fn cumulate(it: &mut Interp, a: &mut Vec<Value>, kw: Kw, name: &str, f: &str, op: BinOp) -> R {
    nargs(it, name, a, 1, 1)?;
    let fid = it.builtin_fid(f);
    let dim = dims_kw(it, kw)?;
    let shape = dims_of(&a[0]);
    let vals = values_of(it, &a[0])?;
    let (stride, len, dims) = match dim {
        Some(d) if d >= 1 && !shape.is_empty() => {
            let stride: usize = shape.iter().take(d - 1).product();
            (stride, shape.get(d - 1).copied().unwrap_or(1), shape)
        }
        Some(d) => return Err(it.err(&format!("{name}: dims = {d} is not a dimension of the array"))),
        None => (1, vals.len(), vec![vals.len()]),
    };
    let mut out: Vec<Value> = Vec::with_capacity(vals.len());
    for (k, v) in vals.into_iter().enumerate() {
        let next = if len > 0 && (k / stride) % len != 0 {
            let prev = out[k - stride].clone();
            it.binop(op, fid, prev, v)?
        } else {
            v
        };
        out.push(next);
    }
    Ok(Value::arr(Array::from_values(out, dims)))
}

fn b_map(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() < 2 {
        return Err(no_method(it, "map", a));
    }
    let f = a[0].clone();
    let shape = dims_of(&a[1]);
    let cols: Vec<Vec<Value>> = a[1..].iter().map(|x| values_of(it, x)).collect::<Result<_, _>>()?;
    let n = cols.iter().map(|c| c.len()).min().unwrap_or(0);
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut args: Vec<Value> = cols.iter().map(|c| c[i].clone()).collect();
        out.push(it.call_value(&f, &mut args, &[])?);
    }
    if let Value::Tuple(_) = a[1] {
        return Ok(Value::tuple(out));
    }
    // `map(f, nt)` keeps the names, as in Julia
    if let Value::NamedTuple(nt) = &a[1] {
        if out.len() == nt.0.len() {
            return Ok(Value::NamedTuple(Rc::new((nt.0.clone(), out))));
        }
    }
    let dims = if shape.iter().product::<usize>() == n && !shape.is_empty() { shape } else { vec![n] };
    Ok(Value::arr(Array::from_values(out, dims)))
}

fn b_foreach(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() < 2 {
        return Err(no_method(it, "foreach", a));
    }
    let f = a[0].clone();
    let cols: Vec<Vec<Value>> = a[1..].iter().map(|x| values_of(it, x)).collect::<Result<_, _>>()?;
    let n = cols.iter().map(|c| c.len()).min().unwrap_or(0);
    for i in 0..n {
        let mut args: Vec<Value> = cols.iter().map(|c| c[i].clone()).collect();
        it.call_value(&f, &mut args, &[])?;
    }
    Ok(Value::Nothing)
}

fn b_filter(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "filter", a, 2, 2)?;
    let f = a[0].clone();
    if let Value::Dict(d) = &a[1] {
        return crate::dict::filter_dict(it, &f, &d.clone());
    }
    let vals = values_of(it, &a[1])?;
    let mut out = Vec::new();
    for v in vals {
        match it.call1(&f, v.clone())? {
            Value::Bool(true) => out.push(v),
            Value::Bool(false) => {}
            _ => return Err(it.err("TypeError: filter predicate must return a Bool")),
        }
    }
    let n = out.len();
    let et = if let Value::Arr(x) = &a[1] { x.eltype() } else { Type::Any };
    if let Value::Str(_) = a[1] {
        let s: String = out.iter().map(|c| if let Value::Char(c) = c { *c } else { '?' }).collect();
        return Ok(Value::str(&s));
    }
    if et != Type::Any {
        return Ok(Value::arr(typed_array(it, &et, out, vec![n])?));
    }
    Ok(Value::arr(Array::from_values(out, vec![n])))
}

fn b_filter_inplace(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "filter!", a, 2, 2)?;
    let mut args = vec![a[0].clone(), a[1].clone()];
    let r = b_filter(it, &mut args, kw)?;
    a[1] = r.clone();
    // in-out convention applies to the first argument; filter!(f, v) mutates its second.
    Ok(r)
}

fn b_reduce(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "reduce", a, 2, 2)?;
    let f = a[0].clone();
    if let (Some(d), Value::Arr(x)) = (dims_kw(it, kw)?, &a[1]) {
        let (m, n) = (x.dims[0], x.dims.get(1).copied().unwrap_or(1));
        let (outer, inner) = match d {
            1 => (n, m),
            2 => (m, n),
            _ => return Err(it.err("dims must be 1 or 2")),
        };
        let x = x.clone();
        let mut out = Vec::with_capacity(outer);
        for i in 0..outer {
            let mut acc = kwarg(kw, "init").cloned();
            for j in 0..inner {
                let v = x.get(if d == 1 { i * m + j } else { j * m + i });
                acc = Some(match acc {
                    None => v,
                    Some(s) => it.call2(&f, s, v)?,
                });
            }
            out.push(acc.ok_or_else(|| it.err(EMPTY_SUM))?);
        }
        let dims = if d == 1 { vec![1, outer] } else { vec![outer, 1] };
        return Ok(Value::arr(Array::from_values(out, dims)));
    }
    let vals = values_of(it, &a[1])?;
    // `reduce(hcat, xs)` and `reduce(vcat, xs)` join arrays in one go, as in Julia: pairwise, each
    // step would copy everything joined so far
    if let (Value::Func(fid), true) = (&f, kw.is_empty() && !vals.is_empty() && vals.iter().all(|v| matches!(v, Value::Arr(_)))) {
        match &*it.fns[*fid as usize].name {
            "hcat" => return hcat_values(it, vals),
            "vcat" => return vcat_values(it, vals),
            _ => {}
        }
    }
    let mut acc = kwarg(kw, "init").cloned();
    for v in vals {
        acc = Some(match acc {
            None => v,
            Some(s) => it.call2(&f, s, v)?,
        });
    }
    acc.ok_or_else(|| it.err("ArgumentError: reducing over an empty collection is not allowed; consider supplying `init` to the reducer"))
}

fn b_mapreduce(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = by_dims(it, a, kw, "mapreduce", Dims::Reduce) {
        return r;
    }
    nargs(it, "mapreduce", a, 3, 3)?;
    let (f, op) = (a[0].clone(), a[1].clone());
    let vals = values_of(it, &a[2])?;
    let mut acc = kwarg(kw, "init").cloned();
    for v in vals {
        let y = it.call1(&f, v)?;
        acc = Some(match acc {
            None => y,
            Some(s) => it.call2(&op, s, y)?,
        });
    }
    acc.ok_or_else(|| it.err("ArgumentError: reducing over an empty collection is not allowed"))
}

fn truthy_count(it: &mut Interp, a: &mut Vec<Value>, name: &str) -> Result<(usize, usize), Ctrl> {
    let (vals, _) = mapped(it, a, name)?;
    let mut t = 0;
    for v in &vals {
        match v {
            Value::Bool(true) => t += 1,
            Value::Bool(false) => {}
            _ => return Err(it.err(format!("TypeError: non-boolean used in {name}"))),
        }
    }
    Ok((t, vals.len()))
}

fn b_any(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = by_dims(it, a, kw, "any", Dims::Reduce) {
        return r;
    }
    let (t, _) = truthy_count(it, a, "any")?;
    Ok(Value::Bool(t > 0))
}
fn b_all(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = by_dims(it, a, kw, "all", Dims::Reduce) {
        return r;
    }
    let (t, n) = truthy_count(it, a, "all")?;
    Ok(Value::Bool(t == n))
}
fn b_count(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = by_dims(it, a, kw, "count", Dims::Reduce) {
        return r;
    }
    // of a character or a piece of text in a string
    if let [Value::Char(_) | Value::Str(_), Value::Str(s)] = a.as_slice() {
        let n = match &a[0] {
            Value::Char(c) => s.chars().filter(|x| x == c).count(),
            Value::Str(p) if !p.is_empty() => s.matches(&**p).count(),
            _ => s.chars().count() + 1,
        };
        return Ok(Value::Int(n as i64));
    }
    if let Some(r) = crate::regex::string_fn(it, "count", a, kw) {
        return r;
    }
    let (t, _) = truthy_count(it, a, "count")?;
    Ok(Value::Int(t as i64))
}

/// Which elements of the collection match (`findfirst(pred, coll)`, `findfirst(coll)` for Bools,
/// `findfirst(c::Char, s::String)`), with each element's index: a string's indices are byte
/// indices, as in Julia (`findfirst('l', "héllo") == 4`).
fn find_pred(it: &mut Interp, a: &mut Vec<Value>, name: &str) -> Result<(Vec<bool>, Vec<i64>), Ctrl> {
    nargs(it, name, a, 1, 2)?;
    let (f, coll) = if a.len() == 2 { (Some(a[0].clone()), a[1].clone()) } else { (None, a[0].clone()) };
    let vals = values_of(it, &coll)?;
    let idx: Vec<i64> = match &coll {
        Value::Str(s) => s.char_indices().map(|(i, _)| i as i64 + 1).collect(),
        _ => (1..=vals.len() as i64).collect(),
    };
    let mut out = Vec::with_capacity(vals.len());
    for v in vals {
        let r = match &f {
            Some(Value::Char(c)) if matches!(coll, Value::Str(_)) => Value::Bool(matches!(v, Value::Char(d) if d == *c)),
            Some(f) => it.call1(f, v)?,
            None => v,
        };
        out.push(matches!(r, Value::Bool(true)));
    }
    Ok((out, idx))
}

/// `findfirst(pattern::String, s::String)` / `findlast`: the byte range of the match (its last
/// index is that of the match's last character), or `nothing`.
fn find_substring(a: &[Value], last: bool) -> Option<Value> {
    let [Value::Str(p), Value::Str(s)] = a else { return None };
    let at = if last { s.rfind(&**p) } else { s.find(&**p) };
    Some(match at {
        None => Value::Nothing,
        Some(i) => {
            let tail = p.char_indices().last().map_or(-1, |(j, _)| j as i64);
            Value::Range(Rc::new(Range::int(i as i64 + 1, 1, i as i64 + 1 + tail)))
        }
    })
}

fn b_findfirst(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "findfirst", a, kw) {
        return r;
    }
    if let Some(r) = find_substring(a, false) {
        return Ok(r);
    }
    let dims = many_dimensions(a);
    let (m, idx) = find_pred(it, a, "findfirst")?;
    m.iter().position(|b| *b).map_or(Ok(Value::Nothing), |i| position(it, &dims, idx[i]))
}
fn b_findlast(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if let Some(r) = find_substring(a, true) {
        return Ok(r);
    }
    let dims = many_dimensions(a);
    let (m, idx) = find_pred(it, a, "findlast")?;
    m.iter().rposition(|b| *b).map_or(Ok(Value::Nothing), |i| position(it, &dims, idx[i]))
}
fn b_findall(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "findall", a, kw) {
        return r;
    }
    let dims = many_dimensions(a);
    let (m, idx) = find_pred(it, a, "findall")?;
    if !dims.is_empty() {
        let at: Vec<Value> = m.iter().zip(&idx).filter(|(b, _)| **b).map(|(_, i)| position(it, &dims, *i)).collect::<Result<_, _>>()?;
        let n = at.len();
        return Ok(Value::arr(Array::from_values(at, vec![n])));
    }
    Ok(Value::arr(Array::vec_i64(m.iter().zip(&idx).filter(|(b, _)| **b).map(|(_, i)| *i).collect())))
}

fn b_in(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "in", a, 2, 2)?;
    let x = a[0].clone();
    if let Value::Range(r) = &a[1] {
        if let (Range::Int { start, step, stop }, Value::Int(v)) = (&**r, &x) {
            let inr = if *step > 0 { v >= start && v <= stop } else { v <= start && v >= stop };
            return Ok(Value::Bool(inr && (v - start) % step == 0));
        }
    }
    if let (Value::Str(s), Value::Char(c)) = (&a[1], &x) {
        return Ok(Value::Bool(s.contains(*c)));
    }
    if let Value::Dict(d) = &a[1] {
        return Ok(Value::Bool(match &x {
            _ if d.set => d.find(&x).is_some(),
            Value::Pair(p) => match d.get(&p.0).cloned() {
                Some(v) => values_equal(it, &v, &p.1)?,
                None => false,
            },
            _ => {
                return Err(it.err("AbstractDict collections only contain Pairs;\nEither look for e.g. A=>B instead, or use the `keys` or `values`\nfunction if you are looking for a key or value respectively."));
            }
        }));
    }
    let vals = values_of(it, &a[1])?;
    let mut unknown = false;
    for v in vals {
        match equal_missing(it, &x, &v)? {
            Value::Bool(true) => return Ok(Value::Bool(true)),
            Value::Missing => unknown = true,
            _ => {}
        }
    }
    Ok(if unknown { Value::Missing } else { Value::Bool(false) })
}

fn b_isempty(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "isempty", a, 1, 1)?;
    match b_length(it, a, &[])? {
        Value::Int(n) => Ok(Value::Bool(n == 0)),
        _ => Ok(Value::Bool(false)),
    }
}

fn b_step(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "step", a, 1, 1)?;
    match &a[0] {
        Value::Range(r) => Ok(match **r {
            Range::Int { step, .. } => Value::Int(step),
            Range::Float { step, .. } => Value::Float(step),
        }),
        x => {
            let t = it.types.type_name(&type_of_simple(x));
            Err(it.err(format!("MethodError: no method matching step(::{t})")))
        }
    }
}

fn b_first(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "first", a, 1, 2)?;
    if let Value::Range(r) = &a[0] {
        if a.len() == 2 {
            let n = to_i64(it, &a[1])?.clamp(0, r.count());
            return Ok(Value::arr(Array::from_values((0..n).map(|i| r.at(i)).collect(), vec![uz(n)])));
        }
        if r.count() > 0 {
            return Ok(r.at(0));
        }
    }
    let vals = values_of(it, &a[0])?;
    if a.len() == 2 {
        let n = uz(to_i64(it, &a[1])?.max(0)).min(vals.len());
        return part_of(it, &a[0].clone(), vals[..n].to_vec());
    }
    vals.first().cloned().ok_or_else(|| it.err("BoundsError: attempt to access empty collection"))
}

/// Some of the elements of `x`, as `first(x, n)` returns them: a string or a vector.
fn part_of(it: &mut Interp, x: &Value, vals: Vec<Value>) -> R {
    let n = vals.len();
    match x {
        Value::Str(_) => Ok(Value::str(&vals.iter().map(|c| if let Value::Char(c) = c { *c } else { '?' }).collect::<String>())),
        Value::Arr(a) => {
            let et = a.eltype();
            Ok(Value::arr(typed_array(it, &et, vals, vec![n])?))
        }
        _ => Ok(Value::arr(Array::from_values(vals, vec![n]))),
    }
}

fn b_last(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "last", a, 1, 2)?;
    if let Value::Range(r) = &a[0] {
        if a.len() == 2 {
            let n = to_i64(it, &a[1])?.clamp(0, r.count());
            return Ok(Value::arr(Array::from_values((r.count() - n..r.count()).map(|i| r.at(i)).collect(), vec![uz(n)])));
        }
        if r.count() > 0 {
            return Ok(r.at(r.count() - 1));
        }
    }
    let vals = values_of(it, &a[0])?;
    if a.len() == 2 {
        let n = uz(to_i64(it, &a[1])?.max(0)).min(vals.len());
        return part_of(it, &a[0].clone(), vals[vals.len() - n..].to_vec());
    }
    vals.last().cloned().ok_or_else(|| it.err("BoundsError: attempt to access empty collection"))
}

fn b_unique(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    no_dims(it, kw, "unique")?;
    nargs(it, "unique", a, 1, 1)?;
    let out = crate::dict::unique_values(values_of(it, &a[0])?);
    let n = out.len();
    match &a[0] {
        Value::Arr(x) => {
            let et = x.eltype();
            Ok(Value::arr(typed_array(it, &et, out, vec![n])?))
        }
        _ => Ok(Value::arr(Array::from_values(out, vec![n]))),
    }
}

/// `(a, b..., rest...) = x`: what is left after `n` elements, a tuple or a vector.
fn b_rest(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let n = uz(to_i64(it, &a[1])?);
    let vals = values_of(it, &a[0])?;
    let rest = vals.get(n..).unwrap_or(&[]).to_vec();
    match &a[0] {
        Value::Tuple(_) => Ok(Value::tuple(rest)),
        v => part_of(it, &v.clone(), rest),
    }
}

/// `filter!(f, v)` with the collection first (in-out; see `lower_call`).
fn b_filter_first(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "filter!", a, 2, 2)?;
    let mut args = vec![a[1].clone(), a[0].clone()];
    let r = b_filter(it, &mut args, kw)?;
    a[0] = r.clone();
    Ok(r)
}

/// `map!(f, dest, xs...)` with the destination first (in-out).
fn b_map_first(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if a.len() < 3 {
        return Err(no_method(it, "map!", a));
    }
    let mut args = vec![a[1].clone()];
    args.extend(a[2..].iter().cloned());
    let r = b_map(it, &mut args, kw)?;
    let vals = values_of(it, &r)?;
    let mut dest = std::mem::replace(&mut a[0], Value::Nothing);
    for (i, v) in vals.into_iter().enumerate() {
        if let Err(m) = crate::index::setindex(&mut dest, &[Value::Int(i as i64 + 1)], v, false) {
            a[0] = dest;
            return Err(it.err(m));
        }
    }
    a[0] = dest;
    Ok(a[0].clone())
}

/// `map!(f, dest, xs...)` called as a value: the result only.
fn b_map_inplace(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if a.len() < 3 {
        return Err(no_method(it, "map!", a));
    }
    a.swap(0, 1);
    b_map_first(it, a, kw)
}

fn b_tuple(_: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::tuple(std::mem::take(a)))
}

fn b_convert(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "convert", a, 2, 2)?;
    let v = a.pop().unwrap();
    match &a[0] {
        Value::Type(t) => convert_to(it, &t.clone(), v),
        _ => Err(no_method(it, "convert", a)),
    }
}

fn b_coalesce(_: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    Ok(a.iter().find(|v| !matches!(v, Value::Missing)).cloned().unwrap_or(Value::Missing))
}

/// `skipmissing(x)`: the elements that are not missing (a vector, not a lazy iterator).
fn b_skipmissing(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "skipmissing", a, 1, 1)?;
    let et = match &a[0] {
        Value::Arr(x) => match x.eltype() {
            Type::Union(ts) => {
                let mut r: Vec<Type> = ts.into_iter().filter(|t| *t != Type::Missing).collect();
                if r.len() == 1 { Some(r.pop().unwrap()) } else { None }
            }
            Type::Any => None,
            t => Some(t),
        },
        _ => None,
    };
    let vals: Vec<Value> = values_of(it, &a[0])?.into_iter().filter(|v| !matches!(v, Value::Missing)).collect();
    let n = vals.len();
    Ok(Value::arr(match et {
        Some(t) => typed_array(it, &t, vals, vec![n])?,
        None => Array::from_values(vals, vec![n]),
    }))
}

/// `P{A, B}(args...)`: a constructor defined for `P{...}`, else the fields converted to the
/// parameters' types.
fn construct_param(it: &mut Interp, id: u32, ps: &[Option<Type>], args: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(Value::Func(f)) = it.global_value(&format!("#curly#{id}")) {
        let f = *f;
        let mut full: Vec<Value> = ps.iter().map(|p| Value::Type(Rc::new(p.clone().unwrap_or(Type::Any)))).collect();
        full.extend(args.iter().cloned());
        if it.dispatch(f, &full) != crate::interp::NO_METHOD {
            return it.call_fid(f, &mut full, kw, None);
        }
    }
    if !kw.is_empty() {
        // `P{Float64}(x = 3)`: `P`'s keyword constructor, its fields then converted
        let ctor = it.types.structs[id as usize].ctor;
        let fields = match it.call_fid(ctor, args, kw, None)? {
            Value::Struct(s) if s.def == id => s.fields.clone(),
            Value::MStruct(s) if s.borrow().def == id => s.borrow().fields.clone(),
            v => return Ok(v),
        };
        return new_param(it, id, ps, fields);
    }
    new_param(it, id, ps, std::mem::take(args))
}

fn new_param(it: &mut Interp, id: u32, ps: &[Option<Type>], mut args: Vec<Value>) -> R {
    for (k, i, how) in struct_conversions(id).iter() {
        let Some(Some(t)) = ps.get(*k) else { continue };
        if *i >= args.len() {
            continue;
        }
        let v = std::mem::replace(&mut args[*i], Value::Nothing);
        let t = match how {
            ParamOf::Type => t.clone(),
            ParamOf::Elt if matches!(v, Value::Arr(_) | Value::Range(_)) => Type::Array(Some(Box::new(t.clone())), None),
            _ => Type::Any,
        };
        args[*i] = convert_to(it, &t, v)?;
    }
    // one value per field makes the object, whatever methods `P(...)` has (`P(x) = P{T}(x)`)
    let d = &it.types.structs[id as usize];
    let f = if args.len() == d.fields.len() { d.newf } else { d.ctor };
    it.call_fid(f, &mut args, &[], None)
}

/// `new{T}(args...)` in an inner constructor: `#param_new(struct, (T,), args...)`.
fn b_param_new(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let id = to_i64(it, &a[0])? as u32;
    let ps: Vec<Option<Type>> = values_of(it, &a[1])?.into_iter().map(|t| if let Value::Type(t) = t { Some((*t).clone()) } else { None }).collect();
    let args = a.split_off(2);
    new_param(it, id, &ps, args)
}

/// Parameter `i` of a parametric struct's type (`f(p::P{T}) where T`).
fn b_typeparam(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let i = uz(to_i64(it, &a[1])?);
    // `f(::Val{N}) where N`: the value itself
    if let Value::Val(p) = &a[0] {
        return Ok(p.value());
    }
    // `f(x::SVector{N, T}) where {N, T}`, `SMatrix{M, N, T, L}`
    if let Value::SArr(x) = &a[0] {
        let nd = x.dims.len();
        return Ok(match i {
            i if i < nd => Value::Int(x.dims[i] as i64),
            i if i == nd => Value::Type(Rc::new(x.eltype())),
            _ => Value::Int(x.len() as i64),
        });
    }
    Ok(Value::Type(Rc::new(match type_of_simple(&a[0]) {
        Type::StructP(_, ps) => ps.get(i).cloned().flatten().unwrap_or(Type::Any),
        _ => Type::Any,
    })))
}

fn b_supertype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "supertype", a, 1, 1)?;
    let Value::Type(t) = &a[0] else { return Err(no_method(it, "supertype", a)) };
    let sup = match &**t {
        Type::Struct(i) | Type::StructP(i, _) => it.types.structs[*i as usize].supertype.map_or(Type::Any, Type::Abstract),
        Type::Abstract(i) => it.types.abstracts[*i as usize].supertype.map_or(Type::Any, Type::Abstract),
        Type::Int64 | Type::Bool => Type::Integer,
        Type::Float64 => Type::AbstractFloat,
        Type::Integer | Type::AbstractFloat => Type::Real,
        Type::Real => Type::Number,
        Type::String => Type::AbstractString,
        _ => Type::Any,
    };
    Ok(Value::Type(Rc::new(sup)))
}

/// `typejoin(A, B)`, `promote_type(A, B)`
/// `nonmissingtype(T)`: `T` without `Missing`.
fn b_nonmissingtype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "nonmissingtype", a, 1, 1)?;
    let t = match &a[0] {
        Value::Type(t) => match &**t {
            Type::Missing => Type::Union(vec![]),
            Type::Union(ts) => it.types.union(ts.iter().filter(|t| **t != Type::Missing).cloned().collect()),
            t => t.clone(),
        },
        _ => return Err(no_method(it, "nonmissingtype", a)),
    };
    Ok(Value::Type(Rc::new(t)))
}

fn b_typejoin(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.as_slice() {
        [Value::Type(x), Value::Type(y)] => Ok(Value::Type(Rc::new(typejoin(x, y)))),
        _ => Err(no_method(it, "typejoin", a)),
    }
}
fn b_promote_type(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.as_slice() {
        [] => Err(no_method(it, "promote_type", a)),
        ts => {
            let mut out: Option<Rc<Type>> = None;
            for t in ts {
                let Value::Type(t) = t else { return Err(no_method(it, "promote_type", a)) };
                out = Some(match out {
                    None => t.clone(),
                    Some(o) => Rc::new(crate::dict::promote_type(&o, t)),
                });
            }
            Ok(Value::Type(out.unwrap()))
        }
    }
}

/// `nameof(f)`, `nameof(T)`, `nameof(m)`
fn b_nameof(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "nameof", a, 1, 1)?;
    let s = match &a[0] {
        Value::Func(f) => it.fns[*f as usize].name.to_string(),
        Value::Type(t) => it.types.type_name(t).split('{').next().unwrap_or("").to_string(),
        Value::Sym(m) => m.rsplit('.').next().unwrap_or(m).to_string(),
        Value::Closure(c) => c.lambda.name.to_string(),
        _ => return Err(no_method(it, "nameof", a)),
    };
    Ok(Value::Sym(Rc::from(s.as_str())))
}

/// `hasmethod(f, (T, ...))`, `applicable(f, x...)`
fn b_hasmethod(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "hasmethod", a, 2, 2)?;
    let Value::Func(f) = a[0] else { return Ok(Value::Bool(matches!(a[0], Value::Closure(_) | Value::Type(_)))) };
    let tys: Vec<Type> = match &a[1] {
        Value::Type(t) => match &**t {
            Type::Tuple(Some(ts)) => ts.clone(),
            _ => vec![],
        },
        v => values_of(it, &v.clone())?.into_iter().filter_map(|t| if let Value::Type(t) = t { Some((*t).clone()) } else { None }).collect(),
    };
    Ok(Value::Bool(it.dispatch_types(f, &tys).is_some() || it.fns[f as usize].builtin.is_some()))
}
fn b_applicable(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if let Some(Value::Closure(c)) = a.first() {
        return Ok(Value::Bool(c.lambda.takes(a.len() - 1)));
    }
    let Some(Value::Func(f)) = a.first().cloned() else { return Ok(Value::Bool(!a.is_empty())) };
    Ok(Value::Bool(it.fns[f as usize].builtin.is_some() || it.dispatch(f, &a[1..]) != crate::interp::NO_METHOD))
}
fn b_invokelatest(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if a.is_empty() {
        return Err(no_method(it, "invokelatest", a));
    }
    let f = a.remove(0);
    it.call_value(&f, a, kw)
}

fn b_broadcast(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if a.len() < 2 {
        return Err(no_method(it, "broadcast", a));
    }
    let f = a.remove(0);
    crate::broadcast::broadcast_kw(it, &f, None, std::mem::take(a), kw)
}

/// `iterate(x[, state])` of the built-in collections (the state is the next position).
fn b_iterate(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "iterate", a, 1, 2)?;
    let i = match a.get(1) {
        Some(s) => to_i64(it, s)?,
        None => 1,
    };
    let v = match &a[0] {
        Value::Arr(x) if i >= 1 && uz(i) <= x.len() => Some(x.get(uz(i) - 1)),
        Value::Arr(_) => None,
        Value::Struct(_) | Value::MStruct(_) => return Err(no_method(it, "iterate", a)),
        x => values_of(it, &x.clone())?.get(uz(i - 1)).cloned(),
    };
    Ok(match v {
        Some(v) => Value::tuple(vec![v, Value::Int(i + 1)]),
        None => Value::Nothing,
    })
}

/// `Vector{T}` where `T` is a variable: `#apply_type("Vector", T)`.
fn b_apply_type(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let name = match &a[0] {
        Value::Str(s) => s.to_string(),
        // a struct resolved where the code is (`S{T}` in a module)
        Value::Type(t) if matches!(**t, Type::Struct(_)) => {
            let Type::Struct(id) = **t else { unreachable!() };
            let mut ps = Vec::new();
            for x in &a[1..] {
                match x {
                    Value::Type(t) => ps.push(Some((**t).clone())),
                    other => {
                        let t = it.type_name_of(other);
                        return Err(it.err(format!("TypeError: in Type, in parameter, expected Type, got a value of type {t}")));
                    }
                }
            }
            return Ok(Value::Type(Rc::new(if struct_params(id).is_some() { Type::StructP(id, ps) } else { Type::Struct(id) })));
        }
        _ => return Err(no_method(it, "#apply_type", a)),
    };
    if name == "Val" && a.len() == 2 {
        return match ValP::of(&a[1]) {
            Some(p) => Ok(Value::Type(Rc::new(Type::Val(Some(p))))),
            None => {
                let t = it.type_name_of(&a[1]);
                Err(it.err(format!("TypeError: in Type, in parameter, expected Type, got a value of type {t}")))
            }
        };
    }
    let mut ps: Vec<Option<Type>> = Vec::new();
    let mut dims = None;
    for x in &a[1..] {
        match x {
            Value::Type(t) => ps.push(Some((**t).clone())),
            Value::Int(n) => dims = Some(*n as u8),
            other => {
                let t = it.type_name_of(other);
                return Err(it.err(format!("TypeError: in Type, in parameter, expected Type, got a value of type {t}")));
            }
        }
    }
    let first = || ps.first().cloned().flatten().map(Box::new);
    let t = match name.as_str() {
        "Vector" | "AbstractVector" => Type::Array(first(), Some(1)),
        "Matrix" | "AbstractMatrix" => Type::Array(first(), Some(2)),
        "Array" | "AbstractArray" => Type::Array(first(), dims),
        "Tuple" => Type::Tuple(Some(ps.into_iter().flatten().collect())),
        "Union" => it.types.union(ps.into_iter().flatten().collect()),
        "Pair" => Type::Param(Gen::Pair, ps),
        "Dict" | "AbstractDict" => Type::Param(Gen::Dict, ps),
        "Set" | "AbstractSet" => Type::Param(Gen::Set, ps),
        "Ref" => Type::Param(Gen::Ref, ps),
        "Ptr" => Type::Param(Gen::Ptr, ps),
        "Type" => Type::DataType,
        _ => match it.resolve_type(&tuar_syntax::Expr::sym(&name), &[], it.line)? {
            Type::Struct(id) if struct_params(id).is_some() => Type::StructP(id, ps),
            t => t,
        },
    };
    Ok(Value::Type(Rc::new(t)))
}

/// `getindex(x, i...)` as a function (`getindex.(xs, 2)`); a program's own types have methods.
fn b_getindex(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    match a.first() {
        Some(Value::Struct(_) | Value::MStruct(_)) | None => Err(no_method(it, "getindex", a)),
        _ => b_getindex_splat(it, a, kw),
    }
}

/// `x[I...]`: indexing with splatted indices.
fn b_getindex_splat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.is_empty() {
        return Err(no_method(it, "getindex", a));
    }
    let idx = a.split_off(1);
    let x = a.pop().unwrap();
    it.getindex_value(&x, idx)
}

/// `(; kw...)`: a named tuple of the keyword arguments.
fn b_kwtuple(_: &mut Interp, _: &mut Vec<Value>, kw: Kw) -> R {
    // a name given again (`(; nt..., a = 1)`) replaces the value in its first place, as `merge`
    let (mut names, mut vals): (Vec<Sym>, Vec<Value>) = (Vec::new(), Vec::new());
    for (n, v) in kw.iter() {
        match names.iter().position(|x| x == n) {
            Some(i) => vals[i] = v.clone(),
            None => {
                names.push(n.clone());
                vals.push(v.clone());
            }
        }
    }
    Ok(Value::NamedTuple(Rc::new((names, vals))))
}

/// A type expression in a function body that could not be resolved when the function was defined.
fn b_type_expr(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let k = uz(to_i64(it, &a[0])?);
    let e = it.quotes[k].clone();
    let line = it.line;
    Ok(Value::Type(Rc::new(it.resolve_type(&e, &[], line)?)))
}

/// `x::T` where `T` is a variable.
fn b_typeassert(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "typeassert", a, 2, 2)?;
    let Value::Type(t) = &a[1] else { return Err(it.err("TypeError: typeassert: expected a type")) };
    let t = t.clone();
    if it.types.isa(&a[0], &t) {
        return Ok(a[0].clone());
    }
    let (want, got) = (it.types.type_name(&t), it.type_name_of(&a[0]));
    Err(it.err(format!("TypeError: in typeassert, expected {want}, got a value of type {got}")))
}

/// Builtins that are `missing` when an argument is.
pub const LIFT_MISSING: &[&str] = &[
    "abs", "abs2", "sign", "floor", "ceil", "round", "trunc", "min", "max", "clamp", "mod", "fld", "cld", "isnan", "isinf", "isfinite", "iseven", "isodd", "zero", "one", "hypot",
    "float", "real", "^", "log", "muladd", "fma", "atan",
];
/// Reductions that are `missing` when an element is.
pub const REDUCE_MISSING: &[&str] = &["mean", "std", "var", "median", "quantile", "maximum", "minimum", "extrema", "prod", "cor", "cov", "sum"];

/// `_levelcodes(v, levels)`: for each element of `v`, its 1-based position in `levels` (0 when
/// absent), for coding categorical columns (one pass with a hash map when the levels are strings).
fn b_levelcodes(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_levelcodes", a, 2, 2)?;
    let vals = values_of(it, &a[0])?;
    let lv = values_of(it, &a[1])?;
    let all_str = lv.iter().all(|v| matches!(v, Value::Str(_)));
    let mut map: std::collections::HashMap<&str, i64> = std::collections::HashMap::new();
    if all_str {
        for (j, v) in lv.iter().enumerate() {
            if let Value::Str(s) = v {
                map.entry(&**s).or_insert(j as i64 + 1);
            }
        }
    }
    let mut out = Vec::with_capacity(vals.len());
    for v in &vals {
        let code = match v {
            Value::Str(s) if all_str => *map.get(&**s).unwrap_or(&0),
            _ => {
                let mut c = 0;
                for (j, l) in lv.iter().enumerate() {
                    if values_equal(it, l, v)? {
                        c = j as i64 + 1;
                        break;
                    }
                }
                c
            }
        };
        out.push(code);
    }
    Ok(Value::arr(Array { dims: vec![out.len()], data: ArrData::I64(out) }))
}

fn b_reverse(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = by_dims(it, a, kw, "reverse", Dims::Keep) {
        return r;
    }
    nargs(it, "reverse", a, 1, 1)?;
    if let Value::Str(s) = &a[0] {
        return Ok(Value::str(&s.chars().rev().collect::<String>()));
    }
    if let Value::Range(r) = &a[0] {
        if let Range::Int { start, step, stop } = **r {
            return Ok(Value::Range(Rc::new(Range::int(stop, -step, start))));
        }
    }
    let mut vals = values_of(it, &a[0])?;
    vals.reverse();
    let n = vals.len();
    let et = if let Value::Arr(x) = &a[0] { x.eltype() } else { Type::Any };
    if let Value::Tuple(_) = a[0] {
        return Ok(Value::tuple(vals));
    }
    if et != Type::Any {
        return Ok(Value::arr(typed_array(it, &et, vals, vec![n])?));
    }
    Ok(Value::arr(Array::from_values(vals, vec![n])))
}

fn b_reverse_inplace(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let r = b_reverse(it, &mut vec![a[0].clone()], kw)?;
    a[0] = r.clone();
    Ok(r)
}

fn sort_values(it: &mut Interp, mut vals: Vec<Value>, kw: Kw) -> Result<Vec<Value>, Ctrl> {
    let by = kwarg(kw, "by").cloned();
    let lt = kwarg(kw, "lt").cloned();
    let rev = matches!(kwarg(kw, "rev"), Some(Value::Bool(true)));
    // fast path: plain numbers
    if by.is_none() && lt.is_none() && vals.iter().all(|v| matches!(v, Value::Float(_) | Value::Int(_))) {
        if vals.iter().all(|v| matches!(v, Value::Int(_))) {
            vals.sort_by_key(|v| v.as_i64().unwrap());
        } else {
            vals.sort_by(|x, y| isless_f64(&x.as_f64().unwrap(), &y.as_f64().unwrap()));
        }
        if rev {
            vals.reverse();
        }
        return Ok(vals);
    }
    let keys: Vec<Value> = match &by {
        Some(f) => vals.iter().map(|v| it.call1(f, v.clone())).collect::<Result<_, _>>()?,
        None => vals.clone(),
    };
    let mut idx: Vec<usize> = (0..vals.len()).collect();
    // merge sort with fallible comparator (stable, like Julia's default for non-numbers)
    let mut err = None;
    let mut less = |i: usize, j: usize, it: &mut Interp| -> bool {
        if err.is_some() {
            return false;
        }
        let r = match &lt {
            Some(f) => it.call2(f, keys[i].clone(), keys[j].clone()).map(|v| matches!(v, Value::Bool(true))),
            None => isless(it, &keys[i], &keys[j]),
        };
        match r {
            Ok(b) => b,
            Err(e) => {
                err = Some(e);
                false
            }
        }
    };
    let mut buf = idx.clone();
    merge_sort(&mut idx, &mut buf, &mut |i, j| less(i, j, it));
    if let Some(e) = err {
        return Err(e);
    }
    let mut out: Vec<Value> = idx.into_iter().map(|i| vals[i].clone()).collect();
    if rev {
        out.reverse();
    }
    Ok(out)
}

fn merge_sort(v: &mut [usize], buf: &mut [usize], less: &mut dyn FnMut(usize, usize) -> bool) {
    let n = v.len();
    if n <= 1 {
        return;
    }
    let mid = n / 2;
    {
        let (l, r) = v.split_at_mut(mid);
        let (bl, br) = buf.split_at_mut(mid);
        merge_sort(l, bl, less);
        merge_sort(r, br, less);
    }
    let (mut i, mut j, mut k) = (0, mid, 0);
    while i < mid && j < n {
        if less(v[j], v[i]) {
            buf[k] = v[j];
            j += 1;
        } else {
            buf[k] = v[i];
            i += 1;
        }
        k += 1;
    }
    while i < mid {
        buf[k] = v[i];
        i += 1;
        k += 1;
    }
    while j < n {
        buf[k] = v[j];
        j += 1;
        k += 1;
    }
    v.copy_from_slice(&buf[..n]);
}

/// Julia's `isless` on Float64: -0.0 before 0.0, NaN last. A total order on non-NaN values, so
/// an unstable sort gives the same result as a stable one.
pub fn isless_f64(x: &f64, y: &f64) -> std::cmp::Ordering {
    use std::cmp::Ordering::*;
    match (x.is_nan(), y.is_nan()) {
        (true, true) => Equal,
        (true, false) => Greater,
        (false, true) => Less,
        _ => x.partial_cmp(y).unwrap().then_with(|| y.is_sign_negative().cmp(&x.is_sign_negative())),
    }
}

/// Sort Float64 values in Julia's `isless` order, via integer keys that preserve it (much faster
/// than a comparison closure). NaNs come out last, as the canonical NaN.
pub fn sort_f64(v: &mut [f64]) {
    const S: u64 = 1 << 63;
    let mut keys: Vec<u64> = v
        .iter()
        .map(|x| {
            let b = x.to_bits();
            if x.is_nan() {
                u64::MAX
            } else if b & S != 0 {
                !b
            } else {
                b | S
            }
        })
        .collect();
    keys.sort_unstable();
    for (x, k) in v.iter_mut().zip(keys) {
        *x = if k == u64::MAX {
            f64::NAN
        } else if k & S != 0 {
            f64::from_bits(k & !S)
        } else {
            f64::from_bits(!k)
        };
    }
}

fn b_sort(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = by_dims(it, a, kw, "sort", Dims::Keep) {
        return r;
    }
    nargs(it, "sort", a, 1, 1)?;
    // fast path: a Float64 / Int64 vector, default order
    if let (Value::Arr(x), true) = (&a[0], kw.is_empty()) {
        if x.dims.len() == 1 {
            match &x.data {
                ArrData::F64(d) => {
                    let mut v = d.clone();
                    sort_f64(&mut v);
                    return Ok(Value::arr(Array::vec_f64(v)));
                }
                ArrData::I64(d) => {
                    let mut v = d.clone();
                    v.sort_unstable();
                    return Ok(Value::arr(Array::vec_i64(v)));
                }
                _ => {}
            }
        }
    }
    let vals = values_of(it, &a[0])?;
    let sorted = sort_values(it, vals, kw)?;
    let n = sorted.len();
    let et = if let Value::Arr(x) = &a[0] { x.eltype() } else { Type::Any };
    if et != Type::Any {
        return Ok(Value::arr(typed_array(it, &et, sorted, vec![n])?));
    }
    Ok(Value::arr(Array::from_values(sorted, vec![n])))
}

fn b_sort_inplace(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let r = b_sort(it, &mut vec![a[0].clone()], kw)?;
    a[0] = r.clone();
    Ok(r)
}

fn b_sortperm(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "sortperm", a, 1, 1)?;
    let vals = values_of(it, &a[0])?;
    let pairs: Vec<Value> = vals.into_iter().enumerate().map(|(i, v)| Value::tuple(vec![v, Value::Int(i as i64 + 1)])).collect();
    let by = kwarg(kw, "by").cloned();
    let rev = kwarg(kw, "rev").cloned();
    let mut kws: Vec<(Sym, Value)> = Vec::new();
    // sort pairs by (key(value), index) for stability
    let key_fn = Value::Func(it.builtin_fid("first"));
    let key = match by {
        Some(f) => {
            // compose: x -> f(first(x))
            let fs = vec![f, key_fn];
            Value::tuple(fs)
        }
        None => key_fn,
    };
    if let Value::Tuple(fs) = &key {
        let (f, g) = (fs[0].clone(), fs[1].clone());
        let mut keys = Vec::with_capacity(pairs.len());
        for p in &pairs {
            let k = it.call1(&g, p.clone())?;
            keys.push(it.call1(&f, k)?);
        }
        let mut idx: Vec<usize> = (0..pairs.len()).collect();
        let mut buf = idx.clone();
        let mut err = None;
        merge_sort(&mut idx, &mut buf, &mut |i, j| match isless(it, &keys[i], &keys[j]) {
            Ok(b) => b,
            Err(e) => {
                err = Some(e);
                false
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        if matches!(rev, Some(Value::Bool(true))) {
            idx.reverse();
        }
        return Ok(Value::arr(Array::vec_i64(idx.into_iter().map(|i| i as i64 + 1).collect())));
    }
    kws.push((Rc::from("by"), key));
    if let Some(r) = rev {
        kws.push((Rc::from("rev"), r));
    }
    let sorted = sort_values(it, pairs, &kws)?;
    Ok(Value::arr(Array::vec_i64(sorted.iter().map(|p| if let Value::Tuple(t) = p { t[1].as_i64().unwrap() } else { 0 }).collect())))
}

fn b_enumerate(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "enumerate", a, 1, 1)?;
    let vals = values_of(it, &a[0])?;
    let out: Vec<Value> = vals.into_iter().enumerate().map(|(i, v)| Value::tuple(vec![Value::Int(i as i64 + 1), v])).collect();
    let n = out.len();
    Ok(Value::arr(Array::from_values(out, vec![n])))
}

fn b_zip(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    // iterators of the program's own may be endless: no further than the shortest of the others
    let own = |x: &Value| matches!(x, Value::Struct(_) | Value::MStruct(_));
    let mut limit = usize::MAX;
    for x in a.iter().filter(|x| !own(x)) {
        limit = limit.min(values_of(it, x)?.len());
    }
    let mut cols: Vec<Vec<Value>> = Vec::with_capacity(a.len());
    for x in a.iter() {
        cols.push(if own(x) { it.take_values(x, limit)? } else { values_of(it, x)? });
    }
    let n = cols.iter().map(|c| c.len()).min().unwrap_or(0);
    let out: Vec<Value> = (0..n).map(|i| Value::tuple(cols.iter().map(|c| c[i].clone()).collect())).collect();
    Ok(Value::arr(Array::from_values(out, vec![n])))
}

fn b_range(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let start = match a.first() {
        Some(v) => v.clone(),
        None => kwarg(kw, "start").cloned().ok_or_else(|| it.err("range: start required"))?,
    };
    let stop = a.get(1).cloned().or_else(|| kwarg(kw, "stop").cloned());
    let len = kwarg(kw, "length").cloned().or_else(|| a.get(2).cloned());
    let step = kwarg(kw, "step").cloned();
    match (stop, len, step) {
        (Some(stop), Some(len), None) => {
            let n = to_i64(it, &len)?;
            let (s0, s1) = (to_f64(it, &start)?, to_f64(it, &stop)?);
            let step = if n > 1 { (s1 - s0) / (n - 1) as f64 } else { 0.0 };
            Ok(Value::Range(Rc::new(Range::Float { start: s0, step, len: n.max(0) as u64 })))
        }
        (Some(stop), None, Some(step)) => {
            let mut args = vec![start, step, stop];
            b_colon(it, &mut args, &[])
        }
        (Some(stop), None, None) => {
            let mut args = vec![start, stop];
            b_colon(it, &mut args, &[])
        }
        (None, Some(len), step) => {
            let n = to_i64(it, &len)?;
            let st = match step {
                Some(s) => s,
                None => Value::Int(1),
            };
            if let (Value::Int(s0), Value::Int(k)) = (&start, &st) {
                return Ok(Value::Range(Rc::new(Range::int(*s0, *k, s0 + k * (n - 1)))));
            }
            let (s0, k) = (to_f64(it, &start)?, to_f64(it, &st)?);
            Ok(Value::Range(Rc::new(Range::Float { start: s0, step: k, len: n.max(0) as u64 })))
        }
        _ => Err(it.err("range: specify stop, length or step")),
    }
}

fn b_linrange(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "LinRange", a, 3, 3)?;
    let len = a.pop().unwrap();
    let kw = vec![(Rc::from("length"), len)];
    b_range(it, a, &kw)
}

fn b_transpose(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "transpose", a, 1, 1)?;
    match &a[0] {
        Value::Arr(x) => {
            let (m, n) = match x.dims.len() {
                1 => (x.dims[0], 1),
                2 => (x.dims[0], x.dims[1]),
                _ => return Err(it.err("transpose is only defined for vectors and matrices")),
            };
            // typed storage: transpose the buffer directly
            fn tr<T: Clone>(d: &[T], m: usize, n: usize) -> Vec<T> {
                let mut out = Vec::with_capacity(m * n);
                for i in 0..m {
                    for j in 0..n {
                        out.push(d[i + j * m].clone());
                    }
                }
                out
            }
            let data = match &x.data {
                ArrData::F64(d) => Some(ArrData::F64(tr(d, m, n))),
                ArrData::I64(d) => Some(ArrData::I64(tr(d, m, n))),
                ArrData::Bool(d) => Some(ArrData::Bool(tr(d, m, n))),
                ArrData::Any(_) => None,
                ArrData::Gpu(_) => unreachable!("an array on the GPU"),
            };
            if let Some(data) = data {
                return Ok(Value::arr(Array { dims: vec![n, m], data }));
            }
            let vals = x.to_values();
            let mut out = Vec::with_capacity(m * n);
            for i in 0..m {
                for j in 0..n {
                    out.push(vals[i + j * m].clone());
                }
            }
            // result is n×m
            let mut arr = Array::from_values(out, vec![n, m]);
            if let (ArrData::Any(_), ArrData::F64(_)) = (&arr.data, &x.data) {
                arr = typed_array(it, &Type::Float64, arr.to_values(), vec![n, m])?;
            }
            Ok(Value::arr(arr))
        }
        Value::Range(_) => {
            let c = collect(it, a, &[])?;
            b_transpose(it, &mut vec![c], &[])
        }
        v @ (Value::Int(_) | Value::Float(_) | Value::Bool(_)) => Ok(v.clone()),
        _ => Err(no_method(it, "transpose", a)),
    }
}

fn b_permutedims(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    b_transpose(it, a, kw)
}

fn b_hcat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let vals = std::mem::take(a);
    hcat_values(it, vals)
}

fn b_vcat(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let vals = std::mem::take(a);
    vcat_values(it, vals)
}

fn b_dot(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "dot", a, 2, 2)?;
    if let (Value::Arr(p), Value::Arr(q)) = (&a[0], &a[1]) {
        if let (ArrData::I64(x), ArrData::I64(y)) = (&p.data, &q.data) {
            if x.len() == y.len() {
                return Ok(Value::Int(x.iter().zip(y).fold(0i64, |s, (u, v)| s.wrapping_add(u.wrapping_mul(*v)))));
            }
        }
    }
    let x = f64s(it, &a[0])?;
    let y = f64s(it, &a[1])?;
    if x.len() != y.len() {
        return Err(it.err(format!("DimensionMismatch: first array has length {} which does not match the length of the second, {}.", x.len(), y.len())));
    }
    // from 0.0, as BLAS (`Iterator::sum` starts from -0.0); compiled code (`tuar-jit` fuse.rs) agrees
    Ok(Value::Float(x.iter().zip(&y).fold(0.0, |s, (p, q)| s + p * q)))
}

fn b_norm(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "norm", a, 1, 2)?;
    let x = f64s(it, &a[0])?;
    let p = match a.get(1) {
        Some(v) => to_f64(it, v)?,
        None => 2.0,
    };
    Ok(Value::Float(if p == 2.0 {
        x.iter().map(|v| v * v).sum::<f64>().sqrt()
    } else if p == 1.0 {
        x.iter().map(|v| v.abs()).sum()
    } else if p.is_infinite() {
        x.iter().fold(0.0f64, |m, v| m.max(v.abs()))
    } else {
        x.iter().map(|v| v.abs().powf(p)).sum::<f64>().powf(1.0 / p)
    }))
}


#[derive(Clone, Copy)]
enum Num {
    I(i64),
    F(f64),
}

impl Num {
    fn op(self, o: Num, mul: bool) -> Num {
        match (self, o) {
            (Num::I(x), Num::I(y)) => Num::I(if mul { x.wrapping_mul(y) } else { x.wrapping_add(y) }),
            _ => {
                let (x, y) = (self.f(), o.f());
                Num::F(if mul { x * y } else { x + y })
            }
        }
    }
    fn f(self) -> f64 {
        match self {
            Num::I(x) => x as f64,
            Num::F(x) => x,
        }
    }
    fn value(self) -> Value {
        match self {
            Num::I(x) => Value::Int(x),
            Num::F(x) => Value::Float(x),
        }
    }
}

fn static_nums(v: &Value) -> Option<(&[usize], Vec<Num>)> {
    let Value::SArr(x) = v else { return None };
    let ns: Vec<Num> = match &x.data {
        ArrData::F64(d) => d.iter().map(|v| Num::F(*v)).collect(),
        ArrData::I64(d) => d.iter().map(|v| Num::I(*v)).collect(),
        _ => return None,
    };
    (!ns.is_empty()).then_some((&x.dims[..], ns))
}

/// `sum`, `prod`, `dot` and matrix products of (non-empty, numeric) fixed-size arrays, added up
/// in order from the first term, as StaticArrays does (and compiled code: `tuar-jit`'s
/// `comptime::Spec::fixed_op`). `None`: not one of these.
pub fn static_fast(name: &str, a: &[Value]) -> Option<Value> {
    let fold = |ns: &[Num], mul: bool| ns[1..].iter().fold(ns[0], |s, x| s.op(*x, mul));
    match (name, a) {
        ("sum" | "prod", [x]) => Some(fold(&static_nums(x)?.1, name == "prod").value()),
        ("dot", [x, y]) => {
            let (p, q) = (static_nums(x)?.1, static_nums(y)?.1);
            if p.len() != q.len() {
                return None;
            }
            Some(p[1..].iter().zip(&q[1..]).fold(p[0].op(q[0], true), |s, (u, v)| s.op(u.op(*v, true), false)).value())
        }
        ("*", [x, y]) => {
            let ((da, p), (db, q)) = (static_nums(x)?, static_nums(y)?);
            if da.len() != 2 || db.len() > 2 || da[1] != db[0] {
                return None;
            }
            let (m, k, n) = (da[0], da[1], if db.len() == 1 { 1 } else { db[1] });
            let mut c = Vec::with_capacity(m * n);
            for j in 0..n {
                for i in 0..m {
                    let mut s = p[i].op(q[j * k], true);
                    for l in 1..k {
                        s = s.op(p[i + l * m].op(q[l + j * k], true), false);
                    }
                    c.push(s);
                }
            }
            let dims = if db.len() == 1 { vec![m] } else { vec![m, n] };
            let data = if c.iter().all(|v| matches!(v, Num::I(_))) {
                ArrData::I64(c.iter().map(|v| if let Num::I(x) = v { *x } else { 0 }).collect())
            } else {
                ArrData::F64(c.iter().map(|v| v.f()).collect())
            };
            Some(Value::SArr(Rc::new(Array { dims, data })))
        }
        _ => None,
    }
}

/// `#getindex(x, i...)`: `x[i...]` (compiled code's bounds-checked indexing of fixed-size arrays).
/// `#matlit(m, n, x11, x21, ..., xmn)`: the matrix literal `[x11 ... x1n; ...; xm1 ... xmn]`,
/// elements in column order (compiled code's matrix literals; T0 evaluates the literal itself).
fn b_matlit(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "#matlit", a, 2, usize::MAX)?;
    let (m, n) = (uz(to_i64(it, &a[0])?), uz(to_i64(it, &a[1])?));
    if a.len() != 2 + m * n {
        return Err(it.err("#matlit: wrong number of elements"));
    }
    let mut rows = Vec::with_capacity(m);
    for i in 0..m {
        let r: Vec<Value> = (0..n).map(|j| a[2 + i + j * m].clone()).collect();
        rows.push(hcat_values(it, r)?);
    }
    vcat_values(it, rows)
}

fn b_getindex_rt(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "#getindex", a, 1, usize::MAX)?;
    let idx = a.split_off(1);
    let x = a.pop().unwrap();
    it.getindex_value(&x, idx)
}

/// `setindex(v, x, i)`: a copy of `v` with element `i` set (StaticArrays; fixed-size results).
fn b_setindex_copy(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "setindex", a, 3, 3)?;
    if let (Value::Tuple(t), Value::Int(i)) = (&a[0], &a[2]) {
        let mut t = t.to_vec();
        if *i < 1 || *i as usize > t.len() {
            return Err(it.err(format!("BoundsError: attempt to access Tuple of length {} at index [{i}]", t.len())));
        }
        t[*i as usize - 1] = a[1].clone();
        return Ok(Value::tuple(t));
    }
    let (Value::Arr(x), Value::Int(i)) = (&a[0], &a[2]) else { return Err(no_method(it, "setindex", a)) };
    let mut vals = x.to_values();
    match usize::try_from(*i - 1).ok().filter(|k| *k < vals.len()) {
        Some(k) => vals[k] = a[1].clone(),
        None => return Err(it.err(crate::index::bounds_err(x, &a[2..]))),
    }
    Ok(Value::arr(Array::from_values(vals, x.dims.clone())))
}

/// `push(v, x)`: `v` with `x` appended, as a new vector.
fn b_push_copy(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "push", a, 2, 2)?;
    let Value::Arr(x) = &a[0] else { return Err(no_method(it, "push", a)) };
    let mut vals = x.to_values();
    vals.push(a[1].clone());
    let n = vals.len();
    Ok(Value::arr(Array::from_values(vals, vec![n])))
}

fn b_ntuple(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "ntuple", a, 2, 2)?;
    let f = a[0].clone();
    // `ntuple(f, Val(N))`
    let n = match &a[1] {
        Value::Val(p) => to_i64(it, &p.value())?,
        x => to_i64(it, x)?,
    };
    let mut out = Vec::new();
    for i in 1..=n {
        out.push(it.call1(&f, Value::Int(i))?);
    }
    Ok(Value::tuple(out))
}

// --------------------------------------------------------------------------------- strings

fn str_arg<'a>(it: &Interp, v: &'a Value, name: &str) -> Result<&'a str, Ctrl> {
    match v {
        Value::Str(s) => Ok(s),
        other => {
            let t = it.type_name_of(other);
            Err(it.err(format!("MethodError: no method matching {name}(::{t})")))
        }
    }
}

fn b_uppercase(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "uppercase", a, 1, 1)?;
    match &a[0] {
        Value::Char(c) => Ok(Value::Char(c.to_uppercase().next().unwrap_or(*c))),
        v => Ok(Value::str(&str_arg(it, v, "uppercase")?.to_uppercase())),
    }
}
fn b_lowercase(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "lowercase", a, 1, 1)?;
    match &a[0] {
        Value::Char(c) => Ok(Value::Char(c.to_lowercase().next().unwrap_or(*c))),
        v => Ok(Value::str(&str_arg(it, v, "lowercase")?.to_lowercase())),
    }
}

fn b_split(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "split", a, kw) {
        return r;
    }
    split_impl(it, a, kw, "split")
}

fn b_rsplit(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    split_impl(it, a, kw, "rsplit")
}

/// A `split` delimiter: a string, or characters (a Char, a collection of Chars, `isspace` by
/// default, or a predicate on Chars).
enum Delim {
    Str(String),
    Chars(Vec<char>),
    Space,
    Pred(Value),
}

impl Delim {
    fn is(&self, it: &mut Interp, c: char) -> Result<bool, Ctrl> {
        Ok(match self {
            Delim::Chars(cs) => cs.contains(&c),
            Delim::Space => c.is_whitespace(),
            Delim::Pred(f) => matches!(it.call_value(f, &mut vec![Value::Char(c)], &[])?, Value::Bool(true)),
            Delim::Str(_) => unreachable!(),
        })
    }
    /// The first match starting at byte `k` or later: its byte range.
    fn next(&self, it: &mut Interp, s: &str, k: usize) -> Result<Option<(usize, usize)>, Ctrl> {
        if let Delim::Str(d) = self {
            return Ok(s[k..].find(d.as_str()).map(|p| (k + p, k + p + d.len())));
        }
        for (p, c) in s[k..].char_indices() {
            if self.is(it, c)? {
                return Ok(Some((k + p, k + p + c.len_utf8())));
            }
        }
        Ok(None)
    }
    /// The last match ending at byte `n` or earlier.
    fn prev(&self, it: &mut Interp, s: &str, n: usize) -> Result<Option<(usize, usize)>, Ctrl> {
        if let Delim::Str(d) = self {
            return Ok(s[..n].rfind(d.as_str()).map(|p| (p, p + d.len())));
        }
        for (p, c) in s[..n].char_indices().rev() {
            if self.is(it, c)? {
                return Ok(Some((p, p + c.len_utf8())));
            }
        }
        Ok(None)
    }
}

/// `split`/`rsplit` of a string, as Julia's `_split`/`_rsplit` (`limit`, `keepempty`).
fn split_impl(it: &mut Interp, a: &mut Vec<Value>, kw: Kw, name: &str) -> R {
    nargs(it, name, a, 1, 2)?;
    let s = str_arg(it, &a[0], name)?.to_string();
    let d = match a.get(1) {
        None => Delim::Space,
        Some(Value::Str(d)) => Delim::Str(d.to_string()),
        Some(Value::Char(c)) => Delim::Chars(vec![*c]),
        Some(f @ (Value::Func(_) | Value::Closure(_))) => Delim::Pred(f.clone()),
        Some(v) => {
            let mut cs = Vec::new();
            for x in values_of(it, v)? {
                let Value::Char(c) = x else { return Err(no_method(it, name, a)) };
                cs.push(c);
            }
            Delim::Chars(cs)
        }
    };
    let limit = match kwarg(kw, "limit") {
        Some(v) => to_i64(it, v)?,
        None => 0,
    };
    let keepempty = match kwarg(kw, "keepempty") {
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(it.err("TypeError: keepempty must be a Bool")),
        None => a.len() == 2,
    };
    if let Some((k, _)) = kw.iter().find(|(k, _)| &**k != "limit" && &**k != "keepempty") {
        return Err(it.err(format!("MethodError: {name} got unsupported keyword argument \"{k}\"")));
    }
    let mut out: Vec<String> = Vec::new();
    let n = s.len();
    if name == "split" {
        let next_char = |j: usize| j + s[j..].chars().next().map_or(1, |c| c.len_utf8());
        let mut i = 0;
        if let Some((mut j, mut k)) = d.next(it, &s, 0)? {
            while j < n && out.len() as i64 != limit - 1 {
                if i < k {
                    if keepempty || i < j {
                        out.push(s[i..j].to_string());
                    }
                    i = k;
                }
                if k <= j {
                    k = next_char(j);
                }
                if k > n {
                    break;
                }
                match d.next(it, &s, k)? {
                    Some((j2, k2)) => (j, k) = (j2, k2),
                    None => break,
                }
            }
        }
        if keepempty || i < n {
            out.push(s[i..].to_string());
        }
    } else {
        if matches!(&d, Delim::Str(x) if x.is_empty()) {
            return Err(it.err("rsplit with an empty delimiter is not supported in Tuar"));
        }
        let mut end = n;
        let mut r = d.prev(it, &s, end)?;
        while let Some((j, k)) = r {
            if out.len() as i64 == limit - 1 {
                break;
            }
            if keepempty || k < end {
                out.insert(0, s[k..end].to_string());
            }
            end = j;
            r = d.prev(it, &s, end)?;
        }
        if keepempty || end > 0 {
            out.insert(0, s[..end].to_string());
        }
    }
    let parts: Vec<Value> = out.iter().map(|x| Value::str(x)).collect();
    Ok(Value::arr(Array { dims: vec![parts.len()], data: ArrData::Any(AnyVec::typed(parts, &Type::String)) }))
}

fn b_join(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "join", a, 1, 3)?;
    let vals = values_of(it, &a[0])?;
    if let (3, [init @ .., last]) = (a.len(), &vals[..]) {
        // `join(xs, ", ", " and ")`
        if !init.is_empty() {
            let end = format!("{}{}", print_string(it, &a[2].clone())?, print_string(it, last)?);
            let head = b_join(it, &mut vec![Value::arr(Array::vec_any(init.to_vec())), a[1].clone()], &[])?;
            return Ok(Value::str(&(print_string(it, &head)? + &end)));
        }
    }
    let delim = match a.get(1) {
        Some(d) => print_string(it, d)?,
        None => String::new(),
    };
    let mut parts = Vec::with_capacity(vals.len());
    for v in &vals {
        parts.push(print_string(it, v)?);
    }
    Ok(Value::str(&parts.join(&delim)))
}

fn b_replace(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "replace", a, kw) {
        return r;
    }
    nargs(it, "replace", a, 2, 8)?;
    let count = match kwarg(kw, "count") {
        Some(n) => uz(to_i64(it, n)?.max(0)),
        None => usize::MAX,
    };
    // `replace(xs, a => b, ...)` of a collection
    if let Value::Arr(x) = &a[0] {
        let mut out = x.to_values();
        for v in out.iter_mut() {
            for p in &a[1..] {
                let Value::Pair(p) = p else { return Err(no_method(it, "replace", a)) };
                if crate::dict::isequal(v, &p.0) {
                    *v = p.1.clone();
                    break;
                }
            }
        }
        return Ok(Value::arr(Array::from_values(out, x.dims.clone())));
    }
    let mut s = str_arg(it, &a[0], "replace")?.to_string();
    for p in a[1..].iter() {
        match p {
            Value::Pair(t) => {
                let from = print_string(it, &t.0)?;
                let to = print_string(it, &t.1)?;
                s = if count == usize::MAX { s.replace(&from, &to) } else { s.replacen(&from, &to, count) };
            }
            _ => return Err(it.err("replace: patterns must be `old => new` pairs")),
        }
    }
    Ok(Value::str(&s))
}

fn b_pair(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "=>", a, 2, 2)?;
    let (b, x) = (a.pop().unwrap(), a.pop().unwrap());
    Ok(Value::Pair(Rc::new((x, b))))
}

fn two_strs(it: &Interp, a: &[Value], name: &str) -> Result<(String, String), Ctrl> {
    nargs(it, name, a, 2, 2)?;
    let s = str_arg(it, &a[0], name)?.to_string();
    let p = match &a[1] {
        Value::Str(p) => p.to_string(),
        Value::Char(c) => c.to_string(),
        _ => return Err(no_method(it, name, a)),
    };
    Ok((s, p))
}

fn b_startswith(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "startswith", a, kw) {
        return r;
    }
    let (s, p) = two_strs(it, a, "startswith")?;
    Ok(Value::Bool(s.starts_with(&p)))
}
fn b_endswith(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "endswith", a, kw) {
        return r;
    }
    let (s, p) = two_strs(it, a, "endswith")?;
    Ok(Value::Bool(s.ends_with(&p)))
}
fn b_occursin(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "occursin", a, kw) {
        return r;
    }
    nargs(it, "occursin", a, 2, 2)?;
    let mut b = vec![a[1].clone(), a[0].clone()];
    let (s, p) = two_strs(it, &b, "occursin")?;
    b.clear();
    Ok(Value::Bool(s.contains(&p)))
}
fn b_contains(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if let Some(r) = crate::regex::string_fn(it, "contains", a, kw) {
        return r;
    }
    let (s, p) = two_strs(it, a, "contains")?;
    Ok(Value::Bool(s.contains(&p)))
}

/// `strip`, `lstrip`, `rstrip`: whitespace, or the characters in `chars` (a Char, a collection of
/// Chars, or a predicate), as Julia's.
fn strip_impl(it: &mut Interp, a: &mut Vec<Value>, name: &str, left: bool, right: bool) -> R {
    nargs(it, name, a, 1, 2)?;
    // `strip(pred, s)`: Julia's predicate form
    if a.len() == 2 && matches!(a[0], Value::Func(_) | Value::Closure(_)) {
        a.swap(0, 1);
    }
    let s = str_arg(it, &a[0], name)?.to_string();
    let set: Option<Vec<char>> = match a.get(1) {
        None => return Ok(Value::str(if left && right { s.trim() } else if left { s.trim_start() } else { s.trim_end() })),
        Some(Value::Char(c)) => Some(vec![*c]),
        Some(Value::Func(_) | Value::Closure(_)) => None,
        Some(v) => {
            let mut cs = Vec::new();
            for x in values_of(it, v)? {
                match x {
                    Value::Char(c) => cs.push(c),
                    _ => return Err(no_method(it, name, a)),
                }
            }
            Some(cs)
        }
    };
    let f = a[1].clone();
    let mut strip = |it: &mut Interp, c: char| -> Result<bool, Ctrl> {
        match &set {
            Some(cs) => Ok(cs.contains(&c)),
            None => Ok(matches!(it.call_value(&f, &mut vec![Value::Char(c)], &[])?, Value::Bool(true))),
        }
    };
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let (mut lo, mut hi) = (0, chars.len());
    if left {
        while lo < hi && strip(it, chars[lo].1)? {
            lo += 1;
        }
    }
    if right {
        while hi > lo && strip(it, chars[hi - 1].1)? {
            hi -= 1;
        }
    }
    let start = chars.get(lo).map_or(s.len(), |c| c.0);
    let end = chars.get(hi).map_or(s.len(), |c| c.0);
    Ok(Value::str(&s[start..end.max(start)]))
}
fn b_strip(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    strip_impl(it, a, "strip", true, true)
}
fn b_lstrip(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    strip_impl(it, a, "lstrip", true, false)
}
fn b_rstrip(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    strip_impl(it, a, "rstrip", false, true)
}
fn b_chomp(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "chomp", a, 1, 1)?;
    let s = str_arg(it, &a[0], "chomp")?;
    Ok(Value::str(s.strip_suffix('\n').unwrap_or(s)))
}

fn pad(it: &mut Interp, a: &mut Vec<Value>, left: bool) -> R {
    nargs(it, if left { "lpad" } else { "rpad" }, a, 2, 3)?;
    let s = print_string(it, &a[0])?;
    let n = uz(to_i64(it, &a[1])?.max(0));
    let p = match a.get(2) {
        Some(v) => print_string(it, v)?,
        None => " ".into(),
    };
    let len = s.chars().count();
    if len >= n || p.is_empty() {
        return Ok(Value::str(&s));
    }
    let fill: String = p.chars().cycle().take(n - len).collect();
    Ok(Value::str(&if left { fill + &s } else { s + &fill }))
}
fn b_lpad(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    pad(it, a, true)
}
fn b_rpad(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    pad(it, a, false)
}

fn b_repeat(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    // `repeat(v; inner = k, outer = m)` for a vector: each element k times, the whole m times
    if a.len() == 1 && !kw.is_empty() && matches!(&a[0], Value::Arr(x) if x.dims.len() == 1) || a.len() == 1 && matches!(&a[0], Value::Range(_)) {
        let mut inner = 1usize;
        let mut outer = 1usize;
        for (k, v) in kw.iter() {
            match &**k {
                "inner" => inner = uz(to_i64(it, v)?.max(0)),
                "outer" => outer = uz(to_i64(it, v)?.max(0)),
                _ => return Err(it.err(format!("MethodError: repeat got an unsupported keyword argument \"{k}\""))),
            }
        }
        let vals = values_of(it, &a[0])?;
        let et = match &a[0] {
            Value::Arr(x) => x.eltype(),
            Value::Range(r) => match **r {
                Range::Int { .. } => Type::Int64,
                Range::Float { .. } => Type::Float64,
            },
            _ => Type::Any,
        };
        let once: Vec<Value> = vals.iter().flat_map(|v| std::iter::repeat_n(v.clone(), inner)).collect();
        let out: Vec<Value> = (0..outer).flat_map(|_| once.clone()).collect();
        let m = out.len();
        return Ok(Value::arr(typed_array(it, &et, out, vec![m])?));
    }
    nargs(it, "repeat", a, 2, 3)?;
    let n = uz(to_i64(it, &a[1])?.max(0));
    // `repeat(A, m[, n])` tiles a matrix, or a vector into a matrix
    if let Value::Arr(x) = &a[0] {
        if x.dims.len() == 2 || a.len() == 3 {
            let x = x.clone();
            let across = if a.len() == 3 { uz(to_i64(it, &a[2])?.max(0)) } else { 1 };
            let (rows, cols) = (x.dims[0], x.dims.get(1).copied().unwrap_or(1));
            let mut out = Vec::with_capacity(rows * n * cols * across);
            for j in (0..across).flat_map(|_| 0..cols) {
                for i in (0..n).flat_map(|_| 0..rows) {
                    out.push(x.get(i + j * rows));
                }
            }
            return Ok(Value::arr(typed_array(it, &x.eltype(), out, vec![rows * n, cols * across])?));
        }
    }
    nargs(it, "repeat", a, 2, 2)?;
    match &a[0] {
        Value::Str(s) => Ok(Value::str(&s.repeat(n))),
        Value::Char(c) => Ok(Value::str(&c.to_string().repeat(n))),
        v => {
            let vals = values_of(it, v)?;
            let et = match v {
                Value::Arr(x) => x.eltype(),
                // `repeat(1:5, 2)` is a Vector{Int64}, as in Julia
                Value::Range(r) => match **r {
                    Range::Int { .. } => Type::Int64,
                    Range::Float { .. } => Type::Float64,
                },
                _ => Type::Any,
            };
            let out: Vec<Value> = (0..n).flat_map(|_| vals.clone()).collect();
            let m = out.len();
            Ok(Value::arr(typed_array(it, &et, out, vec![m])?))
        }
    }
}

fn b_parse(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "parse", a, 2, 2)?;
    let Value::Type(t) = &a[0] else { return Err(no_method(it, "parse", a)) };
    let s = str_arg(it, &a[1], "parse")?.trim().to_string();
    match **t {
        Type::Int64 => {
            let given = match kwarg(kw, "base") {
                Some(Value::Int(b @ 2..=36)) => Some(*b as u32),
                None => None,
                Some(_) => return Err(it.err("ArgumentError: invalid base: base must be between 2 and 36")),
            };
            // without a base, the prefixes of literals: "0x1f", "0b11", "0o17"
            let (neg, digits) = match s.strip_prefix('-') {
                Some(r) => (true, r),
                None => (false, s.strip_prefix('+').unwrap_or(&s)),
            };
            let (base, digits) = match (given, digits.get(..2)) {
                (None, Some("0x")) => (16, &digits[2..]),
                (None, Some("0b")) => (2, &digits[2..]),
                (None, Some("0o")) => (8, &digits[2..]),
                (b, _) => (b.unwrap_or(10), digits),
            };
            let ok = digits.chars().all(|c| c.is_digit(base));
            i64::from_str_radix(&format!("{}{digits}", if neg { "-" } else { "" }), base).ok().filter(|_| ok).map(Value::Int).ok_or_else(|| it.err(format!("ArgumentError: invalid base {base} digit in \"{s}\"")))
        }
        Type::Float64 => s.parse::<f64>().map(Value::Float).map_err(|_| it.err(format!("ArgumentError: cannot parse \"{s}\" as Float64"))),
        Type::Bool => match s.as_str() {
            "true" => Ok(Value::Bool(true)),
            "false" => Ok(Value::Bool(false)),
            _ => Err(it.err(format!("ArgumentError: invalid Bool \"{s}\""))),
        },
        _ => Err(no_method(it, "parse", a)),
    }
}

fn b_tryparse(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    match b_parse(it, a, kw) {
        Ok(v) => Ok(v),
        Err(Ctrl::Err(_)) => Ok(Value::Nothing),
        Err(e) => Err(e),
    }
}

fn char_pred(it: &mut Interp, a: &[Value], name: &str, f: fn(char) -> bool) -> R {
    nargs(it, name, a, 1, 1)?;
    match &a[0] {
        Value::Char(c) => Ok(Value::Bool(f(*c))),
        _ => Err(no_method(it, name, a)),
    }
}
fn b_isdigit(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    char_pred(it, a, "isdigit", |c| c.is_ascii_digit())
}
fn b_isletter(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    char_pred(it, a, "isletter", char::is_alphabetic)
}
fn b_isspace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    char_pred(it, a, "isspace", char::is_whitespace)
}
fn b_isuppercase(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    char_pred(it, a, "isuppercase", char::is_uppercase)
}
fn b_islowercase(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    char_pred(it, a, "islowercase", char::is_lowercase)
}


// ---------------------------------------------------------------------------------- bitwise

fn bitop(it: &mut Interp, name: &str, a: &[Value], fi: fn(i64, i64) -> i64, fb: Option<fn(bool, bool) -> bool>) -> R {
    nargs(it, name, a, 2, 2)?;
    if let Some(r) = crate::ints::bitop(it, name, &a[0], &a[1]) {
        return r;
    }
    match (&a[0], &a[1]) {
        (Value::Bool(x), Value::Bool(y)) => match fb {
            Some(f) => Ok(Value::Bool(f(*x, *y))),
            None => Ok(Value::Int(fi(*x as i64, *y as i64))),
        },
        (Value::Int(_) | Value::Bool(_), Value::Int(_) | Value::Bool(_)) => Ok(Value::Int(fi(a[0].as_i64().unwrap(), a[1].as_i64().unwrap()))),
        // three-valued logic: known only if the missing value cannot change it
        (Value::Missing, Value::Bool(x)) | (Value::Bool(x), Value::Missing) => Ok(match (name, x) {
            ("&", false) => Value::Bool(false),
            ("|", true) => Value::Bool(true),
            _ => Value::Missing,
        }),
        (Value::Missing, Value::Missing | Value::Int(_)) | (Value::Int(_), Value::Missing) => Ok(Value::Missing),
        _ => Err(no_method(it, name, a)),
    }
}

macro_rules! bit_builtin {
    ($fname:ident, $name:expr, $fi:expr, $fb:expr) => {
        fn $fname(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
            bitop(it, $name, a, $fi, $fb)
        }
    };
}
bit_builtin!(b_band, "&", |x, y| x & y, Some(|x: bool, y: bool| x & y));
bit_builtin!(b_bor, "|", |x, y| x | y, Some(|x: bool, y: bool| x | y));
bit_builtin!(b_xor, "xor", |x, y| x ^ y, Some(|x: bool, y: bool| x ^ y));
// (a negative shift goes the other way)
fn shl(x: i64, y: i64) -> i64 {
    match y {
        0..64 => x << y,
        64.. => 0,
        _ => shr(x, y.checked_neg().unwrap_or(64)),
    }
}
fn shr(x: i64, y: i64) -> i64 {
    match y {
        0..64 => x >> y,
        64.. => x >> 63,
        _ => shl(x, y.checked_neg().unwrap_or(64)),
    }
}
bit_builtin!(b_shl, "<<", |x, y| shl(x, y), None);
bit_builtin!(b_shr, ">>", |x, y| shr(x, y), None);
bit_builtin!(b_ushr, ">>>", |x, y| if (0..64).contains(&y) { ((x as u64) >> y) as i64 } else if y < 0 { shl(x, y.checked_neg().unwrap_or(64)) } else { 0 }, None);

fn b_bnot(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "~", a, 1, 1)?;
    if let Some(r) = crate::ints::unary(it, "~", &a[0]) {
        return r;
    }
    match &a[0] {
        Value::Int(x) => Ok(Value::Int(!x)),
        Value::Bool(b) => Ok(Value::Bool(!b)),
        _ => Err(no_method(it, "~", a)),
    }
}

fn b_count_ones(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "count_ones", a, 1, 1)?;
    Ok(Value::Int(to_i64(it, &a[0])?.count_ones() as i64))
}

// -------------------------------------------------------------------------------- registry

pub fn register(it: &mut Interp) {
    // types and constants
    for (name, t) in [
        ("Any", Type::Any),
        ("Nothing", Type::Nothing),
        ("Bool", Type::Bool),
        ("Int", Type::Int64),
        ("Int64", Type::Int64),
        ("UInt", Type::Fix(IW::U64)),
        ("Int8", Type::Fix(IW::I8)),
        ("Int16", Type::Fix(IW::I16)),
        ("Int32", Type::Fix(IW::I32)),
        ("Int128", Type::Fix(IW::I128)),
        ("UInt8", Type::Fix(IW::U8)),
        ("UInt16", Type::Fix(IW::U16)),
        ("UInt32", Type::Fix(IW::U32)),
        ("UInt64", Type::Fix(IW::U64)),
        ("UInt128", Type::Fix(IW::U128)),
        ("BigInt", Type::BigInt),
        ("BigFloat", Type::BigFloat),
        ("Signed", Type::Signed),
        ("Unsigned", Type::Unsigned),
        ("Float64", Type::Float64),
        ("Char", Type::Char),
        ("String", Type::String),
        ("Symbol", Type::Symbol),
        ("Number", Type::Number),
        ("Real", Type::Real),
        ("Integer", Type::Integer),
        ("AbstractFloat", Type::AbstractFloat),
        ("AbstractString", Type::AbstractString),
        ("AbstractArray", Type::Array(None, None)),
        ("AbstractVector", Type::Array(None, Some(1))),
        ("AbstractMatrix", Type::Array(None, Some(2))),
        ("DenseArray", Type::Array(None, None)),
        ("DenseVector", Type::Array(None, Some(1))),
        ("GPUArray", Type::Gpu(None)),
        ("GPUVector", Type::Gpu(Some(1))),
        ("GPUMatrix", Type::Gpu(Some(2))),
        ("DenseMatrix", Type::Array(None, Some(2))),
        ("BitVector", Type::Array(Some(Box::new(Type::Bool)), Some(1))),
        ("BitMatrix", Type::Array(Some(Box::new(Type::Bool)), Some(2))),
        ("BitArray", Type::Array(Some(Box::new(Type::Bool)), None)),
        ("Vector", Type::Array(None, Some(1))),
        ("Matrix", Type::Array(None, Some(2))),
        ("Array", Type::Array(None, None)),
        ("Tuple", Type::Tuple(None)),
        ("NamedTuple", Type::NamedTuple),
        ("Function", Type::Function),
        ("AbstractRange", Type::Range),
        ("UnitRange", Type::Range),
        ("DataType", Type::DataType),
        ("Val", Type::Val(None)),
        // fixed-size arrays (StaticArrays' names); `SA[...]` builds one
        ("SVector", Type::SArr(Some(1), None, None)),
        ("SMatrix", Type::SArr(Some(2), None, None)),
        ("StaticVector", Type::SArr(Some(1), None, None)),
        ("StaticMatrix", Type::SArr(Some(2), None, None)),
        ("StaticArray", Type::SArr(None, None, None)),
        ("SArray", Type::SArr(None, None, None)),
        ("SA", Type::SArr(None, None, None)),
    ] {
        it.set_global(name, Value::Type(Rc::new(t)));
    }
    for name in ["AbstractVecOrMat", "VecOrMat", "DenseVecOrMat"] {
        let t = it.types.union(vec![Type::Array(None, Some(1)), Type::Array(None, Some(2))]);
        it.set_global(name, Value::Type(Rc::new(t)));
    }
    let colon = it.builtin_fid(":");
    it.types.colon = Some(colon);
    it.set_global("Colon", Value::Type(Rc::new(Type::FnOf(colon))));
    it.set_global("nothing", Value::Nothing);
    it.set_global("undef", Value::Sym(Rc::from("undef")));
    it.set_global("stdout", Value::Sym(Rc::from("stdout")));
    it.set_global("stderr", Value::Sym(Rc::from("stderr")));
    it.set_global("pi", Value::Float(std::f64::consts::PI));
    it.set_global("π", Value::Float(std::f64::consts::PI));
    it.set_global("ℯ", Value::Float(std::f64::consts::E));
    it.set_global("Inf", Value::Float(f64::INFINITY));
    it.set_global("NaN", Value::Float(f64::NAN));
    crate::dict::register(it);
    crate::meta::register(it);
    crate::regex::register(it);
    crate::ffi_builtins::register(it);
    crate::paths::register(it);
    // the CLI sets it
    it.set_global("ARGS", Value::arr(Array::from_values(vec![], vec![0])));
    for name in ["pi", "π", "ℯ", "Inf", "NaN", "nothing"] {
        let id = it.global_id(name);
        it.global_const[id as usize] = true;
    }

    // IOBuffer is a built-in mutable struct (see `new_iobuffer`)
    let sid = it.types.structs.len() as u32;
    let ctor = it.builtin_fid("IOBuffer");
    it.def_builtin("IOBuffer", b_iobuffer);
    it.types.structs.push(StructDef { name: Rc::from("IOBuffer"), fields: vec![Rc::from("data"), Rc::from("ptr"), Rc::from("path")], types: vec![Type::String, Type::Int64, Type::Any], mutable: true, supertype: None, ctor, newf: ctor });
    it.set_global("IOBuffer", Value::Type(Rc::new(Type::Struct(sid))));
    it.set_global("IO", Value::Type(Rc::new(Type::Any)));

    // `RoundToZero`: a value that shows as Julia's does
    let rid = it.types.structs.len() as u32;
    it.types.structs.push(StructDef { name: Rc::from("RoundingMode{:ToZero}"), fields: vec![], types: vec![], mutable: false, supertype: None, ctor: 0, newf: 0 });
    it.set_global("RoundToZero", Value::Struct(Rc::new(StructVal { def: rid, fields: vec![] })));

    // ErrorException(msg): the value bound by `catch e` for `error(...)`
    let eid = it.types.structs.len() as u32;
    let ector = it.builtin_fid("ErrorException");
    it.types.structs.push(StructDef { name: Rc::from("ErrorException"), fields: vec![Rc::from("msg")], types: vec![Type::String], mutable: false, supertype: None, ctor: ector, newf: ector });
    it.set_global("ErrorException", Value::Type(Rc::new(Type::Struct(eid))));
    it.def_builtin("ErrorException", b_error_exception);

    let table: &[(&str, crate::interp::Builtin)] = &[
        ("+", b_add),
        ("-", b_sub),
        ("*", b_mul),
        ("/", b_div),
        ("^", b_pow),
        ("%", b_rem),
        ("rem", b_rem),
        ("÷", b_intdiv),
        ("div", b_intdiv),
        ("<", b_lt),
        ("<=", b_le),
        ("≤", b_le),
        (">", b_gt),
        (">=", b_ge),
        ("≥", b_ge),
        ("==", b_eq),
        ("!=", b_ne),
        ("≠", b_ne),
        ("===", b_egal),
        ("≡", b_egal),
        ("!", b_not),
        ("isequal", b_isequal),
        ("isless", b_isless),
        (":", b_colon),
        ("=>", b_pair),
        ("abs", b_abs),
        ("abs2", b_abs2),
        ("sign", b_sign),
        ("floor", b_floor),
        ("ceil", b_ceil),
        ("round", b_round),
        ("trunc", b_trunc),
        ("min", b_min),
        ("max", b_max),
        ("clamp", b_clamp),
        ("mod", b_mod),
        ("fld", b_fld),
        ("cld", b_cld),
        ("gcd", b_gcd),
        ("lcm", b_lcm),
        ("atan", b_atan),
        ("log", b_log),
        ("hypot", b_hypot),
        ("muladd", b_muladd),
        ("fma", b_fma),
        ("isnan", b_isnan),
        ("isinf", b_isinf),
        ("isfinite", b_isfinite),
        ("iseven", b_iseven),
        ("isodd", b_isodd),
        ("iszero", b_iszero),
        ("isone", b_isone),
        ("isinteger", b_isinteger),
        ("zero", b_zero),
        ("one", b_one),
        ("float", b_float),
        ("inv", b_inv),
        ("\\", crate::linalg::b_ldiv),
        ("det", crate::linalg::b_det),
        ("logdet", crate::linalg::b_logdet),
        ("logabsdet", crate::linalg::b_logabsdet),
        ("_chol", crate::linalg::b_chol),
        ("_parallel", crate::workers::b_parallel),
        ("_bart", crate::bart::b_bart),
        ("_gp_at", crate::gp::b_gp_at),
        ("_gp_fit", crate::gp::b_gp_fit),
        ("_gp_predict", crate::gp::b_gp_predict),
        ("_kern", crate::gp::b_kern),
        ("_kernrev", crate::gp::b_kernrev),
        ("_kerntan", crate::gp::b_kerntan),
        ("_bart_step", crate::bart::b_bart_step),
        ("_ml_trees", crate::mltrees::b_ml_trees),
        ("_ml_boost", crate::mltrees::b_ml_boost),
        ("_trees_sum", crate::mltrees::b_trees_sum),
        ("_forest_quantile", crate::mltrees::b_forest_quantile),
        ("_trees_shap", crate::mltrees::b_trees_shap),
        ("_nn_grad", crate::mlkern::b_nn_grad),
        ("_nn_fit", crate::mlkern::b_nn_fit),
        ("_cox", crate::mlkern::b_cox),
        ("_weighted_quantile", crate::mlkern::b_weighted_quantile),
        ("_knn_search", crate::mlkern::b_knn_search),
        ("_enet_gauss", crate::mlkern::b_enet_gauss),
        ("_enet_class", crate::mlkern::b_enet_class),
        ("_lu", crate::linalg::b_lu),
        ("_qr", crate::linalg::b_qr),
        ("_eigen", crate::linalg::b_eigen),
        ("_svd", crate::linalg::b_svd),
        ("svdvals", crate::linalg::b_svdvals),
        ("tr", crate::linalg::b_tr),
        ("diag", crate::linalg::b_diag),
        ("diagm", crate::linalg::b_diagm),
        ("triu", crate::linalg::b_triu),
        ("tril", crate::linalg::b_tril),
        ("issymmetric", crate::linalg::b_issymmetric),
        ("isposdef", crate::linalg::b_isposdef),
        ("kron", crate::linalg::b_kron),
        ("_symmetric", crate::linalg::b_symmetric),
        ("opnorm", crate::linalg::b_opnorm),
        ("_display_tri", crate::linalg::b_display_tri),
        ("_tmul", crate::linalg::b_tmul),
        ("_outer", crate::linalg::b_outer),
        ("_display_string", crate::linalg::b_display_string),
        ("eps", b_eps),
        ("typemax", b_typemax),
        ("typemin", b_typemin),
        ("factorial", b_factorial),
        ("big", b_big),
        ("sizeof", b_sizeof),
        ("bitstring", b_bitstring),
        ("count_zeros", b_count_zeros),
        ("leading_ones", b_leading_ones),
        ("trailing_ones", b_trailing_ones),
        ("isqrt", b_isqrt),
        ("unsigned", b_unsigned),
        ("signed", b_signed),
        ("widen", b_widen),
        ("invmod", b_invmod),
        ("_intop", b_intop),
        ("precision", b_precision),
        ("setprecision", b_setprecision),
        ("exponent", b_exponent),
        ("signbit", b_signbit),
        ("_bigconst", b_bigconst),
        ("binomial", b_binomial),
        ("print", b_print),
        ("println", b_println),
        ("flush", b_flush),
        ("sleep", b_sleep),
        ("show", b_show),
        ("display", b_display),
        ("_plot_svg", crate::plot::b_svg),
        ("_plot_file", crate::plot::b_plot_file),
        ("string", b_string),
        ("repr", b_repr),
        ("take!", b_take),
        ("sprint", b_sprint),
        ("IOContext", b_iocontext),
        ("@printf", b_printf),
        ("@sprintf", b_sprintf),
        ("_sprintf", b_sprintf),
        ("_fetch_url", b_fetch_url),
        ("_display_color", b_display_color),
        ("_display_width", b_display_width),
        ("printf", b_printf),
        ("typeof", b_typeof),
        ("_empty_sum_ok", b_empty_sum_ok),
        ("isa", b_isa),
        ("<:", b_subtype),
        ("eltype", b_eltype),
        ("fieldnames", b_fieldnames),
        ("getfield", b_getfield),
        ("fieldtypes", b_fieldtypes),
        ("fieldtype", b_fieldtype),
        ("hasfield", b_hasfield),
        ("getproperty", b_getproperty),
        ("hasproperty", b_hasproperty),
        ("propertynames", b_propertynames),
        ("setfield!", b_setfield),
        ("setproperty!", b_setfield),
        ("_log_mute", b_log_mute),
        ("tail", b_tail),
        ("front", b_front),
        ("isconcretetype", b_isconcretetype),
        ("error", b_error),
        ("throw", b_throw),
        ("rethrow", b_rethrow),
        ("identity", b_identity),
        ("time_ns", b_time_ns),
        ("time", b_time),
        ("include", b_include),
        ("exit", b_exit),
        ("length", b_length),
        ("ncodeunits", b_ncodeunits),
        ("_run", b_run),
        ("_codeunits", b_codeunits),
        ("nextind", b_nextind),
        ("prevind", b_prevind),
        ("thisind", b_thisind),
        ("isvalid", b_isvalid),
        ("textwidth", b_textwidth),
        ("tempname", b_tempname),
        ("catch_backtrace", b_catch_backtrace),
        ("tempdir", b_tempdir),
        ("isfile", b_isfile),
        ("_abspath", b_abspath),
        ("_filesize", b_filesize),
        ("_pkg", b_pkg),
        ("_showable", b_showable),
        ("rm", b_rm),
        ("read", b_read),
        ("readlines", b_readlines),
        ("readline", b_readline),
        ("eof", b_eof),
        ("write", b_write),
        ("size", b_size),
        ("ndims", b_ndims),
        ("lastindex", b_lastindex),
        ("firstindex", b_firstindex),
        ("eachindex", b_eachindex),
        ("axes", b_axes),
        ("zeros", b_zeros),
        ("ones", b_ones),
        ("falses", b_falses),
        ("trues", b_trues),
        ("fill", b_fill),
        ("fill!", b_fill_inplace),
        ("similar", b_similar),
        ("copy", b_copy),
        ("deepcopy", b_copy),
        ("collect", collect),
        ("vec", b_vec),
        ("&", b_band),
        ("|", b_bor),
        ("xor", b_xor),
        ("⊻", b_xor),
        ("<<", b_shl),
        (">>", b_shr),
        (">>>", b_ushr),
        ("~", b_bnot),
        ("count_ones", b_count_ones),
        ("#typed_array", b_typed_array),
        ("reshape", b_reshape),
        ("push!", b_push),
        ("append!", b_append),
        ("pop!", b_pop),
        ("popfirst!", b_popfirst),
        ("popat!", b_popat),
        ("pushfirst!", b_pushfirst),
        ("insert!", b_insert),
        ("deleteat!", b_deleteat),
        ("empty!", b_empty),
        ("resize!", b_resize),
        ("sum", b_sum),
        ("prod", b_prod),
        ("maximum", b_maximum),
        ("minimum", b_minimum),
        ("extrema", b_extrema),
        ("argmax", b_argmax),
        ("argmin", b_argmin),
        ("findmax", b_findmax),
        ("findmin", b_findmin),
        ("cumsum", b_cumsum),
        ("cumprod", b_cumprod),
        ("map", b_map),
        ("foreach", b_foreach),
        ("filter", b_filter),
        ("filter!", b_filter_inplace),
        ("reduce", b_reduce),
        ("foldl", b_reduce),
        ("mapreduce", b_mapreduce),
        ("any", b_any),
        ("all", b_all),
        ("count", b_count),
        ("findfirst", b_findfirst),
        ("findlast", b_findlast),
        ("findall", b_findall),
        ("in", b_in),
        ("∈", b_in),
        ("isempty", b_isempty),
        ("first", b_first),
        ("_rangestep", b_step),
        ("last", b_last),
        ("unique", b_unique),
        ("_levelcodes", b_levelcodes),
        ("reverse", b_reverse),
        ("reverse!", b_reverse_inplace),
        ("sort", b_sort),
        ("sort!", b_sort_inplace),
        ("sortperm", b_sortperm),
        ("enumerate", b_enumerate),
        ("zip", b_zip),
        ("range", b_range),
        ("LinRange", b_linrange),
        ("transpose", b_transpose),
        ("adjoint", b_transpose),
        ("permutedims", b_permutedims),
        ("hcat", b_hcat),
        ("vcat", b_vcat),
        ("dot", b_dot),
        ("⋅", b_dot),
        ("norm", b_norm),
        ("#rest", b_rest),
        ("#filter!", b_filter_first),
        ("#map!", b_map_first),
        ("map!", b_map_inplace),
        ("tuple", b_tuple),
        ("convert", b_convert),
        ("coalesce", b_coalesce),
        ("skipmissing", b_skipmissing),
        ("iterate", b_iterate),
        ("#param_new", b_param_new),
        ("#typeparam", b_typeparam),
        ("supertype", b_supertype),
        ("typejoin", b_typejoin),
        ("nonmissingtype", b_nonmissingtype),
        ("promote_type", b_promote_type),
        ("nameof", b_nameof),
        ("hasmethod", b_hasmethod),
        ("applicable", b_applicable),
        ("invokelatest", b_invokelatest),
        ("broadcast", b_broadcast),
        ("#apply_type", b_apply_type),
        ("#typeassert", b_typeassert),
        ("#type_expr", b_type_expr),
        ("#kwtuple", b_kwtuple),
        ("getindex", b_getindex),
        ("#getindex", b_getindex_splat),
        ("#namedtuple", b_namedtuple),
        ("isdefined", b_isdefined),
        ("_env", b_env),
        ("_os_name", b_os_name),
        ("ntuple", b_ntuple),
        ("#static", b_static),
        ("#getindex", b_getindex_rt),
        ("#matlit", b_matlit),
        ("#mpath_set", |it, a, _| it.mpath_set(a, false)),
        ("#mfield_set", |it, a, _| it.mpath_set(a, true)),
        // (derivative code only: `ad::written_out`)
        ("#splat", |it, _, _| Err(it.err("internal: #splat"))),
        ("differentiating", |it, a, _| if a.len() > 1 { Err(no_method(it, "differentiating", a)) } else { Ok(Value::Bool(false)) }),
        ("ignore_derivatives", |it, a, _| {
            nargs(it, "ignore_derivatives", a, 1, 1)?;
            let f = a[0].clone();
            it.call_value(&f, &mut Vec::new(), &[])
        }),
        // `ignore_derivatives(f)::T` in derivative code: `#ignore(T, f)`
        ("#ignore", |it, a, _| {
            let (t, f) = (a[0].clone(), a[1].clone());
            let r = it.call_value(&f, &mut Vec::new(), &[])?;
            match &t {
                Value::Type(t) if !it.types.isa(&r, t) => Err(it.err(format!("TypeError: in typeassert, expected {}, got a value of type {}", it.types.type_name(t), it.type_name_of(&r)))),
                _ => Ok(r),
            }
        }),
        ("setindex", b_setindex_copy),
        ("push", b_push_copy),
        ("uppercase", b_uppercase),
        ("lowercase", b_lowercase),
        ("split", b_split),
        ("rsplit", b_rsplit),
        ("join", b_join),
        ("replace", b_replace),
        ("startswith", b_startswith),
        ("endswith", b_endswith),
        ("occursin", b_occursin),
        ("contains", b_contains),
        ("strip", b_strip),
        ("lstrip", b_lstrip),
        ("rstrip", b_rstrip),
        ("chomp", b_chomp),
        ("lpad", b_lpad),
        ("rpad", b_rpad),
        ("repeat", b_repeat),
        ("parse", b_parse),
        ("tryparse", b_tryparse),
        ("isdigit", b_isdigit),
        ("isletter", b_isletter),
        ("isspace", b_isspace),
        ("isuppercase", b_isuppercase),
        ("islowercase", b_islowercase),
        ("_log", b_log_message),
        ("_error_text", b_error_text),
    ];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }

    register_math1(it);
    register_math23(it);
    it.def_builtin("-", neg);
    // `-` must handle both unary and binary; neg dispatches on arity
    crate::stats::register(it);
    crate::table::register(it);
    crate::bayes::register(it);
    crate::ad::register(it);
}

/// `_log(level, file, line, msg, name, value, ...)`: a log message on stderr, laid out as Julia's
/// console logger does.
fn b_log_message(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if it.log_muted > 0 {
        return Ok(Value::Nothing);
    }
    let text = |it: &mut Interp, i: usize| print_string(it, &a[i].clone());
    let (level, file) = (text(it, 0)?, text(it, 1)?);
    let line = text(it, 2)?;
    let msg = text(it, 3)?;
    let mut lines: Vec<String> = msg.lines().map(String::from).collect();
    if lines.is_empty() {
        lines.push(String::new());
    }
    let mut i = 4;
    while i + 1 < a.len() {
        let (name, v) = (text(it, i)?, a[i + 1].clone());
        i += 2;
        if name.starts_with('_') || name == "maxlog" {
            continue;
        }
        let s = if name == "exception" { error_message(it, &v)? } else { display_string(it, &v)? };
        let mut vs = s.lines();
        match (vs.next(), s.contains('\n')) {
            (Some(x), false) => lines.push(format!("  {name} = {x}")),
            (x, _) => {
                lines.push(format!("  {name} ="));
                lines.extend(x.into_iter().chain(vs).map(|l| format!("   {l}")));
            }
        }
    }
    if level != "info" {
        let m = it.modules[it.cur_module].name.clone();
        lines.push(format!("@ {m} {file}:{line}"));
    }
    let title = match level.as_str() {
        "info" => "Info",
        "warn" => "Warning",
        _ => "Error",
    };
    it.flush_out();
    if let [one] = &lines[..] {
        eprintln!("[ {title}: {one}");
        return Ok(Value::Nothing);
    }
    let last = lines.len() - 1;
    let mut s = String::new();
    for (k, l) in lines.iter().enumerate() {
        s += &match k {
            0 => format!("┌ {title}: {l}
"),
            k if k == last => format!("└ {l}
"),
            _ => format!("│ {l}
"),
        };
    }
    eprint!("{s}");
    Ok(Value::Nothing)
}

/// `_error_text(e)`: what `showerror` prints.
fn b_error_text(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_error_text", a, 1, 1)?;
    let s = error_message(it, &a[0].clone())?;
    Ok(Value::str(&s))
}

fn b_error_exception(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "ErrorException", a, 1, 1)?;
    let msg = print_string(it, &a[0].clone())?;
    Ok(error_exception(it, &msg))
}

/// The message of an uncaught exception, as Julia's `showerror` writes it.
pub fn error_message(it: &mut Interp, v: &Value) -> Result<String, Ctrl> {
    if let Value::Struct(sv) = v {
        let name = it.types.structs[sv.def as usize].name.to_string();
        let field = |it: &mut Interp, i: usize| -> Result<String, Ctrl> { print_string(it, &sv.fields[i]) };
        match (name.as_str(), sv.fields.len()) {
            ("ErrorException", 1) => return field(it, 0),
            ("KeyError", 1) => {
                let k = sv.fields[0].clone();
                return crate::dict::key_error_text(it, &k);
            }
            ("DomainError", 2) => return Ok(format!("DomainError with {}:\n{}", field(it, 0)?, field(it, 1)?)),
            // (these hold the text of the runtime's error)
            ("BoundsError" | "MethodError" | "TypeError" | "StackOverflowError" | "UndefKeywordError" | "UndefRefError" | "SystemError" | "StringIndexError", 1) => return field(it, 0),
            ("UndefVarError", 2) => return Ok(format!("UndefVarError: `{}` not defined", field(it, 0)?)),
            ("AssertionError", 1) => return Ok(format!("AssertionError: {}", field(it, 0)?)),
            ("DivideError", 0) => return Ok("DivideError: integer division error".into()),
            ("InterruptException", 0) => return Ok("InterruptException:".into()),
            ("ArgumentError" | "DimensionMismatch", 1) => return Ok(format!("{name}: {}", field(it, 0)?)),
            // `InexactError(:trunc, (Int64, x))` is "trunc(Int64, x)", `(:Int64, (Int64, x))` is "Int64(x)"
            ("InexactError", 2) => {
                if let Value::Tuple(t) = &sv.fields[1] {
                    let func = field(it, 0)?;
                    let mut xs = Vec::new();
                    for x in t.iter() {
                        xs.push(show_string(it, x)?);
                    }
                    if xs.first() == Some(&func) {
                        xs.remove(0);
                    }
                    return Ok(format!("InexactError: {func}({})", xs.join(", ")));
                }
            }
            _ => {}
        }
    }
    // a `showerror(io, e::T)` method for the exception's own type
    if matches!(v, Value::Struct(_) | Value::MStruct(_))
        && let Some(Value::Func(f)) = it.global_value("showerror").cloned()
        && it.fns[f as usize].methods.iter().any(|m| m.sig.len() == 2 && !matches!(m.sig[1], Type::Any) && it.types.isa(v, &m.sig[1]))
    {
        let fid = it.builtin_fid("sprint");
        let r = it.call_fid(fid, &mut vec![Value::Func(f), v.clone()], &[], None)?;
        return print_string(it, &r);
    }
    print_string(it, v)
}

/// The exception value `catch e` binds for an error raised by the runtime: typed when the
/// message says so (`DomainError with x:\n...`, `ArgumentError: ...`), else an ErrorException.
pub fn error_value(it: &Interp, msg: &str) -> Value {
    let make = |name: &str, fields: Vec<Value>| -> Option<Value> {
        match it.global_value(name) {
            Some(Value::Type(t)) => match **t {
                Type::Struct(def) if it.types.structs[def as usize].fields.len() == fields.len() => Some(Value::Struct(Rc::new(StructVal { def, fields }))),
                _ => None,
            },
            _ => None,
        }
    };
    if let Some(rest) = msg.strip_prefix("DomainError with ") {
        if let Some((val, m)) = rest.split_once(":\n") {
            let v = match (val.parse::<i64>(), val.parse::<f64>()) {
                (Ok(i), _) => Value::Int(i),
                (_, Ok(x)) => Value::Float(x),
                _ => Value::str(val),
            };
            if let Some(e) = make("DomainError", vec![v, Value::str(m)]) {
                return e;
            }
        }
    }
    if let Some((func, x)) = msg.strip_prefix("InexactError: ").and_then(|r| r.strip_suffix(')')).and_then(|r| r.split_once('(')) {
        // the target type: the first argument (`trunc(UInt8, 256)`) or the function (`UInt8(2.5)`)
        let int_type = |s: &str| match s {
            "Int64" => Some(Type::Int64),
            "BigInt" => Some(Type::BigInt),
            _ => IW::of_name(s).map(Type::Fix),
        };
        let (ty, x) = match x.split_once(", ") {
            Some((t, rest)) if int_type(t).is_some() => (int_type(t).unwrap(), rest),
            _ => (int_type(func).unwrap_or(Type::Int64), x),
        };
        // `round(Int64, x, RoundingMode{:ToZero}())`: Julia's `trunc(Int, x)`, `floor(Int, x)`, ...
        let (x, mode) = match x.split_once(", RoundingMode{:") {
            Some((x, m)) => (x, m.strip_suffix("}()")),
            None => (x, None),
        };
        if let (Some(x), false) = (crate::ints::parse_shown(x), func.contains(' ')) {
            let mut args = vec![Value::Type(Rc::new(ty)), x];
            if let (Some(_), Some(m)) = (mode, it.global_value("RoundToZero")) {
                args.push(m.clone());
            }
            let args = Value::tuple(args);
            if let Some(e) = make("InexactError", vec![Value::Sym(Rc::from(func)), args]) {
                return e;
            }
        }
    }
    for name in ["BoundsError", "MethodError", "TypeError", "StackOverflowError", "UndefKeywordError", "UndefRefError", "SystemError", "StringIndexError"] {
        if msg.starts_with(name) && msg[name.len()..].starts_with([':', ' ']) || msg == name {
            if let Some(e) = make(name, vec![Value::str(msg)]) {
                return e;
            }
        }
    }
    if let Some(var) = msg.strip_prefix("UndefVarError: `").and_then(|r| r.strip_suffix("` not defined")) {
        if let Some(e) = make("UndefVarError", vec![Value::Sym(Rc::from(var)), Value::Sym(Rc::from("Main"))]) {
            return e;
        }
    }
    if msg.starts_with("DivideError") {
        if let Some(e) = make("DivideError", vec![]) {
            return e;
        }
    }
    if msg.starts_with("InterruptException") {
        if let Some(e) = make("InterruptException", vec![]) {
            return e;
        }
    }
    for name in ["ArgumentError", "DimensionMismatch", "AssertionError"] {
        if let Some(m) = msg.strip_prefix(name).and_then(|r| r.strip_prefix(": ")) {
            if let Some(e) = make(name, vec![Value::str(m)]) {
                return e;
            }
        }
    }
    error_exception(it, msg)
}

pub fn error_exception(it: &Interp, msg: &str) -> Value {
    let def = match it.global_value("ErrorException") {
        Some(Value::Type(t)) => match **t {
            Type::Struct(id) => id,
            _ => 0,
        },
        _ => 0,
    };
    Value::Struct(Rc::new(StructVal { def, fields: vec![Value::str(msg)] }))
}
