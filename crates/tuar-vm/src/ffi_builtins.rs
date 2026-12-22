//! Builtins on C pointers and libraries: `pointer`, `unsafe_load`, `unsafe_string`, `Libdl`,
//! `finalizer`, and the C type names (`ffi.rs` makes the calls).
use crate::builtins::{convert_to, nargs, no_method, to_i64};
use crate::ffi::*;
use crate::interp::{Builtin, Ctrl, Interp, R};
use crate::value::*;
use std::rc::Rc;

type Kw<'a> = &'a [(Sym, Value)];

fn ptr_arg(it: &Interp, name: &str, a: &[Value], k: usize) -> Result<Rc<PtrVal>, Ctrl> {
    match a.get(k) {
        Some(Value::Ptr(p)) => Ok(p.clone()),
        _ => Err(no_method(it, name, a)),
    }
}

fn not_null(it: &Interp, name: &str, p: &PtrVal) -> Result<(), Ctrl> {
    if p.addr == 0 { Err(it.err(format!("ArgumentError: {name}: the pointer is C_NULL"))) } else { Ok(()) }
}

fn index_arg(it: &mut Interp, a: &[Value], k: usize) -> Result<i64, Ctrl> {
    a.get(k).map_or(Ok(1), |i| to_i64(it, i))
}

fn elem_ctype(it: &Interp, p: &PtrVal) -> Result<CType, Ctrl> {
    match pointee_ctype(it, &pointee(&p.t)) {
        Ok(CType::Void) => Err(it.err("a `Ptr{Cvoid}` has no element type: convert it first, `Ptr{T}(p)`")),
        Ok(t) => Ok(t),
        Err(m) => Err(it.err(format!("{m}"))),
    }
}

fn offset(p: &PtrVal, bytes: i64) -> Value {
    Value::Ptr(Rc::new(PtrVal { addr: p.addr.wrapping_add_signed(bytes as isize), t: p.t.clone(), owner: p.owner.clone() }))
}

/// `pointer(x[, i])`
fn b_pointer(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "pointer", a, 1, 2)?;
    let p = match &a[0] {
        Value::Str(s) => string_ptr(it, s, ptr_type(Type::Fix(IW::U8)))?,
        Value::Arr(x) => array_ptr(x, ptr_type(x.eltype())),
        _ => return Err(no_method(it, "pointer", a)),
    };
    let i = index_arg(it, a, 1)?;
    match &p {
        Value::Ptr(q) if i != 1 => Ok(offset(q, (i - 1) * elem_ctype(it, q)?.size() as i64)),
        _ => Ok(p),
    }
}

/// `p + n`, `p - n`, `p - q` (in bytes).
pub fn ptr_arith(it: &mut Interp, plus: bool, x: &Value, y: &Value) -> Option<R> {
    Some(match (x, y) {
        (Value::Ptr(p), Value::Ptr(q)) if !plus => Ok(crate::ints::fix(p.addr.wrapping_sub(q.addr) as u128, IW::U64)),
        (Value::Ptr(p), Value::Int(_) | Value::Fix(..)) => to_i64(it, y).map(|n| offset(p, if plus { n } else { -n })),
        (Value::Int(_) | Value::Fix(..), Value::Ptr(_)) if plus => return ptr_arith(it, plus, y, x),
        _ => return None,
    })
}

/// The element of an array stored as Tuar values that is `bytes` after `p`.
fn boxed_elem(p: &PtrVal, bytes: i64, size: usize) -> Option<(&Rc<Array>, usize)> {
    match &p.owner {
        Owner::Arr(a, base) if native_data(a).is_none() => Some((a, p.addr.wrapping_add_signed(bytes as isize).wrapping_sub(*base) / size.max(1))),
        _ => None,
    }
}

fn load_at(it: &Interp, p: &PtrVal, i: i64, ct: &CType) -> R {
    let bytes = (i - 1) * ct.size() as i64;
    if let Some((a, k)) = boxed_elem(p, bytes, ct.size()) {
        return if k < a.len() { Ok(a.get(k)) } else { Err(it.err("BoundsError: pointer outside its array")) };
    }
    Ok(unsafe { load(ct, p.addr.wrapping_add_signed(bytes as isize) as *const u8) })
}

/// Write an element through a pointer. This is Julia's unsafe store: it changes the array the
/// pointer was taken from, in every variable that still shares it.
fn store_at(it: &mut Interp, p: &PtrVal, i: i64, ct: &CType, v: Value) -> Result<(), Ctrl> {
    let bytes = (i - 1) * ct.size() as i64;
    if let Some((a, k)) = boxed_elem(p, bytes, ct.size()) {
        if k >= a.len() {
            return Err(it.err("BoundsError: pointer outside its array"));
        }
        let v = convert_to(it, &a.eltype(), v)?;
        let a = Rc::as_ptr(a) as *mut Array;
        if let ArrData::Any(d) = unsafe { &mut (*a).data } {
            d.v[k] = v;
        }
        return Ok(());
    }
    let mut sc = Scratch::default();
    unsafe { store(it, ct, &v, p.addr.wrapping_add_signed(bytes as isize) as *mut u8, &mut sc) }
}

fn b_unsafe_load(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "unsafe_load", a, 1, 2)?;
    let p = ptr_arg(it, "unsafe_load", a, 0)?;
    not_null(it, "unsafe_load", &p)?;
    let i = index_arg(it, a, 1)?;
    let ct = elem_ctype(it, &p)?;
    load_at(it, &p, i, &ct)
}

fn b_unsafe_store(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "unsafe_store!", a, 2, 3)?;
    let p = ptr_arg(it, "unsafe_store!", a, 0)?;
    not_null(it, "unsafe_store!", &p)?;
    let i = index_arg(it, a, 2)?;
    let ct = elem_ctype(it, &p)?;
    store_at(it, &p, i, &ct, a[1].clone())?;
    Ok(a[0].clone())
}

/// `unsafe_copyto!(dest, src, n)` between pointers
fn b_unsafe_copyto(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "unsafe_copyto!", a, 3, 3)?;
    let (d, s) = (ptr_arg(it, "unsafe_copyto!", a, 0)?, ptr_arg(it, "unsafe_copyto!", a, 1)?);
    let n = to_i64(it, &a[2])?;
    if n > 0 {
        not_null(it, "unsafe_copyto!", &d)?;
        not_null(it, "unsafe_copyto!", &s)?;
        let (st, dt) = (elem_ctype(it, &s)?, elem_ctype(it, &d)?);
        for i in 1..=n {
            let x = load_at(it, &s, i, &st)?;
            store_at(it, &d, i, &dt, x)?;
        }
    }
    Ok(a[0].clone())
}

/// `unsafe_string(p[, n])`
fn b_unsafe_string(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "unsafe_string", a, 1, 2)?;
    let p = ptr_arg(it, "unsafe_string", a, 0)?;
    if p.addr == 0 {
        return Err(it.err("ArgumentError: cannot convert NULL to string"));
    }
    // a pointer into a `Vector{UInt8}`, which Tuar does not store as bytes
    if let Some((x, k)) = boxed_elem(&p, 0, 1) {
        let n = a.get(1).map(|n| to_i64(it, n)).transpose()?.map_or(x.len(), |n| k + n.max(0) as usize);
        let bytes = (k..n.min(x.len())).map(|i| if let Value::Fix(b, _) = x.get(i) { b.get() as u8 } else { 0 });
        let bytes: Vec<u8> = if a.len() > 1 { bytes.collect() } else { bytes.take_while(|b| *b != 0).collect() };
        return Ok(Value::str(&String::from_utf8_lossy(&bytes)));
    }
    let bytes = match a.get(1) {
        Some(n) => {
            let n = to_i64(it, n)?.max(0) as usize;
            unsafe { std::slice::from_raw_parts(p.addr as *const u8, n) }
        }
        None => unsafe { std::ffi::CStr::from_ptr(p.addr as *const std::ffi::c_char).to_bytes() },
    };
    Ok(Value::str(&String::from_utf8_lossy(bytes)))
}

/// `unsafe_wrap(Array, p, dims)`: a copy of the memory (Tuar arrays are values).
fn b_unsafe_wrap(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "unsafe_wrap", a, 3, 3)?;
    let p = ptr_arg(it, "unsafe_wrap", a, 1)?;
    let dims: Vec<usize> = match &a[2] {
        Value::Tuple(t) => t.iter().map(|x| x.as_i64().unwrap_or(0).max(0) as usize).collect(),
        n => vec![to_i64(it, n)?.max(0) as usize],
    };
    let n: usize = dims.iter().product();
    if n > 0 {
        not_null(it, "unsafe_wrap", &p)?;
    }
    let ct = elem_ctype(it, &p)?;
    let vals = (1..=n as i64).map(|i| load_at(it, &p, i, &ct)).collect::<Result<Vec<_>, _>>()?;
    let t = Type::Array(Some(Box::new(pointee(&p.t))), Some(dims.len() as u8));
    convert_to(it, &t, Value::arr(Array::from_values(vals, dims)))
}

fn b_cconvert(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "cconvert", a, 2, 2)?;
    Ok(a.pop().unwrap())
}

/// `Base.unsafe_convert(T, x)` for Tuar's own types (packages add methods for theirs).
fn b_unsafe_convert(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "unsafe_convert", a, 2, 2)?;
    let Value::Type(t) = &a[0] else { return Err(no_method(it, "unsafe_convert", a)) };
    let t = (**t).clone();
    match (&t, &a[1]) {
        (Type::Param(Gen::Cstring, _), Value::Str(s)) => string_ptr(it, s, t.clone()),
        (Type::Param(Gen::Ptr, _), Value::Str(s)) if matches!(pointee(&t), Type::Fix(IW::I8 | IW::U8) | Type::Nothing) => string_ptr(it, s, t.clone()),
        (Type::Param(Gen::Ptr, _), Value::Arr(x)) if elements_match(&x.eltype(), &pointee(&t)) => Ok(array_ptr(x, t.clone())),
        (Type::Param(Gen::Ptr | Gen::Cstring, _), v @ Value::Ptr(_)) => to_ptr(it, &t, v),
        (Type::Param(Gen::Ptr | Gen::Cstring, _), v) => Err(cannot_pass(it, v, &t)),
        _ => convert_to(it, &t, a[1].clone()),
    }
}

// ------------------------------------------------------------------------------ finalizers

fn b_finalizer(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "finalizer", a, 2, 2)?;
    let (x, f) = (a.pop().unwrap(), a.pop().unwrap());
    if !matches!(x, Value::MStruct(_)) {
        let t = it.type_name_of(&x);
        return Err(it.err(format!("objects of type {t} cannot be finalized")));
    }
    add_finalizer(it, x.clone(), f);
    Ok(x)
}

fn b_finalize(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "finalize", a, 1, 1)?;
    for f in take_finalizers(it, &a[0]) {
        it.call1(&f, a[0].clone())?;
    }
    Ok(Value::Nothing)
}

/// `GC.gc()`
fn b_gc(it: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    run_finalizers(it, false);
    Ok(Value::Nothing)
}

// ----------------------------------------------------------------------------------- Libdl

fn name_arg(it: &Interp, f: &str, a: &[Value], k: usize) -> Result<String, Ctrl> {
    match a.get(k) {
        Some(Value::Str(s) | Value::Sym(s)) => Ok(s.to_string()),
        _ => Err(no_method(it, f, a)),
    }
}

fn quiet(kw: Kw) -> bool {
    kw.iter().any(|(k, v)| &**k == "throw_error" && matches!(v, Value::Bool(false)))
}

fn handle(h: usize) -> Value {
    ptr_value(h, ptr_type(Type::Nothing))
}

/// `dlopen(name[, flags]; throw_error = true)`, `dlopen(f, name)`
fn b_dlopen(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if matches!(a.first(), Some(Value::Func(_) | Value::Closure(_))) {
        let f = a.remove(0);
        let h = b_dlopen(it, a, kw)?;
        let r = it.call1(&f, h.clone());
        b_dlclose(it, &mut vec![h], &[])?;
        return r;
    }
    let name = name_arg(it, "dlopen", a, 0)?;
    match open_library(&name) {
        Ok(h) => Ok(handle(h)),
        Err(_) if quiet(kw) => Ok(Value::Nothing),
        Err(m) => Err(it.err(format!("could not load library \"{name}\"\n{m}"))),
    }
}

fn b_dlopen_e(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let name = name_arg(it, "dlopen_e", a, 0)?;
    Ok(handle(open_library(&name).unwrap_or(0)))
}

fn sym_of(it: &mut Interp, f: &str, a: &[Value]) -> Result<Option<usize>, Ctrl> {
    nargs(it, f, a, 2, 2)?;
    let h = ptr_arg(it, f, a, 0)?;
    if h.addr == 0 {
        return Err(it.err("ArgumentError: NULL library handle"));
    }
    let s = name_arg(it, f, a, 1)?;
    Ok(library_sym(h.addr, &s))
}

fn b_dlsym(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    match sym_of(it, "dlsym", a)? {
        Some(p) => Ok(handle(p)),
        None if quiet(kw) => Ok(Value::Nothing),
        None => {
            let s = name_arg(it, "dlsym", a, 1)?;
            Err(it.err(format!("could not load symbol \"{s}\"")))
        }
    }
}

fn b_dlsym_e(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let p = sym_of(it, "dlsym_e", a)?;
    Ok(handle(p.unwrap_or(0)))
}

fn b_dlclose(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "dlclose", a, 1, 1)?;
    let p = ptr_arg(it, "dlclose", a, 0)?;
    if p.addr != 0 {
        close_library(p.addr);
    }
    Ok(Value::Nothing)
}

// ------------------------------------------------------------------------------------ names

pub fn register(it: &mut Interp) {
    let signed_long = if cfg!(windows) { Type::Fix(IW::I32) } else { Type::Int64 };
    let unsigned_long = Type::Fix(if cfg!(windows) { IW::U32 } else { IW::U64 });
    for (name, t) in [
        ("Ptr", Type::Param(Gen::Ptr, vec![])),
        ("Cstring", cstring_type()),
        ("Cvoid", Type::Nothing),
        ("Cchar", Type::Fix(IW::I8)),
        ("Cuchar", Type::Fix(IW::U8)),
        ("Cshort", Type::Fix(IW::I16)),
        ("Cushort", Type::Fix(IW::U16)),
        ("Cint", Type::Fix(IW::I32)),
        ("Cuint", Type::Fix(IW::U32)),
        ("Clong", signed_long),
        ("Culong", unsigned_long),
        ("Clonglong", Type::Int64),
        ("Culonglong", Type::Fix(IW::U64)),
        ("Cintmax_t", Type::Int64),
        ("Cuintmax_t", Type::Fix(IW::U64)),
        ("Csize_t", Type::Fix(IW::U64)),
        ("Cssize_t", Type::Int64),
        ("Cptrdiff_t", Type::Int64),
        ("Cwchar_t", Type::Fix(if cfg!(windows) { IW::U16 } else { IW::I32 })),
        ("Cdouble", Type::Float64),
    ] {
        it.set_global(name, Value::Type(Rc::new(t)));
    }
    it.set_global("C_NULL", handle(0));
    it.set_global("_dlext", Value::str(crate::dl::DLEXT));
    for (name, f) in [
        ("pointer", b_pointer as Builtin),
        ("unsafe_load", b_unsafe_load),
        ("unsafe_store!", b_unsafe_store),
        ("unsafe_copyto!", b_unsafe_copyto),
        ("unsafe_string", b_unsafe_string),
        ("unsafe_wrap", b_unsafe_wrap),
        ("cconvert", b_cconvert),
        ("unsafe_convert", b_unsafe_convert),
        ("finalizer", b_finalizer),
        ("finalize", b_finalize),
        ("_gc", b_gc),
        ("dlopen", b_dlopen),
        ("dlopen_e", b_dlopen_e),
        ("dlsym", b_dlsym),
        ("dlsym_e", b_dlsym_e),
        ("dlclose", b_dlclose),
    ] {
        it.def_builtin(name, f);
    }
}

/// Names above that a program may use for functions of its own.
pub const SOFT: &[&str] = &["pointer", "finalizer", "finalize", "cconvert", "dlopen", "dlopen_e", "dlsym", "dlsym_e", "dlclose"];
