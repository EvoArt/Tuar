//! `Dict` and `Set` (values, like arrays: PLAN.md decision 4), `Pair` and `Ref`.
//!
//! The table is a port of Julia 1.11's `base/dict.jl` with Julia's hash functions, so iteration (and
//! printing) order is Julia's for numbers, strings, characters, symbols, and tuples, pairs and
//! arrays of them. (Julia hashes other objects by type or address; any order is as good.)
use crate::builtins::{Kw, convert_to, kwarg, nargs, no_method, values_of};
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R, TuarError};
use crate::value::*;
use std::cell::RefCell;
use std::rc::Rc;

// ------------------------------------------------------------------------------------- hashing

fn hash_64_64(n: u64) -> u64 {
    let mut a = n;
    a = (!a).wrapping_add(a << 21);
    a ^= a >> 24;
    a = a.wrapping_add(a << 3).wrapping_add(a << 8);
    a ^= a >> 14;
    a = a.wrapping_add(a << 2).wrapping_add(a << 4);
    a ^= a >> 28;
    a.wrapping_add(a << 31)
}

/// MurmurHash3 x64 128, second half (Julia's `memhash_seed`).
fn memhash(data: &[u8], seed: u32) -> u64 {
    fn fmix(mut k: u64) -> u64 {
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51afd7ed558ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
        k ^ (k >> 33)
    }
    const C1: u64 = 0x87c37b91114253d5;
    const C2: u64 = 0x4cf5ad432745937f;
    let (mut h1, mut h2) = (seed as u64, seed as u64);
    let mut chunks = data.chunks_exact(16);
    for c in &mut chunks {
        let mut k1 = u64::from_le_bytes(c[..8].try_into().unwrap());
        let mut k2 = u64::from_le_bytes(c[8..].try_into().unwrap());
        k1 = k1.wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
        h1 ^= k1;
        h1 = h1.rotate_left(27).wrapping_add(h2).wrapping_mul(5).wrapping_add(0x52dce729);
        k2 = k2.wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
        h2 ^= k2;
        h2 = h2.rotate_left(31).wrapping_add(h1).wrapping_mul(5).wrapping_add(0x38495ab5);
    }
    let tail = chunks.remainder();
    let le = |b: &[u8]| b.iter().rev().fold(0u64, |a, x| (a << 8) | *x as u64);
    if tail.len() > 8 {
        h2 ^= le(&tail[8..]).wrapping_mul(C2).rotate_left(33).wrapping_mul(C1);
    }
    if !tail.is_empty() {
        h1 ^= le(&tail[..tail.len().min(8)]).wrapping_mul(C1).rotate_left(31).wrapping_mul(C2);
    }
    h1 ^= data.len() as u64;
    h2 ^= data.len() as u64;
    h1 = h1.wrapping_add(h2);
    h2 = h2.wrapping_add(h1);
    h1 = fmix(h1);
    h2 = fmix(h2);
    h1 = h1.wrapping_add(h2);
    h2.wrapping_add(h1)
}

fn hash_int(x: u64, h: u64) -> u64 {
    hash_64_64(x).wrapping_sub(h.wrapping_mul(3))
}

fn hash_object(id: u64, h: u64) -> u64 {
    hash_64_64(h.wrapping_mul(3).wrapping_sub(id))
}

fn symbol_id(s: &str) -> u64 {
    hash_64_64((memhash(s.as_bytes(), 0xcafe8881) ^ (u64::MAX / 3).wrapping_mul(2)).wrapping_neg())
}

/// Julia's `hash(x, h)`.
pub fn hash(v: &Value, h: u64) -> u64 {
    const TUPLE: u64 = 0x77cfa1eef01bca90;
    const ARRAY: u64 = 0x7e2d6fb6448beb77;
    const MEM: u64 = 0x71e729fd56419c81;
    match v {
        Value::Int(i) => hash_int(*i as u64, h),
        Value::BigFloat(x) => hash(&crate::bigfloat::hash_key(x), h),
        Value::Fix(..) | Value::BigInt(_) => match crate::ints::hash(v) {
            Some(Ok(u)) => hash_int(u, h),
            Some(Err(b)) => memhash(b.to_string().as_bytes(), h as u32).wrapping_add(h ^ 0x0b16_b16b),
            None => unreachable!(),
        },
        Value::Bool(b) => hash_int(*b as u64, h),
        Value::Float(x) => {
            let x = *x;
            if x >= -9223372036854775808.0 && x < 9223372036854775808.0 {
                let i = x as i64;
                if i as f64 == x && !(x == 0.0 && x.is_sign_negative()) {
                    return hash_int(i as u64, h);
                }
            } else if (0.0..18446744073709551616.0).contains(&x) {
                let u = x as u64;
                if u as f64 == x {
                    return hash_int(u, h);
                }
            } else if x.is_nan() {
                return hash_64_64(f64::NAN.to_bits() & 0x7ff8000000000000) ^ h;
            }
            hash_int(x.to_bits(), h)
        }
        Value::Char(c) => {
            // Julia's Char holds the UTF-8 bytes, left-aligned
            let mut b = [0u8; 4];
            c.encode_utf8(&mut b);
            let bits = u32::from_be_bytes(b) as u64;
            hash_64_64((bits.wrapping_add(0xd4d64234) << 32) ^ h)
        }
        Value::Str(s) => {
            let h = h.wrapping_add(MEM);
            memhash(s.as_bytes(), h as u32).wrapping_add(h)
        }
        Value::Sym(s) => hash_object(symbol_id(s), h),
        Value::Tuple(t) => t.iter().rev().fold(h.wrapping_add(TUPLE), |h, x| hash(x, h)),
        Value::Pair(p) => hash(&p.1, hash(&p.0, h)),
        Value::Arr(a) => {
            let mut h = h.wrapping_add(ARRAY);
            let dims = |f: fn(usize) -> i64| Value::tuple(a.dims.iter().map(|d| Value::Int(f(*d))).collect());
            h = hash(&dims(|_| 1), h);
            h = hash(&dims(|d| d as i64), h);
            (0..a.len()).fold(h, |h, i| hash(&a.get(i), h))
        }
        Value::Range(r) => hash(&Value::arr(Array::from_values((0..r.len()).map(|i| r.get(i)).collect(), vec![r.len()])), h),
        // (as Julia: equal arrays hash alike)
        Value::SArr(a) => hash(&Value::Arr(a.clone()), h),
        Value::NamedTuple(nt) => {
            let names = Value::tuple(nt.0.iter().map(|s| Value::Sym(s.clone())).collect());
            hash(&names, hash(&Value::tuple(nt.1.clone()), h))
        }
        Value::Struct(s) => s.fields.iter().rev().fold(hash_int(s.def as u64, h), |h, x| hash(x, h)),
        Value::MStruct(s) => hash_object(Rc::as_ptr(s) as *const u8 as u64, h),
        Value::Cell(c) => hash_object(Rc::as_ptr(c) as *const u8 as u64, h),
        Value::Closure(c) => hash_object(Rc::as_ptr(c) as *const u8 as u64, h),
        Value::Func(f) => hash_object(*f as u64, h),
        Value::Nothing => hash_object(1, h),
        Value::Missing => hash_object(2, h),
        Value::Type(t) => {
            use std::hash::{Hash, Hasher};
            let mut s = std::collections::hash_map::DefaultHasher::new();
            t.hash(&mut s);
            hash_object(s.finish(), h)
        }
        Value::Val(p) => {
            use std::hash::{Hash, Hasher};
            let mut s = std::collections::hash_map::DefaultHasher::new();
            p.hash(&mut s);
            hash_object(s.finish() ^ 4, h)
        }
        // order-independent
        Value::Dict(d) => d.iter().fold(hash_object(3, h), |acc, (k, v)| acc ^ hash(v, hash(k, 0))),
        Value::Foreign(f) => hash_object(f.id as u64, h),
        Value::Ptr(p) => hash_object(p.addr as u64, h),
        Value::Undef => h,
    }
}

/// Julia's one-argument `hash(x)`.
pub fn hash1(v: &Value) -> u64 {
    match v {
        Value::Sym(s) => symbol_id(s),
        _ => hash(v, 0),
    }
}

/// Julia's `isequal`: `NaN` equals itself, `-0.0` and `0.0` differ, `missing` equals itself.
pub fn isequal(a: &Value, b: &Value) -> bool {
    if let Some(r) = crate::ints::num_eq(a, b) {
        // (no `-0.0` among them: a float equal to an integer is `isequal` to it unless it is -0.0)
        return r && !matches!((a, b), (Value::Float(x), _) | (_, Value::Float(x)) if *x == 0.0 && x.is_sign_negative());
    }
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => (x.is_nan() && y.is_nan()) || x.to_bits() == y.to_bits(),
        (Value::Int(_) | Value::Float(_) | Value::Bool(_), Value::Int(_) | Value::Float(_) | Value::Bool(_)) => {
            let neg0 = |v: &Value| matches!(v, Value::Float(x) if *x == 0.0 && x.is_sign_negative());
            a.as_f64() == b.as_f64() && neg0(a) == neg0(b)
        }
        (Value::Arr(_) | Value::Range(_), Value::Arr(_) | Value::Range(_)) => {
            let dims = |v: &Value| match v {
                Value::Arr(a) => a.dims.clone(),
                Value::Range(r) => vec![r.len()],
                _ => vec![],
            };
            let get = |v: &Value, i: usize| match v {
                Value::Arr(a) => a.get(i),
                Value::Range(r) => r.get(i),
                _ => Value::Nothing,
            };
            let d = dims(a);
            d == dims(b) && (0..d.iter().product()).all(|i| isequal(&get(a, i), &get(b, i)))
        }
        (Value::Tuple(x), Value::Tuple(y)) => x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| isequal(p, q)),
        (Value::NamedTuple(x), Value::NamedTuple(y)) => x.0 == y.0 && x.1.iter().zip(&y.1).all(|(p, q)| isequal(p, q)),
        (Value::Pair(x), Value::Pair(y)) => isequal(&x.0, &y.0) && isequal(&x.1, &y.1),
        (Value::Dict(x), Value::Dict(y)) => x.set == y.set && x.len() == y.len() && x.iter().all(|(k, v)| y.get(k).is_some_and(|w| isequal(v, w))),
        (Value::Struct(x), Value::Struct(y)) => x.def == y.def && x.fields.iter().zip(&y.fields).all(|(p, q)| isequal(p, q)),
        _ => crate::builtins::egal(a, b),
    }
}

// --------------------------------------------------------------------------------------- table

#[derive(Clone)]
pub struct Dict {
    /// A `Set`: the values are all `nothing`.
    pub set: bool,
    pub kt: Type,
    pub vt: Type,
    slots: Vec<u8>,
    keys: Vec<Value>,
    vals: Vec<Value>,
    ndel: usize,
    count: usize,
    maxprobe: usize,
}

const MAX_ALLOWED_PROBE: usize = 16;
const MAX_PROBE_SHIFT: u32 = 6;

fn table_size(n: usize) -> usize {
    if n < 16 { 16 } else { n.next_power_of_two() }
}

fn hash_index(key: &Value, size: usize) -> (usize, u8) {
    let h = hash1(key);
    ((h as usize) & (size - 1), ((h >> 57) as u8) | 0x80)
}

impl Dict {
    pub fn new(set: bool, kt: Type, vt: Type) -> Dict {
        Dict { set, kt, vt, slots: Vec::new(), keys: Vec::new(), vals: Vec::new(), ndel: 0, count: 0, maxprobe: 0 }
    }
    pub fn new_set(t: Type) -> Dict {
        Dict::new(true, t, Type::Nothing)
    }
    pub fn len(&self) -> usize {
        self.count
    }
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }
    pub fn ty(&self) -> Type {
        if self.set { Type::Param(Gen::Set, vec![Some(self.kt.clone())]) } else { Type::Param(Gen::Dict, vec![Some(self.kt.clone()), Some(self.vt.clone())]) }
    }
    pub fn iter(&self) -> impl Iterator<Item = (&Value, &Value)> {
        (0..self.slots.len()).filter(|i| self.slots[*i] & 0x80 != 0).map(|i| (&self.keys[i], &self.vals[i]))
    }
    /// The elements an iteration sees: pairs, or a set's elements.
    pub fn items(&self) -> Vec<Value> {
        self.iter().map(|(k, v)| if self.set { k.clone() } else { Value::Pair(Rc::new((k.clone(), v.clone()))) }).collect()
    }
    /// An empty one of the same type.
    pub fn empty_like(&self) -> Dict {
        Dict::new(self.set, self.kt.clone(), self.vt.clone())
    }

    fn rehash(&mut self, size: usize) {
        let size = table_size(size);
        if self.count == 0 {
            self.slots = vec![0; size];
            self.keys = vec![Value::Undef; size];
            self.vals = vec![Value::Undef; size];
            self.ndel = 0;
            self.maxprobe = 0;
            return;
        }
        let (mut slots, mut keys, mut vals) = (vec![0u8; size], vec![Value::Undef; size], vec![Value::Undef; size]);
        let mut maxprobe = 0;
        for i in 0..self.slots.len() {
            if self.slots[i] & 0x80 == 0 {
                continue;
            }
            let k = std::mem::replace(&mut self.keys[i], Value::Undef);
            let (start, _) = hash_index(&k, size);
            let mut index = start;
            while slots[index] != 0 {
                index = (index + 1) & (size - 1);
            }
            maxprobe = maxprobe.max(index.wrapping_sub(start) & (size - 1));
            slots[index] = self.slots[i];
            keys[index] = k;
            vals[index] = std::mem::replace(&mut self.vals[i], Value::Undef);
        }
        (self.slots, self.keys, self.vals) = (slots, keys, vals);
        self.ndel = 0;
        self.maxprobe = maxprobe;
    }

    pub fn sizehint(&mut self, n: usize, shrink: bool) {
        let n = n.max(self.count).min(match self.kt {
            Type::Bool => 2,
            Type::Nothing | Type::Missing => 1,
            _ => usize::MAX,
        });
        let size = table_size((3 * n).div_ceil(2));
        let old = self.slots.len();
        if !(if shrink { size == old } else { size <= old }) {
            self.rehash(size);
        }
    }

    /// Slot of `key`.
    pub fn find(&self, key: &Value) -> Option<usize> {
        if self.count == 0 {
            return None;
        }
        let size = self.slots.len();
        let (mut index, sh) = hash_index(key, size);
        for _ in 0..=self.maxprobe {
            if self.slots[index] == 0 {
                return None;
            }
            if self.slots[index] == sh && isequal(key, &self.keys[index]) {
                return Some(index);
            }
            index = (index + 1) & (size - 1);
        }
        None
    }
    pub fn get(&self, key: &Value) -> Option<&Value> {
        self.find(key).map(|i| &self.vals[i])
    }
    pub fn val_at(&self, i: usize) -> &Value {
        &self.vals[i]
    }
    pub fn val_at_mut(&mut self, i: usize) -> &mut Value {
        &mut self.vals[i]
    }

    /// The slot holding `key` (`Ok`), or where it would be inserted.
    fn find_or_free(&mut self, key: &Value) -> (Result<usize, usize>, u8) {
        let size = self.slots.len();
        if size == 0 {
            self.rehash(4);
            let (index, sh) = hash_index(key, self.slots.len());
            return (Err(index), sh);
        }
        let (mut index, sh) = hash_index(key, size);
        let mut avail = None;
        let mut iter = 0;
        loop {
            match self.slots[index] {
                0 => return (Err(avail.unwrap_or(index)), sh),
                0x7f => {
                    if avail.is_none() {
                        avail = Some(index);
                    }
                }
                s if s == sh && isequal(key, &self.keys[index]) => return (Ok(index), sh),
                _ => {}
            }
            index = (index + 1) & (size - 1);
            iter += 1;
            if iter > self.maxprobe {
                break;
            }
        }
        if let Some(a) = avail {
            return (Err(a), sh);
        }
        let max = MAX_ALLOWED_PROBE.max(size >> MAX_PROBE_SHIFT);
        while iter < max {
            if self.slots[index] & 0x80 == 0 {
                self.maxprobe = iter;
                return (Err(index), sh);
            }
            index = (index + 1) & (size - 1);
            iter += 1;
        }
        self.rehash(if self.count > 64000 { size * 2 } else { size * 4 });
        self.find_or_free(key)
    }

    /// `d[key] = v`; key and value already have the right types.
    pub fn insert(&mut self, key: Value, v: Value) {
        match self.find_or_free(&key) {
            (Ok(i), _) => {
                self.keys[i] = key;
                self.vals[i] = v;
            }
            (Err(i), sh) => {
                if self.slots[i] == 0x7f {
                    self.ndel -= 1;
                }
                self.slots[i] = sh;
                self.keys[i] = key;
                self.vals[i] = v;
                self.count += 1;
                if (self.count + self.ndel) * 3 > self.slots.len() * 2 {
                    self.rehash(if self.count > 64000 { self.count * 2 } else { (self.count * 4).max(4) });
                }
            }
        }
    }

    pub fn remove(&mut self, key: &Value) -> Option<Value> {
        let mut i = self.find(key)?;
        let size = self.slots.len();
        self.keys[i] = Value::Undef;
        let v = std::mem::replace(&mut self.vals[i], Value::Undef);
        let mut ndel = 1isize;
        if self.slots[(i + 1) & (size - 1)] == 0 {
            loop {
                ndel -= 1;
                self.slots[i] = 0;
                i = i.wrapping_sub(1) & (size - 1);
                if self.slots[i] != 0x7f {
                    break;
                }
            }
        } else {
            self.slots[i] = 0x7f;
        }
        self.ndel = (self.ndel as isize + ndel) as usize;
        self.count -= 1;
        Some(v)
    }

    pub fn clear(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = 0);
        self.keys.iter_mut().for_each(|k| *k = Value::Undef);
        self.vals.iter_mut().for_each(|k| *k = Value::Undef);
        self.ndel = 0;
        self.count = 0;
        self.maxprobe = 0;
    }
}

// ------------------------------------------------------------------------------------- Ref

/// `Ref(x)`: a shared mutable cell.
pub struct CellVal {
    pub t: Type,
    pub v: RefCell<Value>,
}

impl CellVal {
    pub fn set(&self, it: &mut Interp, v: Value) -> Result<(), Ctrl> {
        let v = convert_to(it, &self.t, v)?;
        *self.v.borrow_mut() = v;
        Ok(())
    }
}

// -------------------------------------------------------------------------------- operations

pub fn key_error_text(it: &mut Interp, k: &Value) -> Result<String, Ctrl> {
    Ok(format!("KeyError: key {} not found", crate::builtins::show_string(it, k)?))
}

/// The error for a missing key (a `KeyError` value when caught).
pub fn key_error(it: &mut Interp, k: &Value) -> Ctrl {
    let msg = match key_error_text(it, k) {
        Ok(m) => m,
        Err(c) => return c,
    };
    let value = match it.global_value("KeyError") {
        Some(Value::Type(t)) => match **t {
            Type::Struct(def) => Some(Value::Struct(Rc::new(StructVal { def, fields: vec![k.clone()] }))),
            _ => None,
        },
        _ => None,
    };
    let mut e = TuarError::new(msg, it.line);
    e.value = value;
    Ctrl::Err(Box::new(e))
}

pub fn dict_get(it: &mut Interp, d: &Dict, idx: &[Value]) -> R {
    // `d[a, b]` is `d[(a, b)]`
    let key = if let [k] = idx { k.clone() } else { Value::tuple(idx.to_vec()) };
    match d.get(&key) {
        Some(v) if !d.set => Ok(v.clone()),
        Some(_) => Err(no_method(it, "getindex", &[Value::Dict(Rc::new(d.clone())), key])),
        None if d.set => Err(no_method(it, "getindex", &[Value::Dict(Rc::new(d.clone())), key])),
        None => Err(key_error(it, &key)),
    }
}

pub fn dict_set(it: &mut Interp, d: &mut Rc<Dict>, idx: &[Value], v: Value) -> Result<(), Ctrl> {
    let key = if let [k] = idx { k.clone() } else { Value::tuple(idx.to_vec()) };
    if d.set {
        return Err(no_method(it, "setindex!", &[Value::Dict(d.clone()), v, key]));
    }
    let key = convert_key(it, d, key)?;
    let vt = d.vt.clone();
    let v = if vt == Type::Any { v } else { convert_to(it, &vt, v)? };
    Rc::make_mut(d).insert(key, v);
    Ok(())
}

fn convert_key(it: &mut Interp, d: &Dict, key: Value) -> R {
    if d.kt == Type::Any {
        return Ok(key);
    }
    let kt = d.kt.clone();
    let k = convert_to(it, &kt, key.clone())?;
    if !isequal(&k, &key) {
        let (s, t) = (crate::builtins::show_string(it, &key)?, it.types.type_name(&kt));
        return Err(it.err(format!("ArgumentError: {s} is not a valid key for type {t}")));
    }
    Ok(k)
}

fn as_pair(it: &mut Interp, v: &Value) -> Result<(Value, Value), Ctrl> {
    match v {
        Value::Pair(p) => Ok((p.0.clone(), p.1.clone())),
        Value::Tuple(t) if t.len() == 2 => Ok((t[0].clone(), t[1].clone())),
        _ => Err(it.err("ArgumentError: AbstractDict(kv): kv needs to be an iterator of 2-tuples or pairs")),
    }
}

fn type_of(v: &Value) -> Type {
    type_of_simple(v)
}

/// Fill a new dictionary from pairs. `kt`/`vt`: the declared types, if any; `sized`: the source knew
/// its length (Julia sizes the table for it, which decides the order).
fn build_dict(it: &mut Interp, items: &[Value], types: Option<(Type, Type)>, sized: bool) -> R {
    let mut ps = Vec::with_capacity(items.len());
    for x in items {
        ps.push(as_pair(it, x)?);
    }
    let uniform = |f: fn(&(Value, Value)) -> &Value| {
        let t = type_of(f(&ps[0]));
        if ps.iter().all(|p| type_of(f(p)) == t) { Some(t) } else { None }
    };
    let (kt, vt, sized) = match types {
        Some((k, v)) => (k, v, sized),
        None if ps.is_empty() => (Type::Any, Type::Any, sized),
        None => {
            let (k, v) = (uniform(|p| &p.0), uniform(|p| &p.1));
            // mixed types: Julia grows the dictionary as it goes
            let hint = sized && k.is_some() && v.is_some();
            let join = |f: fn(&(Value, Value)) -> &Value| ps.iter().map(|p| type_of(f(p))).reduce(|a, b| typejoin(&a, &b)).unwrap();
            (k.unwrap_or_else(|| join(|p| &p.0)), v.unwrap_or_else(|| join(|p| &p.1)), hint)
        }
    };
    let mut d = Dict::new(false, kt, vt);
    if sized {
        d.sizehint(ps.len(), true);
    }
    let mut d = Rc::new(d);
    for (k, v) in ps {
        dict_set(it, &mut d, &[k], v)?;
    }
    Ok(Value::Dict(d))
}

fn add_to_set(it: &mut Interp, d: &mut Rc<Dict>, x: Value) -> Result<(), Ctrl> {
    let k = convert_key(it, d, x)?;
    if d.find(&k).is_none() {
        Rc::make_mut(d).insert(k, Value::Nothing);
    }
    Ok(())
}

fn build_set(it: &mut Interp, items: &[Value], t: Option<Type>, sized: bool) -> R {
    let t = match t {
        Some(t) => t,
        None => items.iter().map(type_of).reduce(|a, b| typejoin(&a, &b)).unwrap_or(Type::Any),
    };
    let mut d = Dict::new_set(t);
    if sized && !items.is_empty() {
        d.sizehint(items.len(), false);
    }
    let mut d = Rc::new(d);
    for x in items {
        add_to_set(it, &mut d, x.clone())?;
    }
    Ok(Value::Dict(d))
}

/// `Dict(...)`, `Dict{K,V}(...)`, `Set(...)`, `Ref(x)`, `Pair(a, b)`.
pub fn construct(it: &mut Interp, g: Gen, ps: &[Option<Type>], args: &mut Vec<Value>, sized: bool) -> R {
    let p = |i: usize| ps.get(i).cloned().flatten();
    match g {
        Gen::Pair => {
            nargs(it, "Pair", args, 2, 2)?;
            let (mut b, mut a) = (args.pop().unwrap(), args.pop().unwrap());
            if let Some(t) = p(0) {
                a = convert_to(it, &t, a)?;
            }
            if let Some(t) = p(1) {
                b = convert_to(it, &t, b)?;
            }
            Ok(Value::Pair(Rc::new((a, b))))
        }
        Gen::Ptr | Gen::Cstring => {
            nargs(it, g.name(), args, 1, 1)?;
            crate::ffi::to_ptr(it, &Type::Param(g, ps.to_vec()), &args[0].clone())
        }
        Gen::Ref => {
            let t = p(0);
            let v = match (args.pop(), &t) {
                (Some(v), Some(t)) => convert_to(it, &t.clone(), v)?,
                (Some(v), None) => v,
                (None, Some(Type::Float64)) => Value::Float(0.0),
                (None, Some(Type::Int64)) => Value::Int(0),
                (None, Some(Type::Bool)) => Value::Bool(false),
                (None, Some(_)) => Value::Undef,
                (None, None) => return Err(no_method(it, "Ref", &[])),
            };
            let t = t.unwrap_or_else(|| type_of(&v));
            Ok(Value::Cell(Rc::new(CellVal { t, v: RefCell::new(v) })))
        }
        Gen::Set => {
            nargs(it, "Set", args, 0, 1)?;
            match args.pop() {
                None => Ok(Value::Dict(Rc::new(Dict::new_set(p(0).unwrap_or(Type::Any))))),
                Some(Value::Dict(d)) if d.set && p(0).is_none_or(|t| t == d.kt) => Ok(Value::Dict(d)),
                Some(v) => {
                    let items = values_of(it, &v)?;
                    let t = p(0).or_else(|| match &v {
                        Value::Arr(a) => Some(a.eltype()),
                        Value::Dict(d) if d.set => Some(d.kt.clone()),
                        Value::Str(_) => Some(Type::Char),
                        _ => None,
                    });
                    build_set(it, &items, t, sized)
                }
            }
        }
        Gen::Dict => {
            let types = match (p(0), p(1)) {
                (Some(k), Some(v)) => Some((k, v)),
                _ => None,
            };
            match &args[..] {
                [] => {
                    let (k, v) = types.unwrap_or((Type::Any, Type::Any));
                    Ok(Value::Dict(Rc::new(Dict::new(false, k, v))))
                }
                [Value::Dict(d)] if !d.set && types.as_ref().is_none_or(|(k, v)| *k == d.kt && *v == d.vt) => Ok(Value::Dict(d.clone())),
                // `Dict{K,V}(a => b)` does not size the table
                [p @ Value::Pair(_)] => {
                    let one = types.is_some();
                    build_dict(it, &[p.clone()], types, !one)
                }
                [v] => {
                    let v = v.clone();
                    let types = types.or_else(|| match &v {
                        Value::Arr(a) => match a.eltype() {
                            Type::Param(Gen::Pair, ps) => match &ps[..] {
                                [Some(k), Some(v)] => Some((k.clone(), v.clone())),
                                _ => None,
                            },
                            _ => None,
                        },
                        _ => None,
                    });
                    let items = values_of(it, &v)?;
                    build_dict(it, &items, types, sized)
                }
                many => {
                    if !many.iter().all(|x| matches!(x, Value::Pair(_))) {
                        return Err(no_method(it, "Dict", args));
                    }
                    let items = std::mem::take(args);
                    build_dict(it, &items, types, true)
                }
            }
        }
    }
}

/// `convert(Dict{K,V}, d)`
pub fn convert_dict(it: &mut Interp, ps: &[Option<Type>], d: &Rc<Dict>) -> R {
    let mut out = (**d).empty_like();
    if let Some(Some(k)) = ps.first() {
        out.kt = k.clone();
    }
    if let Some(Some(v)) = ps.get(1) {
        out.vt = v.clone();
    }
    out.sizehint(d.len(), true);
    let mut out = Rc::new(out);
    for (k, v) in d.iter() {
        if d.set {
            add_to_set(it, &mut out, k.clone())?;
        } else {
            dict_set(it, &mut out, &[k.clone()], v.clone())?;
        }
    }
    Ok(Value::Dict(out))
}

// ---------------------------------------------------------------------------------- builtins

fn b_haskey(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "haskey", a, 2, 2)?;
    Ok(Value::Bool(match (&a[0], &a[1]) {
        (Value::Dict(d), k) if !d.set => d.find(k).is_some(),
        (Value::NamedTuple(nt), Value::Sym(s)) => nt.0.contains(s),
        (Value::NamedTuple(nt), Value::Int(i)) => *i >= 1 && uz(*i) <= nt.1.len(),
        (Value::Arr(x), Value::Int(i)) => *i >= 1 && uz(*i) <= x.len(),
        (Value::Tuple(x), Value::Int(i)) => *i >= 1 && uz(*i) <= x.len(),
        _ => return Err(no_method(it, "haskey", a)),
    }))
}

/// The element `x[k]` if there is one (`get`, `get!`).
fn lookup(it: &mut Interp, name: &str, x: &Value, k: &Value) -> Result<Option<Value>, Ctrl> {
    Ok(match (x, k) {
        (Value::Dict(d), _) if !d.set => d.get(k).cloned(),
        (Value::NamedTuple(nt), Value::Sym(s)) => nt.0.iter().position(|n| n == s).map(|i| nt.1[i].clone()),
        (Value::Arr(_) | Value::Tuple(_) | Value::Range(_), _) => crate::index::getindex(x, std::slice::from_ref(k)).ok(),
        _ => return Err(no_method(it, name, &[x.clone(), k.clone()])),
    })
}

fn is_callable(v: &Value) -> bool {
    matches!(v, Value::Func(_) | Value::Closure(_) | Value::Type(_))
}

/// `get(d, k, default)`, `get(f, d, k)`
fn b_get(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "get", a, 3, 3)?;
    if is_callable(&a[0]) {
        return match lookup(it, "get", &a[1].clone(), &a[2].clone())? {
            Some(v) => Ok(v),
            None => it.call_value(&a[0].clone(), &mut Vec::new(), &[]),
        };
    }
    // an IO property (`get(io, :color, false)`), set by an IOContext
    if crate::builtins::is_io(it, &a[0]) {
        return Ok(crate::builtins::io_property(&a[0], &a[1]).unwrap_or_else(|| a.pop().unwrap()));
    }
    Ok(match lookup(it, "get", &a[0].clone(), &a[1].clone())? {
        Some(v) => v,
        None => a.pop().unwrap(),
    })
}

/// `get!(d, k, default)`; `#get!(d, f, k)` is `get!(f, d, k)` with the dictionary first (in-out).
fn b_get_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "get!", a, 3, 3)?;
    let Value::Dict(d) = &a[0] else { return Err(no_method(it, "get!", a)) };
    if let Some(v) = d.get(&a[1]) {
        return Ok(v.clone());
    }
    let (v, k) = (a.pop().unwrap(), a.pop().unwrap());
    let Value::Dict(d) = &mut a[0] else { unreachable!() };
    dict_set(it, d, std::slice::from_ref(&k), v)?;
    Ok(d.get(&k).cloned().unwrap_or(Value::Nothing))
}

fn b_get_inplace_f(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "get!", a, 3, 3)?;
    let Value::Dict(d) = &a[0] else { return Err(no_method(it, "get!", a)) };
    if let Some(v) = d.get(&a[2]) {
        return Ok(v.clone());
    }
    let f = a.remove(1);
    let v = it.call_value(&f, &mut Vec::new(), &[])?;
    a.push(v);
    b_get_inplace(it, a, kw)
}

fn b_delete(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "delete!", a, 2, 2)?;
    let k = a.pop().unwrap();
    match &mut a[0] {
        Value::Dict(d) => {
            if d.find(&k).is_some() {
                Rc::make_mut(d).remove(&k);
            }
            Ok(a[0].clone())
        }
        _ => Err(no_method(it, "delete!", &[a[0].clone(), k])),
    }
}

/// `pop!(d, k[, default])` and `pop!(s)`; arrays in builtins.rs.
pub fn pop_dict(it: &mut Interp, a: &mut Vec<Value>) -> R {
    let rest: Vec<Value> = a.drain(1..).collect();
    let Value::Dict(d) = &mut a[0] else { unreachable!() };
    if rest.is_empty() {
        let Some((k, _)) = d.iter().next().map(|(k, v)| (k.clone(), v.clone())) else {
            return Err(it.err(format!("ArgumentError: {} must be non-empty", if d.set { "set" } else { "dict" })));
        };
        let set = d.set;
        let v = Rc::make_mut(d).remove(&k).unwrap();
        return Ok(if set { k } else { Value::Pair(Rc::new((k, v))) });
    }
    let set = d.set;
    if d.find(&rest[0]).is_some() {
        let v = Rc::make_mut(d).remove(&rest[0]).unwrap();
        return Ok(if set { rest[0].clone() } else { v });
    }
    match rest.into_iter().collect::<Vec<_>>().as_slice() {
        [_, default] => Ok(default.clone()),
        [k] => Err(key_error(it, k)),
        _ => Err(it.err("MethodError: no method matching pop!")),
    }
}

pub fn push_dict(it: &mut Interp, a: &mut Vec<Value>) -> R {
    let items: Vec<Value> = a.drain(1..).collect();
    let Value::Dict(d) = &mut a[0] else { unreachable!() };
    for x in items {
        if d.set {
            add_to_set(it, d, x)?;
        } else {
            let (k, v) = as_pair(it, &x)?;
            dict_set(it, d, &[k], v)?;
        }
    }
    Ok(a[0].clone())
}

fn b_keys(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "keys", a, 1, 1)?;
    Ok(match &a[0] {
        Value::Dict(d) => typed_list(d.kt.clone(), d.iter().map(|(k, _)| k.clone()).collect()),
        Value::NamedTuple(nt) => Value::tuple(nt.0.iter().map(|s| Value::Sym(s.clone())).collect()),
        Value::Arr(_) | Value::Tuple(_) | Value::Range(_) => {
            let n = values_of(it, &a[0].clone())?.len() as i64;
            Value::Range(Rc::new(Range::int(1, 1, n)))
        }
        _ => return Err(no_method(it, "keys", a)),
    })
}

fn b_values(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "values", a, 1, 1)?;
    Ok(match &a[0] {
        Value::Dict(d) => typed_list(d.vt.clone(), d.iter().map(|(_, v)| v.clone()).collect()),
        Value::NamedTuple(nt) => Value::tuple(nt.1.clone()),
        v => v.clone(),
    })
}

fn typed_list(t: Type, v: Vec<Value>) -> Value {
    let n = v.len();
    let mut a = Array::from_values(v, vec![n]);
    if let ArrData::Any(x) = &mut a.data {
        x.t = Some(Rc::new(t.clone()));
        if n == 0 {
            match t {
                Type::Int64 => a.data = ArrData::I64(vec![]),
                Type::Float64 => a.data = ArrData::F64(vec![]),
                Type::Bool => a.data = ArrData::Bool(vec![]),
                _ => {}
            }
        }
    }
    Value::arr(a)
}

fn b_pairs(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "pairs", a, 1, 1)?;
    Ok(match &a[0] {
        Value::Dict(_) => a[0].clone(),
        Value::NamedTuple(nt) => {
            let ps: Vec<Value> = nt.0.iter().zip(&nt.1).map(|(k, v)| Value::Pair(Rc::new((Value::Sym(k.clone()), v.clone())))).collect();
            Value::arr(Array::vec_any(ps))
        }
        v => {
            let ps: Vec<Value> = values_of(it, &v.clone())?.into_iter().enumerate().map(|(i, v)| Value::Pair(Rc::new((Value::Int(i as i64 + 1), v)))).collect();
            Value::arr(Array::vec_any(ps))
        }
    })
}

/// `merge(d, others...)`, `merge(nt, others...)`
fn b_merge(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.first() {
        Some(Value::NamedTuple(nt)) => {
            let (mut names, mut vals) = (**nt).clone();
            for o in &a[1..] {
                let Value::NamedTuple(o) = o else { return Err(no_method(it, "merge", a)) };
                for (k, v) in o.0.iter().zip(&o.1) {
                    match names.iter().position(|n| n == k) {
                        Some(i) => vals[i] = v.clone(),
                        None => {
                            names.push(k.clone());
                            vals.push(v.clone());
                        }
                    }
                }
            }
            Ok(Value::NamedTuple(Rc::new((names, vals))))
        }
        Some(Value::Dict(d)) if !d.set => {
            let (mut kt, mut vt) = (d.kt.clone(), d.vt.clone());
            for o in &a[1..] {
                let Value::Dict(o) = o else { return Err(no_method(it, "merge", a)) };
                kt = promote_type(&kt, &o.kt);
                vt = promote_type(&vt, &o.vt);
            }
            let mut out = Value::Dict(Rc::new(Dict::new(false, kt, vt)));
            for o in a.iter() {
                let mut args = vec![out, o.clone()];
                b_merge_inplace(it, &mut args, &[])?;
                out = args.swap_remove(0);
            }
            Ok(out)
        }
        _ => Err(no_method(it, "merge", a)),
    }
}

fn b_merge_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let others: Vec<Value> = a.drain(1..).collect();
    let Some(Value::Dict(d)) = a.first_mut() else { return Err(no_method(it, "merge!", a)) };
    for o in others {
        match o {
            Value::Dict(o) => {
                let n = d.len() + o.len();
                Rc::make_mut(d).sizehint(n, false);
                for (k, v) in o.iter() {
                    dict_set(it, d, std::slice::from_ref(k), v.clone())?;
                }
            }
            o => {
                for x in values_of(it, &o)? {
                    let (k, v) = as_pair(it, &x)?;
                    dict_set(it, d, &[k], v)?;
                }
            }
        }
    }
    Ok(a[0].clone())
}

/// `mergewith(op, d, others...)`
fn b_mergewith(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.len() < 2 {
        return Err(no_method(it, "mergewith", a));
    }
    let f = a.remove(0);
    let (mut kt, mut vt) = (None::<Type>, None::<Type>);
    for o in a.iter() {
        let Value::Dict(o) = o else { return Err(no_method(it, "mergewith", a)) };
        kt = Some(kt.map_or(o.kt.clone(), |t| promote_type(&t, &o.kt)));
        vt = Some(vt.map_or(o.vt.clone(), |t| promote_type(&t, &o.vt)));
    }
    let mut d = Rc::new(Dict::new(false, kt.unwrap(), vt.unwrap()));
    for (i, o) in a.clone().iter().enumerate() {
        let Value::Dict(o) = o else { unreachable!() };
        if i == 0 {
            let n = o.len();
            Rc::make_mut(&mut d).sizehint(n, false);
        }
        for (k, v) in o.iter() {
            let v = match d.get(k).cloned() {
                Some(w) => it.call2(&f, w, v.clone())?,
                None => v.clone(),
            };
            dict_set(it, &mut d, std::slice::from_ref(k), v)?;
        }
    }
    Ok(Value::Dict(d))
}

pub fn promote_type(a: &Type, b: &Type) -> Type {
    match (a, b) {
        (a, b) if a == b => a.clone(),
        (Type::Float64, Type::Int64 | Type::Bool) | (Type::Int64 | Type::Bool, Type::Float64) => Type::Float64,
        (Type::Int64, Type::Bool) | (Type::Bool, Type::Int64) => Type::Int64,
        _ => typejoin(a, b),
    }
}

/// `filter(f, d)` / `filter!(f, d)`; a dictionary's function gets pairs.
pub fn filter_dict(it: &mut Interp, f: &Value, d: &Rc<Dict>) -> R {
    let mut out = d.clone();
    for (k, x) in d.iter().zip(d.items()).map(|((k, _), x)| (k.clone(), x)) {
        match it.call1(f, x)? {
            Value::Bool(true) => {}
            Value::Bool(false) => {
                Rc::make_mut(&mut out).remove(&k);
            }
            v => {
                let t = it.type_name_of(&v);
                return Err(it.err(format!("TypeError: non-boolean ({t}) used in boolean context")));
            }
        }
    }
    Ok(Value::Dict(out))
}

// --------------------------------------------------------------------------- set operations

/// The elements of a collection as an ordered list without duplicates.
pub fn unique_values(items: Vec<Value>) -> Vec<Value> {
    let mut seen = Dict::new_set(Type::Any);
    let mut out = Vec::new();
    for x in items {
        if seen.find(&x).is_none() {
            seen.insert(x.clone(), Value::Nothing);
            out.push(x);
        }
    }
    out
}

fn lookup_set(items: &[Value]) -> Dict {
    let mut d = Dict::new_set(Type::Any);
    for x in items {
        d.insert(x.clone(), Value::Nothing);
    }
    d
}

fn is_set(v: &Value) -> bool {
    matches!(v, Value::Dict(d) if d.set)
}

fn vector_of(it: &mut Interp, first: &Value, items: Vec<Value>) -> R {
    let n = items.len();
    let a = Array::from_values(items, vec![n]);
    let _ = it;
    if n == 0 {
        if let Value::Arr(x) = first {
            let mut y = (**x).clone();
            y.dims = vec![0];
            match &mut y.data {
                ArrData::F64(v) => v.clear(),
                ArrData::I64(v) => v.clear(),
                ArrData::Bool(v) => v.clear(),
                ArrData::Any(v) => v.clear(),
            }
            return Ok(Value::arr(y));
        }
    }
    Ok(Value::arr(a))
}

fn b_union(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    if a.is_empty() {
        return Err(no_method(it, "union", a));
    }
    if is_set(&a[0]) {
        let mut t: Option<Type> = None;
        let mut lists = Vec::new();
        for x in a.iter() {
            let items = values_of(it, x)?;
            let tx = match x {
                Value::Dict(d) if d.set => d.kt.clone(),
                _ => items.iter().map(type_of).reduce(|a, b| typejoin(&a, &b)).unwrap_or(Type::Any),
            };
            t = Some(t.map_or(tx.clone(), |t| promote_type(&t, &tx)));
            lists.push(items);
        }
        let mut d = Rc::new(Dict::new_set(t.unwrap()));
        for items in lists {
            let n = d.len() + items.len();
            Rc::make_mut(&mut d).sizehint(n, false);
            for x in items {
                add_to_set(it, &mut d, x)?;
            }
        }
        return Ok(Value::Dict(d));
    }
    let mut all = Vec::new();
    for x in a.iter() {
        all.extend(values_of(it, x)?);
    }
    let first = a[0].clone();
    vector_of(it, &first, unique_values(all))
}

fn b_union_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let rest: Vec<Value> = a.drain(1..).collect();
    match a.first_mut() {
        Some(Value::Dict(d)) if d.set => {
            for x in rest {
                let items = values_of(it, &x)?;
                let n = d.len() + items.len();
                Rc::make_mut(d).sizehint(n, false);
                for x in items {
                    add_to_set(it, d, x)?;
                }
            }
            Ok(a[0].clone())
        }
        Some(v) => {
            let mut args = vec![v.clone()];
            args.extend(rest);
            let r = b_union(it, &mut args, &[])?;
            a[0] = r.clone();
            Ok(r)
        }
        None => Err(no_method(it, "union!", a)),
    }
}

/// Keep the elements of the first collection that are (`keep`) or are not in all/any of the others.
fn select_elements(it: &mut Interp, name: &str, a: &[Value], keep: bool) -> R {
    if a.is_empty() {
        return Err(no_method(it, name, a));
    }
    let mut others = Vec::new();
    for x in &a[1..] {
        others.push(lookup_set(&values_of(it, x)?));
    }
    let pass = |x: &Value| if keep { others.iter().all(|o| o.find(x).is_some()) } else { !others.iter().any(|o| o.find(x).is_some()) };
    if let Value::Dict(d) = &a[0]
        && d.set
    {
        if !keep {
            let mut out = d.clone();
            for (k, _) in d.iter() {
                if !pass(k) {
                    Rc::make_mut(&mut out).remove(k);
                }
            }
            return Ok(Value::Dict(out));
        }
        // Julia walks the shorter set
        let mut out = d.empty_like();
        match &a[1..] {
            [Value::Dict(o)] if o.set && d.len() >= o.len() => o.iter().filter(|(k, _)| d.find(k).is_some()).for_each(|(k, _)| out.insert(k.clone(), Value::Nothing)),
            _ => d.iter().filter(|(k, _)| pass(k)).for_each(|(k, _)| out.insert(k.clone(), Value::Nothing)),
        }
        return Ok(Value::Dict(Rc::new(out)));
    }
    let items = values_of(it, &a[0])?;
    let out = unique_values(items.into_iter().filter(|x| pass(x)).collect());
    vector_of(it, &a[0], out)
}

fn b_intersect(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    select_elements(it, "intersect", a, true)
}
fn b_setdiff(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    select_elements(it, "setdiff", a, false)
}
fn b_setdiff_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    a[0] = select_elements(it, "setdiff!", a, false)?;
    Ok(a[0].clone())
}
fn b_intersect_inplace(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    a[0] = select_elements(it, "intersect!", a, true)?;
    Ok(a[0].clone())
}

fn b_symdiff(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "symdiff", a, 2, 2)?;
    let x = select_elements(it, "symdiff", &[a[0].clone(), a[1].clone()], false)?;
    let y = select_elements(it, "symdiff", &[a[1].clone(), a[0].clone()], false)?;
    b_union(it, &mut vec![x, y], &[])
}

fn subset(it: &mut Interp, x: &Value, y: &Value) -> Result<bool, Ctrl> {
    let o = match y {
        Value::Dict(d) if d.set => (**d).clone(),
        _ => lookup_set(&values_of(it, y)?),
    };
    Ok(values_of(it, x)?.iter().all(|k| o.find(k).is_some()))
}
fn b_issubset(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "issubset", a, 2, 2)?;
    Ok(Value::Bool(subset(it, &a[0].clone(), &a[1].clone())?))
}
fn b_issetequal(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "issetequal", a, 2, 2)?;
    Ok(Value::Bool(subset(it, &a[0].clone(), &a[1].clone())? && subset(it, &a[1].clone(), &a[0].clone())?))
}

// ------------------------------------------------------------------------------------- misc

fn b_hash(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "hash", a, 1, 2)?;
    let h = match a.get(1) {
        None => hash1(&a[0]),
        Some(Value::Fix(b, _)) => hash(&a[0], b.get() as u64),
        Some(h) => hash(&a[0], crate::builtins::to_i64(it, h)? as u64),
    };
    Ok(crate::ints::fix(h as u128, crate::value::IW::U64))
}

fn b_eltypes(it: &mut Interp, a: &mut Vec<Value>, name: &str, key: bool) -> R {
    nargs(it, name, a, 1, 1)?;
    match &a[0] {
        Value::Dict(d) if !d.set => Ok(Value::Type(Rc::new(if key { d.kt.clone() } else { d.vt.clone() }))),
        Value::Arr(x) => Ok(Value::Type(Rc::new(if key { Type::Int64 } else { x.eltype() }))),
        _ => Err(no_method(it, name, a)),
    }
}
fn b_keytype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    b_eltypes(it, a, "keytype", true)
}
fn b_valtype(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    b_eltypes(it, a, "valtype", false)
}

/// `Dict(f(x) for x in xs if p(x))`: Julia does not know the length, so it does not size the table.
fn b_dict_grow(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    construct(it, Gen::Dict, &[], a, false)
}
fn b_set_grow(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    construct(it, Gen::Set, &[], a, false)
}

fn b_sizehint(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if a.len() != 2 {
        return Err(no_method(it, "sizehint!", a));
    }
    let n = uz(crate::builtins::to_i64(it, &a[1])?.max(0));
    a.truncate(1);
    if let Value::Dict(d) = &mut a[0] {
        Rc::make_mut(d).sizehint(n, !matches!(kwarg(kw, "shrink"), Some(Value::Bool(false))));
    }
    Ok(a[0].clone())
}

/// Builtins that a program may define as functions of its own (like the standard library's
/// functions written in Tuar).
pub const SOFT: &[&str] = &[
    "haskey", "get", "get!", "delete!", "merge", "merge!", "mergewith", "union", "union!", "intersect", "intersect!", "setdiff", "setdiff!", "symdiff", "issubset", "issetequal", "hash",
    "keytype", "valtype", "sizehint!", "tuple", "convert", "coalesce", "skipmissing", "iterate", "map!", "pairs", "isdefined", "names", "gensym", "esc", "macroexpand", "supertype",
    "typejoin", "promote_type", "nameof", "hasmethod", "applicable", "invokelatest", "broadcast", "Expr", "QuoteNode", "LineNumberNode", "MIME", "Enum",
];

pub fn register(it: &mut Interp) {
    for (name, t) in [
        ("Pair", Type::Param(Gen::Pair, vec![])),
        ("Dict", Type::Param(Gen::Dict, vec![])),
        ("AbstractDict", Type::Param(Gen::Dict, vec![])),
        ("Set", Type::Param(Gen::Set, vec![])),
        ("AbstractSet", Type::Param(Gen::Set, vec![])),
        ("Ref", Type::Param(Gen::Ref, vec![])),
        ("Missing", Type::Missing),
    ] {
        it.set_global(name, Value::Type(Rc::new(t)));
    }
    it.set_global("missing", Value::Missing);
    let id = it.global_id("missing");
    it.global_const[id as usize] = true;
    for (name, f) in [
        ("haskey", b_haskey as crate::interp::Builtin),
        ("get", b_get),
        ("get!", b_get_inplace),
        ("#get!", b_get_inplace_f),
        ("delete!", b_delete),
        ("keys", b_keys),
        ("values", b_values),
        ("pairs", b_pairs),
        ("merge", b_merge),
        ("merge!", b_merge_inplace),
        ("mergewith", b_mergewith),
        ("union", b_union),
        ("∪", b_union),
        ("union!", b_union_inplace),
        ("intersect", b_intersect),
        ("∩", b_intersect),
        ("intersect!", b_intersect_inplace),
        ("setdiff", b_setdiff),
        ("setdiff!", b_setdiff_inplace),
        ("symdiff", b_symdiff),
        ("issubset", b_issubset),
        ("⊆", b_issubset),
        ("issetequal", b_issetequal),
        ("hash", b_hash),
        ("keytype", b_keytype),
        ("valtype", b_valtype),
        ("#Dict", b_dict_grow),
        ("#Set", b_set_grow),
        ("sizehint!", b_sizehint),
    ] {
        it.def_builtin(name, f);
    }
}
