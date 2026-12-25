//! `ccall` / `@ccall`, `Ptr` and `finalizer`: calling C libraries (docs/ccall.md). The builtins
//! that work on pointers and libraries are in `ffi_builtins.rs`.
//!
//! A signature is turned into [`CType`]s when the call is lowered; at run time each argument is
//! written into the registers and stack words the platform's C calling convention assigns to it,
//! and `ffi_stub.rs` makes the call. Libraries are opened by the first call that needs them.
//!
//! Values and memory: Tuar arrays are values, C writes through pointers. An array argument that is
//! a variable is therefore an in-out argument, as for a `!` function: it is made unique, C writes
//! into it, and the variable has the result. A `Ref`, and a `mutable struct`, are shared cells and
//! are updated in place.
use crate::builtins::convert_to;
use crate::ffi_stub::{CallCtx, MAX_STACK};
use crate::interp::{Ctrl, Interp, R};
use crate::lower::{LValue, Node};
use crate::value::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;

// ------------------------------------------------------------------------------- pointers

/// `Ptr{T}` or `Cstring`.
pub struct PtrVal {
    pub addr: usize,
    pub t: Type,
    /// What the pointer points into, if Tuar owns it: it stays alive as long as the pointer does.
    pub owner: Owner,
}

#[derive(Clone)]
pub enum Owner {
    None,
    /// bytes of a string, with a final NUL
    Bytes(#[allow(dead_code)] Rc<Vec<u8>>),
    /// an array; the second part is the address the pointer had at its first element. (An array
    /// that is not stored as C stores it, e.g. a `Vector{UInt8}`, gets its C form when passed.)
    Arr(Rc<Array>, usize),
}

pub fn ptr_type(t: Type) -> Type {
    Type::Param(Gen::Ptr, vec![Some(t)])
}

pub fn cstring_type() -> Type {
    Type::Param(Gen::Cstring, vec![])
}

pub fn ptr_value(addr: usize, t: Type) -> Value {
    Value::Ptr(Rc::new(PtrVal { addr, t, owner: Owner::None }))
}

/// What a pointer type points to (`Cstring`: bytes).
pub fn pointee(t: &Type) -> Type {
    match t {
        Type::Param(Gen::Ptr, ps) => ps.first().cloned().flatten().unwrap_or(Type::Nothing),
        _ => Type::Fix(IW::I8),
    }
}

/// `Ptr{T}(x)`, `convert(Ptr{T}, x)`, `Cstring(x)`: the same address as another pointer type.
pub fn to_ptr(it: &mut Interp, t: &Type, v: &Value) -> R {
    let t = if *t == Type::Param(Gen::Ptr, vec![]) { ptr_type(Type::Nothing) } else { t.clone() };
    match v {
        Value::Ptr(p) => Ok(Value::Ptr(Rc::new(PtrVal { addr: p.addr, t, owner: p.owner.clone() }))),
        Value::Int(i) => Ok(ptr_value(*i as usize, t)),
        Value::Fix(b, _) => Ok(ptr_value(b.get() as usize, t)),
        _ => {
            let (a, b) = (it.type_name_of(v), it.types.type_name(&t));
            Err(it.err(format!("MethodError: Cannot `convert` an object of type {a} to an object of type {b}")))
        }
    }
}

fn cstring_bytes(it: &Interp, s: &str) -> Result<Rc<Vec<u8>>, Ctrl> {
    if s.as_bytes().contains(&0) {
        return Err(it.err(format!("ArgumentError: embedded NULs are not allowed in C strings: {}", tuar_syntax::fmt::repr_str(s))));
    }
    let mut b = Vec::with_capacity(s.len() + 1);
    b.extend_from_slice(s.as_bytes());
    b.push(0);
    Ok(Rc::new(b))
}

/// A pointer to a NUL-terminated copy of `s`, which lives as long as the pointer.
pub fn string_ptr(it: &Interp, s: &str, t: Type) -> R {
    let b = cstring_bytes(it, s)?;
    Ok(Value::Ptr(Rc::new(PtrVal { addr: b.as_ptr() as usize, t, owner: Owner::Bytes(b) })))
}

/// The address of an array's data if it is stored as C stores it.
pub fn native_data(a: &Array) -> Option<usize> {
    match &a.data {
        ArrData::F64(v) => Some(v.as_ptr() as usize),
        ArrData::I64(v) => Some(v.as_ptr() as usize),
        ArrData::Bool(v) => Some(v.as_ptr() as usize),
        ArrData::Any(_) => None,
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    }
}

pub fn array_ptr(a: &Rc<Array>, t: Type) -> Value {
    let base = native_data(a).unwrap_or(Rc::as_ptr(a) as usize);
    Value::Ptr(Rc::new(PtrVal { addr: base, t, owner: Owner::Arr(a.clone(), base) }))
}

// ------------------------------------------------------------------------------- C types

#[derive(Clone, Debug)]
pub enum CType {
    Void,
    Bool,
    Char,
    I64,
    /// the other widths
    Int(IW),
    F32,
    F64,
    /// `Ptr{T}`, `Ref{T}` and `Cstring`: the pointer's type
    Ptr(Type),
    Struct(Rc<Layout>),
}

/// A struct or tuple passed by value or stored in memory, laid out as C lays it out.
#[derive(Debug)]
pub struct Layout {
    /// the struct's definition; `None`: a tuple
    pub def: Option<u32>,
    pub fields: Vec<(usize, CType)>,
    pub size: usize,
    pub align: usize,
}

impl CType {
    pub fn size(&self) -> usize {
        match self {
            CType::Void => 0,
            CType::Bool => 1,
            CType::Char | CType::F32 => 4,
            CType::Int(w) => w.bits() as usize / 8,
            CType::I64 | CType::F64 | CType::Ptr(_) => 8,
            CType::Struct(l) => l.size,
        }
    }
    fn align(&self) -> usize {
        match self {
            CType::Struct(l) => l.align,
            t => t.size().max(1),
        }
    }
}

fn layout(def: Option<u32>, fields: Vec<CType>) -> Layout {
    let (mut off, mut align) = (0usize, 1usize);
    let mut out = Vec::with_capacity(fields.len());
    for f in fields {
        let a = f.align();
        off = off.next_multiple_of(a);
        align = align.max(a);
        let s = f.size();
        out.push((off, f));
        off += s;
    }
    Layout { def, fields: out, size: off.next_multiple_of(align), align }
}

/// The C type a Tuar type stands for in a signature or in memory.
pub fn ctype(it: &Interp, t: &Type) -> Result<CType, String> {
    Ok(match t {
        Type::Nothing => CType::Void,
        Type::Bool => CType::Bool,
        Type::Char => CType::Char,
        Type::Int64 => CType::I64,
        Type::Fix(w) => CType::Int(*w),
        Type::Float64 => CType::F64,
        Type::Param(Gen::Ptr | Gen::Cstring, _) => CType::Ptr(t.clone()),
        Type::Param(Gen::Ref, ps) => CType::Ptr(ptr_type(ps.first().cloned().flatten().unwrap_or(Type::Nothing))),
        Type::Struct(id) | Type::StructP(id, _) if it.types.structs[*id as usize].mutable => {
            let n = &it.types.structs[*id as usize].name;
            return Err(format!("`{n}` is a mutable struct: pass it as `Ref{{{n}}}`"));
        }
        Type::Struct(_) | Type::StructP(..) => pointee_ctype(it, t)?,
        Type::Tuple(Some(ts)) => CType::Struct(Rc::new(layout(None, ts.iter().map(|t| ctype(it, t)).collect::<Result<_, _>>()?))),
        _ => return Err(format!("`{}` has no C equivalent", it.types.type_name(t))),
    })
}

/// The memory layout of what a pointer to `t` points to (unlike [`ctype`], a mutable struct has one).
pub fn pointee_ctype(it: &Interp, t: &Type) -> Result<CType, String> {
    match t {
        Type::Struct(id) | Type::StructP(id, _) => {
            let fs = it.types.structs[*id as usize].types.iter().map(|t| ctype(it, t)).collect::<Result<Vec<_>, _>>()?;
            Ok(CType::Struct(Rc::new(layout(Some(*id), fs))))
        }
        _ => ctype(it, t),
    }
}

/// A `ccall` signature.
pub struct CSig {
    pub ret: CType,
    pub args: Vec<CType>,
    /// Arguments before the variadic ones (`args.len()` if the function is not variadic).
    pub fixed: usize,
    /// The function's name, for messages.
    pub name: String,
    /// The resolved address, when the function was given by name.
    pub addr: Cell<usize>,
}

/// How the C function is given.
pub enum CTarget {
    /// `:name`
    Process(Sym),
    /// `(:name, lib)`
    Library(Sym, Node),
    /// a pointer
    Pointer(Node),
}

/// A lowered `ccall`.
pub struct CCall {
    pub target: CTarget,
    pub sig: CSig,
    pub args: Vec<Node>,
    /// The variable each argument is, if it is one.
    pub places: Vec<Option<LValue>>,
}

// ----------------------------------------------------------------------- values in memory

/// Memory made for one call. Boxes, as arguments point into it.
#[derive(Default)]
pub struct Scratch {
    bufs: Vec<Box<[u64]>>,
    strs: Vec<Rc<Vec<u8>>>,
}

impl Scratch {
    /// Zeroed memory, 8-byte aligned.
    fn alloc(&mut self, bytes: usize) -> *mut u8 {
        self.bufs.push(vec![0u64; bytes.div_ceil(8).max(1)].into_boxed_slice());
        self.bufs.last_mut().unwrap().as_mut_ptr() as *mut u8
    }
}

pub fn cannot_pass(it: &Interp, v: &Value, t: &Type) -> Ctrl {
    let (a, b) = (it.type_name_of(v), it.types.type_name(t));
    it.err(format!("MethodError: no method matching unsafe_convert(::Type{{{b}}}, ::{a}): a C value of type {b} cannot be made from it"))
}

/// Write `v` as a `ct` at `p`.
///
/// # Safety
/// `p` must be valid for writes of `ct.size()` bytes.
pub unsafe fn store(it: &mut Interp, ct: &CType, v: &Value, p: *mut u8, sc: &mut Scratch) -> Result<(), Ctrl> {
    unsafe {
        match ct {
            CType::Void => {}
            CType::Bool => {
                let v = convert_to(it, &Type::Bool, v.clone())?;
                *p = matches!(v, Value::Bool(true)) as u8;
            }
            CType::Char => {
                let Value::Char(c) = v else { return Err(cannot_pass(it, v, &Type::Char)) };
                // Julia's `Char` holds the UTF-8 bytes, leftmost first
                let mut b = [0u8; 4];
                c.encode_utf8(&mut b);
                (p as *mut u32).write_unaligned(u32::from_be_bytes(b));
            }
            CType::I64 => match convert_to(it, &Type::Int64, v.clone())? {
                Value::Int(i) => (p as *mut i64).write_unaligned(i),
                _ => return Err(cannot_pass(it, v, &Type::Int64)),
            },
            CType::Int(w) => {
                let x = match v {
                    Value::Fix(b, x) if x == w => b.get(),
                    _ => match crate::ints::to_fix(it, *w, v)? {
                        Value::Fix(b, _) => b.get(),
                        _ => return Err(cannot_pass(it, v, &Type::Fix(*w))),
                    },
                };
                std::ptr::copy_nonoverlapping(x.to_le_bytes().as_ptr(), p, w.bits() as usize / 8);
            }
            CType::F32 | CType::F64 => {
                let x = match convert_to(it, &Type::Float64, v.clone())? {
                    Value::Float(x) => x,
                    _ => return Err(cannot_pass(it, v, &Type::Float64)),
                };
                if let CType::F32 = ct { (p as *mut f32).write_unaligned(x as f32) } else { (p as *mut f64).write_unaligned(x) }
            }
            CType::Ptr(t) => {
                let a = address(it, t, v, sc)?;
                (p as *mut usize).write_unaligned(a);
            }
            CType::Struct(l) => {
                let fields = match (v, l.def) {
                    (Value::Struct(s), Some(d)) if s.def == d => s.fields.clone(),
                    (Value::MStruct(s), Some(d)) if s.borrow().def == d => s.borrow().fields.clone(),
                    (Value::Tuple(t), None) if t.len() == l.fields.len() => (**t).clone(),
                    _ => {
                        let t = l.def.map_or(Type::Tuple(None), Type::Struct);
                        return Err(cannot_pass(it, v, &t));
                    }
                };
                for ((off, f), x) in l.fields.iter().zip(&fields) {
                    store(it, f, x, p.add(*off), sc)?;
                }
            }
        }
    }
    Ok(())
}

/// Read a `ct` at `p`.
///
/// # Safety
/// `p` must be valid for reads of `ct.size()` bytes.
pub unsafe fn load(ct: &CType, p: *const u8) -> Value {
    unsafe {
        match ct {
            CType::Void => Value::Nothing,
            CType::Bool => Value::Bool(*p != 0),
            CType::Char => {
                let b = (p as *const u32).read_unaligned().to_be_bytes();
                let n = b.iter().rposition(|x| *x != 0).map_or(1, |i| i + 1);
                Value::Char(std::str::from_utf8(&b[..n]).ok().and_then(|s| s.chars().next()).unwrap_or('\u{fffd}'))
            }
            CType::I64 => Value::Int((p as *const i64).read_unaligned()),
            CType::Int(w) => {
                let mut b = [0u8; 16];
                std::ptr::copy_nonoverlapping(p, b.as_mut_ptr(), w.bits() as usize / 8);
                crate::ints::fix(u128::from_le_bytes(b), *w)
            }
            CType::F32 => Value::Float((p as *const f32).read_unaligned() as f64),
            CType::F64 => Value::Float((p as *const f64).read_unaligned()),
            CType::Ptr(t) => ptr_value((p as *const usize).read_unaligned(), t.clone()),
            CType::Struct(l) => {
                let vals: Vec<Value> = l.fields.iter().map(|(off, f)| load(f, p.add(*off))).collect();
                match l.def {
                    Some(def) => Value::Struct(Rc::new(StructVal { def, fields: vals })),
                    None => Value::tuple(vals),
                }
            }
        }
    }
}

/// Can an array with elements `e` be passed as a pointer to `t`? (The same type, as in Julia;
/// strings make a `char **`.)
pub fn elements_match(e: &Type, t: &Type) -> bool {
    let is_char = |t: &Type| matches!(t, Type::Fix(IW::I8 | IW::U8));
    let is_cstr = |t: &Type| match t {
        Type::Param(Gen::Cstring, _) => true,
        Type::Param(Gen::Ptr, ps) => matches!(ps.first(), Some(Some(p)) if is_char(p)),
        _ => false,
    };
    let is_ptr = |t: &Type| matches!(t, Type::Param(Gen::Ptr | Gen::Cstring, _));
    e == t
        || *t == Type::Nothing
        || (is_char(e) && is_char(t))
        || ((*e == Type::String || is_cstr(e)) && is_cstr(t))
        || (is_ptr(e) && *t == ptr_type(Type::Nothing))
}

/// The C form of an array that is stored as Tuar values, and its elements' type.
fn materialize(it: &mut Interp, a: &Array, t: &Type, sc: &mut Scratch) -> Result<(*mut u8, CType), Ctrl> {
    let ArrData::Any(d) = &a.data else { unreachable!("stored as C stores it") };
    let e = a.eltype();
    let et = if *t == Type::Nothing || !elements_match(&e, t) { e } else { t.clone() };
    let ct = pointee_ctype(it, &et).map_err(|m| it.err(format!("ccall: {m}")))?;
    let size = ct.size();
    let p = sc.alloc(size * d.v.len());
    for (i, x) in d.v.iter().enumerate() {
        // (elements of `Vector{T}(undef, n)` that were never set stay zero)
        if !matches!(x, Value::Undef) {
            unsafe { store(it, &ct, x, p.add(i * size), sc)? };
        }
    }
    Ok((p, ct))
}

/// The address to pass for `v` where C expects a `t` (`Ptr{T}`, `Cstring`).
fn address(it: &mut Interp, t: &Type, v: &Value, sc: &mut Scratch) -> Result<usize, Ctrl> {
    let to = pointee(t);
    let is_cstring = matches!(t, Type::Param(Gen::Cstring, _));
    match v {
        Value::Ptr(p) => match &p.owner {
            Owner::Arr(a, base) if native_data(a).is_none() => {
                let (q, _) = materialize(it, a, &to, sc)?;
                Ok(q as usize + p.addr.wrapping_sub(*base))
            }
            _ => Ok(p.addr),
        },
        Value::Str(s) if is_cstring || matches!(to, Type::Fix(IW::I8 | IW::U8) | Type::Nothing) => {
            let b = cstring_bytes(it, s)?;
            let a = b.as_ptr() as usize;
            sc.strs.push(b);
            Ok(a)
        }
        Value::Sym(s) if is_cstring => address(it, t, &Value::str(s), sc),
        Value::Arr(a) if !is_cstring && elements_match(&a.eltype(), &to) => match native_data(a) {
            Some(p) => Ok(p),
            None => Ok(materialize(it, a, &to, sc)?.0 as usize),
        },
        // `Base.unsafe_convert(::Type{Ptr{T}}, x::MyHandle)`
        Value::Struct(_) | Value::MStruct(_) => {
            let tv = Value::Type(Rc::new(t.clone()));
            let c = it.call_global("cconvert", &mut vec![tv.clone(), v.clone()])?;
            match it.call_global("unsafe_convert", &mut vec![tv, c])? {
                q @ Value::Ptr(_) => address(it, t, &q, sc),
                _ => Err(cannot_pass(it, v, t)),
            }
        }
        _ => Err(cannot_pass(it, v, t)),
    }
}

// --------------------------------------------------------------------- calling conventions

/// Assigns argument words to registers and stack.
struct Placer {
    ctx: CallCtx,
    stack: Vec<u8>,
    ni: usize,
    nf: usize,
}

const WIN: bool = cfg!(windows);
const ARM: bool = cfg!(target_arch = "aarch64");
const APPLE_ARM: bool = cfg!(all(target_arch = "aarch64", target_vendor = "apple"));
const INT_REGS: usize = if ARM { 8 } else { 6 };

/// The class of each 8-byte part of a small struct: is it all floating point?
fn eightbytes(l: &Layout) -> Vec<bool> {
    fn walk(l: &Layout, base: usize, out: &mut [bool]) {
        for (off, f) in &l.fields {
            match f {
                CType::Struct(m) => walk(m, base + off, out),
                CType::F32 | CType::F64 | CType::Void => {}
                _ => out[(base + off) / 8] = false,
            }
        }
    }
    let mut out = vec![true; l.size.div_ceil(8)];
    walk(l, 0, &mut out);
    out
}

/// AArch64's homogeneous floating-point aggregates: how many floats (up to four, all of one
/// type), and their size.
fn hfa(l: &Layout) -> Option<(usize, usize)> {
    fn walk(l: &Layout, sizes: &mut Vec<usize>) -> bool {
        l.fields.iter().all(|(_, f)| match f {
            CType::Struct(m) => walk(m, sizes),
            CType::F32 | CType::F64 => {
                sizes.push(f.size());
                true
            }
            _ => false,
        })
    }
    let mut s = Vec::new();
    (walk(l, &mut s) && (1..=4).contains(&s.len()) && s.iter().all(|x| *x == s[0])).then(|| (s.len(), s[0]))
}

/// Is a struct returned through a pointer the caller passes?
fn returned_in_memory(l: &Layout) -> bool {
    if WIN { !matches!(l.size, 1 | 2 | 4 | 8) } else { l.size > 16 && !(ARM && hfa(l).is_some()) }
}

impl Placer {
    fn on_stack(&mut self, bytes: &[u8], align: usize) {
        let align = if APPLE_ARM { align } else { 8 };
        self.stack.resize(self.stack.len().next_multiple_of(align), 0);
        self.stack.extend_from_slice(bytes);
        if !APPLE_ARM {
            self.stack.resize(self.stack.len().next_multiple_of(8), 0);
        }
    }
    fn int(&mut self, x: u64, size: usize) {
        if WIN {
            return self.positional(x);
        }
        if self.ni < INT_REGS {
            self.ctx.ints[self.ni] = x;
            self.ni += 1;
        } else {
            self.on_stack(&x.to_le_bytes()[..if APPLE_ARM { size } else { 8 }], size);
        }
    }
    fn float(&mut self, x: u64, size: usize) {
        if WIN {
            return self.positional(x);
        }
        if self.nf < 8 {
            self.ctx.fps[self.nf] = x;
            self.nf += 1;
        } else {
            self.on_stack(&x.to_le_bytes()[..if APPLE_ARM { size } else { 8 }], size);
        }
    }
    /// Windows: the k-th argument goes in the k-th register of its kind. Loading both kinds also
    /// gives variadic functions what they expect.
    fn positional(&mut self, x: u64) {
        if self.ni < 4 {
            self.ctx.ints[self.ni] = x;
            self.ctx.fps[self.ni] = x;
            self.ni += 1;
        } else {
            self.on_stack(&x.to_le_bytes(), 8);
        }
    }
    /// A struct by value.
    ///
    /// # Safety
    /// `p`: its bytes, padded to 8, which outlive the call.
    unsafe fn aggregate(&mut self, l: &Layout, p: *const u8) {
        let word = |k: usize| unsafe { (p as *const u64).add(k).read() };
        let bytes = |n: usize| unsafe { std::slice::from_raw_parts(p, n) };
        if WIN {
            return self.positional(if returned_in_memory(l) { p as u64 } else { word(0) });
        }
        let n = l.size.div_ceil(8);
        if ARM {
            if let Some((n, s)) = hfa(l) {
                if self.nf + n <= 8 {
                    for k in 0..n {
                        let mut b = [0u8; 8];
                        b[..s].copy_from_slice(&bytes(n * s)[k * s..(k + 1) * s]);
                        self.float(u64::from_le_bytes(b), s);
                    }
                } else {
                    self.nf = 8;
                    self.on_stack(bytes(l.size), l.align);
                }
            } else if l.size > 16 {
                self.int(p as u64, 8);
            } else if self.ni + n <= 8 {
                (0..n).for_each(|k| self.int(word(k), 8));
            } else {
                self.ni = 8;
                self.on_stack(bytes(8 * n), 8);
            }
            return;
        }
        // System V: in registers if it is small and all of it fits
        let cls = eightbytes(l);
        let nf = cls.iter().filter(|f| **f).count();
        if l.size <= 16 && self.ni + n - nf <= INT_REGS && self.nf + nf <= 8 {
            for (k, f) in cls.iter().enumerate() {
                if *f { self.float(word(k), 8) } else { self.int(word(k), 8) }
            }
        } else {
            self.on_stack(bytes(8 * n), 8);
        }
    }
}

/// Sign-extended to 64 bits (compilers expect narrow arguments extended; `store` left zeros).
fn extend(raw: u64, ct: &CType) -> u64 {
    match ct {
        CType::Int(IW::I8) => raw as i8 as i64 as u64,
        CType::Int(IW::I16) => raw as i16 as i64 as u64,
        CType::Int(IW::I32) => raw as i32 as i64 as u64,
        _ => raw,
    }
}

// --------------------------------------------------------------------------------- calling

/// A `Ref`, `mutable struct` or array given to C in memory of its own, to read back if C changed it.
struct WriteBack {
    arg: usize,
    p: *mut u8,
    ct: CType,
    n: usize,
    before: Vec<u8>,
}

impl WriteBack {
    fn new(arg: usize, p: *mut u8, ct: CType, n: usize) -> WriteBack {
        let before = unsafe { std::slice::from_raw_parts(p, n * ct.size()) }.to_vec();
        WriteBack { arg, p, ct, n, before }
    }

    fn apply(&self, it: &mut Interp, v: &mut Value) -> Result<(), Ctrl> {
        let size = self.ct.size();
        let now = unsafe { std::slice::from_raw_parts(self.p, size * self.n) };
        if now == &self.before[..] {
            return Ok(());
        }
        let at = |i: usize| unsafe { load(&self.ct, self.p.add(i * size)) };
        match v {
            Value::Cell(c) => crate::dict::cell_set(it, &c.clone(), at(0))?,
            Value::MStruct(s) => {
                if let Value::Struct(x) = at(0) {
                    s.borrow_mut().fields = x.fields.clone();
                }
            }
            Value::Arr(a) => {
                if let ArrData::Any(d) = &mut Rc::make_mut(a).data {
                    for i in 0..self.n {
                        let r = i * size..(i + 1) * size;
                        if now[r.clone()] != self.before[r] {
                            d.v[i] = at(i);
                        }
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Evaluate a `ccall`.
pub fn call(it: &mut Interp, c: &CCall) -> R {
    let f = resolve(it, &c.target, &c.sig)?;
    let mut vals = Vec::with_capacity(c.args.len());
    for a in &c.args {
        vals.push(it.eval(a)?);
    }
    // variables holding arrays that C gets a pointer into: in-out (see the module's head)
    let mut taken: Vec<(usize, LValue)> = Vec::new();
    let mut alias: Vec<(usize, usize)> = Vec::new();
    for (k, pl) in c.places.iter().enumerate() {
        if let (Some(lv), Value::Arr(_), CType::Ptr(_)) = (pl, &vals[k], &c.sig.args[k]) {
            vals[k] = Value::Nothing;
            if let Some((j, _)) = taken.iter().find(|(_, l)| l == lv) {
                alias.push((k, *j));
            } else {
                vals[k] = it.take_place(*lv)?;
                taken.push((k, *lv));
            }
        }
    }
    let r = call_with(it, f, &c.sig, &mut vals, &alias);
    for (k, lv) in taken {
        *it.lv_slot(lv) = std::mem::replace(&mut vals[k], Value::Nothing);
    }
    r
}

fn call_with(it: &mut Interp, f: usize, sig: &CSig, vals: &mut [Value], alias: &[(usize, usize)]) -> R {
    let mut sc = Scratch::default();
    let mut wb: Vec<WriteBack> = Vec::new();
    let mut pl = Placer { ctx: CallCtx::default(), stack: Vec::new(), ni: 0, nf: 0 };
    // a large returned struct: memory for it, passed first
    let mut ret_mem = std::ptr::null_mut();
    if let CType::Struct(l) = &sig.ret {
        ret_mem = sc.alloc(l.size.max(32));
        if returned_in_memory(l) {
            if ARM { pl.ctx.x8 = ret_mem as u64 } else { pl.int(ret_mem as u64, 8) }
        }
    }
    let mut addrs = vec![0usize; vals.len()];
    for (k, ct) in sig.args.iter().enumerate() {
        if k == sig.fixed && APPLE_ARM {
            // Apple passes variadic arguments on the stack
            (pl.ni, pl.nf) = (8, 8);
        }
        match ct {
            CType::Ptr(t) => {
                addrs[k] = match alias.iter().find(|(i, _)| *i == k) {
                    Some((_, j)) => addrs[*j],
                    None => pointer_arg(it, k, t, &mut vals[k], &mut sc, &mut wb)?,
                };
                pl.int(addrs[k] as u64, 8);
            }
            CType::Struct(l) => {
                let p = sc.alloc(l.size);
                unsafe {
                    store(it, ct, &vals[k], p, &mut sc)?;
                    pl.aggregate(l, p);
                }
            }
            CType::Void => return Err(it.err("ccall: an argument cannot be `Cvoid`")),
            CType::Int(IW::I128 | IW::U128) => return Err(it.err("ccall: 128-bit integer arguments are not supported")),
            _ => {
                let mut b = 0u64;
                unsafe { store(it, ct, &vals[k], &mut b as *mut u64 as *mut u8, &mut sc)? };
                let size = if k >= sig.fixed { 8 } else { ct.size() };
                if matches!(ct, CType::F32 | CType::F64) { pl.float(b, size) } else { pl.int(extend(b, ct), size) }
            }
        }
    }
    pl.stack.resize(pl.stack.len().next_multiple_of(16), 0);
    if pl.stack.len() > MAX_STACK {
        return Err(it.err(format!("ccall: the arguments of `{}` take more than {MAX_STACK} bytes of stack", sig.name)));
    }
    // (8-byte aligned memory for the stub's word copies)
    let words: Vec<u64> = pl.stack.chunks_exact(8).map(|c| u64::from_le_bytes(c.try_into().unwrap())).collect();
    pl.ctx.stack = words.as_ptr() as usize;
    pl.ctx.nstack = pl.stack.len();
    // C code may print: what Tuar printed before comes first
    if matches!(sig.name.as_str(), "printf" | "puts" | "putchar" | "fflush" | "system") {
        it.flush_out();
    }
    unsafe { crate::ffi_stub::invoke(f, &mut pl.ctx) };
    for w in wb {
        w.apply(it, &mut vals[w.arg])?;
    }
    Ok(unsafe { returned(&sig.ret, &pl.ctx, ret_mem) })
}

/// The value a call returned: in registers, or (a struct) in `mem`.
///
/// # Safety
/// `mem` must have room for a returned struct.
unsafe fn returned(ret: &CType, ctx: &CallCtx, mem: *mut u8) -> Value {
    unsafe {
        match ret {
            CType::Void => Value::Nothing,
            CType::F32 | CType::F64 => load(ret, ctx.ret_f.as_ptr() as *const u8),
            CType::Struct(l) => {
                if !returned_in_memory(l) {
                    let q = mem as *mut u64;
                    if WIN {
                        *q = ctx.ret_i[0];
                    } else if let (true, Some((n, s))) = (ARM, hfa(l)) {
                        for k in 0..n {
                            std::ptr::copy_nonoverlapping(&ctx.ret_f[k] as *const u64 as *const u8, mem.add(k * s), s);
                        }
                    } else {
                        let (mut ints, mut floats) = (ctx.ret_i.iter(), ctx.ret_f.iter());
                        for (k, fl) in eightbytes(l).into_iter().enumerate() {
                            *q.add(k) = *if fl && !ARM { floats.next() } else { ints.next() }.unwrap();
                        }
                    }
                }
                load(ret, mem)
            }
            t => load(t, ctx.ret_i.as_ptr() as *const u8),
        }
    }
}

/// The address passed for argument `k`, whose memory C may write into.
fn pointer_arg(it: &mut Interp, k: usize, t: &Type, v: &mut Value, sc: &mut Scratch, wb: &mut Vec<WriteBack>) -> Result<usize, Ctrl> {
    let to = pointee(t);
    let is_cstring = matches!(t, Type::Param(Gen::Cstring, _));
    let no_c = |it: &Interp, m: String| it.err(format!("ccall: {m}"));
    match v {
        Value::Cell(c) if !is_cstring => {
            let et = if to == Type::Nothing { crate::value::cell_type(c) } else { to };
            let ct = pointee_ctype(it, &et).map_err(|m| no_c(it, m))?;
            let p = sc.alloc(ct.size());
            let x = crate::value::cell_get(c);
            if !matches!(x, Value::Undef) {
                unsafe { store(it, &ct, &x, p, sc)? };
            }
            wb.push(WriteBack::new(k, p, ct, 1));
            Ok(p as usize)
        }
        Value::MStruct(s) if matches!(to, Type::Struct(d) | Type::StructP(d, _) if d == s.borrow().def) => {
            let ct = pointee_ctype(it, &to).map_err(|m| no_c(it, m))?;
            let p = sc.alloc(ct.size());
            unsafe { store(it, &ct, v, p, sc)? };
            wb.push(WriteBack::new(k, p, ct, 1));
            Ok(p as usize)
        }
        Value::Arr(a) if !is_cstring && elements_match(&a.eltype(), &to) => {
            if native_data(a).is_some() {
                // unique: C may write into it, and other variables hold values of their own
                return Ok(native_data(Rc::make_mut(a)).unwrap());
            }
            let (p, ct) = materialize(it, a, &to, sc)?;
            // (pointers C stores into an array of strings are not read back)
            if !matches!(ct, CType::Ptr(_)) || a.eltype() != Type::String {
                wb.push(WriteBack::new(k, p, ct, a.len()));
            }
            Ok(p as usize)
        }
        // a plain value where C wants a pointer to one: `Ref{Cint}` given `3`
        Value::Int(_) | Value::Float(_) | Value::Fix(..) | Value::Bool(_) if !is_cstring && to != Type::Nothing => {
            let ct = ctype(it, &to).map_err(|m| no_c(it, m))?;
            let p = sc.alloc(ct.size());
            unsafe { store(it, &ct, v, p, sc)? };
            Ok(p as usize)
        }
        v => address(it, t, v, sc),
    }
}

// ------------------------------------------------------------------------------- libraries

thread_local! {
    /// Open libraries, by the name they were asked for.
    static LIBS: RefCell<HashMap<String, usize>> = RefCell::new(HashMap::new());
    /// The JLLs (`jll.rs`) whose libraries a library needs, opened before it.
    static NEEDS: RefCell<HashMap<String, Vec<String>>> = RefCell::new(HashMap::new());
}

/// `lib` needs the libraries of these JLLs.
pub fn add_library_needs(lib: &str, jlls: Vec<String>) {
    NEEDS.with(|n| n.borrow_mut().insert(lib.to_string(), jlls));
}

pub fn open_library(name: &str) -> Result<usize, String> {
    if let Some(h) = LIBS.with(|l| l.borrow().get(name).copied()) {
        return Ok(h);
    }
    let needs = NEEDS.with(|n| n.borrow().get(name).cloned());
    for lib in needs.unwrap_or_default().iter().flat_map(|j| crate::jll::libraries(j)) {
        open_library(&lib)?;
    }
    let mut r = crate::dl::Lib::open(std::path::Path::new(name));
    // `"libm"`: with the platform's extension
    if r.is_err() && !name.contains(['/', '\\']) && !name.ends_with(crate::dl::DLEXT) {
        for n in [format!("{name}.{}", crate::dl::DLEXT), format!("{name}.so.6")] {
            if let Ok(l) = crate::dl::Lib::open(std::path::Path::new(&n)) {
                r = Ok(l);
                break;
            }
        }
    }
    let h = r.map_err(|m| m + &crate::jll::missing_note(name))?.handle();
    LIBS.with(|l| l.borrow_mut().insert(name.to_string(), h));
    Ok(h)
}

/// Close library `h`.
pub fn close_library(h: usize) {
    LIBS.with(|l| l.borrow_mut().retain(|_, x| *x != h));
    unsafe { crate::dl::Lib::from_handle(h) }.close();
}

pub fn library_sym(h: usize, name: &str) -> Option<usize> {
    let l = unsafe { crate::dl::Lib::from_handle(h) };
    l.sym(name).map(|p| p as usize)
}

/// `jl_generating_output`: Tuar never precompiles (PrecompileTools asks).
extern "C" fn jl_zero() -> i32 {
    0
}

/// The function's address (kept in `sig` if it was given by name).
fn resolve(it: &mut Interp, target: &CTarget, sig: &CSig) -> Result<usize, Ctrl> {
    if !crate::ffi_stub::SUPPORTED {
        return Err(it.err("ccall is not supported on this platform"));
    }
    if sig.addr.get() != 0 {
        return Ok(sig.addr.get());
    }
    let a = match target {
        CTarget::Process(s) => match &**s {
            "jl_generating_output" => jl_zero as *const () as usize,
            s if s.starts_with("jl_") => return Err(it.err(format!("ccall: `{s}` is part of Julia's runtime, which Tuar does not have"))),
            s => match crate::dl::process_sym(s) {
                Some(p) => p as usize,
                None => return Err(it.err(format!("could not load symbol \"{s}\" from the program or the C library"))),
            },
        },
        CTarget::Library(s, lib) => {
            let lib = match it.eval(lib)? {
                Value::Str(l) => l.to_string(),
                Value::Sym(l) => l.to_string(),
                v => {
                    let t = it.type_name_of(&v);
                    return Err(it.err(format!("TypeError: in ccall: expected a library name (a String), got a value of type {t}")));
                }
            };
            let h = open_library(&lib).map_err(|m| it.err(format!("could not load library \"{lib}\"\n{m}")))?;
            match library_sym(h, s) {
                Some(p) => p,
                None => return Err(it.err(format!("could not load symbol \"{s}\" from \"{lib}\""))),
            }
        }
        // (not kept: it may be another pointer next time)
        CTarget::Pointer(p) => {
            return match it.eval(p)? {
                Value::Ptr(p) if p.addr != 0 => Ok(p.addr),
                Value::Ptr(_) => Err(it.err("ArgumentError: ccall: the function pointer is C_NULL")),
                v => {
                    let t = it.type_name_of(&v);
                    Err(it.err(format!("TypeError: in ccall: first argument not a pointer or valid constant expression, got a value of type {t}")))
                }
            };
        }
    };
    sig.addr.set(a);
    Ok(a)
}

// ------------------------------------------------------------------------------ finalizers

/// Objects with a finalizer, and it. Tuar has no garbage collector to notice that an object is
/// unreachable: it is when only this list holds it, which is checked when the list has grown (so
/// each registration costs O(1) on average), by `GC.gc()`, and when the program ends.
#[derive(Default)]
pub struct Finalizers {
    list: Vec<(Value, Value)>,
    next: usize,
}

const FIRST_SWEEP: usize = 16;

/// Run the finalizers of objects nothing else refers to; `all`: of every object (at exit).
pub fn run_finalizers(it: &mut Interp, all: bool) {
    let list = std::mem::take(&mut it.finalizers.list);
    let (due, keep): (Vec<_>, Vec<_>) = list.into_iter().partition(|(x, _)| all || matches!(x, Value::MStruct(m) if Rc::strong_count(m) == 1));
    it.finalizers.next = (2 * keep.len()).max(FIRST_SWEEP);
    it.finalizers.list = keep;
    for (x, f) in due {
        // Julia reports an error in a finalizer and goes on
        if let Err(Ctrl::Err(e)) = it.call1(&f, x) {
            eprintln!("error in running finalizer: {}", e.msg);
        }
    }
}

pub fn add_finalizer(it: &mut Interp, x: Value, f: Value) {
    if it.finalizers.list.len() >= it.finalizers.next.max(FIRST_SWEEP) {
        run_finalizers(it, false);
    }
    it.finalizers.list.push((x, f));
}

/// Take the finalizers of `x` off the list, to run them now.
pub fn take_finalizers(it: &mut Interp, x: &Value) -> Vec<Value> {
    let list = std::mem::take(&mut it.finalizers.list);
    let same = |y: &Value| matches!((x, y), (Value::MStruct(a), Value::MStruct(b)) if Rc::ptr_eq(a, b));
    let (due, keep): (Vec<_>, Vec<_>) = list.into_iter().partition(|(y, _)| same(y));
    it.finalizers.list = keep;
    due.into_iter().map(|(_, f)| f).collect()
}
