//! The interop wire format: Tuar values as bytes, shared by every bridge (Tuar ⇄ Julia, Tuar ⇄ R, Tuar
//! embedded in a host). Specification: docs/interop.md. Little-endian, unaligned.
use crate::handles;
use tuar_vm::foreign::{Foreign, RT_J};
use tuar_vm::interp::{Ctrl, Interp};
use tuar_vm::value::{ArrData, Array, Range, StructVal, Sym, Type, Value};
use std::rc::Rc;

pub const VERSION: u32 = 1;

pub mod tag {
    pub const NOTHING: u8 = 0;
    pub const BOOL: u8 = 1;
    pub const INT: u8 = 2;
    pub const FLOAT: u8 = 3;
    pub const STRING: u8 = 4;
    pub const SYMBOL: u8 = 5;
    pub const CHAR: u8 = 6;
    pub const ARRAY: u8 = 7;
    pub const TUPLE: u8 = 8;
    pub const NAMEDTUPLE: u8 = 9;
    pub const HANDLE: u8 = 10;
    pub const DATAFRAME: u8 = 11;
    pub const RANGE: u8 = 12;
    pub const MISSING: u8 = 13;
}

/// Element types of `ARRAY`.
pub mod elt {
    pub const ANY: u8 = 0;
    pub const BOOL: u8 = 1;
    pub const INT: u8 = 2;
    pub const FLOAT: u8 = 3;
    pub const STRING: u8 = 4;
}

/// Request operations (the first byte of a request) and flags (the second).
pub mod op {
    pub const EVAL: u8 = 1;
    pub const CALL: u8 = 2;
    pub const GETPROP: u8 = 3;
    pub const SHOW: u8 = 4;
    pub const RELEASE: u8 = 5;
    pub const ASSIGN: u8 = 6;
    pub const PROPNAMES: u8 = 7;
    /// Return the result as a handle, unconverted.
    pub const F_HANDLE: u8 = 1;
    /// `EVAL`: display the result (unless the code ends with `;`) and return nothing.
    pub const F_DISPLAY: u8 = 2;
}

pub const OK: u8 = 0;
pub const ERR: u8 = 1;

/// Handle flag: the object is callable.
pub const H_CALLABLE: u8 = 1;

// ----------------------------------------------------------------------------------- writing

#[derive(Default)]
pub struct Writer {
    pub buf: Vec<u8>,
}

impl Writer {
    pub fn new() -> Writer {
        Writer { buf: Vec::with_capacity(64) }
    }
    pub fn u8(&mut self, x: u8) {
        self.buf.push(x);
    }
    pub fn u32(&mut self, x: u32) {
        self.buf.extend_from_slice(&x.to_le_bytes());
    }
    pub fn u64(&mut self, x: u64) {
        self.buf.extend_from_slice(&x.to_le_bytes());
    }
    pub fn i64(&mut self, x: i64) {
        self.buf.extend_from_slice(&x.to_le_bytes());
    }
    pub fn f64(&mut self, x: f64) {
        self.buf.extend_from_slice(&x.to_le_bytes());
    }
    pub fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.buf.extend_from_slice(s.as_bytes());
    }
    pub fn string_value(&mut self, s: &str) {
        self.u8(tag::STRING);
        self.str(s);
    }
    pub fn handle(&mut self, owner: u8, id: u64, callable: bool, type_name: &str) {
        self.u8(tag::HANDLE);
        self.u8(owner);
        self.u64(id);
        self.u8(if callable { H_CALLABLE } else { 0 });
        self.str(type_name);
    }
}

// ----------------------------------------------------------------------------------- reading

pub struct Reader<'a> {
    b: &'a [u8],
    pub pos: usize,
}

type RResult<T> = Result<T, String>;

impl<'a> Reader<'a> {
    pub fn new(b: &'a [u8]) -> Reader<'a> {
        Reader { b, pos: 0 }
    }
    fn take(&mut self, n: usize) -> RResult<&'a [u8]> {
        if self.pos + n > self.b.len() {
            return Err("interop: truncated message".into());
        }
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    pub fn u8(&mut self) -> RResult<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> RResult<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    pub fn u64(&mut self) -> RResult<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn i64(&mut self) -> RResult<i64> {
        Ok(i64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn f64(&mut self) -> RResult<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    pub fn len(&mut self) -> RResult<usize> {
        let n = self.u64()?;
        if n > (self.b.len() - self.pos.min(self.b.len())) as u64 * 8 + 64 {
            // every element takes at least one bit of the message; catches corrupt lengths
            return Err(format!("interop: bad length {n}"));
        }
        Ok(n as usize)
    }
    pub fn str(&mut self) -> RResult<&'a str> {
        let n = self.len()?;
        std::str::from_utf8(self.take(n)?).map_err(|_| "interop: string is not valid UTF-8".to_string())
    }
    pub fn at_end(&self) -> bool {
        self.pos >= self.b.len()
    }
}

// ---------------------------------------------------------------------------- Tuar -> wire

/// Is struct `def` Tuar's DataFrame (`_names`, `_cols`, `_miss`)?
fn is_dataframe(it: &Interp, def: u32) -> bool {
    let d = &it.types.structs[def as usize];
    &*d.name == "DataFrame" && d.fields.len() == 3 && &*d.fields[0] == "_names" && &*d.fields[1] == "_cols" && &*d.fields[2] == "_miss"
}

/// Encode `v` for runtime `dest`. Values without a counterpart there (structs, functions, ...)
/// become handles into Tuar's table; `dest`'s own objects go back as their handles.
pub fn encode(it: &Interp, w: &mut Writer, v: &Value, dest: u8) {
    match v {
        Value::Nothing | Value::Undef => w.u8(tag::NOTHING),
        Value::Missing => w.u8(tag::MISSING),
        // (an array on the GPU goes as an ordinary one)
        Value::Gpu(a) => match tuar_vm::gpu::host(a) {
            Ok(a) => encode(it, w, &Value::Arr(Rc::new(a)), dest),
            Err(_) => w.u8(tag::NOTHING),
        },
        // (a pair goes as a tuple)
        Value::Pair(p) => {
            w.u8(tag::TUPLE);
            w.u64(2);
            encode(it, w, &p.0, dest);
            encode(it, w, &p.1, dest);
        }
        Value::Bool(b) => {
            w.u8(tag::BOOL);
            w.u8(*b as u8);
        }
        Value::Int(i) => {
            w.u8(tag::INT);
            w.i64(*i);
        }
        Value::Float(x) => {
            w.u8(tag::FLOAT);
            w.f64(*x);
        }
        Value::Char(c) => {
            w.u8(tag::CHAR);
            w.u32(*c as u32);
        }
        Value::Str(s) => w.string_value(s),
        Value::Sym(s) => {
            w.u8(tag::SYMBOL);
            w.str(s);
        }
        Value::Arr(a) | Value::SArr(a) => encode_array(it, w, a, dest),
        Value::Tuple(t) => {
            w.u8(tag::TUPLE);
            w.u64(t.len() as u64);
            for x in t.iter() {
                encode(it, w, x, dest);
            }
        }
        Value::NamedTuple(nt) => {
            w.u8(tag::NAMEDTUPLE);
            w.u64(nt.0.len() as u64);
            for k in &nt.0 {
                w.str(k);
            }
            for x in &nt.1 {
                encode(it, w, x, dest);
            }
        }
        Value::Range(r) => match **r {
            Range::Int { start, step, stop } => {
                w.u8(tag::RANGE);
                w.i64(start);
                w.i64(step);
                w.i64(stop);
            }
            Range::Float { .. } => {
                let xs: Vec<f64> = (0..r.len()).map(|i| r.get(i).as_f64().unwrap()).collect();
                encode_array(it, w, &Array::vec_f64(xs), dest);
            }
        },
        Value::Struct(s) if is_dataframe(it, s.def) => encode_dataframe(it, w, s, dest),
        Value::Foreign(f) if f.rt == dest => w.handle(f.rt, f.id, f.callable, &f.type_name),
        // (the fixed-size integers other than Int64, BigInt and BigFloat have no wire form yet: handles)
        Value::Struct(_) | Value::MStruct(_) | Value::Func(_) | Value::Closure(_) | Value::Type(_) | Value::Val(_) | Value::Foreign(_) | Value::Dict(_) | Value::Cell(_) | Value::Ptr(_) | Value::Fix(..) | Value::BigInt(_) | Value::BigFloat(_) => encode_handle(it, w, v),
    }
}

/// `v` as a handle into Tuar's table, whatever it is.
pub fn encode_handle(it: &Interp, w: &mut Writer, v: &Value) {
    let callable = matches!(v, Value::Func(_) | Value::Closure(_) | Value::Type(_)) || matches!(v, Value::Foreign(f) if f.callable);
    let tname = match v {
        Value::Foreign(f) => format!("{}Object", tuar_vm::foreign::runtime_name(f.rt)),
        _ => it.type_name_of(v),
    };
    let id = handles::register(v.clone());
    w.handle(RT_J, id, callable, &tname);
}

fn encode_array(it: &Interp, w: &mut Writer, a: &Array, dest: u8) {
    w.u8(tag::ARRAY);
    let all_str = matches!(&a.data, ArrData::Any(v) if !v.is_empty() && v.iter().all(|x| matches!(x, Value::Str(_))));
    let e = match &a.data {
        ArrData::Bool(_) => elt::BOOL,
        ArrData::I64(_) => elt::INT,
        ArrData::F64(_) => elt::FLOAT,
        ArrData::Any(_) if all_str => elt::STRING,
        ArrData::Any(_) => elt::ANY,
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    };
    w.u8(e);
    w.u64(a.dims.len() as u64);
    for d in &a.dims {
        w.u64(*d as u64);
    }
    match &a.data {
        ArrData::Bool(v) => w.buf.extend(v.iter().map(|b| *b as u8)),
        ArrData::I64(v) => {
            w.buf.reserve(v.len() * 8);
            for x in v {
                w.i64(*x);
            }
        }
        ArrData::F64(v) => {
            w.buf.reserve(v.len() * 8);
            for x in v {
                w.f64(*x);
            }
        }
        ArrData::Any(v) if all_str => {
            for x in v {
                if let Value::Str(s) = x {
                    w.str(s);
                }
            }
        }
        ArrData::Any(v) => {
            for x in v {
                encode(it, w, x, dest);
            }
        }
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    }
}

fn encode_dataframe(it: &Interp, w: &mut Writer, s: &StructVal, dest: u8) {
    let as_vec = |v: &Value| -> Vec<Value> {
        match v {
            Value::Arr(a) => a.to_values(),
            Value::Tuple(t) => t.to_vec(),
            _ => Vec::new(),
        }
    };
    let names = as_vec(&s.fields[0]);
    let cols = as_vec(&s.fields[1]);
    let miss = as_vec(&s.fields[2]);
    let nrow = cols.first().map_or(0, |c| match c {
        Value::Arr(a) => a.len(),
        Value::Range(r) => r.len(),
        _ => 0,
    });
    w.u8(tag::DATAFRAME);
    w.u64(cols.len() as u64);
    w.u64(nrow as u64);
    for (i, c) in cols.iter().enumerate() {
        let name = match names.get(i) {
            Some(Value::Sym(s)) | Some(Value::Str(s)) => s.to_string(),
            _ => format!("x{}", i + 1),
        };
        w.str(&name);
        match c {
            Value::Arr(a) => encode_array(it, w, a, dest),
            other => encode(it, w, other, dest),
        }
        match miss.get(i) {
            Some(Value::Arr(m)) => match &m.data {
                ArrData::Bool(b) => {
                    w.u8(1);
                    w.buf.extend(b.iter().map(|x| *x as u8));
                }
                _ => w.u8(0),
            },
            _ => w.u8(0),
        }
    }
}

// ---------------------------------------------------------------------------- wire -> Tuar

/// Decode one value. Handles owned by Tuar come back from the table; others become
/// `Value::Foreign` proxies (released when Tuar drops them).
pub fn decode(it: &mut Interp, r: &mut Reader) -> Result<Value, String> {
    let t = r.u8()?;
    Ok(match t {
        tag::NOTHING => Value::Nothing,
        tag::MISSING => Value::Missing,
        tag::BOOL => Value::Bool(r.u8()? != 0),
        tag::INT => Value::Int(r.i64()?),
        tag::FLOAT => Value::Float(r.f64()?),
        tag::STRING => Value::str(r.str()?),
        tag::SYMBOL => Value::Sym(Rc::from(r.str()?)),
        tag::CHAR => Value::Char(char::from_u32(r.u32()?).unwrap_or('\u{fffd}')),
        tag::ARRAY => Value::arr(decode_array(it, r)?),
        tag::TUPLE => {
            let n = r.len()?;
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(decode(it, r)?);
            }
            Value::tuple(v)
        }
        tag::NAMEDTUPLE => {
            let n = r.len()?;
            let mut names: Vec<Sym> = Vec::with_capacity(n);
            for _ in 0..n {
                names.push(Rc::from(r.str()?));
            }
            let mut vals = Vec::with_capacity(n);
            for _ in 0..n {
                vals.push(decode(it, r)?);
            }
            Value::NamedTuple(Rc::new((names, vals)))
        }
        tag::HANDLE => {
            let owner = r.u8()?;
            let id = r.u64()?;
            let flags = r.u8()?;
            let tname = r.str()?;
            if owner == RT_J {
                handles::lookup(id).ok_or_else(|| format!("interop: Tuar object #{id} was already released"))?
            } else {
                Value::Foreign(Rc::new(Foreign { rt: owner, id, type_name: Rc::from(tname), callable: flags & H_CALLABLE != 0 }))
            }
        }
        tag::DATAFRAME => decode_dataframe(it, r)?,
        tag::RANGE => {
            let (start, step, stop) = (r.i64()?, r.i64()?, r.i64()?);
            Value::Range(Rc::new(Range::int(start, step, stop)))
        }
        other => return Err(format!("interop: unknown value tag {other}")),
    })
}

fn decode_array(it: &mut Interp, r: &mut Reader) -> Result<Array, String> {
    let e = r.u8()?;
    let nd = r.len()?;
    let mut dims = Vec::with_capacity(nd);
    for _ in 0..nd {
        dims.push(r.len()?);
    }
    let n: usize = dims.iter().product();
    let data = match e {
        elt::BOOL => ArrData::Bool(r.take(n)?.iter().map(|b| *b != 0).collect()),
        elt::INT => {
            let b = r.take(n.checked_mul(8).ok_or("interop: array too large")?)?;
            ArrData::I64(b.chunks_exact(8).map(|c| i64::from_le_bytes(c.try_into().unwrap())).collect())
        }
        elt::FLOAT => {
            let b = r.take(n.checked_mul(8).ok_or("interop: array too large")?)?;
            ArrData::F64(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect())
        }
        elt::STRING => {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(Value::str(r.str()?));
            }
            ArrData::Any(v.into())
        }
        elt::ANY => {
            let mut v = Vec::with_capacity(n.min(1 << 20));
            for _ in 0..n {
                v.push(decode(it, r)?);
            }
            ArrData::Any(v.into())
        }
        other => return Err(format!("interop: unknown array element type {other}")),
    };
    Ok(Array { dims, data })
}

fn decode_dataframe(it: &mut Interp, r: &mut Reader) -> Result<Value, String> {
    let ncol = r.len()?;
    let nrow = r.len()?;
    let mut names = Vec::with_capacity(ncol);
    let mut cols = Vec::with_capacity(ncol);
    let mut miss = Vec::with_capacity(ncol);
    for _ in 0..ncol {
        names.push(Value::Sym(Rc::from(r.str()?)));
        let c = decode(it, r)?;
        let c = match c {
            Value::Arr(_) => c,
            Value::Range(rg) => Value::arr(Array::from_values((0..rg.len()).map(|i| rg.get(i)).collect(), vec![rg.len()])),
            other => Value::arr(Array::from_values(vec![other; nrow], vec![nrow])),
        };
        cols.push(c);
        if r.u8()? != 0 {
            let m: Vec<bool> = r.take(nrow)?.iter().map(|b| *b != 0).collect();
            miss.push(if m.iter().any(|x| *x) { Value::arr(Array { dims: vec![nrow], data: ArrData::Bool(m) }) } else { Value::Nothing });
        } else {
            miss.push(Value::Nothing);
        }
    }
    let def = dataframe_def(it)?;
    let any = |v: Vec<Value>| Value::arr(Array::vec_any(v));
    Ok(Value::Struct(Rc::new(StructVal { def, fields: vec![any(names), any(cols), any(miss)] })))
}

/// Tuar's DataFrame struct (loading the standard library's dataframes.tuar if needed).
fn dataframe_def(it: &mut Interp) -> Result<u32, String> {
    if it.global_value("DataFrame").is_none() {
        it.load_stdlib_name("DataFrame").map_err(|e| e.msg)?;
    }
    match it.global_value("DataFrame") {
        Some(Value::Type(t)) => match **t {
            Type::Struct(id) => Ok(id),
            _ => Err("interop: DataFrame is not a struct".into()),
        },
        _ => Err("interop: Tuar's DataFrame is not available".into()),
    }
}

/// A Tuar error as a reply message.
pub fn error_reply(msg: &str) -> Vec<u8> {
    let mut w = Writer::new();
    w.u8(ERR);
    w.string_value(msg);
    w.buf
}

/// Text of a Tuar error for a reply (without the leading `ERROR: `).
pub fn ctrl_message(it: &Interp, c: Ctrl) -> String {
    match c {
        Ctrl::Err(e) => it.format_error(&e).trim_start_matches("ERROR: ").to_string(),
        Ctrl::Return(_) => "return outside of a function".into(),
        Ctrl::Break | Ctrl::Continue => "break/continue outside of a loop".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(it: &mut Interp, src: &str) -> String {
        let v = it.run_source(src).map_err(|e| e.msg).unwrap();
        let mut w = Writer::new();
        encode(it, &mut w, &v, tuar_vm::foreign::RT_JULIA);
        let mut r = Reader::new(&w.buf);
        let back = decode(it, &mut r).unwrap();
        assert!(r.at_end(), "{src}: trailing bytes");
        it.types.show(&back)
    }

    #[test]
    fn values_roundtrip() {
        // the interpreter recurses deeply: give it a big stack, as the CLI does
        std::thread::Builder::new().stack_size(256 << 20).spawn(values_roundtrip_body).unwrap().join().unwrap();
    }

    fn values_roundtrip_body() {
        let mut it = Interp::new();
        for src in ["1", "2.5", "true", "nothing", "\"hé\"", ":s", "'c'", "[1.0, 2.0]", "[1, 2, 3]", "[true, false]", "[1 2; 3 4]", "[\"a\", \"b\"]", "(1, \"a\")", "(a = 1, b = [2.0])", "1:2:9", "Any[1, nothing, \"x\"]"] {
            let want = {
                let v = it.run_source(src).unwrap();
                it.types.show(&v)
            };
            assert_eq!(roundtrip(&mut it, src), want, "{src}");
        }
        // a float range goes out as a vector
        assert_eq!(roundtrip(&mut it, "0.0:0.5:1.0"), "[0.0, 0.5, 1.0]");
        // structs and closures go out as handles and come back as themselves
        assert_eq!(roundtrip(&mut it, "struct WireP; a; end; WireP(3)"), "WireP(3)");
        assert_eq!(crate::handles::live(), 1);
        let df = roundtrip(&mut it, "DataFrame(x = [1.0, 2.0], g = [\"a\", \"b\"])");
        assert!(df.starts_with("DataFrame("), "{df}");
    }
}
