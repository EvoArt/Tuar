//! Requests other runtimes make of Tuar (a host calling `tuar_eval`, Julia calling a Tuar closure, ...).
use crate::handles;
use crate::wire::{self, op, Reader, Writer};
use tuar_vm::interp::Interp;
use tuar_vm::value::{ArrData, Value};
use std::panic::AssertUnwindSafe;

/// Serve one request from runtime `from`; always returns a reply (errors and panics included).
pub fn handle(it: &mut Interp, msg: &[u8], from: u8) -> Vec<u8> {
    let r = std::panic::catch_unwind(AssertUnwindSafe(|| serve(it, msg, from)));
    let reply = match r {
        Ok(Ok(v)) => v,
        Ok(Err(m)) => wire::error_reply(&m),
        Err(p) => {
            let m = p.downcast_ref::<String>().cloned().or_else(|| p.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_default();
            wire::error_reply(&format!("internal error in Tuar (panic): {m}"))
        }
    };
    it.flush_out();
    reply
}

fn serve(it: &mut Interp, msg: &[u8], from: u8) -> Result<Vec<u8>, String> {
    let mut r = Reader::new(msg);
    let code = r.u8()?;
    let flags = r.u8()?;
    let v = match code {
        op::EVAL => {
            let src = r.str()?.to_string();
            let v = it.run_source(&src).map_err(|e| it.format_error(&e).trim_start_matches("ERROR: ").to_string())?;
            if flags & op::F_DISPLAY != 0 {
                if !matches!(v, Value::Nothing) && !src.trim_end().ends_with(';') {
                    let s = tuar_vm::builtins::display_string(it, &v).map_err(|c| wire::ctrl_message(it, c))?;
                    it.write_out(&s);
                    it.write_out("\n");
                }
                Value::Nothing
            } else {
                v
            }
        }
        op::CALL => {
            let f = wire::decode(it, &mut r)?;
            let f = match f {
                Value::Str(name) | Value::Sym(name) => resolve(it, &name)?,
                f => f,
            };
            let mut args = match wire::decode(it, &mut r)? {
                Value::Tuple(t) => t.to_vec(),
                Value::Arr(a) => a.to_values(),
                Value::Nothing => Vec::new(),
                other => vec![other],
            };
            let kw = match wire::decode(it, &mut r)? {
                Value::NamedTuple(nt) => nt.0.iter().cloned().zip(nt.1.iter().cloned()).collect::<Vec<_>>(),
                _ => Vec::new(),
            };
            it.call_value(&f, &mut args, &kw).map_err(|c| wire::ctrl_message(it, c))?
        }
        op::GETPROP => {
            let o = wire::decode(it, &mut r)?;
            let name = r.str()?.to_string();
            it.getfield(&o, &name).map_err(|c| wire::ctrl_message(it, c))?
        }
        op::SHOW => {
            let o = wire::decode(it, &mut r)?;
            let multiline = r.u8()? != 0;
            let s = if multiline { tuar_vm::builtins::display_string(it, &o) } else { tuar_vm::builtins::show_string(it, &o) };
            Value::str(&s.map_err(|c| wire::ctrl_message(it, c))?)
        }
        op::RELEASE => {
            let n = r.len()?;
            for _ in 0..n {
                handles::release(r.u64()?);
            }
            Value::Nothing
        }
        op::ASSIGN => {
            let name = r.str()?.to_string();
            let v = wire::decode(it, &mut r)?;
            if name.is_empty() || !name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '!') || name.starts_with(|c: char| c.is_ascii_digit()) {
                return Err(format!("`{name}` is not a valid Tuar variable name"));
            }
            it.set_user_global(&name, v);
            Value::Nothing
        }
        op::PROPNAMES => {
            let o = wire::decode(it, &mut r)?;
            let names: Vec<Value> = propnames(it, &o).into_iter().map(|s| Value::str(&s)).collect();
            Value::arr(tuar_vm::value::Array::vec_any(names))
        }
        other => return Err(format!("interop: unknown operation {other}")),
    };
    let mut w = Writer::new();
    w.u8(wire::OK);
    if flags & op::F_HANDLE != 0 {
        wire::encode_handle(it, &mut w, &v);
    } else {
        wire::encode(it, &mut w, &v, from);
    }
    Ok(w.buf)
}

/// A function (or any global) by name: `mean`, `Statistics.mean`, `CSV.read`, `+`.
fn resolve(it: &mut Interp, name: &str) -> Result<Value, String> {
    if let Some(v) = it.global_value_in(name) {
        return Ok(v.clone());
    }
    let src = if name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.' || c == '!') { name.to_string() } else { format!("({name})") };
    it.run_source(&src).map_err(|e| e.msg)
}

/// Property names of a Tuar value (struct fields, named-tuple keys, DataFrame columns).
pub fn propnames(it: &mut Interp, o: &Value) -> Vec<String> {
    match o {
        Value::Struct(s) => {
            let d = &it.types.structs[s.def as usize];
            if &*d.name == "DataFrame" {
                if let Value::Arr(a) = &s.fields[0] {
                    if let ArrData::Any(v) = &a.data {
                        return v.iter().map(|x| it.types.print_str(x)).collect();
                    }
                }
            }
            d.fields.iter().filter(|f| !f.starts_with('_')).map(|f| f.to_string()).collect()
        }
        Value::MStruct(s) => {
            let d = &it.types.structs[s.borrow().def as usize];
            d.fields.iter().map(|f| f.to_string()).collect()
        }
        Value::NamedTuple(nt) => nt.0.iter().map(|k| k.to_string()).collect(),
        _ => Vec::new(),
    }
}
