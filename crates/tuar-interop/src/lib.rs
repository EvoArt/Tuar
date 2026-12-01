//! Interop between Tuar and other runtimes (docs/interop.md).
//!
//! - [`wire`]: the value format every bridge speaks (Tuar, Julia's `TuarCallBridge`, R's `TuarCall`).
//! - [`ops`]: requests other runtimes make of Tuar.
//! - Peers: runtimes Tuar can send requests to. Julia is embedded on demand ([`julia`]: Tuar loads
//!   libjulia) unless a host program that embeds Tuar registers itself as the Julia or R peer
//!   (`tuarembed`, used by TuarCall.jl and the R package TuarCall).
//! - [`install`]: Tuar builtins `julia_eval`, `julia_call`, ... and the `Value::Foreign` hooks.
pub mod handles;
pub mod julia;
pub mod ops;
pub mod wire;
mod dl;

use tuar_vm::foreign::{Foreign, ForeignHooks, RT_J, RT_JULIA, RT_R};
use tuar_vm::interp::{Interp, R};
use tuar_vm::value::{Sym, Value};
use std::cell::RefCell;
use std::rc::Rc;
use wire::{op, Reader, Writer};

/// A runtime Tuar can send requests to. `it` is `None` when Tuar cannot serve nested requests (while
/// printing): the peer then answers any request from the other side with an error.
pub trait Peer {
    fn request(&self, it: Option<&mut Interp>, msg: Vec<u8>) -> Result<Vec<u8>, String>;
}

thread_local! {
    static PEERS: RefCell<Vec<Option<Rc<dyn Peer>>>> = RefCell::new(vec![None, None, None]);
    /// Handles Tuar dropped, per owner, not released there yet.
    static RELEASED: RefCell<Vec<(u8, u64)>> = const { RefCell::new(Vec::new()) };
}

/// Make `p` the peer for runtime `rt` (a host registering itself; replaces embedded Julia).
pub fn set_peer(rt: u8, p: Rc<dyn Peer>) {
    PEERS.with(|ps| ps.borrow_mut()[rt as usize] = Some(p));
}

fn peer(rt: u8) -> Result<Rc<dyn Peer>, String> {
    if let Some(p) = PEERS.with(|ps| ps.borrow().get(rt as usize).cloned().flatten()) {
        return Ok(p);
    }
    match rt {
        RT_JULIA => {
            let p: Rc<dyn Peer> = Rc::new(julia::EmbeddedJulia::start(None)?);
            set_peer(RT_JULIA, p.clone());
            Ok(p)
        }
        RT_R => Err("R is not available: Tuar can call R only when Tuar is running inside R (the TuarCall R package)".into()),
        _ => Err(format!("no runtime {rt}")),
    }
}

/// Is a peer for `rt` running (without starting one)?
pub fn has_peer(rt: u8) -> bool {
    PEERS.with(|ps| ps.borrow().get(rt as usize).is_some_and(|p| p.is_some()))
}

/// Send the queued releases for `rt`.
fn flush_released(rt: u8, p: &Rc<dyn Peer>) {
    let ids: Vec<u64> = RELEASED.with(|q| {
        let mut q = q.borrow_mut();
        let ids = q.iter().filter(|(r, _)| *r == rt).map(|(_, id)| *id).collect();
        q.retain(|(r, _)| *r != rt);
        ids
    });
    if ids.is_empty() {
        return;
    }
    let mut w = Writer::new();
    w.u8(op::RELEASE);
    w.u8(0);
    w.u64(ids.len() as u64);
    for id in ids {
        w.u64(id);
    }
    let _ = p.request(None, w.buf);
}

/// Send a request to runtime `rt` and decode its reply.
pub fn request(it: &mut Interp, rt: u8, msg: Vec<u8>) -> R {
    let p = peer(rt).map_err(|m| it.err(m))?;
    flush_released(rt, &p);
    it.flush_out();
    let reply = p.request(Some(&mut *it), msg).map_err(|m| it.err(m))?;
    decode_reply(it, rt, &reply)
}

fn decode_reply(it: &mut Interp, rt: u8, reply: &[u8]) -> R {
    let mut r = Reader::new(reply);
    let status = r.u8().map_err(|m| it.err(m))?;
    let v = wire::decode(it, &mut r).map_err(|m| it.err(m))?;
    if status == wire::OK {
        return Ok(v);
    }
    let msg = match &v {
        Value::Str(s) => s.to_string(),
        other => it.types.show(other),
    };
    Err(it.err(format!("{}Error: {msg}", tuar_vm::foreign::runtime_name(rt))))
}

fn begin(code: u8, flags: u8) -> Writer {
    let mut w = Writer::new();
    w.u8(code);
    w.u8(flags);
    w
}

fn encode_args(it: &Interp, w: &mut Writer, args: &[Value], kw: &[(Sym, Value)], dest: u8) {
    w.u8(wire::tag::TUPLE);
    w.u64(args.len() as u64);
    for a in args {
        wire::encode(it, w, a, dest);
    }
    w.u8(wire::tag::NAMEDTUPLE);
    w.u64(kw.len() as u64);
    for (k, _) in kw {
        w.str(k);
    }
    for (_, v) in kw {
        wire::encode(it, w, v, dest);
    }
}

struct Hooks;

impl ForeignHooks for Hooks {
    fn call(&self, it: &mut Interp, f: &Foreign, args: &[Value], kw: &[(Sym, Value)]) -> R {
        let mut w = begin(op::CALL, 0);
        w.handle(f.rt, f.id, f.callable, &f.type_name);
        encode_args(it, &mut w, args, kw, f.rt);
        request(it, f.rt, w.buf)
    }
    fn call_name(&self, it: &mut Interp, rt: u8, name: &str, args: &[Value], kw: &[(Sym, Value)]) -> R {
        let mut w = begin(op::CALL, 0);
        w.string_value(name);
        encode_args(it, &mut w, args, kw, rt);
        request(it, rt, w.buf)
    }
    fn getproperty(&self, it: &mut Interp, o: &Foreign, name: &str) -> R {
        let mut w = begin(op::GETPROP, 0);
        w.handle(o.rt, o.id, o.callable, &o.type_name);
        w.str(name);
        request(it, o.rt, w.buf)
    }
    fn show(&self, o: &Foreign, multiline: bool) -> String {
        let fallback = || format!("<{} object of type {}>", tuar_vm::foreign::runtime_name(o.rt), o.type_name);
        let Ok(p) = peer(o.rt) else { return fallback() };
        let mut w = begin(op::SHOW, 0);
        w.handle(o.rt, o.id, o.callable, &o.type_name);
        w.u8(multiline as u8);
        let Ok(reply) = p.request(None, w.buf) else { return fallback() };
        let mut r = Reader::new(&reply);
        match (r.u8(), r.u8(), r.str()) {
            (Ok(wire::OK), Ok(wire::tag::STRING), Ok(s)) => s.to_string(),
            _ => fallback(),
        }
    }
    fn release(&self, rt: u8, id: u64) {
        let _ = RELEASED.try_with(|q| {
            if let Ok(mut q) = q.try_borrow_mut() {
                q.push((rt, id));
            }
        });
    }
}

/// Install the interop builtins and hooks into an interpreter (the CLI and `tuarembed` do this).
pub fn install(it: &mut Interp) {
    tuar_vm::foreign::set_hooks(Some(Rc::new(Hooks)));
    it.def_builtin("julia_eval", b_julia_eval);
    it.def_builtin("julia_command", b_julia_command);
    it.def_builtin("julia_call", b_julia_call);
    it.def_builtin("julia_assign", b_julia_assign);
    it.def_builtin("julia_exists", b_julia_exists);
    it.def_builtin("julia_import", b_julia_import);
    it.def_builtin("julia_using", b_julia_using);
    it.def_builtin("julia_source", b_julia_source);
    it.def_builtin("julia_setup", b_julia_setup);
    it.def_builtin("julia_convert", b_julia_convert);
    it.def_builtin("_julia_main", b_julia_main);
    // Julia's `Main` (handle 0 is reserved for it); Julia starts on first use
    let main = Foreign { rt: RT_JULIA, id: 0, type_name: Rc::from("Module"), callable: false };
    it.set_global("Julia", Value::Foreign(Rc::new(main)));
    it.def_builtin("_interop_live", |_, _, _| Ok(Value::Int(handles::live() as i64)));
}

/// Shut down embedded runtimes (Julia's exit hooks: flush its output, run finalizers).
pub fn shutdown() {
    julia::shutdown();
}

type Kw<'a> = &'a [(Sym, Value)];

fn str_arg(it: &Interp, fname: &str, a: &[Value], i: usize) -> Result<String, tuar_vm::interp::Ctrl> {
    match a.get(i) {
        Some(Value::Str(s)) => Ok(s.to_string()),
        Some(Value::Sym(s)) => Ok(s.to_string()),
        Some(other) => Err(it.err(format!("{fname}: expected a string, got {}", it.type_name_of(other)))),
        None => Err(it.err(format!("{fname}: missing argument"))),
    }
}

fn kw_bool(kw: Kw, name: &str) -> bool {
    kw.iter().any(|(k, v)| &**k == name && matches!(v, Value::Bool(true)))
}

fn julia_eval(it: &mut Interp, code: &str, flags: u8) -> R {
    let mut w = begin(op::EVAL, flags);
    w.str(code);
    request(it, RT_JULIA, w.buf)
}

/// `julia_eval(code; handle = false)`: run Julia code, return its value converted to Tuar (or, with
/// `handle = true` or when it has no Tuar counterpart, as a Julia object).
fn b_julia_eval(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let code = str_arg(it, "julia_eval", a, 0)?;
    julia_eval(it, &code, if kw_bool(kw, "handle") { op::F_HANDLE } else { 0 })
}

/// `julia_command(code)`: run Julia code and display its value as Julia's REPL would.
fn b_julia_command(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let code = str_arg(it, "julia_command", a, 0)?;
    julia_eval(it, &code, op::F_DISPLAY)
}

/// `julia_call(f, args...; kw...)`: `f` a Julia function name (`"Statistics.median"`) or object.
fn b_julia_call(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    if a.is_empty() {
        return Err(it.err("julia_call: needs a function name"));
    }
    let f = a.remove(0);
    let mut w = begin(op::CALL, 0);
    match &f {
        Value::Str(s) | Value::Sym(s) => w.string_value(s),
        Value::Foreign(o) if o.rt == RT_JULIA => w.handle(o.rt, o.id, o.callable, &o.type_name),
        other => {
            let t = it.type_name_of(other);
            return Err(it.err(format!("julia_call: expected a function name or a Julia object, got {t}")));
        }
    }
    encode_args(it, &mut w, a, kw, RT_JULIA);
    request(it, RT_JULIA, w.buf)
}

/// `julia_assign(name, value)`: set a global in Julia's `Main`.
fn b_julia_assign(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let name = str_arg(it, "julia_assign", a, 0)?;
    let Some(v) = a.get(1).cloned() else { return Err(it.err("julia_assign: needs a name and a value")) };
    let mut w = begin(op::ASSIGN, 0);
    w.str(&name);
    wire::encode(it, &mut w, &v, RT_JULIA);
    request(it, RT_JULIA, w.buf)
}

fn b_julia_exists(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let name = str_arg(it, "julia_exists", a, 0)?;
    julia_eval(it, &format!("isdefined(Main, Symbol({}))", tuar_syntax::fmt::repr_str(&name)), 0)
}

/// `julia_import("Statistics")`: load a Julia package; returns the module.
fn b_julia_import(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let name = str_arg(it, "julia_import", a, 0)?;
    if !name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.') {
        return Err(it.err(format!("julia_import: `{name}` is not a module name")));
    }
    julia_eval(it, &format!("import {name}; {name}"), op::F_HANDLE)
}

/// `julia_using("Statistics")`: `using Statistics` in Julia's `Main`.
fn b_julia_using(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let name = str_arg(it, "julia_using", a, 0)?;
    if !name.chars().all(|c| c.is_alphanumeric() || c == '_' || c == '.' || c == ',' || c == ' ' || c == ':') {
        return Err(it.err(format!("julia_using: `{name}` is not a module name")));
    }
    julia_eval(it, &format!("using {name}"), 0)
}

fn b_julia_source(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let path = str_arg(it, "julia_source", a, 0)?;
    julia_eval(it, &format!("include({})", tuar_syntax::fmt::repr_str(&path)), 0)
}

/// `julia_setup(; bindir = nothing)`: start Julia now (it starts on first use otherwise), from
/// `bindir` (the directory holding the `julia` executable) if given.
fn b_julia_setup(it: &mut Interp, _: &mut Vec<Value>, kw: Kw) -> R {
    if has_peer(RT_JULIA) {
        return Ok(Value::Bool(true));
    }
    let bindir = kw.iter().find(|(k, _)| &**k == "bindir").and_then(|(_, v)| match v {
        Value::Str(s) => Some(s.to_string()),
        _ => None,
    });
    let p: Rc<dyn Peer> = Rc::new(julia::EmbeddedJulia::start(bindir).map_err(|m| it.err(m))?);
    set_peer(RT_JULIA, p);
    Ok(Value::Bool(true))
}

/// `julia_convert(x)`: a Julia object converted to Tuar values if it has a Tuar counterpart.
fn b_julia_convert(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    match a.first() {
        Some(Value::Foreign(o)) if o.rt == RT_JULIA => {
            let mut w = begin(op::CALL, 0);
            w.string_value("identity");
            let args = vec![a[0].clone()];
            encode_args(it, &mut w, &args, &[], RT_JULIA);
            request(it, RT_JULIA, w.buf)
        }
        Some(v) => Ok(v.clone()),
        None => Err(it.err("julia_convert: needs an argument")),
    }
}

/// Julia's `Main` module (the `Julia` global: `Julia.sum([1, 2])`).
fn b_julia_main(it: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    julia_eval(it, "Main", op::F_HANDLE)
}

#[allow(dead_code)]
const _: u8 = RT_J;
