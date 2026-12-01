//! Objects that live in another runtime (Julia, R, a host program embedding Tuar), held by Tuar as
//! handles: `Value::Foreign`. Tuar itself knows nothing about those runtimes; an embedder (the
//! `tuar-interop` crate) installs [`ForeignHooks`] that forward calls, property access, indexing,
//! display and release to the runtime owning the object. See docs/interop.md.
//!
//! Everything runs on the interpreter's thread, so the hooks live in a thread-local.
use crate::interp::{Interp, R};
use crate::value::{Sym, Value};
use std::cell::RefCell;
use std::rc::Rc;

/// Runtime ids (the `owner` byte of a handle in the interop wire format).
pub const RT_J: u8 = 0;
pub const RT_JULIA: u8 = 1;
pub const RT_R: u8 = 2;

/// Name of a runtime, for messages and `typeof`.
pub fn runtime_name(rt: u8) -> &'static str {
    match rt {
        RT_J => "Tuar",
        RT_JULIA => "Julia",
        RT_R => "R",
        _ => "foreign",
    }
}

/// A handle to an object owned by runtime `rt` (its entry `id` in that runtime's handle table).
/// Dropping the last Tuar reference tells the owner it may free the object.
pub struct Foreign {
    pub rt: u8,
    pub id: u64,
    /// The owner's name for the object's type (e.g. `Vector{ComplexF64}`, `lm`).
    pub type_name: Rc<str>,
    /// Functions, types and other callables.
    pub callable: bool,
}

impl Drop for Foreign {
    fn drop(&mut self) {
        // never call into the other runtime from a destructor: queue it for the next request
        let _ = HOOKS.try_with(|h| {
            if let Ok(h) = h.try_borrow() {
                if let Some(h) = h.as_ref() {
                    h.release(self.rt, self.id);
                }
            }
        });
    }
}

/// Operations Tuar forwards to the runtime owning a foreign object.
pub trait ForeignHooks {
    /// `f(args...; kw...)` for a foreign callable.
    fn call(&self, it: &mut Interp, f: &Foreign, args: &[Value], kw: &[(Sym, Value)]) -> R;
    /// Call the function named `name` in runtime `rt` (Tuar found no method for these arguments,
    /// at least one of which is owned by `rt`: `length(x)`, `x + 1`, `x[i]`, ...).
    fn call_name(&self, it: &mut Interp, rt: u8, name: &str, args: &[Value], kw: &[(Sym, Value)]) -> R;
    /// `o.name`.
    fn getproperty(&self, it: &mut Interp, o: &Foreign, name: &str) -> R;
    /// The owner's `show` (one line) or `display` (text/plain, multi-line) text.
    fn show(&self, o: &Foreign, multiline: bool) -> String;
    /// The last Tuar reference to `(rt, id)` is gone (called from `Drop`: queue, don't call out).
    fn release(&self, rt: u8, id: u64);
}

thread_local! {
    static HOOKS: RefCell<Option<Rc<dyn ForeignHooks>>> = const { RefCell::new(None) };
}

pub fn set_hooks(h: Option<Rc<dyn ForeignHooks>>) {
    HOOKS.with(|x| *x.borrow_mut() = h);
}

pub fn hooks() -> Option<Rc<dyn ForeignHooks>> {
    HOOKS.with(|x| x.borrow().clone())
}

/// Text of a foreign object for `show`/`display`, without needing the interpreter.
pub fn show(o: &Foreign, multiline: bool) -> String {
    match hooks() {
        Some(h) => h.show(o, multiline),
        None => format!("<{} object of type {}>", runtime_name(o.rt), o.type_name),
    }
}

/// The runtime of the first foreign argument, if any.
pub fn foreign_rt(args: &[Value], kw: &[(Sym, Value)]) -> Option<u8> {
    args.iter().chain(kw.iter().map(|(_, v)| v)).find_map(|v| match v {
        Value::Foreign(f) => Some(f.rt),
        _ => None,
    })
}

/// Tuar has no method for `name(args...)` and an argument is foreign: let its owner try.
pub fn fallback(it: &mut Interp, name: &str, args: &[Value], kw: &[(Sym, Value)]) -> Option<R> {
    let rt = foreign_rt(args, kw)?;
    let h = hooks()?;
    Some(h.call_name(it, rt, name, args, kw))
}
