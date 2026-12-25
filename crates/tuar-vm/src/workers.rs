//! Standard-library functions run on several values at a time, each worker thread with an
//! interpreter of its own. Values are reference counted per thread, so arguments and results
//! are copied between them, which works for data and standard-library types and functions; a call with
//! anything else (a user's own type, a closure) is left to the caller.
//!
//! Workers live as long as the thread that started them, so that their compiled code is reused.
use crate::builtins::nargs;
use crate::interp::{Interp, R};
use crate::mlkern::Kw;
use crate::tier::{JitBackend, JitMode};
use crate::value::*;
use std::rc::Rc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};

/// A value that may cross threads.
enum Wire {
    Nothing,
    Missing,
    Bool(bool),
    Int(i64),
    Float(f64),
    Char(char),
    Str(String),
    Sym(String),
    F64(Vec<usize>, Vec<f64>),
    I64(Vec<usize>, Vec<i64>),
    Bools(Vec<usize>, Vec<bool>),
    Any(Vec<usize>, Vec<Wire>),
    Tuple(Vec<Wire>),
    Named(Vec<String>, Vec<Wire>),
    Struct(String, Vec<Wire>),
    Func(String),
}

fn pack(it: &Interp, v: &Value) -> Option<Wire> {
    let all = |v: &[Value]| v.iter().map(|v| pack(it, v)).collect::<Option<Vec<Wire>>>();
    Some(match v {
        Value::Nothing => Wire::Nothing,
        Value::Missing => Wire::Missing,
        Value::Bool(b) => Wire::Bool(*b),
        Value::Int(i) => Wire::Int(*i),
        Value::Float(x) => Wire::Float(*x),
        Value::Char(c) => Wire::Char(*c),
        Value::Str(s) => Wire::Str(s.to_string()),
        Value::Sym(s) => Wire::Sym(s.to_string()),
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Wire::F64(a.dims.clone(), d.clone()),
            ArrData::I64(d) => Wire::I64(a.dims.clone(), d.clone()),
            ArrData::Bool(d) => Wire::Bools(a.dims.clone(), d.clone()),
            ArrData::Any(d) if !d.is_empty() => Wire::Any(a.dims.clone(), all(&d.v)?),
            ArrData::Any(_) => return None, // (its element type would be lost)
            ArrData::Gpu(_) => unreachable!("an array on the GPU"),
        },
        Value::Tuple(t) => Wire::Tuple(all(t)?),
        Value::NamedTuple(t) => Wire::Named(t.0.iter().map(|s| s.to_string()).collect(), all(&t.1)?),
        Value::Struct(s) => {
            let d = &it.types.structs[s.def as usize];
            if !it.fns[d.ctor as usize].base {
                return None;
            }
            Wire::Struct(d.name.to_string(), all(&s.fields)?)
        }
        Value::Func(f) if it.fns[*f as usize].base => Wire::Func(it.fns[*f as usize].name.to_string()),
        _ => return None,
    })
}
fn unpack(it: &mut Interp, w: &Wire) -> Result<Value, String> {
    fn all(it: &mut Interp, v: &[Wire]) -> Result<Vec<Value>, String> {
        v.iter().map(|w| unpack(it, w)).collect()
    }
    let array = |dims: &[usize], data| Value::arr(Array { dims: dims.to_vec(), data });
    Ok(match w {
        Wire::Nothing => Value::Nothing,
        Wire::Missing => Value::Missing,
        Wire::Bool(b) => Value::Bool(*b),
        Wire::Int(i) => Value::Int(*i),
        Wire::Float(x) => Value::Float(*x),
        Wire::Char(c) => Value::Char(*c),
        Wire::Str(s) => Value::str(s),
        Wire::Sym(s) => Value::Sym(Rc::from(s.as_str())),
        Wire::F64(d, v) => array(d, ArrData::F64(v.clone())),
        Wire::I64(d, v) => array(d, ArrData::I64(v.clone())),
        Wire::Bools(d, v) => array(d, ArrData::Bool(v.clone())),
        Wire::Any(d, v) => {
            let v = all(it, v)?;
            array(d, ArrData::Any(v.into()))
        }
        Wire::Tuple(v) => Value::tuple(all(it, v)?),
        Wire::Named(k, v) => Value::NamedTuple(Rc::new((k.iter().map(|s| Rc::from(s.as_str())).collect(), all(it, v)?))),
        Wire::Struct(name, v) => {
            let fields = all(it, v)?;
            it.load_stdlib_name(name).map_err(|e| e.msg)?;
            let def = it.types.structs.iter().position(|d| *d.name == **name).ok_or_else(|| format!("no type {name}"))?;
            Value::Struct(Rc::new(StructVal { def: def as u32, fields }))
        }
        Wire::Func(name) => {
            it.load_stdlib_name(name).map_err(|e| e.msg)?;
            it.global_value(name).cloned().ok_or_else(|| format!("no function {name}"))?
        }
    })
}

struct Batch {
    f: String,
    jobs: Vec<Wire>,
    shared: Wire,
    /// threads each worker may use
    width: usize,
    next: AtomicUsize,
    failed: AtomicUsize,
    out: Mutex<Vec<Option<Wire>>>,
    done: Mutex<mpsc::Sender<()>>,
}

impl Batch {
    fn run(&self, it: &mut Interp) -> Result<(), String> {
        crate::par::share(self.width);
        it.load_stdlib_name(&self.f).map_err(|e| e.msg)?;
        let Value::Tuple(shared) = unpack(it, &self.shared)? else { return Err("shared arguments".into()) };
        while self.failed.load(Ordering::Relaxed) == 0 {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            let Some(job) = self.jobs.get(i) else { break };
            let Value::Tuple(job) = unpack(it, job)? else { return Err("arguments".into()) };
            let mut args: Vec<Value> = job.iter().chain(shared.iter()).cloned().collect();
            let r = it.call_global(&self.f, &mut args).map_err(|_| "error in the call".to_string())?;
            let r = pack(it, &r).ok_or("result")?;
            self.out.lock().unwrap()[i] = Some(r);
            it.out.clear();
        }
        Ok(())
    }
}

struct Worker(mpsc::Sender<Arc<Batch>>);
fn worker(mode: JitMode, jit: Option<fn() -> Box<dyn JitBackend>>) -> Option<Worker> {
    let (tx, rx) = mpsc::channel::<Arc<Batch>>();
    let body = move || {
        let mut it = Interp::new();
        it.capture = true;
        it.jit_mode = mode;
        it.jit = jit.map(|f| f());
        while let Ok(b) = rx.recv() {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| b.run(&mut it)));
            if !matches!(r, Ok(Ok(()))) {
                b.failed.fetch_add(1, Ordering::Relaxed);
            }
            let _ = b.done.lock().unwrap().send(());
        }
    };
    std::thread::Builder::new().name("tuar-worker".into()).stack_size(256 << 20).spawn(body).ok().map(|_| Worker(tx))
}
thread_local! {
    static POOL: std::cell::RefCell<Vec<Worker>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// `_parallel(f, jobs, shared)`: `[f(job..., shared...) for job in jobs]`, several at a time, for a
/// standard-library function f and tuples of arguments. `nothing` if that cannot be done (one
/// thread, values that cannot be copied to another) or a call failed: the caller then makes the
/// calls itself, and meets the error.
pub fn b_parallel(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_parallel", a, 3, 3)?;
    let Value::Arr(jobs) = &a[1] else { return Err(it.err("_parallel: jobs must be a vector")) };
    let jobs: Vec<Value> = (0..jobs.dims.iter().product()).map(|i| jobs.get(i)).collect();
    let n = jobs.len().min(crate::par::limit());
    if n < 2 {
        return Ok(Value::Nothing);
    }
    let packed = jobs.iter().map(|j| pack(it, j)).collect::<Option<Vec<Wire>>>();
    let (Some(Wire::Func(f)), Some(jobs), Some(shared)) = (pack(it, &a[0]), packed, pack(it, &a[2])) else { return Ok(Value::Nothing) };
    let (done, wait) = mpsc::channel();
    let out = Mutex::new((0..jobs.len()).map(|_| None).collect());
    let b = Arc::new(Batch { f, jobs, shared, width: (crate::par::limit() / n).max(1), next: AtomicUsize::new(0), failed: AtomicUsize::new(0), out, done: Mutex::new(done) });
    let jit = it.jit.as_ref().and_then(|j| j.factory());
    let mode = it.jit_mode;
    let sent = POOL.with_borrow_mut(|pool| {
        while pool.len() < n {
            let Some(w) = worker(mode, jit) else { break };
            pool.push(w);
        }
        pool.iter().take(n).filter(|w| w.0.send(b.clone()).is_ok()).count()
    });
    if (0..sent).any(|_| wait.recv().is_err()) || sent == 0 || b.failed.load(Ordering::Relaxed) > 0 {
        return Ok(Value::Nothing);
    }
    let out = std::mem::take(&mut *b.out.lock().unwrap());
    let mut vals = Vec::with_capacity(out.len());
    for w in out {
        match w.map(|w| unpack(it, &w)) {
            Some(Ok(v)) => vals.push(v),
            _ => return Ok(Value::Nothing),
        }
    }
    let n = vals.len();
    Ok(Value::arr(Array { dims: vec![n], data: ArrData::Any(vals.into()) }))
}
