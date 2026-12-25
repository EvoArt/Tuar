//! Arrays on the GPU (`gpu(x)`, `cpu(x)`): `Value::Gpu`, an `Array` whose data is a [`GpuBuf`].
//!
//! Elementwise operations are not run when they are called: they build an expression ([`Expr`]), and
//! when its values are needed (a sum, a matrix product, `cpu(x)`) the whole of it becomes one
//! kernel, so `sum(y .* eta .- log1pexp.(eta))` is one pass over the data and makes no arrays.
//! A part of the expression that something else still holds is stored on the way, so derivative code,
//! which uses values of the forward pass again, does not compute them twice. A function under a
//! dot is called once, on symbols for its elements, to find its expression.
//!
//! Numbers are Float64 on the device; whole numbers and `true`/`false` are held as Float64 too and
//! remember what they are (`Elt`). Results agree with the CPU's to rounding, except that a function
//! outside its domain gives NaN instead of raising, as is usual on GPUs.
//!
//! `TUAR_GPU=host` runs all of this on the CPU, one element at a time: a slow reference for tests on
//! machines without a GPU. `TUAR_GPU=off` behaves as if there was none.
pub mod cuda;
pub(crate) mod gp;
pub(crate) mod nn;
use crate::builtins::{nargs, to_f64, to_i64, MATH1};
use crate::interp::{Ctrl, Interp, R};
use crate::lower::BinOp;
use crate::value::*;
use cuda::{Cuda, KArg, Mem};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};

type Kw<'a> = &'a [(Sym, Value)];

/// Has any array been put on a GPU? Until then no call looks for one among its arguments.
static USED: AtomicBool = AtomicBool::new(false);
#[inline]
pub fn used() -> bool {
    USED.load(Ordering::Relaxed)
}
#[inline]
pub fn any(args: &[Value]) -> bool {
    used() && args.iter().any(|a| matches!(a, Value::Gpu(_)))
}

// ------------------------------------------------------------------------------- the arrays

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Elt {
    F,
    I,
    B,
}
/// The data of an array on the GPU: stored, or an expression not yet computed. (Clones share it.)
#[derive(Clone)]
pub struct GpuBuf {
    pub elt: Elt,
    st: Rc<RefCell<St>>,
    /// The smallest and largest element of an array used as an index, once known.
    range: Rc<std::cell::Cell<Option<(f64, f64)>>>,
}
impl std::fmt::Debug for GpuBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GpuBuf")
    }
}
enum St {
    Dev(Rc<Mem>),
    Host(Rc<Vec<f64>>),
    Expr(Expr),
}
struct Expr {
    fun: &'static Fun,
    args: Vec<Arg>,
    size: usize,
}
#[derive(Clone)]
enum Arg {
    A(Rc<Array>),
    S(f64),
}

#[derive(Clone, Copy)]
enum H {
    /// the function of this name in `MATH1`
    M,
    F1(fn(f64) -> f64),
    F2(fn(f64, f64) -> f64),
    F3(fn(f64, f64, f64) -> f64),
}
/// An elementwise function: its name, its result's type (`None`: that of its arguments), the
/// expression in CUDA C (of `a`, `b`, `c`) and the function the reference uses.
struct Fun {
    name: &'static str,
    elt: Option<Elt>,
    c: &'static str,
    h: H,
}
const fn m(name: &'static str, c: &'static str) -> Fun {
    Fun { name, elt: Some(Elt::F), c, h: H::M }
}
const fn b(name: &'static str, c: &'static str, f: fn(f64, f64) -> f64) -> Fun {
    Fun { name, elt: Some(Elt::B), c, h: H::F2(f) }
}
fn t(x: bool) -> f64 {
    x as u8 as f64
}
static FUNS: &[Fun] = &[
    Fun { name: "+", elt: None, c: "a + b", h: H::F2(|a, b| a + b) },
    Fun { name: "-", elt: None, c: "a - b", h: H::F2(|a, b| a - b) },
    Fun { name: "*", elt: None, c: "a * b", h: H::F2(|a, b| a * b) },
    Fun { name: "/", elt: Some(Elt::F), c: "a / b", h: H::F2(|a, b| a / b) },
    Fun { name: "^", elt: None, c: "pow(a, b)", h: H::F2(crate::jmath::pow) },
    Fun { name: "-", elt: None, c: "-a", h: H::F1(|a| -a) },
    Fun { name: "identity", elt: None, c: "a", h: H::F1(|a| a) },
    Fun { name: "float", elt: Some(Elt::F), c: "a", h: H::F1(|a| a) },
    Fun { name: "abs", elt: None, c: "fabs(a)", h: H::F1(f64::abs) },
    Fun { name: "abs2", elt: None, c: "a * a", h: H::F1(|a| a * a) },
    Fun { name: "sign", elt: None, c: "a > 0 ? 1.0 : a < 0 ? -1.0 : a", h: H::F1(|a| if a > 0.0 { 1.0 } else if a < 0.0 { -1.0 } else { a }) },
    Fun { name: "floor", elt: None, c: "floor(a)", h: H::F1(f64::floor) },
    Fun { name: "ceil", elt: None, c: "ceil(a)", h: H::F1(f64::ceil) },
    Fun { name: "round", elt: None, c: "rint(a)", h: H::F1(f64::round_ties_even) },
    Fun { name: "trunc", elt: None, c: "trunc(a)", h: H::F1(f64::trunc) },
    Fun { name: "min", elt: None, c: "a != a ? a : b != b ? b : a < b ? a : b", h: H::F2(|a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }) },
    Fun { name: "max", elt: None, c: "a != a ? a : b != b ? b : a > b ? a : b", h: H::F2(|a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }) },
    Fun { name: "atan", elt: Some(Elt::F), c: "atan2(a, b)", h: H::F2(f64::atan2) },
    Fun { name: "hypot", elt: Some(Elt::F), c: "hypot(a, b)", h: H::F2(f64::hypot) },
    Fun { name: "xlogy", elt: Some(Elt::F), c: "a == 0 && b == b ? 0.0 : a * log(b)", h: H::F2(crate::specfun::xlogy) },
    Fun { name: "xlog1py", elt: Some(Elt::F), c: "a == 0 && b == b ? 0.0 : a * log1p(b)", h: H::F2(crate::specfun::xlog1py) },
    Fun { name: "_nnact", elt: Some(Elt::F), c: "act_((I)b, a)", h: H::F2(crate::mlkern::activation) },
    Fun { name: "_nndact", elt: Some(Elt::F), c: "dact_((I)b, a)", h: H::F2(crate::mlkern::dactivation) },
    Fun { name: "ifelse", elt: None, c: "a != 0 ? b : c", h: H::F3(|a, b, c| if a != 0.0 { b } else { c }) },
    Fun { name: "clamp", elt: None, c: "a > c ? c : a < b ? b : a", h: H::F3(|a, b, c| if a > c { c } else if a < b { b } else { a }) },
    Fun { name: "muladd", elt: None, c: "a * b + c", h: H::F3(|a, b, c| a * b + c) },
    Fun { name: "fma", elt: None, c: "fma(a, b, c)", h: H::F3(crate::jmath::fma) },
    b("<", "a < b", |a, b| t(a < b)),
    b("<=", "a <= b", |a, b| t(a <= b)),
    b(">", "a > b", |a, b| t(a > b)),
    b(">=", "a >= b", |a, b| t(a >= b)),
    b("==", "a == b", |a, b| t(a == b)),
    b("!=", "a != b", |a, b| t(a != b)),
    b("&", "a != 0 && b != 0", |a, b| t(a != 0.0 && b != 0.0)),
    b("|", "a != 0 || b != 0", |a, b| t(a != 0.0 || b != 0.0)),
    Fun { name: "!", elt: Some(Elt::B), c: "a == 0", h: H::F1(|a| t(a == 0.0)) },
    Fun { name: "isnan", elt: Some(Elt::B), c: "a != a", h: H::F1(|a| t(a.is_nan())) },
    Fun { name: "isfinite", elt: Some(Elt::B), c: "a - a == 0", h: H::F1(|a| t(a.is_finite())) },
    Fun { name: "isinf", elt: Some(Elt::B), c: "a == a && a - a != 0", h: H::F1(|a| t(a.is_infinite())) },
    Fun { name: "_phidiag", elt: None, c: "a", h: H::F1(|a| a) },
    m("sqrt", "sqrt(a)"),
    m("√", "sqrt(a)"),
    m("cbrt", "cbrt(a)"),
    m("exp", "exp(a)"),
    m("exp2", "exp2(a)"),
    m("exp10", "exp10(a)"),
    m("expm1", "expm1(a)"),
    m("log", "log(a)"),
    m("log2", "log2(a)"),
    m("log10", "log10(a)"),
    m("log1p", "log1p(a)"),
    m("sin", "sin(a)"),
    m("cos", "cos(a)"),
    m("tan", "tan(a)"),
    m("asin", "asin(a)"),
    m("acos", "acos(a)"),
    m("atan", "atan(a)"),
    m("sinh", "sinh(a)"),
    m("cosh", "cosh(a)"),
    m("tanh", "tanh(a)"),
    m("asinh", "asinh(a)"),
    m("acosh", "acosh(a)"),
    m("atanh", "atanh(a)"),
    m("sinpi", "sinpi(a)"),
    m("cospi", "cospi(a)"),
    m("deg2rad", "a * 0.017453292519943295"),
    m("rad2deg", "a * 57.29577951308232"),
    m("loggamma", "lgamma(a)"),
    m("lgamma", "lgamma(a)"),
    m("gamma", "tgamma(a)"),
    m("digamma", "digamma_(a)"),
    m("trigamma", "trigamma_(a)"),
    m("erf", "erf(a)"),
    m("erfc", "erfc(a)"),
    m("erfcx", "erfcx(a)"),
    m("erfinv", "erfinv(a)"),
    m("erfcinv", "erfcinv(a)"),
    m("log1mexp", "log1mexp_(a)"),
    m("log1pexp", "log1pexp_(a)"),
    m("logistic", "1 / (1 + exp(-a))"),
    m("logit", "log(a / (1 - a))"),
    m("inv", "1 / a"),
];
/// Functions the kernels may call, written out only for those that do.
const HELPERS: &[(&str, &str)] = &[
    ("act_(", concat!("typedef double R;\ntypedef long long I;\n", nn::activations!())),
    ("digamma_(", "__device__ double digamma_(double x) { double r = 0; if (x <= 0) { if (x == floor(x)) return NAN; r = -M_PI_ * cospi(x) / sinpi(x); x = 1 - x; } while (x < 10) { r -= 1 / x; x += 1; } double f = 1 / (x * x); return r + log(x) - 0.5 / x - f * (1.0/12 - f * (1.0/120 - f * (1.0/252 - f * (1.0/240 - f * (1.0/132 - f * (691.0/32760 - f / 12)))))); }\n"),
    ("trigamma_(", "__device__ double trigamma_(double x) { double r = 0, s = 1; if (x <= 0) { if (x == floor(x)) return INFINITY; double q = sinpi(x); r = M_PI_ * M_PI_ / (q * q); s = -1; x = 1 - x; } while (x < 10) { r += s / (x * x); x += 1; } double f = 1 / (x * x); return r + s * (1 / x + f / 2 + f / x * (1.0/6 - f * (1.0/30 - f * (1.0/42 - f * (1.0/30 - f * (5.0/66 - f * (691.0/2730 - f * 7.0/6))))))); }\n"),
    ("log1pexp_(", "__device__ double log1pexp_(double x) { return x <= -37 ? exp(x) : x <= 18 ? log1p(exp(x)) : x <= 33.3 ? x + exp(-x) : x; }\n"),
    ("log1mexp_(", "__device__ double log1mexp_(double x) { return x > -0.6931471805599453 ? log(-expm1(x)) : log1p(-exp(x)); }\n"),
];
/// What a kernel with the code `body` needs before it.
pub fn preamble(body: &str) -> String {
    let mut s = String::from("#define M_PI_ 3.141592653589793\n#ifndef NAN\n#define NAN (0.0/0.0)\n#endif\n#ifndef INFINITY\n#define INFINITY (1.0/0.0)\n#endif\n");
    for (name, code) in HELPERS {
        if body.contains(name) {
            s += code;
        }
    }
    s
}
/// The GPU for code that runs kernels of its own; nothing with the CPU standing in for one.
pub fn cuda_device() -> Result<Option<Rc<Cuda>>, String> {
    match device().map_err(|e| format!("no GPU to use: {e}"))? {
        Dev::Cuda(c) => Ok(Some(c)),
        Dev::Host => Ok(None),
    }
}
fn fun(name: &str, n: usize) -> Option<&'static Fun> {
    let arity = |f: &Fun| match f.h {
        H::M | H::F1(_) => 1,
        H::F2(_) => 2,
        H::F3(_) => 3,
    };
    let name = match name {
        "≤" => "<=",
        "≥" => ">=",
        "≠" => "!=",
        n => n,
    };
    FUNS.iter().find(|f| f.name == name && arity(f) == n)
}

// ------------------------------------------------------------------------------ the devices

enum Dev {
    Cuda(Rc<Cuda>),
    Host,
}
fn device() -> Result<Dev, String> {
    match std::env::var("TUAR_GPU").as_deref() {
        Ok("host") => Ok(Dev::Host),
        Ok("off") => Err("GPUs are turned off (TUAR_GPU=off)".into()),
        _ => cuda::get().map(Dev::Cuda),
    }
}
fn need(it: &Interp) -> Result<Dev, Ctrl> {
    device().map_err(|e| it.err(format!("no GPU to use: {e}")))
}
fn up<T>(it: &Interp, r: Result<T, String>) -> Result<T, Ctrl> {
    r.map_err(|e| it.err(e))
}

fn make(dims: Vec<usize>, elt: Elt, st: St) -> Rc<Array> {
    USED.store(true, Ordering::Relaxed);
    Rc::new(Array { dims, data: ArrData::Gpu(GpuBuf { elt, st: Rc::new(RefCell::new(st)), range: Rc::default() }) })
}
fn buf(a: &Array) -> &GpuBuf {
    match &a.data {
        ArrData::Gpu(b) => b,
        _ => unreachable!("not an array on the GPU"),
    }
}
fn count(dims: &[usize]) -> usize {
    dims.iter().product()
}
/// An array of the program's, on the GPU.
pub fn put(it: &Interp, a: &Array) -> Result<Rc<Array>, Ctrl> {
    let (elt, x) = match &a.data {
        ArrData::Gpu(b) => return Ok(Rc::new(Array { dims: a.dims.clone(), data: ArrData::Gpu(b.clone()) })),
        ArrData::F64(x) => (Elt::F, std::borrow::Cow::Borrowed(&x[..])),
        ArrData::I64(x) => (Elt::I, x.iter().map(|x| *x as f64).collect()),
        ArrData::Bool(x) => (Elt::B, x.iter().map(|x| t(*x)).collect()),
        ArrData::Any(_) => return Err(it.err("ArgumentError: only arrays of numbers can be put on the GPU")),
    };
    let st = match need(it)? {
        Dev::Cuda(c) => St::Dev(up(it, c.upload(&x))?),
        Dev::Host => St::Host(Rc::new(x.into_owned())),
    };
    Ok(make(a.dims.clone(), elt, st))
}
/// A value as an array on the GPU, if it is one or can be put there.
fn lift(it: &Interp, v: &Value) -> Result<Option<Rc<Array>>, Ctrl> {
    match v {
        Value::Gpu(a) => Ok(Some(a.clone())),
        Value::Arr(a) | Value::SArr(a) => put(it, a).map(Some),
        Value::Range(r) => put(it, &Array::from_values((0..r.len()).map(|i| r.get(i)).collect(), vec![r.len()])).map(Some),
        _ => Ok(None),
    }
}
/// The numbers of `a`, fetched from the device.
pub fn fetch(a: &Array) -> Result<Vec<f64>, String> {
    let n = count(&a.dims);
    match stored(a)? {
        St::Dev(m) => cuda::get()?.download(m.ptr, n),
        St::Host(v) => Ok(v[..n].to_vec()),
        St::Expr(_) => unreachable!(),
    }
}
/// `a` as an ordinary array.
pub fn host(a: &Array) -> Result<Array, String> {
    let ArrData::Gpu(b) = &a.data else { return Ok(a.clone()) };
    let x = fetch(a)?;
    let data = match b.elt {
        Elt::F => ArrData::F64(x),
        Elt::I => ArrData::I64(x.iter().map(|x| *x as i64).collect()),
        Elt::B => ArrData::Bool(x.iter().map(|x| *x != 0.0).collect()),
    };
    Ok(Array { dims: a.dims.clone(), data })
}

// ------------------------------------------------------------------------------ expressions

const SYMBOL: &str = "a function called with a dot on GPU arrays cannot branch on its argument (`if`, `&&`, `while`), or use it as an ordinary number. Use `ifelse(condition, x, y)`";
/// Expressions larger than this are computed before they grow further.
const LARGEST: usize = 80;

fn elt_of(a: &Arg, ints: bool) -> Elt {
    match a {
        Arg::A(a) => buf(a).elt,
        Arg::S(_) if ints => Elt::I,
        Arg::S(_) => Elt::F,
    }
}
/// f of the arguments, elementwise, with the shape `dims`; `ints`: the numbers among them are whole.
fn expr(f: &'static Fun, mut args: Vec<Arg>, dims: Vec<usize>, ints: bool) -> Result<Rc<Array>, String> {
    let elt = f.elt.unwrap_or_else(|| {
        let from = if f.name == "ifelse" { 1 } else { 0 };
        let es: Vec<Elt> = args[from..].iter().map(|a| elt_of(a, ints)).collect();
        if es.contains(&Elt::F) { Elt::F } else if es.iter().all(|e| *e == Elt::B) && matches!(f.name, "ifelse" | "identity" | "min" | "max" | "_phidiag") { Elt::B } else { Elt::I }
    });
    let size = |a: &Arg| match a {
        Arg::A(a) => match &*buf(a).st.borrow() {
            St::Expr(e) => e.size,
            _ => 1,
        },
        Arg::S(_) => 1,
    };
    if args.iter().map(size).sum::<usize>() > LARGEST {
        for a in &args {
            if let (Arg::A(x), true) = (a, size(a) > 8) {
                if !x.dims.is_empty() {
                    stored(x)?;
                }
            }
        }
    }
    // `identity` of an array is the array
    if let ("identity", [Arg::A(a)]) = (f.name, &args[..]) {
        if a.dims == dims {
            let Some(Arg::A(a)) = args.pop() else { unreachable!() };
            return Ok(a);
        }
    }
    let n = 1 + args.iter().map(size).sum::<usize>();
    Ok(make(dims, elt, St::Expr(Expr { fun: f, args, size: n })))
}

/// The code of one kernel's loop body.
struct Code {
    dims: Vec<usize>,
    params: String,
    body: String,
    args: Vec<KArg>,
    names: HashMap<*const RefCell<St>, String>,
    nd: bool,
    /// Parts of the expression to store on the way.
    keep: Vec<(GpuBuf, Rc<Mem>)>,
}
impl Code {
    fn new(dims: &[usize]) -> Code {
        Code { dims: dims.to_vec(), params: String::new(), body: String::new(), args: vec![], names: HashMap::new(), nd: false, keep: vec![] }
    }
    fn param(&mut self, a: KArg) -> String {
        let k = self.args.len();
        let (t, p) = match a {
            KArg::Ptr(_) => ("const double*", 'p'),
            KArg::I(_) => ("long long", 'n'),
            KArg::F(_) => ("double", 's'),
        };
        let _ = write!(self.params, ", {t} {p}{k}");
        self.args.push(a);
        format!("{p}{k}")
    }
    /// Where the element of an array of shape `dims` is that goes with element `i` of the result.
    fn place(&mut self, dims: &[usize]) -> String {
        let n = count(dims);
        if n == count(&self.dims) && (0..dims.len().max(self.dims.len())).all(|k| dims.get(k).unwrap_or(&1) == self.dims.get(k).unwrap_or(&1)) {
            return "i".into();
        }
        if n == 1 {
            return "0".into();
        }
        self.nd = true;
        let mut s = String::new();
        let mut step = 1;
        for (k, d) in dims.iter().enumerate() {
            if *d != 1 {
                if step == 1 {
                    let _ = write!(s, "+i{k}");
                } else {
                    let p = self.param(KArg::I(step as i64));
                    let _ = write!(s, "+i{k}*{p}");
                }
            }
            step *= d;
        }
        s
    }
    fn arg(&mut self, a: &Arg, uses: &HashMap<*const RefCell<St>, usize>, c: &Cuda) -> Result<String, String> {
        let a = match a {
            Arg::S(x) => return Ok(self.param(KArg::F(*x))),
            Arg::A(a) => a,
        };
        let key = Rc::as_ptr(&buf(a).st);
        if let Some(n) = self.names.get(&key) {
            return Ok(n.clone());
        }
        let st = buf(a).st.borrow();
        let name = format!("v{}", self.names.len());
        match &*st {
            St::Dev(m) => {
                let p = self.param(KArg::Ptr(m.ptr));
                let at = self.place(&a.dims);
                let _ = write!(self.body, "double {name} = {p}[{at}];\n");
            }
            St::Host(_) => return Err("internal error: an array of the reference in a kernel".into()),
            St::Expr(e) => {
                let xs: Vec<String> = e.args.iter().map(|a| self.arg(a, uses, c)).collect::<Result<_, _>>()?;
                let mut code = String::new();
                let mut last = ' ';
                let cs: Vec<char> = e.fun.c.chars().collect();
                for (k, ch) in cs.iter().enumerate() {
                    let word = |c: char| c.is_alphanumeric() || c == '_';
                    let alone = !word(last) && !cs.get(k + 1).is_some_and(|c| word(*c));
                    match ch {
                        'a'..='c' if alone => code += &xs[*ch as usize - 'a' as usize],
                        _ => code.push(*ch),
                    }
                    last = *ch;
                }
                // (named after its operands: they took names meanwhile)
                let name = format!("v{}", self.names.len());
                let _ = write!(self.body, "double {name} = {code};\n");
                let dims = &a.dims;
                if !dims.is_empty() && *dims == self.dims && self.keep.len() < 4 && matches!(e.fun.h, H::M) && Rc::strong_count(a) > uses.get(&key).copied().unwrap_or(0) {
                    let m = c.alloc(count(dims))?;
                    let q = self.param(KArg::Ptr(m.ptr));
                    let _ = write!(self.body, "((double*){q})[i] = {name};\n");
                    self.keep.push((buf(a).clone(), m));
                }
                drop(st);
                self.names.insert(key, name.clone());
                return Ok(name);
            }
        }
        drop(st);
        self.names.insert(key, name.clone());
        Ok(name)
    }
    fn source(&self, first: &str, before: &str, last: &str) -> String {
        let mut s = preamble(&self.body);
        let _ = write!(s, "extern \"C\" __global__ void k({first}{}{}) {{\n{before}", if self.nd { ", long long d0, long long d1" } else { "" }, self.params);
        if self.nd {
            s += "long long i0 = i % d0, i1 = (i / d0) % d1, i2 = i / (d0 * d1);\n";
        }
        s + &self.body + last
    }
    fn all_args(&mut self, first: Vec<KArg>) -> Vec<KArg> {
        let mut v = first;
        if self.nd {
            v.push(KArg::I(self.dims.first().copied().unwrap_or(1).max(1) as i64));
            v.push(KArg::I(self.dims.get(1).copied().unwrap_or(1).max(1) as i64));
        }
        v.append(&mut self.args);
        v
    }
    fn done(self) {
        for (b, m) in self.keep {
            *b.st.borrow_mut() = St::Dev(m);
        }
    }
}
/// How often each part of an expression is used in it.
fn uses(a: &Arg, out: &mut HashMap<*const RefCell<St>, usize>) {
    if let Arg::A(a) = a {
        let n = out.entry(Rc::as_ptr(&buf(a).st)).or_insert(0);
        *n += 1;
        if *n == 1 {
            if let St::Expr(e) = &*buf(a).st.borrow() {
                e.args.iter().for_each(|a| uses(a, out));
            }
        }
    }
}

/// The reference: the elements of `a` spread over the shape `dims`.
fn plain(a: &Arg, dims: &[usize], seen: &mut HashMap<*const RefCell<St>, Rc<Vec<f64>>>) -> Result<Rc<Vec<f64>>, String> {
    let n = count(dims);
    let a = match a {
        Arg::S(x) => return Ok(Rc::new(vec![*x; n])),
        Arg::A(a) => a,
    };
    let key = Rc::as_ptr(&buf(a).st);
    if let Some(v) = seen.get(&key) {
        return Ok(v.clone());
    }
    let v = match &*buf(a).st.borrow() {
        St::Host(v) => {
            let step: Vec<usize> = a.dims.iter().scan(1, |s, d| {
                let r = if *d == 1 { 0 } else { *s };
                *s *= d;
                Some(r)
            }).collect();
            Rc::new((0..n).map(|i| {
                let (mut i, mut at) = (i, 0);
                for (k, d) in dims.iter().enumerate() {
                    at += step.get(k).unwrap_or(&0) * (i % d);
                    i /= d;
                }
                v[at]
            }).collect::<Vec<f64>>())
        }
        St::Dev(_) => return Err("internal error: an array of the device in the reference".into()),
        St::Expr(e) => {
            let xs: Vec<Rc<Vec<f64>>> = e.args.iter().map(|a| plain(a, dims, seen)).collect::<Result<_, _>>()?;
            Rc::new(match e.fun.h {
                H::M => {
                    let f = MATH1.iter().find(|m| m.0 == e.fun.name).ok_or("internal error: unknown function")?.1;
                    xs[0].iter().map(|a| f(*a)).collect::<Vec<f64>>()
                }
                H::F1(f) => xs[0].iter().map(|a| f(*a)).collect(),
                H::F2(f) => xs[0].iter().zip(xs[1].iter()).map(|(a, b)| f(*a, *b)).collect(),
                H::F3(f) => (0..n).map(|i| f(xs[0][i], xs[1][i], xs[2][i])).collect(),
            })
        }
    };
    seen.insert(key, v.clone());
    Ok(v)
}

/// The stored data of `a`, computed now if it was not.
fn stored(a: &Array) -> Result<St, String> {
    let b = buf(a);
    match &*b.st.borrow() {
        St::Dev(m) => return Ok(St::Dev(m.clone())),
        St::Host(v) => return Ok(St::Host(v.clone())),
        St::Expr(_) if a.dims.is_empty() => return Err(SYMBOL.into()),
        St::Expr(_) => {}
    }
    let n = count(&a.dims);
    // (an array over the same buffer, for the walk)
    let root = Arg::A(Rc::new(Array { dims: a.dims.clone(), data: ArrData::Gpu(b.clone()) }));
    let st = match device()? {
        Dev::Host => St::Host(plain(&root, &a.dims, &mut HashMap::new())?),
        Dev::Cuda(c) => {
            let out = c.alloc(n)?;
            if n > 0 {
                let mut u = HashMap::new();
                uses(&root, &mut u);
                *u.get_mut(&Rc::as_ptr(&b.st)).unwrap() = usize::MAX;
                let mut k = Code::new(&a.dims);
                let v = k.arg(&root, &u, &c)?;
                let src = k.source("double* out, long long n", "long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\nif (i >= n) return;\n", &format!("out[i] = {v};\n}}\n"));
                let args = k.all_args(vec![KArg::Ptr(out.ptr), KArg::I(n as i64)]);
                c.run(&src, &args, n.div_ceil(256), 256)?;
                k.done();
            }
            St::Dev(out)
        }
    };
    *b.st.borrow_mut() = match &st {
        St::Dev(m) => St::Dev(m.clone()),
        St::Host(v) => St::Host(v.clone()),
        St::Expr(_) => unreachable!(),
    };
    Ok(st)
}
fn ptr(it: &Interp, a: &Array) -> Result<Rc<Mem>, Ctrl> {
    match up(it, stored(a))? {
        St::Dev(m) => Ok(m),
        _ => Err(it.err("internal error: not on the device")),
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Red {
    Sum,
    Max,
    Min,
}
/// The sum, or the largest or smallest element, of an expression, in one pass.
fn reduce(a: &Rc<Array>, red: Red) -> Result<f64, String> {
    let n = count(&a.dims);
    if a.dims.is_empty() {
        return Err(SYMBOL.into());
    }
    let (zero, join): (f64, fn(f64, f64) -> f64) = match red {
        Red::Sum => (0.0, |a, b| a + b),
        Red::Max => (f64::NEG_INFINITY, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.max(b) }),
        Red::Min => (f64::INFINITY, |a, b| if a.is_nan() || b.is_nan() { f64::NAN } else { a.min(b) }),
    };
    let c = match device()? {
        Dev::Host => return Ok(plain(&Arg::A(a.clone()), &a.dims, &mut HashMap::new())?.iter().fold(zero, |s, x| join(s, *x))),
        Dev::Cuda(c) => c,
    };
    if n == 0 {
        return Ok(zero);
    }
    let blocks = n.div_ceil(256).min(512);
    let mut u = HashMap::new();
    let root = Arg::A(a.clone());
    uses(&root, &mut u);
    // (this function's own references)
    *u.get_mut(&Rc::as_ptr(&buf(a).st)).unwrap() += 1;
    let mut k = Code::new(&a.dims);
    let v = k.arg(&root, &u, &c)?;
    let (init, op) = match red {
        Red::Sum => ("0.0", "x + y"),
        Red::Max => ("-INFINITY", "x != x ? x : y != y ? y : x > y ? x : y"),
        Red::Min => ("INFINITY", "x != x ? x : y != y ? y : x < y ? x : y"),
    };
    let part = c.alloc(blocks)?;
    let src = k.source(
        "double* out, long long n",
        &format!("__shared__ double sh[256];\ndouble acc = {init};\nfor (long long i = (long long)blockIdx.x * 256 + threadIdx.x; i < n; i += (long long)gridDim.x * 256) {{\n"),
        &format!("{{ double x = acc, y = {v}; acc = {op}; }}\n}}\nint t = threadIdx.x;\nsh[t] = acc;\nfor (int w = 128; w > 0; w /= 2) {{ __syncthreads(); if (t < w) {{ double x = sh[t], y = sh[t + w]; sh[t] = {op}; }} }}\nif (t == 0) out[blockIdx.x] = sh[0];\n}}\n"),
    );
    let args = k.all_args(vec![KArg::Ptr(part.ptr), KArg::I(n as i64)]);
    c.run(&src, &args, blocks, 256)?;
    k.done();
    let parts = c.download(part.ptr, blocks)?;
    Ok(if red == Red::Sum { pairwise(&parts) } else { parts.iter().fold(zero, |s, x| join(s, *x)) })
}
fn pairwise(x: &[f64]) -> f64 {
    if x.len() <= 8 { x.iter().sum() } else { pairwise(&x[..x.len() / 2]) + pairwise(&x[x.len() / 2..]) }
}

// ------------------------------------------------------------------------------- broadcasts

fn gpu(a: Rc<Array>) -> R {
    Ok(Value::Gpu(a))
}
fn shape(it: &Interp, dims: &[&[usize]]) -> Result<Vec<usize>, Ctrl> {
    let mut out = vec![1; dims.iter().map(|d| d.len()).max().unwrap_or(0)];
    for d in dims {
        for (k, d) in d.iter().enumerate() {
            if out[k] == 1 {
                out[k] = *d;
            } else if *d != 1 && *d != out[k] {
                return Err(it.err(format!("DimensionMismatch: arrays could not be broadcast to a common size; got dimensions {}", dims.iter().map(|d| format!("{d:?}")).collect::<Vec<_>>().join(" and "))));
            }
        }
    }
    if out.len() > 3 {
        return Err(it.err("GPU arrays have up to three dimensions"));
    }
    Ok(out)
}
/// The arguments of an elementwise function: arrays (put on the GPU) and numbers.
fn operands(it: &Interp, args: &[Value]) -> Result<Option<Vec<Arg>>, Ctrl> {
    args.iter().map(|a| match a {
        Value::Bool(_) | Value::Int(_) | Value::Float(_) => Ok(a.as_f64().or(if let Value::Bool(b) = a { Some(t(*b)) } else { None }).map(Arg::S)),
        a => Ok(lift(it, a)?.map(Arg::A)),
    }).collect()
}
fn elementwise(it: &Interp, f: &'static Fun, args: &[Value]) -> Result<Option<Rc<Array>>, Ctrl> {
    let Some(xs) = operands(it, args)? else { return Ok(None) };
    let dims = shape(it, &xs.iter().filter_map(|a| if let Arg::A(a) = a { Some(&a.dims[..]) } else { None }).collect::<Vec<_>>())?;
    let ints = !args.iter().any(|a| matches!(a, Value::Float(_)));
    if let ("^", [_, Value::Int(p @ (1 | 2 | 3))]) = (f.name, args) {
        let x = xs[0].clone();
        let mul = fun("*", 2).unwrap();
        let mut y = if let Arg::A(a) = &x { a.clone() } else { return Ok(None) };
        for _ in 1..*p {
            y = up(it, expr(mul, vec![Arg::A(y), x.clone()], dims.clone(), ints))?;
        }
        return Ok(Some(y));
    }
    // a scalar of another type does not make whole numbers of an array of Float64 (`elt_of`)
    up(it, expr(f, xs, dims, ints)).map(Some)
}
/// `f.(args...)` with an array on the GPU among the arguments.
pub fn broadcast(it: &mut Interp, f: &Value, op: Option<BinOp>, args: Vec<Value>, kw: Kw) -> R {
    let args: Vec<Value> = args.into_iter().map(|a| match a {
        Value::Cell(c) => cell_get(&c),
        a => a,
    }).collect();
    if args.iter().all(|a| if let Value::Gpu(a) = a { a.dims.is_empty() } else { !matches!(a, Value::Arr(_) | Value::SArr(_) | Value::Range(_)) }) {
        // dots inside a function called with a dot: its elements
        let mut args = args;
        return match op {
            Some(op) => {
                let fid = it.builtin_fid(op.name());
                let y = args.pop().unwrap();
                let x = args.pop().unwrap();
                it.binop(op, fid, x, y)
            }
            None => it.call_value(f, &mut args, kw),
        };
    }
    let name = match (op, f) {
        (Some(op), _) => Some(Sym::from(op.name())),
        (None, Value::Func(fid)) => it.builtin_name(*fid),
        _ => None,
    };
    if let (Some(name), true) = (&name, kw.is_empty()) {
        if let Some(f) = fun(name, args.len()) {
            if let Some(a) = elementwise(it, f, &args)? {
                return gpu(a);
            }
        }
    }
    // any other function: called on symbols for the elements
    let id = fun("identity", 1).unwrap();
    let mut dims = vec![];
    let mut symbols = vec![];
    for a in &args {
        symbols.push(match lift(it, a)? {
            Some(a) => {
                dims.push(a.dims.clone());
                Value::Gpu(up(it, expr(id, vec![Arg::A(a)], vec![], false))?)
            }
            None => a.clone(),
        });
    }
    let dims = shape(it, &dims.iter().map(|d| &d[..]).collect::<Vec<_>>())?;
    let x = match it.call_value(f, &mut symbols, kw)? {
        Value::Gpu(a) if a.dims.is_empty() => Arg::A(a),
        v @ (Value::Int(_) | Value::Float(_) | Value::Bool(_)) => operands(it, &[v])?.unwrap().pop().unwrap(),
        v => return Err(it.err(format!("a function called with a dot on GPU arrays must give a number for each element; this one gives a {}", it.type_name_of(&v)))),
    };
    gpu(up(it, expr(id, vec![x], dims, false))?)
}

// ------------------------------------------------------------------------------- functions

fn matrix(a: &Array) -> (usize, usize) {
    (a.dims.first().copied().unwrap_or(1), a.dims.get(1..).map_or(1, count))
}
/// op(A) op(B), where op transposes if `ta` or `tb` say so. `None` for the reference.
fn product(it: &Interp, a: &Array, ta: bool, b: &Array, tb: bool) -> Result<Rc<Array>, Ctrl> {
    let ((am, an), (bm, bn)) = (matrix(a), matrix(b));
    let (m, k) = if ta { (an, am) } else { (am, an) };
    let (k2, n) = if tb { (bn, bm) } else { (bm, bn) };
    if k != k2 {
        return Err(it.err(format!("DimensionMismatch: matrix A has dimensions ({m}, {k}), matrix B has dimensions ({k2}, {n})")));
    }
    let dims = if b.dims.len() == 1 && !tb { vec![m] } else { vec![m, n] };
    let st = match need(it)? {
        Dev::Cuda(c) => {
            let (pa, pb) = (ptr(it, a)?, ptr(it, b)?);
            St::Dev(up(it, c.gemm(ta, tb, m, n, k, pa.ptr, pb.ptr))?)
        }
        Dev::Host => {
            let (x, y) = (up(it, fetch(a))?, up(it, fetch(b))?);
            let (x, y) = (|i: usize, l: usize| if ta { x[l + i * am] } else { x[i + l * am] }, |l: usize, j: usize| if tb { y[j + l * bm] } else { y[l + j * bm] });
            St::Host(Rc::new((0..n).flat_map(|j| (0..m).map(move |i| (i, j))).map(|(i, j)| (0..k).map(|l| x(i, l) * y(l, j)).sum()).collect()))
        }
    };
    Ok(make(dims, Elt::F, st))
}
/// An array of shape `dims` whose element `i` the CUDA C code `body` stores in `out[i]`, given the
/// arrays `xs` as `x0`, `x1`, ... and numbers as `n0`, ...; `h` is the same for the reference.
fn kernel(it: &Interp, dims: Vec<usize>, elt: Elt, xs: &[&Array], ns: &[i64], body: &str, h: impl Fn(&[Vec<f64>], usize) -> f64) -> Result<Rc<Array>, Ctrl> {
    let n = count(&dims);
    let st = match need(it)? {
        Dev::Cuda(c) => {
            let ps: Vec<Rc<Mem>> = xs.iter().map(|x| ptr(it, x)).collect::<Result<_, _>>()?;
            let out = up(it, c.alloc(n))?;
            if n > 0 {
                let mut src = String::from("extern \"C\" __global__ void k(double* out, long long n");
                (0..xs.len()).for_each(|i| src += &format!(", const double* x{i}"));
                (0..ns.len()).for_each(|i| src += &format!(", long long n{i}"));
                src += ") {\nlong long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\nif (i >= n) return;\n";
                src += body;
                src += "\n}\n";
                let args: Vec<KArg> = [KArg::Ptr(out.ptr), KArg::I(n as i64)].into_iter().chain(ps.iter().map(|p| KArg::Ptr(p.ptr))).chain(ns.iter().map(|n| KArg::I(*n))).collect();
                up(it, c.run(&src, &args, n.div_ceil(256), 256))?;
            }
            St::Dev(out)
        }
        Dev::Host => {
            let xs: Vec<Vec<f64>> = xs.iter().map(|x| up(it, fetch(x))).collect::<Result<_, _>>()?;
            St::Host(Rc::new((0..n).map(|i| h(&xs, i)).collect()))
        }
    };
    Ok(make(dims, elt, st))
}
fn transposed(it: &Interp, a: &Array) -> Result<Rc<Array>, Ctrl> {
    let (m, n) = matrix(a);
    if a.dims.len() == 1 || m == 1 || n == 1 {
        return Ok(reshaped(a, vec![n, m]));
    }
    kernel(it, vec![n, m], buf(a).elt, &[a], &[m as i64, n as i64], "out[i] = x0[i / n1 + (i % n1) * n0];", |x, i| x[0][i / n + (i % n) * m])
}
/// The same data in another shape. (An expression is computed: its parts have the old shape.)
fn reshaped(a: &Array, dims: Vec<usize>) -> Rc<Array> {
    if dims != a.dims {
        let _ = stored(a);
    }
    Rc::new(Array { dims, data: ArrData::Gpu(buf(a).clone()) })
}
/// The elements of an n × n matrix on and below the diagonal, times 1 or `diag` (on it).
fn lower(it: &Interp, a: &Array, upper: bool, diag: f64) -> Result<Rc<Array>, Ctrl> {
    let (m, _) = matrix(a);
    let (u, h) = (upper as i64, (diag == 0.5) as i64);
    kernel(it, a.dims.clone(), Elt::F, &[a], &[m as i64, u, h], "long long r = i % n0, c = i / n0; out[i] = r == c ? (n2 ? 0.5 : 1.0) * x0[i] : (r > c) != (n1 != 0) ? x0[i] : 0.0;", |x, i| {
        let (r, c) = (i % m, i / m);
        if r == c { diag * x[0][i] } else if (r > c) != upper { x[0][i] } else { 0.0 }
    })
}
fn filled(it: &Interp, x: f64, dims: Vec<usize>, elt: Elt) -> Result<Rc<Array>, Ctrl> {
    let a = up(it, expr(fun("identity", 1).unwrap(), vec![Arg::S(x)], dims, elt == Elt::I))?;
    Ok(a)
}
/// `c` summed down to the shape `to`, over the dimensions where `to` has length 1.
fn summed(it: &Interp, c: &Rc<Array>, to: &[usize]) -> Result<Rc<Array>, Ctrl> {
    let ((m, n), (p, q)) = (matrix(c), matrix(&Array { dims: to.to_vec(), data: ArrData::F64(vec![]) }));
    if count(to) == count(&c.dims) {
        return Ok(reshaped(c, to.to_vec()));
    }
    if c.dims.len() > 2 {
        return Err(it.err("sums along a dimension are for GPU arrays of up to two dimensions"));
    }
    let r = if p == 1 && q == 1 {
        put(it, &Array::vec_f64(vec![up(it, reduce(c, Red::Sum))?]))?
    } else if q == 1 {
        product(it, c, false, &*filled(it, 1.0, vec![n], Elt::F)?, false)?
    } else {
        product(it, c, true, &*filled(it, 1.0, vec![m], Elt::F)?, false)?
    };
    Ok(reshaped(&r, to.to_vec()))
}
/// L \ B or L' \ B
fn tri_solve(it: &Interp, l: &Array, b: &Array, trans: bool) -> Result<Rc<Array>, Ctrl> {
    let ((n, m), (p, r)) = (matrix(l), matrix(b));
    if n != m || n != p {
        return Err(it.err("DimensionMismatch: arguments must have the same number of rows"));
    }
    let st = match need(it)? {
        Dev::Cuda(c) => {
            let (pl, pb) = (ptr(it, l)?, ptr(it, b)?);
            St::Dev(up(it, c.trsm(trans, n, r, pl.ptr, pb.ptr))?)
        }
        Dev::Host => {
            let (l, mut x) = (up(it, fetch(l))?, up(it, fetch(b))?);
            for x in x.chunks_exact_mut(n.max(1)) {
                for k in 0..n {
                    let i = if trans { n - 1 - k } else { k };
                    let s: f64 = if trans { (i + 1..n).map(|j| l[j + i * n] * x[j]).sum() } else { (0..i).map(|j| l[i + j * n] * x[j]).sum() };
                    x[i] = (x[i] - s) / l[i + i * n];
                }
            }
            St::Host(Rc::new(x))
        }
    };
    Ok(make(b.dims.clone(), Elt::F, st))
}
/// The lower Cholesky factor. Where A is not positive definite its first diagonal element is -1
/// (`_cholL` on the CPU marks the pivots that failed so).
fn chol(it: &mut Interp, a: &Array) -> Result<Rc<Array>, Ctrl> {
    let (n, m) = matrix(a);
    if n != m {
        return Err(it.err(format!("DimensionMismatch: _cholL: matrix is not square: dimensions are ({n}, {m})")));
    }
    match need(it)? {
        Dev::Cuda(c) => {
            let p = ptr(it, a)?;
            let (l, ok) = up(it, c.potrf(n, p.ptr))?;
            if !ok {
                // finite, and marked
                let x = make(vec![n, n], Elt::F, St::Dev(l));
                return kernel(it, vec![n, n], Elt::F, &[&x], &[n as i64], "out[i] = i % (n0 + 1) == 0 ? -1.0 : 0.0;", |_, _| 0.0);
            }
            lower(it, &make(vec![n, n], Elt::F, St::Dev(l)), false, 1.0)
        }
        Dev::Host => {
            let h = Value::Arr(Rc::new(up(it, host(a))?));
            let Value::Arr(l) = it.call_global("_cholL", &mut vec![h])? else { unreachable!() };
            put(it, &l)
        }
    }
}

/// One dimension of `A[...]`: which elements are taken.
enum Pick {
    All,
    One(usize),
    Some(Rc<Array>),
}
fn pick(it: &Interp, v: &Value, n: usize) -> Result<Pick, Ctrl> {
    let bad = |i: i64| it.err(format!("BoundsError: attempt to access {n} elements at index [{i}]"));
    Ok(match v {
        Value::Int(i) if *i >= 1 && *i as usize <= n => Pick::One(*i as usize - 1),
        Value::Int(i) => return Err(bad(*i)),
        Value::Sym(s) if &**s == ":" => Pick::All,
        Value::Func(_) => Pick::All,
        v => match lift(it, v)? {
            Some(a) if buf(&a).elt == Elt::I && a.dims.len() == 1 => {
                if count(&a.dims) > 0 {
                    // (looked for once: an index is usually data, used again and again)
                    let (lo, hi) = match buf(&a).range.get() {
                        Some(r) => r,
                        None => {
                            let r = (up(it, reduce(&a, Red::Min))?, up(it, reduce(&a, Red::Max))?);
                            buf(&a).range.set(Some(r));
                            r
                        }
                    };
                    if lo < 1.0 || hi > n as f64 {
                        return Err(bad(if lo < 1.0 { lo } else { hi } as i64));
                    }
                }
                Pick::Some(a)
            }
            _ => return Err(it.err("a GPU array is indexed with whole numbers, ranges and vectors of whole numbers (or `:`)")),
        },
    })
}
/// `A[idx...]`
pub fn getindex(it: &Interp, a: &Rc<Array>, idx: &[Value]) -> R {
    if idx.iter().all(|i| matches!(i, Value::Int(_))) && !idx.is_empty() {
        return Err(it.err("a GPU array cannot be read one element at a time: that would be very slow. Work on whole arrays (dots, sum, products), take a part with a range, or fetch it with `cpu(x)`"));
    }
    if a.dims.is_empty() {
        return Err(it.err(SYMBOL));
    }
    match idx {
        [i] => {
            let n = count(&a.dims);
            Ok(Value::Gpu(match pick(it, i, n)? {
                Pick::All => reshaped(a, vec![n]),
                Pick::One(_) => unreachable!(),
                Pick::Some(j) => kernel(it, j.dims.clone(), buf(a).elt, &[a, &j], &[], "out[i] = x0[(long long)x1[i] - 1];", |x, i| x[0][x[1][i] as usize - 1])?,
            }))
        }
        [i, j] if a.dims.len() == 2 => {
            let (m, n) = matrix(a);
            let (r, c) = (pick(it, i, m)?, pick(it, j, n)?);
            let mut dims = vec![];
            let mut size = |p: &Pick, n: usize| match p {
                Pick::All => dims.push(n),
                Pick::One(_) => {}
                Pick::Some(a) => dims.push(a.dims[0]),
            };
            size(&r, m);
            size(&c, n);
            let rows = match &r {
                Pick::All => m,
                Pick::One(_) => 1,
                Pick::Some(a) => a.dims[0],
            };
            let one = filled(it, 0.0, vec![1], Elt::I)?;
            let how = |p: &Pick| match p {
                Pick::All => (0, one.clone()),
                Pick::One(i) => (-1 - *i as i64, one.clone()),
                Pick::Some(a) => (1, a.clone()),
            };
            let ((hr, xr), (hc, xc)) = (how(&r), how(&c));
            gpu(kernel(it, dims, buf(a).elt, &[a, &xr, &xc], &[m as i64, rows as i64, hr, hc], "long long r = i % n1, c = i / n1; r = n2 < 0 ? -1 - n2 : n2 ? (long long)x1[r] - 1 : r; c = n3 < 0 ? -1 - n3 : n3 ? (long long)x2[c] - 1 : c; out[i] = x0[r + c * n0];", |x, i| {
                let at = |h: i64, x: &[f64], i: usize| if h < 0 { (-1 - h) as usize } else if h > 0 { x[i] as usize - 1 } else { i };
                x[0][at(hr, &x[1], i % rows) + at(hc, &x[2], i / rows) * m]
            })?)
        }
        _ => Err(it.err("this way of indexing has no GPU version: use `cpu(x)[...]`")),
    }
}
/// The pullback of `v[idx]`: a vector of n elements, s[i] added to element idx[i].
fn scatter(it: &Interp, s: &Array, idx: &Array, n: usize) -> Result<Rc<Array>, Ctrl> {
    let st = match need(it)? {
        Dev::Cuda(c) => {
            let (ps, pi) = (ptr(it, s)?, ptr(it, idx)?);
            let out = up(it, c.zeros(n))?;
            let m = count(&s.dims);
            if m > 0 {
                let src = "extern \"C\" __global__ void k(double* out, long long n, const double* s, const double* x) {\nlong long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;\nif (i < n) atomicAdd(out + ((long long)x[i] - 1), s[i]);\n}\n";
                up(it, c.run(src, &[KArg::Ptr(out.ptr), KArg::I(m as i64), KArg::Ptr(ps.ptr), KArg::Ptr(pi.ptr)], m.div_ceil(256), 256))?;
            }
            St::Dev(out)
        }
        Dev::Host => {
            let mut out = vec![0.0; n];
            up(it, fetch(s))?.iter().zip(up(it, fetch(idx))?).for_each(|(s, i)| out[i as usize - 1] += s);
            St::Host(Rc::new(out))
        }
    };
    Ok(make(vec![n], Elt::F, st))
}

fn number(a: &Array, x: f64) -> Value {
    match buf(a).elt {
        Elt::F => Value::Float(x),
        _ => Value::Int(x as i64),
    }
}

pub fn no_version(name: &str) -> String {
    format!("`{name}` has no GPU version for these arguments. Fetch the array first: `{name}(cpu(x))`")
}
/// The builtins `builtin` has a version of. (The others get the array as they would any value.)
const KNOWN: &[&str] = &[
    "gpu", "cpu", "collect", "copy", "size", "length", "isempty", "ndims", "eltype", "==", "isequal", "sum", "prod", "maximum", "minimum", "extrema", "mean", "median", "var", "std",
    "sort", "sort!", "sortperm", "cumsum", "reverse", "map", "any", "all", "count", "findall", "+", "-", "*", "/", "\\", "^", "dot", "norm", "adjoint", "transpose", "permutedims", "vec",
    "reshape", "zero", "diag", "diagm", "tr", "tril", "triu", "inv", "det", "logdet", "hcat", "vcat", "_accum", "_unbcast", "_bcastto", "_bassign", "_reshapeas", "_zeroslike", "_diagadj", "_tmul",
    "_outer", "_rowsum", "_phi", "_sym", "_ltrilouter", "_cholL", "_lsolve", "_lsolvet", "_cholrev", "_cholcheck", "_scatter", "_kern", "_kernrev", "#getindex",
];
/// Can compiled code call `name` with an array on the GPU?
pub fn handles(name: &str) -> bool {
    KNOWN.contains(&name)
}
pub fn knows(name: &str, args: &[Value]) -> bool {
    KNOWN.contains(&name) || (FUNS.iter().any(|f| f.name == name) && args.iter().any(|a| matches!(a, Value::Gpu(a) if a.dims.is_empty())))
}

/// The builtin `name` called with an array on the GPU among its arguments.
#[inline(never)]
pub fn builtin(it: &mut Interp, name: &str, args: &mut Vec<Value>, kw: Kw) -> R {
    let none = |it: &Interp| it.err(no_version(name));
    // inside a function called with a dot: symbols for elements
    if args.iter().any(|a| matches!(a, Value::Gpu(a) if a.dims.is_empty())) {
        if let (Some(f), true) = (fun(name, args.len()), kw.is_empty()) {
            if let Some(a) = elementwise(it, f, args)? {
                return gpu(a);
            }
        }
        return match (name, &args[..]) {
            ("+" | "*", [_, _, _, ..]) => {
                let f = fun(name, 2).unwrap();
                let mut acc = args[0].clone();
                for x in &args[1..] {
                    acc = Value::Gpu(elementwise(it, f, &[acc, x.clone()])?.ok_or_else(|| none(it))?);
                }
                Ok(acc)
            }
            ("one" | "zero", _) => Ok(Value::Float(t(name == "one"))),
            ("oftype" | "convert", [_, x]) => Ok(x.clone()),
            ("length", _) => Ok(Value::Int(1)),
            _ => Err(it.err(format!("`{name}` in a function called with a dot has no GPU version, or {SYMBOL}"))),
        };
    }
    let dims_kw = match kw {
        [] => None,
        [(k, v)] if &**k == "dims" => Some(to_i64(it, v)?),
        _ => return Err(none(it)),
    };
    if name == "cpu" || name == "collect" && args.len() == 1 {
        let Value::Gpu(a) = &args[0] else { return Ok(args[0].clone()) };
        return Ok(Value::Arr(Rc::new(up(it, host(a))?)));
    }
    let shape_of = |a: &Array| Value::tuple(a.dims.iter().map(|d| Value::Int(*d as i64)).collect());
    match (name, &args[..]) {
        ("gpu" | "copy", [Value::Gpu(a)]) => return gpu(a.clone()),
        ("size", [Value::Gpu(a)]) => return Ok(shape_of(a)),
        ("size", [Value::Gpu(a), d]) => {
            let d = to_i64(it, d)?;
            return Ok(Value::Int(a.dims.get(d.max(1) as usize - 1).copied().unwrap_or(1) as i64));
        }
        ("length", [Value::Gpu(a)]) => return Ok(Value::Int(count(&a.dims) as i64)),
        ("#getindex", [Value::Gpu(a), idx @ ..]) => return getindex(it, a, idx),
        ("#getindex", [Value::Arr(a), idx @ ..]) => return getindex(it, &put(it, a)?, idx),
        ("isempty", [Value::Gpu(a)]) => return Ok(Value::Bool(count(&a.dims) == 0)),
        ("ndims", [Value::Gpu(a)]) => return Ok(Value::Int(a.dims.len() as i64)),
        ("eltype", [Value::Gpu(a)]) => {
            return Ok(Value::Type(Rc::new(match buf(a).elt {
                Elt::F => Type::Float64,
                Elt::I => Type::Int64,
                Elt::B => Type::Bool,
            })))
        }
        ("==" | "isequal", [x, y]) => {
            let mut xs = vec![];
            for v in [x, y] {
                xs.push(if let Value::Gpu(a) = v { Value::Arr(Rc::new(up(it, host(a))?)) } else { v.clone() });
            }
            return it.call_global(name, &mut xs);
        }
        // (elements are never missing)
        ("any" | "all", [f @ Value::Func(g), x @ Value::Gpu(_)]) => {
            if matches!(&*it.fns[*g as usize].name, "ismissing" | "isnothing") {
                return Ok(Value::Bool(name == "all" && matches!(x, Value::Gpu(a) if count(&a.dims) == 0)));
            }
            let y = broadcast(it, &f.clone(), None, vec![x.clone()], &[])?;
            return builtin(it, name, &mut vec![y], kw);
        }
        ("any" | "all" | "count", [f @ Value::Closure(_), x @ Value::Gpu(_)]) | ("count", [f @ Value::Func(_), x @ Value::Gpu(_)]) => {
            let y = broadcast(it, &f.clone(), None, vec![x.clone()], &[])?;
            return builtin(it, name, &mut vec![y], kw);
        }
        ("any" | "all" | "count", [Value::Gpu(a)]) if buf(a).elt == Elt::B => {
            let n = up(it, reduce(a, Red::Sum))?;
            return Ok(match name {
                "any" => Value::Bool(n > 0.0),
                "all" => Value::Bool(n == count(&a.dims) as f64),
                _ => Value::Int(n as i64),
            });
        }
        ("sum", [f, _]) if !matches!(f, Value::Gpu(_)) => {
            let (f, x) = (f.clone(), args[1].clone());
            let y = broadcast(it, &f, None, vec![x], &[])?;
            return builtin(it, name, &mut vec![y], kw);
        }
        ("_unbcast", [Value::Gpu(c), v]) | ("_reshapeas", [Value::Gpu(c), v]) => {
            let to = match v {
                Value::Gpu(v) | Value::Arr(v) => v.dims.clone(),
                _ => return Err(none(it)),
            };
            let r = if name == "_unbcast" { summed(it, c, &to)? } else { reshaped(c, to) };
            // the adjoint of an array of the program's is one too
            return if matches!(v, Value::Arr(_)) { Ok(Value::Arr(Rc::new(up(it, host(&r))?))) } else { gpu(r) };
        }
        _ => {}
    }
    let mut xs: Vec<Option<Rc<Array>>> = vec![];
    for a in args.iter() {
        xs.push(lift(it, a)?);
    }
    let same = |it: &Interp, a: &Array, b: &Array| if a.dims == b.dims { Ok(()) } else { Err(it.err(format!("DimensionMismatch: dimensions must match: a has dims {:?}, b has dims {:?}", a.dims, b.dims))) };
    let id = fun("identity", 1).unwrap();
    Ok(Value::Gpu(match (name, &xs[..]) {
        ("+" | "-", [Some(a), Some(b)]) => {
            same(it, a, b)?;
            elementwise(it, fun(name, 2).unwrap(), args)?.unwrap()
        }
        ("_accum", [Some(a), Some(b)]) => {
            // (an empty one stands for zeros)
            if count(&a.dims) == 0 {
                b.clone()
            } else if count(&b.dims) == 0 {
                a.clone()
            } else {
                elementwise(it, fun("+", 2).unwrap(), args)?.unwrap()
            }
        }
        ("+", [Some(_), Some(_), ..]) | ("*", [_, _, _, ..]) => {
            let mut acc = args[0].clone();
            for x in args[1..].to_vec() {
                let fid = it.builtin_fid(name);
                acc = it.call_fid(fid, &mut vec![acc, x], &[], None)?;
            }
            return Ok(acc);
        }
        ("-", [Some(_)]) => elementwise(it, fun("-", 1).unwrap(), args)?.unwrap(),
        ("+", [Some(a)]) => a.clone(),
        ("*", [None, Some(_)]) | ("*" | "/", [Some(_), None]) => elementwise(it, fun(name, 2).unwrap(), args)?.ok_or_else(|| none(it))?,
        ("*", [Some(a), Some(b)]) if a.dims.len() == 2 => product(it, a, false, b, false)?,
        ("*", [Some(a), Some(b)]) if b.dims.len() == 2 && b.dims[0] == 1 => product(it, a, false, b, false)?,
        ("_tmul", [Some(a), Some(b)]) => {
            let r = product(it, a, true, b, false)?;
            if a.dims.len() == 1 && b.dims.len() == 1 {
                return Ok(Value::Float(up(it, fetch(&r))?[0]));
            }
            r
        }
        ("_tmul", [Some(a), Some(b), ..]) => {
            let mut acc = Value::Gpu(product(it, a, true, b, false)?);
            for x in args[2..].to_vec() {
                let fid = it.builtin_fid("*");
                acc = it.call_fid(fid, &mut vec![acc, x], &[], None)?;
            }
            return Ok(acc);
        }
        ("_outer", [Some(a), Some(b)]) => product(it, &reshaped(a, vec![count(&a.dims), 1]), false, &reshaped(b, vec![count(&b.dims), 1]), true)?,
        ("dot", [Some(_), Some(_)]) => {
            let m = elementwise(it, fun("*", 2).unwrap(), args)?.unwrap();
            return Ok(number(&m, up(it, reduce(&m, Red::Sum))?));
        }
        ("norm", [Some(a)]) => {
            let m = up(it, expr(fun("abs2", 1).unwrap(), vec![Arg::A(a.clone())], a.dims.clone(), false))?;
            return Ok(Value::Float(up(it, reduce(&m, Red::Sum))?.sqrt()));
        }
        ("sum" | "maximum" | "minimum" | "mean", [Some(a)]) if dims_kw.is_none() => {
            let red = match name {
                "maximum" => Red::Max,
                "minimum" => Red::Min,
                _ => Red::Sum,
            };
            if red != Red::Sum && count(&a.dims) == 0 {
                return Err(it.err("ArgumentError: reducing over an empty collection is not allowed"));
            }
            let s = up(it, reduce(a, red))?;
            return Ok(if name == "mean" { Value::Float(s / count(&a.dims) as f64) } else { number(a, s) });
        }
        ("sum" | "mean", [Some(a)]) => {
            let d = dims_kw.unwrap();
            let (m, n) = matrix(a);
            let (to, k) = match d {
                1 => (vec![1, n], m),
                2 => (vec![m, 1], n),
                _ => return Err(none(it)),
            };
            let to = if a.dims.len() == 1 { vec![to[0]] } else { to };
            let s = summed(it, a, &to)?;
            if name == "mean" { up(it, expr(fun("/", 2).unwrap(), vec![Arg::A(s), Arg::S(k as f64)], to, false))? } else { s }
        }
        ("_rowsum", [Some(a)]) => summed(it, a, &[matrix(a).0])?,
        ("var" | "std", [Some(a)]) if dims_kw.is_none() => {
            let n = count(&a.dims) as f64;
            let mean = up(it, reduce(a, Red::Sum))? / n;
            let d = up(it, expr(fun("-", 2).unwrap(), vec![Arg::A(a.clone()), Arg::S(mean)], a.dims.clone(), false))?;
            let v = up(it, reduce(&up(it, expr(fun("abs2", 1).unwrap(), vec![Arg::A(d)], a.dims.clone(), false))?, Red::Sum))? / (n - 1.0);
            return Ok(Value::Float(if name == "std" { v.sqrt() } else { v }));
        }
        ("adjoint" | "transpose" | "permutedims", [Some(a)]) => transposed(it, a)?,
        ("vec", [Some(a)]) => reshaped(a, vec![count(&a.dims)]),
        ("reshape", [Some(a), ..]) => {
            let mut dims: Vec<usize> = vec![];
            for d in &args[1..] {
                match d {
                    Value::Tuple(t) => {
                        for d in t.iter() {
                            dims.push(to_i64(it, d)?.max(0) as usize);
                        }
                    }
                    Value::Sym(_) | Value::Func(_) => dims.push(usize::MAX),
                    d => dims.push(to_i64(it, d)?.max(0) as usize),
                }
            }
            let known: usize = dims.iter().filter(|d| **d != usize::MAX).product();
            dims.iter_mut().filter(|d| **d == usize::MAX).for_each(|d| *d = count(&a.dims) / known.max(1));
            if count(&dims) != count(&a.dims) {
                return Err(it.err(format!("DimensionMismatch: new dimensions {dims:?} must be consistent with array size {}", count(&a.dims))));
            }
            reshaped(a, dims)
        }
        ("zero", [Some(a)]) => filled(it, 0.0, a.dims.clone(), buf(a).elt)?,
        ("_zeroslike", [Some(a)]) => filled(it, 0.0, a.dims.clone(), Elt::F)?,
        ("_bcastto" | "_bassign", [x, Some(d)]) => {
            let x = match x {
                Some(x) => Arg::A(x.clone()),
                None => Arg::S(to_f64(it, &args[0])?),
            };
            if let Arg::A(x) = &x {
                if shape(it, &[&x.dims, &d.dims])? != d.dims {
                    return Err(it.err(format!("DimensionMismatch: array could not be broadcast to match destination of size {:?}", d.dims)));
                }
            }
            let r = up(it, expr(id, vec![x], d.dims.clone(), false))?;
            if let Value::Arr(_) = &args[1] {
                return Ok(Value::Arr(Rc::new(up(it, host(&r))?)));
            }
            r
        }
        ("_diagadj", [x, Some(a)]) => {
            // s on the diagonal of a matrix like A
            let (m, n) = matrix(a);
            let s = match x {
                Some(x) => x.clone(),
                None => filled(it, to_f64(it, &args[0])?, vec![m.min(n)], Elt::F)?,
            };
            kernel(it, a.dims.clone(), Elt::F, &[&s], &[m as i64], "out[i] = i % n0 == i / n0 ? x0[i / n0] : 0.0;", |x, i| if i % m == i / m { x[0][i / m] } else { 0.0 })?
        }
        ("diagm", [Some(d)]) if d.dims.len() == 1 => {
            let n = d.dims[0];
            kernel(it, vec![n, n], buf(d).elt, &[d], &[n as i64], "out[i] = i % n0 == i / n0 ? x0[i / n0] : 0.0;", |x, i| if i % n == i / n { x[0][i / n] } else { 0.0 })?
        }
        ("diag", [Some(a)]) if a.dims.len() == 2 => {
            let (m, n) = matrix(a);
            kernel(it, vec![m.min(n)], buf(a).elt, &[a], &[m as i64], "out[i] = x0[i * (n0 + 1)];", |x, i| x[0][i * (m + 1)])?
        }
        ("tr", [Some(_)]) => {
            let d = builtin(it, "diag", args, &[])?;
            return builtin(it, "sum", &mut vec![d], &[]);
        }
        ("tril" | "triu", [Some(a)]) => lower(it, a, name == "triu", 1.0)?,
        ("_phi", [Some(a)]) => lower(it, a, false, 0.5)?,
        ("_sym", [Some(a)]) => {
            let n = matrix(a).0;
            kernel(it, a.dims.clone(), Elt::F, &[a], &[n as i64], "out[i] = 0.5 * (x0[i] + x0[i / n0 + (i % n0) * n0]);", |x, i| 0.5 * (x[0][i] + x[0][i / n + (i % n) * n]))?
        }
        ("_ltrilouter", [Some(a), Some(b)]) => {
            let two = |a: &Rc<Array>| if a.dims.len() == 1 { reshaped(a, vec![a.dims[0], 1]) } else { a.clone() };
            lower(it, &*product(it, &two(a), false, &two(b), true)?, false, 1.0)?
        }
        ("_cholL", [Some(a)]) => chol(it, a)?,
        ("_lsolve" | "_lsolvet", [Some(l), Some(b)]) => tri_solve(it, l, b, name == "_lsolvet")?,
        ("_cholrev", [Some(l), Some(s)]) => {
            // as adlinalg.rs: P = Φ(Lᵀ tril(L̄)); sym(L⁻ᵀ P L⁻¹)
            let p = lower(it, &*product(it, l, true, &*lower(it, s, false, 1.0)?, false)?, false, 0.5)?;
            let q = tri_solve(it, l, &*transposed(it, &*tri_solve(it, l, &p, true)?)?, true)?;
            return builtin(it, "_sym", &mut vec![Value::Gpu(q)], &[]);
        }
        ("_cholcheck", [Some(_), Some(l)]) => {
            if up(it, reduce(&kernel(it, vec![1], Elt::F, &[l], &[], "out[i] = x0[0];", |x, _| x[0][0])?, Red::Min))? < 0.0 {
                return Err(it.err("PosDefException: matrix is not positive definite; Factorization failed."));
            }
            return Ok(Value::Nothing);
        }
        ("_scatter", [Some(s), Some(i), ..]) => {
            let n = to_i64(it, &args[2])? as usize;
            scatter(it, s, i, n)?
        }
        ("_kern", [Some(x), Some(z), ell, None]) => {
            let ((n, p), (m, q)) = (matrix(x), matrix(z));
            let ell = match ell {
                Some(l) => l.clone(),
                None => filled(it, to_f64(it, &args[2])?, vec![1], Elt::F)?,
            };
            let (l, kind) = (count(&ell.dims), to_i64(it, &args[3])?);
            if p != q || !(l == 1 || l == p) {
                return Err(it.err(format!("DimensionMismatch: a covariance between {n} rows of {p} columns and {m} rows of {q}, with {l} length scales")));
            }
            if let Dev::Host = need(it)? {
                return on_host(it, name, args);
            }
            kernel(it, vec![n, m], Elt::F, &[x, z, &ell], &[n as i64, m as i64, p as i64, l as i64, kind], &format!("{KERN}out[i] = {KVALUE};"), |_, _| 0.0)?
        }
        ("_kernrev", [Some(s), Some(x), Some(z), Some(ell), None]) => {
            let ((n, p), (m, _)) = (matrix(x), matrix(z));
            let (l, kind) = (count(&ell.dims), to_i64(it, &args[4])?);
            if let Dev::Host = need(it)? {
                return on_host(it, name, args);
            }
            // W = S ∘ k'(r²), then for each scale Σ W ∘ (x - z)², one pass each
            let w = kernel(it, vec![n, m], Elt::F, &[x, z, ell, s], &[n as i64, m as i64, p as i64, l as i64, kind], &format!("{KERN}out[i] = x3[i] * ({KSLOPE});"), |_, _| 0.0)?;
            let mut g = vec![0.0; l];
            let scale = up(it, fetch(ell))?;
            for d in 0..p {
                let col = |a: &Rc<Array>| getindex(it, a, &[Value::Sym(Sym::from(":")), Value::Int(d as i64 + 1)]);
                let (Value::Gpu(a), Value::Gpu(b)) = (col(x)?, col(z)?) else { unreachable!() };
                let diff = up(it, expr(fun("-", 2).unwrap(), vec![Arg::A(a), Arg::A(reshaped(&b, vec![1, m]))], vec![n, m], false))?;
                let sq = up(it, expr(fun("abs2", 1).unwrap(), vec![Arg::A(diff)], vec![n, m], false))?;
                let e = up(it, expr(fun("*", 2).unwrap(), vec![Arg::A(w.clone()), Arg::A(sq)], vec![n, m], false))?;
                let k = if l == 1 { 0 } else { d };
                g[k] -= 2.0 * up(it, reduce(&e, Red::Sum))? / scale[k].powi(3);
            }
            return Ok(Value::Arr(Rc::new(Array::vec_f64(g))));
        }
        _ => return Err(none(it)),
    }))
}
/// r² between row i % n0 of x0 and row i / n0 of x1, scaled by x2; k(r) and its slope as in gp.rs
const KERN: &str = "long long a = i % n0, b = i / n0; double r2 = 0;\nfor (int d = 0; d < n2; d++) { double e = (x0[a + d * n0] - x1[b + d * n1]) / x2[n3 == 1 ? 0 : d]; r2 += e * e; }\ndouble s = sqrt((n4 == 1 ? 5.0 : n4 == 2 ? 3.0 : 1.0) * r2);\n";
const KVALUE: &str = "n4 == 0 ? exp(-0.5 * r2) : n4 == 1 ? (1 + s + s * s / 3) * exp(-s) : n4 == 2 ? (1 + s) * exp(-s) : exp(-s)";
const KSLOPE: &str = "n4 == 0 ? -0.5 * exp(-0.5 * r2) : n4 == 1 ? -5.0 / 6 * (1 + s) * exp(-s) : n4 == 2 ? -1.5 * exp(-s) : -0.5 * exp(-s) / (s > 1e-150 ? s : 1e-150)";

/// The reference for a function too involved to write twice: the CPU's.
fn on_host(it: &mut Interp, name: &str, args: &[Value]) -> R {
    let mut xs = vec![];
    for a in args {
        xs.push(if let Value::Gpu(a) = a { Value::Arr(Rc::new(up(it, host(a))?)) } else { a.clone() });
    }
    match it.call_global(name, &mut xs)? {
        Value::Arr(a) if a.dims.len() == 2 => gpu(put(it, &a)?),
        v => Ok(v),
    }
}

// --------------------------------------------------------------------- what programs call

/// `gpu(x)`: the array x on the GPU.
fn b_gpu(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "gpu", a, 1, 1)?;
    match lift(it, &a[0])? {
        Some(x) => gpu(x),
        None => Err(it.err(format!("gpu: expected an array of numbers, not a {}", it.type_name_of(&a[0])))),
    }
}
/// `cpu(x)`: x as an ordinary array. (Arrays on the GPU go to `builtin`.)
fn b_cpu(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "cpu", a, 1, 1)?;
    Ok(a[0].clone())
}
fn b_has_gpu(_: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Ok(Value::Bool(device().is_ok()))
}
/// `gpu_info()`: (name, free and total memory in GB)
fn b_gpu_info(it: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    let (name, free, total) = match need(it)? {
        Dev::Host => ("CPU standing in for a GPU".to_string(), 0, 0),
        Dev::Cuda(c) => {
            let (f, t) = c.memory();
            (c.name(), f, t)
        }
    };
    let gb = |b: usize| Value::Float((b as f64 / 1e8).round() / 10.0);
    Ok(Value::NamedTuple(Rc::new((["name", "free_gb", "total_gb"].iter().map(|s| Sym::from(*s)).collect(), vec![Value::str(&name), gb(free), gb(total)]))))
}
/// `gpu_sync()`: wait until the GPU has done all it was asked to (for timing).
fn b_gpu_sync(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    for x in a.iter() {
        if let Value::Gpu(x) = x {
            up(it, stored(x))?;
        }
    }
    if let Dev::Cuda(c) = need(it)? {
        up(it, c.sync())?;
    }
    Ok(Value::Nothing)
}
fn b_scatter(it: &mut Interp, _: &mut Vec<Value>, _: Kw) -> R {
    Err(it.err("_scatter: for arrays on the GPU"))
}
pub fn register(it: &mut Interp) {
    let table: &[(&str, crate::interp::Builtin)] = &[("gpu", b_gpu), ("cpu", b_cpu), ("has_gpu", b_has_gpu), ("gpu_info", b_gpu_info), ("gpu_sync", b_gpu_sync), ("_scatter", b_scatter)];
    for (name, f) in table {
        it.def_builtin(name, *f);
    }
}
