//! `ccall` against C-ABI functions defined here (so the tests need no C compiler): argument and
//! struct passing, in-out arrays, `Ref`s, strings, finalizers and errors. See docs/ccall.md.
use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicI32, Ordering::SeqCst};
use tuar_vm::Interp;
use tuar_vm::ffi::{ptr_type, ptr_value};
use tuar_vm::value::Type;

#[repr(C)]
#[derive(Clone, Copy)]
struct Buf {
    ptr: *mut c_void,
    len: usize,
    cap: usize,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct P2 {
    x: f64,
    y: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct Mix {
    a: i32,
    b: f64,
}
#[repr(C)]
#[derive(Clone, Copy)]
struct I2 {
    a: i32,
    b: i32,
}
#[repr(C)]
struct Opts {
    name: *const c_char,
    labels: *const *const c_char,
    v: *const f64,
    ext: [f64; 4],
    n: i32,
}
#[repr(C)]
struct Acc {
    count: i32,
    total: f64,
}

unsafe fn len(s: *const c_char) -> usize {
    unsafe { CStr::from_ptr(s).to_bytes().len() }
}

#[allow(clippy::too_many_arguments)]
extern "C" fn many(a: f64, b: i32, c: f64, d: u8, e: f64, f: i64, g: f32, h: i16, i: f64, j: f64, k: f64, l: f64, m: f64, n: i32, o: i8) -> f64 {
    let rest = [b as f64, c, d as f64, e, f as f64, g as f64, h as f64, i, j, k, l, m, n as f64, o as f64];
    a + rest.iter().enumerate().map(|(k, x)| (k + 2) as f64 * x).sum::<f64>()
}
extern "C" fn add(a: i32, b: i32) -> i32 {
    a + b
}
extern "C" fn halff(x: f32) -> f32 {
    x / 2.0
}
extern "C" fn negate(b: bool) -> bool {
    !b
}
unsafe extern "C" fn scale(v: *mut f64, n: usize, k: f64) {
    unsafe { std::slice::from_raw_parts_mut(v, n) }.iter_mut().for_each(|x| *x *= k);
}
unsafe extern "C" fn bytes_inc(v: *mut u8, n: usize) {
    unsafe { std::slice::from_raw_parts_mut(v, n) }.iter_mut().for_each(|x| *x = x.wrapping_add(1));
}
unsafe extern "C" fn minmax(v: *const f64, n: usize, lo: *mut f64, hi: *mut f64) {
    unsafe {
        let v = std::slice::from_raw_parts(v, n);
        *lo = v.iter().copied().fold(f64::MAX, f64::min);
        *hi = v.iter().copied().fold(f64::MIN, f64::max);
    }
}
extern "C" fn make_buf(n: usize) -> Buf {
    Buf { ptr: n as *mut c_void, len: n + 1, cap: n + 2 }
}
extern "C" fn sum_buf(b: Buf) -> usize {
    b.ptr as usize + b.len + b.cap
}
extern "C" fn swap2(p: P2) -> P2 {
    P2 { x: p.y, y: p.x }
}
extern "C" fn mixit(k: i32, m: Mix) -> Mix {
    Mix { a: m.a * k, b: m.b * k as f64 }
}
extern "C" fn swapi(p: I2) -> I2 {
    I2 { a: p.b, b: p.a }
}
extern "C" fn after_structs(a: f64, m: Mix, b: Buf, p: P2, z: f64) -> f64 {
    a + m.a as f64 + m.b + b.len as f64 + p.x * p.y + z
}
unsafe extern "C" fn total_len(s: *const *const c_char, n: usize) -> usize {
    unsafe { std::slice::from_raw_parts(s, n).iter().map(|s| len(*s)).sum() }
}
unsafe extern "C" fn use_opts(o: *const Opts) -> f64 {
    unsafe {
        let o = &*o;
        let n = o.n as usize;
        o.n as f64 + len(o.name) as f64 + total_len(o.labels, n) as f64 + std::slice::from_raw_parts(o.v, n).iter().sum::<f64>() + o.ext.iter().sum::<f64>()
    }
}
unsafe extern "C" fn acc_add(a: *mut Acc, x: f64) {
    unsafe {
        (*a).count += 1;
        (*a).total += x;
    }
}
extern "C" fn greeting() -> *const c_char {
    c"héllo".as_ptr()
}
extern "C" fn null_string() -> *const c_char {
    std::ptr::null()
}

static LIVE: AtomicI32 = AtomicI32::new(0);
extern "C" fn obj_new(v: i32) -> *mut c_void {
    LIVE.fetch_add(1, SeqCst);
    Box::into_raw(Box::new(v)) as *mut c_void
}
unsafe extern "C" fn obj_free(p: *mut c_void) {
    LIVE.fetch_sub(1, SeqCst);
    drop(unsafe { Box::from_raw(p as *mut i32) });
}
unsafe extern "C" fn obj_get(p: *mut c_void) -> i32 {
    unsafe { *(p as *mut i32) }
}
extern "C" fn obj_live() -> i32 {
    LIVE.load(SeqCst)
}

fn interp() -> Interp {
    let mut it = Interp::new();
    it.capture = true;
    macro_rules! functions {
        ($($f:ident),*) => { $( it.set_global(concat!("c_", stringify!($f)), ptr_value($f as *const () as usize, ptr_type(Type::Nothing))); )* };
    }
    functions!(many, add, halff, negate, scale, bytes_inc, minmax, make_buf, sum_buf, swap2, mixit, swapi, after_structs, total_len, use_opts, acc_add, greeting, null_string, obj_new, obj_free, obj_get, obj_live);
    it
}

fn run(src: &str) -> String {
    let mut it = interp();
    let r = it.run_source(src);
    let mut out = String::from_utf8_lossy(&it.out).to_string();
    if let Err(e) = r {
        out.push_str(&format!("<ERROR> {}", e.msg));
    }
    out
}

const TYPES: &str = "
struct Buf; ptr::Ptr{Cvoid}; len::Csize_t; cap::Csize_t; end
struct P2; x::Cdouble; y::Cdouble; end
struct Mix; a::Cint; b::Cdouble; end
struct I2; a::Cint; b::Cint; end
struct Opts; name::Cstring; labels::Ptr{Cstring}; v::Ptr{Cdouble}; ext::NTuple{4, Cdouble}; n::Cint; end
mutable struct Acc; count::Cint; total::Cdouble; end
";

#[test]
fn numbers() {
    let s = run("println(ccall(c_many, Cdouble, (Cdouble, Cint, Cdouble, UInt8, Cdouble, Int64, Cfloat, Int16, Cdouble, Cdouble, Cdouble, Cdouble, Cdouble, Cint, Int8), 1.0, -2, 3.0, 200, 5.0, -6, 7.5, -8, 9.0, 10.0, 11.0, 12.0, 13.0, -14, -15))\n");
    assert_eq!(s, "977.5\n");
    assert_eq!(run("println(ccall(c_add, Cint, (Cint, Cint), 2, -44), \" \", @ccall($c_add(-5::Cint, 3::Cint)::Cint))"), "-42 -2\n");
    assert_eq!(run("println(ccall(c_halff, Cfloat, (Cfloat,), 3), \" \", ccall(c_negate, Bool, (Bool,), true))"), "1.5 false\n");
}

/// An array variable is in-out: C's writes are seen in it and not in its copies.
#[test]
fn arrays() {
    let s = run("v = [1.0, 2.0]; w = v\nccall(c_scale, Cvoid, (Ptr{Cdouble}, Csize_t, Cdouble), v, 2, 10)\nprintln(v, w)\nb = UInt8[1, 255]\nccall(c_bytes_inc, Cvoid, (Ptr{UInt8}, Csize_t), b, 2)\nprintln(Int(b[1]), Int(b[2]))\n");
    assert_eq!(s, "[10.0, 20.0][1.0, 2.0]\n20\n");
    let s = run("function scaled!(h, x, k)\n ccall(c_scale, Cvoid, (Ptr{Cdouble}, Csize_t, Cdouble), x, length(x), k)\n nothing\nend\nv = [1.0, 2.0]\nscaled!(0, v, 3)\nprintln(v)\n");
    assert_eq!(s, "[3.0, 6.0]\n");
    let s = run("lo, hi = Ref{Cdouble}(), Ref(0.0)\nccall(c_minmax, Cvoid, (Ptr{Cdouble}, Csize_t, Ref{Cdouble}, Ptr{Cdouble}), [3.0, 1.0, 2.0], 3, lo, hi)\nprintln(lo[], hi[])\n");
    assert_eq!(s, "1.03.0\n");
}

#[test]
fn structs() {
    let s = run(&format!("{TYPES}
b = ccall(c_make_buf, Buf, (Csize_t,), 5)
println(Int(b.len), \" \", Int(b.cap), \" \", Int(ccall(c_sum_buf, Csize_t, (Buf,), b)))
println(ccall(c_swap2, P2, (P2,), P2(1, 2)), ccall(c_mixit, Mix, (Cint, Mix), 3, Mix(2, 1.5)), ccall(c_swapi, I2, (I2,), I2(1, -2)))
println(ccall(c_after_structs, Cdouble, (Cdouble, Mix, Buf, P2, Cdouble), 1, Mix(2, 3), Buf(C_NULL, 4, 0), P2(5, 6), 7))
names = [\"a\", \"bcd\"]
println(Int(ccall(c_total_len, Csize_t, (Ptr{{Cstring}}, Csize_t), names, 2)))
ptrs = Cstring[Base.unsafe_convert(Cstring, s) for s in names]
xs = [0.5, 0.25]
o = Ref(Opts(Base.unsafe_convert(Cstring, \"name\"), pointer(ptrs), pointer(xs), (1.0, 2.0, 3.0, 4.0), 2))
println(ccall(c_use_opts, Cdouble, (Ptr{{Opts}},), o))
acc = Acc(0, 0)
for x in 1:3
    ccall(c_acc_add, Cvoid, (Ref{{Acc}}, Cdouble), acc, x)
end
println(acc.count, \" \", acc.total, \" \", sizeof(Opts))
"));
    assert_eq!(s, "6 7 18\nP2(2.0, 1.0)Mix(6, 4.5)I2(-2, 1)\n47.0\n4\n20.75\n3 6.0 64\n");
}

#[test]
fn strings_and_pointers() {
    let s = run("println(unsafe_string(ccall(c_greeting, Cstring, ())), \" \", ccall(c_null_string, Cstring, ()) == C_NULL)\nxs = [0.5, 0.25]\nq = pointer(xs)\nprintln(unsafe_load(q, 2), \" \", unsafe_load(q + 8), \" \", unsafe_wrap(Array, q, 2))\nout = Vector{UInt8}(undef, 2)\nunsafe_copyto!(pointer(out), pointer(\"ok\"), 2)\nprintln(String(out), \" \", unsafe_string(pointer(out), 1))\n");
    assert_eq!(s, "héllo true\n0.25 0.25 [0.5, 0.25]\nok o\n");
    // the C library, by name, and a variadic function
    let s = run("println(Int(ccall(:strlen, Csize_t, (Cstring,), \"four\")))\nout = zeros(UInt8, 64)\nn = @ccall sprintf(out::Ptr{UInt8}, \"%d-%s-%.2f\"::Cstring; 7::Cint, \"xy\"::Cstring, 1.5::Cdouble)::Cint\nprintln(n, \" \", unsafe_string(pointer(out)))\n");
    assert_eq!(s, "4\n9 7-xy-1.50\n");
}

#[test]
fn finalizers() {
    let src = "mutable struct Obj; p::Ptr{Cvoid}; end
Base.unsafe_convert(::Type{Ptr{Cvoid}}, o::Obj) = o.p
function use(k)
    o = Obj(ccall(c_obj_new, Ptr{Cvoid}, (Cint,), k))
    finalizer(x -> ccall(c_obj_free, Cvoid, (Ptr{Cvoid},), x), o)
    ccall(c_obj_get, Cint, (Ptr{Cvoid},), o)
end
println(use(42), ccall(c_obj_live, Cint, ()))
GC.gc()
println(ccall(c_obj_live, Cint, ()))
for i in 1:500
    use(i)
end
println(ccall(c_obj_live, Cint, ()) < 40)
kept = Obj(ccall(c_obj_new, Ptr{Cvoid}, (Cint,), 1))
finalizer(x -> ccall(c_obj_free, Cvoid, (Ptr{Cvoid},), x), kept)
GC.gc()
println(ccall(c_obj_live, Cint, ()))
";
    let mut it = interp();
    it.run_source(src).unwrap_or_else(|e| panic!("{}", e.msg));
    assert_eq!(String::from_utf8_lossy(&it.out), "421\n0\ntrue\n1\n");
    // at exit, also those still in use
    tuar_vm::ffi::run_finalizers(&mut it, true);
    assert_eq!(LIVE.load(SeqCst), 0);
}

#[test]
fn errors() {
    for (src, want) in [
        ("ccall((:f, \"no_such_library\"), Cint, ())", "could not load library \"no_such_library\""),
        ("ccall(:no_such_function_, Cint, ())", "could not load symbol \"no_such_function_\""),
        ("ccall(C_NULL, Cint, ())", "C_NULL"),
        ("ccall(c_add, Cint, (Cint, Cint), 1)", "2 argument types but 1 arguments"),
        ("ccall(c_scale, Cvoid, (Ptr{Cdouble}, Csize_t, Cdouble), [1, 2], 2, 1)", "Vector{Int64}"),
        ("unsafe_string(ccall(c_null_string, Cstring, ()))", "cannot convert NULL to string"),
        ("ccall(c_total_len, Csize_t, (Cstring,), \"a\\0b\")", "embedded NULs"),
        ("ccall(:jl_gc_collect, Cvoid, ())", "Julia's runtime"),
    ] {
        let out = run(src);
        assert!(out.contains("<ERROR>") && out.contains(want), "{src}\n{out}");
    }
}
