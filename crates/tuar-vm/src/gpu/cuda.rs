//! CUDA, loaded when it is first used (`dl.rs`): nothing here is needed to build Tuar, or to run it
//! on a machine without a GPU. The driver (libcuda) runs kernels and holds memory, NVRTC compiles
//! the kernels, cuBLAS and cuSOLVER do matrix products, triangular solves and Cholesky factors.
//!
//! Libraries are looked for in `TUAR_CUDA` (a toolkit's folder), `CUDA_HOME`, `CUDA_PATH`, and where
//! the system looks. A toolkit newer than the driver supports is passed over.
//!
//! Everything goes to the device's default stream in the order it is asked for, so memory can be
//! handed on to the next result as soon as the last array using it is dropped.
use crate::dl::Lib;
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_void, CString};
use std::rc::Rc;

pub type Ptr = u64;
type P = *mut c_void;

macro_rules! api {
    ($(#[$m:meta])* $name:ident { $($f:ident = $sym:literal ($($t:ty),*);)* }) => {
        $(#[$m])*
        struct $name { $($f: unsafe extern "C" fn($($t),*) -> c_int,)* }
        impl $name {
            fn load(l: &Lib) -> Result<$name, String> {
                // SAFETY: the symbols have these signatures in every version of the library since CUDA 9
                Ok($name { $($f: unsafe { std::mem::transmute::<P, unsafe extern "C" fn($($t),*) -> c_int>(l.sym($sym).ok_or(concat!("no symbol ", $sym))?) },)* })
            }
        }
    };
}

api!(Driver {
    init = "cuInit"(u32);
    version = "cuDriverGetVersion"(*mut c_int);
    count = "cuDeviceGetCount"(*mut c_int);
    device = "cuDeviceGet"(*mut c_int, c_int);
    name = "cuDeviceGetName"(*mut c_char, c_int, c_int);
    attribute = "cuDeviceGetAttribute"(*mut c_int, c_int, c_int);
    retain = "cuDevicePrimaryCtxRetain"(*mut P, c_int);
    set_current = "cuCtxSetCurrent"(P);
    sync = "cuCtxSynchronize"();
    mem_info = "cuMemGetInfo_v2"(*mut usize, *mut usize);
    alloc = "cuMemAlloc_v2"(*mut Ptr, usize);
    free = "cuMemFree_v2"(Ptr);
    to_device = "cuMemcpyHtoD_v2"(Ptr, *const c_void, usize);
    to_host = "cuMemcpyDtoH_v2"(*mut c_void, Ptr, usize);
    copy = "cuMemcpyDtoD_v2"(Ptr, Ptr, usize);
    zero = "cuMemsetD8_v2"(Ptr, u8, usize);
    module = "cuModuleLoadData"(*mut P, *const c_void);
    function = "cuModuleGetFunction"(*mut P, P, *const c_char);
    launch = "cuLaunchKernel"(P, u32, u32, u32, u32, u32, u32, u32, P, *mut P, *mut P);
});
api!(Rtc {
    version = "nvrtcVersion"(*mut c_int, *mut c_int);
    create = "nvrtcCreateProgram"(*mut P, *const c_char, *const c_char, c_int, *const P, *const P);
    compile = "nvrtcCompileProgram"(P, c_int, *const *const c_char);
    ptx_size = "nvrtcGetPTXSize"(P, *mut usize);
    ptx = "nvrtcGetPTX"(P, *mut c_char);
    log_size = "nvrtcGetProgramLogSize"(P, *mut usize);
    log = "nvrtcGetProgramLog"(P, *mut c_char);
    destroy = "nvrtcDestroyProgram"(*mut P);
});
api!(Blas {
    create = "cublasCreate_v2"(*mut P);
    gemm = "cublasDgemm_v2"(P, c_int, c_int, c_int, c_int, c_int, *const f64, Ptr, c_int, Ptr, c_int, *const f64, Ptr, c_int);
    sgemm = "cublasSgemm_v2"(P, c_int, c_int, c_int, c_int, c_int, *const f32, Ptr, c_int, Ptr, c_int, *const f32, Ptr, c_int);
    gemv = "cublasDgemv_v2"(P, c_int, c_int, c_int, *const f64, Ptr, c_int, Ptr, c_int, *const f64, Ptr, c_int);
    trsm = "cublasDtrsm_v2"(P, c_int, c_int, c_int, c_int, c_int, c_int, *const f64, Ptr, c_int, Ptr, c_int);
    trsv = "cublasDtrsv_v2"(P, c_int, c_int, c_int, c_int, Ptr, c_int, Ptr, c_int);
    symv = "cublasDsymv_v2"(P, c_int, c_int, *const f64, Ptr, c_int, Ptr, c_int, *const f64, Ptr, c_int);
    syrk = "cublasDsyrk_v2"(P, c_int, c_int, c_int, c_int, *const f64, Ptr, c_int, *const f64, Ptr, c_int);
});
api!(Solver {
    create = "cusolverDnCreate"(*mut P);
    potrf_size = "cusolverDnDpotrf_bufferSize"(P, c_int, c_int, Ptr, c_int, *mut c_int);
    potrf = "cusolverDnDpotrf"(P, c_int, c_int, Ptr, c_int, Ptr, c_int, Ptr);
});

/// Numbers that can be copied to and from the device as they are.
pub trait Number: Copy + Default {}
impl Number for f64 {}
impl Number for f32 {}
impl Number for u32 {}

/// Memory on the device; given back to the pool when dropped.
pub struct Mem {
    pub ptr: Ptr,
    bytes: usize,
}
impl Drop for Mem {
    fn drop(&mut self) {
        let _ = POOL.try_with(|p| p.borrow_mut().entry(self.bytes).or_default().push(self.ptr));
    }
}

thread_local! {
    /// Free blocks by size. (Per thread, as arrays are.)
    static POOL: RefCell<HashMap<usize, Vec<Ptr>>> = RefCell::new(HashMap::new());
    static CUDA: std::cell::OnceCell<Result<Rc<Cuda>, String>> = const { std::cell::OnceCell::new() };
}

pub struct Cuda {
    d: Driver,
    rtc: Rtc,
    /// The folder the toolkit's libraries came from, tried first for the rest of them.
    libs: Option<std::path::PathBuf>,
    rtc_major: c_int,
    dev: c_int,
    arch: String,
    kernels: RefCell<HashMap<String, usize>>,
    blas: std::cell::OnceCell<Result<(Blas, usize), String>>,
    solver: std::cell::OnceCell<Result<(Solver, usize), String>>,
}

/// A kernel's argument.
pub enum KArg {
    Ptr(Ptr),
    I(i64),
    F(f64),
}

fn check(what: &str, code: c_int) -> Result<(), String> {
    match code {
        0 => Ok(()),
        2 if what.starts_with("cu") => Err("OutOfMemoryError: the GPU has no memory left for this array".into()),
        c => Err(format!("GPU: {what} failed (error {c})")),
    }
}

fn open_any(names: &[String], dirs: &[std::path::PathBuf]) -> Option<(Lib, Option<std::path::PathBuf>)> {
    for d in dirs {
        for n in names {
            let p = d.join(n);
            if p.exists() {
                if let Ok(l) = Lib::open(&p) {
                    return Some((l, Some(d.clone())));
                }
            }
        }
    }
    names.iter().find_map(|n| Lib::open(std::path::Path::new(n)).ok().map(|l| (l, None)))
}

/// File names of a toolkit library, for the major versions a driver of version `max` can run.
fn lib_names(stem: &str, versions: &[&str]) -> Vec<String> {
    if cfg!(windows) {
        versions.iter().map(|v| format!("{stem}64_{}.dll", v.replace('.', ""))).chain(versions.iter().map(|v| format!("{stem}64_{}_0.dll", v.replace('.', "")))).collect()
    } else {
        versions.iter().map(|v| format!("lib{stem}.so.{v}")).chain([format!("lib{stem}.so")]).collect()
    }
}
fn toolkit_dirs() -> Vec<std::path::PathBuf> {
    ["TUAR_CUDA", "CUDA_HOME", "CUDA_PATH"].iter().filter_map(|v| std::env::var_os(v)).map(std::path::PathBuf::from).flat_map(|d| [d.join("lib64"), d.join("bin"), d]).collect()
}

/// The GPU, set up on first use; or why there is none.
pub fn get() -> Result<Rc<Cuda>, String> {
    CUDA.with(|c| c.get_or_init(|| Cuda::start().map(Rc::new)).clone())
}

impl Cuda {
    fn start() -> Result<Cuda, String> {
        let names: Vec<String> = if cfg!(windows) { vec!["nvcuda.dll".into()] } else { vec!["libcuda.so.1".into(), "libcuda.so".into()] };
        let (l, _) = open_any(&names, &[]).ok_or("no NVIDIA driver was found (libcuda)")?;
        let d = Driver::load(&l)?;
        let (mut v, mut n, mut dev) = (0, 0, 0);
        // SAFETY: the driver's own functions, called as documented
        unsafe {
            check("cuInit", (d.init)(0)).map_err(|_| "the NVIDIA driver found no usable GPU".to_string())?;
            check("cuDriverGetVersion", (d.version)(&mut v))?;
            check("cuDeviceGetCount", (d.count)(&mut n))?;
            if n == 0 {
                return Err("the NVIDIA driver found no usable GPU".into());
            }
            check("cuDeviceGet", (d.device)(&mut dev, 0))?;
            let mut ctx = std::ptr::null_mut();
            check("cuDevicePrimaryCtxRetain", (d.retain)(&mut ctx, dev))?;
            check("cuCtxSetCurrent", (d.set_current)(ctx))?;
        }
        let all = ["13", "12", "11.2", "11.1", "11.0", "10.2", "10.1", "10.0"];
        let runs = |s: &&&str| s.parse::<f64>().is_ok_and(|x| (x * 10.0).round() as c_int <= v / 100);
        let versions: Vec<&str> = all.iter().filter(runs).copied().collect();
        let (l, libs) = open_any(&lib_names("nvrtc", &versions), &toolkit_dirs())
            .ok_or_else(|| format!("the CUDA toolkit was not found (libnvrtc). Set TUAR_CUDA to the folder of a CUDA toolkit no newer than {}.{}, which is what this driver supports", v / 1000, v % 1000 / 10))?;
        let rtc = Rtc::load(&l)?;
        // (NVRTC opens this one by name only, so not from a toolkit's folder unless it is loaded already)
        if let Some(d) = &libs {
            if let Ok(files) = std::fs::read_dir(d) {
                for f in files.flatten().filter(|f| f.file_name().to_string_lossy().contains("nvrtc-builtins")) {
                    let _ = Lib::open(&f.path());
                }
            }
        }
        let (mut major, mut minor) = (0, 0);
        // SAFETY: as above
        unsafe { (rtc.version)(&mut major, &mut minor) };
        if major * 1000 + minor * 10 > v / 10 * 10 && major > v / 1000 {
            return Err(format!("the CUDA toolkit found is version {major}.{minor}, but the driver supports up to {}.{}. Set TUAR_CUDA to the folder of an older toolkit", v / 1000, v % 1000 / 10));
        }
        let mut c = Cuda { d, rtc, libs, rtc_major: major, dev, arch: String::new(), kernels: RefCell::default(), blas: Default::default(), solver: Default::default() };
        c.arch = format!("--gpu-architecture=compute_{}{}", c.attribute(75), c.attribute(76));
        Ok(c)
    }
    fn attribute(&self, a: c_int) -> c_int {
        let mut x = 0;
        // SAFETY: a valid device
        unsafe { (self.d.attribute)(&mut x, a, self.dev) };
        x
    }
    pub fn name(&self) -> String {
        let mut b = [0u8; 128];
        // SAFETY: the buffer has the length given
        unsafe { (self.d.name)(b.as_mut_ptr().cast(), 127, self.dev) };
        String::from_utf8_lossy(b.split(|c| *c == 0).next().unwrap_or(&[])).into_owned()
    }
    /// (free, total) bytes on the device; blocks in this thread's pool count as free.
    pub fn memory(&self) -> (usize, usize) {
        let (mut f, mut t) = (0, 0);
        // SAFETY: a current context
        unsafe { (self.d.mem_info)(&mut f, &mut t) };
        (f + POOL.with(|p| p.borrow().iter().map(|(b, v)| b * v.len()).sum::<usize>()), t)
    }
    pub fn sync(&self) -> Result<(), String> {
        // SAFETY: a current context
        check("cuCtxSynchronize", unsafe { (self.d.sync)() })
    }

    /// Memory for `n` numbers, its contents undefined.
    pub fn alloc(&self, n: usize) -> Result<Rc<Mem>, String> {
        // sizes a quarter of a power of two apart, so that freed blocks fit later arrays
        let b = (n * 8).max(256);
        let step = (b.next_power_of_two() / 8).max(256);
        let bytes = b.div_ceil(step) * step;
        if let Some(ptr) = POOL.with(|p| p.borrow_mut().get_mut(&bytes).and_then(|v| v.pop())) {
            return Ok(Rc::new(Mem { ptr, bytes }));
        }
        let mut ptr = 0;
        // SAFETY: a current context
        if unsafe { (self.d.alloc)(&mut ptr, bytes) } != 0 {
            let free: Vec<Ptr> = POOL.with(|p| p.borrow_mut().drain().flat_map(|(_, v)| v).collect());
            self.sync()?;
            // SAFETY: blocks no array uses
            free.iter().for_each(|p| unsafe {
                (self.d.free)(*p);
            });
            check("cuMemAlloc", unsafe { (self.d.alloc)(&mut ptr, bytes) })?;
        }
        Ok(Rc::new(Mem { ptr, bytes }))
    }
    pub fn upload(&self, x: &[f64]) -> Result<Rc<Mem>, String> {
        self.upload_as(x)
    }
    pub fn download(&self, p: Ptr, n: usize) -> Result<Vec<f64>, String> {
        self.download_as(p, n)
    }
    /// `upload` for numbers of any type (`download_as` back).
    pub fn upload_as<T: Number>(&self, x: &[T]) -> Result<Rc<Mem>, String> {
        let m = self.alloc(std::mem::size_of_val(x).div_ceil(8))?;
        self.send(m.ptr, x)?;
        Ok(m)
    }
    /// `x` to memory there is already, which must have the room.
    pub fn send<T: Number>(&self, p: Ptr, x: &[T]) -> Result<(), String> {
        if x.is_empty() {
            return Ok(());
        }
        // SAFETY: both sides have the length
        check("cuMemcpyHtoD", unsafe { (self.d.to_device)(p, x.as_ptr().cast(), std::mem::size_of_val(x)) })
    }
    pub fn download_as<T: Number>(&self, p: Ptr, n: usize) -> Result<Vec<T>, String> {
        let mut out = vec![T::default(); n];
        if n > 0 {
            // SAFETY: `p` has at least `n` numbers, for which any bytes will do
            check("cuMemcpyDtoH", unsafe { (self.d.to_host)(out.as_mut_ptr().cast(), p, std::mem::size_of_val(&out[..])) })?;
        }
        Ok(out)
    }
    pub fn copy(&self, p: Ptr, n: usize) -> Result<Rc<Mem>, String> {
        let m = self.alloc(n)?;
        // SAFETY: both have at least `n` numbers
        check("cuMemcpyDtoD", unsafe { (self.d.copy)(m.ptr, p, n.max(1) * 8) })?;
        Ok(m)
    }
    pub fn zeros(&self, n: usize) -> Result<Rc<Mem>, String> {
        let m = self.alloc(n)?;
        // SAFETY: as above
        check("cuMemsetD8", unsafe { (self.d.zero)(m.ptr, 0, n.max(1) * 8) })?;
        Ok(m)
    }

    fn compile(&self, src: &str) -> Result<usize, String> {
        let r = &self.rtc;
        let c = CString::new(src).map_err(|e| e.to_string())?;
        let opts = [CString::new(self.arch.as_str()).unwrap(), CString::new("--fmad=true").unwrap()];
        let po: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
        // SAFETY: NVRTC's functions as documented; the buffers have the sizes it asked for
        unsafe {
            let mut prog = std::ptr::null_mut();
            check("nvrtcCreateProgram", (r.create)(&mut prog, c.as_ptr(), c"tuar.cu".as_ptr(), 0, std::ptr::null(), std::ptr::null()))?;
            let code = (r.compile)(prog, po.len() as c_int, po.as_ptr());
            if code != 0 {
                let mut n = 0;
                (r.log_size)(prog, &mut n);
                let mut log = vec![0u8; n.max(1)];
                (r.log)(prog, log.as_mut_ptr().cast());
                (r.destroy)(&mut prog);
                if String::from_utf8_lossy(&log).contains("nvrtc-builtins") {
                    return Err("this version of the CUDA toolkit is only found through LD_LIBRARY_PATH: add the folder that holds libnvrtc-builtins.so to it before starting Tuar".into());
                }
                return Err(format!("internal error: a GPU kernel did not compile (NVRTC {}):\n{}\n{src}", self.rtc_major, String::from_utf8_lossy(&log)));
            }
            let mut n = 0;
            (r.ptx_size)(prog, &mut n);
            let mut ptx = vec![0u8; n + 1];
            (r.ptx)(prog, ptx.as_mut_ptr().cast());
            (r.destroy)(&mut prog);
            let (mut m, mut f) = (std::ptr::null_mut(), std::ptr::null_mut());
            check("cuModuleLoadData", (self.d.module)(&mut m, ptx.as_ptr().cast()))?;
            check("cuModuleGetFunction", (self.d.function)(&mut f, m, c"k".as_ptr()))?;
            Ok(f as usize)
        }
    }

    /// Run the kernel `k` of the CUDA C program `src` on `blocks` blocks of `threads` threads.
    /// Programs are compiled once per run of Tuar.
    pub fn run(&self, src: &str, args: &[KArg], blocks: usize, threads: usize) -> Result<(), String> {
        let known = self.kernels.borrow().get(src).copied();
        let f = match known {
            Some(f) => f,
            None => {
                let f = self.compile(src)?;
                self.kernels.borrow_mut().insert(src.to_string(), f);
                f
            }
        };
        let words: Vec<u64> = args.iter().map(|a| match a {
            KArg::Ptr(p) => *p,
            KArg::I(i) => *i as u64,
            KArg::F(x) => x.to_bits(),
        }).collect();
        let mut ps: Vec<P> = words.iter().map(|w| w as *const u64 as P).collect();
        // SAFETY: the kernel takes these arguments, each 8 bytes (the callers write both)
        check("cuLaunchKernel", unsafe { (self.d.launch)(f as P, blocks.max(1) as u32, 1, 1, threads as u32, 1, 1, 0, std::ptr::null_mut(), ps.as_mut_ptr(), std::ptr::null_mut()) })
    }

    fn library(&self, stem: &str, versions: &[&str]) -> Result<Lib, String> {
        let dirs: Vec<_> = self.libs.iter().cloned().chain(toolkit_dirs()).collect();
        open_any(&lib_names(stem, versions), &dirs).map(|l| l.0).ok_or_else(|| format!("GPU: the CUDA library {stem} was not found. Set TUAR_CUDA to the folder of a CUDA toolkit"))
    }
    fn blas(&self) -> Result<&(Blas, usize), String> {
        self.blas.get_or_init(|| {
            let b = Blas::load(&self.library("cublas", if self.rtc_major >= 12 { &["13", "12"] } else if self.rtc_major == 11 { &["11"] } else { &["10", "10.2", "10.1", "10.0"] })?)?;
            let mut h = std::ptr::null_mut();
            // SAFETY: a current context
            check("cublasCreate", unsafe { (b.create)(&mut h) })?;
            Ok((b, h as usize))
        }).as_ref().map_err(|e| e.clone())
    }
    /// C = op(A) op(B), op(A) being m × k and op(B) k × n (`ta`: op(A) = A').
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize, a: Ptr, b: Ptr) -> Result<Rc<Mem>, String> {
        if m * n == 0 || k == 0 {
            return self.zeros(m * n);
        }
        if ta && !tb && n <= 8 && k > 8 * m {
            return self.tall_tv(m, n, k, a, b);
        }
        let (l, h) = self.blas()?;
        let c = self.alloc(m * n)?;
        let (one, zero) = (1.0, 0.0);
        // SAFETY: the matrices have these sizes (the caller checked), without gaps between columns
        check("cublasDgemm", unsafe {
            if n == 1 {
                let (r, s) = if ta { (k, m) } else { (m, k) };
                (l.gemv)(*h as P, ta as c_int, r as c_int, s as c_int, &one, a, r as c_int, b, 1, &zero, c.ptr, 1)
            } else {
                (l.gemm)(*h as P, ta as c_int, tb as c_int, m as c_int, n as c_int, k as c_int, &one, a, if ta { k } else { m } as c_int, b, if tb { n } else { k } as c_int, &zero, c.ptr, m as c_int)
            }
        })?;
        Ok(c)
    }
    /// C = op(A) op(B) as `gemm`, into the memory of C, for Float32 (`single`) or Float64 matrices with the
    /// column strides `lda`, `ldb` and `ldc`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_into(&self, single: bool, ta: bool, tb: bool, m: usize, n: usize, k: usize, a: Ptr, lda: usize, b: Ptr, ldb: usize, c: Ptr, ldc: usize) -> Result<(), String> {
        let (l, h) = self.blas()?;
        let [m, n, k, lda, ldb, ldc] = [m, n, k, lda, ldb, ldc].map(|x| x as c_int);
        // SAFETY: the matrices have these sizes and strides (the caller's promise)
        check("cublasXgemm", unsafe {
            if single {
                (l.sgemm)(*h as P, ta as c_int, tb as c_int, m, n, k, &1.0, a, lda, b, ldb, &0.0, c, ldc)
            } else {
                (l.gemm)(*h as P, ta as c_int, tb as c_int, m, n, k, &1.0, a, lda, b, ldb, &0.0, c, ldc)
            }
        })
    }
    /// A' B for A with many more rows (k) than columns (m) and B with a few (n), where cuBLAS is up to 100 times slower
    /// than it need be: each block of threads sums a stretch of one
    /// column of each, then those are summed.
    fn tall_tv(&self, m: usize, n: usize, k: usize, a: Ptr, b: Ptr) -> Result<Rc<Mem>, String> {
        const PART: &str = "extern \"C\" __global__ void k(double* out, const double* a, const double* b, long long k, long long m, long long parts) {
long long c = blockIdx.x / parts, p = blockIdx.x % parts, ca = c % m, cb = c / m;
int h = threadIdx.x;
__shared__ double sh[256];
double s = 0;
for (long long i = p * 256 + h; i < k; i += parts * 256) s += a[i + ca * k] * b[i + cb * k];
sh[h] = s;
for (int w = 128; w > 0; w /= 2) { __syncthreads(); if (h < w) sh[h] += sh[h + w]; }
if (h == 0) out[blockIdx.x] = sh[0];
}
";
        const TOTAL: &str = "extern \"C\" __global__ void k(double* out, const double* x, long long m, long long parts) {
long long c = (long long)blockIdx.x * blockDim.x + threadIdx.x;
if (c >= m) return;
double s = 0;
for (long long p = 0; p < parts; p++) s += x[p + c * parts];
out[c] = s;
}
";
        let parts = k.div_ceil(256).min((4096 / (m * n)).clamp(1, 128));
        let x = self.alloc(m * n * parts)?;
        self.run(PART, &[KArg::Ptr(x.ptr), KArg::Ptr(a), KArg::Ptr(b), KArg::I(k as i64), KArg::I(m as i64), KArg::I(parts as i64)], m * n * parts, 256)?;
        let out = self.alloc(m * n)?;
        self.run(TOTAL, &[KArg::Ptr(out.ptr), KArg::Ptr(x.ptr), KArg::I((m * n) as i64), KArg::I(parts as i64)], (m * n).div_ceil(64), 64)?;
        Ok(out)
    }
    /// L \ B, or L' \ B, for the lower-triangular n × n matrix L and B with `r` columns.
    pub fn trsm(&self, trans: bool, n: usize, r: usize, l: Ptr, b: Ptr) -> Result<Rc<Mem>, String> {
        let x = self.copy(b, n * r)?;
        self.trsm_in(trans, n, r, l, x.ptr)?;
        Ok(x)
    }
    /// `trsm` in the memory of B.
    pub fn trsm_in(&self, trans: bool, n: usize, r: usize, l: Ptr, b: Ptr) -> Result<(), String> {
        if n * r == 0 {
            return Ok(());
        }
        let (f, h) = self.blas()?;
        // SAFETY: the matrices have these sizes
        check("cublasDtrsm", unsafe { (f.trsm)(*h as P, 0, 0, trans as c_int, 0, n as c_int, r as c_int, &1.0, l, n as c_int, b, n as c_int) })
    }
    /// `trsm` for one column, in its memory.
    pub fn trsv_in(&self, trans: bool, n: usize, l: Ptr, b: Ptr) -> Result<(), String> {
        let (f, h) = self.blas()?;
        // SAFETY: as above
        check("cublasDtrsv", unsafe { (f.trsv)(*h as P, 0, trans as c_int, 0, n as c_int, l, n as c_int, b, 1) })
    }
    /// A x, for A symmetric with its lower triangle filled.
    pub fn symv(&self, n: usize, a: Ptr, x: Ptr) -> Result<Rc<Mem>, String> {
        let y = self.alloc(n)?;
        let (f, h) = self.blas()?;
        // SAFETY: as above
        check("cublasDsymv", unsafe { (f.symv)(*h as P, 0, n as c_int, &1.0, a, n as c_int, x, 1, &0.0, y.ptr, 1) })?;
        Ok(y)
    }
    /// The lower triangle of A' A (the upper one is undefined), for A k × n.
    pub fn syrk(&self, n: usize, k: usize, a: Ptr) -> Result<Rc<Mem>, String> {
        let c = self.alloc(n * n)?;
        let (f, h) = self.blas()?;
        // SAFETY: as above
        check("cublasDsyrk", unsafe { (f.syrk)(*h as P, 0, 1, n as c_int, k as c_int, &1.0, a, k as c_int, &0.0, c.ptr, n as c_int) })?;
        Ok(c)
    }
    /// The Cholesky factor of A in the lower triangle (the upper one is left as it was), and whether
    /// A was positive definite.
    pub fn potrf(&self, n: usize, a: Ptr) -> Result<(Rc<Mem>, bool), String> {
        let x = self.copy(a, n * n)?;
        let ok = self.potrf_in(n, x.ptr)?;
        Ok((x, ok))
    }
    /// `potrf` in the memory of A.
    pub fn potrf_in(&self, n: usize, a: Ptr) -> Result<bool, String> {
        if n == 0 {
            return Ok(true);
        }
        let (s, h) = self.solver.get_or_init(|| {
            let s = Solver::load(&self.library("cusolver", if self.rtc_major >= 12 { &["12", "11"] } else if self.rtc_major == 11 { &["11"] } else { &["10", "10.2", "10.1", "10.0"] })?)?;
            let mut h = std::ptr::null_mut();
            // SAFETY: a current context
            check("cusolverDnCreate", unsafe { (s.create)(&mut h) })?;
            Ok((s, h as usize))
        }).as_ref().map_err(|e| e.clone())?;
        let info = self.zeros(1)?;
        let mut size = 0;
        // SAFETY: the matrix has this size, the workspace the size asked for
        unsafe {
            check("cusolverDnDpotrf_bufferSize", (s.potrf_size)(*h as P, 0, n as c_int, a, n as c_int, &mut size))?;
            let work = self.alloc(size as usize)?;
            check("cusolverDnDpotrf", (s.potrf)(*h as P, 0, n as c_int, a, n as c_int, work.ptr, size, info.ptr))?;
        }
        Ok(self.download(info.ptr, 1)?[0].to_bits() as u32 == 0)
    }
}
