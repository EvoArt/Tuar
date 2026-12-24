//! Threads for kernels written in Rust (machine learning). Results never depend on how many
//! there are: work is split the same way whatever the number, and combined in order.
use rayon::prelude::*;
use std::cell::{Cell, RefCell};
use std::rc::Rc;
use std::sync::OnceLock;

thread_local! {
    /// This thread's share of the threads (0: all of them), and the pool for a share of several
    static SHARE: Cell<usize> = const { Cell::new(0) };
    static OWN: RefCell<Option<Rc<rayon::ThreadPool>>> = const { RefCell::new(None) };
}
/// From now on, kernels called from this thread use `n` threads: for threads that share the
/// processor with others doing the same.
pub fn share(n: usize) {
    if SHARE.replace(n) != n {
        OWN.set(None);
    }
}
/// The number of threads kernels called from this thread use.
pub fn limit() -> usize {
    match SHARE.get() {
        0 => total(),
        n => n,
    }
}
/// Run f where rayon uses this thread's share of the threads.
fn within<T: Send>(f: impl FnOnce() -> T + Send) -> T {
    let n = SHARE.get();
    if n == 0 {
        return f();
    }
    let pool = OWN.with_borrow_mut(|p| {
        if p.is_none() {
            *p = rayon::ThreadPoolBuilder::new().num_threads(n).stack_size(8 << 20).build().ok().map(Rc::new);
        }
        p.clone()
    });
    match pool {
        Some(p) => p.install(f),
        None => f(),
    }
}
/// The number of threads in all: `TUAR_NUM_THREADS`, else `JULIA_NUM_THREADS`, else every core
/// this process may run on.
fn total() -> usize {
    static N: OnceLock<usize> = OnceLock::new();
    *N.get_or_init(|| {
        let set = |k: &str| std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|n| *n > 0);
        let n = set("TUAR_NUM_THREADS").or_else(|| set("JULIA_NUM_THREADS")).unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
        if n > 1 && rayon::ThreadPoolBuilder::new().num_threads(n).stack_size(8 << 20).build_global().is_err() {
            return 1;
        }
        n
    })
}

/// `f(0), f(1), ..., f(n - 1)`, in that order.
pub fn map<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync + Send) -> Vec<T> {
    if n < 2 || limit() == 1 { (0..n).map(f).collect() } else { within(|| (0..n).into_par_iter().map(f).collect()) }
}
/// `f(k, chunk)` for the consecutive chunks of `size` elements of `v`.
pub fn chunks<T: Send>(v: &mut [T], size: usize, f: impl Fn(usize, &mut [T]) + Sync + Send) {
    let size = size.max(1);
    if v.len() <= size || limit() == 1 {
        v.chunks_mut(size).enumerate().for_each(|(k, c)| f(k, c));
    } else {
        within(|| v.par_chunks_mut(size).enumerate().for_each(|(k, c)| f(k, c)));
    }
}

/// Random numbers for kernels (Steele, Lea & Flood 2014, SplitMix64): a stream per seed, so work
/// done in parallel draws from streams numbered in advance.
pub struct Rng(u64);
impl Rng {
    pub fn new(seed: i64, stream: u64) -> Rng {
        let mut r = Rng((seed as u64) ^ stream.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(17));
        r.next();
        r
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// uniform on 0 ... n - 1
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    /// uniform on [0, 1)
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}
