//! Heap allocation counters for `@time`, `@allocated`, `@btime` and the profiler.
//!
//! The embedder installs [`Counting`] as the global allocator (the `tuar` binary does). Without it the
//! counters stay at zero and `@time` reports no allocations.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

static ALLOCS: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);

/// System allocator that counts allocations and allocated bytes. The counters are statistics:
/// they use plain loads and stores (no locked read-modify-write), so concurrent allocations on
/// other threads may occasionally be missed. The interpreter runs on one thread.
pub struct Counting;

#[inline(always)]
fn bump(n: usize) {
    ALLOCS.store(ALLOCS.load(Relaxed) + 1, Relaxed);
    BYTES.store(BYTES.load(Relaxed) + n as u64, Relaxed);
}

// SAFETY: forwards to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    #[inline]
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        bump(l.size());
        unsafe { System.alloc(l) }
    }
    #[inline]
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        bump(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    #[inline]
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    #[inline]
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        // counted as one allocation of the new size, as Julia counts a reallocation
        bump(new);
        unsafe { System.realloc(p, l, new) }
    }
}

/// (allocations, bytes) since the start of the process.
pub fn counts() -> (u64, u64) {
    (ALLOCS.load(Relaxed), BYTES.load(Relaxed))
}
