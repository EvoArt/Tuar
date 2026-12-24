//! Heap allocation counters for `@time`, `@allocated`, `@btime` and the profiler.
//!
//! The embedder installs [`Counting`] as the global allocator (the `tuar` binary does). Without it the
//! counters stay at zero and `@time` reports no allocations.
use std::alloc::{GlobalAlloc, Layout};
use std::cell::Cell;

/// What allocates. glibc's `malloc` takes a lock for all but its smallest cache, and gives threads
/// heaps that grow by one page per system call: loading a large package took thousands of them, and
/// with one heap for all threads (which avoids that) four threads were slower than one.
#[cfg(all(target_os = "linux", target_env = "gnu"))]
use mimalloc::MiMalloc as System;
#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
use std::alloc::System;

thread_local! {
    /// allocations and bytes of this thread
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Allocator that counts each thread's allocations and allocated bytes.
pub struct Counting;

#[inline(always)]
fn bump(n: usize) {
    ALLOCS.set(ALLOCS.get() + 1);
    BYTES.set(BYTES.get() + n as u64);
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
        // glibc's calloc passes over its cache of small freed blocks: zeroing one of those is
        // several times faster
        if l.size() <= 1024 {
            unsafe {
                // (`black_box`: LLVM would make this a calloc again)
                let p = std::hint::black_box(System.alloc(l));
                if !p.is_null() {
                    p.write_bytes(0, l.size());
                }
                return p;
            }
        }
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

/// (allocations, bytes) of this thread since it started.
pub fn counts() -> (u64, u64) {
    (ALLOCS.get(), BYTES.get())
}
