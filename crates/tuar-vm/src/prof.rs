//! Function-level profiler (`tuar --profile file.tuar`) and the report formats of `@time` / `@btime`.
//!
//! The interpreter calls [`Profiler::enter`] / [`Profiler::exit`] around every T0 function body,
//! every call into native code and every builtin call, and wraps JIT compilation the same way. A
//! native entry's time includes the compiled functions it calls directly (native code does not
//! report its own calls). Times include the profiler's own overhead (two clock reads and a hash
//! lookup per call).
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use crate::clock::Instant;

/// A cheap clock: the CPU time-stamp counter on x86-64 (calibrated against `Instant` when the
/// report is made), nanoseconds since start elsewhere.
#[inline(always)]
fn ticks(start: &Instant) -> u64 {
    #[cfg(target_arch = "x86_64")]
    {
        let _ = start;
        // SAFETY: RDTSC is available on every x86-64 CPU.
        unsafe { core::arch::x86_64::_rdtsc() }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        start.elapsed().as_nanos() as u64
    }
}

/// Hasher for small integer keys (multiplicative).
#[derive(Default)]
struct IdHasher(u64);
impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = (self.0.rotate_left(8) ^ *b as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.0 = (self.0 ^ i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Where {
    /// Interpreted (T0).
    T0,
    /// Native code (T1), including the compiled functions it calls.
    T1,
    /// A builtin written in Rust.
    Builtin,
    /// JIT compilation.
    Compile,
}

impl Where {
    fn label(self) -> &'static str {
        match self {
            Where::T0 => "T0",
            Where::T1 => "T1",
            Where::Builtin => "builtin",
            Where::Compile => "compile",
        }
    }
}

/// Times are in clock ticks until the report converts them.
pub struct Entry {
    pub name: String,
    pub tier: Where,
    pub calls: u64,
    pub self_ns: u64,
    /// Inclusive time, counted once for recursive calls (outermost activation only).
    pub total_ns: u64,
    pub self_allocs: u64,
    pub self_bytes: u64,
    active: u32,
}

struct Frame {
    entry: usize,
    t0: u64,
    a0: (u64, u64),
    child_ns: u64,
    child_a: (u64, u64),
}

pub struct Profiler {
    pub entries: Vec<Entry>,
    index: HashMap<(Where, usize), usize, BuildHasherDefault<IdHasher>>,
    stack: Vec<Frame>,
    start: Instant,
    start_ticks: u64,
    /// Specialisations the JIT declined: (signature, reason).
    pub bails: Vec<(String, String)>,
}

impl Default for Profiler {
    fn default() -> Self {
        Self::new()
    }
}

impl Profiler {
    pub fn new() -> Profiler {
        let start = Instant::now();
        let start_ticks = ticks(&start);
        Profiler { entries: Vec::new(), index: HashMap::default(), stack: Vec::new(), start, start_ticks, bails: Vec::new() }
    }

    /// Start a call of `(tier, key)`; `name` is only evaluated the first time the key is seen.
    pub fn enter(&mut self, tier: Where, key: usize, name: impl FnOnce() -> String) {
        let e = match self.index.get(&(tier, key)) {
            Some(&e) => e,
            None => {
                self.entries.push(Entry { name: name(), tier, calls: 0, self_ns: 0, total_ns: 0, self_allocs: 0, self_bytes: 0, active: 0 });
                self.index.insert((tier, key), self.entries.len() - 1);
                self.entries.len() - 1
            }
        };
        let en = &mut self.entries[e];
        en.calls += 1;
        en.active += 1;
        self.stack.push(Frame { entry: e, t0: ticks(&self.start), a0: crate::alloc::counts(), child_ns: 0, child_a: (0, 0) });
    }

    /// End the innermost call.
    pub fn exit(&mut self) {
        let Some(f) = self.stack.pop() else { return };
        let dt = ticks(&self.start).wrapping_sub(f.t0);
        let (a, b) = crate::alloc::counts();
        let (da, db) = (a.wrapping_sub(f.a0.0), b.wrapping_sub(f.a0.1));
        let e = &mut self.entries[f.entry];
        e.active -= 1;
        e.self_ns += dt.saturating_sub(f.child_ns);
        e.self_allocs += da.saturating_sub(f.child_a.0);
        e.self_bytes += db.saturating_sub(f.child_a.1);
        if e.active == 0 {
            e.total_ns += dt;
        }
        if let Some(p) = self.stack.last_mut() {
            p.child_ns += dt;
            p.child_a.0 += da;
            p.child_a.1 += db;
        }
    }

    pub fn bail(&mut self, sig: String, why: String) {
        if !self.bails.iter().any(|(s, _)| *s == sig) {
            self.bails.push((sig, why));
        }
    }

    /// The report printed by `tuar --profile`. `passes`: JIT compile time per pass, in seconds.
    pub fn report(&self, passes: &[(&'static str, f64)]) -> String {
        let wall = self.start.elapsed().as_secs_f64();
        // seconds per tick
        let spt = wall / (ticks(&self.start).wrapping_sub(self.start_ticks).max(1) as f64);
        let ms = |t: u64| t as f64 * spt * 1e3;
        let mut rows: Vec<&Entry> = self.entries.iter().collect();
        rows.sort_by(|a, b| b.self_ns.cmp(&a.self_ns));
        let by = |w: Where| self.entries.iter().filter(|e| e.tier == w).map(|e| e.self_ns).sum::<u64>() as f64 * spt;
        let mut s = String::new();
        s.push_str(&format!(
            "Tuar profile: {:.3} s wall; self time in T0 {:.3} s, T1 {:.3} s, builtins {:.3} s, JIT compile {:.4} s\n",
            wall,
            by(Where::T0),
            by(Where::T1),
            by(Where::Builtin),
            by(Where::Compile)
        ));
        s.push_str(&format!("{:>7} {:>10} {:>10} {:>11} {:>11} {:>12}  {:<8} {}\n", "self%", "self ms", "total ms", "calls", "self alloc", "self bytes", "where", "function"));
        let shown = 30;
        for e in rows.iter().take(shown) {
            if e.calls == 0 {
                continue;
            }
            s.push_str(&format!(
                "{:>6.1}% {:>10.3} {:>10.3} {:>11} {:>11} {:>12}  {:<8} {}\n",
                100.0 * e.self_ns as f64 * spt / wall.max(1e-12),
                ms(e.self_ns),
                ms(e.total_ns),
                e.calls,
                e.self_allocs,
                format_bytes(e.self_bytes),
                e.tier.label(),
                e.name
            ));
        }
        if rows.len() > shown {
            s.push_str(&format!("  ... {} more\n", rows.len() - shown));
        }
        let ptot: f64 = passes.iter().map(|p| p.1).sum();
        if ptot > 0.0 {
            let parts: Vec<String> = passes.iter().map(|(n, t)| format!("{n} {:.3} ms", t * 1e3)).collect();
            s.push_str(&format!("JIT compile time by pass: {}\n", parts.join(", ")));
        }
        if !self.bails.is_empty() {
            s.push_str("Stayed in the interpreter (T0):\n");
            for (sig, why) in &self.bails {
                s.push_str(&format!("  {sig}: {why}\n"));
            }
        }
        s
    }
}

// ------------------------------------------------------------------------- @time / @btime formats

/// `prettyprint_getunits` from Julia's Base.
fn units(value: u64, n: usize, factor: u64) -> (f64, usize) {
    if value <= 1 {
        return (value as f64, 1);
    }
    let unit = ((value as f64).ln() / (factor as f64).ln()).ceil() as usize;
    let unit = unit.clamp(1, n);
    (value as f64 / (factor as f64).powi(unit as i32 - 1), unit)
}

/// Julia's `Base.format_bytes`.
pub fn format_bytes(bytes: u64) -> String {
    const U: [&str; 6] = ["byte", "KiB", "MiB", "GiB", "TiB", "PiB"];
    let (b, u) = units(bytes, U.len(), 1024);
    if u == 1 { format!("{} {}{}", b as u64, U[0], if b as u64 == 1 { "" } else { "s" }) } else { format!("{:.3} {}", b, U[u - 1]) }
}

/// The line printed by `@time`, as Julia's `Base.time_print` (no GC time: Tuar has no GC).
pub fn time_line(secs: f64, allocs: u64, bytes: u64, compile_secs: f64) -> String {
    const C: [&str; 6] = ["", " k", " M", " G", " T", " P"];
    let ts = format!("{secs:.6}");
    let mut s = " ".repeat(10usize.saturating_sub(ts.len()));
    s.push_str(&ts);
    s.push_str(" seconds");
    let has_alloc = allocs != 0 || bytes != 0;
    let parens = has_alloc || compile_secs > 0.0;
    if parens {
        s.push_str(" (");
    }
    if has_alloc {
        let (a, u) = units(allocs, C.len(), 1000);
        if u == 1 {
            s.push_str(&format!("{}{}{}", a as u64, C[0], if a as u64 == 1 { " allocation: " } else { " allocations: " }));
        } else {
            s.push_str(&format!("{a:.2}{} allocations: ", C[u - 1]));
        }
        s.push_str(&format_bytes(bytes));
    }
    if compile_secs > 0.0 {
        if has_alloc {
            s.push_str(", ");
        }
        s.push_str(&format!("{:.2}% compilation time", 100.0 * compile_secs / secs.max(1e-300)));
    }
    if parens {
        s.push(')');
    }
    s
}

/// BenchmarkTools' `prettytime` (nanoseconds in).
pub fn pretty_time(ns: f64) -> String {
    let (v, u) = if ns < 1e3 {
        (ns, "ns")
    } else if ns < 1e6 {
        (ns / 1e3, "μs")
    } else if ns < 1e9 {
        (ns / 1e6, "ms")
    } else {
        (ns / 1e9, "s")
    };
    format!("{v:.3} {u}")
}

/// BenchmarkTools' `prettymemory`.
pub fn pretty_memory(b: u64) -> String {
    if b < 1024 {
        return format!("{b} bytes");
    }
    let (v, u) = if b < 1 << 20 {
        (b as f64 / 1024.0, "KiB")
    } else if b < 1 << 30 {
        (b as f64 / (1u64 << 20) as f64, "MiB")
    } else {
        (b as f64 / (1u64 << 30) as f64, "GiB")
    };
    format!("{v:.2} {u}")
}

/// The line printed by `@btime`: minimum time per evaluation and allocations of one evaluation.
pub fn btime_line(min_ns: f64, allocs: u64, bytes: u64) -> String {
    format!("  {} ({} allocation{}: {})", pretty_time(min_ns), allocs, if allocs == 1 { "" } else { "s" }, pretty_memory(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn julia_time_format() {
        assert_eq!(time_line(0.000123, 0, 0, 0.0), "  0.000123 seconds");
        assert_eq!(time_line(0.5, 1, 16, 0.0), "  0.500000 seconds (1 allocation: 16 bytes)");
        assert_eq!(time_line(1.25, 2_000_000, 48_000_000, 0.0), "  1.250000 seconds (2.00 M allocations: 45.776 MiB)");
        assert_eq!(time_line(0.1, 3, 2048, 0.05), "  0.100000 seconds (3 allocations: 2.000 KiB, 50.00% compilation time)");
        assert_eq!(time_line(12.0, 0, 0, 0.0), " 12.000000 seconds");
        assert_eq!(btime_line(1234.0, 2, 1600), "  1.234 μs (2 allocations: 1.56 KiB)");
        assert_eq!(btime_line(12.0, 0, 0), "  12.000 ns (0 allocations: 0 bytes)");
    }
}
