//! `@time`, `@elapsed`, `@allocated`, `@allocations`, `@btime`, `@belapsed`, `@code_ir`,
//! `@code_native`.
use crate::alloc::counts;
use crate::interp::{Ctrl, Interp, NO_METHOD, R};
use crate::lower::{Measure, Node};
use crate::prof;
use crate::value::{Sym, Value};
use crate::clock::Instant;

/// Default time budget of `@btime` (BenchmarkTools uses 5 s; Tuar prefers a quick answer).
const BENCH_SECONDS: f64 = 1.0;
/// Target duration of one `@btime` sample when choosing evaluations per sample.
const SAMPLE_TARGET_S: f64 = 20e-6;

impl Interp {
    pub(crate) fn measure(&mut self, kind: Measure, b: &Node) -> R {
        let (a0, b0) = counts();
        let c0 = self.compile_ns;
        let t0 = Instant::now();
        let v = self.eval(b)?;
        let dt = t0.elapsed().as_secs_f64();
        let (a1, b1) = counts();
        let (da, db) = (a1.wrapping_sub(a0), b1.wrapping_sub(b0));
        match kind {
            Measure::Time => {
                let line = prof::time_line(dt, da, db, (self.compile_ns - c0) as f64 / 1e9);
                self.write_out(&line);
                self.write_out("\n");
                Ok(v)
            }
            Measure::Elapsed => Ok(Value::Float(dt)),
            Measure::Allocated => Ok(Value::Int(db as i64)),
            Measure::Allocations => Ok(Value::Int(da as i64)),
        }
    }

    /// `@btime` / `@belapsed`: minimum time per evaluation over repeated samples, after a warm-up
    /// evaluation (which compiles). Allocations are those of one evaluation after the warm-up.
    pub(crate) fn bench(&mut self, elapsed: bool, body: &Node, setup: Option<&Node>, opts: &[(Sym, Node)]) -> R {
        let mut evals: Option<u64> = None;
        let mut samples: u64 = 10_000;
        let mut seconds = BENCH_SECONDS;
        for (k, n) in opts {
            let v = self.eval(n)?;
            let x = v.as_f64().ok_or_else(|| self.err(format!("`{k}` must be a number")))?;
            match &**k {
                "evals" => evals = Some(x.max(1.0) as u64),
                "samples" => samples = x.max(1.0) as u64,
                _ => seconds = x,
            }
        }
        // warm-up
        if let Some(s) = setup {
            self.eval(s)?;
        }
        self.eval(body)?;
        // one measured evaluation: allocations and a first time estimate
        if let Some(s) = setup {
            self.eval(s)?;
        }
        let (a0, b0) = counts();
        let t = Instant::now();
        let mut v = self.eval(body)?;
        let once = t.elapsed().as_secs_f64();
        let (a1, b1) = counts();
        let (allocs, bytes) = (a1.wrapping_sub(a0), b1.wrapping_sub(b0));
        // with a setup expression each sample is one evaluation unless asked otherwise (setup
        // usually prepares state the expression consumes)
        let evals = evals.unwrap_or(if setup.is_some() { 1 } else { (SAMPLE_TARGET_S / once.max(1e-9)).ceil().clamp(1.0, 10_000.0) as u64 });
        let mut best = once;
        let start = Instant::now();
        let mut n = 0;
        while n < samples && (n == 0 || start.elapsed().as_secs_f64() < seconds) {
            if let Some(s) = setup {
                self.eval(s)?;
            }
            let t = Instant::now();
            for _ in 0..evals {
                v = self.eval(body)?;
            }
            best = best.min(t.elapsed().as_secs_f64() / evals as f64);
            n += 1;
        }
        if elapsed {
            return Ok(Value::Float(best));
        }
        let line = prof::btime_line(best * 1e9, allocs, bytes);
        self.write_out(&line);
        self.write_out("\n");
        Ok(v)
    }

    /// The JIT's listing of the specialisation `f(args...)` would run.
    pub(crate) fn code_ir(&mut self, f: &Value, args: &[Value], native: bool) -> Result<String, Ctrl> {
        let Value::Func(fid) = *f else {
            let t = self.type_name_of(f);
            return Err(self.err(format!("@code_ir needs a generic function, got a value of type {t}")));
        };
        let name = self.fns[fid as usize].name.clone();
        if self.fns[fid as usize].methods.is_empty() {
            return Ok(format!("{name} is a builtin implemented in Rust (no Tuar IR)"));
        }
        let m = self.dispatch(fid, args);
        if m == NO_METHOD {
            return Err(self.method_error(fid, args));
        }
        if self.jit_mode == crate::tier::JitMode::Off {
            return Ok("the JIT is off (TUAR_JIT=off)".into());
        }
        let Some(mut jit) = self.jit.take() else { return Ok("the JIT is off (TUAR_JIT=off)".into()) };
        let s = jit.describe(self, fid, m, args, native);
        self.jit = Some(jit);
        Ok(s)
    }
}
