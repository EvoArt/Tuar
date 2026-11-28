//! Convergence diagnostics as R's `posterior` package (Vehtari et al. 2021, "Rank-normalization,
//! folding, and localization"): rank-normalised split R-hat (the larger of bulk and tail), bulk
//! ESS, tail ESS (the smaller ESS of the 5% and 95% quantile indicators). brms's summary shows
//! these numbers.
//!
//! Draws come as `n × chains` (column-major: chain c's draws at `c * n ..`).
use crate::specfun::erfcinv;

/// Split each chain in half (posterior's `split_chains`: the middle draw of an odd chain is
/// dropped). Returns (draws, n per half-chain, number of half-chains).
fn split(x: &[f64], n: usize, m: usize) -> (Vec<f64>, usize, usize) {
    if n < 2 {
        return (x.to_vec(), n, m);
    }
    let h = n / 2;
    let mut out = Vec::with_capacity(2 * h * m);
    for c in 0..m {
        out.extend_from_slice(&x[c * n..c * n + h]);
    }
    for c in 0..m {
        out.extend_from_slice(&x[c * n + (n - h)..c * n + n]);
    }
    (out, h, 2 * m)
}

fn qnorm(p: f64) -> f64 {
    -erfcinv(2.0 * p) * std::f64::consts::SQRT_2
}

/// Rank-normalise (average ranks for ties, Blom's offset 3/8).
fn z_scale(x: &[f64]) -> Vec<f64> {
    let s = x.len();
    let mut ix: Vec<usize> = (0..s).collect();
    ix.sort_by(|&a, &b| x[a].partial_cmp(&x[b]).unwrap_or(std::cmp::Ordering::Equal));
    let mut r = vec![0.0; s];
    let mut i = 0;
    while i < s {
        let mut j = i;
        while j + 1 < s && x[ix[j + 1]] == x[ix[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in i..=j {
            r[ix[k]] = avg;
        }
        i = j + 1;
    }
    let c = 3.0 / 8.0;
    r.iter().map(|&ri| qnorm((ri - c) / (s as f64 - 2.0 * c + 1.0))).collect()
}

fn median(x: &[f64]) -> f64 {
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        v[n / 2 - 1] / 2.0 + v[n / 2] / 2.0
    }
}

fn mean(x: &[f64]) -> f64 {
    x.iter().sum::<f64>() / x.len() as f64
}

fn var(x: &[f64]) -> f64 {
    let m = mean(x);
    x.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (x.len() as f64 - 1.0)
}

fn constant(x: &[f64]) -> bool {
    x.iter().all(|&v| v == x[0]) || x.iter().any(|v| !v.is_finite())
}

fn rhat_basic(x: &[f64], n: usize, m: usize) -> f64 {
    let means: Vec<f64> = (0..m).map(|c| mean(&x[c * n..(c + 1) * n])).collect();
    let vars: Vec<f64> = (0..m).map(|c| var(&x[c * n..(c + 1) * n])).collect();
    let nf = n as f64;
    let var_between = nf * if m > 1 { var(&means) } else { 0.0 };
    let var_within = mean(&vars);
    ((var_between / var_within + nf - 1.0) / nf).sqrt()
}

/// posterior's `.ess`: Geyer's initial monotone sequence on the averaged autocorrelations.
fn ess_basic(x: &[f64], n: usize, m: usize) -> f64 {
    if n < 3 || constant(x) {
        return f64::NAN;
    }
    let nf = n as f64;
    let means: Vec<f64> = (0..m).map(|c| mean(&x[c * n..(c + 1) * n])).collect();
    // autocovariance (biased, divisor n) of each chain at lag t, averaged over chains
    let acov = |t: usize| -> f64 {
        let mut s = 0.0;
        for c in 0..m {
            let xc = &x[c * n..(c + 1) * n];
            let mc = means[c];
            let mut a = 0.0;
            for i in 0..n - t {
                a += (xc[i] - mc) * (xc[i + t] - mc);
            }
            s += a / nf;
        }
        s / m as f64
    };
    let acov0 = acov(0);
    let mean_var = acov0 * nf / (nf - 1.0);
    let mut var_plus = mean_var * (nf - 1.0) / nf;
    if m > 1 {
        var_plus += var(&means);
    }
    let mut rho = vec![0.0; n];
    let mut t = 0usize;
    let mut rho_even = 1.0;
    rho[0] = rho_even;
    let mut rho_odd = 1.0 - (mean_var - acov(1)) / var_plus;
    rho[1] = rho_odd;
    while t + 5 < n && !(rho_even + rho_odd).is_nan() && rho_even + rho_odd > 0.0 {
        t += 2;
        rho_even = 1.0 - (mean_var - acov(t)) / var_plus;
        rho_odd = 1.0 - (mean_var - acov(t + 1)) / var_plus;
        if rho_even + rho_odd >= 0.0 {
            rho[t] = rho_even;
            rho[t + 1] = rho_odd;
        }
    }
    let max_t = t;
    if rho_even > 0.0 {
        rho[max_t] = rho_even;
    }
    // Geyer's initial monotone sequence
    let mut t = 0usize;
    while t + 4 <= max_t {
        t += 2;
        if rho[t] + rho[t + 1] > rho[t - 2] + rho[t - 1] {
            rho[t] = (rho[t - 2] + rho[t - 1]) / 2.0;
            rho[t + 1] = rho[t];
        }
    }
    let ess = (m * n) as f64;
    let mut tau = -1.0 + 2.0 * rho[..max_t].iter().sum::<f64>() + rho[max_t];
    tau = tau.max(1.0 / ess.log10());
    ess / tau
}

/// Rank-normalised split R-hat: max of the bulk and the tail (folded) versions.
pub fn rhat(x: &[f64], n: usize, m: usize) -> f64 {
    if constant(x) {
        return f64::NAN;
    }
    let (s, h, mm) = split(x, n, m);
    let bulk = rhat_basic(&z_scale(&s), h, mm);
    let med = median(&s);
    let folded: Vec<f64> = s.iter().map(|v| (v - med).abs()).collect();
    let tail = rhat_basic(&z_scale(&folded), h, mm);
    bulk.max(tail)
}

pub fn ess_bulk(x: &[f64], n: usize, m: usize) -> f64 {
    if constant(x) {
        return f64::NAN;
    }
    let (s, h, mm) = split(x, n, m);
    ess_basic(&z_scale(&s), h, mm)
}

/// R's default (type 7) quantile.
fn quantile7(x: &[f64], p: f64) -> f64 {
    let mut v = x.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let h = (v.len() - 1) as f64 * p;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}

pub fn ess_tail(x: &[f64], n: usize, m: usize) -> f64 {
    if constant(x) {
        return f64::NAN;
    }
    let e = |p: f64| {
        let q = quantile7(x, p);
        let ind: Vec<f64> = x.iter().map(|&v| (v <= q) as u8 as f64).collect();
        let (s, h, mm) = split(&ind, n, m);
        ess_basic(&s, h, mm)
    };
    e(0.05).min(e(0.95))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn iid_draws_have_rhat_one_and_full_ess() {
        let mut r = crate::rng::Xoshiro::from_seed(5);
        let (n, m) = (1000, 4);
        let x: Vec<f64> = (0..n * m).map(|_| r.normal()).collect();
        let rh = rhat(&x, n, m);
        let eb = ess_bulk(&x, n, m);
        let et = ess_tail(&x, n, m);
        assert!((rh - 1.0).abs() < 0.01, "rhat {rh}");
        assert!(eb > 3000.0 && eb < 5000.0, "ess_bulk {eb}");
        assert!(et > 2500.0 && et < 5500.0, "ess_tail {et}");
        // a shifted chain is detected
        let mut y = x.clone();
        for v in &mut y[0..n] {
            *v += 2.0;
        }
        assert!(rhat(&y, n, m) > 1.2);
    }
}
