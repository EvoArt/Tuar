//! Special functions for statistics.
//!
//! Exact ports (same algorithm and operation order, so bit-identical results to Julia on CPUs
//! with FMA): `erfinv`, `erfcinv`, `digamma`, `trigamma` and `logbeta` (SpecialFunctions.jl
//! 2.5), `log1pmx`, `logmxp1`, `log1mexp`, `xlogy`, `xlog1py` (LogExpFunctions.jl 0.3.29),
//! `lstirling_asym` (StatsFuns.jl 1.5). `loggamma` is libm's port of the same FreeBSD/openlibm
//! code SpecialFunctions.jl uses.
//!
//! Own implementations (accurate to roughly 1e-14 relative, not bit-identical to Julia):
//! the regularized incomplete gamma and beta functions and their inverses, `erfcx`.
//!
//! The functions that matter for speed are written once, generic over the FMA strategy
//! (`jmath::Fma`), in `special_functions!`. Each gets a public function, which checks the CPU
//! once and runs the copy compiled for hardware FMA (else the software-FMA copy), and a method of
//! the `Special` trait, so code that is itself generic over the strategy (the gradient's AVX2 copy
//! calls `F::loggamma(x)`) runs the FMA copies with no checks at all. Inside a copy, nested calls
//! (`log` in `loggamma`, `logabsgamma` in `logbeta`) use the same strategy, also without checks.
//! Every strategy gives the same results (`fma` is correctly rounded either way).
#[cfg(target_arch = "x86_64")]
use crate::jmath::HardFma;
use crate::jmath::{exp, expm1, log, log1p, Auto, Fma, SoftFma};

/// Horner evaluation with fused multiply-adds (Julia's `@horner`/`evalpoly` compile to FMA
/// on CPUs that have it). Coefficients in ascending order.
#[inline(always)]
fn horner<F: Fma>(x: f64, c: &[f64]) -> f64 {
    let mut r = c[c.len() - 1];
    for k in (0..c.len() - 1).rev() {
        r = F::fma(r, x, c[k]);
    }
    r
}

/// `special_functions! { /// doc
/// pub fn f<F>(x: f64) -> f64 { body } ... }`, where the body uses `F::fma`, `F::log`,
/// `horner::<F>`, `F::loggamma`, ... (`F: Special`). Generates, for each function:
/// - `generic::f::<F>`: the body (always inlined into the copies below);
/// - `hard::f`: the body with `HardFma`, compiled with the `fma` target feature;
/// - `Special::f`: `SoftFma` runs the software-FMA body, `HardFma` calls `hard::f` directly
///   (only valid inside an FMA region, see `jmath::Fma`), `Auto` the public function;
/// - the public `f`: `hard::f` if the CPU has FMA, else the software-FMA body.
///
/// Users never choose: the one `tuar` binary picks the faster copy on their machine.
macro_rules! special_functions {
    ($($(#[$m:meta])* $vis:vis fn $name:ident<$F:ident>($($a:ident: $t:ty),*) -> $r:ty $body:block)*) => {
        mod generic {
            use super::*;
            $(
                #[inline(always)]
                pub(super) fn $name<$F: Special>($($a: $t),*) -> $r $body
            )*
        }

        #[cfg(target_arch = "x86_64")]
        mod hard {
            use super::*;
            $(
                #[target_feature(enable = "fma")]
                #[inline]
                pub(super) fn $name($($a: $t),*) -> $r {
                    generic::$name::<HardFma>($($a),*)
                }
            )*
        }

        /// The special functions under an FMA strategy (see `jmath::Fma`).
        pub(crate) trait Special: Fma {
            $(fn $name($($a: $t),*) -> $r;)*
        }

        impl Special for SoftFma {
            $(
                #[inline]
                fn $name($($a: $t),*) -> $r {
                    generic::$name::<SoftFma>($($a),*)
                }
            )*
        }

        #[cfg(target_arch = "x86_64")]
        impl Special for HardFma {
            $(
                #[inline(always)]
                fn $name($($a: $t),*) -> $r {
                    // SAFETY: `HardFma` is only used where the CPU has FMA.
                    unsafe { hard::$name($($a),*) }
                }
            )*
        }

        impl Special for Auto {
            $(
                #[inline(always)]
                fn $name($($a: $t),*) -> $r {
                    $name($($a),*)
                }
            )*
        }

        $(
            $(#[$m])*
            $vis fn $name($($a: $t),*) -> $r {
                #[cfg(target_arch = "x86_64")]
                if crate::jmath::has_fma() {
                    // SAFETY: the CPU has FMA (checked at run time).
                    return unsafe { hard::$name($($a),*) };
                }
                <SoftFma as Special>::$name($($a),*)
            }
        )*
    };
}

const LOG2PI: f64 = 1.8378770664093456;
const INV2PI: f64 = 0.15915494309189535;

special_functions! {

// ------------------------------------------------------------------------------- gamma family

pub fn loggamma<F>(x: f64) -> f64 {
    logabsgamma::<F>(x).0
}

/// (log|Γ(x)|, sign Γ(x)): SpecialFunctions' `_logabsgamma(::Float64)` (its Julia translation
/// of openlibm's e_lgamma_r.c, which differs from musl's for x ≥ 8).
pub fn logabsgamma<F>(x: f64) -> (f64, i32) {
    let ux = x.to_bits();
    let hx = (ux >> 32) as u32 as i32;
    let lx = ux as u32;
    let mut signgam = 1;
    let isneg = hx < 0;
    let ix = (hx & 0x7fffffff) as u32;
    if ix >= 0x7ff00000 {
        return (x * x, signgam);
    }
    if ix | lx == 0 {
        return (f64::INFINITY, signgam);
    }
    if ix < 0x3b900000 {
        return if isneg { (-F::log(-x), -1) } else { (-F::log(x), 1) };
    }
    let mut x = x;
    let mut nadj = 0.0;
    if isneg {
        let t = sinpi(x);
        if t == 0.0 {
            return (f64::INFINITY, signgam);
        }
        nadj = 1.1447298858494002 - F::log((t * x).abs());
        if t < 0.0 {
            signgam = -1;
        }
        x = -x;
    }
    let r;
    if ix < 0x40000000 {
        let i = x.trunc();
        let f = x - i;
        let (mut rr, c);
        if f == 0.0 {
            return (0.0, signgam);
        } else if i == 1.0 {
            rr = 0.0;
            c = 1.0;
        } else {
            rr = -F::log(x);
            c = 0.0;
        }
        if f >= 0.7315998077392578 {
            let y = 1.0 + c - x;
            let z = y * y;
            let p1 = horner::<F>(z, &[7.72156649015328655494e-02, 6.73523010531292681824e-02, 7.38555086081402883957e-03, 1.19270763183362067845e-03, 2.20862790713908385557e-04, 2.52144565451257326939e-05]);
            let p2 = z * horner::<F>(z, &[3.22467033424113591611e-01, 2.05808084325167332806e-02, 2.89051383673415629091e-03, 5.10069792153511336608e-04, 1.08011567247583939954e-04, 4.48640949618915160150e-05]);
            let p = F::fma(p1, y, p2);
            rr += F::fma(y, -0.5, p);
        } else if f >= 0.2316399812698364 {
            let y = x - 0.46163214496836225 - c;
            let z = y * y;
            let w = z * y;
            let p1 = horner::<F>(w, &[4.83836122723810047042e-01, -3.27885410759859649565e-02, 6.10053870246291332635e-03, -1.40346469989232843813e-03, 3.15632070903625950361e-04]);
            let p2 = horner::<F>(w, &[-1.47587722994593911752e-01, 1.79706750811820387126e-02, -3.68452016781138256760e-03, 8.81081882437654011382e-04, -3.12754168375120860518e-04]);
            let p3 = horner::<F>(w, &[6.46249402391333854778e-02, -1.03142241298341437450e-02, 2.25964780900612472250e-03, -5.38595305356740546715e-04, 3.35529192635519073543e-04]);
            let p = F::fma(z, p1, -F::fma(w, -F::fma(p3, y, p2), -3.63867699703950536541e-18));
            rr += p - 1.21486290535849611461e-1;
        } else {
            let y = x - c;
            let p1 = y * horner::<F>(y, &[-7.72156649015328655494e-02, 6.32827064025093366517e-01, 1.45492250137234768737, 9.77717527963372745603e-01, 2.28963728064692451092e-01, 1.33810918536787660377e-02]);
            let p2 = horner::<F>(y, &[1.0, 2.45597793713041134822, 2.12848976379893395361, 7.69285150456672783825e-01, 1.04222645593369134254e-01, 3.21709242282423911810e-03]);
            rr += F::fma(y, -0.5, p1 / p2);
        }
        r = rr;
    } else if ix < 0x40200000 {
        let i = x.trunc();
        let y = x - i;
        let mut z = 1.0;
        let mut p = 0.0;
        let mut u = x;
        while u >= 3.0 {
            p -= 1.0;
            u = x + p;
            z *= u;
        }
        let p = y * horner::<F>(y, &[-7.72156649015328655494e-2, 2.14982415960608852501e-1, 3.25778796408930981787e-1, 1.46350472652464452805e-1, 2.66422703033638609560e-2, 1.84028451407337715652e-3, 3.19475326584100867617e-5]);
        let q = horner::<F>(y, &[1.0, 1.39200533467621045958, 7.21935547567138069525e-1, 1.71933865632803078993e-1, 1.86459191715652901344e-2, 7.77942496381893596434e-4, 7.32668430744625636189e-6]);
        r = F::log(z) + F::fma(0.5, y, p / q);
    } else if ix < 0x43900000 {
        let z = 1.0 / x;
        let y = z * z;
        let w = F::fma(z, horner::<F>(y, &[8.33333333333329678849e-2, -2.77777777728775536470e-3, 7.93650558643019558500e-4, -5.95187557450339963135e-4, 8.36339918996282139126e-4, -1.63092934096575273989e-3]), 4.18938533204672725052e-1);
        r = F::fma(x - 0.5, F::log(x) - 1.0, w);
    } else {
        r = F::fma(x, F::log(x), -x);
    }
    (if isneg { nadj - r } else { r }, signgam)
}

/// `lstirling_asym(x) = loggamma(x) - (x - 1/2) log(x) + x - log(2π)/2`
pub fn lstirling_asym<F>(x: f64) -> f64 {
    if x.fract() == 0.0 && x > 0.0 && x <= 64.0 {
        return LSTIRLING[x as usize - 1];
    }
    let t = 1.0 / (x * x);
    horner::<F>(
        t,
        &[
            8.33333333333333333e-2,
            -2.77777777777777778e-3,
            7.93650793650793651e-4,
            -5.95238095238095238e-4,
            8.41750841750841751e-4,
            -1.91752691752691753e-3,
            6.41025641025641026e-3,
            -2.95506535947712418e-2,
            1.79644372368830573e-1,
        ],
    ) / x
}

pub fn digamma<F>(x: f64) -> f64 {
    let mut z = x;
    let mut psi = 0.0;
    if z <= 0.0 {
        psi = -std::f64::consts::PI / tanpi(z);
        z = 1.0 - z;
    }
    if z < 8.0 {
        let n = 8 - z.floor() as i64;
        for nu in 1..n {
            psi -= 1.0 / (z + nu as f64);
        }
        psi -= 1.0 / z;
        z += n as f64;
    }
    let mut t = 1.0 / z;
    psi += F::log(z) - 0.5 * t;
    t *= t;
    psi - t * horner::<F>(t, &[0.08333333333333333, -0.008333333333333333, 0.003968253968253968, -0.004166666666666667, 0.007575757575757576, -0.021092796092796094, 0.08333333333333333, -0.4432598039215686])
}

pub fn trigamma<F>(x: f64) -> f64 {
    if x <= 0.0 {
        let s = std::f64::consts::PI / sinpi(x);
        return s * s - F::trigamma(1.0 - x);
    }
    let mut z = x;
    let mut psi = 0.0;
    if z < 10.0 {
        let n = 10 - z.floor() as i64;
        psi += (1.0 / z) * (1.0 / z);
        for nu in 1..n {
            let w = 1.0 / (z + nu as f64);
            psi += w * w;
        }
        z += n as f64;
    }
    let t = 1.0 / z;
    let w = t * t;
    psi += t + 0.5 * w;
    psi + t * w * horner::<F>(w, &[0.16666666666666666, -0.03333333333333333, 0.023809523809523808, -0.03333333333333333, 0.07575757575757576, -0.2531135531135531, 1.1666666666666667, -7.092156862745098])
}

/// log|B(a, b)| (SpecialFunctions' `logabsbeta`, first component); NaN where B(a, b) < 0.
pub fn logbeta<F>(a: f64, b: f64) -> f64 {
    let (a, b) = if a > b { (b, a) } else { (a, b) };
    if a <= 0.0 && a.fract() == 0.0 {
        if a + b <= 0.0 && b.fract() == 0.0 {
            return F::logbeta(1.0 - a - b, b);
        }
        return f64::INFINITY;
    }
    if a > 0.0 && b > 8.0 {
        return loggammadiv::<F>(a, b) + F::loggamma(a);
    }
    let (ya, _) = F::logabsgamma(a);
    let (yb, _) = F::logabsgamma(b);
    let (yab, _) = F::logabsgamma(a + b);
    ya + yb - yab
}

// --------------------------------------------------------------------------- log/exp helpers

/// `log(1 + x) - x`
pub fn log1pmx<F>(x: f64) -> f64 {
    if !(-0.7 < x && x < 0.9) {
        F::log1p(x) - x
    } else if x > 0.315 {
        let u = (x - 0.5) / 1.5;
        log1pmx_ker::<F>(u) - 9.45348918918356180e-2 - 0.5 * u
    } else if x > -0.227 {
        log1pmx_ker::<F>(x)
    } else if x > -0.4 {
        let u = (x + 0.25) / 0.75;
        log1pmx_ker::<F>(u) - 3.76820724517809274e-2 + 0.25 * u
    } else if x > -0.6 {
        let u = (x + 0.5) * 2.0;
        log1pmx_ker::<F>(u) - 1.93147180559945309e-1 + 0.5 * u
    } else {
        let u = (x + 0.625) / 0.375;
        log1pmx_ker::<F>(u) - 3.55829253011726237e-1 + 0.625 * u
    }
}

/// `log(x) - x + 1`
pub fn logmxp1<F>(x: f64) -> f64 {
    if x <= 0.3 {
        (F::log(x) + 1.0) - x
    } else if x <= 0.4 {
        let u = (x - 0.375) / 0.375;
        log1pmx_ker::<F>(u) - 3.55829253011726237e-1 + 0.625 * u
    } else if x <= 0.6 {
        let u = 2.0 * (x - 0.5);
        log1pmx_ker::<F>(u) - 1.93147180559945309e-1 + 0.5 * u
    } else {
        log1pmx::<F>(x - 1.0)
    }
}

/// `log(1 - exp(x))` for x ≤ 0
pub fn log1mexp<F>(x: f64) -> f64 {
    if x < -std::f64::consts::LN_2 { F::log1p(-F::exp(x)) } else { F::log(-F::expm1(x)) }
}

/// `log(1 + exp(x))` (LogExpFunctions' thresholds for Float64)
pub fn log1pexp<F>(x: f64) -> f64 {
    if x < -745.1332191019412 {
        0.0
    } else if x < -36.7368005696771 {
        F::exp(x)
    } else if x < 18.021826694558577 {
        F::log1p(F::exp(x))
    } else if x < 33.23111882352963 {
        x + F::exp(-x)
    } else {
        x
    }
}

/// `1 / (1 + exp(-x))` (LogExpFunctions' Float64 method)
pub fn logistic<F>(x: f64) -> f64 {
    let e = F::exp(x);
    if x < -744.4400719213812 {
        0.0
    } else if x > 36.7368005696771 {
        1.0
    } else {
        e / (1.0 + e)
    }
}

// ------------------------------------------------------------------------------- error function

pub fn erfinv<F>(x: f64) -> f64 {
    let a = x.abs();
    if a > 1.0 {
        return f64::NAN;
    }
    if a == 1.0 {
        return f64::INFINITY.copysign(x);
    }
    if a <= 0.75 {
        let t = x * x - 0.5625;
        x * horner::<F>(t, &[0.160304955844066229311e2, -0.90784959262960326650e2, 0.18644914861620987391e3, -0.16900142734642382420e3, 0.6545466284794487048e2, -0.864213011587247794e1, 0.1760587821390590])
            / horner::<F>(t, &[0.147806470715138316110e2, -0.91374167024260313936e2, 0.21015790486205317714e3, -0.22210254121855132366e3, 0.10760453916055123830e3, -0.206010730328265443e2, 0.1e1])
    } else if a <= 0.9375 {
        let t = x * x - 0.87890625;
        x * horner::<F>(
            t,
            &[-0.152389263440726128e-1, 0.3444556924136125216, -0.29344398672542478687e1, 0.11763505705217827302e2, -0.22655292823101104193e2, 0.19121334396580330163e2, -0.5478927619598318769e1, 0.237516689024448],
        ) / horner::<F>(
            t,
            &[-0.108465169602059954e-1, 0.2610628885843078511, -0.24068318104393757995e1, 0.10695129973387014469e2, -0.23716715521596581025e2, 0.24640158943917284883e2, -0.10014376349783070835e2, 0.1e1],
        )
    } else {
        let t = 1.0 / (-F::log1p(-a)).sqrt();
        horner::<F>(t, &ERFINV57_P) / (t.copysign(x) * horner::<F>(t, &ERFINV57_Q))
    }
}

pub fn erfcinv<F>(y: f64) -> f64 {
    if y > 0.0625 {
        return F::erfinv(1.0 - y);
    }
    if y <= 0.0 {
        return if y == 0.0 { f64::INFINITY } else { f64::NAN };
    }
    let t = 1.0 / (-F::log(y)).sqrt();
    if y >= 1e-100 {
        horner::<F>(t, &ERFINV57_P) / (t * horner::<F>(t, &ERFINV57_Q))
    } else {
        horner::<F>(
            t,
            &[0.34654298588086350177e-9, 0.2508467920240757052055e-6, 0.47378131963728602986534e-4, 0.313126037597786964083388e-2, 0.77948764544143536994854e-1, 0.70045681233581643868271e0, 0.18710420342167931668683e1, 0.714525477431351454283e0],
        ) / (t * horner::<F>(
            t,
            &[0.34654295673159511156e-9, 0.2508469079758802711487e-6, 0.47379531295974913536339e-4, 0.313206353646177688480813e-2, 0.78073489062764897214733e-1, 0.70715044799533758619993e0, 0.19998515434911215105214e1, 0.150729026927316800085e1, 0.1e1],
        ))
    }
}

}

static LSTIRLING: [f64; 64] = [
    0.08106146679532726, 0.0413406959554093, 0.02767792568499834, 0.020790672103765093, 0.016644691189821193, 0.013876128823070748, 0.01189670994589177,
    0.010411265261972096, 0.009255462182712733, 0.00833056343336287, 0.007573675487951841, 0.00694284010720953, 0.006408994188004207, 0.0059513701127588475,
    0.005554733551962801, 0.0052076559196096404, 0.004901395948434738, 0.004629153749334028, 0.004385560249232324, 0.004166319691996922, 0.00396795421864086,
    0.0037876180684444346, 0.0036229602246830948, 0.003472021382978767, 0.003333155636728093, 0.003204970228055038, 0.0030862786826087773, 0.002976063983550409,
    0.0028734493623524663, 0.0027776749297526936, 0.002688078828531143, 0.0026040819192516564, 0.0025251752497567844, 0.002450909735438118, 0.002380887608234112,
    0.002314755290514684, 0.002252197424337524, 0.002192931843287834, 0.0021367053177525, 0.0020832899383024218, 0.0020324800282566307, 0.0019840894972457954,
    0.0019379495639957995, 0.0018939067896006345, 0.0018518213729931796, 0.0018115656687196307, 0.0017730228939128539, 0.0017360859968765974, 0.0017006566641960617,
    0.0016666444469833656, 0.0016339659899078578, 0.0016025443491763207, 0.0015723083877161597, 0.0015431922375547637, 0.001515134820843603, 0.0014880794221971373,
    0.0014619733060452678, 0.001436767373567119, 0.001412415854510449, 0.0013888760298270133, 0.0013661079815878961, 0.0013440743670990404, 0.001322740214528256,
    0.0013020727376910496,
];

fn sinpi(x: f64) -> f64 {
    let r = x - 2.0 * (x / 2.0).round();
    if r.fract() == 0.0 {
        return 0.0f64.copysign(x);
    }
    (std::f64::consts::PI * r).sin()
}

fn tanpi(x: f64) -> f64 {
    let r = x - x.round();
    if r == 0.0 {
        return 0.0;
    }
    (std::f64::consts::PI * r).tan()
}

/// SpecialFunctions' `loggammadiv(a, b) = log(Γ(b)/Γ(a+b))` for b ≥ 8.
#[inline(always)]
fn loggammadiv<F: Fma>(a: f64, b: f64) -> f64 {
    let (c, x, d) = if a > b {
        let h = b / a;
        (1.0 / (1.0 + h), h / (1.0 + h), a + (b - 0.5))
    } else {
        let h = a / b;
        (h / (1.0 + h), 1.0 / (1.0 + h), b + a - 0.5)
    };
    let x2 = x * x;
    let s3 = 1.0 + (x + x2);
    let s5 = 1.0 + (x + x2 * s3);
    let s7 = 1.0 + (x + x2 * s5);
    let s9 = 1.0 + (x + x2 * s7);
    let s11 = 1.0 + (x + x2 * s9);
    let t = (1.0 / b) * (1.0 / b);
    let mut w = horner::<F>(t, &[0.833333333333333E-01, -0.277777777760991E-02 * s3, 0.793650666825390E-03 * s5, -0.595202931351870E-03 * s7, 0.837308034031215E-03 * s9, -0.165322962780713E-02 * s11]);
    w *= c / b;
    let u = d * F::log1p(a / b);
    let v = a * (F::log(b) - 1.0);
    if u <= v { w - u - v } else { w - v - u }
}

#[inline(always)]
fn log1pmx_ker<F: Fma>(x: f64) -> f64 {
    let r = x / (x + 2.0);
    let t = r * r;
    let w = horner::<F>(
        t,
        &[6.66666666666666667e-1, 4.00000000000000000e-1, 2.85714285714285714e-1, 2.22222222222222222e-1, 1.81818181818181818e-1, 1.53846153846153846e-1, 1.33333333333333333e-1, 1.17647058823529412e-1],
    );
    let hxsq = 0.5 * x * x;
    r * (hxsq + w * t) - hxsq
}

pub fn xlogy(x: f64, y: f64) -> f64 {
    let r = x * log(y);
    if x == 0.0 && !y.is_nan() { 0.0 } else { r }
}

pub fn xlog1py(x: f64, y: f64) -> f64 {
    let r = x * log1p(y);
    if x == 0.0 && !y.is_nan() { 0.0 } else { r }
}

const ERFINV57_P: [f64; 9] = [
    0.10501311523733438116e-3,
    0.1053261131423333816425e-1,
    0.26987802736243283544516,
    0.23268695788919690806414e1,
    0.71678547949107996810001e1,
    0.85475611822167827825185e1,
    0.68738088073543839802913e1,
    0.3627002483095870893002e1,
    0.886062739296515468149,
];
const ERFINV57_Q: [f64; 10] = [
    0.10501266687030337690e-3,
    0.1053286230093332753111e-1,
    0.27019862373751554845553,
    0.23501436397970253259123e1,
    0.76078028785801277064351e1,
    0.111815861040569078273451e2,
    0.119487879184353966678438e2,
    0.81922409747269907893913e1,
    0.4099387907636801536145e1,
    0.1e1,
];

/// Scaled complementary error function `exp(x²) erfc(x)`.
pub fn erfcx(x: f64) -> f64 {
    if x < 2.0 {
        if x < -26.7 {
            return f64::INFINITY;
        }
        return exp(x * x) * libm::erfc(x);
    }
    if x > 1e8 {
        return 1.0 / (x * std::f64::consts::PI.sqrt());
    }
    // continued fraction: erfc(x) e^{x²} √π = 1/(x + (1/2)/(x + 1/(x + (3/2)/(x + 2/(x + ...)))))
    let tiny = 1e-300;
    let mut f = x;
    let mut c = x;
    let mut d = 0.0;
    for k in 1..500 {
        let an = k as f64 * 0.5;
        d = x + an * d;
        d = if d.abs() < tiny { tiny } else { d };
        c = x + an / c;
        c = if c.abs() < tiny { tiny } else { c };
        d = 1.0 / d;
        let delta = c * d;
        f *= delta;
        if (delta - 1.0).abs() < 1e-16 {
            break;
        }
    }
    1.0 / (f * std::f64::consts::PI.sqrt())
}

// -------------------------------------------------------------------- incomplete gamma function

/// `x^a e^{-x} / Γ(a)`, computed without cancellation for large `a`.
fn gamma_prefactor(a: f64, x: f64) -> f64 {
    if a < 10.0 {
        exp(a * log(x) - x - loggamma(a))
    } else {
        exp(a * log1pmx((x - a) / a) - lstirling_asym(a)) * (a * INV2PI).sqrt()
    }
}

/// Regularized incomplete gamma functions `(P(a, x), Q(a, x))` for a > 0, x ≥ 0.
pub fn gamma_inc(a: f64, x: f64) -> (f64, f64) {
    if a.is_nan() || x.is_nan() || a < 0.0 || x < 0.0 {
        return (f64::NAN, f64::NAN);
    }
    if a == 0.0 {
        return if x > 0.0 { (1.0, 0.0) } else { (f64::NAN, f64::NAN) };
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if x == f64::INFINITY {
        return (1.0, 0.0);
    }
    if a < 1.0 && x < 1.5 {
        // P = u S with u = x^a / Γ(a+1), S = a Σ (-x)^n / (n! (a+n)); Q from 1-u and S-1
        let mut term = 1.0;
        let mut s1 = 0.0; // S - 1
        let mut n = 1.0;
        loop {
            term *= -x / n;
            let add = a * term / (a + n);
            s1 += add;
            if add.abs() <= 1e-17 * (1.0 + s1).abs() || n > 200.0 {
                break;
            }
            n += 1.0;
        }
        let lu = a * log(x) - loggamma(a + 1.0);
        let u = exp(lu);
        let p = u * (1.0 + s1);
        let q = -expm1(lu) - u * s1;
        return (p, q);
    }
    if x < a + 1.0 {
        // series for P
        let mut sum = 1.0;
        let mut term = 1.0;
        let mut ap = a;
        for _ in 0..1_000_000 {
            ap += 1.0;
            term *= x / ap;
            sum += term;
            if term < sum * 1e-17 {
                break;
            }
        }
        let p = gamma_prefactor(a, x) / a * sum;
        (p, 1.0 - p)
    } else {
        // continued fraction for Q (modified Lentz)
        let tiny = 1e-300;
        let mut b = x + 1.0 - a;
        let mut c = 1.0 / tiny;
        let mut d = 1.0 / b;
        let mut h = d;
        for i in 1..1_000_000 {
            let an = -(i as f64) * (i as f64 - a);
            b += 2.0;
            d = an * d + b;
            if d.abs() < tiny {
                d = tiny;
            }
            c = b + an / c;
            if c.abs() < tiny {
                c = tiny;
            }
            d = 1.0 / d;
            let del = d * c;
            h *= del;
            if (del - 1.0).abs() < 1e-16 {
                break;
            }
        }
        let q = gamma_prefactor(a, x) * h;
        (1.0 - q, q)
    }
}

/// x with `P(a, x) = p` (and `Q(a, x) = q = 1 - p`).
pub fn gamma_inc_inv(a: f64, p: f64, q: f64) -> f64 {
    if p.is_nan() || a.is_nan() || !(0.0..=1.0).contains(&p) || a <= 0.0 {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if q == 0.0 {
        return f64::INFINITY;
    }
    let lga = loggamma(a);
    let mut x = if a > 1.0 {
        let pp = if p < 0.5 { p } else { q };
        let t = (-2.0 * log(pp)).sqrt();
        let mut z = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if p < 0.5 {
            z = -z;
        }
        let w = 1.0 - 1.0 / (9.0 * a) + z / (3.0 * a.sqrt());
        (a * w * w * w).max(1e-3 * a)
    } else {
        let t = 1.0 - a * (0.253 + a * 0.12);
        if p < t { (p / t).powf(1.0 / a) } else { 1.0 - log(1.0 - (p - t) / (1.0 - t)) }
    };
    for _ in 0..100 {
        if x <= 0.0 {
            return 0.0;
        }
        let (pc, qc) = gamma_inc(a, x);
        let err = if p < 0.5 { pc - p } else { q - qc };
        let dens = exp((a - 1.0) * log(x) - x - lga);
        if dens == 0.0 {
            break;
        }
        let u = err / dens;
        let t = u / (1.0 - 0.5 * (u * ((a - 1.0) / x - 1.0)).min(1.0));
        let xn = x - t;
        x = if xn <= 0.0 { 0.5 * x } else { xn };
        if t.abs() < 1e-15 * x {
            break;
        }
    }
    x
}

// --------------------------------------------------------------------- incomplete beta function

fn betacf(a: f64, b: f64, x: f64) -> f64 {
    let tiny = 1e-300;
    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < tiny {
        d = tiny;
    }
    d = 1.0 / d;
    let mut h = d;
    for m in 1..100_000 {
        let m = m as f64;
        let m2 = 2.0 * m;
        let aa = m * (b - m) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        h *= d * c;
        let aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < tiny {
            d = tiny;
        }
        c = 1.0 + aa / c;
        if c.abs() < tiny {
            c = tiny;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < 1e-16 {
            break;
        }
    }
    h
}

/// Regularized incomplete beta functions `(I_x(a, b), 1 - I_x(a, b))`, x in [0, 1].
pub fn beta_inc(a: f64, b: f64, x: f64) -> (f64, f64) {
    if a.is_nan() || b.is_nan() || x.is_nan() || a < 0.0 || b < 0.0 || !(0.0..=1.0).contains(&x) {
        return (f64::NAN, f64::NAN);
    }
    if x == 0.0 {
        return (0.0, 1.0);
    }
    if x == 1.0 {
        return (1.0, 0.0);
    }
    let y = 1.0 - x;
    let (lx, ly) = if x < 0.5 { (log(x), log1p(-x)) } else { (log1p(-y), log(y)) };
    let front = exp(a * lx + b * ly - logbeta(a, b));
    if x < (a + 1.0) / (a + b + 2.0) {
        let p = front * betacf(a, b, x) / a;
        (p, 1.0 - p)
    } else {
        let q = front * betacf(b, a, y) / b;
        (1.0 - q, q)
    }
}

/// x with `I_x(a, b) = p` (q = 1 - p).
pub fn beta_inc_inv(a: f64, b: f64, p: f64, q: f64) -> f64 {
    if !(0.0..=1.0).contains(&p) || a <= 0.0 || b <= 0.0 || a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    if p == 0.0 {
        return 0.0;
    }
    if q == 0.0 {
        return 1.0;
    }
    let mut x = if a >= 1.0 && b >= 1.0 {
        let pp = if p < 0.5 { p } else { q };
        let t = (-2.0 * log(pp)).sqrt();
        let mut z = (2.30753 + t * 0.27061) / (1.0 + t * (0.99229 + t * 0.04481)) - t;
        if p < 0.5 {
            z = -z;
        }
        let al = (z * z - 3.0) / 6.0;
        let h = 2.0 / (1.0 / (2.0 * a - 1.0) + 1.0 / (2.0 * b - 1.0));
        let w = z * (al + h).sqrt() / h - (1.0 / (2.0 * b - 1.0) - 1.0 / (2.0 * a - 1.0)) * (al + 5.0 / 6.0 - 2.0 / (3.0 * h));
        a / (a + b * exp(2.0 * w))
    } else {
        let lna = log(a / (a + b));
        let lnb = log(b / (a + b));
        let t = exp(a * lna) / a;
        let u = exp(b * lnb) / b;
        let w = t + u;
        if p < t / w { (a * w * p).powf(1.0 / a) } else { 1.0 - (b * w * q).powf(1.0 / b) }
    };
    let afac = -logbeta(a, b);
    // safeguarded Halley iterations, keeping a bracket [lo, hi]
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..200 {
        if x <= 0.0 || x >= 1.0 {
            x = 0.5 * (lo + hi);
        }
        let (pc, qc) = beta_inc(a, b, x);
        let err = if p < 0.5 { pc - p } else { q - qc };
        if err < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        if err == 0.0 {
            break;
        }
        let dens = exp((a - 1.0) * log(x) + (b - 1.0) * log1p(-x) + afac);
        let u = err / dens;
        let t = u / (1.0 - 0.5 * (u * ((a - 1.0) / x - (b - 1.0) / (1.0 - x))).min(1.0));
        let mut xn = x - t;
        if !(xn > lo && xn < hi) || !t.is_finite() {
            xn = 0.5 * (lo + hi);
        }
        let done = (xn - x).abs() <= 1e-15 * x.max(1e-300) || hi - lo <= 1e-16 * x;
        x = xn;
        if done {
            break;
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * b.abs().max(1e-300)
    }

    #[test]
    fn incomplete_gamma_values() {
        // reference values from Julia's SpecialFunctions 2.5 gamma_inc/beta_inc
        assert!(close(gamma_inc(2.5, 1.0).0, 0.15085496391539033, 1e-13));
        assert!(close(gamma_inc(0.5, 2.0).1, 0.04550026389635841, 1e-13));
        assert!(close(gamma_inc(100.0, 90.0).0, 0.1582209891864303, 1e-12));
        assert!(close(gamma_inc(0.1, 0.01).1, 0.33737874004552026, 1e-13));
        assert!(close(gamma_inc(3.0, 10.0).1, 0.0027693957155115762, 1e-13));
    }

    #[test]
    fn incomplete_beta_values() {
        assert!(close(beta_inc(2.0, 3.0, 0.4).0, 0.5248, 1e-13));
        assert!(close(beta_inc(0.5, 0.5, 0.1).0, 0.20483276469913345, 1e-13));
        let x = beta_inc_inv(2.0, 3.0, 0.5248, 1.0 - 0.5248);
        assert!(close(x, 0.4, 1e-13));
        let x = gamma_inc_inv(2.5, 0.15085496391539033, 1.0 - 0.15085496391539033);
        assert!(close(x, 1.0, 1e-12));
    }
}

#[cfg(test)]
mod speed {
    use super::*;

    /// Best of 20 passes over `xs`, ns per call: `s += f(x)`, as bench/brm/specfun.jl's `run`.
    #[inline(always)]
    fn run(xs: &[f64], f: impl Fn(f64) -> f64) -> f64 {
        let mut best = f64::INFINITY;
        let mut s = 0.0;
        for _ in 0..20 {
            let t = crate::clock::Instant::now();
            for &x in std::hint::black_box(xs) {
                s += f(x);
            }
            best = best.min(t.elapsed().as_nanos() as f64 / xs.len() as f64);
        }
        std::hint::black_box(s);
        best
    }

    /// The loop inside an FMA region, calling the `HardFma` copies (as the gradient's AVX2 copy).
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "fma")]
    fn run_region(xs: &[f64], name: &str) -> f64 {
        match name {
            "loggamma" => run(xs, HardFma::loggamma),
            "digamma" => run(xs, HardFma::digamma),
            "trigamma" => run(xs, HardFma::trigamma),
            _ => run(xs, HardFma::log),
        }
    }

    /// ns per call over arguments typical of the beta/negbin families (0.5..20):
    /// `cargo test --release -p tuar-vm --lib specfun_speed -- --ignored --nocapture`
    /// (bench/brm/specfun.jl is the same loop in Julia, where `f` is inlined into the loop).
    /// - dispatch: the public function, which checks the CPU per call (Tuar's builtins);
    /// - region: the `HardFma` copy inside an FMA region (the gradient's AVX2 copy);
    /// - fnptr: through a function pointer, never inlined (this test before 2026-11-28).
    #[test]
    #[ignore]
    fn specfun_speed() {
        let xs: Vec<f64> = (0..1000).map(|i| 0.5 + 19.5 * (i as f64 + 0.5) / 1000.0).collect();
        let fs: [(&str, fn(f64) -> f64); 4] = [("loggamma", loggamma), ("digamma", digamma), ("trigamma", trigamma), ("log", crate::jmath::log)];
        for (name, f) in fs {
            let dispatch = match name {
                "loggamma" => run(&xs, loggamma),
                "digamma" => run(&xs, digamma),
                "trigamma" => run(&xs, trigamma),
                _ => run(&xs, crate::jmath::log),
            };
            let fnptr = run(&xs, |x| std::hint::black_box(f)(x));
            #[cfg(target_arch = "x86_64")]
            let region = if crate::jmath::has_fma() {
                // SAFETY: the CPU has FMA.
                format!("{:.1}", unsafe { run_region(&xs, name) })
            } else {
                "-".to_string()
            };
            #[cfg(not(target_arch = "x86_64"))]
            let region = "-";
            println!("SPECFUN Tuar {name} dispatch {dispatch:.1} region {region} fnptr {fnptr:.1} ns");
        }
    }
}
