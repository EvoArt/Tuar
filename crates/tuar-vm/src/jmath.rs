//! Elementary functions ported from Julia's Base (MIT licence), so Tuar computes bit-identical
//! results to Julia on every platform (system libms differ in the last bit, and old glibc is slow).
//!
//! `log` family: Julia `base/special/log.jl` (Tang's table-driven algorithm). The table below is
//! `Base.Math.t_log_Float64`, printed by Julia 1.10.9.

/// `(log(1 + j/128) hi, lo)` for j = 0..=128.
#[rustfmt::skip]
pub static T_LOG: [(f64, f64); 129] = [
    (0.0, 0.0),
    (0.007782140442941454, -8.865052917267247e-13),
    (0.015504186536418274, -4.530198941364935e-13),
    (0.0231670592820592, -5.248209479295644e-13),
    (0.03077165866670839, 4.529814257790929e-14),
    (0.0383188643027097, -5.730994833076631e-13),
    (0.04580953603181115, -5.16945692881222e-13),
    (0.053244514518155484, 6.567993368985218e-13),
    (0.06062462181580486, 6.299848199383311e-13),
    (0.06795066190898069, -4.729424109166329e-13),
    (0.07522342123775161, -1.6408301585598662e-13),
    (0.08244366921098845, 8.614512936087814e-14),
    (0.08961215869021544, -5.283050530808144e-13),
    (0.09672962645890948, -3.5836667430094137e-13),
    (0.10379679368088546, 7.581073923016376e-13),
    (0.11081436634049169, -2.0157368416016215e-13),
    (0.11778303565552051, 8.629474042969438e-13),
    (0.1247034785010328, -7.556920687451337e-14),
    (0.1315763577895268, -8.075373495358435e-13),
    (0.13840232285838283, 7.363043577087051e-13),
    (0.14518200984457508, -7.718001336828099e-14),
    (0.15191604202664166, -7.996871607743758e-13),
    (0.15860503017574956, 8.890223439724663e-13),
    (0.16524957289584563, -5.384682618788232e-13),
    (0.17185025692742784, -7.686134224018169e-13),
    (0.17840765747314435, -3.2605717931058157e-13),
    (0.18492233849428885, -2.7685884310448306e-13),
    (0.1913948530000198, -3.903387893794952e-13),
    (0.1978257433293038, 6.160755775588723e-13),
    (0.20421554142922105, -5.30156516006026e-13),
    (0.21056476910780475, -4.55112422774782e-13),
    (0.21687393830143264, -8.182853292737783e-13),
    (0.22314355131493357, -7.238189921749681e-13),
    (0.22937410106533207, -4.86240001538379e-13),
    (0.23556607131286, -9.30945949519689e-14),
    (0.24171993688651128, 6.338907368997553e-13),
    (0.24783616390413954, 4.4171755371315547e-13),
    (0.25391520998164196, -6.785208495970588e-13),
    (0.25995752443668607, 2.3999540484211735e-13),
    (0.2659635484978935, -7.555569400283742e-13),
    (0.27193371548310097, 5.407904186145515e-13),
    (0.2778684510030871, 3.692037508208009e-13),
    (0.28376817313073843, -9.3834172236637e-14),
    (0.28963329258294834, 9.43339818951269e-14),
    (0.29546421289342106, 4.148131870425857e-13),
    (0.3012613305781997, -3.7923164802093147e-14),
    (0.3070250352957373, -8.25463138725004e-13),
    (0.31275571000333, 5.668653582900739e-13),
    (0.318453731119007, -4.723727821986367e-13),
    (0.32411946865431673, -1.0475750058776541e-13),
    (0.32975328637257917, -1.1118671389559323e-13),
    (0.33535554192167183, -5.339989292003297e-13),
    (0.3409265869704541, 1.3912841212197566e-13),
    (0.3464667673470103, -8.017372713972018e-13),
    (0.35197642315688427, 2.9391859187648e-13),
    (0.3574558889213222, 4.815896111723205e-13),
    (0.3629054936900502, -6.817539406325327e-13),
    (0.36832556115950865, -8.009990055432491e-13),
    (0.3737164097929053, 6.787566823158706e-13),
    (0.37907835293481185, 1.5761203773969435e-13),
    (0.3844116989112081, -8.760375990774874e-13),
    (0.38971675114044046, -4.152515806343612e-13),
    (0.3949938082405424, 3.2655698896907146e-13),
    (0.40024316412745975, -4.4704265010452445e-13),
    (0.4054651081078191, 3.452764795203977e-13),
    (0.4106599249844294, 8.390050778518307e-13),
    (0.4158278951435932, 1.1776978751369214e-13),
    (0.4209692946442374, -1.0774341461609579e-13),
    (0.42608439531068143, 2.186334329321591e-13),
    (0.43117346481813, 2.413263949133313e-13),
    (0.4362367667745275, 3.90574622098307e-13),
    (0.44127456080423144, 6.437879097373207e-13),
    (0.44628710262804816, 3.713514191959202e-13),
    (0.45127464413963025, -1.7166921336082432e-13),
    (0.4562374334818742, -2.8658285157914353e-13),
    (0.4611757151214988, 6.713692791384601e-13),
    (0.46608972992544295, -8.437281040871276e-13),
    (0.4709797152190731, -2.821014384618127e-13),
    (0.4758459048698569, 1.0701931762114255e-13),
    (0.4806885293455707, 1.8119346366441111e-13),
    (0.4855078157816024, 9.840465278232627e-14),
    (0.49030398804461583, 5.780031989454028e-13),
    (0.49507726679803454, -1.8302857356041668e-13),
    (0.4998278695566114, -1.620740015674495e-13),
    (0.5045560107519123, 4.83033149495532e-13),
    (0.5092619017905236, -7.156055317238212e-13),
    (0.5139457511013461, 8.882123951857185e-13),
    (0.5186077642083546, -3.0900580513238243e-13),
    (0.5232481437651586, -6.10765519728515e-13),
    (0.5278670896204858, 3.565996966334783e-13),
    (0.532464798869114, 3.5782396591276384e-13),
    (0.5370414658973459, -4.622608700154458e-13),
    (0.5415972824321216, 6.227976291722515e-13),
    (0.5461324375974073, 7.283894727206574e-13),
    (0.5506471179523942, 2.680964661521167e-13),
    (0.5551415075406112, -1.0960825046059278e-13),
    (0.5596157879353996, 2.3119493838005378e-14),
    (0.5640701382853877, -5.846905800529924e-13),
    (0.5685047353526897, -2.1037482511444942e-14),
    (0.5729197535620187, -2.332318294558741e-13),
    (0.5773153650352469, -4.2333694288141915e-13),
    (0.5816917396350618, -4.3933937969737843e-13),
    (0.5860490450031648, 4.1341647073835564e-13),
    (0.590387446602108, 6.841763641591467e-14),
    (0.5947071077462169, 4.758553400443064e-13),
    (0.5990081896452466, 8.367967867475769e-13),
    (0.6032908514389419, -8.576373464665864e-13),
    (0.6075552502243227, 2.1913281229340092e-13),
    (0.6118015411066153, -6.224284253643115e-13),
    (0.6160298772156239, -1.098359432543843e-13),
    (0.6202404097512044, 6.531043137763365e-13),
    (0.6244332880123693, -4.758019902171077e-13),
    (0.6286086594227527, -3.785425126545704e-13),
    (0.6327666695706284, 4.0939233218678666e-13),
    (0.636907462236195, 8.742438391485829e-13),
    (0.6410311794206791, 2.521818845684288e-13),
    (0.6451379613736208, -3.6081313604225574e-14),
    (0.649227946625615, -5.05185559242809e-13),
    (0.6533012720119586, 7.869940332335532e-13),
    (0.6573580727090302, -6.702087696194906e-13),
    (0.6613984822452039, 1.6108575753932459e-13),
    (0.6654226325445052, 5.852718843625151e-13),
    (0.6694306539429817, -3.5246757297904794e-13),
    (0.6734226752123504, -1.8372084495629058e-13),
    (0.6773988235909201, 8.860668981349492e-13),
    (0.6813592248072382, 6.64862680714687e-13),
    (0.6853040030982811, 6.383161517064652e-13),
    (0.6892332812385575, 2.5144230728376075e-13),
    (0.6931471805601177, -1.7239444525614835e-13),
];

/// Fused multiply-add strategy: hardware FMA when the CPU has it, else correctly rounded software
/// FMA (`libm::fma`). Both give identical results; Julia's `fma` and its `muladd` (which LLVM fuses
/// on FMA-capable targets) are matched by `fma`.
///
/// Code generic over the strategy (`F::log(x)`, `F::exp(x)`, and `specfun::Special`'s
/// `F::loggamma(x)`, ...) checks the CPU once, at its entry, instead of in every call:
/// - `HardFma`: hardware FMA, no checks. Use it only inside a function compiled with the `fma`
///   target feature (a "FMA region", such as the gradient's AVX2 copy), where it inlines to one
///   instruction; elsewhere each FMA is an out-of-line call.
/// - `SoftFma`: software FMA, for CPUs without FMA.
/// - `Auto`: the public functions, each checking the CPU per call (code that isn't hot).
pub(crate) trait Fma: Sized {
    fn fma(a: f64, b: f64, c: f64) -> f64;
    #[inline(always)]
    fn log(x: f64) -> f64 {
        log_impl::<Self>(x, LogBase::E)
    }
    #[inline(always)]
    fn exp(x: f64) -> f64 {
        exp_impl::<Self>(x, LogBase::E)
    }
    #[inline(always)]
    fn log1p(x: f64) -> f64 {
        log1p_impl::<Self>(x)
    }
    #[inline(always)]
    fn expm1(x: f64) -> f64 {
        expm1_impl::<Self>(x)
    }
}

pub(crate) struct SoftFma;
impl Fma for SoftFma {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 {
        libm::fma(a, b, c)
    }
}

#[cfg(target_arch = "x86_64")]
pub(crate) struct HardFma;
#[cfg(target_arch = "x86_64")]
impl Fma for HardFma {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 {
        use std::arch::x86_64::*;
        // SAFETY: only used inside functions compiled with the `fma` target feature, which are
        // only called after runtime detection.
        unsafe { _mm_cvtsd_f64(_mm_fmadd_sd(_mm_set_sd(a), _mm_set_sd(b), _mm_set_sd(c))) }
    }
}

/// The public functions (a CPU check per call).
pub(crate) struct Auto;
impl Fma for Auto {
    #[inline(always)]
    fn fma(a: f64, b: f64, c: f64) -> f64 {
        fma(a, b, c)
    }
    #[inline(always)]
    fn log(x: f64) -> f64 {
        log(x)
    }
    #[inline(always)]
    fn exp(x: f64) -> f64 {
        exp(x)
    }
    #[inline(always)]
    fn log1p(x: f64) -> f64 {
        log1p(x)
    }
    #[inline(always)]
    fn expm1(x: f64) -> f64 {
        expm1(x)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn has_fma() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static S: AtomicU8 = AtomicU8::new(0);
    match S.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let f = std::arch::is_x86_feature_detected!("fma");
            S.store(if f { 1 } else { 2 }, Ordering::Relaxed);
            f
        }
    }
}

/// Base of a logarithm: (hi, lo) parts of `1/log(base)`.
#[derive(Clone, Copy)]
pub enum LogBase {
    E,
    Two,
    Ten,
}

impl LogBase {
    #[inline(always)]
    fn hi_lo(self) -> (f64, f64) {
        match self {
            LogBase::E => (1.0, 0.0),
            LogBase::Two => (1.4426950408889634, 2.0355273740931033e-17),
            LogBase::Ten => (0.4342944819032518, 1.098319650216765e-17),
        }
    }
}

#[inline(always)]
fn log_proc1<F: Fma>(y: f64, mf: f64, big_f: f64, f: f64, base: LogBase) -> f64 {
    let jp = (128.0 * big_f) as i64 - 128; // Julia: unsafe_trunc(Int, 128F) - 127, 1-based
    let (hi, lo) = T_LOG[jp as usize];
    let l_hi = mf * 0.6931471805601177 + hi;
    let l_lo = mf * -1.7239444525614835e-13 + lo;
    let u = (2.0 * f) / (y + big_f);
    let v = u * u;
    let q = u * v * F::fma(v, 0.012500053168098584, 0.08333333333303913);
    let (m_hi, m_lo) = base.hi_lo();
    F::fma(m_hi, l_hi, F::fma(m_hi, u + (q + l_lo), m_lo * l_hi))
}

#[inline(always)]
fn log_proc2<F: Fma>(f: f64, base: LogBase) -> f64 {
    let g = 1.0 / (2.0 + f);
    let u = 2.0 * f * g;
    let v = u * u;
    let q = u * v * F::fma(v, F::fma(v, F::fma(v, 0.0004348877777076146, 0.0022321399879194482), 0.012500000003771751), 0.08333333333333179);
    let (m_hi, m_lo) = base.hi_lo();
    F::fma(m_hi, u, F::fma(m_lo, u, m_hi * F::fma(F::fma(-u, f, 2.0 * (f - u)), g, q)))
}

/// Julia's `_log` for positive finite or infinite `x`; NaN for negative `x` (callers raise the
/// DomainError).
#[inline(always)]
fn log_impl<F: Fma>(x: f64, base: LogBase) -> f64 {
    if x > 0.0 {
        if x == f64::INFINITY {
            return x;
        }
        if 0.9394130628134757 < x && x < 1.0644944589178595 {
            return log_proc2::<F>(x - 1.0, base);
        }
        let mut x = x;
        let mut xu = x.to_bits();
        let mut m = ((xu >> 52) & 0x07ff) as i64;
        if m == 0 {
            x *= 1.8014398509481984e16;
            xu = x.to_bits();
            m = ((xu >> 52) & 0x07ff) as i64 - 54;
        }
        m -= 1023;
        let y = f64::from_bits((xu & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        let mf = m as f64;
        let big_f = (y + 3.5184372088832e13) - 3.5184372088832e13;
        let f = y - big_f;
        log_proc1::<F>(y, mf, big_f, f, base)
    } else if x == 0.0 {
        f64::NEG_INFINITY
    } else {
        f64::NAN
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn log_hard(x: f64, base: LogBase) -> f64 {
    log_impl::<HardFma>(x, base)
}

pub fn log_base(x: f64, base: LogBase) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: the CPU supports FMA (checked at run time).
        return unsafe { log_hard(x, base) };
    }
    log_impl::<SoftFma>(x, base)
}

#[inline]
pub fn log(x: f64) -> f64 {
    log_base(x, LogBase::E)
}
pub fn log2(x: f64) -> f64 {
    log_base(x, LogBase::Two)
}
pub fn log10(x: f64) -> f64 {
    log_base(x, LogBase::Ten)
}

// ------------------------------------------------------------------------------------------- exp
// Julia `base/special/exp.jl`. `J_TABLE` is `Base.Math.J_TABLE`, printed by Julia 1.10.9:
// 2^(j/256) in extended precision (upper part with the exponent bits stripped, plus 8 bits of the
// lower part).
#[rustfmt::skip]
pub static J_TABLE: [u64; 256] = [
    0x0000000000000000, 0xaac00b1afa5abcbe, 0x9b60163da9fb3335, 0xab502168143b0280,
    0xadc02c9a3e778060, 0x656037d42e11bbcc, 0xa7a04315e86e7f84, 0x84c04e5f72f654b1,
    0x8d7059b0d3158574, 0xa510650a0e3c1f88, 0xa8d0706b29ddf6dd, 0x83207bd42b72a836,
    0x6180874518759bc8, 0xa4b092bdf66607df, 0x91409e3ecac6f383, 0x85d0a9c79b1f3919,
    0x98a0b5586cf9890f, 0x94f0c0f145e46c85, 0x9010cc922b7247f7, 0xa210d83b23395deb,
    0x4030e3ec32d3d1a2, 0xa5b0efa55fdfa9c4, 0xae40fb66affed31a, 0x8d41073028d7233e,
    0xa4911301d0125b50, 0xa1a11edbab5e2ab5, 0xaf712abdc06c31cb, 0xae8136a814f204aa,
    0xa661429aaea92ddf, 0xa9114e95934f312d, 0x82415a98c8a58e51, 0x58f166a45471c3c2,
    0xab9172b83c7d517a, 0x70917ed48695bbc0, 0xa7718af9388c8de9, 0x94a1972658375d2f,
    0x8e51a35beb6fcb75, 0x97b1af99f8138a1c, 0xa351bbe084045cd3, 0x9001c82f95281c6b,
    0x9e01d4873168b9aa, 0xa481e0e75eb44026, 0xa711ed5022fcd91c, 0xa201f9c18438ce4c,
    0x8dc2063b88628cd6, 0x935212be3578a819, 0x82a21f49917ddc96, 0x8d322bdda27912d1,
    0x99b2387a6e756238, 0x8ac2451ffb82140a, 0x8ac251ce4fb2a63f, 0x93e25e85711ece75,
    0x82b26b4565e27cdd, 0x9e02780e341ddf29, 0xa2d284dfe1f56380, 0xab4291ba7591bb6f,
    0x86129e9df51fdee1, 0xa352ab8a66d10f12, 0xafb2b87fd0dad98f, 0xa572c57e39771b2e,
    0x9002d285a6e4030b, 0x9d12df961f641589, 0x71c2ecafa93e2f56, 0xaea2f9d24abd886a,
    0x86f306fe0a31b715, 0x89531432edeeb2fd, 0x8a932170fc4cd831, 0xa1d32eb83ba8ea31,
    0x93233c08b26416ff, 0xab23496266e3fa2c, 0xa92356c55f929ff0, 0xa8f36431a2de883a,
    0xa4e371a7373aa9ca, 0xa3037f26231e7549, 0xa0b38cae6d05d865, 0xa3239a401b7140ee,
    0xad43a7db34e59ff6, 0x9543b57fbfec6cf4, 0xa083c32dc313a8e4, 0x7fe3d0e544ede173,
    0x8ad3dea64c123422, 0xa943ec70df1c5174, 0xa413fa4504ac801b, 0x8bd40822c367a024,
    0xaf04160a21f72e29, 0xa3d423fb27094689, 0xab8431f5d950a896, 0x88843ffa3f84b9d4,
    0x48944e086061892d, 0xae745c2042a7d231, 0x9c946a41ed1d0057, 0xa1e4786d668b3236,
    0x73c486a2b5c13cd0, 0xab1494e1e192aed1, 0x99c4a32af0d7d3de, 0xabb4b17dea6db7d6,
    0x7d44bfdad5362a27, 0x9054ce41b817c114, 0x98e4dcb299fddd0d, 0xa564eb2d81d8abfe,
    0xa5a4f9b2769d2ca6, 0x7a2508417f4531ee, 0xa82516daa2cf6641, 0xac65257de83f4eee,
    0xabe5342b569d4f81, 0x879542e2f4f6ad27, 0xa8a551a4ca5d920e, 0xa7856070dde910d1,
    0x99b56f4736b527da, 0xa7a57e27dbe2c4ce, 0x82958d12d497c7fd, 0xa4059c0827ff07cb,
    0x9635ab07dd485429, 0xa245ba11fba87a02, 0x3c45c9268a5946b7, 0xa195d84590998b92,
    0x9ba5e76f15ad2148, 0xa985f6a320dceb70, 0xa60605e1b976dc08, 0x9e46152ae6cdf6f4,
    0xa636247eb03a5584, 0x984633dd1d1929fd, 0xa8e6434634ccc31f, 0xa28652b9febc8fb6,
    0xa226623882552224, 0xa85671c1c70833f5, 0x60368155d44ca973, 0x880690f4b19e9538,
    0xa216a09e667f3bcc, 0x7a36b052fa75173e, 0xada6c012750bdabe, 0x9c76cfdcddd47645,
    0xae46dfb23c651a2e, 0xa7a6ef9298593ae4, 0xa9f6ff7df9519483, 0x59d70f7466f42e87,
    0xaba71f75e8ec5f73, 0xa6f72f8286ead089, 0xa7a73f9a48a58173, 0x90474fbd35d7cbfd,
    0xa7e75feb564267c8, 0x9b777024b1ab6e09, 0x986780694fde5d3f, 0x934790b938ac1cf6,
    0xaaf7a11473eb0186, 0xa207b17b0976cfda, 0x9f17c1ed0130c132, 0x91b7d26a62ff86f0,
    0x7057e2f336cf4e62, 0xabe7f3878491c490, 0xa6c80427543e1a11, 0x946814d2add106d9,
    0xa1582589994cce12, 0x9998364c1eb941f7, 0xa9c8471a4623c7ac, 0xaf2857f4179f5b20,
    0xa01868d99b4492ec, 0x85d879cad931a436, 0x99988ac7d98a6699, 0x9d589bd0a478580f,
    0x96e8ace5422aa0db, 0x9ec8be05bad61778, 0xade8cf3216b5448b, 0xa478e06a5e0866d8,
    0x85c8f1ae99157736, 0x959902fed0282c8a, 0xa119145b0b91ffc5, 0xab2925c353aa2fe1,
    0xae893737b0cdc5e4, 0xa88948b82b5f98e4, 0xad395a44cbc8520e, 0xaf296bdd9a7670b2,
    0xa1797d829fde4e4f, 0x7ca98f33e47a22a2, 0xa749a0f170ca07b9, 0xa119b2bb4d53fe0c,
    0x7c79c49182a3f090, 0xa579d674194bb8d4, 0x7829e86319e32323, 0xaad9fa5e8d07f29d,
    0xa65a0c667b5de564, 0x9c6a1e7aed8eb8bb, 0x963a309bec4a2d33, 0xa2aa42c980460ad7,
    0xa16a5503b23e255c, 0x650a674a8af46052, 0x9bca799e1330b358, 0xa58a8bfe53c12e58,
    0x90fa9e6b5579fdbf, 0x889ab0e521356eba, 0xa81ac36bbfd3f379, 0x97ead5ff3a3c2774,
    0x97aae89f995ad3ad, 0xa5aafb4ce622f2fe, 0xa21b0e07298db665, 0x94db20ce6c9a8952,
    0xaedb33a2b84f15fa, 0xac1b468415b749b0, 0xa1cb59728de55939, 0x92ab6c6e29f1c52a,
    0xad5b7f76f2fb5e46, 0xa24b928cf22749e3, 0xa08ba5b030a10649, 0xafcbb8e0b79a6f1e,
    0x823bcc1e904bc1d2, 0xafcbdf69c3f3a206, 0xa08bf2c25bd71e08, 0xa89c06286141b33c,
    0x811c199bdd85529c, 0xa48c2d1cd9fa652b, 0x9b4c40ab5fffd07a, 0x912c544778fafb22,
    0x928c67f12e57d14b, 0xa86c7ba88988c932, 0x71ac8f6d9406e7b5, 0xaa0ca3405751c4da,
    0x750cb720dcef9069, 0xac5ccb0f2e6d1674, 0xa88cdf0b555dc3f9, 0xa2fcf3155b5bab73,
    0xa1ad072d4a07897b, 0x955d1b532b08c968, 0xa15d2f87080d89f1, 0x93dd43c8eacaa1d6,
    0x82ed5818dcfba487, 0x5fed6c76e862e6d3, 0xa77d80e316c98397, 0x9a0d955d71ff6075,
    0x9c2da9e603db3285, 0xa24dbe7cd63a8314, 0x92ddd321f301b460, 0xa1ade7d5641c0657,
    0xa72dfc97337b9b5e, 0xadae11676b197d16, 0xa42e264614f5a128, 0xa30e3b333b16ee11,
    0x839e502ee78b3ff6, 0xaa7e653924676d75, 0x92de7a51fbc74c83, 0xa77e8f7977cdb73f,
    0xa0bea4afa2a490d9, 0x948eb9f4867cca6e, 0xa1becf482d8e67f0, 0x91cee4aaa2188510,
    0x9dcefa1bee615a27, 0xa66f0f9c1cb64129, 0x93af252b376bba97, 0xacdf3ac948dd7273,
    0x99df50765b6e4540, 0x9faf6632798844f8, 0xa12f7bfdad9cbe13, 0xaeef91d802243c88,
    0x874fa7c1819e90d8, 0xacdfbdba3692d513, 0x62efd3c22b8f71f1, 0x74afe9d96b2a23d9,
];

const MAGIC_ROUND: f64 = 6.755399441055744e15;

/// Per-base constants: (max_exp, min_exp, subnorm_exp, 256/log(b, 2), -log(b, 2)/256 hi, lo,
/// expm1 kernel coefficients).
#[inline(always)]
fn exp_consts(base: LogBase) -> (f64, f64, f64, f64, f64, f64, [f64; 4]) {
    match base {
        LogBase::E => (709.7827128933841, -745.1332191019412, 708.3964185322641, 369.3299304675746, -0.002707606173999011, -6.327543041662719e-14, [0.9999999999999912, 0.4999999999999997, 0.1666666857598779, 0.04166666857598777]),
        LogBase::Two => (1024.0, -1075.0, 1022.0, 256.0, -0.00390625, 0.0, [0.6931471805599393, 0.24022650695910058, 0.05550411502333161, 0.009618129548366803]),
        LogBase::Ten => (308.25471555991675, -323.60724533877976, 307.6526555685887, 850.4135922911647, -0.0011758984204561784, -1.0624811566412999e-13, [2.3025850929940255, 2.6509490552391974, 2.034678825384765, 1.1712552025835192]),
    }
}

#[inline(always)]
fn exp_impl<F: Fma>(x: f64, base: LogBase) -> f64 {
    let (max_exp, min_exp, subnorm_exp, inv, lu, ll, c) = exp_consts(base);
    let n_float = F::fma(x, inv, MAGIC_ROUND);
    let n = n_float.to_bits() as u32 as i32;
    let n_float = n_float - MAGIC_ROUND;
    let r = F::fma(n_float, lu, x);
    let r = F::fma(n_float, ll, r);
    let k = n >> 8;
    let j = J_TABLE[(n & 255) as usize];
    let ju = f64::from_bits(0x3FF0000000000000 | (j & (u64::MAX >> 12)));
    let jl = f64::from_bits(0x3C00000000000000 | (j >> 8));
    // evalpoly with muladd (Horner)
    let p = F::fma(r, F::fma(r, F::fma(r, c[3], c[2]), c[1]), c[0]);
    let kern = r * p;
    let small_part = F::fma(ju, kern, jl) + ju;
    if !(x.abs() <= subnorm_exp) {
        if x.is_nan() {
            return x;
        }
        if x >= max_exp {
            return f64::INFINITY;
        }
        if x <= min_exp {
            return 0.0;
        }
        if k <= -53 {
            let twopk = (k as i64 as u64).wrapping_add(53) << 52;
            return f64::from_bits(twopk.wrapping_add(small_part.to_bits())) * f64::from_bits(0x3CA0000000000000); // 0x1p-53
        }
    }
    let twopk = (k as i64) << 52;
    f64::from_bits(twopk.wrapping_add(small_part.to_bits() as i64) as u64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn exp_hard(x: f64, base: LogBase) -> f64 {
    exp_impl::<HardFma>(x, base)
}

pub fn exp_base(x: f64, base: LogBase) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: the CPU supports FMA (checked at run time).
        return unsafe { exp_hard(x, base) };
    }
    exp_impl::<SoftFma>(x, base)
}

#[inline]
pub fn exp(x: f64) -> f64 {
    exp_base(x, LogBase::E)
}
pub fn exp2(x: f64) -> f64 {
    exp_base(x, LogBase::Two)
}
pub fn exp10(x: f64) -> f64 {
    exp_base(x, LogBase::Ten)
}

// ------------------------------------------------------------------------------- log1p, expm1
// Julia `base/special/log.jl` (log1p) and `base/special/exp.jl` (expm1), Julia 1.11.

#[inline(always)]
fn log1p_impl<F: Fma>(x: f64) -> f64 {
    if x > -1.0 {
        if x == f64::INFINITY {
            return x;
        }
        if -1.1102230246251565e-16 < x && x < 1.1102230246251565e-16 {
            return x;
        }
        if -0.06058693718652422 < x && x < 0.06449445891785943 {
            return log_proc2::<F>(x, LogBase::E);
        }
        let z = 1.0 + x;
        let zu = z.to_bits();
        let s = f64::from_bits(0x7fe0_0000_0000_0000 - (zu & 0xfff0_0000_0000_0000));
        let m = ((zu >> 52) & 0x07ff) as i64 - 1023;
        let c = if m > 0 { 1.0 - (z - x) } else { x - (z - 1.0) };
        let y = f64::from_bits((zu & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
        let mf = m as f64;
        let big_f = (y + 3.5184372088832e13) - 3.5184372088832e13;
        let f = (y - big_f) + c * s;
        log_proc1::<F>(y, mf, big_f, f, LogBase::E)
    } else if x == -1.0 {
        f64::NEG_INFINITY
    } else {
        f64::NAN
    }
}

#[inline(always)]
fn expm1_impl<F: Fma>(x: f64) -> f64 {
    if (-0.2876820724517809..=0.22314355131420976).contains(&x) {
        // expm1_small: evalpoly, then an extended-precision Horner step (exthorner)
        const P: [f64; 9] = [
            0.16666666666666632, 0.04166666666666556, 0.008333333333401227, 0.001388888889068783, 0.00019841269447671544, 2.480157691845342e-5, 2.7558212415361945e-6,
            2.758218402815439e-7, 2.4360682937111612e-8,
        ];
        let mut p = P[8];
        for c in P[..8].iter().rev() {
            p = F::fma(x, p, *c);
        }
        let (mut hi, mut lo) = (p, 0.0);
        for pi in [0.5, 1.0] {
            let prod = hi * x;
            let err = F::fma(hi, x, -prod);
            hi = pi + prod;
            lo = F::fma(lo, x, prod - (hi - pi) + err);
        }
        return F::fma(x, hi, x * lo);
    }
    if !(x.abs() <= 37.42994775023705) {
        if x.is_nan() {
            return x;
        }
        if x > 709.7827128933841 {
            return f64::INFINITY;
        }
        if x < -37.42994775023705 {
            return -1.0;
        }
    }
    let n_float = F::fma(x, 369.3299304675746, MAGIC_ROUND);
    let n = n_float.to_bits() as u32 as i32;
    let n_float = n_float - MAGIC_ROUND;
    let r = F::fma(n_float, -0.002707606173999011, x);
    let r = F::fma(n_float, -6.327543041662719e-14, r);
    let k = (n >> 8) as i64;
    let j = J_TABLE[(n & 255) as usize];
    let ju = f64::from_bits(0x3FF0000000000000 | (j & (u64::MAX >> 12)));
    let jl = f64::from_bits(0x3C00000000000000 | (j >> 8));
    let p = r * F::fma(r, F::fma(r, F::fma(r, 0.04166666857598777, 0.1666666857598779), 0.4999999999999997), 0.9999999999999912);
    let twopk = f64::from_bits(((1023 + k) << 52) as u64);
    let twopnk = f64::from_bits(((1023 - k) << 52) as u64);
    if k >= 106 {
        return f64::from_bits(((1022 + k) << 52) as u64) * (ju + F::fma(ju, p, jl)) * 2.0;
    }
    if k >= 53 {
        return twopk * (ju + F::fma(ju, p, jl - twopnk));
    }
    if k <= -2 {
        return twopk * (ju + F::fma(ju, p, jl)) - 1.0;
    }
    twopk * ((ju - twopnk) + F::fma(ju, p, jl))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn log1p_hard(x: f64) -> f64 {
    log1p_impl::<HardFma>(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn expm1_hard(x: f64) -> f64 {
    expm1_impl::<HardFma>(x)
}

/// `log1p(x)`; NaN for x < -1 (callers raise the DomainError).
#[inline]
pub fn log1p(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: the CPU supports FMA (checked at run time).
        return unsafe { log1p_hard(x) };
    }
    log1p_impl::<SoftFma>(x)
}

#[inline]
pub fn expm1(x: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: the CPU supports FMA (checked at run time).
        return unsafe { expm1_hard(x) };
    }
    expm1_impl::<SoftFma>(x)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
#[inline]
fn fma_hard(a: f64, b: f64, c: f64) -> f64 {
    HardFma::fma(a, b, c)
}

/// Correctly rounded `a * b + c` (hardware FMA when available). Don't use `f64::mul_add`: on
/// the windows-gnu target without the `fma` feature it calls a C library `fma` that is not fused.
#[inline]
pub fn fma(a: f64, b: f64, c: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: the CPU supports FMA (checked at run time).
        return unsafe { fma_hard(a, b, c) };
    }
    SoftFma::fma(a, b, c)
}

// ------------------------------------------------------------------------------------------ pow
// Julia `base/math.jl` (Julia 1.11): compensated power by squaring for integer exponents, and
// `_log_ext` (an extended-precision log) + `exp_impl` with a low part for real exponents.

#[inline(always)]
fn two_mul<F: Fma>(x: f64, y: f64) -> (f64, f64) {
    let xy = x * y;
    (xy, F::fma(x, y, -xy))
}

#[inline(always)]
fn pow_int_impl<F: Fma>(x: f64, n: i64) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let mut x = x;
    let mut n = n;
    let mut y = 1.0;
    let (mut xnlo, mut ynlo) = (0.0, 0.0);
    if n == 3 {
        return x * x * x;
    }
    if n < 0 {
        let rx = 1.0 / x;
        if n == -2 {
            return rx * rx;
        }
        if x.is_finite() {
            xnlo = -F::fma(x, rx, -1.0) * rx;
        }
        x = rx;
        n = n.wrapping_neg();
    }
    let mut n = n as u64;
    while n > 1 {
        if n & 1 > 0 {
            let err = F::fma(y, xnlo, x * ynlo);
            let (a, b) = two_mul::<F>(x, y);
            y = a;
            ynlo = b + err;
        }
        let err = x * 2.0 * xnlo;
        let (a, b) = two_mul::<F>(x, x);
        x = a;
        xnlo = b + err;
        n >>= 1;
    }
    let err = F::fma(y, xnlo, x * ynlo);
    if x.is_finite() && err.is_finite() { F::fma(x, y, err) } else { x * y }
}

pub static T_LOG_COMPACT: [(u64, u64); 128] = crate::log_ext_table::T_LOG_COMPACT;

#[inline(always)]
fn log_ext<F: Fma>(xu: u64) -> (f64, f64) {
    let tmp = xu.wrapping_sub(0x3fe6955500000000) as i64;
    let z = f64::from_bits(xu.wrapping_sub((tmp as u64) & 0xfff0000000000000));
    let k = (tmp >> 52) as f64;
    let idx = ((tmp >> 45) & 127) as usize;
    let (t, logctail) = T_LOG_COMPACT[idx];
    let logctail = f64::from_bits(logctail);
    let invc = f64::from_bits(((t & 0xff) | 0x1ff00) << 45);
    let logc = f64::from_bits(t & !0xff);
    let r = F::fma(z, invc, -1.0);
    let t1 = F::fma(k, 0.6931471805598903, logc);
    let t2 = t1 + r;
    let lo1 = F::fma(k, 5.497923018708371e-14, logctail);
    let lo2 = t1 - t2 + r;
    let ar = -0.5 * r;
    let (ar2, lo3) = two_mul::<F>(r, ar);
    let hi = t2 + ar2;
    let lo4 = t2 - hi + ar2;
    // evalpoly(r, (-0x1.555555555556p-1, 0x1.0000000000006p-1, -0x1.999999959554ep-2,
    //              0x1.555555529a47ap-2, -0x1.2495b9b4845e9p-2, 0x1.0002b8b263fc3p-2))
    let c = [-0.6666666666666679, 0.5000000000000007, -0.3999999997661988, 0.33333333317438696, -0.28572740711487526, 0.25001038159188854];
    let mut p = c[5];
    for k in (0..5).rev() {
        p = F::fma(r, p, c[k]);
    }
    let lo = lo1 + lo2 + lo3 + F::fma(r * ar2, p, lo4);
    (hi, lo)
}

/// Julia's `exp_impl(x, xlo, Val(:ℯ))`
#[inline(always)]
fn exp_lo<F: Fma>(x: f64, xlo: f64) -> f64 {
    let n_float = F::fma(x, 369.3299304675746, MAGIC_ROUND);
    let n = n_float.to_bits() as u32 as i32;
    let n_float = n_float - MAGIC_ROUND;
    let r = F::fma(n_float, -0.002707606173999011, x);
    let r = F::fma(n_float, -6.327543041662719e-14, r);
    let k = n >> 8;
    let j = J_TABLE[(n & 255) as usize];
    let ju = f64::from_bits(0x3FF0000000000000 | (j & (u64::MAX >> 12)));
    let jl = f64::from_bits(0x3C00000000000000 | (j >> 8));
    let kern = r * F::fma(r, F::fma(r, F::fma(r, 0.04166666857598777, 0.1666666857598779), 0.4999999999999997), 0.9999999999999912);
    let very_small = F::fma(kern, ju * xlo, jl);
    let hi = 1.0 + kern;
    let lo = (1.0 - hi) + kern;
    let small_part = F::fma(ju, hi, F::fma(ju, lo + xlo, very_small));
    if !(x.abs() <= 708.3964185322641) {
        if x.is_nan() {
            return x;
        }
        if x >= 709.7827128933841 {
            return f64::INFINITY;
        }
        if x <= -745.1332191019412 {
            return 0.0;
        }
        if k <= -53 {
            let twopk = (k as i64 as u64).wrapping_add(53) << 52;
            return f64::from_bits(twopk.wrapping_add(small_part.to_bits())) * f64::from_bits(0x3CA0000000000000);
        }
    }
    let twopk = (k as i64) << 52;
    f64::from_bits(twopk.wrapping_add(small_part.to_bits() as i64) as u64)
}

#[inline(always)]
fn pow_impl<F: Fma>(x: f64, y: f64) -> f64 {
    let mut xu = x.to_bits();
    if xu == 1.0f64.to_bits() {
        return 1.0;
    }
    let mut y = y;
    if !(y.abs() < 6.917529027641082e18) {
        if y.is_nan() {
            return y;
        }
        y = y.signum() * 6.917529027641082e18;
    }
    let yint = y as i64;
    if y == yint as f64 {
        return pow_int_impl::<F>(x, yint);
    }
    // Julia: abs(y)*Inf*(!(y>0)), where `false` is a strong zero (Inf*false == 0.0)
    if 2u64.wrapping_mul(xu) == 0 {
        return if y > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if x < 0.0 {
        return f64::NAN; // DomainError (raised by the caller)
    }
    if !x.is_finite() {
        // x*(y>0 || isnan(x)) with a strong-zero Bool
        return if y > 0.0 || x.is_nan() { x } else { 0.0 };
    }
    if xu < (1u64 << 52) {
        xu = (x * 4503599627370496.0).to_bits();
        xu &= !(1u64 << 63);
        xu = xu.wrapping_sub(52u64 << 52);
    }
    let (logxhi, logxlo) = log_ext::<F>(xu);
    let (xyhi, xylo) = two_mul::<F>(logxhi, y);
    let xylo = F::fma(logxlo, y, xylo);
    let hi = xyhi + xylo;
    exp_lo::<F>(hi, xylo - (hi - xyhi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn pow_hard(x: f64, y: f64) -> f64 {
    pow_impl::<HardFma>(x, y)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
fn pow_int_hard(x: f64, n: i64) -> f64 {
    pow_int_impl::<HardFma>(x, n)
}

/// `x^y` for Float64 y (NaN for negative x and non-integer y: callers raise the DomainError).
pub fn pow(x: f64, y: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if has_fma() {
        // SAFETY: the CPU supports FMA (checked at run time).
        return unsafe { pow_hard(x, y) };
    }
    pow_impl::<SoftFma>(x, y)
}

/// `x^n` for integer n. `x^-1` is `inv(x)`, as Julia's `literal_pow` (the usual way to write it).
pub fn pow_int(x: f64, n: i64) -> f64 {
    match n {
        0 => 1.0,
        1 => x,
        2 => x * x,
        -1 => 1.0 / x,
        _ => {
            #[cfg(target_arch = "x86_64")]
            if has_fma() {
                // SAFETY: the CPU supports FMA (checked at run time).
                return unsafe { pow_int_hard(x, n) };
            }
            pow_int_impl::<SoftFma>(x, n)
        }
    }
}
