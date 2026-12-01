//! Xoshiro256++ with Julia 1.11's seeding and sampling algorithms, so that the same seed gives
//! the same numbers as Julia: `seed!` (SHA-256 of the seed), `rand()`, bulk `rand!` (8 forked
//! lanes, as Julia's SIMD path), `randn`/`randexp` (Julia's ziggurat tables), integer ranges
//! (Lemire's nearly-divisionless method), `shuffle!` and `randperm`.
//! Sources: Random/src/{Xoshiro,XoshiroSimd,RNGs,generation,normal,misc}.jl.
use crate::ziggurat as zig;

#[derive(Clone, Debug, PartialEq)]
pub struct Xoshiro {
    pub s: [u64; 4],
}

impl Xoshiro {
    /// `Random.seed!(n)` / `Xoshiro(n)` for an integer seed.
    pub fn from_seed(seed: i64) -> Xoshiro {
        let mut bytes = Vec::with_capacity(9);
        let neg = seed < 0;
        let mut n = (if neg { !seed } else { seed }) as u64;
        loop {
            bytes.extend_from_slice(&(n as u32).to_le_bytes());
            n >>= 32;
            if n == 0 {
                break;
            }
        }
        if neg {
            bytes.push(1);
        }
        let d = sha256(&bytes);
        let w = |k: usize| u64::from_le_bytes(d[8 * k..8 * k + 8].try_into().unwrap());
        Xoshiro { s: [w(0), w(1), w(2), w(3)] }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.s;
        let result = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        result
    }

    /// Uniform on [0, 1)
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        bits_to_f64(self.next_u64())
    }

    /// `rand(Bool)`
    #[inline]
    pub fn next_bool(&mut self) -> bool {
        (self.next_u64() >> 56) & 1 == 1
    }

    /// Standard normal: Julia's `randn`.
    #[inline]
    pub fn normal(&mut self) -> f64 {
        let r = self.next_u64() >> 12;
        self.normal_from(r)
    }

    /// Julia's `_randn(rng, r)` (r has at most 52 significant bits).
    #[inline]
    fn normal_from(&mut self, r: u64) -> f64 {
        let r = r & 0x000f_ffff_ffff_ffff;
        let rabs = (r >> 1) as i64;
        let idx = (rabs & 0xff) as usize;
        let x = (if r & 1 == 1 { -rabs } else { rabs }) as f64 * f64::from_bits(zig::WI[idx]);
        if rabs < zig::KI[idx] as i64 {
            return x;
        }
        self.normal_unlikely(idx, rabs, x)
    }

    #[cold]
    fn normal_unlikely(&mut self, idx: usize, rabs: i64, x: f64) -> f64 {
        let r = f64::from_bits(zig::NOR_R);
        let inv_r = f64::from_bits(zig::NOR_INV_R);
        if idx == 0 {
            loop {
                let xx = -inv_r * crate::jmath::log1p(-self.next_f64());
                let yy = -crate::jmath::log1p(-self.next_f64());
                if yy + yy > xx * xx {
                    return if (rabs >> 8) & 1 == 1 { -r - xx } else { r + xx };
                }
            }
        }
        let (f0, f1) = (f64::from_bits(zig::FI[idx - 1]), f64::from_bits(zig::FI[idx]));
        if (f0 - f1) * self.next_f64() + f1 < crate::jmath::exp(-0.5 * x * x) {
            x
        } else {
            self.normal()
        }
    }

    /// Standard exponential: Julia's `randexp`.
    #[inline]
    pub fn exp(&mut self) -> f64 {
        let r = self.next_u64() >> 12;
        self.exp_from(r)
    }

    #[inline]
    fn exp_from(&mut self, ri: u64) -> f64 {
        let ri = ri & 0x000f_ffff_ffff_ffff;
        let idx = (ri & 0xff) as usize;
        let x = ri as f64 * f64::from_bits(zig::WE[idx]);
        if ri < zig::KE[idx] {
            return x;
        }
        self.exp_unlikely(idx, x)
    }

    #[cold]
    fn exp_unlikely(&mut self, idx: usize, x: f64) -> f64 {
        if idx == 0 {
            return f64::from_bits(zig::EXP_R) - crate::jmath::log1p(-self.next_f64());
        }
        let (f0, f1) = (f64::from_bits(zig::FE[idx - 1]), f64::from_bits(zig::FE[idx]));
        if (f0 - f1) * self.next_f64() + f1 < crate::jmath::exp(-x) {
            x
        } else {
            self.exp()
        }
    }

    /// Uniform integer in [0, s) (s == 0: the full 64-bit range); Julia's `SamplerRangeNDL`.
    #[inline]
    pub fn below(&mut self, s: u64) -> u64 {
        let mut x = self.next_u64() as u128;
        let mut m = x * s as u128;
        let mut l = m as u64;
        if l < s {
            let t = s.wrapping_neg() % s;
            while l < t {
                x = self.next_u64() as u128;
                m = x * s as u128;
                l = m as u64;
            }
        }
        if s == 0 { x as u64 } else { (m >> 64) as u64 }
    }

    /// `rand(lo:hi)` for a non-empty range.
    #[inline]
    pub fn range_i64(&mut self, lo: i64, hi: i64) -> i64 {
        let s = (hi.wrapping_sub(lo) as u64).wrapping_add(1);
        (self.below(s) as i64).wrapping_add(lo)
    }

    /// Julia's `ltm52(n, mask)`: uniform in [0, n) by masked rejection (used by shuffle/randperm).
    #[inline]
    fn ltm52(&mut self, n: u64, mask: u64) -> u64 {
        loop {
            let x = (self.next_u64() >> 12) & mask;
            if x < n {
                return x;
            }
        }
    }

    /// Bulk generation of raw 64-bit words, as Julia's `rand!` on bit-type arrays: once there
    /// are at least 8 words, 8 lanes are forked from this generator and generate them in
    /// groups of 8; the rest come from this generator.
    pub fn fill_u64(&mut self, out: &mut [u64]) {
        const N: usize = 8;
        let mut i = 0;
        if out.len() >= N {
            const C: [u64; 4] = [0x02011ce34bce797f, 0x5a94851fb48a6e05, 0x3688cf5d48899fa7, 0x867b4bb4c42e5661];
            let mut l = [[0u64; N]; 4];
            for (lane, c) in l.iter_mut().zip(C) {
                for x in lane.iter_mut() {
                    *x = c.wrapping_mul(self.next_u64());
                }
            }
            let [mut s0, mut s1, mut s2, mut s3] = l;
            while i + N <= out.len() {
                for k in 0..N {
                    out[i + k] = s0[k].wrapping_add(s3[k]).rotate_left(23).wrapping_add(s0[k]);
                    let t = s1[k] << 17;
                    s2[k] ^= s0[k];
                    s3[k] ^= s1[k];
                    s1[k] ^= s2[k];
                    s0[k] ^= s3[k];
                    s2[k] ^= t;
                    s3[k] = s3[k].rotate_left(45);
                }
                i += N;
            }
        }
        for x in &mut out[i..] {
            *x = self.next_u64();
        }
    }

    /// `rand!(A::Array{Float64})`
    pub fn fill_f64(&mut self, n: usize) -> Vec<f64> {
        let mut w = vec![0u64; n];
        self.fill_u64(&mut w);
        w.into_iter().map(bits_to_f64).collect()
    }

    /// `randn!(A::Array{Float64})`
    pub fn fill_normal(&mut self, n: usize) -> Vec<f64> {
        if n < 7 {
            return (0..n).map(|_| self.normal()).collect();
        }
        let mut w = vec![0u64; n];
        self.fill_u64(&mut w);
        w.into_iter().map(|u| self.normal_from(u >> 12)).collect()
    }

    /// `randexp!(A::Array{Float64})`
    pub fn fill_exp(&mut self, n: usize) -> Vec<f64> {
        if n < 7 {
            return (0..n).map(|_| self.exp()).collect();
        }
        let mut w = vec![0u64; n];
        self.fill_u64(&mut w);
        w.into_iter().map(|u| self.exp_from(u >> 12)).collect()
    }

    /// `rand!(A::Array{Bool})` (Julia generates 8 Bools per random byte lane, 64 per word).
    pub fn fill_bool(&mut self, n: usize) -> Vec<bool> {
        const N: usize = 8;
        const M: u64 = 0x0101010101010101;
        let mut out = vec![false; n];
        let put = |out: &mut [bool], at: usize, word: u64| {
            for b in 0..8 {
                if at + b < out.len() {
                    out[at + b] = (word >> (8 * b)) & 1 == 1;
                }
            }
        };
        let mut i = 0;
        if n >= 640 {
            const C: [u64; 4] = [0x02011ce34bce797f, 0x5a94851fb48a6e05, 0x3688cf5d48899fa7, 0x867b4bb4c42e5661];
            let mut l = [[0u64; N]; 4];
            for (lane, c) in l.iter_mut().zip(C) {
                for x in lane.iter_mut() {
                    *x = c.wrapping_mul(self.next_u64());
                }
            }
            let [mut s0, mut s1, mut s2, mut s3] = l;
            while i + 64 * N <= n {
                let mut res = [0u64; N];
                for k in 0..N {
                    res[k] = s0[k].wrapping_add(s3[k]).rotate_left(23).wrapping_add(s0[k]);
                    let t = s1[k] << 17;
                    s2[k] ^= s0[k];
                    s3[k] ^= s1[k];
                    s1[k] ^= s2[k];
                    s0[k] ^= s3[k];
                    s2[k] ^= t;
                    s3[k] = s3[k].rotate_left(45);
                }
                for k in 0..8 {
                    for (lane, r) in res.iter().enumerate() {
                        put(&mut out, i + k * N * 8 + lane * 8, (r >> k) & M);
                    }
                }
                i += 64 * N;
            }
        }
        while i + 8 <= n {
            let res = self.next_u64();
            let mut shift = 0;
            while i + 8 <= n && shift < 8 {
                put(&mut out, i, (res >> shift) & M);
                i += 8;
                shift += 1;
            }
        }
        if i < n {
            let res = self.next_u64();
            put(&mut out, i, res & M);
        }
        out
    }

    /// `shuffle!` (Julia 1.11's algorithm).
    pub fn shuffle<T>(&mut self, a: &mut [T]) {
        let n = a.len() as u64;
        let mut mask = 3u64;
        for i in 2..=n {
            let j = self.ltm52(i, mask);
            a.swap((i - 1) as usize, j as usize);
            if i == 1 + mask {
                mask = 2 * mask + 1;
            }
        }
    }

    /// `shuffle!` of a Bool array (Julia 1.11: sets the uncommon value at random positions).
    pub fn shuffle_bool(&mut self, a: &mut [bool]) {
        let len = a.len();
        let old = a.iter().filter(|b| **b).count();
        let uncommon = 2 * old <= len;
        let mut fuel = if uncommon { old } else { len - old };
        if fuel == 0 {
            return;
        }
        a.fill(!uncommon);
        while fuel > 0 {
            let k = self.below(len as u64) as usize;
            if a[k] != uncommon {
                fuel -= 1;
            }
            a[k] = uncommon;
        }
    }

    /// `randperm(n)` (Julia 1.11's algorithm).
    pub fn randperm(&mut self, n: usize) -> Vec<i64> {
        let mut a = vec![0i64; n];
        if n == 0 {
            return a;
        }
        a[0] = 1;
        let mut mask = 3u64;
        for i in 2..=n as u64 {
            let j = self.ltm52(i, mask) + 1;
            if i != j {
                a[(i - 1) as usize] = a[(j - 1) as usize];
            }
            a[(j - 1) as usize] = i as i64;
            if i == 1 + mask {
                mask = 2 * mask + 1;
            }
        }
        a
    }
}

#[inline]
fn bits_to_f64(u: u64) -> f64 {
    (u >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// SHA-256 (FIPS 180-4), for seeding.
pub fn sha256(msg: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    let mut h: [u32; 8] = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
    let mut m = msg.to_vec();
    m.push(0x80);
    while m.len() % 64 != 56 {
        m.push(0);
    }
    m.extend_from_slice(&((msg.len() as u64) * 8).to_be_bytes());
    for chunk in m.chunks(64) {
        let mut w = [0u32; 64];
        for t in 0..16 {
            w[t] = u32::from_be_bytes(chunk[4 * t..4 * t + 4].try_into().unwrap());
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7) ^ w[t - 15].rotate_right(18) ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17) ^ w[t - 2].rotate_right(19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16].wrapping_add(s0).wrapping_add(w[t - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for t in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[t]).wrapping_add(w[t]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (x, y) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *x = x.wrapping_add(y);
        }
    }
    let mut out = [0u8; 32];
    for (k, x) in h.iter().enumerate() {
        out[4 * k..4 * k + 4].copy_from_slice(&x.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_known() {
        let hex: String = sha256(b"abc").iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
