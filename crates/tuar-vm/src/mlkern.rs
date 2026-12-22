//! Kernels of the machine learning library (`stdlib/ml.tuar`): tree growing on histograms,
//! mini-batch backpropagation with Adam, and coordinate descent for the elastic net.
//!
//! They are Rust because the compiler for Tuar code has no loops on vectors wider than two
//! numbers. Hot loops are plain Rust compiled twice, once for AVX2 and FMA (`wide!`, chosen at
//! run time); matrix products are faer's.
use crate::builtins::{nargs, to_f64, to_i64};
use crate::interp::{Ctrl, Interp, R};
use crate::value::*;
use faer::linalg::matmul::{matmul, triangular};
use faer::{Accum, MatMut, MatRef, Par};

type Kw<'a> = &'a [(Sym, Value)];

/// `wide!(name = body(args) -> ret)`: `name` runs `body`, which must be `#[inline(always)]`,
/// compiled for AVX2 and FMA where the CPU has them.
macro_rules! wide {
    ($name:ident = $body:ident($($a:ident: $t:ty),* $(,)?) $(-> $r:ty)?) => {
        #[allow(clippy::too_many_arguments)]
        fn $name($($a: $t),*) $(-> $r)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2,fma")]
                #[allow(clippy::too_many_arguments)]
                unsafe fn hard($($a: $t),*) $(-> $r)? {
                    $body($($a),*)
                }
                if crate::bayes::density::has_avx2_fma() {
                    // SAFETY: the CPU has AVX2 and FMA (checked at run time).
                    return unsafe { hard($($a),*) };
                }
            }
            $body($($a),*)
        }
    };
}

fn floats<'v>(it: &mut Interp, v: &'v Value) -> Result<&'v [f64], Ctrl> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::F64(d) => Ok(d),
            _ => Err(it.err("machine learning kernel: expected Float64 numbers")),
        },
        _ => Err(it.err("machine learning kernel: expected an array")),
    }
}
fn ints<'v>(it: &mut Interp, v: &'v Value) -> Result<&'v [i64], Ctrl> {
    match v {
        Value::Arr(a) => match &a.data {
            ArrData::I64(d) => Ok(d),
            _ => Err(it.err("machine learning kernel: expected integers")),
        },
        _ => Err(it.err("machine learning kernel: expected an array")),
    }
}
fn check(it: &mut Interp, ok: bool) -> Result<(), Ctrl> {
    if ok { Ok(()) } else { Err(it.err("machine learning kernel: arguments of inconsistent sizes")) }
}
fn vf(v: Vec<f64>) -> Value {
    Value::arr(Array::vec_f64(v))
}
fn vi(v: Vec<i64>) -> Value {
    Value::arr(Array::vec_i64(v))
}

// ---------------------------------------------------------------------------------- numerics

/// exp, to about 1 ulp, in a form that compiles to vector code.
#[inline(always)]
fn vexp(x: f64) -> f64 {
    const MAGIC: f64 = 6755399441055744.0; // 1.5 * 2^52: adding it leaves round(x) in the low bits
    let x = x.clamp(-708.0, 709.0);
    let t = x * std::f64::consts::LOG2_E + MAGIC;
    let k = t - MAGIC;
    let r = (x - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    let mut p = 1.0 / 6227020800.0;
    for c in [
        1.0 / 479001600.0,
        1.0 / 39916800.0,
        1.0 / 3628800.0,
        1.0 / 362880.0,
        1.0 / 40320.0,
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    ] {
        p = p * r + c;
    }
    p * f64::from_bits((t.to_bits() << 52).wrapping_add(1023 << 52))
}
#[inline(always)]
fn vlogistic(x: f64) -> f64 {
    1.0 / (1.0 + vexp(-x))
}
#[inline(always)]
fn axpy_body(y: &mut [f64], a: f64, x: &[f64]) {
    for (y, x) in y.iter_mut().zip(x) {
        *y += a * x;
    }
}
wide!(axpy = axpy_body(y: &mut [f64], a: f64, x: &[f64]));

fn mat(d: &[f64], m: usize, n: usize) -> MatRef<'_, f64> {
    MatRef::from_column_major_slice(&d[..m * n], m, n)
}
fn mat_mut(d: &mut [f64], m: usize, n: usize) -> MatMut<'_, f64> {
    MatMut::from_column_major_slice_mut(&mut d[..m * n], m, n)
}

// ------------------------------------------------------------------------------------- trees

/// A bin number (from 0) stored in one or two bytes.
trait Code: Copy {
    fn at(self) -> usize;
}
impl Code for u8 {
    #[inline(always)]
    fn at(self) -> usize {
        self as usize
    }
}
impl Code for u16 {
    #[inline(always)]
    fn at(self) -> usize {
        self as usize
    }
}
/// Packed codes back from the Int64 vector that carries them.
fn unpack<C: Code>(b: &[i64]) -> &[C] {
    // SAFETY: any bytes are valid u8/u16, whose alignment is below that of i64; same extent.
    unsafe { std::slice::from_raw_parts(b.as_ptr().cast::<C>(), std::mem::size_of_val(b) / std::mem::size_of::<C>()) }
}
fn narrow(nb: &[i64]) -> bool {
    nb.iter().all(|b| *b <= 256)
}

/// `_ml_pack(B, nb)`: the bin numbers `B` (1 ... nb[j], columns end to end) in one byte each, or two
/// where a column has more than 256 bins, as an opaque Int64 vector for the functions below.
pub fn b_ml_pack(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_ml_pack", a, 2, 2)?;
    let (b, nb) = (ints(it, &a[0])?, ints(it, &a[1])?);
    let p = nb.len();
    check(it, p > 0 && b.len() % p == 0 && nb.iter().all(|k| (1..=65536).contains(k)))?;
    let n = b.len() / p;
    check(it, (0..p).all(|j| b[j * n..(j + 1) * n].iter().all(|c| (1..=nb[j]).contains(c))))?;
    let bytes: Vec<u8> = if narrow(nb) { b.iter().map(|c| (c - 1) as u8).collect() } else { b.iter().flat_map(|c| ((c - 1) as u16).to_ne_bytes()).collect() };
    Ok(vi(bytes
        .chunks(8)
        .map(|c| {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            i64::from_ne_bytes(w)
        })
        .collect()))
}

/// Sums over the rows of a node in one bin: target, weight, number of rows, unused.
type Cell = [f64; 4];

#[derive(Default)]
struct Tree {
    feat: Vec<i64>,
    cut: Vec<i64>,
    left: Vec<i64>,
    right: Vec<i64>,
    val: Vec<f64>,
    gain: Vec<f64>,
    count: Vec<i64>,
    /// the node's rows, in `Grown::rows`
    range: Vec<(usize, usize)>,
}
struct Grown {
    tree: Tree,
    rows: Vec<u32>,
}
struct Rules {
    lambda: f64,
    mingain: f64,
    maxdepth: usize,
    minleaf: usize,
    minweight: f64,
    mtry: usize,
}
#[derive(Clone, Copy)]
struct Split {
    gain: f64,
    col: usize,
    lo: usize,
    hi: usize,
}

#[inline(always)]
fn fill_body<C: Code>(hist: &mut [Cell], codes: &[C], rows: &[u32], gh: &[Cell]) {
    for (r, v) in rows.iter().zip(gh) {
        let c = &mut hist[codes[*r as usize].at()];
        for l in 0..4 {
            c[l] += v[l];
        }
    }
}
wide!(fill8 = fill_body(hist: &mut [Cell], codes: &[u8], rows: &[u32], gh: &[Cell]));
wide!(fill16 = fill_body(hist: &mut [Cell], codes: &[u16], rows: &[u32], gh: &[Cell]));
trait Fill: Code {
    fn fill(hist: &mut [Cell], codes: &[Self], rows: &[u32], gh: &[Cell]);
}
impl Fill for u8 {
    fn fill(hist: &mut [Cell], codes: &[u8], rows: &[u32], gh: &[Cell]) {
        fill8(hist, codes, rows, gh)
    }
}
impl Fill for u16 {
    fn fill(hist: &mut [Cell], codes: &[u16], rows: &[u32], gh: &[Cell]) {
        fill16(hist, codes, rows, gh)
    }
}

#[inline(always)]
fn less_body(a: &mut [Cell], b: &[Cell]) {
    for (a, b) in a.iter_mut().zip(b) {
        for l in 0..4 {
            a[l] -= b[l];
        }
    }
}
wide!(less = less_body(a: &mut [Cell], b: &[Cell]));

/// The best split of a node on one column from its histogram, if better than `best`.
#[allow(clippy::too_many_arguments)]
fn scan(hist: &[Cell], col: usize, nrows: usize, sg: f64, sh: f64, score: f64, r: &Rules, best: &mut Split) -> bool {
    let (mut g, mut h, mut c, mut filled) = (0.0, 0.0, 0usize, 0);
    let mut pending = false; // the best split so far ends at the last filled bin
    for (b, cell) in hist.iter().enumerate() {
        if cell[2] == 0.0 {
            continue;
        }
        filled += 1;
        if pending {
            best.hi = b - 1;
            pending = false;
        }
        g += cell[0];
        h += cell[1];
        c += cell[2] as usize;
        let right = nrows - c;
        if right == 0 {
            break;
        }
        let rh = sh - h;
        if c >= r.minleaf && right >= r.minleaf && h >= r.minweight && rh >= r.minweight && h + r.lambda > 0.0 && rh + r.lambda > 0.0 {
            let v = g * g / (h + r.lambda) + (sg - g) * (sg - g) / (rh + r.lambda) - score;
            if v > best.gain {
                *best = Split { gain: v, col, lo: b, hi: b };
                pending = true;
            }
        }
    }
    filled > 1
}

/// As `scan`, for k targets: `hist` has k sums of targets, the weight and the count per bin.
#[allow(clippy::too_many_arguments)]
fn scan_many(hist: &[f64], k: usize, col: usize, nrows: usize, total: &[f64], sh: f64, score: f64, r: &Rules, acc: &mut [f64], best: &mut Split) -> bool {
    acc.fill(0.0);
    let (mut h, mut c, mut filled) = (0.0, 0usize, 0);
    let mut pending = false;
    for (b, cell) in hist.chunks_exact(k + 2).enumerate() {
        if cell[k + 1] == 0.0 {
            continue;
        }
        filled += 1;
        if pending {
            best.hi = b - 1;
            pending = false;
        }
        h += cell[k];
        c += cell[k + 1] as usize;
        let (mut sl, mut sr) = (0.0, 0.0);
        for ((a, t), x) in acc.iter_mut().zip(total).zip(cell) {
            *a += x;
            sl += *a * *a;
            sr += (t - *a) * (t - *a);
        }
        let right = nrows - c;
        if right == 0 {
            break;
        }
        let rh = sh - h;
        if c >= r.minleaf && right >= r.minleaf && h >= r.minweight && rh >= r.minweight && h + r.lambda > 0.0 && rh + r.lambda > 0.0 {
            let v = sl / (h + r.lambda) + sr / (rh + r.lambda) - score;
            if v > best.gain {
                *best = Split { gain: v, col, lo: b, hi: b };
                pending = true;
            }
        }
    }
    filled > 1
}

/// Grow one tree (see `mltrees.tuar` for the gain and the meaning of the arrays). Nodes are numbered
/// breadth first. With one target and every column tried, the histograms of the larger child of a
/// split are its parent's less its sibling's, so that only the smaller child's rows are read.
#[allow(clippy::too_many_arguments)]
fn grow<C: Fill>(codes: &[C], n: usize, nb: &[i64], mut rows: Vec<u32>, g: &[f64], h: &[f64], k: usize, r: &Rules, seed: i64) -> Grown {
    let p = nb.len();
    let width = nb.iter().copied().max().unwrap_or(1) as usize;
    let col = |j: usize| &codes[j * n..(j + 1) * n];
    let mut t = Tree::default();
    let mut depth = vec![0usize];
    let mut stored: Vec<Option<Vec<Cell>>> = vec![None]; // histograms of nodes still to be split
    let mut spare: Vec<Vec<Cell>> = Vec::new();
    let mut hist = vec![[0.0; 4]; width];
    let mut many = vec![0.0; if k > 1 { width * (k + 2) } else { 0 }];
    let mut gh = vec![[0.0; 4]; rows.len()];
    let mut buf = vec![0u32; rows.len()];
    let (mut total, mut acc) = (vec![0.0; k], vec![0.0; k]);
    let mut perm: Vec<usize> = (0..p).collect();
    let mut x = seed;
    t.range.push((0, rows.len()));
    let subtract = k == 1 && r.mtry >= p;
    let gather = |rows: &[u32], gh: &mut [Cell]| {
        for (i, v) in rows.iter().zip(gh) {
            *v = [g[*i as usize], h[*i as usize], 1.0, 0.0];
        }
    };
    let mut node = 0;
    while node < t.range.len() {
        let (a, b) = t.range[node];
        let nrows = b - a;
        t.count.push(nrows as i64);
        let mut sh = 0.0;
        total.fill(0.0);
        if k == 1 {
            gather(&rows[a..b], &mut gh[a..b]);
            for v in &gh[a..b] {
                total[0] += v[0];
                sh += v[1];
            }
        } else {
            for i in &rows[a..b] {
                sh += h[*i as usize];
                for (c, s) in total.iter_mut().enumerate() {
                    *s += g[c * n + *i as usize];
                }
            }
        }
        let w = sh + r.lambda;
        t.val.extend(total.iter().map(|s| if w > 0.0 { s / w } else { 0.0 }));
        let score = if w > 0.0 { total.iter().map(|s| s * s).sum::<f64>() / w } else { 0.0 };
        let pure = k > 1 && total.contains(&sh);
        let mut best = Split { gain: r.mingain, col: usize::MAX, lo: 0, hi: 0 };
        let mut mine = stored[node].take();
        if !pure && depth[node] < r.maxdepth && nrows >= 2 * r.minleaf {
            if subtract && mine.is_none() && nrows > width {
                let mut m = spare.pop().unwrap_or_else(|| vec![[0.0; 4]; width * p]);
                m.fill([0.0; 4]);
                for (j, m) in m.chunks_exact_mut(width).enumerate() {
                    C::fill(m, col(j), &rows[a..b], &gh[a..b]);
                }
                mine = Some(m);
            }
            let (mut tried, mut q) = (0, p);
            while q > 0 && tried < r.mtry {
                let mut j = perm[q - 1];
                if r.mtry < p {
                    x = (x * 48271) % 2147483647;
                    let s = (x % q as i64) as usize;
                    j = perm[s];
                    perm[s] = perm[q - 1];
                    perm[q - 1] = j;
                }
                q -= 1;
                let bins = nb[j] as usize;
                if bins < 2 {
                    continue;
                }
                let varies = if let Some(m) = &mine {
                    scan(&m[j * width..j * width + bins], j, nrows, total[0], sh, score, r, &mut best)
                } else if k == 1 {
                    let hist = &mut hist[..bins];
                    hist.fill([0.0; 4]);
                    C::fill(hist, col(j), &rows[a..b], &gh[a..b]);
                    scan(hist, j, nrows, total[0], sh, score, r, &mut best)
                } else {
                    let many = &mut many[..bins * (k + 2)];
                    many.fill(0.0);
                    let codes = col(j);
                    for i in &rows[a..b] {
                        let i = *i as usize;
                        let c = codes[i].at() * (k + 2);
                        let cell = &mut many[c..c + k + 2];
                        for (l, v) in cell[..k].iter_mut().enumerate() {
                            *v += g[l * n + i];
                        }
                        cell[k] += h[i];
                        cell[k + 1] += 1.0;
                    }
                    scan_many(many, k, j, nrows, &total, sh, score, r, &mut acc, &mut best)
                };
                tried += varies as usize;
            }
        }
        if best.col == usize::MAX {
            t.feat.push(0);
            t.cut.push(0);
            t.left.push(0);
            t.right.push(0);
            t.gain.push(0.0);
            spare.extend(mine);
        } else {
            // the middle of the gap between the two sides' nearest filled bins
            let cut = (best.lo + best.hi + 2) / 2 - 1;
            let codes = col(best.col);
            let (mut l, mut m) = (a, 0);
            for i in a..b {
                let row = rows[i];
                let left = codes[row as usize].at() <= cut;
                rows[l] = row;
                buf[m] = row;
                l += left as usize;
                m += !left as usize;
            }
            rows[l..b].copy_from_slice(&buf[..m]);
            let next = t.range.len();
            t.feat.push(best.col as i64 + 1);
            t.cut.push(cut as i64 + 1);
            t.left.push(next as i64 + 1);
            t.right.push(next as i64 + 2);
            t.gain.push(best.gain);
            t.range.extend([(a, l), (l, b)]);
            depth.extend([depth[node] + 1; 2]);
            stored.extend([None, None]);
            if let Some(mut m) = mine {
                let (small, large, which) = if l - a <= b - l { ((a, l), (l, b), next + 1) } else { ((l, b), (a, l), next) };
                let splits = |v: (usize, usize)| v.1 - v.0 >= 2 * r.minleaf && v.1 - v.0 > width;
                if depth[next] < r.maxdepth && splits(large) {
                    let mut s = spare.pop().unwrap_or_else(|| vec![[0.0; 4]; width * p]);
                    s.fill([0.0; 4]);
                    gather(&rows[small.0..small.1], &mut gh[small.0..small.1]);
                    for (j, s) in s.chunks_exact_mut(width).enumerate() {
                        C::fill(s, col(j), &rows[small.0..small.1], &gh[small.0..small.1]);
                    }
                    less(&mut m, &s);
                    stored[which] = Some(m);
                    if splits(small) {
                        stored[2 * next + 1 - which] = Some(s);
                    } else {
                        spare.push(s);
                    }
                } else {
                    spare.push(m);
                }
            }
        }
        node += 1;
    }
    Grown { tree: t, rows }
}

fn tree_values(t: Tree) -> Vec<Value> {
    let n = t.feat.len() as i64;
    vec![Value::Int(n), vi(t.feat), vi(t.cut), vi(t.left), vi(t.right), vf(t.val), vf(t.gain), vi(t.count)]
}

/// Add scale × the tree's values to `f` for the rows `i` with `on(i)`.
#[allow(clippy::too_many_arguments)]
fn add_tree<C: Code>(f: &mut [f64], codes: &[C], n: usize, k: usize, t: &Tree, on: impl Fn(usize) -> bool) {
    for i in (0..n).filter(|i| on(*i)) {
        let mut q = 0;
        while t.feat[q] > 0 {
            let left = codes[(t.feat[q] as usize - 1) * n + i].at() < t.cut[q] as usize;
            q = if left { t.left[q] } else { t.right[q] } as usize - 1;
        }
        for c in 0..k {
            f[c * n + i] += t.val[q * k + c];
        }
    }
}

struct TreeArgs<'v> {
    b: &'v [i64],
    n: usize,
    nb: &'v [i64],
    rows: Vec<u32>,
    g: &'v [f64],
    h: &'v [f64],
    k: usize,
    rules: Rules,
    seed: i64,
}
/// (B, n, nb, rows, G, H, K, λ, min_gain, max_depth, min_leaf, min_weight, mtry, seed)
fn tree_args<'v>(it: &mut Interp, a: &'v [Value]) -> Result<TreeArgs<'v>, Ctrl> {
    let (b, n, nb, rows) = (ints(it, &a[0])?, to_i64(it, &a[1])? as usize, ints(it, &a[2])?, ints(it, &a[3])?);
    let (g, h, k) = (floats(it, &a[4])?, floats(it, &a[5])?, to_i64(it, &a[6])?.max(1) as usize);
    let bytes = n * nb.len() * if narrow(nb) { 1 } else { 2 };
    check(it, b.len() * 8 >= bytes && n < u32::MAX as usize && g.len() >= n * k && h.len() >= n && rows.iter().all(|r| *r >= 1 && *r as usize <= n))?;
    let rules = Rules {
        lambda: to_f64(it, &a[7])?,
        mingain: to_f64(it, &a[8])?,
        maxdepth: to_i64(it, &a[9])?.max(0) as usize,
        minleaf: to_i64(it, &a[10])?.max(1) as usize,
        minweight: to_f64(it, &a[11])?,
        mtry: to_i64(it, &a[12])?.max(1) as usize,
    };
    Ok(TreeArgs { b, n, nb, rows: rows.iter().map(|r| (*r - 1) as u32).collect(), g, h, k, rules, seed: to_i64(it, &a[13])? })
}

/// `_tree_grow(B, n, nb, rows, G, H, K, λ, min_gain, max_depth, min_leaf, min_weight, mtry, seed)`: one
/// tree, (nodes, feat, cut, left, right, val, gain, count).
pub fn b_tree_grow(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_tree_grow", a, 14, 14)?;
    let t = tree_args(it, a)?;
    let g = if narrow(t.nb) { grow::<u8>(unpack(t.b), t.n, t.nb, t.rows, t.g, t.h, t.k, &t.rules, t.seed) } else { grow::<u16>(unpack(t.b), t.n, t.nb, t.rows, t.g, t.h, t.k, &t.rules, t.seed) };
    Ok(Value::tuple(tree_values(g.tree)))
}

/// `_tree_bag(F, seen, <arguments of _tree_grow>)`: one tree of a forest, and `F` (rows × K, flat)
/// with its values added for the rows it did not use, which are counted in `seen`:
/// (F, seen, tree).
pub fn b_tree_bag(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_tree_bag", a, 16, 16)?;
    let t = tree_args(it, &a[2..])?;
    let (mut f, mut seen) = (floats(it, &a[0])?.to_vec(), floats(it, &a[1])?.to_vec());
    check(it, f.len() == t.n * t.k && seen.len() == t.n)?;
    let mut used = vec![false; t.n];
    t.rows.iter().for_each(|r| used[*r as usize] = true);
    for (s, u) in seen.iter_mut().zip(&used) {
        *s += !u as u8 as f64;
    }
    let tree = if narrow(t.nb) {
        let g = grow::<u8>(unpack(t.b), t.n, t.nb, t.rows, t.g, t.h, t.k, &t.rules, t.seed).tree;
        add_tree::<u8>(&mut f, unpack(t.b), t.n, t.k, &g, |i| !used[i]);
        g
    } else {
        let g = grow::<u16>(unpack(t.b), t.n, t.nb, t.rows, t.g, t.h, t.k, &t.rules, t.seed).tree;
        add_tree::<u16>(&mut f, unpack(t.b), t.n, t.k, &g, |i| !used[i]);
        g
    };
    Ok(Value::tuple(vec![vf(f), vf(seen), Value::tuple(tree_values(tree))]))
}

/// `_tree_boost(F, out, rate, <arguments of _tree_grow>)`: one tree of a boosted model (K = 1), its
/// values times `rate`, and `F` (rows × outputs, flat) with them added to column `out` for every
/// row: (F, tree).
pub fn b_tree_boost(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_tree_boost", a, 17, 17)?;
    let t = tree_args(it, &a[3..])?;
    let (mut f, out, rate) = (floats(it, &a[0])?.to_vec(), to_i64(it, &a[1])?, to_f64(it, &a[2])?);
    check(it, t.k == 1 && out >= 1 && f.len() >= out as usize * t.n)?;
    let col = &mut f[(out as usize - 1) * t.n..out as usize * t.n];
    let mut used = vec![false; t.n];
    t.rows.iter().for_each(|r| used[*r as usize] = true);
    let all = t.rows.len() >= t.n && used.iter().all(|u| *u);
    let mut g = if narrow(t.nb) { grow::<u8>(unpack(t.b), t.n, t.nb, t.rows, t.g, t.h, 1, &t.rules, t.seed) } else { grow::<u16>(unpack(t.b), t.n, t.nb, t.rows, t.g, t.h, 1, &t.rules, t.seed) };
    g.tree.val.iter_mut().for_each(|v| *v *= rate);
    // the rows the tree was grown on are already sorted into its leaves
    for (q, (from, to)) in g.tree.range.iter().enumerate() {
        if g.tree.feat[q] == 0 {
            for r in &g.rows[*from..*to] {
                col[*r as usize] += g.tree.val[q];
            }
        }
    }
    if !all {
        if narrow(t.nb) {
            add_tree::<u8>(col, unpack(t.b), t.n, 1, &g.tree, |i| !used[i]);
        } else {
            add_tree::<u16>(col, unpack(t.b), t.n, 1, &g.tree, |i| !used[i]);
        }
    }
    Ok(Value::tuple(vec![vf(f), Value::tuple(tree_values(g.tree))]))
}

// ---------------------------------------------------------------------------------- networks

/// Outputs `h` of the activation with code `act` (see `_ACT_NAMES` in mlnets.tuar) for inputs `z`.
#[inline(always)]
fn act_body(h: &mut [f64], z: &[f64], act: i64) {
    let it = h.iter_mut().zip(z);
    match act {
        0 => h.copy_from_slice(z),
        1 => it.for_each(|(h, z)| *h = 1.0 - 2.0 / (vexp(2.0 * z) + 1.0)),
        2 => it.for_each(|(h, z)| *h = if *z > 0.0 { *z } else { 0.0 }),
        3 => it.for_each(|(h, z)| *h = vlogistic(*z)),
        4 => it.for_each(|(h, z)| *h = crate::specfun::log1pexp(*z)),
        5 => it.for_each(|(h, z)| *h = z * 0.5 * libm::erfc(-std::f64::consts::FRAC_1_SQRT_2 * z)),
        _ => it.for_each(|(h, z)| *h = z * vlogistic(*z)),
    }
}
wide!(act = act_body(h: &mut [f64], z: &[f64], act: i64));

/// Errors `d` times the derivative of the activation.
#[inline(always)]
fn dact_body(d: &mut [f64], z: &[f64], h: &[f64], act: i64) {
    let it = d.iter_mut().zip(z).zip(h);
    match act {
        0 => {}
        1 => it.for_each(|((d, _), h)| *d *= 1.0 - h * h),
        2 => it.for_each(|((d, z), _)| *d = if *z > 0.0 { *d } else { 0.0 }),
        3 => it.for_each(|((d, _), h)| *d *= h * (1.0 - h)),
        4 => it.for_each(|((d, z), _)| *d *= vlogistic(*z)),
        5 => it.for_each(|((d, z), _)| *d *= 0.5 * libm::erfc(-std::f64::consts::FRAC_1_SQRT_2 * z) + z * 0.3989422804014327 * vexp(-0.5 * z * z)),
        _ => it.for_each(|((d, z), h)| {
            let s = vlogistic(*z);
            *d *= s + h * (1.0 - s)
        }),
    }
}
wide!(dact = dact_body(d: &mut [f64], z: &[f64], h: &[f64], act: i64));

#[inline(always)]
fn adam_body(w: &mut [f64], m: &mut [f64], v: &mut [f64], g: &[f64], decay: &[f64], scale: f64, lr: f64, c1: f64, c2: f64) {
    for ((((w, m), v), g), d) in w.iter_mut().zip(m).zip(v).zip(g).zip(decay) {
        let u = g * scale;
        *m = 0.9 * *m + 0.1 * u;
        *v = 0.999 * *v + 0.001 * u * u;
        *w -= lr * ((*m * c1) / ((*v * c2).sqrt() + 1.0e-8) + d * *w);
    }
}
wide!(adam = adam_body(w: &mut [f64], m: &mut [f64], v: &mut [f64], g: &[f64], decay: &[f64], scale: f64, lr: f64, c1: f64, c2: f64));

/// A network's shape and the space for one mini-batch: per layer, units × observations.
struct Net<'v> {
    sizes: Vec<usize>,
    acts: &'v [i64],
    drops: &'v [f64],
    softmax: bool,
    h: Vec<Vec<f64>>,
    z: Vec<Vec<f64>>,
    d: Vec<Vec<f64>>,
    seed: i64,
}
impl<'v> Net<'v> {
    fn new(it: &mut Interp, sizes: &'v Value, acts: &'v Value, drops: &'v Value, loss: &Value, seed: &Value, batch: usize) -> Result<Net<'v>, Ctrl> {
        let (s, acts, drops) = (ints(it, sizes)?, ints(it, acts)?, floats(it, drops)?);
        check(it, s.len() == acts.len() + 1 && drops.len() == acts.len() && !acts.is_empty() && s.iter().all(|s| *s > 0))?;
        let sizes: Vec<usize> = s.iter().map(|s| *s as usize).collect();
        let space = || sizes.iter().map(|s| vec![0.0; s * batch]).collect::<Vec<_>>();
        Ok(Net { h: space(), z: space(), d: space(), acts, drops, softmax: to_i64(it, loss)? == 1, seed: to_i64(it, seed)?, sizes })
    }
    fn weights(&self) -> usize {
        self.sizes.windows(2).map(|s| (s[0] + 1) * s[1]).sum()
    }
    /// The summed loss over the observations `obs` (columns of x and y, from 1) and, in `g`, its
    /// gradient. Layer l's weights are inputs × units, then its biases.
    fn gradient(&mut self, g: &mut [f64], w: &[f64], x: &[f64], y: &[f64], obs: &[i64]) -> f64 {
        let (b, layers, s) = (obs.len(), self.acts.len(), &self.sizes);
        for (h, i) in self.h[0].chunks_exact_mut(s[0]).zip(obs) {
            let i = (*i as usize - 1) * s[0];
            h.copy_from_slice(&x[i..i + s[0]]);
        }
        let mut off = 0;
        for l in 0..layers {
            let (p, q) = (s[l], s[l + 1]);
            if self.drops[l] > 0.0 {
                let keep = 1.0 - self.drops[l];
                for h in &mut self.h[l][..p * b] {
                    self.seed = (self.seed * 48271) % 2147483647;
                    *h = if (self.seed as f64) < keep * 2147483647.0 { *h / keep } else { 0.0 };
                }
            }
            let z = &mut self.z[l + 1][..q * b];
            matmul(mat_mut(z, q, b), Accum::Replace, mat(&w[off..], p, q).transpose(), mat(&self.h[l], p, b), 1.0, Par::Seq);
            let bias = &w[off + p * q..off + p * q + q];
            for z in z.chunks_exact_mut(q) {
                for (z, b) in z.iter_mut().zip(bias) {
                    *z += b;
                }
            }
            act(&mut self.h[l + 1][..q * b], z, self.acts[l]);
            off += (p + 1) * q;
        }
        let q = s[layers];
        let mut total = 0.0;
        for ((d, f), i) in self.d[layers].chunks_exact_mut(q).zip(self.h[layers].chunks_exact(q)).zip(obs) {
            let y = &y[(*i as usize - 1) * q..*i as usize * q];
            if self.softmax {
                let m = f.iter().fold(f64::NEG_INFINITY, |m, v| m.max(*v));
                let e: f64 = f.iter().map(|v| vexp(v - m)).sum();
                for ((d, f), y) in d.iter_mut().zip(f).zip(y) {
                    total -= y * (f - m - crate::jmath::log(e));
                    *d = vexp(f - m) / e - y;
                }
            } else {
                for ((d, f), y) in d.iter_mut().zip(f).zip(y) {
                    *d = f - y;
                    total += 0.5 * *d * *d;
                }
            }
        }
        for l in (0..layers).rev() {
            let (p, q) = (s[l], s[l + 1]);
            off -= (p + 1) * q;
            let (before, after) = self.d.split_at_mut(l + 1);
            let e = &mut after[0][..q * b];
            dact(e, &self.z[l + 1][..q * b], &self.h[l + 1][..q * b], self.acts[l]);
            let (gw, gb) = g[off..off + (p + 1) * q].split_at_mut(p * q);
            matmul(mat_mut(gw, p, q), Accum::Replace, mat(&self.h[l], p, b), mat(e, q, b).transpose(), 1.0, Par::Seq);
            gb.fill(0.0);
            for e in e.chunks_exact(q) {
                for (g, e) in gb.iter_mut().zip(e) {
                    *g += e;
                }
            }
            if l > 0 {
                let d = &mut before[l][..p * b];
                matmul(mat_mut(d, p, b), Accum::Replace, mat(&w[off..], p, q), mat(e, q, b), 1.0, Par::Seq);
                // through dropout: the scale of the inputs kept (a dropped input is exactly 0)
                if self.drops[l] > 0.0 {
                    let keep = 1.0 - self.drops[l];
                    for (d, h) in d.iter_mut().zip(&self.h[l]) {
                        *d = if *h == 0.0 { 0.0 } else { *d / keep };
                    }
                }
            }
        }
        total
    }
}

/// `_nn_grad(w, X, Y, order, sizes, acts, drops, loss, seed)`: (gradient, summed loss) over the
/// observations `order`, the columns of X (inputs) and Y (outputs). loss 0: half squared error; 1:
/// cross-entropy of the softmax.
pub fn b_nn_grad(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_nn_grad", a, 9, 9)?;
    let (w, x, y, order) = (floats(it, &a[0])?, floats(it, &a[1])?, floats(it, &a[2])?, ints(it, &a[3])?);
    let mut net = Net::new(it, &a[4], &a[5], &a[6], &a[7], &a[8], order.len())?;
    let (p, q) = (net.sizes[0], net.sizes[net.acts.len()]);
    check(it, w.len() == net.weights() && order.iter().all(|i| *i >= 1 && *i as usize * p <= x.len() && *i as usize * q <= y.len()))?;
    let mut g = vec![0.0; w.len()];
    let loss = net.gradient(&mut g, w, x, y, order);
    Ok(Value::tuple(vec![vf(g), Value::Float(loss)]))
}

/// `_nn_epoch(w, m, v, X, Y, order, sizes, acts, drops, loss, batch, lr, decay, step, seed)`: one pass
/// over the data in mini-batches with Adam (Kingma & Ba 2015) and decoupled weight decay (AdamW),
/// which leaves the biases (decay 0) alone: (w, m, v, mean loss, steps so far, seed).
pub fn b_nn_epoch(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_nn_epoch", a, 15, 15)?;
    let (mut w, mut m, mut v) = (floats(it, &a[0])?.to_vec(), floats(it, &a[1])?.to_vec(), floats(it, &a[2])?.to_vec());
    let (x, y, order) = (floats(it, &a[3])?, floats(it, &a[4])?, ints(it, &a[5])?);
    let batch = (to_i64(it, &a[10])?.max(1) as usize).min(order.len().max(1));
    let (lr, decay, mut step) = (to_f64(it, &a[11])?, floats(it, &a[12])?, to_i64(it, &a[13])?);
    let mut net = Net::new(it, &a[6], &a[7], &a[8], &a[9], &a[14], batch)?;
    let (p, q, np) = (net.sizes[0], net.sizes[net.acts.len()], net.weights());
    check(it, [w.len(), m.len(), v.len(), decay.len()] == [np; 4] && order.iter().all(|i| *i >= 1 && *i as usize * p <= x.len() && *i as usize * q <= y.len()))?;
    let mut g = vec![0.0; np];
    let mut total = 0.0;
    for obs in order.chunks(batch) {
        total += net.gradient(&mut g, &w, x, y, obs);
        step += 1;
        let c = |beta: f64| 1.0 / (1.0 - beta.powi(step.min(1 << 30) as i32));
        adam(&mut w, &mut m, &mut v, &g, decay, 1.0 / obs.len() as f64, lr, c(0.9), c(0.999));
    }
    Ok(Value::tuple(vec![vf(w), vf(m), vf(v), Value::Float(total / order.len() as f64), Value::Int(step), Value::Int(net.seed)]))
}

// ------------------------------------------------------------------------------- elastic net

/// Coordinate descent for ½ b'A b - b'c + λ (α|b|₁ + (1 - α)|b|²/2), given g = c - A b, which is kept
/// up to date. After each full pass, only the nonzero coefficients are cycled until they settle.
#[inline(always)]
fn gram_cd_body(b: &mut [f64], g: &mut [f64], a: &[f64], lam: f64, alpha: f64, tol: f64) {
    let p = b.len();
    let mut full = true;
    for _ in 0..1000000 {
        let mut most: f64 = 0.0;
        for j in 0..p {
            let col = &a[j * p..(j + 1) * p];
            let v = col[j];
            if (full || b[j] != 0.0) && v > 0.0 {
                let s = g[j] + v * b[j];
                // (+ 0.0: never -0.0)
                let u = (s.abs() - lam * alpha).max(0.0).copysign(s) / (v + lam * (1.0 - alpha)) + 0.0;
                let d = u - b[j];
                if d != 0.0 {
                    b[j] = u;
                    axpy_body(g, -d, col);
                    most = most.max(v * d * d);
                }
            }
        }
        if most < tol {
            if full {
                return;
            }
            full = true;
        } else {
            full = false;
        }
    }
}
wide!(gram_cd = gram_cd_body(b: &mut [f64], g: &mut [f64], a: &[f64], lam: f64, alpha: f64, tol: f64));

/// C = V'V for the n × s matrix V.
fn cross(v: &[f64], n: usize, s: usize) -> Vec<f64> {
    let mut c = vec![0.0; s * s];
    let m = mat(v, n, s);
    use triangular::BlockStructure::{Rectangular, TriangularLower};
    triangular::matmul(mat_mut(&mut c, s, s), TriangularLower, Accum::Replace, m.transpose(), Rectangular, m, Rectangular, 1.0, Par::Seq);
    for j in 0..s {
        for i in 0..j {
            c[i + j * s] = c[j + i * s];
        }
    }
    c
}
/// X' u for each of the q columns of u
fn tmul(x: &[f64], u: &[f64], n: usize, p: usize, q: usize) -> Vec<f64> {
    let mut c = vec![0.0; p * q];
    matmul(mat_mut(&mut c, p, q), Accum::Replace, mat(x, n, p).transpose(), mat(u, n, q), 1.0, Par::Seq);
    c
}

/// `_enet_gauss(X, y, λs, α, tol)`: the coefficients (columns × λs) of the regression of y on X, both
/// with means 0, along decreasing λs. Changes below √tol of a standard deviation of y count as
/// converged. Once the fit is almost perfect, later λs keep its coefficients.
pub fn b_enet_gauss(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_enet_gauss", a, 5, 5)?;
    let (x, y, lambdas) = (floats(it, &a[0])?, floats(it, &a[1])?, floats(it, &a[2])?);
    let (alpha, tol) = (to_f64(it, &a[3])?, to_f64(it, &a[4])?);
    let n = y.len();
    check(it, n > 0 && x.len() % n == 0)?;
    let p = x.len() / n;
    let mut gram = cross(x, n, p);
    let mut c = tmul(x, y, n, p, 1);
    gram.iter_mut().chain(&mut c).for_each(|v| *v /= n as f64);
    let null = y.iter().map(|v| v * v).sum::<f64>() / n as f64;
    let (mut b, mut g) = (vec![0.0; p], c.clone());
    let mut out = Vec::with_capacity(p * lambdas.len());
    let mut done = null == 0.0;
    for lam in lambdas {
        if !done {
            gram_cd(&mut b, &mut g, &gram, *lam, alpha, tol * null);
            // the mean squared residual: null - b'(c + g), as g = c - A b
            let rss = null - b.iter().zip(&c).zip(&g).map(|((b, c), g)| b * (c + g)).sum::<f64>();
            done = *lam > 0.0 && rss < 1e-3 * null;
        }
        out.extend_from_slice(&b);
    }
    Ok(Value::arr(Array { dims: vec![p, lambdas.len()], data: ArrData::F64(out) }))
}

/// Class probabilities of class `k` (one output: of the second class), then the weights and
/// working residuals of the quadratic approximation. e: n × q linear predictors.
#[inline(always)]
fn working_body(w: &mut [f64], r: &mut [f64], root: &mut [f64], e: &[f64], y: &[f64], q: usize, k: usize) {
    let n = y.len();
    if q == 1 {
        for (r, e) in r.iter_mut().zip(e) {
            *r = vlogistic(*e);
        }
    } else {
        for i in 0..n {
            let m = (0..q).fold(f64::NEG_INFINITY, |m, l| m.max(e[l * n + i]));
            let s: f64 = (0..q).map(|l| vexp(e[l * n + i] - m)).sum();
            r[i] = vexp(e[k * n + i] - m) / s;
        }
    }
    let class = if q == 1 { 2.0 } else { k as f64 + 1.0 };
    let share = 1.0 / n as f64;
    for (((w, r), root), y) in w.iter_mut().zip(r).zip(root).zip(y) {
        let v = (*r * (1.0 - *r)).max(1e-5);
        *r = (if *y == class { 1.0 } else { 0.0 } - *r) / v;
        *w = v * share;
        *root = w.sqrt();
    }
}
wide!(working = working_body(w: &mut [f64], r: &mut [f64], root: &mut [f64], e: &[f64], y: &[f64], q: usize, k: usize));

#[inline(always)]
fn times_body(out: &mut [f64], x: &[f64], y: &[f64]) {
    for ((o, x), y) in out.iter_mut().zip(x).zip(y) {
        *o = x * y;
    }
}
wide!(times = times_body(out: &mut [f64], x: &[f64], y: &[f64]));

/// Mean log loss of the linear predictors e (n × q) for the classes y
fn log_loss(e: &[f64], y: &[f64], q: usize) -> f64 {
    let n = y.len();
    let mut t = 0.0;
    for i in 0..n {
        t += if q == 1 {
            crate::specfun::log1pexp(if y[i] == 2.0 { -e[i] } else { e[i] })
        } else {
            let m = (0..q).fold(f64::NEG_INFINITY, |m, l| m.max(e[l * n + i]));
            let s: f64 = (0..q).map(|l| vexp(e[l * n + i] - m)).sum();
            crate::jmath::log(s) + m - e[(y[i] as usize - 1) * n + i]
        };
    }
    t / n as f64
}

/// `_enet_class(X, y, K, b0, B, λs, α, tol, enough)`: logistic (K = 2, one output) or multinomial
/// regression of the classes y (1.0 ... K) along decreasing λs from the intercepts b0 and
/// coefficients B (columns × outputs): (intercepts, outputs × λs; coefficients, columns × outputs
/// × λs, flat). Later λs keep the coefficients once the log loss is below `enough`.
///
/// The outputs in turn get glmnet's partial Newton steps: a weighted least squares problem solved
/// by coordinate descent on its cross-products. Only an active set of columns takes part: those
/// ever nonzero and those the strong rule (Tibshirani et al. 2012) lets in. A column left out that
/// violates the optimality conditions at the solution joins it, and the fit is repeated.
pub fn b_enet_class(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_enet_class", a, 9, 9)?;
    let (x, y, k) = (floats(it, &a[0])?, floats(it, &a[1])?, to_i64(it, &a[2])? as usize);
    let (mut b0, mut b, lambdas) = (floats(it, &a[3])?.to_vec(), floats(it, &a[4])?.to_vec(), floats(it, &a[5])?);
    let (alpha, tol, enough) = (to_f64(it, &a[6])?, to_f64(it, &a[7])?, to_f64(it, &a[8])?);
    let (n, q) = (y.len(), if k == 2 { 1 } else { k });
    check(it, n > 0 && k >= 2 && x.len() % n == 0 && b0.len() == q && b.len() == x.len() / n * q && y.iter().all(|y| *y >= 1.0 && *y <= k as f64))?;
    let p = x.len() / n;
    let col = |j: usize| &x[j * n..(j + 1) * n];
    let mut e = vec![0.0; n * q];
    matmul(mat_mut(&mut e, n, q), Accum::Replace, mat(x, n, p), mat(&b, p, q), 1.0, Par::Seq);
    for (e, b0) in e.chunks_exact_mut(n).zip(&b0) {
        e.iter_mut().for_each(|e| *e += b0);
    }
    let (mut w, mut r, mut root) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
    let mut u = vec![0.0; n * q]; // (class indicator - probability) / n
    let mut active: Vec<Vec<bool>> = (0..q).map(|o| (0..p).map(|j| b[o * p + j] != 0.0).collect()).collect();
    let mut grad: Option<(Vec<f64>, f64)> = None; // X'u and λ at the last solution
    let (mut b0s, mut bs) = (Vec::with_capacity(q * lambdas.len()), Vec::with_capacity(p * q * lambdas.len()));
    let (mut v, mut ends) = (Vec::new(), vec![0.0; 2 * n]);
    let mut done = false;
    // With one output these are Newton steps, which square the error: after a step d, what is left
    // is of the order of d², so it is d⁴ that has to be below tol (100 for the constant).
    let near = if q == 1 { (0.1 * tol.sqrt()).max(tol) } else { tol };
    let mut fresh = false; // w, r and root belong to e (one output)
    for lam in lambdas {
        if !done {
            if let Some((g, last)) = &grad {
                for (o, active) in active.iter_mut().enumerate() {
                    for (j, on) in active.iter_mut().enumerate() {
                        *on |= g[o * p + j].abs() >= alpha * (2.0 * lam - last);
                    }
                }
            }
            loop {
                for _ in 0..1000 {
                    let mut most: f64 = 0.0;
                    for o in 0..q {
                        let set: Vec<usize> = (0..p).filter(|j| active[o][*j]).collect();
                        let s = set.len();
                        if !fresh {
                            working(&mut w, &mut r, &mut root, &e, y, q, o);
                        }
                        fresh = false;
                        let sw: f64 = w.iter().sum();
                        let rbar = w.iter().zip(&r).map(|(w, r)| w * r).sum::<f64>() / sw;
                        v.resize(n * s, 0.0);
                        for (v, j) in v.chunks_exact_mut(n).zip(&set) {
                            times(v, col(*j), &root);
                        }
                        // Σ w x and Σ w x r of each column x
                        ends[..n].copy_from_slice(&root);
                        times(&mut ends[n..], &root, &r);
                        let mut sx = tmul(&v, &ends, n, s, 2);
                        let mut g = sx.split_off(s);
                        g.iter_mut().zip(&sx).for_each(|(g, s)| *g -= s * rbar);
                        let mut gram = cross(&v[..n * s], n, s);
                        for c in 0..s {
                            axpy(&mut gram[c * s..(c + 1) * s], -sx[c] / sw, &sx);
                        }
                        let old: Vec<f64> = set.iter().map(|j| b[o * p + j]).collect();
                        let mut new = old.clone();
                        gram_cd(&mut new, &mut g, &gram, *lam, alpha, 0.1 * tol);
                        let e = &mut e[o * n..(o + 1) * n];
                        let mut d = rbar;
                        for (c, j) in set.iter().enumerate() {
                            let change = new[c] - old[c];
                            if change != 0.0 {
                                b[o * p + j] = new[c];
                                d -= change * sx[c] / sw;
                                most = most.max(change * change);
                                axpy(e, change, col(*j));
                            }
                        }
                        b0[o] += d;
                        most = most.max(d * d);
                        e.iter_mut().for_each(|e| *e += d);
                    }
                    if most < near {
                        break;
                    }
                }
                for (o, u) in u.chunks_exact_mut(n).enumerate() {
                    working(&mut w, &mut r, &mut root, &e, y, q, o);
                    for ((u, w), r) in u.iter_mut().zip(&w).zip(&r) {
                        *u = w * r;
                    }
                }
                fresh = q == 1;
                let g = tmul(x, &u, n, p, q);
                let mut missed = false;
                for (o, active) in active.iter_mut().enumerate() {
                    for (j, on) in active.iter_mut().enumerate() {
                        if !*on && g[o * p + j].abs() > lam * alpha {
                            *on = true;
                            missed = true;
                        }
                    }
                }
                if !missed {
                    grad = Some((g, *lam));
                    break;
                }
            }
            // (log loss is at least the mean of 1 - p, the sum of u over the classes seen: a cheap no)
            let least: f64 = if q == 1 { u.iter().map(|u| u.abs()).sum() } else { u.iter().map(|u| u.max(0.0)).sum() };
            done = *lam > 0.0 && least < enough && log_loss(&e, y, q) < enough;
        }
        b0s.extend_from_slice(&b0);
        bs.extend_from_slice(&b);
    }
    Ok(Value::tuple(vec![Value::arr(Array { dims: vec![q, lambdas.len()], data: ArrData::F64(b0s) }), vf(bs)]))
}

#[cfg(test)]
mod tests {
    #[test]
    fn exp_is_accurate() {
        let mut x = -700.0;
        while x < 700.0 {
            let (a, b) = (super::vexp(x), f64::exp(x));
            assert!((a - b).abs() <= 4.0 * f64::EPSILON * b, "{x}: {a} {b}");
            x += 0.0317;
        }
        assert!(super::vexp(f64::NAN).is_nan());
    }
}
