//! Decision trees, random forests and gradient boosting for the machine learning library
//! (`stdlib/ml.tuar`).
//!
//! Split search is on histograms, as in LightGBM and XGBoost's `hist` method: each column is cut
//! once into at most `bins` intervals, and a node's best split comes from the sums of the targets
//! in each interval. A column with no more distinct values than `bins` is split exactly.
//!
//! With targets g and weights h, a set of rows scores (Σg)² / (Σh + λ), and a split gains
//! score(left) + score(right) - score(parent):
//!  - regression trees, g = w y, h = w: the decrease of the weighted residual sum of squares;
//!  - classification trees, one g per class (its indicator times w), scores added over classes: the
//!    decrease of the Gini impurity (for two classes one is enough, with half the gain);
//!  - boosting, g = the negative gradient and h = the Hessian of the loss: twice XGBoost's gain.
//!
//! Counts score Σg log(Σg / Σh) instead, with h the exposure: half the decrease of the Poisson
//! deviance. A leaf's value is Σg / (Σh + λ): mean, class shares, Newton step, rate.
//!
//! Missing values (NaN) have a bin of their own, and each split sends them to the side where they
//! gain most (as XGBoost), or with the larger child if the node had none.
use crate::builtins::nargs;
use crate::interp::{Ctrl, Interp, R};
use crate::mlkern::{Kw, floats, ints, spec, vf, vi, vexp, vlogistic, wide};
use crate::par::{self, Rng};
use crate::value::*;

// ----------------------------------------------------------------------------------- binning

/// A bin number (from 0) stored in one or two bytes.
pub trait Code: Copy + Send + Sync + 'static {
    fn at(self) -> usize;
    fn of(i: usize) -> Self;
    fn fill(hist: &mut [Cell], codes: &[Self], rows: &[u32], gh: &[Cell]);
    fn fill_rows(hist: &mut [Cell], width: usize, codes: &[Self], p: usize, from: usize, to: usize, rows: &[u32], gh: &[Cell]);
}
/// Sums over the rows of a node in one bin: target, weight, number of rows, unused.
pub type Cell = [f64; 4];

#[inline(always)]
fn add(a: &mut Cell, b: &Cell) {
    for l in 0..4 {
        a[l] += b[l];
    }
}
#[inline(always)]
fn fill_body<C: Code>(hist: &mut [Cell], codes: &[C], rows: &[u32], gh: &[Cell]) {
    for (r, v) in rows.iter().zip(gh) {
        add(&mut hist[codes[*r as usize].at()], v);
    }
}
/// The histograms of columns `from..to`, `width` cells each, from codes stored by row.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn fill_rows_body<C: Code>(hist: &mut [Cell], width: usize, codes: &[C], p: usize, from: usize, to: usize, rows: &[u32], gh: &[Cell]) {
    for (r, v) in rows.iter().zip(gh) {
        let row = &codes[*r as usize * p + from..*r as usize * p + to];
        for (h, c) in hist.chunks_exact_mut(width).zip(row) {
            add(&mut h[c.at()], v);
        }
    }
}
wide!(fill8 = fill_body(hist: &mut [Cell], codes: &[u8], rows: &[u32], gh: &[Cell]));
wide!(fill16 = fill_body(hist: &mut [Cell], codes: &[u16], rows: &[u32], gh: &[Cell]));
wide!(rows8 = fill_rows_body(hist: &mut [Cell], width: usize, codes: &[u8], p: usize, from: usize, to: usize, rows: &[u32], gh: &[Cell]));
wide!(rows16 = fill_rows_body(hist: &mut [Cell], width: usize, codes: &[u16], p: usize, from: usize, to: usize, rows: &[u32], gh: &[Cell]));
macro_rules! code {
    ($t:ty, $fill:ident, $rows:ident) => {
        impl Code for $t {
            #[inline(always)]
            fn at(self) -> usize {
                self as usize
            }
            fn of(i: usize) -> $t {
                i as $t
            }
            fn fill(hist: &mut [Cell], codes: &[$t], rows: &[u32], gh: &[Cell]) {
                $fill(hist, codes, rows, gh)
            }
            fn fill_rows(hist: &mut [Cell], width: usize, codes: &[$t], p: usize, from: usize, to: usize, rows: &[u32], gh: &[Cell]) {
                $rows(hist, width, codes, p, from, to, rows, gh)
            }
        }
    };
}
code!(u8, fill8, rows8);
code!(u16, fill16, rows16);

#[inline(always)]
fn less_body(a: &mut [Cell], b: &[Cell]) {
    for (a, b) in a.iter_mut().zip(b) {
        for l in 0..4 {
            a[l] -= b[l];
        }
    }
}
wide!(less = less_body(a: &mut [Cell], b: &[Cell]));

/// Bin edges of a column, and its number of bins besides that of missing values: the midpoints
/// between neighbouring distinct values, or, with more than `bins` of them, those nearest to
/// `bins` equally filled intervals. x is in bin c (from 0) when `cuts[c - 1] < x <= cuts[c]`.
fn column_cuts(mut v: Vec<f64>, bins: usize) -> Vec<f64> {
    v.retain(|x| !x.is_nan());
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    let distinct = v.windows(2).filter(|w| w[1] > w[0]).count() + 1;
    let exact = distinct <= bins;
    let mut out = Vec::with_capacity(distinct.min(bins));
    let mut filled = 0; // rows left of the last cut
    for i in 1..n {
        if v[i] > v[i - 1] && out.len() + 1 < bins {
            // equal shares of the rows that are left among the bins that are left
            if exact || (i - filled) * (bins - out.len()) >= n - filled {
                let a = v[i - 1];
                let m = a + (v[i] - a) / 2.0;
                out.push(if m < v[i] { m } else { a });
                filled = i;
            }
        }
    }
    out
}

pub struct Bins<C> {
    pub n: usize,
    pub p: usize,
    /// the codes by column and by row
    cols: Vec<C>,
    rows: Vec<C>,
    /// bins per column, that of missing values (the last, if there are any) included
    nb: Vec<usize>,
    /// the code of a missing value (usize::MAX: the column has none)
    pub miss: Vec<usize>,
    pub cuts: Vec<Vec<f64>>,
}
impl<C: Code> Bins<C> {
    /// The number of bins of values of column j
    pub fn values(&self, j: usize) -> usize {
        self.cuts[j].len() + 1
    }
    pub fn new(x: &[f64], n: usize, cuts: Vec<Vec<f64>>, missing: &[bool]) -> Bins<C> {
        let p = cuts.len();
        let mut cols = vec![C::of(0); n * p];
        par::chunks(&mut cols, n, |j, c| {
            let e = &cuts[j];
            for (c, x) in c.iter_mut().zip(&x[j * n..(j + 1) * n]) {
                *c = C::of(if x.is_nan() { e.len() + 1 } else { e.partition_point(|e| e < x) });
            }
        });
        let mut rows = vec![C::of(0); n * p];
        par::chunks(&mut rows, 1024 * p, |k, r| {
            for (i, r) in r.chunks_exact_mut(p).enumerate() {
                for (j, r) in r.iter_mut().enumerate() {
                    *r = cols[j * n + k * 1024 + i];
                }
            }
        });
        let nb = cuts.iter().zip(missing).map(|(c, m)| c.len() + 1 + *m as usize).collect();
        let miss = cuts.iter().zip(missing).map(|(c, m)| if *m { c.len() + 1 } else { usize::MAX }).collect();
        Bins { n, p, cols, rows, nb, miss, cuts }
    }
    pub fn col(&self, j: usize) -> &[C] {
        &self.cols[j * self.n..(j + 1) * self.n]
    }
}
/// Bin the columns of x and run `$body` with `$b`, a `&Bins<u8>` or, for more than 256 bins, `&Bins<u16>`.
/// The cuts of each column, whether it has missing values, and whether all bins fit in a `u8`
pub fn cuts(x: &[f64], n: usize, bins: usize) -> (Vec<Vec<f64>>, Vec<bool>, bool) {
    let missing: Vec<bool> = x.chunks_exact(n).map(|c| c.iter().any(|x| x.is_nan())).collect();
    let cuts = par::map(missing.len(), |j| column_cuts(x[j * n..(j + 1) * n].to_vec(), bins.clamp(2, 65000)));
    let small = cuts.iter().zip(&missing).all(|(c, m)| c.len() + 1 + *m as usize <= 256);
    (cuts, missing, small)
}
macro_rules! binned {
    ($b:ident = $x:expr, $n:expr, $bins:expr => $body:expr) => {{
        let (x, n): (&[f64], usize) = ($x, $n);
        let (cuts, missing, small) = $crate::mltrees::cuts(x, n, $bins);
        if small {
            let $b = &$crate::mltrees::Bins::<u8>::new(x, n, cuts, &missing);
            $body
        } else {
            let $b = &$crate::mltrees::Bins::<u16>::new(x, n, cuts, &missing);
            $body
        }
    }};
}

pub(crate) use binned;

// ----------------------------------------------------------------------------------- growing

#[derive(Default)]
struct Tree {
    /// column from 1 (0: a leaf)
    feat: Vec<u32>,
    /// the last bin going left
    cut: Vec<u32>,
    /// the left child (from 0); the right one is next
    left: Vec<u32>,
    /// missing values go left
    miss: Vec<bool>,
    /// k values per node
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
#[derive(Clone)]
struct Rules {
    lambda: f64,
    mingain: f64,
    maxdepth: usize,
    minleaf: usize,
    minweight: f64,
    mtry: usize,
    /// counts: leaf rates are drawn towards this one by `lambda` events (0 < `lambda`: Poisson)
    poisson: bool,
    rate: f64,
}
/// What a tree predicts: one target g with weight h, or classes (from 0) with weight h.
#[derive(Clone, Copy)]
enum Target<'a> {
    One(&'a [f64]),
    Classes(&'a [u32], usize),
}
#[derive(Clone, Copy)]
struct Split {
    gain: f64,
    col: usize,
    lo: usize,
    hi: usize,
    miss: bool,
}

#[inline(always)]
fn score<const P: bool>(g: f64, h: f64, lambda: f64) -> f64 {
    if P { if g > 0.0 { g * crate::jmath::log(g / h) } else { 0.0 } } else { g * g / (h + lambda) }
}

/// The best split of a node on one column, if better than `best`, given the sums of its filled
/// bins in order, those of its missing values and the node's; `last` is the last bin of values.
/// False: the column does not vary within the node.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scan<const P: bool>(cells: impl Iterator<Item = (usize, Cell)> + Clone, miss: &Cell, last: usize, col: usize, t: &Cell, parent: f64, r: &Rules, best: &mut Split) -> bool {
    let some = miss[2] > 0.0;
    let mut filled = 0;
    // missing values on the right, then on the left
    for pass in 0..1 + some as usize {
        let mut a = if pass == 1 { *miss } else { [0.0; 4] };
        let mut pending = false; // the best split so far ends at the last filled bin
        filled = 0;
        for (b, cell) in cells.clone() {
            filled += 1;
            if pending {
                best.hi = b - 1;
                pending = false;
            }
            add(&mut a, &cell);
            let right = t[2] - a[2];
            if right <= 0.0 {
                break;
            }
            let rh = t[1] - a[1];
            let least = r.minleaf as f64;
            if a[2] >= least && right >= least && a[1] >= r.minweight && rh >= r.minweight && (P || (a[1] + r.lambda > 0.0 && rh + r.lambda > 0.0)) {
                let v = score::<P>(a[0], a[1], r.lambda) + score::<P>(t[0] - a[0], rh, r.lambda) - parent;
                if v > best.gain {
                    *best = Split { gain: v, col, lo: b, hi: b, miss: pass == 1 };
                    pending = true;
                }
            }
        }
        if pending {
            // values on one side, missing ones on the other
            (best.lo, best.hi) = (last, last);
        }
    }
    filled + some as usize > 1
}

/// As `scan`, for k classes: `hist` has k sums, the weight and the count per bin.
#[allow(clippy::too_many_arguments)]
fn scan_classes(hist: &[f64], k: usize, miss: usize, col: usize, total: &[f64], t: &Cell, parent: f64, r: &Rules, acc: &mut [f64], best: &mut Split) -> bool {
    let w = k + 2;
    let values = if miss == usize::MAX { hist.len() / w } else { miss };
    let absent = &hist[values * w..];
    let some = !absent.is_empty() && absent[k + 1] > 0.0;
    let mut filled = 0;
    for pass in 0..1 + some as usize {
        if pass == 1 {
            acc.copy_from_slice(&absent[..w]);
        } else {
            acc.fill(0.0);
        }
        let mut pending = false;
        filled = 0;
        for (b, cell) in hist[..values * w].chunks_exact(w).enumerate() {
            if cell[k + 1] == 0.0 {
                continue;
            }
            filled += 1;
            if pending {
                best.hi = b - 1;
                pending = false;
            }
            let (mut sl, mut sr) = (0.0, 0.0);
            acc.iter_mut().zip(cell).for_each(|(a, x)| *a += x);
            for (a, t) in acc[..k].iter().zip(total) {
                sl += a * a;
                sr += (t - a) * (t - a);
            }
            let (h, c) = (acc[k], acc[k + 1]);
            let right = t[2] - c;
            if right <= 0.0 {
                break;
            }
            let rh = t[1] - h;
            if c >= r.minleaf as f64 && right >= r.minleaf as f64 && h > 0.0 && rh > 0.0 {
                let v = sl / h + sr / rh - parent;
                if v > best.gain {
                    *best = Split { gain: v, col, lo: b, hi: b, miss: pass == 1 };
                    pending = true;
                }
            }
        }
        if pending {
            (best.lo, best.hi) = (values - 1, values - 1);
        }
    }
    filled + some as usize > 1
}

/// Rows up to which one column of a node is sorted rather than put in a histogram
const FEW: usize = 24;

/// Grow one tree on `rows`, each counted `times` its number of times in a bootstrap sample. Nodes
/// are numbered breadth first. With one target and every column tried, the histograms of the
/// larger child of a split are its parent's less its sibling's, so that only the smaller child's
/// rows are read.
fn grow<C: Code, const P: bool>(d: &Bins<C>, mut rows: Vec<u32>, target: Target, h: &[f64], times: Option<&[f64]>, r: &Rules, rng: &mut Rng) -> Grown {
    let p = d.p;
    let k = if let Target::Classes(_, k) = target { k } else { 1 };
    let classes = k > 1;
    let width = d.nb.iter().copied().max().unwrap_or(1);
    let mut t = Tree::default();
    let mut depth = vec![0usize];
    let mut stored: Vec<Option<Vec<Cell>>> = vec![None]; // histograms of nodes still to be split
    let mut spare: Vec<Vec<Cell>> = Vec::new();
    let mut hist = vec![[0.0; 4]; width];
    let mut many = vec![0.0; if classes { width * (k + 2) } else { 0 }];
    let mut few: Vec<(usize, Cell)> = Vec::with_capacity(FEW);
    let mut gh = vec![[0.0; 4]; rows.len()];
    let mut buf = vec![0u32; rows.len()];
    let (mut total, mut acc) = (vec![0.0; k], vec![0.0; k + 2]);
    let mut perm: Vec<usize> = (0..p).collect();
    t.range.push((0, rows.len()));
    let subtract = !classes && r.mtry >= p;
    let gather = |rows: &[u32], gh: &mut [Cell]| match (target, times) {
        (Target::One(g), None) => rows.iter().zip(gh).for_each(|(i, v)| *v = [g[*i as usize], h[*i as usize], 1.0, 0.0]),
        (Target::One(g), Some(m)) => rows.iter().zip(gh).for_each(|(i, v)| {
            let (i, m) = (*i as usize, m[*i as usize]);
            *v = [g[i] * m, h[i] * m, m, 0.0]
        }),
        (Target::Classes(c, _), m) => rows.iter().zip(gh).for_each(|(i, v)| {
            let i = *i as usize;
            let m = m.map_or(1.0, |m| m[i]);
            *v = [c[i] as f64, h[i] * m, m, 0.0]
        }),
    };
    // every column's histogram for a node's rows
    let fill_all = |m: &mut [Cell], rows: &[u32], gh: &[Cell]| {
        m.fill([0.0; 4]);
        if rows.len() * p >= 1 << 17 && par::limit() > 1 {
            let some = p.div_ceil(2 * par::limit()).max(4);
            par::chunks(m, some * width, |c, m| C::fill_rows(m, width, &d.rows, p, c * some, ((c + 1) * some).min(p), rows, gh));
        } else {
            C::fill_rows(m, width, &d.rows, p, 0, p, rows, gh);
        }
    };
    let mut node = 0;
    while node < t.range.len() {
        let (a, b) = t.range[node];
        gather(&rows[a..b], &mut gh[a..b]);
        let mut s: Cell = [0.0; 4];
        let (value, parent);
        if classes {
            total.fill(0.0);
            for v in &gh[a..b] {
                total[v[0] as usize] += v[1];
                add(&mut s, &[0.0, v[1], v[2], 0.0]);
            }
            t.val.extend(total.iter().map(|x| if s[1] > 0.0 { x / s[1] } else { 0.0 }));
            parent = if s[1] > 0.0 { total.iter().map(|s| s * s).sum::<f64>() / s[1] } else { 0.0 };
        } else {
            gh[a..b].iter().for_each(|v| add(&mut s, v));
            value = if P {
                if r.rate > 0.0 { (s[0] + r.lambda) / (s[1] + r.lambda / r.rate) } else { 0.0 }
            } else if s[1] + r.lambda > 0.0 {
                s[0] / (s[1] + r.lambda)
            } else {
                0.0
            };
            t.val.push(value);
            parent = if s[1] + r.lambda > 0.0 { score::<P>(s[0], s[1], r.lambda) } else { 0.0 };
        }
        t.count.push(s[2] as i64);
        let pure = classes && total.contains(&s[1]);
        let mut best = Split { gain: r.mingain, col: usize::MAX, lo: 0, hi: 0, miss: false };
        let mut mine = stored[node].take();
        if !pure && depth[node] < r.maxdepth && s[2] >= 2.0 * r.minleaf as f64 {
            if subtract && mine.is_none() && b - a > width {
                let mut m = spare.pop().unwrap_or_else(|| vec![[0.0; 4]; width * p]);
                fill_all(&mut m, &rows[a..b], &gh[a..b]);
                mine = Some(m);
            }
            let (mut tried, mut q) = (0, p);
            while q > 0 && tried < r.mtry {
                let mut j = perm[q - 1];
                if r.mtry < p {
                    let s = rng.below(q);
                    j = perm[s];
                    perm[s] = perm[q - 1];
                    perm[q - 1] = j;
                }
                q -= 1;
                let (bins, miss) = (d.nb[j], d.miss[j]);
                if bins < 2 {
                    continue;
                }
                // bins of values, not of missing ones
                let values = if miss == usize::MAX { bins } else { miss };
                let dense = |h: &[Cell], best: &mut Split| {
                    let absent = if values < bins { h[values] } else { [0.0; 4] };
                    scan::<P>(h[..values].iter().copied().enumerate().filter(|c| c.1[2] > 0.0), &absent, values - 1, j, &s, parent, r, best)
                };
                let varies = if let Some(m) = &mine {
                    dense(&m[j * width..j * width + bins], &mut best)
                } else if classes {
                    let many = &mut many[..bins * (k + 2)];
                    many.fill(0.0);
                    let codes = d.col(j);
                    for (i, v) in rows[a..b].iter().zip(&gh[a..b]) {
                        let c = codes[*i as usize].at() * (k + 2);
                        let cell = &mut many[c..c + k + 2];
                        cell[v[0] as usize] += v[1];
                        cell[k] += v[1];
                        cell[k + 1] += v[2];
                    }
                    scan_classes(many, k, miss, j, &total, &s, parent, r, &mut acc, &mut best)
                } else if b - a <= FEW && bins > FEW {
                    few.clear();
                    let mut absent = [0.0; 4];
                    let codes = d.col(j);
                    for (i, v) in rows[a..b].iter().zip(&gh[a..b]) {
                        let c = codes[*i as usize].at();
                        if c == miss {
                            add(&mut absent, v);
                            continue;
                        }
                        let at = few.iter().rposition(|f| f.0 <= c).map_or(0, |i| i + 1);
                        if at > 0 && few[at - 1].0 == c {
                            add(&mut few[at - 1].1, v);
                        } else {
                            few.insert(at, (c, *v));
                        }
                    }
                    scan::<P>(few.iter().copied(), &absent, values - 1, j, &s, parent, r, &mut best)
                } else {
                    let hist = &mut hist[..bins];
                    hist.fill([0.0; 4]);
                    C::fill(hist, d.col(j), &rows[a..b], &gh[a..b]);
                    dense(hist, &mut best)
                };
                tried += varies as usize;
            }
        }
        if best.col == usize::MAX {
            t.feat.push(0);
            t.cut.push(0);
            t.left.push(0);
            t.miss.push(false);
            t.gain.push(0.0);
            spare.extend(mine);
        } else {
            // the middle of the gap between the two sides' nearest filled bins
            let cut = (best.lo + best.hi) / 2;
            let codes = d.col(best.col);
            let absent = d.miss[best.col];
            let (mut l, mut m, mut lost) = (a, 0, false);
            for i in a..b {
                let row = rows[i];
                let c = codes[row as usize].at();
                lost |= c == absent;
                let left = if c == absent { best.miss } else { c <= cut };
                rows[l] = row;
                buf[m] = row;
                l += left as usize;
                m += !left as usize;
            }
            rows[l..b].copy_from_slice(&buf[..m]);
            let next = t.range.len();
            t.feat.push(best.col as u32 + 1);
            t.cut.push(cut as u32);
            t.left.push(next as u32);
            t.miss.push(if lost { best.miss } else { l - a >= b - l });
            t.gain.push(best.gain);
            t.range.extend([(a, l), (l, b)]);
            depth.extend([depth[node] + 1; 2]);
            stored.extend([None, None]);
            if let Some(mut m) = mine {
                let (small, large, which) = if l - a <= b - l { ((a, l), (l, b), next + 1) } else { ((l, b), (a, l), next) };
                let splits = |v: (usize, usize)| v.1 - v.0 >= 2 * r.minleaf && v.1 - v.0 > width;
                if depth[next] < r.maxdepth && splits(large) {
                    let mut s = spare.pop().unwrap_or_else(|| vec![[0.0; 4]; width * p]);
                    gather(&rows[small.0..small.1], &mut gh[small.0..small.1]);
                    fill_all(&mut s, &rows[small.0..small.1], &gh[small.0..small.1]);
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

impl Tree {
    /// The leaf that row i of the binned data falls in.
    #[inline(always)]
    fn leaf<C: Code>(&self, d: &Bins<C>, i: usize) -> usize {
        let row = &d.rows[i * d.p..(i + 1) * d.p];
        let mut q = 0;
        while self.feat[q] > 0 {
            let j = self.feat[q] as usize - 1;
            let c = row[j].at();
            let left = if c == d.miss[j] { self.miss[q] } else { c <= self.cut[q] as usize };
            q = self.left[q] as usize + !left as usize;
        }
        q
    }
}

/// A group of trees end to end, with thresholds in the data's units, as the fields of `_Trees` in
/// mltrees.tuar after K.
fn join<C: Code>(trees: Vec<Tree>, outs: Vec<i64>, d: &Bins<C>) -> Value {
    let n: usize = trees.iter().map(|t| t.feat.len()).sum();
    let ints = || Vec::<i64>::with_capacity(n);
    let (mut roots, mut feat, mut left, mut right, mut miss, mut count) = (ints(), ints(), ints(), ints(), ints(), ints());
    let (mut thr, mut val, mut gain) = (Vec::with_capacity(n), Vec::new(), Vec::with_capacity(n));
    for t in trees {
        roots.push(feat.len() as i64);
        for q in 0..t.feat.len() {
            let f = t.feat[q] as usize;
            feat.push(f as i64);
            // (past the last cut: every value goes left, missing ones right)
            thr.push(if f == 0 { 0.0 } else { d.cuts[f - 1].get(t.cut[q] as usize).copied().unwrap_or(f64::INFINITY) });
            left.push(if f == 0 { 0 } else { t.left[q] as i64 + 1 });
            right.push(if f == 0 { 0 } else { t.left[q] as i64 + 2 });
            miss.push(t.miss[q] as i64);
        }
        val.extend(t.val);
        gain.extend(t.gain);
        count.extend(t.count);
    }
    Value::tuple(vec![vi(roots), vi(outs), vi(feat), vf(thr), vi(left), vi(right), vi(miss), vf(val), vf(gain), vi(count)])
}

// ---------------------------------------------------------------------------------- forests

/// `_ml_trees((; X, y, w, e, K, bins, trees, bootstrap, mtry, min_leaf, max_depth, min_gain, shrink,
/// seed))`: a tree or a forest. K: 0 a number, -1 a count with exposures e, otherwise the number of
/// classes. `min_gain` is relative to the impurity of all the rows. Returns the trees and, for a
/// bootstrap forest, the sums of the out-of-bag predictions and their numbers:
/// (fields of `_Trees`, F, seen).
pub fn b_ml_trees(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_ml_trees", a, 1, 1)?;
    let s = spec(it, &a[0])?;
    let (x, y, w, e) = (s.floats("X")?, s.floats("y")?, s.floats("w")?, s.floats("e")?);
    let (n, k) = (y.len(), s.int("K")?);
    let (poisson, classes) = (k < 0, k.max(0) as usize);
    s.check(n > 0 && n < u32::MAX as usize && !x.is_empty() && x.len() % n == 0 && (w.is_empty() || w.len() == n) && (e.is_empty() || e.len() == n))?;
    s.check(classes == 0 || y.iter().all(|y| *y >= 1.0 && *y <= classes as f64))?;
    let p = x.len() / n;
    let w: Vec<f64> = if w.is_empty() { vec![1.0; n] } else { w.to_vec() };
    let sw: f64 = w.iter().sum();
    let (trees, bootstrap, bins, seed) = (s.int("trees")?.max(1) as usize, s.int("bootstrap")? != 0, s.int("bins")?.max(2) as usize, s.int("seed")?);
    let mut rules = Rules {
        lambda: 0.0,
        mingain: 0.0,
        maxdepth: s.int("max_depth")?.max(0) as usize,
        minleaf: s.int("min_leaf")?.max(1) as usize,
        minweight: 0.0,
        mtry: (s.int("mtry")?.max(1) as usize).min(p),
        poisson,
        rate: 0.0,
    };
    // the target of each row, and what is added to the trees' values
    let mut h = w.clone();
    let mut class: Vec<u32> = Vec::new();
    let mut g: Vec<f64> = Vec::new();
    let mut root;
    if classes > 2 {
        class = y.iter().map(|y| *y as u32 - 1).collect();
        let mut t = vec![0.0; classes];
        class.iter().zip(&w).for_each(|(c, w)| t[*c as usize] += w);
        root = sw - t.iter().map(|t| t * t).sum::<f64>() / sw;
    } else if classes == 2 {
        g = y.iter().zip(&w).map(|(y, w)| if *y == 2.0 { *w } else { 0.0 }).collect();
        let t: f64 = g.iter().sum();
        root = t - t * t / sw;
    } else if poisson {
        if !e.is_empty() {
            h.iter_mut().zip(e).for_each(|(h, e)| *h *= e);
        }
        g = y.iter().zip(&w).map(|(y, w)| y * w).collect();
        let (t, sh) = (g.iter().sum::<f64>(), h.iter().sum::<f64>());
        rules.rate = t / sh;
        rules.lambda = s.num("shrink")?;
        root = (0..n).map(|i| if y[i] > 0.0 { g[i] * crate::jmath::log(g[i] / (h[i] * rules.rate)) } else { 0.0 }).sum::<f64>() - (t - rules.rate * sh);
    } else {
        let m = y.iter().zip(&w).map(|(y, w)| y * w).sum::<f64>() / sw;
        g = y.iter().zip(&w).map(|(y, w)| (y - m) * w).collect();
        root = y.iter().zip(&w).map(|(y, w)| w * (y - m) * (y - m)).sum();
    }
    root = root.max(0.0);
    rules.mingain = (s.num("min_gain")? * root).max(1e-12 * root).max(f64::MIN_POSITIVE);
    let kv = classes.max(1);
    let target = if classes > 2 { Target::Classes(&class, classes) } else { Target::One(&g) };
    let out = binned!(d = x, n, bins => {
        let grown = par::map(trees, |i| {
            let mut rng = Rng::new(seed, i as u64 + 1);
            let mut times = Vec::new();
            let mut rows: Vec<u32> = (0..n as u32).collect();
            if bootstrap {
                times = vec![0.0; n];
                (0..n).for_each(|_| times[rng.below(n)] += 1.0);
                rows.retain(|r| times[*r as usize] > 0.0);
            }
            let m = bootstrap.then_some(&times[..]);
            let mut t = if poisson { grow::<_, true>(d, rows, target, &h, m, &rules, &mut rng) } else { grow::<_, false>(d, rows, target, &h, m, &rules, &mut rng) }.tree;
            if classes == 2 {
                t.val = t.val.iter().flat_map(|p| [1.0 - p, *p]).collect();
            }
            let mut out = vec![0u64; if bootstrap { n.div_ceil(64) } else { 0 }];
            times.iter().enumerate().filter(|t| *t.1 == 0.0).for_each(|(i, _)| out[i / 64] |= 1 << (i % 64));
            (t, out)
        });
        let (mut f, mut seen) = (Vec::new(), Vec::new());
        if bootstrap {
            const ROWS: usize = 256;
            let parts = par::map(n.div_ceil(ROWS), |c| {
                let (from, to) = (c * ROWS, ((c + 1) * ROWS).min(n));
                let mut f = vec![0.0; (to - from) * (kv + 1)];
                for (t, out) in &grown {
                    for i in from..to {
                        if out[i / 64] >> (i % 64) & 1 == 1 {
                            let v = &t.val[t.leaf(d, i) * kv..];
                            let f = &mut f[(i - from) * (kv + 1)..(i - from + 1) * (kv + 1)];
                            (0..kv).for_each(|c| f[c] += v[c]);
                            f[kv] += 1.0;
                        }
                    }
                }
                f
            });
            f = vec![0.0; n * kv];
            seen = vec![0.0; n];
            for (i, v) in parts.iter().flat_map(|p| p.chunks_exact(kv + 1)).enumerate() {
                (0..kv).for_each(|c| f[c * n + i] = v[c]);
                seen[i] = v[kv];
            }
        }
        Value::tuple(vec![join(grown.into_iter().map(|g| g.0).collect(), vec![1; trees], d), vf(f), vf(seen)])
    });
    Ok(out)
}

// --------------------------------------------------------------------------------- boosting

/// The loss boosting lowers: its gradient and Hessian at the scores F.
#[derive(Clone, Copy, PartialEq)]
enum Loss {
    Squared,
    Logistic,
    Softmax(usize),
    Poisson,
    Quantile(f64),
    Cox,
}

pub struct Cases<'a> {
    pub y: &'a [f64],
    pub w: &'a [f64],
    pub event: &'a [f64],
    /// the rows used, by time for `Cox`
    pub rows: Vec<u32>,
}

#[inline(always)]
fn poisson_deviance(y: f64, f: f64) -> f64 {
    2.0 * (if y > 0.0 { y * (crate::jmath::log(y) - f) } else { 0.0 } - y + vexp(f))
}

/// Mean loss of the rows of `c` at the scores `f` (n × outputs), as reported: the root mean squared
/// error for `Squared`, the mean Poisson deviance, the log loss, the pinball loss, and minus
/// the log partial likelihood per event.
fn mean_loss(loss: Loss, c: &Cases, f: &[f64]) -> f64 {
    let n = c.y.len();
    let mut sw = 0.0;
    let mut s = 0.0;
    if loss == Loss::Cox {
        return cox(c, f, None);
    }
    for i in &c.rows {
        let i = *i as usize;
        let (y, w, f0) = (c.y[i], c.w[i], f[i]);
        sw += w;
        s += w * match loss {
            Loss::Squared => (y - f0) * (y - f0),
            Loss::Logistic => crate::specfun::log1pexp(if y == 2.0 { -f0 } else { f0 }),
            Loss::Poisson => poisson_deviance(y, f0),
            Loss::Quantile(t) => (y - f0) * (t - (y < f0) as u8 as f64),
            Loss::Softmax(k) => {
                let m = (0..k).fold(f64::NEG_INFINITY, |m, l| m.max(f[l * n + i]));
                let e: f64 = (0..k).map(|l| vexp(f[l * n + i] - m)).sum();
                crate::jmath::log(e) + m - f[(y as usize - 1) * n + i]
            }
            Loss::Cox => 0.0,
        };
    }
    if sw == 0.0 {
        return f64::NAN;
    }
    if loss == Loss::Squared { (s / sw).sqrt() } else { s / sw }
}

/// Minus the log partial likelihood (Breslow's for ties) per event at the scores f and, if asked
/// for, its negative gradient and diagonal Hessian. The rows of `c` are in order of time.
pub fn cox(c: &Cases, f: &[f64], gh: Option<(&mut [f64], &mut [f64])>) -> f64 {
    let top = c.rows.iter().fold(f64::NEG_INFINITY, |m, i| m.max(f[*i as usize]));
    let r = |i: usize| c.w[i] * vexp(f[i] - top);
    // the sum over those at risk, from the last time back
    let mut at_risk = vec![0.0; c.rows.len()];
    let mut s = 0.0;
    for (k, i) in c.rows.iter().enumerate().rev() {
        s += r(*i as usize);
        at_risk[k] = s;
    }
    let (mut loss, mut events) = (0.0, 0.0);
    let (mut a1, mut a2) = (0.0, 0.0);
    let mut out = gh;
    let mut k = 0;
    while k < c.rows.len() {
        let t = c.y[c.rows[k] as usize];
        let mut to = k;
        let mut d = 0.0;
        while to < c.rows.len() && c.y[c.rows[to] as usize] == t {
            let i = c.rows[to] as usize;
            let e = c.w[i] * c.event[i];
            d += e;
            loss -= e * (f[i] - top);
            to += 1;
        }
        if d > 0.0 {
            loss += d * crate::jmath::log(at_risk[k]);
            events += d;
            a1 += d / at_risk[k];
            a2 += d / (at_risk[k] * at_risk[k]);
        }
        if let Some((g, h)) = &mut out {
            for i in &c.rows[k..to] {
                let i = *i as usize;
                let r = r(i);
                g[i] = c.w[i] * c.event[i] - r * a1;
                h[i] = (r * a1 - r * r * a2).max(1e-16);
            }
        }
        k = to;
    }
    if events > 0.0 { loss / events } else { f64::NAN }
}

#[inline(always)]
fn logistic_body(g: &mut [f64], h: &mut [f64], f: &[f64], y: &[f64], w: &[f64]) {
    for ((((g, h), f), y), w) in g.iter_mut().zip(h).zip(f).zip(y).zip(w) {
        let p = vlogistic(*f);
        *g = w * (if *y == 2.0 { 1.0 } else { 0.0 } - p);
        *h = w * (p * (1.0 - p)).max(1e-16);
    }
}
wide!(logistic_gh = logistic_body(g: &mut [f64], h: &mut [f64], f: &[f64], y: &[f64], w: &[f64]));
/// As XGBoost: the Hessian is that at a score 0.7 higher, which keeps the steps for rare events short.
#[inline(always)]
fn poisson_body(g: &mut [f64], h: &mut [f64], f: &[f64], y: &[f64], w: &[f64]) {
    for ((((g, h), f), y), w) in g.iter_mut().zip(h).zip(f).zip(y).zip(w) {
        let m = vexp(*f);
        *g = w * (y - m);
        *h = w * m * 2.0137527074704766;
    }
}
wide!(poisson_gh = poisson_body(g: &mut [f64], h: &mut [f64], f: &[f64], y: &[f64], w: &[f64]));
/// Class probabilities of every row, outputs in columns, from the scores.
#[inline(always)]
fn softmax_body(p: &mut [f64], f: &[f64], n: usize, k: usize) {
    const B: usize = 256;
    let mut from = 0;
    while from < n {
        let m = B.min(n - from);
        let (mut top, mut sum) = ([f64::NEG_INFINITY; B], [0.0; B]);
        for l in 0..k {
            for (t, f) in top[..m].iter_mut().zip(&f[l * n + from..]) {
                *t = if *f > *t { *f } else { *t };
            }
        }
        for l in 0..k {
            for (((p, s), t), f) in p[l * n + from..].iter_mut().zip(&mut sum[..m]).zip(&top).zip(&f[l * n + from..]) {
                *p = vexp(f - t);
                *s += *p;
            }
        }
        for l in 0..k {
            for (p, s) in p[l * n + from..].iter_mut().zip(&sum[..m]) {
                *p /= s;
            }
        }
        from += m;
    }
}
wide!(softmax_p = softmax_body(p: &mut [f64], f: &[f64], n: usize, k: usize));

/// The value of `v` (value, weight) at which the weights below reach the share `t` of their sum,
/// halfway to the next value where they reach it exactly.
pub fn weighted_quantile(v: &mut [(f64, f64)], t: f64) -> f64 {
    v.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = v.iter().map(|v| v.1).sum();
    let mut s = 0.0;
    for i in 0..v.len() {
        s += v[i].1;
        let over = s - t * total;
        if over.abs() <= 1e-12 * total && i + 1 < v.len() {
            return 0.5 * (v[i].0 + v[i + 1].0);
        }
        if over > 0.0 {
            return v[i].0;
        }
    }
    v.last().map_or(f64::NAN, |v| v.0)
}

/// `_ml_boost((; X, y, w, event, offset, held, loss, tau, K, base, bins, rounds, rate, max_depth,
/// min_weight, lambda, min_gain, subsample, mtry, patience, seed))`: gradient boosting. `loss` is 0
/// squared, 1 classes, 2 counts, 3 the quantile `tau`, 4 Cox's; `held` marks the rows kept for
/// early stopping. Returns (fields of `_Trees`, training loss and loss of the rows held out after
/// each round, number of rounds kept).
pub fn b_ml_boost(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_ml_boost", a, 1, 1)?;
    let s = spec(it, &a[0])?;
    let (x, y, w, event, offset, base) = (s.floats("X")?, s.floats("y")?, s.floats("w")?, s.floats("event")?, s.floats("offset")?, s.floats("base")?);
    let held = s.ints("held")?;
    let (n, k) = (y.len(), s.int("K")?.max(0) as usize);
    let loss = match s.int("loss")? {
        0 => Loss::Squared,
        1 if k == 2 => Loss::Logistic,
        1 => Loss::Softmax(k),
        2 => Loss::Poisson,
        3 => Loss::Quantile(s.num("tau")?),
        _ => Loss::Cox,
    };
    let q = if let Loss::Softmax(k) = loss { k } else { 1 };
    let fits = |v: &[f64]| v.is_empty() || v.len() == n;
    s.check(n > 0 && n < u32::MAX as usize && !x.is_empty() && x.len() % n == 0 && fits(w) && fits(offset) && fits(event) && held.len() == n && base.len() == q)?;
    s.check((loss != Loss::Cox || event.len() == n) && (!matches!(loss, Loss::Softmax(_)) || (k > 2 && y.iter().all(|y| *y >= 1.0 && *y <= k as f64))))?;
    let p = x.len() / n;
    let ones = vec![1.0; n];
    let w = if w.is_empty() { &ones[..] } else { w };
    let cases = |which: i64| {
        let mut rows: Vec<u32> = (0..n as u32).filter(|i| held[*i as usize] == which).collect();
        if loss == Loss::Cox {
            rows.sort_by(|a, b| y[*a as usize].total_cmp(&y[*b as usize]));
        }
        Cases { y, w, event, rows }
    };
    let (train, valid) = (cases(0), cases(1));
    let everyone: Vec<u32> = (0..n as u32).filter(|i| held[*i as usize] == 0).collect();
    s.check(!everyone.is_empty())?;
    let (rounds, rate, patience, seed) = (s.int("rounds")?.max(0) as usize, s.num("rate")?, s.int("patience")?.max(1) as usize, s.int("seed")?);
    let rules = Rules {
        lambda: s.num("lambda")?,
        // (the gain here is twice XGBoost's)
        mingain: (2.0 * s.num("min_gain")?).max(1e-12),
        maxdepth: s.int("max_depth")?.max(0) as usize,
        minleaf: 1,
        minweight: s.num("min_weight")?,
        mtry: (s.int("mtry")?.max(1) as usize).min(p),
        poisson: false,
        rate: 0.0,
    };
    let sub = ((s.num("subsample")? * everyone.len() as f64).round() as usize).clamp(1, everyone.len());
    let mut f = vec![0.0; n * q];
    for (l, f) in f.chunks_exact_mut(n).enumerate() {
        f.iter_mut().enumerate().for_each(|(i, f)| *f = base[l] + offset.get(i).copied().unwrap_or(0.0));
    }
    let (mut tl, mut vl) = (Vec::with_capacity(rounds), Vec::new());
    let mut best = (f64::INFINITY, 0);
    let bins = s.int("bins")?.max(2) as usize;
    let out = binned!(d = x, n, bins => {
        let mut trees: Vec<Tree> = Vec::with_capacity(rounds * q);
        let (mut g, mut h) = (vec![0.0; n * q], vec![0.0; n * q]);
        for r in 1..=rounds {
            // every output's gradient is taken before any of this round's trees is added
            match loss {
                Loss::Squared => {
                    g.iter_mut().zip(y).zip(&f).zip(w).for_each(|(((g, y), f), w)| *g = w * (y - f));
                    h.copy_from_slice(w);
                }
                Loss::Quantile(t) => {
                    g.iter_mut().zip(y).zip(&f).zip(w).for_each(|(((g, y), f), w)| *g = w * (t - (y < f) as u8 as f64));
                    h.copy_from_slice(w);
                }
                Loss::Logistic => logistic_gh(&mut g, &mut h, &f, y, w),
                Loss::Poisson => poisson_gh(&mut g, &mut h, &f, y, w),
                Loss::Cox => {
                    cox(&train, &f, Some((&mut g, &mut h)));
                }
                Loss::Softmax(k) => {
                    softmax_p(&mut g, &f, n, k);
                    for (l, (g, h)) in g.chunks_exact_mut(n).zip(h.chunks_exact_mut(n)).enumerate() {
                        for (((g, h), y), w) in g.iter_mut().zip(h).zip(y).zip(w) {
                            let p = *g;
                            // (the Hessian as XGBoost's)
                            *h = w * (2.0 * p * (1.0 - p)).max(1e-16);
                            *g = w * (if *y as usize == l + 1 { 1.0 } else { 0.0 } - p);
                        }
                    }
                }
            }
            let new = par::map(q, |l| {
                let mut rng = Rng::new(seed, ((r - 1) * q + l + 1) as u64);
                let mut rows = everyone.clone();
                if sub < rows.len() {
                    // each row in turn, with the probability that leaves `sub` of them
                    let mut pick = Rng::new(seed, (1 << 40) + r as u64);
                    let (mut need, mut left) = (sub, rows.len());
                    rows.retain(|_| {
                        let take = pick.below(left) < need;
                        left -= 1;
                        need -= take as usize;
                        take
                    });
                }
                let (g, h) = (&g[l * n..(l + 1) * n], &h[l * n..(l + 1) * n]);
                let mut t = grow::<_, false>(d, rows, Target::One(g), h, None, &rules, &mut rng);
                for (q, (from, to)) in t.tree.range.iter().enumerate() {
                    if let (Loss::Quantile(tau), 0) = (loss, t.tree.feat[q]) {
                        // the best constant for the leaf: that quantile of its residuals
                        let mut v: Vec<(f64, f64)> = t.rows[*from..*to].iter().map(|i| (y[*i as usize] - f[*i as usize], w[*i as usize])).collect();
                        t.tree.val[q] = weighted_quantile(&mut v, tau);
                    }
                    t.tree.val[q] *= rate;
                }
                t
            });
            for (t, f) in new.into_iter().zip(f.chunks_exact_mut(n)) {
                // the rows the tree was grown on are already sorted into its leaves
                let mut used = vec![t.rows.len() == n; if t.rows.len() == n { 0 } else { n }];
                for (q, (from, to)) in t.tree.range.iter().enumerate() {
                    if t.tree.feat[q] == 0 {
                        t.rows[*from..*to].iter().for_each(|i| f[*i as usize] += t.tree.val[q]);
                    }
                }
                if !used.is_empty() {
                    t.rows.iter().for_each(|i| used[*i as usize] = true);
                    let tree = &t.tree;
                    par::chunks(f, 32768, |c, f| {
                        for (i, f) in f.iter_mut().enumerate() {
                            let i = c * 32768 + i;
                            if !used[i] {
                                *f += tree.val[tree.leaf(d, i)];
                            }
                        }
                    });
                }
                trees.push(t.tree);
            }
            tl.push(mean_loss(loss, &train, &f));
            best.1 = r;
            if !valid.rows.is_empty() {
                let v = mean_loss(loss, &valid, &f);
                vl.push(v);
                if v < best.0 {
                    best = (v, r);
                } else {
                    best.1 = vl.iter().position(|v| *v == best.0).map_or(r, |i| i + 1);
                    if r - best.1 >= patience {
                        break;
                    }
                }
            }
        }
        trees.truncate(best.1 * q);
        let outs = (0..trees.len()).map(|t| (t % q) as i64 + 1).collect();
        Value::tuple(vec![join(trees, outs, d), vf(tl), vf(vl), Value::Int(best.1 as i64)])
    });
    Ok(out)
}

// ------------------------------------------------------------------------------- prediction

#[derive(Clone, Copy)]
struct Node {
    thr: f64,
    feat: u32,
    left: u32,
    /// where missing values go: the left child plus this
    miss: u32,
}
/// Trees as passed back from `_Trees` (its fields after K).
struct Trees<'v> {
    k: usize,
    roots: &'v [i64],
    outs: &'v [i64],
    nodes: Vec<Node>,
    val: &'v [f64],
    count: &'v [i64],
}
impl<'v> Trees<'v> {
    /// `cols`: the columns of the data
    fn new(it: &mut Interp, k: &Value, t: &'v Value, cols: usize, outputs: usize) -> Result<Trees<'v>, Ctrl> {
        let bad = |it: &mut Interp| it.err("machine learning kernel: not a group of trees");
        let Value::Tuple(t) = t else { return Err(bad(it)) };
        if t.len() != 10 {
            return Err(bad(it));
        }
        let k = crate::builtins::to_i64(it, k)?.max(1) as usize;
        let (roots, outs, feat, thr, left, right) = (ints(it, &t[0])?, ints(it, &t[1])?, ints(it, &t[2])?, floats(it, &t[3])?, ints(it, &t[4])?, ints(it, &t[5])?);
        let (miss, val, count) = (ints(it, &t[6])?, floats(it, &t[7])?, ints(it, &t[9])?);
        let n = feat.len();
        let ok = [thr.len(), left.len(), right.len(), miss.len(), count.len()] == [n; 5]
            && val.len() == n * k
            && roots.len() == outs.len()
            && outs.iter().all(|o| *o >= 1 && *o as usize + k - 1 <= outputs)
            && roots.windows(2).all(|r| r[0] < r[1])
            && roots.first().is_none_or(|r| *r == 0)
            && roots.last().is_none_or(|r| (*r as usize) < n);
        // children come after their parent, inside the tree
        let inside = ok
            && roots.iter().enumerate().all(|(t, r)| {
                let to = roots.get(t + 1).map_or(n, |r| *r as usize);
                let size = to - *r as usize;
                (0..size).all(|q| {
                    let i = *r as usize + q;
                    feat[i] == 0 || (feat[i] > 0 && feat[i] as usize <= cols && left[i] as usize > q + 1 && right[i] == left[i] + 1 && right[i] as usize <= size)
                })
            });
        if !inside {
            return Err(bad(it));
        }
        let nodes = (0..n).map(|i| Node { thr: thr[i], feat: feat[i] as u32, left: (left[i] - 1).max(0) as u32, miss: (miss[i] == 0) as u32 }).collect();
        Ok(Trees { k, roots, outs, nodes, val, count })
    }
    fn tree(&self, t: usize) -> &[Node] {
        let to = self.roots.get(t + 1).map_or(self.nodes.len(), |r| *r as usize);
        &self.nodes[self.roots[t] as usize..to]
    }
}
#[inline(always)]
fn leaf(tree: &[Node], row: &[f64]) -> usize {
    let mut q = 0;
    let mut d = tree[0];
    while d.feat > 0 {
        let x = row[d.feat as usize - 1];
        q = (d.left + if x.is_nan() { d.miss } else { (x > d.thr) as u32 }) as usize;
        d = tree[q];
    }
    q
}
/// Rows `from..to` of the column-major x, by row.
fn by_row(x: &[f64], n: usize, p: usize, from: usize, to: usize) -> Vec<f64> {
    let mut r = vec![0.0; (to - from) * p];
    for (j, x) in x.chunks_exact(n).enumerate() {
        for (i, x) in x[from..to].iter().enumerate() {
            r[i * p + j] = *x;
        }
    }
    r
}
fn matrix(v: Vec<f64>, n: usize, k: usize) -> Value {
    Value::arr(Array { dims: vec![n, k], data: ArrData::F64(v) })
}
fn dims(it: &mut Interp, x: &Value) -> Result<(usize, usize), Ctrl> {
    match x {
        Value::Arr(a) if a.dims.len() == 2 => Ok((a.dims[0], a.dims[1])),
        _ => Err(it.err("machine learning kernel: expected a matrix")),
    }
}
const ROWS: usize = 128;

/// `_trees_sum(X, K, outputs, trees)`: the values of the trees added up, rows × outputs. Tree t adds
/// its K values to output `outs[t]` and those after it.
pub fn b_trees_sum(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_trees_sum", a, 4, 4)?;
    let (n, p) = dims(it, &a[0])?;
    let (x, outputs) = (floats(it, &a[0])?, crate::builtins::to_i64(it, &a[2])?.max(1) as usize);
    let t = Trees::new(it, &a[1], &a[3], p, outputs)?;
    let parts = par::map(n.div_ceil(ROWS), |c| {
        let (from, to) = (c * ROWS, ((c + 1) * ROWS).min(n));
        let rows = by_row(x, n, p, from, to);
        let mut f = vec![0.0; (to - from) * outputs];
        for (i, root) in t.roots.iter().enumerate() {
            let tree = t.tree(i);
            let val = &t.val[*root as usize * t.k..];
            let o = t.outs[i] as usize - 1;
            for (row, f) in rows.chunks_exact(p).zip(f.chunks_exact_mut(outputs)) {
                let v = &val[leaf(tree, row) * t.k..];
                for (f, v) in f[o..o + t.k].iter_mut().zip(v) {
                    *f += v;
                }
            }
        }
        f
    });
    let mut out = vec![0.0; n * outputs];
    for (i, f) in parts.iter().flat_map(|p| p.chunks_exact(outputs)).enumerate() {
        f.iter().enumerate().for_each(|(l, f)| out[l * n + i] = *f);
    }
    Ok(matrix(out, n, outputs))
}

/// `_forest_quantile(X, trees, X0, y, w, τ)`: quantile regression forests (Meinshausen 2006): the
/// quantile τ of the training responses y, each weighted by how often it shares a leaf with the
/// row of X (in each tree, all rows of a leaf count 1 together).
pub fn b_forest_quantile(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_forest_quantile", a, 6, 6)?;
    let ((n, p), (n0, p0)) = (dims(it, &a[0])?, dims(it, &a[2])?);
    let (x, x0, y, w, tau) = (floats(it, &a[0])?, floats(it, &a[2])?, floats(it, &a[3])?, floats(it, &a[4])?, crate::builtins::to_f64(it, &a[5])?);
    if p != p0 || y.len() != n0 || !(w.is_empty() || w.len() == n0) {
        return Err(it.err("machine learning kernel: arguments of inconsistent sizes"));
    }
    let t = Trees::new(it, &Value::Int(1), &a[1], p, 1)?;
    let mut order: Vec<u32> = (0..n0 as u32).collect();
    order.sort_by(|a, b| y[*a as usize].total_cmp(&y[*b as usize]));
    let sorted: Vec<f64> = order.iter().map(|i| y[*i as usize]).collect();
    let rows0 = by_row(x0, n0, p, 0, n0);
    // per tree, the training rows (as positions in order of y) by leaf, and each leaf's weight
    let leaves = par::map(t.roots.len(), |k| {
        let tree = t.tree(k);
        let mut start = vec![0u32; tree.len() + 1];
        let mut weight = vec![0.0; tree.len()];
        let at: Vec<u32> = order.iter().map(|i| leaf(tree, &rows0[*i as usize * p..(*i as usize + 1) * p]) as u32).collect();
        for (l, i) in at.iter().zip(&order) {
            start[*l as usize + 1] += 1;
            weight[*l as usize] += w.get(*i as usize).copied().unwrap_or(1.0);
        }
        (0..tree.len()).for_each(|q| start[q + 1] += start[q]);
        let mut next = start.clone();
        let mut members = vec![0u32; n0];
        for (r, l) in at.iter().enumerate() {
            members[next[*l as usize] as usize] = r as u32;
            next[*l as usize] += 1;
        }
        (start, members, weight)
    });
    let parts = par::map(n.div_ceil(ROWS), |c| {
        let (from, to) = (c * ROWS, ((c + 1) * ROWS).min(n));
        let rows = by_row(x, n, p, from, to);
        let mut share = vec![0.0; n0];
        rows.chunks_exact(p)
            .map(|row| {
                share.fill(0.0);
                let mut total = 0.0;
                for (k, (start, members, weight)) in leaves.iter().enumerate() {
                    let q = leaf(t.tree(k), row);
                    if weight[q] > 0.0 {
                        total += 1.0;
                        for r in &members[start[q] as usize..start[q + 1] as usize] {
                            share[*r as usize] += w.get(order[*r as usize] as usize).copied().unwrap_or(1.0) / weight[q];
                        }
                    }
                }
                let mut s = 0.0;
                for (share, y) in share.iter().zip(&sorted) {
                    s += share;
                    if s >= tau * total * (1.0 - 1e-12) {
                        return *y;
                    }
                }
                sorted[n0 - 1]
            })
            .collect::<Vec<f64>>()
    });
    Ok(vf(parts.concat()))
}

// ------------------------------------------------------------------------------ SHAP values

/// One feature on the path from the root: the share of the training rows that would come this way
/// without knowing it (`zero`), whether the row does (`one`), and the sum of the weights of the
/// subsets of the features before it (`w`).
#[derive(Clone, Copy, Default)]
struct Step {
    feat: usize,
    zero: f64,
    one: f64,
    w: f64,
}
/// The path of `len` steps at the start of m, and one more
fn extend(m: &mut [Step], len: &mut usize, zero: f64, one: f64, feat: usize) {
    let l = *len;
    m[l] = Step { feat, zero, one, w: if l == 0 { 1.0 } else { 0.0 } };
    for i in (0..l).rev() {
        m[i + 1].w += one * m[i].w * (i + 1) as f64 / (l + 1) as f64;
        m[i].w = zero * m[i].w * (l - i) as f64 / (l + 1) as f64;
    }
    *len += 1;
}
/// The path without step i, or only the sum of its weights then.
fn unwind(m: &mut [Step], i: usize) {
    let l = m.len() - 1;
    let (zero, one) = (m[i].zero, m[i].one);
    let mut n = m[l].w;
    for j in (0..l).rev() {
        if one != 0.0 {
            let t = m[j].w;
            m[j].w = n * (l + 1) as f64 / ((j + 1) as f64 * one);
            n = t - m[j].w * zero * (l - j) as f64 / (l + 1) as f64;
        } else {
            m[j].w = m[j].w * (l + 1) as f64 / (zero * (l - j) as f64);
        }
    }
    for j in i..l {
        (m[j].feat, m[j].zero, m[j].one) = (m[j + 1].feat, m[j + 1].zero, m[j + 1].one);
    }
}
fn unwound_sum(m: &[Step], i: usize) -> f64 {
    let l = m.len() - 1;
    let (zero, one) = (m[i].zero, m[i].one);
    let mut n = m[l].w;
    let mut total = 0.0;
    for j in (0..l).rev() {
        if one != 0.0 {
            let t = n * (l + 1) as f64 / ((j + 1) as f64 * one);
            total += t;
            n = m[j].w - t * zero * (l - j) as f64 / (l + 1) as f64;
        } else {
            total += m[j].w * (l + 1) as f64 / (zero * (l - j) as f64);
        }
    }
    total
}

struct Shap<'a> {
    tree: &'a [Node],
    count: &'a [i64],
    val: &'a [f64],
    k: usize,
}
impl Shap<'_> {
    /// Room for the paths of a walk: one of each length up to the tree's depth
    fn room(&self) -> Vec<Step> {
        let mut depth = vec![0usize; self.tree.len()];
        for (q, d) in self.tree.iter().enumerate().filter(|(_, d)| d.feat != 0) {
            (depth[d.left as usize], depth[d.left as usize + 1]) = (depth[q] + 1, depth[q] + 1);
        }
        let most = depth.iter().max().unwrap_or(&0) + 3;
        vec![Step::default(); most * (most + 1) / 2]
    }
    /// Adds to `phi` (features × outputs of the tree). The path so far is the first `len` of `m`,
    /// which has room for the paths below it.
    #[allow(clippy::too_many_arguments)]
    fn walk(&self, row: &[f64], phi: &mut [f64], p: usize, q: usize, m: &mut [Step], mut len: usize, zero: f64, one: f64, feat: usize) {
        extend(m, &mut len, zero, one, feat);
        let d = self.tree[q];
        if d.feat == 0 {
            for i in 1..len {
                let w = unwound_sum(&m[..len], i) * (m[i].one - m[i].zero);
                for l in 0..self.k {
                    phi[l * p + m[i].feat] += w * self.val[q * self.k + l];
                }
            }
            return;
        }
        let f = d.feat as usize - 1;
        let x = row[f];
        let hot = (d.left + if x.is_nan() { d.miss } else { (x > d.thr) as u32 }) as usize;
        let cold = 2 * d.left as usize + 1 - hot;
        let (mut z, mut o) = (1.0, 1.0);
        if let Some(i) = (1..len).find(|i| m[*i].feat == f) {
            (z, o) = (m[i].zero, m[i].one);
            unwind(&mut m[..len], i);
            len -= 1;
        }
        let share = |c: usize| self.count[c] as f64 / self.count[q] as f64;
        let (own, rest) = m.split_at_mut(len);
        rest[..len].copy_from_slice(own);
        self.walk(row, phi, p, hot, rest, len, z * share(hot), o, f);
        self.walk(row, phi, p, cold, m, len, z * share(cold), 0.0, f);
    }
}

/// `_trees_shap(X, K, outputs, trees)`: SHAP values of the sum of the trees (TreeSHAP, Lundberg et al.
/// 2020, with the training rows' shares at each split as background): (rows × columns × outputs
/// flat, the mean prediction of each output), which add up to the prediction.
pub fn b_trees_shap(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_trees_shap", a, 4, 4)?;
    let (n, p) = dims(it, &a[0])?;
    let (x, outputs) = (floats(it, &a[0])?, crate::builtins::to_i64(it, &a[2])?.max(1) as usize);
    let t = Trees::new(it, &a[1], &a[3], p, outputs)?;
    let mut base = vec![0.0; outputs];
    for (i, root) in t.roots.iter().enumerate() {
        let r = *root as usize;
        for (q, d) in t.tree(i).iter().enumerate() {
            if d.feat == 0 {
                for l in 0..t.k {
                    base[t.outs[i] as usize - 1 + l] += t.val[(r + q) * t.k + l] * t.count[r + q] as f64 / t.count[r] as f64;
                }
            }
        }
    }
    const SOME: usize = 8;
    let parts = par::map(n.div_ceil(SOME), |c| {
        let (from, to) = (c * SOME, ((c + 1) * SOME).min(n));
        let rows = by_row(x, n, p, from, to);
        let mut phi = vec![0.0; (to - from) * p * outputs];
        for (i, root) in t.roots.iter().enumerate() {
            let r = *root as usize;
            let s = Shap { tree: t.tree(i), count: &t.count[r..], val: &t.val[r * t.k..], k: t.k };
            let mut room = s.room();
            let o = (t.outs[i] as usize - 1) * p;
            for (row, phi) in rows.chunks_exact(p).zip(phi.chunks_exact_mut(p * outputs)) {
                s.walk(row, &mut phi[o..o + t.k * p], p, 0, &mut room, 0, 1.0, 1.0, usize::MAX);
            }
        }
        phi
    });
    let mut out = vec![0.0; n * p * outputs];
    for (i, phi) in parts.iter().flat_map(|c| c.chunks_exact(p * outputs)).enumerate() {
        phi.iter().enumerate().for_each(|(j, v)| out[j * n + i] = *v);
    }
    Ok(Value::tuple(vec![vf(out), vf(base)]))
}
