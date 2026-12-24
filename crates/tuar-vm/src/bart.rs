//! Bayesian additive regression trees (Chipman, George & McCulloch 2010): f(x) is a sum of small
//! trees, with a prior that keeps each a weak learner, sampled by updating one tree at a time.
//!
//! A tree's leaf at depth d is split with prior probability `alpha (1 + d)^-beta`, on a column drawn
//! uniformly among those that still vary there and a cut uniformly among those left; missing values
//! go left or right with equal probability. Leaf values are N(0, tau²).
//!
//! Two kinds of update:
//!  - `gauss`: a normal response. Leaf values are integrated out while the tree changes, then drawn.
//!  - `general`: any log density of the vector f, given with its gradient (`_bart_step` in a PPL
//!    model, counts in `fit`). The tree's new shape and all its new leaf values are proposed
//!    together, the values from a normal approximation to their conditional distribution made at
//!    the point where the tree contributes nothing. That point is the same before and after the
//!    move, so the step is an exact Metropolis-Hastings one (as in Linero 2022), however
//!    poor the approximation; for a normal density it is exact and the step is `gauss`'s.
use crate::builtins::nargs;
use crate::interp::{Ctrl, Interp, R};
use crate::mlkern::{Kw, floats, spec, vexp, vf, vi};
use crate::mltrees::{Bins, Code, binned};
use crate::par::{self, Rng};
use crate::value::*;

impl Rng {
    /// standard normal (Marsaglia's polar method)
    pub fn normal(&mut self) -> f64 {
        loop {
            let (u, v) = (2.0 * self.unit() - 1.0, 2.0 * self.unit() - 1.0);
            let s = u * u + v * v;
            if s > 0.0 && s < 1.0 {
                return u * (-2.0 * crate::jmath::log(s) / s).sqrt();
            }
        }
    }
    fn exponential(&mut self) -> f64 {
        -crate::jmath::log(1.0 - self.unit())
    }
    /// gamma with shape a ≥ 1 and scale 1 (Marsaglia & Tsang 2000)
    fn gamma(&mut self, a: f64) -> f64 {
        let d = a - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.normal();
            let v = (1.0 + c * x).powi(3);
            if v > 0.0 && crate::jmath::log(1.0 - self.unit()) < 0.5 * x * x + d - d * v + d * crate::jmath::log(v) {
                return d * v;
            }
        }
    }
    /// standard normal given that it is above a (Robert 1995)
    fn normal_above(&mut self, a: f64) -> f64 {
        if a < 0.5 {
            loop {
                let x = self.normal();
                if x > a {
                    return x;
                }
            }
        }
        let l = 0.5 * (a + (a * a + 4.0).sqrt());
        loop {
            let x = a + self.exponential() / l;
            if self.unit() <= (-0.5 * (x - l) * (x - l)).exp() {
                return x;
            }
        }
    }
}

const NONE: u32 = u32::MAX;
#[derive(Clone, Copy, Debug)]
struct Node {
    /// column (NONE: a leaf), last bin going left, whether missing values do
    var: u32,
    cut: u32,
    miss: bool,
    /// the left child; the right one is next to it
    left: u32,
    parent: u32,
    depth: u32,
    /// the node's rows, in the tree's `rows`
    from: u32,
    to: u32,
    mu: f64,
}
#[derive(Clone)]
struct Tree {
    nodes: Vec<Node>,
    /// pairs of nodes given back by pruning
    free: Vec<u32>,
    rows: Vec<u32>,
}
impl Tree {
    fn new(n: usize) -> Tree {
        Tree { nodes: vec![Node { var: NONE, cut: 0, miss: false, left: 0, parent: NONE, depth: 0, from: 0, to: n as u32, mu: 0.0 }], free: vec![], rows: (0..n as u32).collect() }
    }
    /// The nodes in use, parents first
    fn walk(&self, out: &mut Vec<u32>) {
        out.clear();
        out.push(0);
        let mut i = 0;
        while i < out.len() {
            let d = &self.nodes[out[i] as usize];
            if d.var != NONE {
                out.extend([d.left, d.left + 1]);
            }
            i += 1;
        }
    }
    fn of(&self, q: u32) -> &[u32] {
        let d = &self.nodes[q as usize];
        &self.rows[d.from as usize..d.to as usize]
    }
}

pub struct Prior {
    pub alpha: f64,
    pub beta: f64,
    /// standard deviation of the leaf values
    pub tau: f64,
    pub least: usize,
}
struct Forest<'a, C> {
    d: &'a Bins<C>,
    p: Prior,
    trees: Vec<Tree>,
    /// columns with more than one bin of values
    varying: Vec<u32>,
    rng: Rng,
    order: Vec<u32>,
    accepted: usize,
}
/// A change of shape: the node it is at, and the logarithm of everything in its acceptance ratio
/// but the likelihood.
enum Move {
    Grow(u32),
    Prune(u32, [Node; 3]),
    Change(u32, [Node; 3], Vec<u32>),
}

impl<'a, C: Code> Forest<'a, C> {
    fn new(d: &'a Bins<C>, p: Prior, trees: usize, rng: Rng) -> Forest<'a, C> {
        let varying = (0..d.p as u32).filter(|j| d.values(*j as usize) > 1).collect();
        Forest { d, p, trees: vec![Tree::new(d.n); trees], varying, rng, order: Vec::new(), accepted: 0 }
    }
    /// The bins of column j that can reach node q: lo..=hi
    fn reach(&self, t: &Tree, q: u32, j: u32) -> (u32, u32) {
        let (mut lo, mut hi) = (0, self.d.values(j as usize) as u32 - 1);
        let mut c = q;
        while t.nodes[c as usize].parent != NONE {
            let up = t.nodes[c as usize].parent;
            let d = &t.nodes[up as usize];
            if d.var == j {
                if c == d.left { hi = hi.min(d.cut) } else { lo = lo.max(d.cut + 1) }
            }
            c = up;
        }
        (lo, hi)
    }
    /// The prior probability that node q is split
    fn splits(&self, t: &Tree, q: u32) -> f64 {
        let d = &t.nodes[q as usize];
        if ((d.to - d.from) as usize) < 2 * self.p.least || self.varying.is_empty() {
            return 0.0;
        }
        // some column has cuts left (only those split on above can have run out)
        let mut c = q;
        let mut spent: Vec<u32> = Vec::new();
        while t.nodes[c as usize].parent != NONE {
            c = t.nodes[c as usize].parent;
            let j = t.nodes[c as usize].var;
            if !spent.contains(&j) {
                let (lo, hi) = self.reach(t, q, j);
                if lo == hi {
                    spent.push(j);
                }
            }
        }
        if spent.len() == self.varying.len() { 0.0 } else { self.p.alpha * (1.0 + d.depth as f64).powf(-self.p.beta) }
    }
    /// A rule for node q from the prior
    fn rule(&mut self, t: &Tree, q: u32) -> (u32, u32, bool) {
        loop {
            let j = self.varying[self.rng.below(self.varying.len())];
            let (lo, hi) = self.reach(t, q, j);
            if lo < hi {
                return (j, lo + self.rng.below((hi - lo) as usize) as u32, self.rng.next() & 1 == 1);
            }
        }
    }
    /// Put the rows of node q left and right by its rule; how many go left
    fn part(&self, t: &mut Tree, q: u32) -> u32 {
        let d = t.nodes[q as usize];
        let codes = self.d.col(d.var as usize);
        let absent = self.d.miss[d.var as usize];
        let rows = &mut t.rows[d.from as usize..d.to as usize];
        let (mut l, mut r) = (0, rows.len());
        while l < r {
            let c = codes[rows[l] as usize].at();
            if if c == absent { d.miss } else { c <= d.cut as usize } {
                l += 1;
            } else {
                r -= 1;
                rows.swap(l, r);
            }
        }
        d.from + l as u32
    }
    /// Give node q two leaves by its rule; false (and nothing changed but the order of the rows) if
    /// one would have too few rows
    fn split(&self, t: &mut Tree, q: u32) -> bool {
        let m = self.part(t, q);
        let d = t.nodes[q as usize];
        if ((m - d.from) as usize) < self.p.least || ((d.to - m) as usize) < self.p.least {
            return false;
        }
        let new = Node { var: NONE, cut: 0, miss: false, left: 0, parent: q, depth: d.depth + 1, from: d.from, to: m, mu: d.mu };
        let l = t.nodes[q as usize].left as usize;
        t.nodes[l] = new;
        t.nodes[l + 1] = Node { from: m, to: d.to, ..new };
        true
    }
    /// Propose a change to tree t, made in place: with the log ratio of priors and proposals. None:
    /// nothing changed (the proposal was impossible).
    fn propose(&mut self, t: &mut Tree) -> Option<(Move, f64)> {
        let mut order = std::mem::take(&mut self.order);
        t.walk(&mut order);
        let leaf = |t: &Tree, q: u32| t.nodes[q as usize].var == NONE;
        // leaves that can be split, and splits whose children are both leaves
        let open: Vec<u32> = order.iter().copied().filter(|q| leaf(t, *q) && self.splits(t, *q) > 0.0).collect();
        let ends = |t: &Tree, o: &[u32]| o.iter().copied().filter(|q| !leaf(t, *q) && leaf(t, t.nodes[*q as usize].left) && leaf(t, t.nodes[*q as usize].left + 1)).collect::<Vec<u32>>();
        let low = ends(t, &order);
        // chances of growing and pruning when both are possible: 0.3 each, 0.4 of changing a rule
        let grow = |open: usize, low: usize| if low == 0 { (open > 0) as u8 as f64 } else if open == 0 { 0.0 } else { 0.3 };
        let prune = |open: usize, low: usize| if low == 0 { 0.0 } else if open == 0 { 0.6 } else { 0.3 };
        let (pg, pp) = (grow(open.len(), low.len()), prune(open.len(), low.len()));
        let u = self.rng.unit();
        let out = if u < pg {
            let q = open[self.rng.below(open.len())];
            let (var, cut, miss) = self.rule(t, q);
            let left = t.free.pop().unwrap_or_else(|| {
                let l = t.nodes.len() as u32;
                t.nodes.extend([t.nodes[0]; 2]);
                l
            });
            let old = t.nodes[q as usize];
            t.nodes[q as usize] = Node { var, cut, miss, left, ..old };
            if self.split(t, q) {
                let (a, b, c) = (self.splits(t, q), self.splits(t, left), self.splits(t, left + 1));
                let more = open.len() - 1 + (b > 0.0) as usize + (c > 0.0) as usize;
                // the parent may have been the end of its branch before
                let up = old.parent;
                let fewer = (up != NONE && low.contains(&up)) as usize;
                let back = prune(more, low.len() + 1 - fewer) / (low.len() + 1 - fewer) as f64;
                let r = (a * (1.0 - b) * (1.0 - c) / (1.0 - a)).ln() + (back / (pg / open.len() as f64)).ln();
                Some((Move::Grow(q), r))
            } else {
                t.nodes[q as usize] = old;
                t.free.push(left);
                None
            }
        } else if u < pg + pp {
            let q = low[self.rng.below(low.len())];
            let left = t.nodes[q as usize].left;
            let was = [t.nodes[q as usize], t.nodes[left as usize], t.nodes[left as usize + 1]];
            let (b, c) = (self.splits(t, left), self.splits(t, left + 1));
            t.nodes[q as usize].var = NONE;
            let a = self.splits(t, q);
            let fewer = open.len() + 1 - (b > 0.0) as usize - (c > 0.0) as usize;
            t.walk(&mut order);
            let ends = ends(t, &order).len();
            let back = grow(fewer, ends) / fewer as f64;
            let r = ((1.0 - a) / (a * (1.0 - b) * (1.0 - c))).ln() + (back / (pp / low.len() as f64)).ln();
            Some((Move::Prune(q, was), r))
        } else if !low.is_empty() {
            let q = low[self.rng.below(low.len())];
            let left = t.nodes[q as usize].left;
            let was = [t.nodes[q as usize], t.nodes[left as usize], t.nodes[left as usize + 1]];
            let rows = t.of(q).to_vec();
            let before = (1.0 - self.splits(t, left)) * (1.0 - self.splits(t, left + 1));
            let (var, cut, miss) = self.rule(t, q);
            let d = &mut t.nodes[q as usize];
            (d.var, d.cut, d.miss) = (var, cut, miss);
            if self.split(t, q) {
                // (the number of open leaves may change, but it plays no part in choosing this move
                // unless it falls to 0 or rises from it)
                t.walk(&mut order);
                let now = order.iter().filter(|q| leaf(t, **q) && self.splits(t, **q) > 0.0).count();
                let chance = |open: usize| 1.0 - grow(open, low.len()) - prune(open, low.len());
                let after = (1.0 - self.splits(t, left)) * (1.0 - self.splits(t, left + 1));
                Some((Move::Change(q, was, rows), (after / before).ln() + (chance(now) / chance(open.len())).ln()))
            } else {
                self.undo(t, Move::Change(q, was, rows));
                None
            }
        } else {
            None
        };
        self.order = order;
        out
    }
    fn undo(&self, t: &mut Tree, m: Move) {
        match m {
            Move::Grow(q) => {
                let d = &mut t.nodes[q as usize];
                d.var = NONE;
                t.free.push(d.left);
            }
            Move::Prune(q, was) => {
                let l = was[0].left as usize;
                (t.nodes[q as usize], t.nodes[l], t.nodes[l + 1]) = (was[0], was[1], was[2]);
            }
            Move::Change(q, was, rows) => {
                let l = was[0].left as usize;
                (t.nodes[q as usize], t.nodes[l], t.nodes[l + 1]) = (was[0], was[1], was[2]);
                t.rows[was[0].from as usize..was[0].to as usize].copy_from_slice(&rows);
            }
        }
    }
    fn keep(&mut self, t: &mut Tree, m: Move) {
        self.accepted += 1;
        if let Move::Prune(q, _) = m {
            t.free.push(t.nodes[q as usize].left);
        }
    }

    /// One pass over the trees for the normal model y ~ N(f, sigma² / w): `r` holds y - f.
    fn gauss(&mut self, r: &mut [f64], w: Option<&[f64]>, sigma2: f64) {
        let prec = 1.0 / (self.p.tau * self.p.tau);
        // Σ w and Σ w (r + mu) of a node, per sigma²
        let sums = |t: &Tree, q: u32, r: &[f64]| {
            let d = &t.nodes[q as usize];
            let (mut a, mut b) = (0.0, 0.0);
            match w {
                None => {
                    t.of(q).iter().for_each(|i| b += r[*i as usize]);
                    a = (d.to - d.from) as f64;
                }
                Some(w) => t.of(q).iter().for_each(|i| {
                    a += w[*i as usize];
                    b += w[*i as usize] * r[*i as usize];
                }),
            }
            (a / sigma2, (b + a * d.mu) / sigma2)
        };
        // the log of the likelihood with the leaf's value integrated out
        let score = |(a, b): (f64, f64)| 0.5 * (b * b / (a + prec) - ((a + prec) / prec).ln());
        for k in 0..self.trees.len() {
            let mut t = std::mem::replace(&mut self.trees[k], Tree { nodes: vec![], free: vec![], rows: vec![] });
            // the tree taken out of the fit: r is then what is left for it to explain
            t.walk(&mut self.order);
            for q in &self.order {
                let d = t.nodes[*q as usize];
                if d.var == NONE && d.mu != 0.0 {
                    t.of(*q).iter().for_each(|i| r[*i as usize] += d.mu);
                }
            }
            t.nodes.iter_mut().for_each(|d| d.mu = 0.0);
            let leaves = |t: &Tree, q: u32| (sums(t, t.nodes[q as usize].left, r), sums(t, t.nodes[q as usize].left + 1, r));
            // (a change overwrites the children it had, so the score before comes first)
            let before = self.order.iter().filter(|q| t.nodes[**q as usize].var == NONE).map(|q| (*q, sums(&t, *q, r))).collect::<Vec<_>>();
            let of = |q: u32| before.iter().find(|b| b.0 == q).map(|b| b.1);
            if let Some((m, ratio)) = self.propose(&mut t) {
                let gain = match &m {
                    Move::Grow(q) => {
                        let (a, b) = leaves(&t, *q);
                        score(a) + score(b) - score(of(*q).unwrap())
                    }
                    Move::Prune(q, was) => {
                        let (a, b) = (of(was[0].left).unwrap(), of(was[0].left + 1).unwrap());
                        score(sums(&t, *q, r)) - score(a) - score(b)
                    }
                    Move::Change(q, was, _) => {
                        let (a, b) = leaves(&t, *q);
                        score(a) + score(b) - score(of(was[0].left).unwrap()) - score(of(was[0].left + 1).unwrap())
                    }
                };
                if -self.rng.exponential() < ratio + gain { self.keep(&mut t, m) } else { self.undo(&mut t, m) }
            }
            t.walk(&mut self.order);
            for q in &self.order {
                if t.nodes[*q as usize].var == NONE {
                    let (a, b) = sums(&t, *q, r);
                    let v = 1.0 / (a + prec);
                    let mu = b * v + v.sqrt() * self.rng.normal();
                    t.nodes[*q as usize].mu = mu;
                    t.of(*q).iter().for_each(|i| r[*i as usize] -= mu);
                }
            }
            self.trees[k] = t;
        }
    }

    /// One pass over the trees for the log density `call(f, gradient)` of the vector f, the sum of
    /// the trees and `base`. `f` and `at` (its log density) are kept up to date.
    fn general(&mut self, f: &mut Vec<f64>, at: &mut f64, call: &mut dyn FnMut(&[f64], &mut [f64]) -> f64) {
        let n = f.len();
        let prec = 1.0 / (self.p.tau * self.p.tau);
        let eps = 1e-4 * self.p.tau.max(1e-3);
        let (mut g, mut h) = (vec![0.0; n], vec![0.0; n]);
        let mut trial = vec![0.0; n];
        let mut unused = vec![0.0; n];
        for k in 0..self.trees.len() {
            let mut t = std::mem::replace(&mut self.trees[k], Tree { nodes: vec![], free: vec![], rows: vec![] });
            // without the tree
            let mut out = f.clone();
            t.walk(&mut self.order);
            let leaves = |t: &Tree, o: &[u32]| o.iter().copied().filter(|q| t.nodes[*q as usize].var == NONE).collect::<Vec<u32>>();
            let mine = leaves(&t, &self.order);
            for q in &mine {
                let mu = t.nodes[*q as usize].mu;
                t.of(*q).iter().for_each(|i| out[*i as usize] -= mu);
            }
            // gradient and curvature there
            let a = call(&out, &mut g);
            trial.iter_mut().zip(&out).for_each(|(t, o)| *t = o + eps);
            let b = call(&trial, &mut h);
            if a.is_finite() && b.is_finite() && g.iter().chain(&h).all(|g| g.is_finite()) {
                h.iter_mut().zip(&g).for_each(|(h, g)| *h = ((g - *h) / eps).max(0.0));
                let fit = |t: &Tree, q: u32| {
                    let (mut s, mut c) = (0.0, prec);
                    t.of(q).iter().for_each(|i| {
                        s += g[*i as usize];
                        c += h[*i as usize];
                    });
                    (s / c, c)
                };
                // log of the prior of a leaf value over the density it is drawn from
                let weight = |mu: f64, (m, c): (f64, f64)| 0.5 * (prec / c).ln() - 0.5 * prec * mu * mu + 0.5 * c * (mu - m) * (mu - m);
                let old: f64 = mine.iter().map(|q| weight(t.nodes[*q as usize].mu, fit(&t, *q))).sum();
                let saved: Vec<(u32, f64)> = mine.iter().map(|q| (*q, t.nodes[*q as usize].mu)).collect();
                // half the time only the leaf values are new
                let (m, ratio, go) = if self.rng.next() & 1 == 0 {
                    (None, 0.0, true)
                } else {
                    match self.propose(&mut t) {
                        Some((m, r)) => (Some(m), r, true),
                        None => (None, 0.0, false),
                    }
                };
                if go {
                    t.walk(&mut self.order);
                    let theirs = leaves(&t, &self.order);
                    trial.copy_from_slice(&out);
                    let mut new = 0.0;
                    for q in &theirs {
                        let (c, p) = fit(&t, *q);
                        let mu = c + self.rng.normal() / p.sqrt();
                        new += weight(mu, (c, p));
                        t.nodes[*q as usize].mu = mu;
                        t.of(*q).iter().for_each(|i| trial[*i as usize] += mu);
                    }
                    let l = call(&trial, &mut unused);
                    if l.is_finite() && -self.rng.exponential() < ratio + l - *at + new - old {
                        std::mem::swap(f, &mut trial);
                        *at = l;
                        if let Some(m) = m {
                            self.keep(&mut t, m);
                        }
                    } else {
                        if let Some(m) = m {
                            self.undo(&mut t, m);
                        }
                        saved.iter().for_each(|(q, mu)| t.nodes[*q as usize].mu = *mu);
                    }
                }
            }
            self.trees[k] = t;
        }
    }

    /// A forest drawn from the prior; its sum over the trees is added to f
    fn draw(&mut self, f: &mut [f64]) {
        for k in 0..self.trees.len() {
            // (the prior is for trees whose leaves all have enough rows: others are drawn again)
            let mut t = 'again: loop {
                let mut t = Tree::new(self.d.n);
                let mut i = 0;
                let mut todo = vec![0u32];
                while i < todo.len() {
                    let q = todo[i];
                    i += 1;
                    if self.rng.unit() < self.splits(&t, q) {
                        let (var, cut, miss) = self.rule(&t, q);
                        let left = t.nodes.len() as u32;
                        t.nodes.extend([t.nodes[0]; 2]);
                        t.nodes[q as usize] = Node { var, cut, miss, left, ..t.nodes[q as usize] };
                        if !self.split(&mut t, q) {
                            continue 'again;
                        }
                        todo.extend([left, left + 1]);
                    }
                }
                break t;
            };
            for q in 0..t.nodes.len() {
                if t.nodes[q].var == NONE {
                    let mu = self.p.tau * self.rng.normal();
                    t.nodes[q].mu = mu;
                    t.of(q as u32).iter().for_each(|i| f[*i as usize] += mu);
                }
            }
            self.trees[k] = t;
        }
    }
    /// The forest as numbers, for `load`: per tree the number of its nodes, (column or -1, cut,
    /// missing left, first row, last row) for each, children in pairs in the order of their parents, and the
    /// rows; and the leaf values.
    fn store(&mut self) -> (Vec<i64>, Vec<f64>) {
        let (mut a, mut b) = (Vec::new(), Vec::new());
        for t in &self.trees {
            t.walk(&mut self.order);
            a.push(self.order.len() as i64);
            for q in &self.order {
                let d = &t.nodes[*q as usize];
                a.extend([if d.var == NONE { -1 } else { d.var as i64 }, d.cut as i64, d.miss as i64, d.from as i64, d.to as i64]);
                b.push(d.mu);
            }
            a.extend(t.rows.iter().map(|i| *i as i64));
        }
        (a, b)
    }
    /// Take the trees from `store`; None if the numbers do not describe trees for these data
    fn load(&mut self, a: &[i64], b: &[f64]) -> Option<()> {
        let n = self.d.n;
        let (mut a, mut b) = (a, b);
        for t in &mut self.trees {
            let (k, rest) = a.split_first()?;
            let k = *k as usize;
            if k == 0 || k > 2 * n || rest.len() < 5 * k + n || b.len() < k {
                return None;
            }
            let mut nodes = vec![Node { var: NONE, cut: 0, miss: false, left: 0, parent: NONE, depth: 0, from: 0, to: n as u32, mu: 0.0 }; k];
            let mut next = 1;
            for (q, v) in rest[..5 * k].chunks_exact(5).enumerate() {
                if v[3] < 0 || v[4] < v[3] || v[4] as usize > n || v[0] >= self.d.p as i64 {
                    return None;
                }
                (nodes[q].from, nodes[q].to, nodes[q].mu) = (v[3] as u32, v[4] as u32, b[q]);
                if v[0] >= 0 {
                    if next + 1 >= k || next <= q || v[1] < 0 || v[1] as usize >= self.d.cuts[v[0] as usize].len() {
                        return None;
                    }
                    (nodes[q].var, nodes[q].cut, nodes[q].miss, nodes[q].left) = (v[0] as u32, v[1] as u32, v[2] != 0, next as u32);
                    let depth = nodes[q].depth + 1;
                    for c in [next, next + 1] {
                        (nodes[c].parent, nodes[c].depth) = (q as u32, depth);
                    }
                    next += 2;
                }
            }
            if next != k {
                return None;
            }
            let rows: Vec<u32> = rest[5 * k..5 * k + n].iter().map(|i| *i as u32).collect();
            if rows.iter().any(|i| *i as usize >= n) {
                return None;
            }
            *t = Tree { nodes, free: vec![], rows };
            a = &rest[5 * k + n..];
            b = &b[k..];
        }
        (a.is_empty() && b.is_empty()).then_some(())
    }

    /// Append the trees to `out`, in the form of `_Trees`, adding to output `to`; values times `scale`.
    fn save(&mut self, out: &mut Saved, to: i64, scale: f64) {
        for t in &self.trees {
            out.roots.push(out.feat.len() as i64);
            out.outs.push(to);
            t.walk(&mut self.order);
            // children come in pairs, in the order of their parents
            let mut next = 1;
            for q in &self.order {
                let d = &t.nodes[*q as usize];
                let leaf = d.var == NONE;
                out.feat.push(if leaf { 0 } else { d.var as i64 + 1 });
                out.thr.push(if leaf { 0.0 } else { self.d.cuts[d.var as usize][d.cut as usize] });
                out.left.push(if leaf { 0 } else { next + 1 });
                out.right.push(if leaf { 0 } else { next + 2 });
                out.miss.push(d.miss as i64);
                out.val.push(if leaf { d.mu * scale } else { 0.0 });
                out.gain.push(!leaf as u8 as f64);
                out.count.push((d.to - d.from) as i64);
                next += 2 * !leaf as i64;
            }
        }
    }
}

#[derive(Default)]
struct Saved {
    roots: Vec<i64>,
    outs: Vec<i64>,
    feat: Vec<i64>,
    thr: Vec<f64>,
    left: Vec<i64>,
    right: Vec<i64>,
    miss: Vec<i64>,
    val: Vec<f64>,
    gain: Vec<f64>,
    count: Vec<i64>,
}
impl Saved {
    fn join(parts: Vec<Saved>) -> Saved {
        let mut a = Saved::default();
        for mut b in parts {
            let n = a.feat.len() as i64;
            a.roots.extend(b.roots.iter().map(|r| r + n));
            a.outs.append(&mut b.outs);
            a.feat.append(&mut b.feat);
            a.thr.append(&mut b.thr);
            a.left.append(&mut b.left);
            a.right.append(&mut b.right);
            a.miss.append(&mut b.miss);
            a.val.append(&mut b.val);
            a.gain.append(&mut b.gain);
            a.count.append(&mut b.count);
        }
        a
    }
    fn value(self) -> Value {
        Value::tuple(vec![vi(self.roots), vi(self.outs), vi(self.feat), vf(self.thr), vi(self.left), vi(self.right), vi(self.miss), vf(self.val), vf(self.gain), vi(self.count)])
    }
}

/// `_bart((; X, y, w, offset, kind, trees, draws, warmup, chains, alpha, beta, tau, min_leaf, bins, nu,
/// lambda, sigma, general, seed))`: BART for y ~ N(f, σ²/w) (kind 0), P(y = 1) = Φ(offset + f) (1) or
/// y ~ Poisson(exp(offset + f)) (2). `draws` in each of the chains. Returns (the trees of every
/// draw as the fields of `_Trees`, draw d of chain c adding to output (c - 1) draws + d; σ, draws ×
/// chains; the mean of f over the rows, draws × chains; share of tree changes accepted).
pub fn b_bart(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_bart", a, 1, 1)?;
    let s = spec(it, &a[0])?;
    let (x, y, w, offset) = (s.floats("X")?, s.floats("y")?, s.floats("w")?, s.floats("offset")?);
    let n = y.len();
    let int = |k: &str, least: i64| s.int(k).map(|v| v.max(least) as usize);
    let (kind, trees, draws, warmup, chains) = (s.int("kind")?, int("trees", 1)?, int("draws", 1)?, int("warmup", 0)?, int("chains", 1)?);
    s.check(n > 0 && n < u32::MAX as usize && !x.is_empty() && x.len() % n == 0 && (w.is_empty() || w.len() == n) && (offset.is_empty() || offset.len() == n))?;
    let (alpha, beta, tau, least) = (s.num("alpha")?, s.num("beta")?, s.num("tau")?, int("min_leaf", 1)?);
    let (nu, lambda, sigma0, general, seed, bins) = (s.num("nu")?, s.num("lambda")?, s.num("sigma")?, s.int("general")? != 0, s.int("seed")?, int("bins", 2)?);
    let off = |i: usize| offset.get(i).copied().unwrap_or(0.0);
    let wt = |i: usize| w.get(i).copied().unwrap_or(1.0);
    let out = binned!(d = x, n, bins => {
        let runs = par::map(chains, |c| {
            let mut m = Forest::new(d, Prior { alpha, beta, tau, least }, trees, Rng::new(seed, c as u64 + 1));
            let mut f = vec![0.0; n];
            let mut r: Vec<f64> = if kind == 0 { y.to_vec() } else { vec![0.0; n] };
            let mut sigma2 = if kind == 0 { sigma0 * sigma0 } else { 1.0 };
            let mut saved = Saved::default();
            let (mut sigmas, mut means) = (Vec::with_capacity(draws), Vec::with_capacity(draws));
            for i in 0..warmup + draws {
                match kind {
                    0 if !general => m.gauss(&mut r, (!w.is_empty()).then_some(w), sigma2),
                    0 => {
                        let mut call = |f: &[f64], g: &mut [f64]| {
                            let mut l = 0.0;
                            for i in 0..n {
                                let e = y[i] - f[i];
                                g[i] = wt(i) * e / sigma2;
                                l -= 0.5 * wt(i) * e * e / sigma2;
                            }
                            l
                        };
                        let mut at = call(&f, &mut vec![0.0; n]);
                        m.general(&mut f, &mut at, &mut call);
                        r.iter_mut().zip(y).zip(&f).for_each(|((r, y), f)| *r = y - f);
                    }
                    1 => {
                        // a normal variable behind each outcome (Albert & Chib 1993)
                        for i in 0..n {
                            let mean = off(i) + f[i];
                            let z = if y[i] == 1.0 { mean + m.rng.normal_above(-mean) } else { mean - m.rng.normal_above(mean) };
                            r[i] = z - mean;
                        }
                        let before = r.clone();
                        m.gauss(&mut r, None, 1.0);
                        f.iter_mut().zip(&before).zip(&r).for_each(|((f, b), r)| *f += b - r);
                    }
                    _ => {
                        let mut call = |f: &[f64], g: &mut [f64]| {
                            let mut l = 0.0;
                            for i in 0..n {
                                let e = off(i) + f[i];
                                let mu = vexp(e);
                                g[i] = wt(i) * (y[i] - mu);
                                l += wt(i) * (y[i] * e - mu);
                            }
                            l
                        };
                        let mut at = call(&f, &mut vec![0.0; n]);
                        m.general(&mut f, &mut at, &mut call);
                    }
                }
                if kind == 0 {
                    let rss: f64 = r.iter().enumerate().map(|(i, r)| wt(i) * r * r).sum();
                    sigma2 = (nu * lambda + rss) / (2.0 * m.rng.gamma(0.5 * (nu + n as f64)));
                }
                if i >= warmup {
                    m.save(&mut saved, (c * draws + i - warmup) as i64 + 1, 1.0);
                    sigmas.push(sigma2.sqrt());
                    means.push(if kind == 0 { y.iter().zip(&r).map(|(y, r)| y - r).sum::<f64>() } else { f.iter().sum::<f64>() } / n as f64);
                }
            }
            (saved, sigmas, means, m.accepted as f64 / ((warmup + draws) * trees) as f64)
        });
        let (mut parts, mut sigmas, mut means, mut acc) = (Vec::new(), Vec::new(), Vec::new(), 0.0);
        for (t, s, m, a) in runs {
            parts.push(t);
            sigmas.extend(s);
            means.extend(m);
            acc += a / chains as f64;
        }
        let shape = |v: Vec<f64>| Value::arr(Array { dims: vec![draws, chains], data: ArrData::F64(v) });
        Value::tuple(vec![Saved::join(parts).value(), shape(sigmas), shape(means), Value::Float(acc)])
    });
    Ok(out)
}

/// Binned data kept between the steps of a sampler
enum Kept {
    Small(Bins<u8>),
    Large(Bins<u16>),
}
macro_rules! each_bins {
    ($d:ident = $b:expr => $body:expr) => {
        match $b {
            Kept::Small($d) => $body,
            Kept::Large($d) => $body,
        }
    };
}
/// `_bart_step(density, f, state, (; X, trees, alpha, beta, tau, min_leaf, bins, seed))`: one update of
/// every tree of a BART prior on the vector f, whose log density otherwise is `density(f) -> (log
/// density, gradient)`. `state` is `nothing` at the start (f is then taken to be 0). Returns (f, state,
/// the trees as the fields of `_Trees`, share of tree changes accepted). With `density` nothing: a
/// draw from the prior.
pub fn b_bart_step(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_bart_step", a, 4, 4)?;
    let (mut f, _) = crate::bayes::floats(it, &a[1], "f")?;
    let n = f.len();
    let state = match &a[2] {
        Value::Tuple(t) if t.len() == 2 => Some((crate::mlkern::ints(it, &t[0])?, floats(it, &t[1])?)),
        _ => None,
    };
    let (x, p, trees, bins, seed) = {
        let s = spec(it, &a[3])?;
        let int = |k: &str, least: i64| s.int(k).map(|v| v.max(least) as usize);
        let x = s.floats("X")?.to_vec();
        let p = Prior { alpha: s.num("alpha")?, beta: s.num("beta")?, tau: s.num("tau")?, least: int("min_leaf", 1)? };
        s.check(n > 0 && n < u32::MAX as usize && !x.is_empty() && x.len() % n == 0 && p.tau > 0.0)?;
        (x, p, int("trees", 1)?, int("bins", 2)?, s.int("seed")?)
    };
    let mut failure: Option<Ctrl> = None;
    let out = with_bins(&x, n, bins, |b| {
        each_bins!(d = b => {
            let mut m = Forest::new(d, p, trees, Rng::new(seed, 1));
            if let Some((a, b)) = state {
                m.load(a, b)?;
            } else {
                f.fill(0.0);
            }
            if matches!(a[0], Value::Nothing) {
                f.fill(0.0);
                m.draw(&mut f);
            } else {
                let mut rejected = None;
                let mut call = crate::bayes::density_caller(it, &a[0], n, &mut failure, &mut rejected);
                let mut at = call(&f, &mut vec![0.0; n]);
                m.general(&mut f, &mut at, &mut call);
            }
            let mut out = Saved::default();
            m.save(&mut out, 1, 1.0);
            let (a, b) = m.store();
            Some(Value::tuple(vec![vf(std::mem::take(&mut f)), Value::tuple(vec![vi(a), vf(b)]), out.value(), Value::Float(m.accepted as f64 / trees as f64)]))
        })
    });
    match failure {
        Some(e) => Err(e),
        None => out.ok_or_else(|| it.err("_bart_step: the state does not belong to these data")),
    }
}

/// f(the bins of x), made anew only when x is not what it was at one of the last calls
fn with_bins<T>(x: &[f64], n: usize, bins: usize, f: impl FnOnce(&Kept) -> T) -> T {
    type Entry = (Vec<f64>, usize, usize, std::rc::Rc<Kept>);
    thread_local! { static LAST: std::cell::RefCell<Vec<Entry>> = const { std::cell::RefCell::new(Vec::new()) } }
    let same = |a: &[f64]| a.len() == x.len() && a.iter().zip(x).all(|(a, b)| a.to_bits() == b.to_bits());
    let known = LAST.with_borrow(|l| l.iter().find(|e| e.1 == n && e.2 == bins && same(&e.0)).map(|e| e.3.clone()));
    let b = known.unwrap_or_else(|| {
        let (cuts, missing, small) = crate::mltrees::cuts(x, n, bins);
        let b = if small { Kept::Small(Bins::new(x, n, cuts, &missing)) } else { Kept::Large(Bins::new(x, n, cuts, &missing)) };
        let b = std::rc::Rc::new(b);
        LAST.with_borrow_mut(|l| {
            if l.len() == 4 {
                l.remove(0);
            }
            l.push((x.to_vec(), n, bins, b.clone()));
        });
        b
    });
    f(&b)
}
