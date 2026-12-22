//! Which version of each package: the newest that everything else allows.
use crate::registry::Registry;
use crate::{Entry, Res};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::rc::Rc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ver {
    n: [u64; 3],
    pre: String,
    build: String,
}

impl Ver {
    pub fn parse(s: &str) -> Option<Ver> {
        let s = s.trim().trim_start_matches('v');
        let (s, build) = s.split_once('+').unwrap_or((s, ""));
        let (s, pre) = s.split_once('-').unwrap_or((s, ""));
        let mut n = [0; 3];
        for (i, p) in s.split('.').enumerate() {
            *n.get_mut(i)? = p.parse().ok()?;
        }
        Some(Ver { n, pre: pre.into(), build: build.into() })
    }
}

impl std::fmt::Display for Ver {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "{}.{}.{}", self.n[0], self.n[1], self.n[2])?;
        if !self.pre.is_empty() {
            write!(f, "-{}", self.pre)?;
        }
        if !self.build.is_empty() {
            write!(f, "+{}", self.build)?;
        }
        Ok(())
    }
}

impl Ord for Ver {
    fn cmp(&self, o: &Ver) -> Ordering {
        // (a release comes after its pre-releases; `+10` after `+9`)
        let tag = |s: &str| s.split('.').map(|p| p.parse::<u64>().map_or((1, 0, p.to_string()), |n| (0, n, String::new()))).collect::<Vec<_>>();
        let pre = || self.pre.is_empty().cmp(&o.pre.is_empty()).then_with(|| tag(&self.pre).cmp(&tag(&o.pre)));
        self.n.cmp(&o.n).then_with(pre).then_with(|| tag(&self.build).cmp(&tag(&o.build)))
    }
}

impl PartialOrd for Ver {
    fn partial_cmp(&self, o: &Ver) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}

/// Versions between two prefixes, both included: `1.2 - 3` holds 1.2.0 to 3.99.99.
#[derive(Clone, Debug)]
pub struct Range {
    lo: Vec<u64>,
    /// empty: no upper limit
    hi: Vec<u64>,
    /// the upper limit itself is out (`< 2`)
    open: bool,
}

fn numbers(s: &str) -> Option<Vec<u64>> {
    s.trim().trim_start_matches('v').split('.').map(|x| x.parse().ok()).collect::<Option<Vec<u64>>>().filter(|v| v.len() <= 3)
}

impl Range {
    pub fn any() -> Range {
        Range { lo: vec![], hi: vec![], open: false }
    }

    fn exactly(n: Vec<u64>) -> Range {
        Range { lo: n.clone(), hi: n, open: false }
    }

    /// As the registry writes them: `1.2`, `1.2-3`, `0.1.2 - 0`, `*`.
    pub fn parse(s: &str) -> Option<Range> {
        if s.trim() == "*" {
            return Some(Range::any());
        }
        let (a, b) = s.split_once('-').unwrap_or((s, s));
        Some(Range { lo: numbers(a)?, hi: if b.trim() == "*" { vec![] } else { numbers(b)? }, open: false })
    }

    pub fn has(&self, v: &Ver) -> bool {
        let c = v.n[..self.hi.len()].cmp(&self.hi[..]);
        v.n[..self.lo.len()] >= self.lo[..] && (self.hi.is_empty() || c == Ordering::Less || (c == Ordering::Equal && !self.open))
    }

    /// As a `Project.toml` writes them in `[compat]`: `1.2` (= `^1.2`), `~1.2`, `=1.2.3`, `>= 1`,
    /// `< 2`, `1.2 - 3`, several of them with commas.
    pub fn spec(s: &str) -> Option<Vec<Range>> {
        s.split(',').map(|p| Range::spec1(p.trim())).collect()
    }

    fn spec1(p: &str) -> Option<Range> {
        if let Some((a, b)) = p.split_once(" - ") {
            return Some(Range { lo: numbers(a)?, hi: numbers(b)?, open: false });
        }
        if let Some(r) = p.strip_prefix(">=").or_else(|| p.strip_prefix('≥')) {
            return Some(Range { lo: numbers(r)?, hi: vec![], open: false });
        }
        if let Some(r) = p.strip_prefix('<') {
            return Some(Range { lo: vec![], hi: numbers(r)?, open: true });
        }
        if let Some(r) = p.strip_prefix('=') {
            return Some(Range::exactly(numbers(r)?));
        }
        let n = numbers(p.trim_start_matches(['~', '^']))?;
        // how many of the numbers have to stay the same
        let same = if p.starts_with('~') { n.len().min(2) } else { n.iter().position(|x| *x != 0).map_or(n.len(), |i| i + 1) };
        Some(Range { hi: n[..same].to_vec(), lo: n, open: false })
    }
}

/// A limit on a package, and what sets it (for messages).
type Limit = (Vec<Range>, String);
type Limits = BTreeMap<String, Vec<Limit>>;
type Chosen = BTreeMap<String, Entry>;
/// Packages from an address or a folder, with the limits in their `[compat]`.
pub type Fixed = BTreeMap<String, (Entry, BTreeMap<String, String>)>;

struct Search<'a> {
    reg: Rc<Registry>,
    fixed: &'a Fixed,
    keep: &'a BTreeMap<String, String>,
    provided: &'a dyn Fn(&str) -> bool,
    why: String,
    steps: usize,
}

impl Search<'_> {
    /// Choose versions for `todo`, given those `chosen` and the limits so far.
    fn go(&mut self, mut todo: Vec<(String, String)>, mut chosen: Chosen, mut limits: Limits) -> Res<Option<Chosen>> {
        while let Some((name, uuid)) = todo.pop() {
            if chosen.contains_key(&uuid) {
                continue;
            }
            self.steps += 1;
            if self.steps > 200_000 {
                return Err(format!("no combination of versions was found in reasonable time ({})", self.why));
            }
            if let Some((e, compat)) = self.fixed.get(&uuid) {
                let mut e = e.clone();
                e.deps.retain(|d| !(self.provided)(&d.0));
                for (n, u) in &e.deps {
                    if let Some(r) = compat.get(n).and_then(|c| Range::spec(c)) {
                        if !self.limit(&chosen, &mut limits, u, n, r, &name) {
                            return Ok(None);
                        }
                    }
                    todo.push((n.clone(), u.clone()));
                }
                chosen.insert(uuid, e);
                continue;
            }
            return self.choose(&name, &uuid, todo, chosen, limits);
        }
        Ok(Some(chosen))
    }

    /// Try the versions of a registered package, best first.
    fn choose(&mut self, name: &str, uuid: &str, todo: Vec<(String, String)>, chosen: Chosen, limits: Limits) -> Res<Option<Chosen>> {
        let info = self.reg.info(uuid).map_err(|e| format!("{name}: {e}"))?;
        let mine = limits.get(uuid).cloned().unwrap_or_default();
        let fits = |v: &Ver| mine.iter().all(|(rs, _)| rs.iter().any(|r| r.has(v)));
        let mut versions: Vec<&(Ver, String)> = info.versions.iter().filter(|(v, _)| fits(v)).collect();
        // what is in use already before anything newer, releases before pre-releases
        versions.sort_by_key(|(v, _)| (self.keep.get(uuid).is_none_or(|k| *k != v.to_string()), !v.pre.is_empty()));
        if versions.is_empty() {
            let by: Vec<String> = mine.iter().map(|m| m.1.clone()).collect();
            self.why = format!("no version of {} suits all of: {}", info.name, by.join(", "));
            return Ok(None);
        }
        for (v, tree) in versions {
            let mut deps = info.deps(v);
            deps.retain(|d| !(self.provided)(&d.0) && d.0 != "julia");
            let mut l = limits.clone();
            let from = format!("{} v{v}", info.name);
            if !deps.iter().all(|(n, u, r)| self.limit(&chosen, &mut l, u, n, r.clone(), &from)) {
                continue;
            }
            let next: Vec<(String, String)> = deps.into_iter().map(|d| (d.0, d.1)).collect();
            let mut c = chosen.clone();
            c.insert(uuid.to_string(), Entry { name: info.name.clone(), uuid: uuid.to_string(), version: Some(v.to_string()), tree: Some(tree.clone()), deps: next.clone(), ..Entry::default() });
            let mut t = todo.clone();
            t.extend(next);
            if let Some(done) = self.go(t, c, l)? {
                return Ok(Some(done));
            }
        }
        Ok(None)
    }

    /// Add a limit; false if a version chosen already breaks it.
    fn limit(&mut self, chosen: &Chosen, limits: &mut Limits, uuid: &str, name: &str, r: Vec<Range>, from: &str) -> bool {
        if let Some(v) = chosen.get(uuid).and_then(|e| Ver::parse(e.version.as_deref()?)) {
            if !r.iter().any(|x| x.has(&v)) {
                self.why = format!("{from} does not allow {name} v{v}");
                return false;
            }
        }
        limits.entry(uuid.to_string()).or_default().push((r, from.to_string()));
        true
    }
}

/// `want`: name and uuid of what the project names. `asked`: versions asked for. `keep`: versions
/// in use, kept if they still fit.
pub fn resolve(want: &[(String, String)], fixed: &Fixed, asked: &[(String, String)], keep: &BTreeMap<String, String>, provided: &dyn Fn(&str) -> bool, log: &mut dyn FnMut(&str)) -> Res<Vec<Entry>> {
    let mut want: Vec<(String, String)> = want.iter().filter(|w| !provided(&w.0)).cloned().collect();
    let mut limits = Limits::new();
    for (u, v) in asked {
        let n = numbers(v).ok_or_else(|| format!("`{v}` is not a version"))?;
        limits.entry(u.clone()).or_default().push((vec![Range::exactly(n)], format!("version {v}, which was asked for")));
    }
    // (packages from a folder that need no others need no registry)
    let local = want.iter().all(|w| fixed.get(&w.1).is_some_and(|(e, _)| e.deps.iter().all(|d| provided(&d.0) || fixed.contains_key(&d.1))));
    let reg = if local { Rc::new(Registry::default()) } else { Registry::load(false, log)? };
    let mut s = Search { reg, fixed, keep, provided, why: String::new(), steps: 0 };
    // those that cannot change are settled first (the last is taken first)
    want.sort_by_key(|w| fixed.contains_key(&w.1));
    match s.go(want, Chosen::new(), limits)? {
        Some(c) => Ok(c.into_values().collect()),
        None => Err(format!("the packages cannot be used together: {}", s.why)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_and_ranges() {
        let v = |s: &str| Ver::parse(s).unwrap();
        assert!(v("1.10.0") > v("1.9.9") && v("1.0.0") > v("1.0.0-rc1") && v("2.1.0+10") > v("2.1.0+9"));
        let r = |s: &str, x: &str| Range::parse(s).unwrap().has(&v(x));
        assert!(r("1.2-3", "3.9.1") && r("1.2-3", "1.2.0") && !r("1.2-3", "1.1.9") && !r("0.1.2 - 0", "1.0.0") && r("0", "0.9.9"));
        let s = |c: &str, x: &str| Range::spec(c).unwrap().iter().any(|r| r.has(&v(x)));
        assert!(s("1.2", "1.9.0") && !s("1.2", "2.0.0") && s("0.2.3", "0.2.9") && !s("0.2.3", "0.3.0") && !s("0.0.3", "0.0.4"));
        assert!(s("~1.2.3", "1.2.9") && !s("~1.2.3", "1.3.0") && s("0.21, 0.24", "0.24.5") && s(">= 1.2", "7.0.0") && !s("< 2", "2.0.0") && s("< 2", "1.9.9"));
        assert!(s("=1.2.3", "1.2.3") && !s("=1.2.3", "1.2.4") && s("1.2 - 3", "3.5.0"));
    }
}
