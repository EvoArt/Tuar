//! Compare Tuar's parser against expected S-expressions produced by Julia
//! (`tools/syntax/gen_expected.jl`, `tools/syntax/corpus.jl`).
use crate::parser::parse_toplevel;
use crate::sexpr::sexpr;
use std::collections::{HashMap, HashSet};

/// Split a cases file on lines that are exactly `#---` (same rules as `tools/syntax/sexpr.jl`).
pub fn read_cases(text: &str) -> Vec<(String, String)> {
    let mut cases = Vec::new();
    let mut buf: Vec<&str> = Vec::new();
    let mut n = 0;
    let mut flush = |buf: &mut Vec<&str>, cases: &mut Vec<(String, String)>| {
        let src = buf.join("\n");
        let src = src.trim();
        if !src.is_empty() {
            n += 1;
            cases.push((format!("case{n}"), src.to_string()));
        }
        buf.clear();
    };
    for line in text.lines() {
        if line.trim_end() == "#---" {
            flush(&mut buf, &mut cases);
        } else {
            buf.push(line);
        }
    }
    flush(&mut buf, &mut cases);
    cases
}

pub fn read_expected(text: &str) -> HashMap<String, String> {
    text.lines().filter_map(|l| l.split_once('\t')).map(|(a, b)| (a.to_string(), b.to_string())).collect()
}

pub fn read_deviations(text: &str) -> HashSet<String> {
    text.lines()
        .map(|l| l.split('#').next().unwrap().trim())
        .filter(|l| !l.is_empty())
        .map(|l| l.split_whitespace().next().unwrap().to_string())
        .collect()
}

pub struct Failure {
    pub name: String,
    pub src: String,
    pub expected: String,
    pub got: String,
}

pub struct Report {
    pub total: usize,
    pub passed: usize,
    pub skipped: usize,
    pub failures: Vec<Failure>,
}

pub fn j_sexpr(src: &str) -> String {
    match std::panic::catch_unwind(|| parse_toplevel(src)) {
        Ok(Ok(e)) => sexpr(&e),
        Ok(Err(_)) => "ERROR".into(),
        Err(_) => "PANIC".into(),
    }
}

pub fn check(cases: &[(String, String)], expected: &HashMap<String, String>, deviations: &HashSet<String>) -> Report {
    let mut r = Report { total: 0, passed: 0, skipped: 0, failures: Vec::new() };
    for (name, src) in cases {
        let Some(exp) = expected.get(name) else { continue };
        if deviations.contains(name) {
            r.skipped += 1;
            continue;
        }
        r.total += 1;
        let got = j_sexpr(src);
        if &got == exp {
            r.passed += 1;
        } else {
            r.failures.push(Failure { name: name.clone(), src: src.clone(), expected: exp.clone(), got });
        }
    }
    r
}
