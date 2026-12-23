//! File paths as text: `basename`, `dirname`, `joinpath`, `normpath`, `splitext`, `isabspath`
//! (`base.tuar` calls them through `_path`), and temporary directories.
use crate::builtins::no_method;
use crate::interp::{Interp, R};
use crate::value::{Sym, Value};

/// On Windows both separators are accepted; paths Tuar joins use `/`, which Windows takes too.
fn is_sep(c: char) -> bool {
    c == '/' || (cfg!(windows) && c == '\\')
}

/// The drive (`C:`) or share (`\\host\share`) a Windows path starts with, and the rest.
fn drive(p: &str) -> (&str, &str) {
    if cfg!(windows) {
        let b = p.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            return p.split_at(2);
        }
        if p.starts_with("\\\\") {
            let end = p[2..].match_indices(is_sep).nth(1).map_or(p.len(), |(i, _)| i + 2);
            return p.split_at(end);
        }
    }
    ("", p)
}

pub fn isabs(p: &str) -> bool {
    drive(p).1.starts_with(is_sep)
}

/// (dirname, basename)
fn split(p: &str) -> (String, String) {
    let (d, rest) = drive(p);
    match rest.rfind(is_sep) {
        None => (d.to_string(), rest.to_string()),
        Some(i) => {
            let dir = rest[..i].trim_end_matches(is_sep);
            let dir = if dir.is_empty() { &rest[..i + 1] } else { dir };
            (format!("{d}{dir}"), rest[i + 1..].to_string())
        }
    }
}

fn splitext(p: &str) -> (String, String) {
    let (_, base) = split(p);
    match base.rfind('.') {
        Some(i) if !base[..i].trim_start_matches('.').is_empty() => {
            let k = p.len() - (base.len() - i);
            (p[..k].to_string(), p[k..].to_string())
        }
        _ => (p.to_string(), String::new()),
    }
}

fn join(parts: &[String]) -> String {
    let mut out = String::new();
    for p in parts {
        if out.is_empty() || isabs(p) || !drive(p).0.is_empty() {
            out = p.clone();
        } else {
            if !out.ends_with(is_sep) {
                out.push('/');
            }
            out += p;
        }
    }
    out
}

fn normalize(p: &str) -> String {
    let (d, rest) = drive(p);
    let abs = rest.starts_with(is_sep);
    let sep = if cfg!(windows) { "\\" } else { "/" };
    let mut out: Vec<&str> = Vec::new();
    for c in rest.split(is_sep) {
        match c {
            "" | "." => {}
            ".." if out.last().is_some_and(|x| *x != "..") => {
                out.pop();
            }
            ".." if abs => {}
            c => out.push(c),
        }
    }
    let mut s = out.join(sep);
    let last = rest.rsplit(is_sep).next().unwrap_or("");
    if !s.is_empty() && matches!(last, "" | "." | "..") && !s.ends_with("..") && rest.contains(is_sep) {
        s += sep;
    }
    if abs {
        s.insert_str(0, sep);
    }
    if s.is_empty() {
        s.push('.');
    }
    format!("{d}{s}")
}

/// `_path(op, parts...)`
fn b_path(it: &mut Interp, a: &mut Vec<Value>, _: &[(Sym, Value)]) -> R {
    let parts: Option<Vec<String>> = a.iter().skip(1).map(|v| if let Value::Str(s) = v { Some(s.to_string()) } else { None }).collect();
    let (Some(Value::Sym(op)), Some(ps)) = (a.first().cloned(), parts) else { return Err(no_method(it, "joinpath", &a[1.min(a.len())..])) };
    let p = ps.first().map_or("", String::as_str);
    let pair = |(x, y): (String, String)| Value::tuple(vec![Value::str(&x), Value::str(&y)]);
    Ok(match &*op {
        "basename" => Value::str(&split(p).1),
        "dirname" => Value::str(&split(p).0),
        "splitdir" => pair(split(p)),
        "splitext" => pair(splitext(p)),
        "join" => Value::str(&join(&ps)),
        "norm" => Value::str(&normalize(p)),
        "isabs" => Value::Bool(isabs(p)),
        "isdir" => Value::Bool(std::path::Path::new(p).is_dir()),
        "mkpath" => match std::fs::create_dir_all(p) {
            Ok(()) => Value::str(p),
            Err(e) => return Err(it.err(format!("SystemError: mkdir \"{p}\": {e}"))),
        },
        "readdir" => {
            let list = std::fs::read_dir(if p.is_empty() { "." } else { p }).map_err(|e| it.err(format!("SystemError: unable to read directory \"{p}\": {e}")))?;
            let mut names: Vec<String> = list.flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
            names.sort();
            let n = names.len();
            Value::arr(crate::value::Array::from_values(names.iter().map(|s| Value::str(s)).collect(), vec![n]))
        }
        "mv" => match std::fs::rename(p, &ps[1]) {
            Ok(()) => Value::str(&ps[1]),
            Err(e) => return Err(it.err(format!("SystemError: mv \"{p}\" to \"{}\": {e}", ps[1]))),
        },
        "rmtree" => match std::fs::remove_dir_all(p) {
            Ok(()) => Value::Nothing,
            Err(e) => return Err(it.err(format!("SystemError: rm \"{p}\": {e}"))),
        },
        _ => return Err(it.err(format!("_path: unknown operation {op}"))),
    })
}

pub fn register(it: &mut Interp) {
    it.def_builtin("_path", b_path);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn as_julia() {
        // (path, normpath, basename, dirname) from Julia
        for (p, n, b, d) in [("a/b/../c", "a/c", "c", "a/b/.."), ("/a/./b//c/", "/a/b/c/", "", "/a/./b//c"), ("../x", "../x", "x", ".."), ("a/..", ".", "..", "a"), ("", ".", "", ""), ("/..", "/", "..", "/"), ("a/b/", "a/b/", "", "a/b")] {
            let n = if cfg!(windows) { n.replace('/', "\\") } else { n.to_string() };
            assert_eq!((normalize(p), split(p)), (n, (d.to_string(), b.to_string())), "{p}");
        }
        assert_eq!(splitext("a.b/c.tar.gz"), ("a.b/c.tar".into(), ".gz".into()));
        assert_eq!(splitext("a.b/.rc"), ("a.b/.rc".into(), "".into()));
        assert_eq!(join(&["a".into(), "b/".into(), "c".into()]), "a/b/c");
        assert_eq!(join(&["a".into(), "/b".into()]), "/b");
    }

    #[cfg(windows)]
    #[test]
    fn windows() {
        assert_eq!(normalize("C:\\a\\b/../c"), "C:\\a\\c");
        assert_eq!(split("C:\\a\\b.txt"), ("C:\\a".into(), "b.txt".into()));
        assert!(isabs("C:/x") && !isabs("x"));
        assert_eq!(join(&["C:\\a".into(), "b".into()]), "C:\\a/b");
    }
}
