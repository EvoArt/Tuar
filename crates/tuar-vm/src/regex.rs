//! Regular expressions: `r"..."` and `Regex`, `match`, `eachmatch`, and the regex methods of
//! `occursin`, `contains`, `startswith`, `endswith`, `findfirst`, `findall`, `count`, `replace`
//! and `split`. Julia uses PCRE; Tuar uses fancy-regex, which has the same Perl syntax including
//! backreferences and lookaround. The loops below follow Julia's (base/regex.jl,
//! base/strings/util.jl), so empty matches and indices come out the same. String indices are
//! byte indices, as in Julia.
//!
//! `Regex`, `RegexMatch` and `SubstitutionString` are structs in `stdlib/base.tuar`.
use crate::builtins::{Kw, kwarg, nargs, no_method};
use crate::host::uz;
use crate::interp::{Ctrl, Interp, R};
use crate::value::*;
use fancy_regex::Regex as Re;

type Captures<'s> = fancy_regex::Captures<'s, str>;
use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

thread_local! {
    static CACHE: RefCell<HashMap<(String, String), Rc<Re>>> = RefCell::new(HashMap::new());
}

fn struct_named<'a>(it: &Interp, v: &'a Value, name: &str) -> Option<&'a [Value]> {
    match v {
        Value::Struct(s) if &*it.types.structs[s.def as usize].name == name => Some(&s.fields),
        _ => None,
    }
}

/// The pattern and flags of a `Regex` value.
fn regex_of(it: &Interp, v: &Value) -> Option<(String, String)> {
    match struct_named(it, v, "Regex")? {
        [Value::Str(p), Value::Str(f)] => Some((p.to_string(), f.to_string())),
        _ => None,
    }
}

fn compile(it: &Interp, pattern: &str, flags: &str) -> Result<Rc<Re>, Ctrl> {
    let key = (pattern.to_string(), flags.to_string());
    if let Some(r) = CACHE.with(|c| c.borrow().get(&key).cloned()) {
        return Ok(r);
    }
    let mut src = String::new();
    let inline: String = flags.chars().filter(|c| "imsx".contains(*c)).collect();
    if !inline.is_empty() {
        src = format!("(?{inline})");
    }
    src.push_str(pattern);
    let re = Re::new(&src).map_err(|e| it.err(format!("PCRE compilation error: {e}")))?;
    let re = Rc::new(re);
    CACHE.with(|c| c.borrow_mut().insert(key, re.clone()));
    Ok(re)
}

fn re_arg(it: &Interp, v: &Value) -> Result<Option<Rc<Re>>, Ctrl> {
    match regex_of(it, v) {
        Some((p, f)) => compile(it, &p, &f).map(Some),
        None => Ok(None),
    }
}

/// The leftmost match at or after byte `pos` (0-based).
fn find_at<'s>(it: &Interp, re: &Re, s: &'s str, pos: usize) -> Result<Option<Captures<'s>>, Ctrl> {
    if pos > s.len() {
        return Ok(None);
    }
    re.captures_from_pos(s, pos).map_err(|e| it.err(format!("PCRE.exec error: {e}")))
}

/// Julia's `nextind(s, i)` for a 1-based byte index `i` (0 or a character's first byte).
fn nextind(s: &str, i: usize) -> usize {
    if i == 0 || i > s.len() {
        return i + 1;
    }
    i + s[i - 1..].chars().next().map_or(1, |c| c.len_utf8())
}

/// `lastindex(s)`: the 1-based index of the last character's first byte (0 when empty).
fn lastindex(s: &str) -> usize {
    s.char_indices().last().map_or(0, |(i, _)| i + 1)
}

/// The 1-based (first, last) of a match, as Julia's `findnext` gives it: `last` is the index of
/// the last character's first byte, `first - 1` when the match is empty.
fn span(s: &str, start: usize, end: usize) -> (usize, usize) {
    let last = s[start..end].char_indices().last().map_or(start, |(j, _)| start + j + 1);
    (start + 1, last)
}

fn range(first: usize, last: usize) -> Value {
    Value::Range(Rc::new(Range::int(first as i64, 1, last as i64)))
}

fn regex_match(it: &mut Interp, re_val: &Value, re: &Re, c: &Captures<'_>) -> Result<Value, Ctrl> {
    let m = c.get(0).unwrap();
    let n = re.captures_len() - 1;
    let mut caps = Vec::with_capacity(n);
    let mut offs = Vec::with_capacity(n);
    for i in 1..=n {
        match c.get(i) {
            Some(g) => {
                caps.push(Value::str(g.as_str()));
                offs.push(g.start() as i64 + 1);
            }
            None => {
                caps.push(Value::Nothing);
                offs.push(0);
            }
        }
    }
    it.load_stdlib_name("RegexMatch").map_err(|e| Ctrl::Err(Box::new(e)))?;
    let def = match it.global_value("RegexMatch") {
        Some(Value::Type(t)) => match **t {
            Type::Struct(id) => id,
            _ => return Err(it.err("internal error: RegexMatch")),
        },
        _ => return Err(it.err("internal error: RegexMatch")),
    };
    let fields = vec![Value::str(m.as_str()), Value::arr(Array::vec_any(caps)), Value::Int(m.start() as i64 + 1), Value::arr(Array::vec_i64(offs)), re_val.clone()];
    Ok(Value::Struct(Rc::new(StructVal { def, fields })))
}

fn str_of<'a>(v: &'a Value) -> Option<&'a str> {
    match v {
        Value::Str(s) => Some(s),
        _ => None,
    }
}

fn flag(it: &Interp, kw: Kw, name: &str) -> Result<bool, Ctrl> {
    match kwarg(kw, name) {
        None => Ok(false),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(it.err(format!("TypeError: keyword argument `{name}` must be a Bool"))),
    }
}

/// `_regex_check(pattern, flags)`: compile now, so a bad pattern fails where it is written.
fn b_check(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "Regex", a, 2, 2)?;
    let (Some(p), Some(f)) = (str_of(&a[0]), str_of(&a[1])) else { return Err(no_method(it, "Regex", a)) };
    if let Some(c) = f.chars().find(|c| !"imsxa".contains(*c)) {
        return Err(it.err(format!("unknown regex flag: {c}")));
    }
    compile(it, p, f)?;
    Ok(Value::Nothing)
}

/// `_regex_show(r)`: `r"..."` with the flags, as Julia shows it.
fn b_show(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some((p, f)) = a.first().and_then(|v| regex_of(it, v)) else { return Err(no_method(it, "show", a)) };
    let mut out = String::from("r\"");
    // Julia's `escape_raw_string`: a quote and the backslashes before it are escaped
    let mut slashes = 0;
    for c in p.chars() {
        match c {
            '\\' => slashes += 1,
            '"' => {
                out.push_str(&"\\".repeat(2 * slashes + 1));
                slashes = 0;
            }
            _ => {
                out.push_str(&"\\".repeat(slashes));
                slashes = 0;
            }
        }
        if c != '\\' {
            out.push(c);
        }
    }
    out.push_str(&"\\".repeat(2 * slashes));
    out.push('"');
    for c in ['i', 'm', 's', 'x', 'a'] {
        if f.contains(c) {
            out.push(c);
        }
    }
    Ok(Value::str(&out))
}

/// `_regex_names(r)`: each capture group's name, or `nothing`.
fn b_names(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let Some(re) = re_arg(it, &a[0])? else { return Err(no_method(it, "keys", a)) };
    let names: Vec<Value> = re.capture_names().skip(1).map(|n| n.map_or(Value::Nothing, Value::str)).collect();
    Ok(Value::arr(Array::vec_any(names)))
}

/// `match(r, s[, i])`
fn b_match(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "match", a, 2, 3)?;
    let (Some(re), Some(s)) = (re_arg(it, &a[0])?, str_of(&a[1]).map(String::from)) else { return Err(no_method(it, "match", a)) };
    let i = match a.get(2) {
        Some(v) => crate::builtins::to_i64(it, v)?,
        None => 1,
    };
    if i < 1 || uz(i) > s.len() + 1 {
        return Err(it.err(format!("BoundsError: attempt to access {}-codeunit String at index [{i}]", s.len())));
    }
    match find_at(it, &re, &s, uz(i) - 1)? {
        Some(c) => regex_match(it, &a[0], &re, &c),
        None => Ok(Value::Nothing),
    }
}

/// `eachmatch(r, s; overlap = false)`: the matches, as a vector (Julia: a lazy iterator).
fn b_eachmatch(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "eachmatch", a, 2, 2)?;
    let (Some(re), Some(s)) = (re_arg(it, &a[0])?, str_of(&a[1]).map(String::from)) else { return Err(no_method(it, "eachmatch", a)) };
    let overlap = flag(it, kw, "overlap")?;
    let mut out = Vec::new();
    let (mut offset, mut prevempty) = (1usize, false);
    loop {
        let found = find_at(it, &re, &s, offset - 1)?;
        // after an empty match, Julia asks for a non-empty match starting right there
        let found = match found {
            Some(c) if prevempty && !(c.get(0).unwrap().start() == offset - 1 && !c.get(0).unwrap().as_str().is_empty()) => None,
            f => f,
        };
        let Some(c) = found else {
            if prevempty && offset <= s.len() {
                offset = nextind(&s, offset);
                prevempty = false;
                continue;
            }
            break;
        };
        let m = c.get(0).unwrap();
        let (start, empty) = (m.start() + 1, m.as_str().is_empty());
        offset = if overlap {
            if empty { start } else { nextind(&s, start) }
        } else {
            start + m.as_str().len()
        };
        prevempty = empty;
        out.push(regex_match(it, &a[0], &re, &c)?);
    }
    let n = out.len();
    Ok(Value::arr(Array::from_values(out, vec![n])))
}

/// Julia's `findnext(r, s, i)`, as 1-based (first, last), with the match.
fn findnext<'s>(it: &Interp, re: &Re, s: &'s str, i: usize) -> Result<Option<((usize, usize), Captures<'s>)>, Ctrl> {
    Ok(find_at(it, re, s, i - 1)?.map(|c| {
        let m = c.get(0).unwrap();
        (span(s, m.start(), m.end()), c)
    }))
}

/// The matches `findall` and `count` see.
fn all_spans(it: &Interp, re: &Re, s: &str, overlap: bool) -> Result<Vec<(usize, usize)>, Ctrl> {
    let mut out = Vec::new();
    let (mut i, e) = (1, lastindex(s));
    while let Some((r, _)) = findnext(it, re, s, i)? {
        out.push(r);
        let j = if overlap || r.1 < r.0 { r.0 } else { r.1 };
        if j > e {
            break;
        }
        i = nextind(s, j);
    }
    Ok(out)
}

/// The replacement text for one match.
fn replacement(it: &mut Interp, repl: &Value, re: &Re, c: &Captures<'_>) -> Result<String, Ctrl> {
    let m = c.get(0).unwrap().as_str();
    if let Some([Value::Str(t)]) = struct_named(it, repl, "SubstitutionString") {
        return substitute(it, t, re, c);
    }
    match repl {
        Value::Str(t) => Ok(t.to_string()),
        Value::Char(ch) => Ok(ch.to_string()),
        f => {
            let v = it.call_value(&f.clone(), &mut vec![Value::str(m)], &[])?;
            crate::builtins::print_string(it, &v)
        }
    }
}

/// `s"..."`: `\0`..`\99` and `\g<n>`/`\g<name>` are groups, `\\` a backslash.
fn substitute(it: &Interp, t: &str, re: &Re, c: &Captures<'_>) -> Result<String, Ctrl> {
    let bad = || it.err(format!("Bad replacement string: {t}"));
    let mut out = String::new();
    let cs: Vec<char> = t.chars().collect();
    let mut i = 0;
    let group = |out: &mut String, g: usize| {
        if let Some(m) = c.get(g) {
            out.push_str(m.as_str());
        }
    };
    while i < cs.len() {
        if cs[i] != '\\' {
            out.push(cs[i]);
            i += 1;
            continue;
        }
        let Some(&n) = cs.get(i + 1) else { return Err(bad()) };
        match n {
            '\\' => {
                out.push('\\');
                i += 2;
            }
            '0'..='9' => {
                let mut g = 0usize;
                i += 1;
                while i < cs.len() && cs[i].is_ascii_digit() {
                    g = 10 * g + cs[i].to_digit(10).unwrap() as usize;
                    i += 1;
                }
                group(&mut out, g);
            }
            'g' => {
                if cs.get(i + 2) != Some(&'<') {
                    return Err(bad());
                }
                let close = cs[i + 3..].iter().position(|&x| x == '>').ok_or_else(bad)? + i + 3;
                let name: String = cs[i + 3..close].iter().collect();
                let g = if !name.is_empty() && name.chars().all(|x| x.is_ascii_digit()) {
                    name.parse().unwrap()
                } else {
                    match re.capture_names().position(|x| x == Some(name.as_str())) {
                        Some(g) => g,
                        None => return Err(it.err(format!("Group {name} not found in regex"))),
                    }
                };
                group(&mut out, g);
                i = close + 1;
            }
            'n' | 't' | 'r' | '"' | '\'' => {
                out.push(match n {
                    'n' => '\n',
                    't' => '\t',
                    'r' => '\r',
                    x => x,
                });
                i += 2;
            }
            _ => return Err(bad()),
        }
    }
    Ok(out)
}

/// `replace(s, r => repl; count)`, Julia's loop for one pattern.
fn replace(it: &mut Interp, s: &str, re: &Re, repl: &Value, count: usize) -> Result<String, Ctrl> {
    if count == 0 {
        return Ok(s.to_string());
    }
    let e1 = s.len() + 1;
    let none = || ((e1 + 1, 0), None);
    let mut r = match findnext(it, re, s, 1)? {
        Some((r, c)) => (r, Some(c)),
        None => none(),
    };
    if r.0.0 > e1 {
        return Ok(s.to_string());
    }
    let mut out = String::new();
    let (mut i, a, mut n) = (1usize, 1usize, 1usize);
    loop {
        let (j, mut k) = r.0;
        if j > e1 {
            break;
        }
        if i == a || i <= k {
            out.push_str(&s[i - 1..j - 1]);
            out.push_str(&replacement(it, repl, re, r.1.as_ref().unwrap())?);
        }
        if k < j {
            i = j;
            if j == e1 {
                break;
            }
            k = nextind(s, j);
        } else {
            k = nextind(s, k);
            i = k;
        }
        if n == count {
            break;
        }
        if r.0.0 < k {
            r = match findnext(it, re, s, k)? {
                Some((r, c)) => (r, Some(c)),
                None => none(),
            };
        }
        n += 1;
    }
    if i <= s.len() {
        out.push_str(&s[i - 1..]);
    }
    Ok(out)
}

/// `split(s, r; limit, keepempty)`, Julia's `SplitIterator`.
fn split(it: &Interp, s: &str, re: &Re, limit: i64, keepempty: bool) -> Result<Vec<Value>, Ctrl> {
    let len = s.len();
    let mut out = Vec::new();
    let (mut i, mut k, mut n) = (1usize, 1usize, 0i64);
    'outer: loop {
        if i - 1 > len {
            break;
        }
        let mut r = findnext(it, re, s, k)?.map(|x| x.0);
        while let Some((j, last)) = r {
            if n == limit - 1 || j > len {
                break;
            }
            let k1 = nextind(s, last);
            let k2 = if k1 <= j { nextind(s, j) } else { k1 };
            if i < k1 {
                if keepempty || i < j {
                    out.push(Value::str(&s[i - 1..j - 1]));
                    (i, k, n) = (k1, k2, n + 1);
                    continue 'outer;
                }
                i = k1;
            }
            k = k2;
            r = findnext(it, re, s, k)?.map(|x| x.0);
        }
        if !(keepempty || i <= len) {
            break;
        }
        out.push(Value::str(if i <= len { &s[i - 1..] } else { "" }));
        (i, n) = (len + 2, n + 1);
    }
    Ok(out)
}

/// The regex methods of string builtins: `Some(result)` when an argument is a `Regex`.
pub fn string_fn(it: &mut Interp, name: &str, a: &[Value], kw: Kw) -> Option<R> {
    let ri = match name {
        "occursin" | "findfirst" | "findall" | "count" => 0,
        "contains" | "startswith" | "endswith" | "split" => 1,
        "replace" => {
            let Some(Value::Pair(p)) = a.get(1) else { return None };
            regex_of(it, &p.0)?;
            return Some(replace_call(it, a, kw));
        }
        _ => return None,
    };
    let (p, f) = regex_of(it, a.get(ri)?)?;
    let s = str_of(a.get(1 - ri)?)?.to_string();
    Some(regex_call(it, name, &p, &f, &s, kw))
}

fn regex_call(it: &mut Interp, name: &str, p: &str, f: &str, s: &str, kw: Kw) -> R {
    let re = compile(it, p, f)?;
    match name {
        "occursin" | "contains" => Ok(Value::Bool(find_at(it, &re, s, 0)?.is_some())),
        "startswith" | "endswith" => {
            let pat = if name == "startswith" { format!("\\A(?:{p})") } else { format!("(?:{p})\\z") };
            let re = compile(it, &pat, f)?;
            Ok(Value::Bool(find_at(it, &re, s, 0)?.is_some()))
        }
        "findfirst" => Ok(findnext(it, &re, s, 1)?.map_or(Value::Nothing, |((a, b), _)| range(a, b))),
        "findall" => {
            let v: Vec<Value> = all_spans(it, &re, s, flag(it, kw, "overlap")?)?.into_iter().map(|(a, b)| range(a, b)).collect();
            let n = v.len();
            Ok(Value::arr(Array::from_values(v, vec![n])))
        }
        "count" => Ok(Value::Int(all_spans(it, &re, s, flag(it, kw, "overlap")?)?.len() as i64)),
        "split" => {
            let limit = match kwarg(kw, "limit") {
                Some(v) => crate::builtins::to_i64(it, v)?,
                None => 0,
            };
            let keepempty = match kwarg(kw, "keepempty") {
                Some(Value::Bool(b)) => *b,
                _ => true,
            };
            let v = split(it, s, &re, limit, keepempty)?;
            let n = v.len();
            Ok(Value::arr(Array::from_values(v, vec![n])))
        }
        _ => unreachable!(),
    }
}

fn replace_call(it: &mut Interp, a: &[Value], kw: Kw) -> R {
    if a.len() != 2 {
        return Err(it.err("replace with a Regex takes one pattern => replacement pair"));
    }
    let Some(s) = str_of(&a[0]).map(String::from) else { return Err(no_method(it, "replace", a)) };
    let Value::Pair(p) = &a[1] else { unreachable!() };
    let (pat, f) = regex_of(it, &p.0).unwrap();
    let re = compile(it, &pat, &f)?;
    let count = match kwarg(kw, "count") {
        Some(n) => uz(crate::builtins::to_i64(it, n)?.max(0)),
        None => usize::MAX,
    };
    let repl = p.1.clone();
    Ok(Value::str(&replace(it, &s, &re, &repl, count)?))
}

pub fn register(it: &mut Interp) {
    for (name, f) in [
        ("_regex_check", b_check as crate::interp::Builtin),
        ("_regex_show", b_show),
        ("_regex_names", b_names),
        ("match", b_match),
        ("eachmatch", b_eachmatch),
    ] {
        it.def_builtin(name, f);
    }
}
