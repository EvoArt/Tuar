//! Tables: CSV reading and writing, and the text layouts of DataFrames.jl tables and StatsBase's
//! coefficient tables. The `DataFrame` type itself is Tuar code (`stdlib/dataframes.tuar`): column
//! names, columns (plain vectors) and, per column, `nothing` or a missing mask (a `Vector{Bool}`,
//! `true` where the value is missing), as Arrow stores a validity bitmap next to the values.
use crate::builtins::{Kw, is_io, kwarg, nargs, read_text_file};
use crate::interp::{Interp, R};
use crate::value::*;
use tuar_syntax::fmt::{fmt_float, fmt_float_compact};
use std::rc::Rc;

// ----------------------------------------------------------------------------- CSV reading

/// One field: its text and whether it was quoted (a quoted empty field is a string, not missing).
struct Field {
    text: String,
    quoted: bool,
}

/// Split CSV text into rows of fields. Quotes (`"`) may enclose delimiters and newlines; `""`
/// inside quotes is a quote. Empty lines are skipped (as CSV.jl does).
fn split_csv(src: &str, delim: char) -> Result<Vec<Vec<Field>>, usize> {
    let mut rows = Vec::new();
    let mut row: Vec<Field> = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut in_q = false;
    let mut chars = src.chars().peekable();
    let mut line_has = false;
    while let Some(c) = chars.next() {
        if in_q {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur.push('"');
                } else {
                    in_q = false;
                }
            } else {
                cur.push(c);
            }
            continue;
        }
        match c {
            '"' => {
                in_q = true;
                quoted = true;
                line_has = true;
            }
            c if c == delim => {
                row.push(Field { text: std::mem::take(&mut cur), quoted });
                quoted = false;
                line_has = true;
            }
            '\r' if chars.peek() == Some(&'\n') => {}
            '\n' | '\r' => {
                if line_has || !cur.is_empty() {
                    row.push(Field { text: std::mem::take(&mut cur), quoted });
                    rows.push(std::mem::take(&mut row));
                }
                quoted = false;
                line_has = false;
            }
            c => {
                cur.push(c);
                line_has = true;
            }
        }
    }
    if in_q {
        return Err(rows.len() + 1);
    }
    if line_has || !cur.is_empty() {
        row.push(Field { text: cur, quoted });
        rows.push(row);
    }
    Ok(rows)
}

fn parse_int(s: &str) -> Option<i64> {
    let t = s.trim();
    let digits = t.strip_prefix(['-', '+']).unwrap_or(t);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse().ok()
}

fn parse_float(s: &str) -> Option<f64> {
    let t = s.trim();
    match t {
        "NaN" | "+NaN" | "-NaN" => return Some(f64::NAN),
        "Inf" | "+Inf" => return Some(f64::INFINITY),
        "-Inf" => return Some(f64::NEG_INFINITY),
        _ => {}
    }
    // digits, sign, point and exponent only (Rust would also take "inf", "infinity", "nan")
    if t.is_empty() || !t.bytes().all(|b| b.is_ascii_digit() || matches!(b, b'+' | b'-' | b'.' | b'e' | b'E')) || !t.bytes().any(|b| b.is_ascii_digit()) {
        return None;
    }
    t.parse().ok()
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.trim() {
        "true" | "TRUE" | "True" => Some(true),
        "false" | "FALSE" | "False" => Some(false),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum ColKind {
    Int,
    Float,
    Bool,
    Str,
}

/// The text a CSV source names: a file path, or an `IOBuffer`'s contents.
fn csv_source(it: &Interp, name: &str, v: &Value) -> Result<(String, String), crate::interp::Ctrl> {
    match v {
        Value::Str(path) => return Ok((read_text_file(it, name, path)?, format!("{path:?}"))),
        Value::MStruct(s) if is_io(it, v) => {
            if let Some(Value::Str(data)) = s.borrow().fields.first() {
                return Ok((data.to_string(), "IOBuffer".into()));
            }
        }
        _ => {}
    }
    Err(it.err(format!("{name}: expected a file path or IOBuffer, got {}. Wrap inline CSV text in IOBuffer(text).", it.type_name_of(v))))
}

fn delim_of(it: &Interp, name: &str, kw: Kw) -> Result<char, crate::interp::Ctrl> {
    match kwarg(kw, "delim") {
        None => Ok(','),
        Some(Value::Char(c)) => Ok(*c),
        Some(Value::Str(s)) if s.chars().count() == 1 => Ok(s.chars().next().unwrap()),
        Some(_) => Err(it.err(format!("{name}: `delim` must be a single character, for example `delim = ';'`."))),
    }
}

/// `_csv_read(source, name; delim = ',', missingstring = "", header = true)`: (names, columns, missing
/// masks). Column types are inferred as CSV.jl does: Int64, else Float64, else Bool, else String.
fn b_csv_read(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    nargs(it, "_csv_read", a, 2, 2)?;
    let name = match &a[1] {
        Value::Str(name) => name.as_ref(),
        _ => "CSV.read",
    };
    if let Some((key, _)) = kw.iter().find(|(key, _)| !matches!(&**key, "delim" | "missingstring" | "header")) {
        return Err(it.err(format!("{name}: unknown keyword `{key}`. Supported keywords are `delim`, `missingstring`, and `header`.")));
    }
    let delim = delim_of(it, name, kw)?;
    let missingstring = match kwarg(kw, "missingstring") {
        None => "",
        Some(Value::Str(s)) => s.as_ref(),
        Some(v) => return Err(it.err(format!("{name}: `missingstring` must be a string, got {}.", it.type_name_of(v)))),
    };
    let header = match kwarg(kw, "header") {
        None | Some(Value::Int(1)) => true,
        Some(Value::Bool(header)) => *header,
        Some(_) => return Err(it.err(format!("{name}: use `header = true` for column names or `header = false` if the file has no header."))),
    };
    let (src, source) = csv_source(it, name, &a[0])?;
    let mut rows = split_csv(&src, delim).map_err(|record| {
        it.err(format!("{name}: unterminated quoted field in record {record} of {source}. Close the field with a double quote."))
    })?;
    let names: Vec<String> = if header && !rows.is_empty() {
        rows.remove(0).into_iter().map(|f| f.text).collect()
    } else {
        let n = rows.first().map_or(0, |r| r.len());
        (1..=n).map(|i| format!("Column{i}")).collect()
    };
    let ncol = names.len();
    for (i, r) in rows.iter().enumerate() {
        if r.len() > ncol {
            let record = i + 1 + usize::from(header);
            let first = if header { "the header" } else { "the first record" };
            return Err(it.err(format!("{name}: record {record} of {source} has {} fields. Expected {ncol} from {first} with `delim = {delim:?}`. Check the delimiter and quote fields that contain it.", r.len())));
        }
    }
    let nrow = rows.len();
    let is_missing = |r: &Vec<Field>, j: usize| match r.get(j) {
        None => true,
        Some(f) => !f.quoted && f.text == missingstring,
    };
    let mut cols = Vec::with_capacity(ncol);
    let mut masks = Vec::with_capacity(ncol);
    for j in 0..ncol {
        let mut kind: Option<ColKind> = None;
        let mut any_missing = false;
        for r in &rows {
            if is_missing(r, j) {
                any_missing = true;
                continue;
            }
            let f = &r[j];
            let k = if f.quoted {
                ColKind::Str
            } else if parse_int(&f.text).is_some() {
                ColKind::Int
            } else if parse_float(&f.text).is_some() {
                ColKind::Float
            } else if parse_bool(&f.text).is_some() {
                ColKind::Bool
            } else {
                ColKind::Str
            };
            kind = Some(match (kind, k) {
                (None, k) => k,
                (Some(a), b) if a == b => a,
                (Some(ColKind::Int), ColKind::Float) | (Some(ColKind::Float), ColKind::Int) => ColKind::Float,
                _ => ColKind::Str,
            });
        }
        fn field_at(r: &[Field], j: usize) -> &str {
            r.get(j).map(|f| f.text.as_str()).unwrap_or("")
        }
        let miss: Vec<bool> = rows.iter().map(|r| is_missing(r, j)).collect();
        let data = match kind {
            Some(ColKind::Int) => ArrData::I64(rows.iter().zip(&miss).map(|(r, m)| if *m { 0 } else { parse_int(field_at(r, j)).unwrap() }).collect()),
            Some(ColKind::Float) => ArrData::F64(rows.iter().zip(&miss).map(|(r, m)| if *m { 0.0 } else { parse_float(field_at(r, j)).unwrap() }).collect()),
            Some(ColKind::Bool) => ArrData::Bool(rows.iter().zip(&miss).map(|(r, m)| !*m && parse_bool(field_at(r, j)).unwrap()).collect()),
            Some(ColKind::Str) => ArrData::Any(rows.iter().zip(&miss).map(|(r, m)| if *m { Value::Nothing } else { Value::str(field_at(r, j)) }).collect::<Vec<_>>().into()),
            // no values at all
            None => ArrData::Any(vec![Value::Nothing; nrow].into()),
        };
        cols.push(Value::arr(Array { dims: vec![nrow], data }));
        masks.push(if any_missing { Value::arr(Array { dims: vec![nrow], data: ArrData::Bool(miss) }) } else { Value::Nothing });
    }
    let names = names.iter().map(|n| Value::Sym(Rc::from(n.as_str()))).collect();
    Ok(Value::tuple(vec![Value::arr(Array::vec_any(names)), Value::arr(Array::vec_any(cols)), Value::arr(Array::vec_any(masks))]))
}

// ----------------------------------------------------------------------------- CSV writing

/// A value as CSV.jl writes it (strings quoted only when they must be).
fn csv_cell(v: &Value, delim: char) -> String {
    match v {
        Value::Float(x) => fmt_float(*x),
        Value::Int(i) => i.to_string(),
        Value::Bool(b) => b.to_string(),
        Value::Nothing => String::new(),
        Value::Str(s) => {
            if s.contains(delim) || s.contains('"') || s.contains('\n') || s.contains('\r') {
                format!("\"{}\"", s.replace('"', "\"\""))
            } else {
                s.to_string()
            }
        }
        Value::Sym(s) => s.to_string(),
        Value::Char(c) => c.to_string(),
        other => crate::value::repr_plain(other),
    }
}

/// Items of a `Vector{Any}` argument.
fn items(it: &mut Interp, v: &Value, what: &str) -> Result<Vec<Value>, crate::interp::Ctrl> {
    match v {
        Value::Arr(a) => Ok(a.to_values()),
        Value::Tuple(t) => Ok(t.to_vec()),
        _ => Err(it.err(format!("{what}: expected a vector"))),
    }
}

fn masked(mask: &Value, i: usize) -> bool {
    match mask {
        Value::Arr(a) => matches!(a.get(i), Value::Bool(true)),
        _ => false,
    }
}

/// `_csv_write(path, names, columns, masks; delim = ',')`: the path.
fn b_csv_write(it: &mut Interp, a: &mut Vec<Value>, kw: Kw) -> R {
    let delim = delim_of(it, "CSV.write", kw)?;
    let Value::Str(path) = &a[0] else { return Err(it.err("CSV.write: expected a file name")) };
    let path = path.clone();
    let names = items(it, &a[1], "CSV.write")?;
    let cols = items(it, &a[2], "CSV.write")?;
    let masks = items(it, &a[3], "CSV.write")?;
    let d = delim.to_string();
    let mut out = String::new();
    let name_text = |n: &Value| if let Value::Sym(s) = n { s.to_string() } else { crate::value::repr_plain(n) };
    out.push_str(&names.iter().map(|n| csv_cell(&Value::str(&name_text(n)), delim)).collect::<Vec<_>>().join(&d));
    out.push('\n');
    let cols: Vec<Rc<Array>> = cols.iter().filter_map(|c| if let Value::Arr(a) = c { Some(a.clone()) } else { None }).collect();
    let nrow = cols.first().map_or(0, |c| c.len());
    for i in 0..nrow {
        let cells: Vec<String> = cols.iter().zip(&masks).map(|(c, m)| if masked(m, i) { String::new() } else { csv_cell(&c.get(i), delim) }).collect();
        out.push_str(&cells.join(&d));
        out.push('\n');
    }
    std::fs::write(&*path, out).map_err(|e| it.err(format!("SystemError: writing \"{path}\": {e}")))?;
    Ok(Value::Str(path))
}

// ----------------------------------------------------------------------------- display

/// Base's `alignment` split of a number's text: (before the point or exponent, the rest).
fn split_align(s: &str) -> (usize, usize) {
    let cut = s.find(['.', 'e', 'E', 'f', 'F']).unwrap_or(s.len());
    (s[..cut].chars().count(), s[cut..].chars().count())
}

/// Element type name of a column as DataFrames shows it (`?`: has missing values).
fn col_type(c: &Array, has_missing: bool) -> String {
    let t = match &c.data {
        ArrData::F64(_) => "Float64",
        ArrData::I64(_) => "Int64",
        ArrData::Bool(_) => "Bool",
        ArrData::Any(vs) => {
            if !vs.is_empty() && vs.iter().all(|v| matches!(v, Value::Str(_) | Value::Nothing)) && vs.iter().any(|v| matches!(v, Value::Str(_))) {
                "String"
            } else if vs.is_empty() || !vs.iter().all(|v| matches!(v, Value::Nothing)) {
                "Any"
            } else {
                "Missing"
            }
        }
        ArrData::Gpu(_) => unreachable!("an array on the GPU"),
    };
    if has_missing && t != "Any" && t != "Missing" { format!("{t}?") } else { t.to_string() }
}

/// DataFrames truncates cell text to 32 characters.
fn truncate_cell(s: String) -> String {
    if s.chars().count() > 32 { s.chars().take(31).chain(std::iter::once('…')).collect() } else { s }
}

/// `_df_show(names, columns, masks)`: the text DataFrames.jl prints for a data frame
/// (`show(io, MIME"text/plain"(), df)`), all rows and columns.
fn b_df_show(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let names: Vec<String> = items(it, &a[0], "show")?.iter().map(|v| if let Value::Sym(s) = v { s.to_string() } else { crate::value::repr_plain(v) }).collect();
    let cols: Vec<Rc<Array>> = items(it, &a[1], "show")?.into_iter().filter_map(|c| if let Value::Arr(a) = c { Some(a) } else { None }).collect();
    let masks = items(it, &a[2], "show")?;
    let ncol = cols.len();
    let nrow = cols.first().map_or(0, |c| c.len());
    let mut out = format!("{nrow}×{ncol} DataFrame");
    if ncol == 0 {
        return Ok(Value::str(&out));
    }
    // per column: cell texts, alignment and width
    enum Align {
        Left,
        Right,
        Point(usize, usize),
    }
    let mut cells: Vec<Vec<(String, Align)>> = Vec::with_capacity(ncol);
    let mut widths = Vec::with_capacity(ncol);
    let mut types = Vec::with_capacity(ncol);
    for (j, c) in cols.iter().enumerate() {
        let m = masks.get(j).cloned().unwrap_or(Value::Nothing);
        let has_missing = (0..nrow).any(|i| masked(&m, i));
        let float = matches!(c.data, ArrData::F64(_));
        let mut col = Vec::with_capacity(nrow);
        for i in 0..nrow {
            if masked(&m, i) {
                // as Base's `alignment`: in a number column `missing` is an integer part
                let a = match c.data {
                    ArrData::F64(_) => Align::Point(7, 0),
                    ArrData::I64(_) | ArrData::Bool(_) => Align::Right,
                    ArrData::Any(_) => Align::Left,
                    ArrData::Gpu(_) => unreachable!("an array on the GPU"),
                };
                col.push(("missing".to_string(), a));
                continue;
            }
            col.push(match c.get(i) {
                Value::Float(x) => {
                    let s = fmt_float_compact(x);
                    let (l, r) = split_align(&s);
                    (s, if float { Align::Point(l, r) } else { Align::Right })
                }
                Value::Int(x) => (x.to_string(), Align::Right),
                Value::Bool(b) => (b.to_string(), Align::Right),
                Value::Str(s) => (truncate_cell(s.to_string()), Align::Left),
                Value::Nothing => ("missing".to_string(), Align::Left),
                v => (truncate_cell(it.types.show(&v)), Align::Left),
            });
        }
        // floats: aligned on the point, then right-aligned as a block
        let (ml, mr) = col.iter().fold((0, 0), |(l, r), (_, a)| match a {
            Align::Point(x, y) => (l.max(*x), r.max(*y)),
            _ => (l, r),
        });
        let t = col_type(c, has_missing);
        let w = col.iter().map(|(s, _)| s.chars().count()).max().unwrap_or(0).max(ml + mr).max(names[j].chars().count()).max(t.chars().count());
        for (s, a) in col.iter_mut() {
            if let Align::Point(l, r) = a {
                *s = format!("{}{s}{}", " ".repeat(ml - *l), " ".repeat(mr - *r));
                *a = Align::Right;
            }
        }
        cells.push(col);
        widths.push(w);
        types.push(t);
    }
    let rw = nrow.to_string().len().max(3);
    let pad = |s: &str, w: usize, left: bool| {
        let n = w.saturating_sub(s.chars().count());
        if left { format!("{s}{}", " ".repeat(n)) } else { format!("{}{s}", " ".repeat(n)) }
    };
    let line = |lead: String, parts: Vec<String>| {
        let mut s = lead;
        s.push_str(&parts.join("  "));
        s.trim_end().to_string()
    };
    out.push('\n');
    out.push_str(&line(format!(" {} │ ", pad("Row", rw, false)), names.iter().zip(&widths).map(|(n, w)| pad(n, *w, true)).collect()));
    out.push('\n');
    out.push_str(&line(format!(" {} │ ", " ".repeat(rw)), types.iter().zip(&widths).map(|(t, w)| pad(t, *w, true)).collect()));
    out.push('\n');
    let total: usize = widths.iter().sum::<usize>() + 2 * ncol;
    out.push_str(&format!("{}{}{}", "─".repeat(rw + 2), if nrow == 0 { "┴" } else { "┼" }, "─".repeat(total)));
    for i in 0..nrow {
        out.push('\n');
        let parts = cells.iter().zip(&widths).map(|(c, w)| pad(&c[i].0, *w, matches!(c[i].1, Align::Left))).collect();
        out.push_str(&line(format!(" {} │ ", pad(&(i + 1).to_string(), rw, false)), parts));
    }
    Ok(Value::str(&out))
}

/// StatsBase's `PValue` text.
fn pvalue_text(v: f64) -> String {
    if v.is_nan() {
        "NaN".into()
    } else if v >= 1e-4 {
        format!("{v:.4}")
    } else {
        let l = crate::jmath::log10(v);
        let e = if l.is_finite() { (next_up(l)).max(-99.0).ceil() as i64 } else { -99 };
        format!("<1e{}{:02}", if e < 0 { "-" } else { "" }, e.abs())
    }
}

fn next_up(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    let b = x.to_bits();
    f64::from_bits(if x == 0.0 {
        1
    } else if x > 0.0 {
        b + 1
    } else {
        b - 1
    })
}

/// `_coeftable_show(rownames, colnames, columns, pvalcol, teststatcol)`: the text of StatsBase's
/// `show(io, MIME"text/plain"(), ::CoefTable)` (Base's `print_matrix` alignment, compact numbers,
/// test statistics with 2 decimals, p-values as `PValue`).
fn b_coeftable_show(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    let rownms: Vec<String> = items(it, &a[0], "coeftable")?.iter().map(plain_str).collect();
    let colnms: Vec<String> = items(it, &a[1], "coeftable")?.iter().map(plain_str).collect();
    let cols = items(it, &a[2], "coeftable")?;
    let pcol = a[3].as_i64().unwrap_or(0);
    let tcol = a[4].as_i64().unwrap_or(0);
    let nr = rownms.len();
    // cells (text, left part, right part) by column; column 0: row names
    let mut mat: Vec<Vec<(String, usize, usize)>> = vec![rownms.iter().map(|s| (s.clone(), 0, s.chars().count())).collect()];
    for (j, c) in cols.iter().enumerate() {
        let vals = items(it, c, "coeftable")?;
        let k = j as i64 + 1;
        mat.push(
            vals.iter()
                .map(|v| {
                    let x = v.as_f64().unwrap_or(f64::NAN);
                    if k == pcol {
                        let s = pvalue_text(x);
                        let n = s.chars().count();
                        (s, 0, n)
                    } else if k == tcol {
                        let s = format!("{x:.2}");
                        let (l, r) = split_align(&s);
                        (s, l, r)
                    } else {
                        let s = match v {
                            Value::Int(i) => i.to_string(),
                            _ => fmt_float_compact(x),
                        };
                        let (l, r) = if matches!(v, Value::Int(_)) { (s.len(), 0) } else { split_align(&s) };
                        (s, l, r)
                    }
                })
                .collect(),
        );
    }
    let mut al: Vec<(usize, usize)> = mat.iter().map(|c| c.iter().fold((0, 0), |(l, r), (_, x, y)| (l.max(*x), r.max(*y)))).collect();
    for (j, a) in al.iter_mut().enumerate() {
        let nw = if j == 0 { 0 } else { colnms.get(j - 1).map_or(0, |s| s.chars().count()) };
        if nw > a.0 + a.1 {
            a.0 += nw - (a.0 + a.1);
        }
    }
    let tot: usize = al.iter().map(|(l, r)| l + r).sum::<usize>() + 2 * (al.len() - 1);
    let dash = "─".repeat(tot);
    let mut out = format!("{dash}\n{}", " ".repeat(al[0].0 + al[0].1));
    for (j, n) in colnms.iter().enumerate() {
        let w = al[j + 1].0 + al[j + 1].1;
        out.push_str(&format!("  {}{n}", " ".repeat(w.saturating_sub(n.chars().count()))));
    }
    out.push_str(&format!("\n{dash}\n"));
    for i in 0..nr {
        let last = mat.len() - 1;
        for (k, c) in mat.iter().enumerate() {
            let (s, l, r) = &c[i];
            out.push_str(&" ".repeat(al[k].0 - l));
            out.push_str(s);
            if k != last {
                out.push_str(&" ".repeat(al[k].1 - r));
                out.push_str("  ");
            }
        }
        if i + 1 != nr {
            out.push('\n');
        }
    }
    out.push('\n');
    out.push_str(&dash);
    Ok(Value::str(&out))
}

pub fn register(it: &mut Interp) {
    it.def_builtin("_csv_read", b_csv_read);
    it.def_builtin("_csv_write", b_csv_write);
    it.def_builtin("_df_show", b_df_show);
    it.def_builtin("_coeftable_show", b_coeftable_show);
}

/// A string as `print` shows it (no quotes); other values as `show`.
fn plain_str(v: &Value) -> String {
    match v {
        Value::Str(s) => s.to_string(),
        _ => crate::value::repr_plain(v),
    }
}
