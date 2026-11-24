//! Julia-identical formatting of literals (used by the S-expression printer and the runtime).

/// Format a Float64 exactly as Julia's `print`/`show` does.
pub fn fmt_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Inf".into() } else { "-Inf".into() };
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    // Rust's `{:e}` gives the shortest round-trip digits, e.g. "1.234567e6", "-1e-5".
    let s = format!("{:e}", x);
    let (mant, exp) = s.split_once('e').unwrap();
    let exp: i32 = exp.parse().unwrap();
    let neg = mant.starts_with('-');
    let digits: String = mant.chars().filter(|c| c.is_ascii_digit()).collect();
    let mut out = String::new();
    if neg {
        out.push('-');
    }
    if (-5 < exp) && (exp < 6) {
        // positional
        if exp >= 0 {
            let e = exp as usize;
            if digits.len() > e + 1 {
                out.push_str(&digits[..e + 1]);
                out.push('.');
                out.push_str(&digits[e + 1..]);
            } else {
                out.push_str(&digits);
                for _ in 0..(e + 1 - digits.len()) {
                    out.push('0');
                }
                out.push_str(".0");
            }
        } else {
            out.push_str("0.");
            for _ in 0..(-exp - 1) {
                out.push('0');
            }
            out.push_str(&digits);
        }
    } else {
        out.push_str(&digits[..1]);
        out.push('.');
        if digits.len() > 1 {
            out.push_str(&digits[1..]);
        } else {
            out.push('0');
        }
        out.push('e');
        out.push_str(&exp.to_string());
    }
    out
}

fn escape_char_into(out: &mut String, c: char, quote: char) {
    match c {
        '\n' => out.push_str("\\n"),
        '\t' => out.push_str("\\t"),
        '\r' => out.push_str("\\r"),
        '\\' => out.push_str("\\\\"),
        '\u{1b}' => out.push_str("\\e"),
        '\0' => out.push_str("\\0"),
        '$' if quote == '"' => out.push_str("\\$"),
        c if c == quote => {
            out.push('\\');
            out.push(c);
        }
        c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
        c => out.push(c),
    }
}

/// Julia `repr` of a string.
pub fn repr_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        escape_char_into(&mut out, c, '"');
    }
    out.push('"');
    out
}

/// Julia `repr` of a Char.
pub fn repr_char(c: char) -> String {
    let mut out = String::from("'");
    escape_char_into(&mut out, c, '\'');
    out.push('\'');
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn floats_match_julia() {
        let cases = [
            (1e5, "100000.0"),
            (1e6, "1.0e6"),
            (123456.0, "123456.0"),
            (1234567.0, "1.234567e6"),
            (999999.0, "999999.0"),
            (1e15, "1.0e15"),
            (0.0001, "0.0001"),
            (0.00001, "1.0e-5"),
            (1.5e-5, "1.5e-5"),
            (100.0, "100.0"),
            (12345678.9, "1.23456789e7"),
            (-0.0, "-0.0"),
            (5e-324, "5.0e-324"),
            (0.1 + 0.2, "0.30000000000000004"),
            (2.5e-3, "0.0025"),
            (1.0, "1.0"),
            (0.00012, "0.00012"),
            (123456.7, "123456.7"),
            (-2.5, "-2.5"),
        ];
        for (x, s) in cases {
            assert_eq!(fmt_float(x), s, "formatting {x:e}");
        }
    }
    #[test]
    fn strings_match_julia() {
        assert_eq!(repr_str("a$b\u{1b}\u{7f} é\u{1}"), r#""a\$b\e\x7f é\x01""#);
        assert_eq!(repr_char('\u{1}'), r"'\x01'");
    }
}
