//! Markdown cells and code as HTML, for the notebook page and for exported pages (`export.rs`).
//! Everything from the document is escaped; only the tags written here get through.
use std::fmt::Write;

use tuar_syntax::lexer::{Tok, tokenize};
use tuar_syntax::parser::is_reserved;

use crate::math::mathml;

pub fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            c => out.push(c),
        }
    }
    out
}

/// An identifier for a heading, as GitHub makes them.
pub fn slug(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        if c.is_alphanumeric() || c == '_' {
            out.extend(c.to_lowercase());
        } else if (c == ' ' || c == '-') && !out.ends_with('-') {
            out.push('-');
        }
    }
    out.trim_matches('-').to_string()
}

/// A link's target if it is safe to follow: a web address, or a path or anchor within the site.
fn link_target(url: &str) -> Option<&str> {
    let ok = url.starts_with("https://") || url.starts_with("http://") || !url.contains(':');
    ok.then_some(url)
}

/// `code`, `**strong**`, `*em*`, `[text](url)`, `![alt](url)` and `$math$`.
pub fn inline(text: &str) -> String {
    let mut out = String::new();
    let mut plain = String::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        let taken = match c {
            '\\' => rest[1..].chars().next().filter(|d| "\\`*$[]_!".contains(*d)).map(|d| (escape(&d.to_string()), 1 + d.len_utf8())),
            '`' => rest[1..].find('`').map(|n| (format!("<code>{}</code>", escape(&rest[1..=n])), n + 2)),
            '$' => {
                // (a dollar followed by a space, or never closed, is a dollar)
                let body = &rest[1..];
                body.find('$').filter(|n| *n > 0 && !body.starts_with(' ') && !body[..*n].ends_with(' ')).map(|n| (mathml(&body[..n], false), n + 2))
            }
            '*' if rest.starts_with("**") => rest[2..].find("**").filter(|n| *n > 0).map(|n| (format!("<strong>{}</strong>", inline(&rest[2..2 + n])), n + 4)),
            '*' => rest[1..].find('*').filter(|n| *n > 0 && !rest[1..].starts_with(' ')).map(|n| (format!("<em>{}</em>", inline(&rest[1..1 + n])), n + 2)),
            '!' if rest.starts_with("![") => bracketed(&rest[1..]).and_then(|(alt, url, n)| link_target(url).map(|u| (format!("<img src=\"{}\" alt=\"{}\">", escape(u), escape(alt)), n + 1))),
            '[' => bracketed(rest).and_then(|(label, url, n)| {
                link_target(url).map(|u| {
                    let away = if u.contains("://") { " rel=\"noopener noreferrer\"" } else { "" };
                    (format!("<a href=\"{}\"{away}>{}</a>", escape(u), inline(label)), n)
                })
            }),
            _ => None,
        };
        match taken {
            Some((html, n)) => {
                out += &escape(&std::mem::take(&mut plain));
                out += &html;
                rest = &rest[n..];
            }
            None => {
                plain.push(c);
                rest = &rest[c.len_utf8()..];
            }
        }
    }
    out + &escape(&plain)
}

/// `[label](url)` at the start of `s`: the parts, and its length.
fn bracketed(s: &str) -> Option<(&str, &str, usize)> {
    let mut depth = 0;
    let close = s.char_indices().find_map(|(i, c)| {
        match c {
            '[' => depth += 1,
            ']' => depth -= 1,
            _ => {}
        }
        (depth == 0).then_some(i)
    })?;
    let url = s[close + 1..].strip_prefix('(')?;
    let end = url.find(')')?;
    Some((&s[1..close], &url[..end], close + 2 + end + 1))
}

/// A list item's marker: (indentation, ordered, text).
fn item(line: &str) -> Option<(usize, bool, &str)> {
    let t = line.trim_start();
    let indent = line.len() - t.len();
    for m in ["- ", "* ", "+ "] {
        if let Some(x) = t.strip_prefix(m) {
            return Some((indent, false, x));
        }
    }
    let digits = t.bytes().take_while(u8::is_ascii_digit).count();
    let x = t[digits..].strip_prefix(". ")?;
    (digits > 0).then_some((indent, true, x))
}

fn row(line: &str) -> Vec<&str> {
    line.trim().trim_start_matches('|').trim_end_matches('|').split('|').map(str::trim).collect()
}

fn is_rule(line: &str) -> bool {
    line.contains('-') && line.contains('|') && line.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

/// A Markdown document: headings, paragraphs, lists, quotes, fenced code, tables and `$$` formulas.
pub fn markdown(source: &str) -> String {
    let lines: Vec<&str> = source.lines().collect();
    let mut out = String::new();
    let mut i = 0;
    let starts_block = |i: usize| {
        let l = lines[i].trim_start();
        l.is_empty() || l.starts_with('#') || l.starts_with("```") || l.starts_with("$$") || l.starts_with('>') || item(lines[i]).is_some() || lines.get(i + 1).is_some_and(|n| l.contains('|') && is_rule(n))
    };
    while i < lines.len() {
        let line = lines[i].trim_end();
        let t = line.trim_start();
        let hashes = t.bytes().take_while(|b| *b == b'#').count();
        if t.is_empty() {
            i += 1;
        } else if (1..=6).contains(&hashes) && t[hashes..].starts_with(' ') {
            let text = t[hashes..].trim();
            let _ = writeln!(out, "<h{hashes} id=\"{}\">{}</h{hashes}>", slug(text), inline(text));
            i += 1;
        } else if let Some(lang) = t.strip_prefix("```") {
            i += 1;
            let start = i;
            while i < lines.len() && !lines[i].trim_start().starts_with("```") {
                i += 1;
            }
            let code = lines[start..i].join("\n");
            let body = if matches!(lang.trim(), "julia" | "tuar" | "jl") { highlight(&code) } else { escape(&code) };
            let _ = writeln!(out, "<pre class=\"code\"><code>{body}</code></pre>");
            i += 1;
        } else if let Some(first) = t.strip_prefix("$$") {
            // `$$ ... $$` on one line or over several
            let mut tex = String::new();
            let mut l = first;
            loop {
                if let Some(end) = l.find("$$") {
                    tex += &l[..end];
                    i += 1;
                    break;
                }
                tex += l;
                tex.push('\n');
                i += 1;
                match lines.get(i) {
                    Some(n) => l = n,
                    None => break,
                }
            }
            let _ = writeln!(out, "<div class=\"formula\">{}</div>", mathml(&tex, true));
        } else if t.starts_with('>') {
            let start = i;
            while i < lines.len() && lines[i].trim_start().starts_with('>') {
                i += 1;
            }
            let inner: Vec<&str> = lines[start..i].iter().map(|l| l.trim_start().trim_start_matches('>').trim_start()).collect();
            let _ = writeln!(out, "<blockquote>{}</blockquote>", markdown(&inner.join("\n")));
        } else if item(line).is_some() {
            i = list(&lines, i, &mut out);
        } else if t.contains('|') && lines.get(i + 1).is_some_and(|n| is_rule(n)) {
            let right: Vec<bool> = row(lines[i + 1]).iter().map(|c| c.ends_with(':')).collect();
            let class = |k: usize| if right.get(k) == Some(&true) { " class=\"num\"" } else { "" };
            out += "<div class=\"table-scroll\"><table><thead><tr>";
            for (k, c) in row(line).iter().enumerate() {
                let _ = write!(out, "<th{}>{}</th>", class(k), inline(c));
            }
            out += "</tr></thead><tbody>";
            i += 2;
            while i < lines.len() && lines[i].contains('|') {
                out += "<tr>";
                for (k, c) in row(lines[i]).iter().enumerate() {
                    let _ = write!(out, "<td{}>{}</td>", class(k), inline(c));
                }
                out += "</tr>";
                i += 1;
            }
            out += "</tbody></table></div>\n";
        } else {
            let start = i;
            i += 1;
            while i < lines.len() && !starts_block(i) {
                i += 1;
            }
            let text: Vec<&str> = lines[start..i].iter().map(|l| l.trim()).collect();
            let _ = writeln!(out, "<p>{}</p>", inline(&text.join(" ")));
        }
    }
    out
}

/// The list that starts at line `i`; returns the line after it.
fn list(lines: &[&str], mut i: usize, out: &mut String) -> usize {
    let Some((indent, ordered, _)) = item(lines[i]) else { return i + 1 };
    let tag = if ordered { "ol" } else { "ul" };
    let _ = write!(out, "<{tag}>");
    while i < lines.len() {
        match item(lines[i]) {
            Some((n, o, first)) if n == indent && o == ordered => {
                let mut text = first.trim().to_string();
                i += 1;
                // continuation lines are indented under the item
                while i < lines.len() && item(lines[i]).is_none() && !lines[i].trim().is_empty() && lines[i].starts_with(' ') {
                    text.push(' ');
                    text += lines[i].trim();
                    i += 1;
                }
                let _ = write!(out, "<li>{}", inline(&text));
                if i < lines.len() && item(lines[i]).is_some_and(|(n, ..)| n > indent) {
                    i = list(lines, i, out);
                }
                *out += "</li>";
            }
            _ => break,
        }
    }
    let _ = writeln!(out, "</{tag}>");
    i
}

/// Tuar code with its tokens in `<span>`s. Code that does not tokenise is returned plain.
pub fn highlight(code: &str) -> String {
    let Ok(toks) = tokenize(code, 1) else { return escape(code) };
    let mut out = String::new();
    let mut at = 0;
    // text between tokens: spaces and comments
    let gap = |s: &str, out: &mut String| {
        let mut rest = s;
        while let Some(k) = rest.find('#') {
            *out += &escape(&rest[..k]);
            let end = if rest[k..].starts_with("#=") { rest[k..].find("=#").map_or(rest.len(), |e| k + e + 2) } else { rest[k..].find('\n').map_or(rest.len(), |e| k + e) };
            let _ = write!(out, "<span class=\"c\">{}</span>", escape(&rest[k..end]));
            rest = &rest[end..];
        }
        *out += &escape(rest);
    };
    for (i, t) in toks.iter().enumerate() {
        if t.start < at || t.end > code.len() || t.end <= t.start {
            continue;
        }
        gap(&code[at..t.start], &mut out);
        let text = escape(&code[t.start..t.end]);
        let after_dot = i > 0 && matches!(&toks[i - 1].tok, Tok::Op(o) if o == ".");
        let class = match &t.tok {
            Tok::Ident(s) if is_reserved(s) || matches!(s.as_str(), "in" | "isa" | "where" | "mutable" | "abstract") && !after_dot => "k",
            Tok::Ident(s) if matches!(s.as_str(), "true" | "false" | "nothing" | "missing" | "Inf" | "NaN") => "n",
            Tok::Ident(_) if toks.get(i + 1).is_some_and(|n| n.start == t.end && matches!(n.tok, Tok::LParen)) => "f",
            Tok::Int(_) | Tok::Float(_) | Tok::UInt(..) | Tok::BigLit(..) => "n",
            Tok::Str(_) | Tok::Char(_) | Tok::Cmd(_) => "s",
            Tok::Macro(_) => "m",
            Tok::Op(_) => "o",
            _ => "",
        };
        if class.is_empty() {
            out += &text;
        } else {
            let _ = write!(out, "<span class=\"{class}\">{text}</span>");
        }
        at = t.end;
    }
    gap(&code[at..], &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks() {
        let h = markdown("# A `b` title\n\nText over\ntwo lines with $x_1$.\n\n- one\n- two\n  more\n  - deeper\n\n1. first\n\n> quoted\n\n```julia\nx = 1 # note\n```\n");
        assert!(h.contains("<h1 id=\"a-b-title\">A <code>b</code> title</h1>"), "{h}");
        assert!(h.contains("<p>Text over two lines with <math>"), "{h}");
        assert!(h.contains("<ul><li>one</li><li>two more<ul><li>deeper</li></ul>\n</li></ul>"), "{h}");
        assert!(h.contains("<ol><li>first</li></ol>"), "{h}");
        assert!(h.contains("<blockquote><p>quoted</p>"), "{h}");
        assert!(h.contains("<span class=\"c\"># note</span>"), "{h}");
    }

    #[test]
    fn tables_and_formulas() {
        let h = markdown("| a | b |\n|---|---:|\n| 1 | **2** |\n\n$$\ny \\sim z\n$$\n\nafter");
        assert!(h.contains("<th class=\"num\">b</th>") && h.contains("<td class=\"num\"><strong>2</strong></td>"), "{h}");
        assert!(h.contains("<div class=\"formula\"><math display=\"block\">") && h.contains("<p>after</p>"), "{h}");
    }

    #[test]
    fn documents_cannot_inject_html() {
        let h = markdown("<script>alert(1)</script> [x](javascript:alert(1)) ![y](data:text/html,z) `<b>` [ok](https://a.b/?q=\"1\") $<i>$");
        assert!(!h.contains("<script") && !h.contains("href=\"javascript") && !h.contains("src=\"data") && !h.contains("<b>") && !h.contains("<i>"), "{h}");
        assert!(h.contains("<a href=\"https://a.b/?q=&quot;1&quot;\""), "{h}");
        assert!(!highlight("x = \"<b>\" # <i>").contains("<b>"));
    }

    #[test]
    fn dollars_and_escapes() {
        assert_eq!(inline("costs $5 or $ 6"), "costs $5 or $ 6");
        assert_eq!(inline("a \\* b * c"), "a * b * c");
        assert_eq!(inline("2 < 3 *x*"), "2 &lt; 3 <em>x</em>");
    }

    #[test]
    fn highlighting_keeps_the_text() {
        let code = "function f(x) # é ünï\n    θ = \"a$(x)b\" * 'c'  #= block =#\n    return @. sin(x)^2 + 1.5e3\nend\n";
        let h = highlight(code);
        let text = h.split('<').enumerate().map(|(i, p)| if i == 0 { p } else { p.split_once('>').unwrap().1 }).collect::<String>();
        assert_eq!(text.replace("&quot;", "\"").replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&"), code);
        assert!(h.contains("<span class=\"k\">function</span> <span class=\"f\">f</span>"), "{h}");
    }
}
