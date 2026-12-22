//! Notebooks as static web pages (`tuar export`): what the notebook shows after running, readable
//! without Tuar. A page is one HTML file with its style and figures inside; several pages exported
//! together link to each other.
use std::fmt::Write;

use crate::html::{escape, highlight, inline, markdown, slug};
use crate::{CellKind, Display, Notebook, Status};

const CSS: &str = include_str!("../web/export.css");

/// Options at the top of a code cell, as `#| name: value` lines (Quarto's convention).
#[derive(Default, Debug, PartialEq)]
pub struct CellOptions {
    /// `#| echo: false`: the page leaves the code out.
    pub hide: bool,
    /// `#| fold: label`: the code is behind a button with this label.
    pub fold: Option<String>,
    /// `#| caption: text`: under the cell's figure or table.
    pub caption: Option<String>,
}

/// A code cell's options, and its code without them.
pub fn cell_options(source: &str) -> (CellOptions, &str) {
    let mut o = CellOptions::default();
    let mut rest = source;
    while let Some(line) = rest.trim_start_matches(['\n', '\r']).strip_prefix("#|") {
        let (line, after) = line.split_once('\n').unwrap_or((line, ""));
        let (name, value) = line.split_once(':').unwrap_or((line, ""));
        let value = value.trim();
        match name.trim() {
            "echo" => o.hide = value == "false",
            "fold" => o.fold = Some(if value.is_empty() || value == "true" { "Code".into() } else { value.into() }),
            "caption" => o.caption = Some(value.into()),
            _ => {}
        }
        rest = after;
    }
    (o, rest)
}

/// A notebook or Markdown file rendered for a site.
pub struct Page {
    pub title: String,
    /// The page's file name (`globe.html`).
    pub href: String,
    /// The source, relative to the site's repository.
    pub source: String,
    pub body: String,
    /// Second-level headings: (id, text as HTML).
    pub contents: Vec<(String, String)>,
    /// Errors of cells that failed, with the cell's line.
    pub errors: Vec<(u32, String)>,
}

pub struct Site {
    pub title: String,
    /// Address of the repository, for links to the sources.
    pub repository: Option<String>,
}

/// The first heading of a Markdown text, and the second-level ones.
fn headings(source: &str, title: &mut Option<String>, contents: &mut Vec<(String, String)>) {
    let mut fenced = false;
    for line in source.lines() {
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
        }
        if fenced {
            continue;
        }
        if let Some(t) = line.strip_prefix("# ") {
            title.get_or_insert_with(|| t.trim().to_string());
        } else if let Some(t) = line.strip_prefix("## ") {
            contents.push((slug(t.trim()), inline(t.trim())));
        }
    }
}

pub fn markdown_page(source: &str, href: &str, path: &str) -> Page {
    let (mut title, mut contents) = (None, Vec::new());
    headings(source, &mut title, &mut contents);
    Page { title: title.unwrap_or_else(|| href.to_string()), href: href.into(), source: path.into(), body: markdown(source), contents, errors: vec![] }
}

/// A page from a notebook that has been run.
pub fn notebook_page(nb: &Notebook, href: &str, path: &str) -> Page {
    let (mut title, mut contents, mut errors) = (None, Vec::new(), Vec::new());
    let mut body = String::new();
    for (cell, slider, out) in nb.cells() {
        if cell.kind == CellKind::Markdown {
            headings(&cell.source, &mut title, &mut contents);
            body += &markdown(&cell.source);
            continue;
        }
        let (options, code) = cell_options(&cell.source);
        let code = code.trim_matches(['\n', '\r']).trim_end();
        body += "<section class=\"cell\">\n";
        if !options.hide && !code.is_empty() {
            let pre = format!("<pre class=\"code\"><code>{}</code></pre>", highlight(code));
            match &options.fold {
                Some(label) => {
                    let _ = writeln!(body, "<details><summary>{}</summary>{pre}</details>", escape(label));
                }
                None => {
                    let _ = writeln!(body, "{pre}");
                }
            }
        }
        if let Some(s) = slider {
            let _ = writeln!(body, "<p class=\"slider\">{} = {} <span>(a slider from {} to {} in the live notebook)</span></p>", escape(&s.name), s.value, s.min, s.max);
        }
        if !out.printed.trim().is_empty() {
            let _ = writeln!(body, "<pre class=\"out\">{}</pre>", escape(out.printed.trim_end()));
        }
        if let Some(e) = &out.error {
            let _ = writeln!(body, "<pre class=\"out error\">{}</pre>", escape(e));
            if out.status == Status::Error {
                errors.push((cell.line, e.clone()));
            }
        }
        if let Some(d) = &out.display {
            let shown = display(d);
            match &options.caption {
                Some(c) => {
                    let _ = writeln!(body, "<figure>{shown}<figcaption>{}</figcaption></figure>", inline(c));
                }
                None => {
                    let _ = writeln!(body, "{shown}");
                }
            }
        }
        body += "</section>\n";
    }
    Page { title: title.unwrap_or_else(|| href.to_string()), href: href.into(), source: path.into(), body, contents, errors }
}

fn base64(bytes: &[u8]) -> String {
    const ABC: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (c[0] as u32) << 16 | (*c.get(1).unwrap_or(&0) as u32) << 8 | *c.get(2).unwrap_or(&0) as u32;
        for k in 0..4 {
            out.push(if k <= c.len() { ABC[(n >> (18 - 6 * k)) as usize & 63] as char } else { '=' });
        }
    }
    out
}

fn display(d: &Display) -> String {
    match d {
        // as an image: ids inside one figure cannot clash with another's
        Display::Svg(svg) => format!("<img class=\"plot\" alt=\"{}\" src=\"data:image/svg+xml;base64,{}\">", escape(&svg_title(svg)), base64(svg.as_bytes())),
        Display::Markdown(m) => markdown(m),
        Display::Text(t) | Display::Scalar(t) => format!("<pre class=\"out\">{}</pre>", escape(t.trim_end())),
        Display::Table { columns, rows, total_rows, .. } => {
            let numeric: Vec<bool> = (0..columns.len()).map(|j| rows.iter().all(|r| r.get(j).is_none_or(|v| v == "missing" || v.parse::<f64>().is_ok()))).collect();
            let class = |j: usize| if numeric[j] { " class=\"num\"" } else { "" };
            let mut s = String::from("<div class=\"table-scroll\"><table><thead><tr>");
            for (j, c) in columns.iter().enumerate() {
                let _ = write!(s, "<th{}>{}</th>", class(j), escape(c));
            }
            s += "</tr></thead><tbody>";
            // a page shows the start of a long table
            const SHOWN: usize = 12;
            for r in rows.iter().take(SHOWN) {
                s += "<tr>";
                for (j, v) in r.iter().enumerate() {
                    let _ = write!(s, "<td{}>{}</td>", class(j), escape(v));
                }
                s += "</tr>";
            }
            s += "</tbody></table></div>";
            if *total_rows > SHOWN {
                let _ = write!(s, "<p class=\"more\">First {SHOWN} of {total_rows} rows</p>");
            }
            s
        }
    }
}

/// A figure's title, for its alternative text.
fn svg_title(svg: &str) -> String {
    let bold = svg.find("font-weight=\"").and_then(|i| svg[i..].find('>').map(|j| i + j + 1)).and_then(|i| svg[i..].find('<').map(|j| &svg[i..i + j]));
    match bold {
        Some(t) if !t.trim().is_empty() => format!("Plot: {}", t.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")),
        _ => "Plot".into(),
    }
}

impl Site {
    /// The HTML of `pages[at]`, with links to the others.
    pub fn html(&self, pages: &[Page], at: usize) -> String {
        let page = &pages[at];
        let mut s = format!(
            "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">\n<title>{}</title>\n<style>\n{CSS}</style>\n</head>\n<body>\n",
            if at == 0 || page.title == self.title { escape(&page.title) } else { format!("{} · {}", escape(&page.title), escape(&self.title)) }
        );
        let several = pages.len() > 1;
        if several {
            let _ = write!(s, "<nav class=\"site\" aria-label=\"Pages\">\n<a class=\"home\" href=\"{}\">{}</a>\n<ol>\n", escape(&pages[0].href), escape(&self.title));
            for (i, p) in pages.iter().enumerate().skip(1) {
                let here = if i == at { " aria-current=\"page\"" } else { "" };
                let _ = writeln!(s, "<li><a href=\"{}\"{here}>{}</a></li>", escape(&p.href), inline(&p.title));
            }
            s += "</ol>\n</nav>\n";
        }
        s += "<main>\n";
        s += &page.body;
        s += "<footer>\n";
        if several {
            s += "<div class=\"turn\">";
            if at > 0 {
                let _ = write!(s, "<a rel=\"prev\" href=\"{}\">← {}</a>", escape(&pages[at - 1].href), inline(&pages[at - 1].title));
            }
            if let Some(next) = pages.get(at + 1) {
                let _ = write!(s, "<a rel=\"next\" href=\"{}\">{} →</a>", escape(&next.href), inline(&next.title));
            }
            s += "</div>\n";
        }
        if let Some(r) = &self.repository {
            let _ = writeln!(s, "<p><a href=\"{}/blob/main/{}\">Source of this page</a></p>", escape(r.trim_end_matches('/')), escape(&page.source));
        }
        s += "</footer>\n</main>\n";
        if page.contents.len() > 1 && at > 0 || page.contents.len() > 1 && !several {
            s += "<nav class=\"contents\" aria-label=\"On this page\">\n<p>On this page</p>\n<ul>\n";
            for (id, text) in &page.contents {
                let _ = writeln!(s, "<li><a href=\"#{id}\">{text}</a></li>");
            }
            s += "</ul>\n</nav>\n";
        }
        s + "</body>\n</html>\n"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options() {
        let (o, code) = cell_options("#| echo: false\n#| caption: A $x$\nplot(x)\n");
        assert_eq!((o.hide, o.caption.as_deref(), code), (true, Some("A $x$"), "plot(x)\n"));
        let (o, code) = cell_options("#| fold: Load the data\nx = 1");
        assert_eq!((o.fold.as_deref(), code), (Some("Load the data"), "x = 1"));
        assert_eq!(cell_options("# | not one\n1").1, "# | not one\n1");
    }

    #[test]
    fn base64_as_defined() {
        for (a, b) in [("", ""), ("f", "Zg=="), ("fo", "Zm8="), ("foo", "Zm9v"), ("foob", "Zm9vYg==")] {
            assert_eq!(base64(a.as_bytes()), b);
        }
    }
}
