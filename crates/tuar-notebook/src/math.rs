//! TeX formulas in Markdown cells (`$...$`, `$$...$$`) as MathML, which browsers draw themselves: no
//! script or font to load, in the notebook or in an exported page.
//!
//! The commands statistical models are written with: Greek letters, sub- and superscripts, `\frac`,
//! `\sqrt`, sums and products, accents, `\text`, `\left`/`\right`, and `aligned`, `cases` and matrix
//! environments. An unknown command is shown as written.
use std::fmt::Write;

use crate::html::escape;

pub fn mathml(tex: &str, display: bool) -> String {
    let mut p = Parser { s: tex.chars().collect(), i: 0, display };
    let mut body = String::new();
    while p.i < p.s.len() {
        body += &p.row(&[]);
        // a stray closing token
        if p.i < p.s.len() {
            p.i += 1;
        }
    }
    let mode = if display { " display=\"block\"" } else { "" };
    format!("<math{mode}><mrow>{body}</mrow></math>")
}

struct Parser {
    s: Vec<char>,
    i: usize,
    display: bool,
}

#[derive(PartialEq, Clone, Copy)]
enum Stop {
    Brace,
    Right,
    Cell,
}

fn symbol(name: &str) -> Option<(&'static str, bool)> {
    // (text, is an operator rather than an identifier)
    Some(match name {
        "alpha" => ("α", false),
        "beta" => ("β", false),
        "gamma" => ("γ", false),
        "delta" => ("δ", false),
        "epsilon" | "varepsilon" => ("ε", false),
        "zeta" => ("ζ", false),
        "eta" => ("η", false),
        "theta" => ("θ", false),
        "kappa" => ("κ", false),
        "lambda" => ("λ", false),
        "mu" => ("μ", false),
        "nu" => ("ν", false),
        "xi" => ("ξ", false),
        "pi" => ("π", false),
        "rho" => ("ρ", false),
        "sigma" => ("σ", false),
        "tau" => ("τ", false),
        "phi" | "varphi" => ("φ", false),
        "chi" => ("χ", false),
        "psi" => ("ψ", false),
        "omega" => ("ω", false),
        "Gamma" => ("Γ", false),
        "Delta" => ("Δ", false),
        "Theta" => ("Θ", false),
        "Lambda" => ("Λ", false),
        "Sigma" => ("Σ", false),
        "Phi" => ("Φ", false),
        "Psi" => ("Ψ", false),
        "Omega" => ("Ω", false),
        "infty" => ("∞", false),
        "ell" => ("ℓ", false),
        "partial" => ("∂", false),
        "top" => ("⊤", false),
        "sim" => ("∼", true),
        "propto" => ("∝", true),
        "times" => ("×", true),
        "cdot" => ("⋅", true),
        "mid" => ("∣", true),
        "le" | "leq" => ("≤", true),
        "ge" | "geq" => ("≥", true),
        "ne" | "neq" => ("≠", true),
        "approx" => ("≈", true),
        "equiv" => ("≡", true),
        "pm" => ("±", true),
        "in" => ("∈", true),
        "to" | "rightarrow" => ("→", true),
        "leftarrow" => ("←", true),
        "perp" => ("⟂", true),
        "ldots" | "dots" => ("…", true),
        "cdots" => ("⋯", true),
        "int" => ("∫", true),
        "circ" => ("∘", true),
        "{" => ("{", true),
        "}" => ("}", true),
        "|" => ("‖", true),
        "%" => ("%", true),
        "_" => ("_", true),
        "$" => ("$", true),
        "&" => ("&", true),
        _ => return None,
    })
}

/// An operator. Relations carry their own space: browsers drop it at the start of a table cell, where
/// `aligned` puts them.
fn operator_element(t: &str) -> String {
    let relation = matches!(t, "=" | "&lt;" | "&gt;" | "∼" | "∝" | "≤" | "≥" | "≠" | "≈" | "≡" | "∈" | "→" | "←" | "⟂" | "∣");
    let space = if relation { " lspace=\"0.28em\" rspace=\"0.28em\"" } else { "" };
    format!("<mo{space}>{t}</mo>")
}

const FUNCTIONS: &[&str] = &["log", "exp", "max", "min", "Pr", "tanh", "sin", "cos", "det", "logit", "var", "sd", "diag"];

impl Parser {
    /// A sequence of atoms up to one of `stops` (which is left unread).
    fn row(&mut self, stops: &[Stop]) -> String {
        let mut out = String::new();
        loop {
            self.space();
            let Some(&c) = self.s.get(self.i) else { break };
            if c == '}' && (stops.contains(&Stop::Brace) || stops.is_empty()) {
                break;
            }
            if stops.contains(&Stop::Cell) && (c == '&' || self.looking_at("\\\\") || self.looking_at("\\end")) {
                break;
            }
            if stops.contains(&Stop::Right) && self.looking_at("\\right") && !self.looking_at("\\rightarrow") {
                break;
            }
            if c == '}' {
                break;
            }
            out += &self.scripted();
        }
        out
    }

    fn space(&mut self) {
        while self.s.get(self.i).is_some_and(|c| c.is_whitespace()) {
            self.i += 1;
        }
    }

    fn looking_at(&self, t: &str) -> bool {
        t.chars().enumerate().all(|(k, c)| self.s.get(self.i + k) == Some(&c))
    }

    /// An atom with its sub- and superscripts.
    fn scripted(&mut self) -> String {
        let large = self.display && (self.looking_at("\\sum") || self.looking_at("\\prod"));
        let base = self.atom();
        let (mut sub, mut sup) = (None, None);
        loop {
            self.space();
            match self.s.get(self.i) {
                Some('_') if sub.is_none() => {
                    self.i += 1;
                    sub = Some(self.argument());
                }
                Some('^') if sup.is_none() => {
                    self.i += 1;
                    sup = Some(self.argument());
                }
                Some('\'') if sup.is_none() => {
                    self.i += 1;
                    sup = Some("<mo>′</mo>".into());
                }
                _ => break,
            }
        }
        let (both, below, above) = if large { ("munderover", "munder", "mover") } else { ("msubsup", "msub", "msup") };
        match (sub, sup) {
            (None, None) => base,
            (Some(a), None) => format!("<{below}>{base}{a}</{below}>"),
            (None, Some(b)) => format!("<{above}>{base}{b}</{above}>"),
            (Some(a), Some(b)) => format!("<{both}>{base}{a}{b}</{both}>"),
        }
    }

    /// `{...}` or a single atom, as one element.
    fn argument(&mut self) -> String {
        self.space();
        if self.s.get(self.i) == Some(&'{') { self.group() } else { self.atom() }
    }

    fn group(&mut self) -> String {
        self.i += 1;
        let r = self.row(&[Stop::Brace]);
        if self.s.get(self.i) == Some(&'}') {
            self.i += 1;
        }
        format!("<mrow>{r}</mrow>")
    }

    /// The raw text of `{...}`.
    fn raw(&mut self) -> String {
        self.space();
        if self.s.get(self.i) != Some(&'{') {
            return String::new();
        }
        self.i += 1;
        let start = self.i;
        let mut depth = 1;
        while let Some(c) = self.s.get(self.i) {
            match c {
                '{' => depth += 1,
                '}' => depth -= 1,
                _ => {}
            }
            if depth == 0 {
                break;
            }
            self.i += 1;
        }
        let text = self.s[start..self.i].iter().collect();
        self.i = (self.i + 1).min(self.s.len());
        text
    }

    fn atom(&mut self) -> String {
        self.space();
        let Some(&c) = self.s.get(self.i) else { return "<mrow></mrow>".into() };
        match c {
            '{' => self.group(),
            '\\' => self.command(),
            _ if c.is_ascii_digit() => {
                let start = self.i;
                while self.s.get(self.i).is_some_and(|c| c.is_ascii_digit() || *c == '.' && self.s.get(self.i + 1).is_some_and(|d| d.is_ascii_digit())) {
                    self.i += 1;
                }
                format!("<mn>{}</mn>", self.s[start..self.i].iter().collect::<String>())
            }
            _ if c.is_alphabetic() => {
                self.i += 1;
                format!("<mi>{c}</mi>")
            }
            _ => {
                self.i += 1;
                let t = match c {
                    '-' => "−".to_string(),
                    '*' => "∗".to_string(),
                    '~' => return "<mspace width=\"0.33em\"/>".into(),
                    c => escape(&c.to_string()),
                };
                // brackets keep their size unless \left ... \right asks
                if "()[]|".contains(c) { format!("<mo stretchy=\"false\">{t}</mo>") } else { operator_element(&t) }
            }
        }
    }

    fn name(&mut self) -> String {
        self.i += 1;
        let start = self.i;
        while self.s.get(self.i).is_some_and(|c| c.is_ascii_alphabetic()) {
            self.i += 1;
        }
        if self.i == start && self.i < self.s.len() {
            self.i += 1;
        }
        self.s[start..self.i].iter().collect()
    }

    fn command(&mut self) -> String {
        let name = self.name();
        if let Some((t, operator)) = symbol(&name) {
            return if operator { operator_element(&escape(t)) } else { format!("<mi>{}</mi>", escape(t)) };
        }
        if FUNCTIONS.contains(&name.as_str()) {
            return format!("<mi>{name}</mi><mo>&#x2061;</mo>");
        }
        let accent = |mark: &str, x: String| format!("<mover accent=\"true\">{x}<mo stretchy=\"false\">{mark}</mo></mover>");
        match name.as_str() {
            "sum" => "<mo>∑</mo>".into(),
            "prod" => "<mo>∏</mo>".into(),
            "frac" | "tfrac" | "dfrac" => {
                let (a, b) = (self.argument(), self.argument());
                format!("<mfrac>{a}{b}</mfrac>")
            }
            "binom" => {
                let (a, b) = (self.argument(), self.argument());
                format!("<mrow><mo>(</mo><mfrac linethickness=\"0\">{a}{b}</mfrac><mo>)</mo></mrow>")
            }
            "sqrt" => format!("<msqrt>{}</msqrt>", self.argument()),
            "bar" | "overline" => accent("¯", self.argument()),
            "hat" => accent("^", self.argument()),
            "tilde" => accent("~", self.argument()),
            "text" | "textrm" => format!("<mtext>{}</mtext>", escape(&self.raw())),
            "mathrm" | "operatorname" => format!("<mi mathvariant=\"normal\">{}</mi>", escape(&self.raw())),
            "mathbf" | "boldsymbol" | "bm" => format!("<mrow class=\"bold\">{}</mrow>", self.argument()),
            "left" | "right" => {
                let open = self.delimiter();
                if name == "right" {
                    return format!("<mo>{open}</mo>");
                }
                let inner = self.row(&[Stop::Right]);
                let close = if self.looking_at("\\right") {
                    self.i += 6;
                    self.delimiter()
                } else {
                    String::new()
                };
                format!("<mrow><mo>{open}</mo>{inner}<mo>{close}</mo></mrow>")
            }
            "begin" => self.environment(),
            "," | ":" | ";" | " " => "<mspace width=\"0.22em\"/>".into(),
            "quad" => "<mspace width=\"1em\"/>".into(),
            "qquad" => "<mspace width=\"2em\"/>".into(),
            "!" => String::new(),
            _ => format!("<mtext>\\{}</mtext>", escape(&name)),
        }
    }

    fn delimiter(&mut self) -> String {
        self.space();
        match self.s.get(self.i) {
            Some('\\') => {
                let n = self.name();
                symbol(&n).map_or(String::new(), |(t, _)| escape(t))
            }
            Some('.') => {
                self.i += 1;
                String::new()
            }
            Some(&c) => {
                self.i += 1;
                escape(&c.to_string())
            }
            None => String::new(),
        }
    }

    fn environment(&mut self) -> String {
        let kind = self.raw();
        let mut table = String::from("<mtr><mtd>");
        while self.i < self.s.len() {
            table += &self.row(&[Stop::Cell]);
            if self.looking_at("\\\\") {
                self.i += 2;
                self.space();
                if !self.looking_at("\\end") {
                    table += "</mtd></mtr><mtr><mtd>";
                }
            } else if self.s.get(self.i) == Some(&'&') {
                self.i += 1;
                table += "</mtd><mtd>";
            } else if self.looking_at("\\end") {
                self.i += 4;
                self.raw();
                break;
            } else {
                self.i += 1;
            }
        }
        table += "</mtd></mtr>";
        let (open, close, class) = match kind.trim_end_matches('*') {
            "pmatrix" => ("(", ")", "matrix"),
            "bmatrix" => ("[", "]", "matrix"),
            "matrix" => ("", "", "matrix"),
            "cases" => ("{", "", "cases"),
            _ => ("", "", "aligned"),
        };
        let mut s = String::from("<mrow>");
        if !open.is_empty() {
            let _ = write!(s, "<mo>{open}</mo>");
        }
        let _ = write!(s, "<mtable displaystyle=\"true\" class=\"{class}\">{table}</mtable>");
        if !close.is_empty() {
            let _ = write!(s, "<mo>{close}</mo>");
        }
        s + "</mrow>"
    }
}

#[cfg(test)]
mod tests {
    use super::mathml;

    fn inner(tex: &str) -> String {
        mathml(tex, false).replace("<math><mrow>", "").replace("</mrow></math>", "")
    }

    #[test]
    fn scripts_and_symbols() {
        assert_eq!(inner("x_i^2"), "<msubsup><mi>x</mi><mi>i</mi><mn>2</mn></msubsup>");
        assert_eq!(inner("\\alpha_{ij}"), "<msub><mi>α</mi><mrow><mi>i</mi><mi>j</mi></mrow></msub>");
        assert_eq!(inner("a \\sim 0.5"), "<mi>a</mi><mo lspace=\"0.28em\" rspace=\"0.28em\">∼</mo><mn>0.5</mn>");
        assert_eq!(inner("a < b"), "<mi>a</mi><mo lspace=\"0.28em\" rspace=\"0.28em\">&lt;</mo><mi>b</mi>");
    }

    #[test]
    fn fractions_text_and_environments() {
        assert_eq!(inner("\\frac{1}{n}"), "<mfrac><mrow><mn>1</mn></mrow><mrow><mi>n</mi></mrow></mfrac>");
        assert_eq!(inner("\\text{Normal}(0)"), "<mtext>Normal</mtext><mo stretchy=\"false\">(</mo><mn>0</mn><mo stretchy=\"false\">)</mo>");
        let a = inner("\\begin{aligned} y &\\sim z \\\\ z &= 1 \\end{aligned}");
        assert_eq!(a.matches("<mtr>").count(), 2, "{a}");
        assert_eq!(a.matches("<mtd>").count(), 4, "{a}");
        assert!(mathml("\\sum_{i=1}^n x_i", true).contains("<munderover>"));
        assert!(inner("\\left( \\frac{a}{b} \\right)").contains("<mo>)</mo>"));
    }

    #[test]
    fn malformed_input_ends() {
        for s in ["}", "{", "\\frac", "x_", "\\begin{aligned} a", "\\left(", "a } b", "\\", "\\nosuch{x}", "<script>"] {
            let m = mathml(s, true);
            assert!(m.ends_with("</math>") && !m.contains("<script"), "{s}: {m}");
        }
    }
}
