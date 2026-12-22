//! The drawing list and writers for SVG, TikZ, CeTZ and Unicode terminals. Plot layout uses pixels
//! with y down. In TikZ and CeTZ a pixel is 0.75 pt (the CSS ratio), so
//! the 11 px tick labels are 8.25 pt, and text is set in the document's own font.
use std::fmt::Write;

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Anchor {
    Start,
    Middle,
    End,
}

#[derive(Clone)]
pub(crate) struct Paint {
    pub color: String,
    pub alpha: f64,
}

#[derive(Clone)]
pub(crate) struct Stroke {
    pub paint: Paint,
    pub width: f64,
    /// on, off lengths
    pub dash: Option<(f64, f64)>,
    pub join_round: bool,
    pub cap_round: bool,
}

pub(crate) struct Text {
    pub x: f64,
    /// the baseline
    pub y: f64,
    pub s: String,
    pub size: f64,
    pub bold: bool,
    pub color: String,
    pub anchor: Anchor,
    /// turned 90° anticlockwise about (x, y)
    pub vertical: bool,
}

/// A subpath: its points, and whether it is closed.
pub(crate) type Sub = (Vec<(f64, f64)>, bool);

pub(crate) enum Op {
    Path { subs: Vec<Sub>, fill: Option<Paint>, stroke: Option<Stroke> },
    Circles { pts: Vec<(f64, f64)>, r: f64, fill: Paint },
    /// [x, y, width, height]
    Rects { rects: Vec<[f64; 4]>, fill: Paint, stroke: Option<Stroke>, radius: f64 },
    Text(Text),
    /// Ops up to the matching ClipEnd are clipped to [x, y, width, height].
    ClipBegin([f64; 4]),
    ClipEnd,
}

pub(crate) fn paint(color: &str, alpha: f64) -> Paint {
    Paint { color: color.to_string(), alpha }
}

pub(crate) fn stroke(color: &str, width: f64) -> Stroke {
    Stroke { paint: paint(color, 1.0), width, dash: None, join_round: false, cap_round: false }
}

#[derive(Default)]
pub(crate) struct Canvas {
    pub ops: Vec<Op>,
}

impl Canvas {
    pub fn line(&mut self, pts: &[(f64, f64)], s: Stroke) {
        self.ops.push(Op::Path { subs: vec![(pts.to_vec(), false)], fill: None, stroke: Some(s) });
    }
    /// Text with its baseline starting at (x, y); adjust the returned value for anything else.
    pub fn text(&mut self, x: f64, y: f64, size: f64, color: &str, s: &str) -> &mut Text {
        self.ops.push(Op::Text(Text {
            x,
            y,
            s: s.to_string(),
            size,
            bold: false,
            color: color.to_string(),
            anchor: Anchor::Start,
            vertical: false,
        }));
        let Some(Op::Text(t)) = self.ops.last_mut() else { unreachable!() };
        t
    }
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Format {
    Svg,
    Tikz,
    Cetz,
    Unicode,
    /// written by `plotraster`, as bytes
    Pdf,
    Png,
}

/// A rendered plot: its size in pixels, the title for SVG's <title>, a hash for SVG clip ids.
pub(crate) struct Doc {
    pub w: f64,
    pub h: f64,
    pub title: String,
    pub hash: u32,
    pub ops: Vec<Op>,
}

pub(crate) fn write(d: Doc, f: Format) -> String {
    match f {
        Format::Svg => svg(&d),
        Format::Tikz => tikz(&d),
        Format::Cetz => cetz(Doc { ops: clip_ops(d.ops), ..d }),
        Format::Unicode => crate::plotterm::write(d),
        Format::Pdf | Format::Png => unreachable!("not a text format"),
    }
}

/// Up to two decimals, without trailing zeros.
fn num(v: f64) -> String {
    let s = format!("{v:.2}");
    let s = s.trim_end_matches('0').trim_end_matches('.');
    if s == "-0" { "0".into() } else { s.into() }
}

fn drawn(subs: &[Sub]) -> impl Iterator<Item = &Sub> {
    subs.iter().filter(|s| s.0.len() >= 2)
}

// ------------------------------------------------------------------------------------- SVG

fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(c),
        }
    }
    out
}

fn svg_fill(out: &mut String, p: &Paint) {
    let _ = write!(out, " fill=\"{}\"", p.color);
    if p.alpha < 1.0 {
        let _ = write!(out, " fill-opacity=\"{:.2}\"", p.alpha);
    }
}

fn svg_stroke(out: &mut String, s: &Stroke) {
    let _ = write!(out, " stroke=\"{}\" stroke-width=\"{}\"", s.paint.color, num(s.width));
    if s.paint.alpha < 1.0 {
        let _ = write!(out, " stroke-opacity=\"{:.2}\"", s.paint.alpha);
    }
    if let Some((on, off)) = s.dash {
        let _ = write!(out, " stroke-dasharray=\"{on:.1} {off:.1}\"");
    }
    if s.join_round {
        out.push_str(" stroke-linejoin=\"round\"");
    }
    if s.cap_round {
        out.push_str(" stroke-linecap=\"round\"");
    }
}

fn svg(d: &Doc) -> String {
    let (w, h) = (d.w, d.h);
    let mut out = String::with_capacity(4096 + 40 * d.ops.len());
    let _ = write!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.0}\" height=\"{h:.0}\" viewBox=\"0 0 {w:.0} {h:.0}\" role=\"img\" font-family=\"Helvetica, Arial, sans-serif\"><rect width=\"100%\" height=\"100%\" fill=\"white\"/>"
    );
    if !d.title.is_empty() {
        let _ = write!(out, "<title>{}</title>", escape_xml(&d.title));
    }
    let mut clips = 0;
    for op in &d.ops {
        match op {
            Op::Path { subs, fill, stroke } => {
                let mut data = String::new();
                let mut points = 0;
                for (pts, closed) in drawn(subs) {
                    points += pts.len();
                    for (k, (x, y)) in pts.iter().enumerate() {
                        let _ = write!(data, "{}{x:.1} {y:.1}", if k == 0 { "M" } else { "L" });
                    }
                    if *closed {
                        data.push('Z');
                    }
                }
                if data.is_empty() {
                    continue;
                }
                let _ = write!(out, "<path d=\"{data}\"");
                match fill {
                    Some(p) => svg_fill(&mut out, p),
                    None if points > 2 => out.push_str(" fill=\"none\""),
                    None => {}
                }
                if let Some(s) = stroke {
                    svg_stroke(&mut out, s);
                }
                out.push_str("/>");
            }
            Op::Circles { pts, r, fill } => {
                let one = pts.len() == 1;
                if !one {
                    out.push_str("<g");
                    svg_fill(&mut out, fill);
                    out.push('>');
                }
                for (x, y) in pts {
                    let _ = write!(out, "<circle cx=\"{x:.1}\" cy=\"{y:.1}\" r=\"{}\"", num(*r));
                    if one {
                        svg_fill(&mut out, fill);
                    }
                    out.push_str("/>");
                }
                if !one {
                    out.push_str("</g>");
                }
            }
            Op::Rects { rects, fill, stroke, radius } => {
                let one = rects.len() == 1;
                if !one {
                    out.push_str("<g");
                    svg_fill(&mut out, fill);
                    if let Some(s) = stroke {
                        svg_stroke(&mut out, s);
                    }
                    out.push('>');
                }
                for r in rects {
                    let _ = write!(out, "<rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"", r[0], r[1], r[2], r[3]);
                    if *radius > 0.0 {
                        let _ = write!(out, " rx=\"{}\"", num(*radius));
                    }
                    if one {
                        svg_fill(&mut out, fill);
                        if let Some(s) = stroke {
                            svg_stroke(&mut out, s);
                        }
                    }
                    out.push_str("/>");
                }
                if !one {
                    out.push_str("</g>");
                }
            }
            Op::Text(t) => {
                let _ = write!(out, "<text x=\"{:.1}\" y=\"{:.1}\"", t.x, t.y);
                match t.anchor {
                    Anchor::Start => {}
                    Anchor::Middle => out.push_str(" text-anchor=\"middle\""),
                    Anchor::End => out.push_str(" text-anchor=\"end\""),
                }
                if t.vertical {
                    let _ = write!(out, " transform=\"rotate(-90 {:.1} {:.1})\"", t.x, t.y);
                }
                let _ = write!(out, " font-size=\"{}\"", num(t.size));
                if t.bold {
                    out.push_str(" font-weight=\"600\"");
                }
                let _ = write!(out, " fill=\"{}\">{}</text>", t.color, escape_xml(&t.s));
            }
            Op::ClipBegin(r) => {
                let id = format!("clipj{:08x}-{clips}", d.hash);
                clips += 1;
                let _ = write!(
                    out,
                    "<defs><clipPath id=\"{id}\"><rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"{:.1}\"/></clipPath></defs><g clip-path=\"url(#{id})\">",
                    r[0], r[1], r[2], r[3]
                );
            }
            Op::ClipEnd => out.push_str("</g>"),
        }
    }
    out.push_str("</svg>");
    out
}

// ------------------------------------------------------------------------------- colours

/// The CSS colour names, which SVG accepts and TikZ and CeTZ do not.
const NAMED: &str = "aliceblue f0f8ff antiquewhite faebd7 aqua 00ffff aquamarine 7fffd4 azure f0ffff \
beige f5f5dc bisque ffe4c4 black 000000 blanchedalmond ffebcd blue 0000ff blueviolet 8a2be2 brown a52a2a \
burlywood deb887 cadetblue 5f9ea0 chartreuse 7fff00 chocolate d2691e coral ff7f50 cornflowerblue 6495ed \
cornsilk fff8dc crimson dc143c cyan 00ffff darkblue 00008b darkcyan 008b8b darkgoldenrod b8860b \
darkgray a9a9a9 darkgreen 006400 darkgrey a9a9a9 darkkhaki bdb76b darkmagenta 8b008b darkolivegreen 556b2f \
darkorange ff8c00 darkorchid 9932cc darkred 8b0000 darksalmon e9967a darkseagreen 8fbc8f \
darkslateblue 483d8b darkslategray 2f4f4f darkslategrey 2f4f4f darkturquoise 00ced1 darkviolet 9400d3 \
deeppink ff1493 deepskyblue 00bfff dimgray 696969 dimgrey 696969 dodgerblue 1e90ff firebrick b22222 \
floralwhite fffaf0 forestgreen 228b22 fuchsia ff00ff gainsboro dcdcdc ghostwhite f8f8ff gold ffd700 \
goldenrod daa520 gray 808080 green 008000 greenyellow adff2f grey 808080 honeydew f0fff0 hotpink ff69b4 \
indianred cd5c5c indigo 4b0082 ivory fffff0 khaki f0e68c lavender e6e6fa lavenderblush fff0f5 \
lawngreen 7cfc00 lemonchiffon fffacd lightblue add8e6 lightcoral f08080 lightcyan e0ffff \
lightgoldenrodyellow fafad2 lightgray d3d3d3 lightgreen 90ee90 lightgrey d3d3d3 lightpink ffb6c1 \
lightsalmon ffa07a lightseagreen 20b2aa lightskyblue 87cefa lightslategray 778899 lightslategrey 778899 \
lightsteelblue b0c4de lightyellow ffffe0 lime 00ff00 limegreen 32cd32 linen faf0e6 magenta ff00ff \
maroon 800000 mediumaquamarine 66cdaa mediumblue 0000cd mediumorchid ba55d3 mediumpurple 9370db \
mediumseagreen 3cb371 mediumslateblue 7b68ee mediumspringgreen 00fa9a mediumturquoise 48d1cc \
mediumvioletred c71585 midnightblue 191970 mintcream f5fffa mistyrose ffe4e1 moccasin ffe4b5 \
navajowhite ffdead navy 000080 oldlace fdf5e6 olive 808000 olivedrab 6b8e23 orange ffa500 \
orangered ff4500 orchid da70d6 palegoldenrod eee8aa palegreen 98fb98 paleturquoise afeeee \
palevioletred db7093 papayawhip ffefd5 peachpuff ffdab9 peru cd853f pink ffc0cb plum dda0dd \
powderblue b0e0e6 purple 800080 rebeccapurple 663399 red ff0000 rosybrown bc8f8f royalblue 4169e1 \
saddlebrown 8b4513 salmon fa8072 sandybrown f4a460 seagreen 2e8b57 seashell fff5ee sienna a0522d \
silver c0c0c0 skyblue 87ceeb slateblue 6a5acd slategray 708090 slategrey 708090 snow fffafa \
springgreen 00ff7f steelblue 4682b4 tan d2b48c teal 008080 thistle d8bfd8 tomato ff6347 \
turquoise 40e0d0 violet ee82ee wheat f5deb3 white ffffff whitesmoke f5f5f5 yellow ffff00 yellowgreen 9acd32";

/// "#rrggbb" or a CSS name as six hex digits; unknown names are black, as in SVG.
pub(crate) fn hex(c: &str) -> String {
    if let Some(h) = c.strip_prefix('#') {
        return h.to_ascii_uppercase();
    }
    let c = c.to_ascii_lowercase();
    let mut it = NAMED.split_ascii_whitespace();
    while let (Some(name), Some(h)) = (it.next(), it.next()) {
        if name == c {
            return h.to_ascii_uppercase();
        }
    }
    "000000".into()
}

// ------------------------------------------------------------------------------------ TikZ

const PT: f64 = 0.75;

/// Text for LaTeX: specials escaped, and the Greek letters and symbols that plot labels use
/// (μ, σ, −, ×, ²) set in math, so pdfLaTeX needs no Unicode set-up.
pub(crate) fn escape_latex(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        let math = match c {
            'α' => "\\alpha", 'β' => "\\beta", 'γ' => "\\gamma", 'δ' => "\\delta", 'ε' => "\\varepsilon",
            'ζ' => "\\zeta", 'η' => "\\eta", 'θ' => "\\theta", 'ι' => "\\iota", 'κ' => "\\kappa",
            'λ' => "\\lambda", 'μ' => "\\mu", 'ν' => "\\nu", 'ξ' => "\\xi", 'π' => "\\pi", 'ρ' => "\\rho",
            'σ' => "\\sigma", 'τ' => "\\tau", 'υ' => "\\upsilon", 'φ' => "\\phi", 'χ' => "\\chi",
            'ψ' => "\\psi", 'ω' => "\\omega", 'Γ' => "\\Gamma", 'Δ' => "\\Delta", 'Θ' => "\\Theta",
            'Λ' => "\\Lambda", 'Ξ' => "\\Xi", 'Π' => "\\Pi", 'Σ' => "\\Sigma", 'Υ' => "\\Upsilon",
            'Φ' => "\\Phi", 'Ψ' => "\\Psi", 'Ω' => "\\Omega",
            '\u{2212}' => "-", '×' => "\\times", '±' => "\\pm", '≤' => "\\leq", '≥' => "\\geq",
            '≠' => "\\neq", '≈' => "\\approx", '·' => "\\cdot", '∞' => "\\infty", '∈' => "\\in",
            '→' => "\\to", '′' => "\\prime", '°' => "^\\circ", '√' => "\\surd", '∑' => "\\sum",
            '⁰' => "^{0}", '¹' => "^{1}", '²' => "^{2}", '³' => "^{3}", '⁴' => "^{4}", '⁻' => "^{-}",
            '<' => "<", '>' => ">",
            _ => "",
        };
        if !math.is_empty() {
            let _ = write!(out, "\\ensuremath{{{math}}}");
            continue;
        }
        match c {
            '\\' => out.push_str("\\textbackslash{}"),
            '{' | '}' | '$' | '&' | '#' | '_' | '%' => {
                out.push('\\');
                out.push(c);
            }
            '^' => out.push_str("\\textasciicircum{}"),
            '~' => out.push_str("\\textasciitilde{}"),
            '|' => out.push_str("\\textbar{}"),
            '-' if chars.peek() == Some(&'-') => out.push_str("-{}"),
            _ => out.push(c),
        }
    }
    out
}

struct Tikz<'a> {
    h: f64,
    colors: Vec<String>,
    out: &'a mut String,
}

impl Tikz<'_> {
    fn xy(&self, x: f64, y: f64) -> String {
        format!("({},{})", num(x * PT), num((self.h - y) * PT))
    }
    fn color(&mut self, c: &str) -> String {
        let h = hex(c);
        let k = match self.colors.iter().position(|x| *x == h) {
            Some(k) => k,
            None => {
                let _ = writeln!(self.out, "\\definecolor{{tuar{}}}{{HTML}}{{{h}}}", self.colors.len());
                self.colors.push(h);
                self.colors.len() - 1
            }
        };
        format!("tuar{k}")
    }
    fn fill(&mut self, p: &Paint) -> String {
        let mut o = format!("fill={}", self.color(&p.color));
        if p.alpha < 1.0 {
            let _ = write!(o, ", fill opacity={:.2}", p.alpha);
        }
        o
    }
    fn stroke(&mut self, s: &Stroke) -> String {
        let mut o = format!("draw={}, line width={}pt", self.color(&s.paint.color), num(s.width * PT));
        if s.paint.alpha < 1.0 {
            let _ = write!(o, ", draw opacity={:.2}", s.paint.alpha);
        }
        if let Some((on, off)) = s.dash {
            let _ = write!(o, ", dash pattern=on {}pt off {}pt", num(on * PT), num(off * PT));
        }
        if s.join_round {
            o.push_str(", line join=round");
        }
        if s.cap_round {
            o.push_str(", line cap=round");
        }
        o
    }
}

fn tikz(d: &Doc) -> String {
    let mut out = String::with_capacity(4096 + 60 * d.ops.len());
    out.push_str("% Tuar plot; needs \\usepackage{tikz}\n\\begin{tikzpicture}[x=1pt, y=1pt]\n");
    let mut body = String::new();
    let mut t = Tikz { h: d.h, colors: vec![], out: &mut out };
    let _ = writeln!(body, "\\useasboundingbox (0,0) rectangle ({},{});", num(d.w * PT), num(d.h * PT));
    for op in &d.ops {
        match op {
            Op::Path { subs, fill, stroke } => {
                let mut opts = vec![];
                if let Some(p) = fill {
                    opts.push(t.fill(p));
                }
                if let Some(s) = stroke {
                    opts.push(t.stroke(s));
                }
                let mut path = String::new();
                for (pts, closed) in drawn(subs) {
                    let p: Vec<String> = pts.iter().map(|&(x, y)| t.xy(x, y)).collect();
                    let _ = write!(path, " {}", p.join("--"));
                    if *closed {
                        path.push_str("--cycle");
                    }
                }
                if !path.is_empty() {
                    let _ = writeln!(body, "\\path[{}]{path};", opts.join(", "));
                }
            }
            Op::Circles { pts, r, fill } => {
                let opts = t.fill(fill);
                let _ = write!(body, "\\path[{opts}]");
                for (k, &(x, y)) in pts.iter().enumerate() {
                    let _ = write!(body, "{}{} circle[radius={}]", if k % 4 == 0 { "\n " } else { " " }, t.xy(x, y), num(r * PT));
                }
                body.push_str(";\n");
            }
            Op::Rects { rects, fill, stroke, radius } => {
                let mut opts = vec![t.fill(fill)];
                if let Some(s) = stroke {
                    opts.push(t.stroke(s));
                }
                if *radius > 0.0 {
                    opts.push(format!("rounded corners={}pt", num(radius * PT)));
                }
                let _ = write!(body, "\\path[{}]", opts.join(", "));
                for (k, r) in rects.iter().enumerate() {
                    let _ = write!(
                        body,
                        "{}{} rectangle {}",
                        if k % 3 == 0 { "\n " } else { " " },
                        t.xy(r[0], r[1] + r[3]),
                        t.xy(r[0] + r[2], r[1])
                    );
                }
                body.push_str(";\n");
            }
            Op::Text(x) => {
                let anchor = match x.anchor {
                    Anchor::Start => "base west",
                    Anchor::Middle => "base",
                    Anchor::End => "base east",
                };
                let size = x.size * PT;
                let _ = writeln!(
                    body,
                    "\\node[inner sep=0pt, anchor={anchor}, text={}, font=\\fontsize{{{}}}{{{}}}\\selectfont{}{}] at {} {{{}}};",
                    t.color(&x.color),
                    num(size),
                    num(size * 1.2),
                    if x.bold { "\\bfseries" } else { "" },
                    if x.vertical { ", rotate=90" } else { "" },
                    t.xy(x.x, x.y),
                    escape_latex(&x.s)
                );
            }
            Op::ClipBegin(r) => {
                let _ = writeln!(body, "\\begin{{scope}}\\clip {} rectangle {};", t.xy(r[0], r[1] + r[3]), t.xy(r[0] + r[2], r[1]));
            }
            Op::ClipEnd => body.push_str("\\end{scope}\n"),
        }
    }
    out.push_str(&body);
    out.push_str("\\end{tikzpicture}\n");
    out
}

// ------------------------------------------------------------------------------------ CeTZ

pub(crate) const CETZ: &str = "@preview/cetz:0.5.3";

/// A Typst string literal.
fn typst_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn typst_color(p: &Paint) -> String {
    let h = hex(&p.color).to_ascii_lowercase();
    if p.alpha < 1.0 {
        format!("rgb(\"#{h}{:02x}\")", (p.alpha.clamp(0.0, 1.0) * 255.0).round() as u8)
    } else {
        format!("rgb(\"#{h}\")")
    }
}

fn typst_stroke(s: &Option<Stroke>) -> String {
    let Some(s) = s else { return "none".into() };
    let mut o = format!("(paint: {}, thickness: {}pt", typst_color(&s.paint), num(s.width * PT));
    if let Some((on, off)) = s.dash {
        let _ = write!(o, ", dash: ({}pt, {}pt)", num(on * PT), num(off * PT));
    }
    if s.cap_round {
        o.push_str(", cap: \"round\"");
    }
    if s.join_round {
        o.push_str(", join: \"round\"");
    }
    o.push(')');
    o
}

fn cetz(d: Doc) -> String {
    let xy = |x: f64, y: f64| format!("({}, {})", num(x * PT), num((d.h - y) * PT));
    let mut out = String::with_capacity(4096 + 80 * d.ops.len());
    let _ = writeln!(out, "// Tuar plot\n#import \"{CETZ}\"\n#cetz.canvas(length: 1pt, {{\n  import cetz.draw: *");
    let _ = writeln!(out, "  rect((0, 0), {}, stroke: none)", xy(d.w, 0.0));
    for op in &d.ops {
        match op {
            Op::Path { subs, fill, stroke } => {
                let f = fill.as_ref().map_or("none".to_string(), typst_color);
                let s = typst_stroke(stroke);
                for (pts, closed) in drawn(subs) {
                    let p: Vec<String> = pts.iter().map(|&(x, y)| xy(x, y)).collect();
                    let _ = writeln!(
                        out,
                        "  line({}{}, fill: {f}, stroke: {s})",
                        p.join(", "),
                        if *closed { ", close: true" } else { "" }
                    );
                }
            }
            Op::Circles { pts, r, fill } => {
                let f = typst_color(fill);
                for &(x, y) in pts {
                    let _ = writeln!(out, "  circle({}, radius: {}, fill: {f}, stroke: none)", xy(x, y), num(r * PT));
                }
            }
            Op::Rects { rects, fill, stroke, radius } => {
                let (f, s) = (typst_color(fill), typst_stroke(stroke));
                let rad = if *radius > 0.0 { format!(", radius: {}", num(radius * PT)) } else { String::new() };
                for r in rects {
                    let _ = writeln!(out, "  rect({}, {}, fill: {f}, stroke: {s}{rad})", xy(r[0], r[1] + r[3]), xy(r[0] + r[2], r[1]));
                }
            }
            Op::Text(t) => {
                let anchor = match t.anchor {
                    Anchor::Start => "base-west",
                    Anchor::Middle => "base",
                    Anchor::End => "base-east",
                };
                let _ = writeln!(
                    out,
                    "  content({}, text(size: {}pt, fill: {}{}, {}), anchor: \"{anchor}\"{})",
                    xy(t.x, t.y),
                    num(t.size * PT),
                    typst_color(&paint(&t.color, 1.0)),
                    if t.bold { ", weight: \"bold\"" } else { "" },
                    typst_str(&t.s),
                    if t.vertical { ", angle: 90deg" } else { "" }
                );
            }
            Op::ClipBegin(_) | Op::ClipEnd => {}
        }
    }
    out.push_str("})\n");
    out
}

// ------------------------------------------------------------------------------- clipping

/// The ops with clip regions applied to the geometry, for a writer without clipping (CeTZ).
/// A circle is kept whole when its centre is inside, as it is in SVG up to the part outside.
pub(crate) fn clip_ops(ops: Vec<Op>) -> Vec<Op> {
    let mut clip: Option<[f64; 4]> = None;
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        let Some([cx, cy, cw, ch]) = clip else {
            match op {
                Op::ClipBegin(r) => clip = Some(r),
                Op::ClipEnd => {}
                op => out.push(op),
            }
            continue;
        };
        let r = (cx, cy, cx + cw, cy + ch);
        let inside = |&(x, y): &(f64, f64)| x >= r.0 && x <= r.2 && y >= r.1 && y <= r.3;
        match op {
            Op::ClipBegin(n) => clip = Some(n),
            Op::ClipEnd => clip = None,
            Op::Path { subs, fill, stroke } => {
                let mut kept = vec![];
                for (pts, closed) in subs {
                    if closed {
                        let p = clip_polygon(&pts, r);
                        if p.len() >= 3 {
                            kept.push((p, true));
                        }
                    } else {
                        kept.extend(clip_polyline(&pts, r).into_iter().map(|p| (p, false)));
                    }
                }
                out.push(Op::Path { subs: kept, fill, stroke });
            }
            Op::Circles { pts, r: radius, fill } => {
                out.push(Op::Circles { pts: pts.into_iter().filter(inside).collect(), r: radius, fill });
            }
            Op::Rects { rects, fill, stroke, radius } => {
                let rects = rects
                    .into_iter()
                    .filter_map(|q| {
                        let (x0, y0) = (q[0].max(r.0), q[1].max(r.1));
                        let (x1, y1) = ((q[0] + q[2]).min(r.2), (q[1] + q[3]).min(r.3));
                        (x1 > x0 && y1 > y0).then_some([x0, y0, x1 - x0, y1 - y0])
                    })
                    .collect();
                out.push(Op::Rects { rects, fill, stroke, radius });
            }
            op => out.push(op),
        }
    }
    out
}

/// Liang-Barsky: the part of segment a-b inside the rectangle, as parameters t0 <= t1.
pub(crate) fn clip_segment(a: (f64, f64), b: (f64, f64), r: (f64, f64, f64, f64)) -> Option<(f64, f64)> {
    let (dx, dy) = (b.0 - a.0, b.1 - a.1);
    let (mut t0, mut t1) = (0.0f64, 1.0f64);
    for (p, q) in [(-dx, a.0 - r.0), (dx, r.2 - a.0), (-dy, a.1 - r.1), (dy, r.3 - a.1)] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let t = q / p;
            if p < 0.0 {
                t0 = t0.max(t);
            } else {
                t1 = t1.min(t);
            }
        }
    }
    (t0 <= t1).then_some((t0, t1))
}

/// An open polyline cut to a rectangle: the runs inside it.
fn clip_polyline(pts: &[(f64, f64)], r: (f64, f64, f64, f64)) -> Vec<Vec<(f64, f64)>> {
    let mut runs: Vec<Vec<(f64, f64)>> = vec![];
    let mut run: Vec<(f64, f64)> = vec![];
    let at = |a: (f64, f64), b: (f64, f64), t: f64| (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1));
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        match clip_segment(a, b, r) {
            Some((t0, t1)) => {
                if t0 > 0.0 || run.is_empty() {
                    if run.len() >= 2 {
                        runs.push(std::mem::take(&mut run));
                    }
                    run.clear();
                    run.push(at(a, b, t0));
                }
                run.push(at(a, b, t1));
                if t1 < 1.0 {
                    runs.push(std::mem::take(&mut run));
                }
            }
            None => {
                if run.len() >= 2 {
                    runs.push(std::mem::take(&mut run));
                }
                run.clear();
            }
        }
    }
    if run.len() >= 2 {
        runs.push(run);
    }
    runs
}

/// Sutherland-Hodgman: a closed polygon cut to a rectangle.
fn clip_polygon(pts: &[(f64, f64)], r: (f64, f64, f64, f64)) -> Vec<(f64, f64)> {
    let mut poly = pts.to_vec();
    // each edge: is a point inside, and where a segment crosses it
    let edges: [(usize, f64, bool); 4] = [(0, r.0, true), (0, r.2, false), (1, r.1, true), (1, r.3, false)];
    for (axis, v, lower) in edges {
        if poly.is_empty() {
            break;
        }
        let coord = |p: (f64, f64)| if axis == 0 { p.0 } else { p.1 };
        let ins = |p: (f64, f64)| if lower { coord(p) >= v } else { coord(p) <= v };
        let cross = |a: (f64, f64), b: (f64, f64)| {
            let t = (v - coord(a)) / (coord(b) - coord(a));
            (a.0 + t * (b.0 - a.0), a.1 + t * (b.1 - a.1))
        };
        let mut next = Vec::with_capacity(poly.len() + 4);
        for i in 0..poly.len() {
            let (a, b) = (poly[(i + poly.len() - 1) % poly.len()], poly[i]);
            match (ins(a), ins(b)) {
                (true, true) => next.push(b),
                (true, false) => next.push(cross(a, b)),
                (false, true) => {
                    next.push(cross(a, b));
                    next.push(b);
                }
                (false, false) => {}
            }
        }
        poly = next;
    }
    poly
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polylines_and_polygons_clip_to_the_rectangle() {
        let r = (0.0, 0.0, 10.0, 10.0);
        let runs = clip_polyline(&[(-5.0, 5.0), (5.0, 5.0), (15.0, 5.0), (15.0, 8.0), (5.0, 8.0)], r);
        assert_eq!(runs, vec![vec![(0.0, 5.0), (5.0, 5.0), (10.0, 5.0)], vec![(10.0, 8.0), (5.0, 8.0)]]);
        let p = clip_polygon(&[(-5.0, -5.0), (5.0, -5.0), (5.0, 5.0), (-5.0, 5.0)], r);
        assert_eq!(p.len(), 4);
        assert!(p.iter().all(|&(x, y)| (0.0..=5.0).contains(&x) && (0.0..=5.0).contains(&y)));
    }

    #[test]
    fn latex_text_is_escaped_and_greek_is_math() {
        assert_eq!(escape_latex("a_b 50% {x}"), "a\\_b 50\\% \\{x\\}");
        assert_eq!(escape_latex("μ=\u{2212}1"), "\\ensuremath{\\mu}=\\ensuremath{-}1");
        assert_eq!(escape_latex("a--b"), "a-{}-b");
        assert_eq!(escape_latex("y ~ x^2"), "y \\textasciitilde{} x\\textasciicircum{}2");
    }

    #[test]
    fn named_colours_resolve() {
        assert_eq!(hex("SteelBlue"), "4682B4");
        assert_eq!(hex("#0072b2"), "0072B2");
        assert_eq!(hex("nosuchcolour"), "000000");
    }
}
