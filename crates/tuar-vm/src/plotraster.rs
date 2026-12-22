//! PDF and PNG files of a plot. Text is set in Liberation Sans, whose widths are those of the
//! Helvetica and Arial the layout assumes, and drawn as shapes, so a file looks the same
//! everywhere.
use crate::plotdraw::{Anchor, Doc, Op, Paint, Stroke, Text, hex};
use std::fmt::Write;
use ttf_parser::{Face, GlyphId, OutlineBuilder};

static REGULAR: &[u8] = include_bytes!("../assets/LiberationSans-Regular.ttf");
static BOLD: &[u8] = include_bytes!("../assets/LiberationSans-Bold.ttf");

#[derive(Clone, Copy)]
enum Seg {
    M(f64, f64),
    L(f64, f64),
    C(f64, f64, f64, f64, f64, f64),
    Z,
}

/// What both formats draw: outlines with a fill, a stroke or both, and nested clip rectangles.
enum Item<'a> {
    Shape(Vec<Seg>, Option<&'a Paint>, Option<&'a Stroke>),
    Ink(Vec<Seg>, &'a str),
    Clip([f64; 4]),
    Unclip,
}

fn rect(r: &[f64; 4], radius: f64) -> Vec<Seg> {
    use Seg::*;
    let [x, y, w, h] = *r;
    let q = radius.min(w / 2.0).min(h / 2.0);
    if q <= 0.0 {
        return vec![M(x, y), L(x + w, y), L(x + w, y + h), L(x, y + h), Z];
    }
    let k = q * (1.0 - ARC);
    let (a, b) = (x + w, y + h);
    vec![
        M(x + q, y), L(a - q, y), C(a - k, y, a, y + k, a, y + q),
        L(a, b - q), C(a, b - k, a - k, b, a - q, b),
        L(x + q, b), C(x + k, b, x, b - k, x, b - q),
        L(x, y + q), C(x, y + k, x + k, y, x + q, y), Z,
    ]
}

/// Control points for a quarter circle of radius 1.
const ARC: f64 = 0.5522847498;

fn circle(x: f64, y: f64, r: f64) -> Vec<Seg> {
    rect(&[x - r, y - r, 2.0 * r, 2.0 * r], r)
}

// ------------------------------------------------------------------------------------ text

/// Subscript and superscript characters the font lacks, as a small digit moved down or up.
fn script(c: char) -> Option<(char, f64)> {
    let digit = |k: u32| char::from_digit(k, 10).unwrap_or('0');
    Some(match c {
        '₀'..='₉' => (digit(c as u32 - '₀' as u32), -0.15),
        '⁰' => ('0', 0.35),
        '¹' => ('1', 0.35),
        '²' => ('2', 0.35),
        '³' => ('3', 0.35),
        '⁴'..='⁹' => (digit(c as u32 - '⁰' as u32), 0.35),
        '⁻' => ('\u{2212}', 0.35),
        '₋' => ('\u{2212}', -0.15),
        _ => return None,
    })
}

/// Glyphs placed along the line in units of the font size: glyph, x, y (up), scale.
fn set(face: &Face, s: &str) -> (Vec<(GlyphId, f64, f64, f64)>, f64) {
    let em = face.units_per_em() as f64;
    let mut at = 0.0;
    let mut out = Vec::new();
    for c in s.chars() {
        let (glyph, up, scale) = match (face.glyph_index(c), script(c)) {
            (Some(g), _) => (g, 0.0, 1.0),
            (None, Some((d, up))) => (face.glyph_index(d).unwrap_or(GlyphId(0)), up, 0.62),
            (None, None) => (GlyphId(0), 0.0, 1.0),
        };
        out.push((glyph, at, up, scale));
        at += face.glyph_hor_advance(glyph).unwrap_or(0) as f64 / em * scale;
    }
    (out, at)
}

struct Outline<'a> {
    out: &'a mut Vec<Seg>,
    to: &'a dyn Fn(f64, f64) -> (f64, f64),
    at: (f64, f64),
}

impl OutlineBuilder for Outline<'_> {
    fn move_to(&mut self, x: f32, y: f32) {
        self.at = (self.to)(x as f64, y as f64);
        self.out.push(Seg::M(self.at.0, self.at.1));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.at = (self.to)(x as f64, y as f64);
        self.out.push(Seg::L(self.at.0, self.at.1));
    }
    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        let (p, q, r) = (self.at, (self.to)(x1 as f64, y1 as f64), (self.to)(x as f64, y as f64));
        let third = |a: f64, b: f64| a + (b - a) * 2.0 / 3.0;
        self.out.push(Seg::C(third(p.0, q.0), third(p.1, q.1), third(r.0, q.0), third(r.1, q.1), r.0, r.1));
        self.at = r;
    }
    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        let (p, q, r) = ((self.to)(x1 as f64, y1 as f64), (self.to)(x2 as f64, y2 as f64), (self.to)(x as f64, y as f64));
        self.out.push(Seg::C(p.0, p.1, q.0, q.1, r.0, r.1));
        self.at = r;
    }
    fn close(&mut self) {
        self.out.push(Seg::Z);
    }
}

fn outline(t: &Text) -> Vec<Seg> {
    let mut out = Vec::new();
    let Ok(face) = Face::parse(if t.bold { BOLD } else { REGULAR }, 0) else { return out };
    let (glyphs, width) = set(&face, &t.s);
    let start = match t.anchor {
        Anchor::Start => 0.0,
        Anchor::Middle => -width / 2.0,
        Anchor::End => -width,
    };
    let em = face.units_per_em() as f64;
    for (glyph, x, up, scale) in glyphs {
        // along the line and up from it, in pixels
        let to = |gx: f64, gy: f64| {
            let (a, b) = ((start + x + gx / em * scale) * t.size, (up + gy / em * scale) * t.size);
            if t.vertical { (t.x - b, t.y - a) } else { (t.x + a, t.y - b) }
        };
        face.outline_glyph(glyph, &mut Outline { out: &mut out, to: &to, at: (0.0, 0.0) });
    }
    out
}

fn items(d: &Doc) -> Vec<Item<'_>> {
    let mut out = Vec::new();
    for op in &d.ops {
        match op {
            Op::Path { subs, fill, stroke } => {
                let mut segs = Vec::new();
                for (pts, closed) in subs.iter().filter(|s| s.0.len() >= 2) {
                    segs.extend(pts.iter().enumerate().map(|(k, &(x, y))| if k == 0 { Seg::M(x, y) } else { Seg::L(x, y) }));
                    if *closed {
                        segs.push(Seg::Z);
                    }
                }
                if !segs.is_empty() {
                    out.push(Item::Shape(segs, fill.as_ref(), stroke.as_ref()));
                }
            }
            Op::Circles { pts, r, fill } => out.extend(pts.iter().map(|&(x, y)| Item::Shape(circle(x, y, *r), Some(fill), None))),
            Op::Rects { rects, fill, stroke, radius } => {
                out.extend(rects.iter().map(|r| Item::Shape(rect(r, *radius), Some(fill), stroke.as_ref())))
            }
            Op::Text(t) => out.push(Item::Ink(outline(t), &t.color)),
            Op::ClipBegin(r) => out.push(Item::Clip(*r)),
            Op::ClipEnd => out.push(Item::Unclip),
        }
    }
    out
}

fn rgb(color: &str) -> [u8; 3] {
    let h = hex(color);
    let at = |i: usize| h.get(2 * i..2 * i + 2).and_then(|s| u8::from_str_radix(s, 16).ok()).unwrap_or(0);
    [at(0), at(1), at(2)]
}

// ------------------------------------------------------------------------------------- PDF

pub(crate) fn pdf(d: &Doc) -> Vec<u8> {
    let (w, h) = (d.w * 0.75, d.h * 0.75);
    // pixels with y down, as points with y up
    let mut c = format!("0.75 0 0 -0.75 0 {h:.3} cm\n");
    let mut alphas: Vec<u32> = vec![];
    let mut state = |out: &mut String, fill: f64, stroke: f64| {
        let key = |a: f64| (a.clamp(0.0, 1.0) * 1000.0).round() as u32;
        let k = key(fill) * 10_000 + key(stroke);
        let at = alphas.iter().position(|&x| x == k).unwrap_or_else(|| {
            alphas.push(k);
            alphas.len() - 1
        });
        let _ = write!(out, "/G{at} gs ");
    };
    let ink = |out: &mut String, color: &str, op: &str| {
        let [r, g, b] = rgb(color).map(|v| v as f64 / 255.0);
        let _ = write!(out, "{r:.3} {g:.3} {b:.3} {op} ");
    };
    let path = |out: &mut String, segs: &[Seg]| {
        for s in segs {
            let _ = match *s {
                Seg::M(x, y) => write!(out, "{x:.2} {y:.2} m "),
                Seg::L(x, y) => write!(out, "{x:.2} {y:.2} l "),
                Seg::C(a, b, p, q, x, y) => write!(out, "{a:.2} {b:.2} {p:.2} {q:.2} {x:.2} {y:.2} c "),
                Seg::Z => write!(out, "h "),
            };
        }
    };
    for item in items(d) {
        match item {
            Item::Shape(segs, fill, stroke) => {
                state(&mut c, fill.map_or(1.0, |p| p.alpha), stroke.map_or(1.0, |s| s.paint.alpha));
                if let Some(p) = fill {
                    ink(&mut c, &p.color, "rg");
                }
                if let Some(s) = stroke {
                    ink(&mut c, &s.paint.color, "RG");
                    let (on, off) = s.dash.unwrap_or((0.0, 0.0));
                    let dash = if s.dash.is_some() { format!("{on:.2} {off:.2}") } else { String::new() };
                    let _ = write!(c, "{:.3} w {} J {} j [{dash}] 0 d ", s.width, s.cap_round as u8, s.join_round as u8);
                }
                path(&mut c, &segs);
                c += match (fill, stroke) {
                    (Some(_), Some(_)) => "B\n",
                    (Some(_), None) => "f\n",
                    (None, Some(_)) => "S\n",
                    (None, None) => "n\n",
                };
            }
            Item::Ink(segs, color) => {
                state(&mut c, 1.0, 1.0);
                ink(&mut c, color, "rg");
                path(&mut c, &segs);
                c += "f\n";
            }
            Item::Clip([x, y, w, h]) => {
                let _ = writeln!(c, "q {x:.2} {y:.2} {w:.2} {h:.2} re W n");
            }
            Item::Unclip => c += "Q\n",
        }
    }
    let mut states = String::new();
    for (i, k) in alphas.iter().enumerate() {
        let _ = write!(states, "/G{i} << /ca {} /CA {} >> ", (k / 10_000) as f64 / 1000.0, (k % 10_000) as f64 / 1000.0);
    }
    let title: String = d.title.encode_utf16().map(|u| format!("{u:04X}")).collect();
    let body = miniz_oxide::deflate::compress_to_vec_zlib(c.as_bytes(), 6);
    let objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>".to_vec(),
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_vec(),
        format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.3} {h:.3}] /Contents 4 0 R /Resources << /ExtGState << {states}>> >> >>").into_bytes(),
        [format!("<< /Length {} /Filter /FlateDecode >>\nstream\n", body.len()).into_bytes(), body, b"\nendstream".to_vec()].concat(),
        format!("<< /Producer (Tuar) /Title <FEFF{title}> >>").into_bytes(),
    ];
    let mut out = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
    let mut at = vec![];
    for (i, o) in objects.iter().enumerate() {
        at.push(out.len());
        out.extend(format!("{} 0 obj\n", i + 1).into_bytes());
        out.extend(o);
        out.extend(b"\nendobj\n");
    }
    let xref = out.len();
    let mut end = format!("xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1);
    for a in at {
        let _ = write!(end, "{a:010} 00000 n \n");
    }
    let _ = write!(end, "trailer\n<< /Size {} /Root 1 0 R /Info 5 0 R >>\nstartxref\n{xref}\n%%EOF\n", objects.len() + 1);
    out.extend(end.into_bytes());
    out
}

// ------------------------------------------------------------------------------------- PNG

/// `scale` output pixels per layout pixel.
pub(crate) fn png(d: &Doc, scale: f64) -> Result<Vec<u8>, String> {
    use tiny_skia as sk;
    let (w, h) = ((d.w * scale).round() as u32, (d.h * scale).round() as u32);
    let mut map = sk::Pixmap::new(w, h).ok_or("the image is too large")?;
    map.fill(sk::Color::WHITE);
    let to = sk::Transform::from_scale(scale as f32, scale as f32);
    let build = |segs: &[Seg]| {
        let mut b = sk::PathBuilder::new();
        for s in segs {
            match *s {
                Seg::M(x, y) => b.move_to(x as f32, y as f32),
                Seg::L(x, y) => b.line_to(x as f32, y as f32),
                Seg::C(a, c, p, q, x, y) => b.cubic_to(a as f32, c as f32, p as f32, q as f32, x as f32, y as f32),
                Seg::Z => b.close(),
            }
        }
        b.finish()
    };
    let colour = |color: &str, alpha: f64| {
        let [r, g, b] = rgb(color);
        let mut p = sk::Paint { anti_alias: true, ..Default::default() };
        p.set_color_rgba8(r, g, b, (alpha.clamp(0.0, 1.0) * 255.0).round() as u8);
        p
    };
    let mut clips: Vec<sk::Mask> = vec![];
    for item in items(d) {
        let mask = clips.last();
        match item {
            Item::Shape(segs, fill, stroke) => {
                let Some(path) = build(&segs) else { continue };
                if let Some(p) = fill {
                    map.fill_path(&path, &colour(&p.color, p.alpha), sk::FillRule::Winding, to, mask);
                }
                if let Some(s) = stroke {
                    let st = sk::Stroke {
                        width: s.width as f32,
                        line_cap: if s.cap_round { sk::LineCap::Round } else { sk::LineCap::Butt },
                        line_join: if s.join_round { sk::LineJoin::Round } else { sk::LineJoin::Miter },
                        dash: s.dash.and_then(|(on, off)| sk::StrokeDash::new(vec![on as f32, off as f32], 0.0)),
                        ..Default::default()
                    };
                    map.stroke_path(&path, &colour(&s.paint.color, s.paint.alpha), &st, to, mask);
                }
            }
            Item::Ink(segs, color) => {
                if let Some(path) = build(&segs) {
                    map.fill_path(&path, &colour(color, 1.0), sk::FillRule::Winding, to, mask);
                }
            }
            Item::Clip(r) => {
                let mut m = match mask {
                    Some(m) => m.clone(),
                    None => sk::Mask::new(w, h).ok_or("the image is too large")?,
                };
                if let Some(path) = build(&rect(&r, 0.0)) {
                    if mask.is_some() {
                        m.intersect_path(&path, sk::FillRule::Winding, true, to);
                    } else {
                        m.fill_path(&path, sk::FillRule::Winding, true, to);
                    }
                }
                clips.push(m);
            }
            Item::Unclip => {
                clips.pop();
            }
        }
    }
    map.encode_png().map_err(|e| e.to_string())
}
