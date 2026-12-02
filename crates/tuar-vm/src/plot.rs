//! Small, dependency-free SVG backend for the Tuar plotting standard library.
//! Plot construction stays in stdlib/plotting.tuar; this module only validates and renders it.
use crate::builtins::{Kw, nargs, no_method};
use crate::interp::{Interp, R};
use crate::value::{ArrData, Value};
use std::fmt::Write;

struct Series {
    x: Vec<f64>,
    y: Vec<f64>,
    kind: String,
    bar_half_width: f64,
    color: String,
    label: String,
}
struct Panel {
    series: Vec<Series>,
    title: String,
    xlabel: String,
    ylabel: String,
}

fn fields<'a>(
    it: &Interp,
    v: &'a Value,
    name: &str,
    n: usize,
) -> Result<&'a [Value], crate::interp::Ctrl> {
    let Value::Struct(s) = v else {
        return Err(no_method(it, "svg", &[v.clone()]));
    };
    let def = &it.types.structs[s.def as usize];
    if &*def.name != name || s.fields.len() != n {
        return Err(no_method(it, "svg", &[v.clone()]));
    }
    Ok(&s.fields)
}
fn string<'a>(it: &Interp, v: &'a Value) -> Result<&'a str, crate::interp::Ctrl> {
    match v {
        Value::Str(s) => Ok(s),
        _ => Err(it.err("ArgumentError: plot labels and colors must be strings")),
    }
}
fn number(it: &Interp, v: &Value) -> Result<f64, crate::interp::Ctrl> {
    v.as_f64()
        .ok_or_else(|| it.err("ArgumentError: plot dimensions must be numbers"))
}
fn vector(it: &Interp, v: &Value) -> Result<Vec<f64>, crate::interp::Ctrl> {
    let Value::Arr(a) = v else {
        return Err(it.err("ArgumentError: plot coordinates must be vectors"));
    };
    if a.dims.len() != 1 {
        return Err(it.err("ArgumentError: plot coordinates must be vectors"));
    }
    match &a.data {
        ArrData::F64(xs) => Ok(xs.clone()),
        ArrData::I64(xs) => Ok(xs.iter().map(|&x| x as f64).collect()),
        _ => Err(it.err("ArgumentError: plot coordinates must be numeric vectors")),
    }
}
fn parse_plot(it: &Interp, v: &Value) -> Result<Panel, crate::interp::Ctrl> {
    let f = fields(it, v, "Plot", 6)?;
    let Value::Arr(a) = &f[0] else {
        return Err(it.err("ArgumentError: plot series must be a vector"));
    };
    let ArrData::Any(items) = &a.data else {
        return Err(it.err("ArgumentError: plot series must be a vector"));
    };
    let mut series = Vec::with_capacity(items.len());
    for item in items {
        let s = fields(it, item, "PlotSeries", 5)?;
        let x = vector(it, &s[0])?;
        let y = vector(it, &s[1])?;
        if x.len() != y.len() {
            return Err(it.err("DimensionMismatch: plot x and y must have the same length"));
        }
        let kind = match &s[2] {
            Value::Sym(s) => s.to_string(),
            _ => return Err(it.err("ArgumentError: plot kind must be a symbol")),
        };
        if !matches!(kind.as_str(), "scatter" | "lines" | "bar") {
            return Err(it.err("ArgumentError: unsupported plot kind"));
        }
        let color = string(it, &s[3])?.to_string();
        if !valid_color(&color) {
            return Err(it.err("ArgumentError: color must be a name or #RRGGBB"));
        }
        let label = string(it, &s[4])?.to_string();
        let bar_half_width = if kind == "bar" {
            let mut sorted: Vec<_> = x.iter().copied().filter(|x| x.is_finite()).collect();
            sorted.sort_unstable_by(f64::total_cmp);
            sorted.windows(2)
                .map(|pair| pair[1] - pair[0])
                .filter(|&gap| gap > 0.0 && gap.is_finite())
                .reduce(f64::min)
                .unwrap_or(1.0) * 0.4
        } else {
            0.0
        };
        series.push(Series {
            bar_half_width,
            x,
            y,
            kind,
            color,
            label,
        });
    }
    Ok(Panel {
        series,
        title: string(it, &f[1])?.into(),
        xlabel: string(it, &f[2])?.into(),
        ylabel: string(it, &f[3])?.into(),
    })
}
fn valid_color(s: &str) -> bool {
    if s.len() == 7 && s.starts_with('#') {
        return s[1..].bytes().all(|b| b.is_ascii_hexdigit());
    }
    !s.is_empty() && s.len() <= 32 && s.bytes().all(|b| b.is_ascii_alphabetic())
}
fn escape(s: &str) -> String {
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
fn limits(p: &Panel) -> Option<(f64, f64, f64, f64)> {
    let (mut x0, mut x1, mut y0, mut y1) = (
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
    );
    for s in &p.series {
        for (&x, &y) in s.x.iter().zip(&s.y) {
            if x.is_finite() && y.is_finite() {
                x0 = x0.min(x - s.bar_half_width);
                x1 = x1.max(x + s.bar_half_width);
                y0 = y0.min(y);
                y1 = y1.max(y);
                if s.kind == "bar" {
                    y0 = y0.min(0.0);
                    y1 = y1.max(0.0);
                }
            }
        }
    }
    if !x0.is_finite() {
        return None;
    }
    let dx = if x0 == x1 { x0.abs().max(1.0) } else { x1 - x0 };
    let dy = if y0 == y1 { y0.abs().max(1.0) } else { y1 - y0 };
    Some((
        x0 - 0.05 * dx,
        x1 + 0.05 * dx,
        y0 - 0.05 * dy,
        y1 + 0.05 * dy,
    ))
}
fn ticks(lo: f64, hi: f64) -> Vec<f64> {
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 {
        return vec![];
    }
    let raw = span / 5.0;
    let mag = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 2.5, 5.0, 10.0]
        .into_iter()
        .map(|v| v * mag)
        .min_by(|a, b| (a - raw).abs().total_cmp(&(b - raw).abs()))
        .unwrap();
    let first = (lo / step).ceil() as i64;
    let last = (hi / step).floor() as i64;
    if last - first > 20 {
        return vec![];
    }
    (first..=last).map(|k| k as f64 * step).collect()
}
fn tick_label(v: f64) -> String {
    if v == 0.0 {
        return "0".into();
    }
    if v.abs() >= 1e5 || v.abs() < 1e-3 {
        format!("{v:.1e}")
    } else {
        format!("{v:.4}")
            .trim_end_matches('0')
            .trim_end_matches('.')
            .to_string()
    }
}
/// A 3D series. Point and line series have `nx == 0`; a grid (surface, wireframe) has
/// `z[i + nx * j]` at `(x[i], y[j])`.
struct Series3 {
    x: Vec<f64>,
    y: Vec<f64>,
    z: Vec<f64>,
    nx: usize,
    kind: String,
    color: String,
    label: String,
}
struct Panel3 {
    series: Vec<Series3>,
    title: String,
    labels: [String; 3],
    azimuth: f64,
    elevation: f64,
}
enum Pane {
    P2(Panel),
    P3(Panel3),
}
impl Pane {
    fn title(&self) -> &str {
        match self {
            Pane::P2(p) => &p.title,
            Pane::P3(p) => &p.title,
        }
    }
}

fn parse_plot3(it: &Interp, v: &Value) -> Result<Panel3, crate::interp::Ctrl> {
    let f = fields(it, v, "Plot3", 9)?;
    let Value::Arr(a) = &f[0] else {
        return Err(it.err("ArgumentError: plot series must be a vector"));
    };
    let ArrData::Any(items) = &a.data else {
        return Err(it.err("ArgumentError: plot series must be a vector"));
    };
    let mut series = Vec::with_capacity(items.len());
    for item in items {
        let s = fields(it, item, "PlotSeries3", 7)?;
        let (x, y, z) = (vector(it, &s[0])?, vector(it, &s[1])?, vector(it, &s[2])?);
        let nx = number(it, &s[3])? as usize;
        let kind = match &s[4] {
            Value::Sym(s) => s.to_string(),
            _ => return Err(it.err("ArgumentError: plot kind must be a symbol")),
        };
        let grid = kind == "surface" || kind == "wireframe";
        let ok = match kind.as_str() {
            "scatter" | "lines" => nx == 0 && x.len() == y.len() && y.len() == z.len(),
            "surface" | "wireframe" => nx == x.len() && nx >= 2 && y.len() >= 2 && z.len() == nx * y.len(),
            _ => return Err(it.err("ArgumentError: unsupported 3D plot kind")),
        };
        if !ok {
            return Err(it.err(if grid {
                "DimensionMismatch: surface z must be length(x) × length(y)"
            } else {
                "DimensionMismatch: plot x, y and z must have the same length"
            }));
        }
        let color = string(it, &s[5])?.to_string();
        if !valid_color(&color) {
            return Err(it.err("ArgumentError: color must be a name or #RRGGBB"));
        }
        let label = string(it, &s[6])?.to_string();
        series.push(Series3 { x, y, z, nx, kind, color, label });
    }
    let (azimuth, elevation) = (number(it, &f[5])?, number(it, &f[6])?);
    if !azimuth.is_finite() || !(-90.0..=90.0).contains(&elevation) {
        return Err(it.err("ArgumentError: elevation must be between -90 and 90 degrees"));
    }
    Ok(Panel3 {
        series,
        title: string(it, &f[1])?.into(),
        labels: [string(it, &f[2])?.into(), string(it, &f[3])?.into(), string(it, &f[4])?.into()],
        azimuth,
        elevation,
    })
}
fn parse_pane(it: &Interp, v: &Value) -> Result<Pane, crate::interp::Ctrl> {
    if let Value::Struct(s) = v
        && &*it.types.structs[s.def as usize].name == "Plot3"
    {
        return Ok(Pane::P3(parse_plot3(it, v)?));
    }
    Ok(Pane::P2(parse_plot(it, v)?))
}

/// FNV-1a over the plot contents: clip-path ids stay unique when several SVGs are inlined in one
/// page, and the output stays deterministic.
fn doc_hash(panels: &[Pane], w: f64, h: f64, title: &str) -> u32 {
    let mut hash: u32 = 0x811c9dc5;
    let mut eat = |b: &[u8]| {
        for &x in b {
            hash = (hash ^ x as u32).wrapping_mul(0x01000193);
        }
    };
    eat(&w.to_bits().to_le_bytes());
    eat(&h.to_bits().to_le_bytes());
    eat(title.as_bytes());
    for p in panels {
        eat(p.title().as_bytes());
        match p {
            Pane::P2(p) => {
                for s in &p.series {
                    eat(s.kind.as_bytes());
                    eat(s.label.as_bytes());
                    for v in s.x.iter().chain(&s.y) {
                        eat(&v.to_bits().to_le_bytes());
                    }
                }
            }
            Pane::P3(p) => {
                eat(&p.azimuth.to_bits().to_le_bytes());
                eat(&p.elevation.to_bits().to_le_bytes());
                for s in &p.series {
                    eat(s.kind.as_bytes());
                    eat(s.label.as_bytes());
                    for v in s.x.iter().chain(&s.y).chain(&s.z) {
                        eat(&v.to_bits().to_le_bytes());
                    }
                }
            }
        }
    }
    hash
}

/// Labeled series, laid out right to left from `right`; points get a dot, lines a stroke.
fn legend<'a>(out: &mut String, items: impl DoubleEndedIterator<Item = (&'a str, &'a str, bool)>, right: f64, top: f64) {
    let mut lx = right;
    for (label, color, point) in items.rev().filter(|s| !s.0.is_empty()) {
        lx -= 27.0 + label.chars().count() as f64 * 7.0;
        if point {
            let _ = write!(out, "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3\" fill=\"{color}\"/>", lx + 7.0, top + 43.0);
        } else {
            let _ = write!(out, "<path d=\"M{lx:.1} {:.1}h14\" stroke=\"{color}\" stroke-width=\"2.5\"/>", top + 43.0);
        }
        let _ = write!(
            out,
            "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"11\" fill=\"#445c69\">{}</text>",
            lx + 18.0,
            top + 46.5,
            escape(label)
        );
        lx -= 9.0;
    }
}

/// Viridis at `t` in [0, 1], as #rrggbb.
fn viridis(t: f64) -> String {
    const STOPS: [[f64; 3]; 6] = [
        [68.0, 1.0, 84.0],
        [65.0, 68.0, 135.0],
        [42.0, 120.0, 142.0],
        [34.0, 168.0, 132.0],
        [122.0, 209.0, 81.0],
        [253.0, 231.0, 37.0],
    ];
    let t = if t.is_finite() { t.clamp(0.0, 1.0) } else { 0.0 } * 5.0;
    let i = (t.floor() as usize).min(4);
    let f = t - i as f64;
    let c = |k: usize| (STOPS[i][k] + f * (STOPS[i + 1][k] - STOPS[i][k])).round() as u8;
    format!("#{:02x}{:02x}{:02x}", c(0), c(1), c(2))
}

/// Something drawn in a 3D panel, with its distance from the viewer (larger is farther).
enum Prim {
    Face([(f64, f64); 4], String, String),
    Dot(f64, f64, String),
    Seg(f64, f64, f64, f64, String),
}

/// An orthographic view of a 3D panel. Data are scaled to the cube [-1, 1]^3, turned by the
/// azimuth about z and tilted by the elevation, then fitted into the panel.
fn render_panel3(out: &mut String, p: &Panel3, left: f64, top: f64, width: f64, height: f64) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    let mut see = |q: [f64; 3]| {
        if q.iter().all(|v| v.is_finite()) {
            for k in 0..3 {
                lo[k] = lo[k].min(q[k]);
                hi[k] = hi[k].max(q[k]);
            }
        }
    };
    for s in &p.series {
        if s.nx == 0 {
            for i in 0..s.x.len() {
                see([s.x[i], s.y[i], s.z[i]]);
            }
        } else {
            for j in 0..s.y.len() {
                for i in 0..s.nx {
                    see([s.x[i], s.y[j], s.z[i + s.nx * j]]);
                }
            }
        }
    }
    let _ = write!(
        out,
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"16\" font-weight=\"600\" fill=\"#173244\">{}</text>",
        left + 18.0,
        top + 23.0,
        escape(&p.title)
    );
    if !lo[0].is_finite() {
        let _ = write!(
            out,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#64748b\" font-size=\"14\">No finite data</text>",
            left + 20.0,
            top + height / 2.0
        );
        return;
    }
    for k in 0..3 {
        if lo[k] == hi[k] {
            let d = 0.5 * lo[k].abs().max(1.0);
            lo[k] -= d;
            hi[k] += d;
        }
    }
    let (sa, ca) = p.azimuth.to_radians().sin_cos();
    let (se, ce) = p.elevation.to_radians().sin_cos();
    // unit-cube coordinates -> (screen right, screen up, depth)
    let view = |u: f64, v: f64, w: f64| {
        let back = u * sa + v * ca;
        (u * ca - v * sa, w * ce + back * se, back * ce - w * se)
    };
    let unit = |q: [f64; 3]| {
        let n = |k: usize| 2.0 * (q[k] - lo[k]) / (hi[k] - lo[k]) - 1.0;
        (n(0), n(1), n(2))
    };
    let corners: Vec<[f64; 3]> = (0..8)
        .map(|c| [if c & 1 == 0 { -1.0 } else { 1.0 }, if c & 2 == 0 { -1.0 } else { 1.0 }, if c & 4 == 0 { -1.0 } else { 1.0 }])
        .collect();
    let proj: Vec<(f64, f64, f64)> = corners.iter().map(|c| view(c[0], c[1], c[2])).collect();
    let (mut r0, mut r1, mut u0, mut u1) = (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
    for &(r, u, _) in &proj {
        r0 = r0.min(r);
        r1 = r1.max(r);
        u0 = u0.min(u);
        u1 = u1.max(u);
    }
    let (al, ar, at, ab) = (left + 70.0, left + width - 50.0, top + 50.0, top + height - 50.0);
    let scale = ((ar - al) / (r1 - r0)).min((ab - at) / (u1 - u0));
    let (cx, cy) = ((al + ar) / 2.0, (at + ab) / 2.0);
    let (mr, mu) = ((r0 + r1) / 2.0, (u0 + u1) / 2.0);
    let screen = |(r, u, d): (f64, f64, f64)| (cx + (r - mr) * scale, cy - (u - mu) * scale, d);
    let at3 = |u: f64, v: f64, w: f64| screen(view(u, v, w));

    // box: the nine edges not meeting the corner nearest the viewer
    let near = (0..8).min_by(|&a, &b| proj[a].2.total_cmp(&proj[b].2)).unwrap();
    for a in 0..8usize {
        for bit in [1usize, 2, 4] {
            let b = a | bit;
            if a & bit == 0 && a != near && b != near {
                let (p0, p1) = (screen(proj[a]), screen(proj[b]));
                let _ = write!(
                    out,
                    "<path d=\"M{:.2} {:.2}L{:.2} {:.2}\" stroke=\"#c5d0d5\" stroke-width=\"1\"/>",
                    p0.0, p0.1, p1.0, p1.1
                );
            }
        }
    }
    // axes: x and y along the front bottom edges, z up the leftmost vertical edge
    let nc = corners[near];
    let side = (0..4)
        .map(|c| corners[c])
        .filter(|c| c[0] != nc[0] || c[1] != nc[1])
        .min_by(|a, b| view(a[0], a[1], -1.0).0.total_cmp(&view(b[0], b[1], -1.0).0))
        .unwrap();
    let axes: [(usize, Box<dyn Fn(f64) -> [f64; 3]>); 3] = [
        (0, Box::new(move |t| [t, nc[1], -1.0])),
        (1, Box::new(move |t| [nc[0], t, -1.0])),
        (2, Box::new(move |t| [side[0], side[1], t])),
    ];
    for (k, edge) in &axes {
        let k = *k;
        let away = |q: [f64; 3], gap: f64| {
            let (x, y, _) = at3(q[0], q[1], q[2]);
            let (dx, dy) = (x - cx, y - cy);
            let n = (dx * dx + dy * dy).sqrt().max(1e-9);
            (x + gap * dx / n, y + gap * dy / n)
        };
        let anchor = if k == 2 { "end" } else { "middle" };
        // corners shared with another labeled axis: no tick there, or the labels collide
        let shared = [nc[0], nc[1], -1.0][k];
        for t in ticks(lo[k], hi[k]) {
            let tt = 2.0 * (t - lo[k]) / (hi[k] - lo[k]) - 1.0;
            if (tt - shared).abs() < 0.08 {
                continue;
            }
            let q = edge(tt);
            let (x, y) = away(q, 14.0);
            let _ = write!(
                out,
                "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"{anchor}\" font-size=\"10\" fill=\"#546674\">{}</text>",
                y + 3.5,
                escape(&tick_label(t))
            );
        }
        if !p.labels[k].is_empty() {
            let (x, y) = away(edge(0.0), 38.0);
            let _ = write!(
                out,
                "<text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"13\" fill=\"#273e4a\">{}</text>",
                y + 4.0,
                escape(&p.labels[k])
            );
        }
    }

    // data, farthest first (painter's algorithm)
    let mut prims: Vec<(f64, Prim)> = Vec::new();
    for s in &p.series {
        if s.nx == 0 {
            let pts: Vec<Option<(f64, f64, f64)>> = (0..s.x.len())
                .map(|i| {
                    let q = [s.x[i], s.y[i], s.z[i]];
                    q.iter().all(|v| v.is_finite()).then(|| {
                        let (u, v, w) = unit(q);
                        at3(u, v, w)
                    })
                })
                .collect();
            if s.kind == "scatter" {
                for &(x, y, d) in pts.iter().flatten() {
                    prims.push((d, Prim::Dot(x, y, s.color.clone())));
                }
            } else {
                for w in pts.windows(2) {
                    if let (Some(a), Some(b)) = (w[0], w[1]) {
                        prims.push(((a.2 + b.2) / 2.0, Prim::Seg(a.0, a.1, b.0, b.1, s.color.clone())));
                    }
                }
            }
        } else {
            let g = |i: usize, j: usize| {
                let q = [s.x[i], s.y[j], s.z[i + s.nx * j]];
                q.iter().all(|v| v.is_finite()).then(|| {
                    let (u, v, w) = unit(q);
                    (at3(u, v, w), q[2])
                })
            };
            for j in 0..s.y.len() - 1 {
                for i in 0..s.nx - 1 {
                    let (Some(a), Some(b), Some(c), Some(d)) = (g(i, j), g(i + 1, j), g(i + 1, j + 1), g(i, j + 1)) else {
                        continue;
                    };
                    let depth = (a.0.2 + b.0.2 + c.0.2 + d.0.2) / 4.0;
                    let quad = [(a.0.0, a.0.1), (b.0.0, b.0.1), (c.0.0, c.0.1), (d.0.0, d.0.1)];
                    let (fill, stroke) = if s.kind == "wireframe" {
                        ("white".to_string(), s.color.clone())
                    } else if s.color == "viridis" {
                        let zm = (a.1 + b.1 + c.1 + d.1) / 4.0;
                        (viridis((zm - lo[2]) / (hi[2] - lo[2])), "#1f2d33".to_string())
                    } else {
                        (s.color.clone(), "#1f2d33".to_string())
                    };
                    prims.push((depth, Prim::Face(quad, fill, stroke)));
                }
            }
        }
    }
    prims.sort_by(|a, b| b.0.total_cmp(&a.0));
    for (_, prim) in &prims {
        let _ = match prim {
            Prim::Face(q, fill, stroke) => write!(
                out,
                "<path d=\"M{:.2} {:.2}L{:.2} {:.2}L{:.2} {:.2}L{:.2} {:.2}Z\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-opacity=\"{}\" stroke-width=\"0.6\"/>",
                q[0].0, q[0].1, q[1].0, q[1].1, q[2].0, q[2].1, q[3].0, q[3].1,
                if fill == "white" { "1" } else { "0.25" }
            ),
            Prim::Dot(x, y, c) => write!(out, "<circle cx=\"{x:.2}\" cy=\"{y:.2}\" r=\"3\" fill=\"{c}\" fill-opacity=\"0.85\"/>"),
            Prim::Seg(x0, y0, x1, y1, c) => write!(
                out,
                "<path d=\"M{x0:.2} {y0:.2}L{x1:.2} {y1:.2}\" stroke=\"{c}\" stroke-width=\"1.7\" stroke-linecap=\"round\"/>"
            ),
        };
    }
    legend(
        out,
        p.series
            .iter()
            .map(|s| (s.label.as_str(), if s.color == "viridis" { "#2a788e" } else { s.color.as_str() }, s.kind == "scatter")),
        left + width - 22.0,
        top,
    );
}
fn render_panel(
    out: &mut String,
    p: &Panel,
    id: &str,
    left: f64,
    top: f64,
    width: f64,
    height: f64,
) {
    let Some((x0, x1, y0, y1)) = limits(p) else {
        let _ = write!(
            out,
            "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#64748b\" font-size=\"14\">No finite data</text>",
            left + 20.0,
            top + height / 2.0
        );
        return;
    };
    let pl = left + 72.0;
    let pr = left + width - 22.0;
    let pt = top + 57.0;
    let pb = top + height - 57.0;
    let sx = |x: f64| pl + (x - x0) / (x1 - x0) * (pr - pl);
    let sy = |y: f64| pb - (y - y0) / (y1 - y0) * (pb - pt);
    let _ = write!(
        out,
        "<defs><clipPath id=\"clip{id}\"><rect x=\"{pl:.2}\" y=\"{pt:.2}\" width=\"{:.2}\" height=\"{:.2}\"/></clipPath></defs>",
        pr - pl,
        pb - pt
    );
    let _ = write!(
        out,
        "<text x=\"{:.1}\" y=\"{:.1}\" font-size=\"16\" font-weight=\"600\" fill=\"#173244\">{}</text>",
        left + 18.0,
        top + 23.0,
        escape(&p.title)
    );
    legend(
        out,
        p.series.iter().map(|s| (s.label.as_str(), s.color.as_str(), s.kind == "scatter")),
        pr,
        top,
    );
    for t in ticks(y0, y1) {
        let y = sy(t);
        let _ = write!(
            out,
            "<path d=\"M{pl:.2} {y:.2}H{pr:.2}\" stroke=\"#e1e8ea\"/><text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"end\" font-size=\"11\" fill=\"#546674\">{}</text>",
            pl - 7.0,
            y + 4.0,
            escape(&tick_label(t))
        );
    }
    for t in ticks(x0, x1) {
        let x = sx(t);
        let _ = write!(
            out,
            "<path d=\"M{x:.2} {pt:.2}V{pb:.2}\" stroke=\"#edf0f0\"/><text x=\"{x:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"11\" fill=\"#546674\">{}</text>",
            pb + 18.0,
            escape(&tick_label(t))
        );
    }
    let _ = write!(
        out,
        "<path d=\"M{pl:.2} {pt:.2}V{pb:.2}H{pr:.2}\" fill=\"none\" stroke=\"#536b78\" stroke-width=\"1.2\"/>"
    );
    let _ = write!(out, "<g clip-path=\"url(#clip{id})\">");
    for s in &p.series {
        if s.kind == "scatter" {
            for (&x, &y) in s.x.iter().zip(&s.y) {
                if x.is_finite() && y.is_finite() {
                    let _ = write!(
                        out,
                        "<circle cx=\"{:.2}\" cy=\"{:.2}\" r=\"2.8\" fill=\"{}\" fill-opacity=\"0.70\"/>",
                        sx(x),
                        sy(y),
                        s.color
                    );
                }
            }
        } else if s.kind == "bar" {
            let base = sy(0.0);
            for (&x, &y) in s.x.iter().zip(&s.y) {
                if x.is_finite() && y.is_finite() {
                    let left = sx(x - s.bar_half_width);
                    let right = sx(x + s.bar_half_width);
                    let height = sy(y);
                    let _ = write!(
                        out,
                        "<rect x=\"{left:.2}\" y=\"{:.2}\" width=\"{:.2}\" height=\"{:.2}\" fill=\"{}\"/>",
                        height.min(base),
                        right - left,
                        (height - base).abs(),
                        s.color
                    );
                }
            }
        } else {
            let mut open = false;
            let _ = write!(out, "<path d=\"");
            for (&x, &y) in s.x.iter().zip(&s.y) {
                if x.is_finite() && y.is_finite() {
                    let _ = write!(
                        out,
                        "{}{:.2} {:.2} ",
                        if open { "L" } else { "M" },
                        sx(x),
                        sy(y)
                    );
                    open = true;
                } else {
                    open = false;
                }
            }
            let _ = write!(
                out,
                "\" fill=\"none\" stroke=\"{}\" stroke-width=\"1.7\" stroke-linejoin=\"round\"/>",
                s.color
            );
        }
    }
    out.push_str("</g>");
    let _ = write!(
        out,
        "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"13\" fill=\"#273e4a\">{}</text>",
        (pl + pr) / 2.0,
        top + height - 9.0,
        escape(&p.xlabel)
    );
    let _ = write!(
        out,
        "<text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"middle\" transform=\"rotate(-90 {:.2} {:.2})\" font-size=\"13\" fill=\"#273e4a\">{}</text>",
        left + 16.0,
        (pt + pb) / 2.0,
        left + 16.0,
        (pt + pb) / 2.0,
        escape(&p.ylabel)
    );
}

pub fn b_svg(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "svg", a, 1, 1)?;
    let (panels, cols, w, h, title) = if let Value::Struct(s) = &a[0] {
        let name = &*it.types.structs[s.def as usize].name;
        if name == "Plot" || name == "Plot3" {
            let (n, wi) = if name == "Plot" { (6, 4) } else { (9, 7) };
            let f = fields(it, &a[0], name, n)?;
            (
                vec![parse_pane(it, &a[0])?],
                1,
                number(it, &f[wi])?,
                number(it, &f[wi + 1])?,
                String::new(),
            )
        } else if name == "PlotFigure" {
            let f = fields(it, &a[0], "PlotFigure", 5)?;
            let Value::Arr(arr) = &f[0] else {
                return Err(it.err("ArgumentError: figure panels must be a vector"));
            };
            let ArrData::Any(items) = &arr.data else {
                return Err(it.err("ArgumentError: figure panels must be a vector"));
            };
            let mut panels = Vec::with_capacity(items.len());
            for p in items {
                panels.push(parse_pane(it, p)?);
            }
            let cols = number(it, &f[1])? as usize;
            (
                panels,
                cols,
                number(it, &f[2])?,
                number(it, &f[3])?,
                string(it, &f[4])?.to_string(),
            )
        } else {
            return Err(no_method(it, "svg", a));
        }
    } else {
        return Err(no_method(it, "svg", a));
    };
    if panels.is_empty()
        || cols == 0
        || cols > panels.len()
        || !w.is_finite()
        || !h.is_finite()
        || !(200.0..=4000.0).contains(&w)
        || !(150.0..=4000.0).contains(&h)
    {
        return Err(it.err("ArgumentError: invalid plot size or panel layout"));
    }
    let rows = panels.len().div_ceil(cols);
    let head = if title.is_empty() { 0.0 } else { 34.0 };
    let pw = w / cols as f64;
    let ph = (h - head) / rows as f64;
    if pw < 200.0 || ph < 150.0 {
        return Err(it.err("ArgumentError: figure panels are too small"));
    }
    let mut out = String::with_capacity(
        4096 + panels
            .iter()
            .map(|p| match p {
                Pane::P2(p) => p.series.iter().map(|s| s.x.len() * 48).sum::<usize>(),
                Pane::P3(p) => p.series.iter().map(|s| s.z.len() * 110).sum::<usize>(),
            })
            .sum::<usize>(),
    );
    let _ = write!(
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{w:.0}\" height=\"{h:.0}\" viewBox=\"0 0 {w:.0} {h:.0}\" role=\"img\" font-family=\"Arial, sans-serif\"><rect width=\"100%\" height=\"100%\" fill=\"white\"/>"
    );
    let name = if title.is_empty() { panels[0].title() } else { &title };
    if !name.is_empty() {
        let _ = write!(out, "<title>{}</title>", escape(name));
    }
    if !title.is_empty() {
        let _ = write!(
            out,
            "<text x=\"20\" y=\"24\" font-size=\"18\" font-weight=\"600\" fill=\"#173244\">{}</text>",
            escape(&title)
        );
    }
    let hash = doc_hash(&panels, w, h, &title);
    for (i, p) in panels.iter().enumerate() {
        let (left, top) = ((i % cols) as f64 * pw, head + (i / cols) as f64 * ph);
        match p {
            Pane::P2(p) => render_panel(&mut out, p, &format!("j{hash:08x}-{i}"), left, top, pw, ph),
            Pane::P3(p) => render_panel3(&mut out, p, left, top, pw, ph),
        }
    }
    out.push_str("</svg>");
    Ok(Value::str(&out))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str) -> String {
        let mut it = Interp::new();
        let value = it
            .run_source(source)
            .unwrap_or_else(|e| panic!("{}", it.format_error(&e)));
        let Value::Str(svg) = value else {
            panic!("plot did not return SVG")
        };
        svg.to_string()
    }

    #[test]
    fn scatter_escapes_text_and_skips_nonfinite_points() {
        let svg = render("svg(scatter([1.0, 2.0], [1.0, NaN]; title = \"A < B & C\"))");
        assert!(svg.contains("A &lt; B &amp; C"));
        assert_eq!(svg.matches("<circle ").count(), 1);
        assert!(svg.contains("font-family=\"Arial, sans-serif\""));
        assert!(svg.contains("<title>A &lt; B &amp; C</title>"));
        // clip ids depend on the data, so two inlined plots don't share them
        let other = render("svg(scatter([1.0, 3.0], [1.0, 2.0]))");
        let id = |s: &str| s.split("clipPath id=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
        assert_ne!(id(&svg), id(&other));
    }

    #[test]
    fn model_and_chain_plots_have_expected_panels() {
        let model = render("m = lm([1.0 1; 1 2; 1 3; 1 4], [1.1, 2.0, 2.9, 4.2]); svg(plot(m))");
        assert_eq!(model.matches("<clipPath ").count(), 2);
        assert!(model.contains("Normal Q-Q"));
        let trace = render(
            "c = NutsChains([\"slope\"], reshape([0.1, 0.2, 0.3, 0.2, 0.3, 0.4], 6, 1), zeros(6, 7), 2, zeros(2, 2)); svg(traceplot(c; parameter = \"slope\"))",
        );
        assert!(trace.contains("Chain 1"));
        assert!(trace.contains("Chain 2"));
    }

    #[test]
    fn surface_and_scatter3_render_depth_sorted_primitives() {
        let svg = render(
            "p = surface(-1:0.5:1, -1:0.5:1, (x, y) -> x^2 - y^2; title = \"Saddle\");              p = scatter3(p, [0.0, NaN], [0.0, 0.0], [0.0, 1.0]; label = \"pt\"); svg(p)",
        );
        assert!(svg.contains("<title>Saddle</title>"));
        assert_eq!(svg.matches("Z\" fill=\"#").count(), 16); // 4 × 4 faces, viridis-filled
        assert_eq!(svg.matches("<circle ").count(), 2); // one finite point + its legend dot
        let wire = render("svg(wireframe(1:3, 1:2, [1.0 2; 3 4; 5 6]; azimuth = 30, elevation = 60))");
        assert_eq!(wire.matches("fill=\"white\" stroke=").count(), 2);
    }
}
