//! Small, dependency-free SVG backend for the Tuar plotting standard library.
//! Plot construction stays in stdlib/plotting.tuar; this module only validates and renders it.
//! The default look lives here: recessive grid and axes, text in a few ink colours (never the
//! series colour), margins sized to the tick labels, titles and legends present.
use crate::builtins::{Kw, nargs, no_method};
use crate::interp::{Ctrl, Interp, R};
use crate::plotdraw::{self, Anchor, Canvas, Doc, Format, Op, Stroke, paint, stroke};
use crate::value::{ArrData, Value};

// ink colours
const INK_TITLE: &str = "#1b2a33";
const INK_LABEL: &str = "#2f414c";
const INK_TICK: &str = "#566873";
const INK_LEGEND: &str = "#3b4d58";
pub(crate) const GRID_Y: &str = "#e4e9ec";
pub(crate) const GRID_X: &str = "#eef2f4";
pub(crate) const AXIS: &str = "#a3b2ba";

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Lines,
    Scatter,
    Band,
    Rect,
    Segments,
    HLine,
    VLine,
    Text,
    /// text centred on its point
    Label,
    /// a filled shape
    Polygon,
}

struct Series {
    kind: Kind,
    x: Vec<f64>,
    y: Vec<f64>,
    x2: Vec<f64>,
    y2: Vec<f64>,
    text: Vec<String>,
    color: String,
    alpha: f64,
    width: f64,
    dash: bool,
    label: String,
}
struct Panel {
    series: Vec<Series>,
    title: String,
    xlabel: String,
    ylabel: String,
    xlims: [f64; 2],
    ylims: [f64; 2],
    yticks: Vec<String>,
    xticks: Vec<String>,
    xaxis: bool,
    yaxis: bool,
    legend: bool,
    margins: Option<[f64; 4]>,
}
fn fields<'a>(
    it: &Interp,
    v: &'a Value,
    name: &str,
    n: usize,
) -> Result<&'a [Value], Ctrl> {
    let Value::Struct(s) = v else {
        return Err(no_method(it, "svg", &[v.clone()]));
    };
    let def = &it.types.structs[s.def as usize];
    if &*def.name != name || s.fields.len() != n {
        return Err(no_method(it, "svg", &[v.clone()]));
    }
    Ok(&s.fields)
}
fn string<'a>(it: &Interp, v: &'a Value) -> Result<&'a str, Ctrl> {
    match v {
        Value::Str(s) => Ok(s),
        _ => Err(it.err("ArgumentError: plot labels and colors must be strings")),
    }
}
fn number(it: &Interp, v: &Value) -> Result<f64, Ctrl> {
    v.as_f64()
        .ok_or_else(|| it.err("ArgumentError: plot dimensions must be numbers"))
}
fn vector(it: &Interp, v: &Value) -> Result<Vec<f64>, Ctrl> {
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
fn items<'a>(it: &Interp, v: &'a Value, what: &str) -> Result<&'a [Value], Ctrl> {
    if let Value::Arr(a) = v {
        match &a.data {
            ArrData::Any(items) => return Ok(&items.v),
            ArrData::F64(x) if x.is_empty() => return Ok(&[]),
            _ => {}
        }
    }
    Err(it.err(&format!("ArgumentError: {what} must be a vector")))
}
fn strings(it: &Interp, v: &Value) -> Result<Vec<String>, Ctrl> {
    items(it, v, "plot text")?
        .iter()
        .map(|x| match x {
            Value::Str(s) => Ok(s.to_string()),
            _ => Err(it.err("ArgumentError: plot text must be strings")),
        })
        .collect()
}
fn boolean(it: &Interp, v: &Value) -> Result<bool, Ctrl> {
    match v {
        Value::Bool(b) => Ok(*b),
        _ => Err(it.err("ArgumentError: plot flags must be true or false")),
    }
}
fn pair(it: &Interp, v: &Value) -> Result<[f64; 2], Ctrl> {
    let x = vector(it, v)?;
    if x.len() != 2 {
        return Err(it.err("ArgumentError: plot limits must be (lo, hi)"));
    }
    Ok([x[0], x[1]])
}
fn parse_series(it: &Interp, item: &Value) -> Result<Series, Ctrl> {
    let s = fields(it, item, "PlotSeries", 11)?;
    let kind = match &s[0] {
        Value::Sym(k) => match &**k {
            "lines" => Kind::Lines,
            "scatter" => Kind::Scatter,
            "band" => Kind::Band,
            "rect" => Kind::Rect,
            "segments" => Kind::Segments,
            "hline" => Kind::HLine,
            "vline" => Kind::VLine,
            "text" => Kind::Text,
            "label" => Kind::Label,
            "polygon" => Kind::Polygon,
            _ => return Err(it.err("ArgumentError: unsupported plot kind")),
        },
        _ => return Err(it.err("ArgumentError: plot kind must be a symbol")),
    };
    let (x, y, x2, y2) = (vector(it, &s[1])?, vector(it, &s[2])?, vector(it, &s[3])?, vector(it, &s[4])?);
    let text = strings(it, &s[5])?;
    let n = x.len();
    let ok = match kind {
        Kind::Lines | Kind::Scatter | Kind::Polygon => n == y.len(),
        Kind::Band => n == y.len() && n == y2.len(),
        Kind::Rect | Kind::Segments => n == y.len() && n == x2.len() && n == y2.len(),
        Kind::HLine | Kind::VLine => true,
        Kind::Text | Kind::Label => n == y.len() && n == text.len(),
    };
    if !ok {
        return Err(it.err("DimensionMismatch: plot coordinates must have the same length"));
    }
    let color = string(it, &s[6])?.to_string();
    if !valid_color(&color) {
        return Err(it.err("ArgumentError: color must be a name or #RRGGBB"));
    }
    let (alpha, width) = (number(it, &s[7])?, number(it, &s[8])?);
    if !(0.0..=1.0).contains(&alpha) || !(0.0..=100.0).contains(&width) {
        return Err(it.err("ArgumentError: alpha must be in [0, 1] and widths in [0, 100]"));
    }
    Ok(Series {
        kind,
        x,
        y,
        x2,
        y2,
        text,
        color,
        alpha,
        width,
        dash: boolean(it, &s[9])?,
        label: string(it, &s[10])?.to_string(),
    })
}
fn parse_plot(it: &Interp, v: &Value) -> Result<Panel, Ctrl> {
    let f = fields(it, v, "Plot", 14)?;
    let series = items(it, &f[0], "plot series")?
        .iter()
        .map(|s| parse_series(it, s))
        .collect::<Result<Vec<_>, _>>()?;
    let m = vector(it, &f[12])?;
    let margins = match m.len() {
        0 => None,
        4 if m.iter().all(|v| v.is_finite() && *v >= 0.0) => Some([m[0], m[1], m[2], m[3]]),
        _ => return Err(it.err("ArgumentError: plot margins must be four non-negative numbers")),
    };
    Ok(Panel {
        series,
        title: string(it, &f[1])?.into(),
        xlabel: string(it, &f[2])?.into(),
        ylabel: string(it, &f[3])?.into(),
        xlims: pair(it, &f[6])?,
        ylims: pair(it, &f[7])?,
        yticks: strings(it, &f[8])?,
        xticks: strings(it, &f[13])?,
        xaxis: boolean(it, &f[9])?,
        yaxis: boolean(it, &f[10])?,
        legend: boolean(it, &f[11])?,
        margins,
    })
}
fn valid_color(s: &str) -> bool {
    if s.len() == 7 && s.starts_with('#') {
        return s[1..].bytes().all(|b| b.is_ascii_hexdigit());
    }
    !s.is_empty() && s.len() <= 32 && s.bytes().all(|b| b.is_ascii_alphabetic())
}
fn grow(r: &mut (f64, f64), v: f64) {
    if v.is_finite() {
        r.0 = r.0.min(v);
        r.1 = r.1.max(v);
    }
}
/// The x and y ranges of the data, and whether a bar or band rests on y = 0 (then the y axis
/// starts at 0 with no padding below).
fn extent(p: &Panel) -> ((f64, f64), (f64, f64), bool) {
    let mut xr = (f64::INFINITY, f64::NEG_INFINITY);
    let mut yr = xr;
    let mut floor0 = false;
    let fin = |v: &[f64]| v.iter().all(|x| x.is_finite());
    for s in &p.series {
        for i in 0..s.x.len().max(s.y.len()) {
            match s.kind {
                Kind::Lines | Kind::Scatter | Kind::Text | Kind::Label | Kind::Polygon if fin(&[s.x[i], s.y[i]]) => {
                    grow(&mut xr, s.x[i]);
                    grow(&mut yr, s.y[i]);
                }
                Kind::Band if fin(&[s.x[i], s.y[i], s.y2[i]]) => {
                    grow(&mut xr, s.x[i]);
                    grow(&mut yr, s.y[i]);
                    grow(&mut yr, s.y2[i]);
                    floor0 |= s.y[i] == 0.0 || s.y2[i] == 0.0;
                }
                Kind::Rect | Kind::Segments if fin(&[s.x[i], s.y[i], s.x2[i], s.y2[i]]) => {
                    grow(&mut xr, s.x[i]);
                    grow(&mut xr, s.x2[i]);
                    grow(&mut yr, s.y[i]);
                    grow(&mut yr, s.y2[i]);
                    floor0 |= s.kind == Kind::Rect && (s.y[i] == 0.0 || s.y2[i] == 0.0);
                }
                Kind::HLine => grow(&mut yr, s.y[i]),
                Kind::VLine => grow(&mut xr, s.x[i]),
                _ => {}
            }
        }
    }
    (xr, yr, floor0)
}
/// Axis limits from the data range and the fixed limits (NaN: automatic). Automatic sides are
/// padded by 4% of the span.
fn resolve(data: (f64, f64), fixed: [f64; 2], floor0: bool, padding: f64) -> (f64, f64) {
    let (fa, fb) = (fixed[0].is_finite(), fixed[1].is_finite());
    let (mut a, mut b) = if data.0 <= data.1 { data } else { (0.0, 1.0) };
    if fa {
        a = fixed[0];
    }
    if fb {
        b = fixed[1];
    }
    if b < a && !(fa && fb) {
        if fa {
            b = a + 1.0;
        } else {
            a = b - 1.0;
        }
    }
    if a == b {
        let d = 0.5 * a.abs().max(1.0);
        if !fa || fb {
            a -= d;
        }
        if !fb || fa {
            b += d;
        }
    }
    let span = b - a;
    if !fa && !(floor0 && a == 0.0) {
        a -= padding * span;
    }
    if !fb {
        b += padding * span;
    }
    (a, b)
}
/// Ticks at multiples of 1, 2, 2.5 or 5 × 10^k, at most about `target` of them, and their step.
fn nice_ticks(lo: f64, hi: f64, target: f64) -> (Vec<f64>, f64) {
    let span = hi - lo;
    if !span.is_finite() || span <= 0.0 {
        return (vec![], 1.0);
    }
    let raw = span / target.max(1.0);
    let mag = 10f64.powf(raw.log10().floor());
    let r = raw / mag;
    let step = mag
        * if r <= 1.0 {
            1.0
        } else if r <= 2.0 {
            2.0
        } else if r <= 2.5 {
            2.5
        } else if r <= 5.0 {
            5.0
        } else {
            10.0
        };
    let first = (lo / step - 1e-9).ceil() as i64;
    let last = (hi / step + 1e-9).floor() as i64;
    if last - first > 60 {
        return (vec![], step);
    }
    let t = (first..=last)
        .map(|k| {
            let v = k as f64 * step;
            if v.abs() < step * 1e-9 { 0.0 } else { v }
        })
        .collect();
    (t, step)
}
fn minus(s: String) -> String {
    match s.strip_prefix('-') {
        Some(r) => format!("\u{2212}{r}"),
        None => s,
    }
}
/// Labels with the same number of decimals for every tick (enough for the step).
fn tick_labels(ticks: &[f64], step: f64) -> Vec<String> {
    if step < 1e-4 || ticks.iter().any(|v| v.abs() >= 1e6) {
        return ticks.iter().map(|&v| minus(tick_label(v))).collect();
    }
    let mut dec = 0;
    while dec < 6 {
        let s = step * 10f64.powi(dec);
        if (s - s.round()).abs() < 1e-6 * s.max(1.0) {
            break;
        }
        dec += 1;
    }
    ticks.iter().map(|&v| minus(format!("{:.*}", dec as usize, v))).collect()
}
/// Approximate width of text in a sans-serif font.
fn text_w(s: &str, size: f64) -> f64 {
    s.chars().map(|c| if c.is_ascii_uppercase() || c == 'm' || c == 'w' { 0.68 } else if ".,:;'|il1 ".contains(c) { 0.32 } else { 0.55 }).sum::<f64>() * size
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
    Empty,
}
impl Pane {
    fn title(&self) -> &str {
        match self {
            Pane::P2(p) => &p.title,
            Pane::P3(p) => &p.title,
            Pane::Empty => "",
        }
    }
}
fn parse_plot3(it: &Interp, v: &Value) -> Result<Panel3, Ctrl> {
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

fn parse_pane(it: &Interp, v: &Value) -> Result<Pane, Ctrl> {
    match v {
        Value::Nothing => Ok(Pane::Empty),
        Value::Struct(s) if &*it.types.structs[s.def as usize].name == "Plot3" => Ok(Pane::P3(parse_plot3(it, v)?)),
        _ => Ok(Pane::P2(parse_plot(it, v)?)),
    }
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
                    eat(&[s.kind as u8]);
                    eat(s.label.as_bytes());
                    for v in s.x.iter().chain(&s.y).chain(&s.x2).chain(&s.y2) {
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
            Pane::Empty => eat(b"-"),
        }
    }
    hash
}

/// Labeled series, laid out right to left from `right`; points get a dot, lines a stroke.
fn legend<'a>(cv: &mut Canvas, items: impl DoubleEndedIterator<Item = (&'a str, &'a str, bool)>, right: f64, top: f64) {
    let mut lx = right;
    for (label, color, point) in items.rev().filter(|s| !s.0.is_empty()) {
        lx -= 27.0 + label.chars().count() as f64 * 7.0;
        if point {
            cv.ops.push(Op::Circles { pts: vec![(lx + 7.0, top + 43.0)], r: 3.0, fill: paint(color, 1.0) });
        } else {
            cv.line(&[(lx, top + 43.0), (lx + 14.0, top + 43.0)], stroke(color, 2.5));
        }
        cv.text(lx + 18.0, top + 46.5, 11.0, "#445c69", label);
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
fn render_panel3(cv: &mut Canvas, p: &Panel3, left: f64, top: f64, width: f64, height: f64) {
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
    if !p.title.is_empty() {
        cv.text(left + 18.0, top + 23.0, 16.0, "#173244", &p.title).bold = true;
    }
    if !lo[0].is_finite() {
        cv.text(left + 20.0, top + height / 2.0, 14.0, "#64748b", "No finite data");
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
                cv.line(&[(p0.0, p0.1), (p1.0, p1.1)], stroke("#c5d0d5", 1.0));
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
        let anchor = if k == 2 { Anchor::End } else { Anchor::Middle };
        // corners shared with another labeled axis: no tick there, or the labels collide
        let shared = [nc[0], nc[1], -1.0][k];
        for t in ticks(lo[k], hi[k]) {
            let tt = 2.0 * (t - lo[k]) / (hi[k] - lo[k]) - 1.0;
            if (tt - shared).abs() < 0.08 {
                continue;
            }
            let q = edge(tt);
            let (x, y) = away(q, 14.0);
            cv.text(x, y + 3.5, 10.0, "#546674", &tick_label(t)).anchor = anchor;
        }
        if !p.labels[k].is_empty() {
            let (x, y) = away(edge(0.0), 38.0);
            cv.text(x, y + 4.0, 13.0, "#273e4a", &p.labels[k]).anchor = Anchor::Middle;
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
    for (_, prim) in prims {
        match prim {
            Prim::Face(q, fill, edge) => {
                let mut s = stroke(&edge, 0.6);
                s.paint.alpha = if fill == "white" { 1.0 } else { 0.25 };
                cv.ops.push(Op::Path { subs: vec![(q.to_vec(), true)], fill: Some(paint(&fill, 1.0)), stroke: Some(s) });
            }
            Prim::Dot(x, y, c) => cv.ops.push(Op::Circles { pts: vec![(x, y)], r: 3.0, fill: paint(&c, 0.85) }),
            Prim::Seg(x0, y0, x1, y1, c) => cv.line(&[(x0, y0), (x1, y1)], Stroke { cap_round: true, ..stroke(&c, 1.7) }),
        }
    }
    legend(
        cv,
        p.series
            .iter()
            .map(|s| (s.label.as_str(), if s.color == "viridis" { "#2a788e" } else { s.color.as_str() }, s.kind == "scatter")),
        left + width - 22.0,
        top,
    );
}
/// A series' line style: its colour, width, opacity and dashes.
fn series_stroke(c: &str, width: f64, alpha: f64, dash: bool) -> Stroke {
    let d = width.max(1.5);
    Stroke { paint: paint(c, alpha), dash: dash.then_some((3.0 * d, 2.2 * d)), ..stroke(c, width) }
}

/// One legend entry: a marker in the series' colour, then its label in legend ink.
fn legend_item(cv: &mut Canvas, s: &Series, x: f64, y: f64) {
    let c = &s.color;
    match s.kind {
        Kind::Scatter => cv.ops.push(Op::Circles { pts: vec![(x + 8.0, y)], r: 4.0, fill: paint(c, 1.0) }),
        Kind::Band | Kind::Rect => cv.ops.push(Op::Rects {
            rects: vec![[x, y - 5.0, 16.0, 10.0]],
            fill: paint(c, s.alpha.max(0.35)),
            stroke: None,
            radius: 2.0,
        }),
        _ => {
            let w = s.width.clamp(1.5, 6.0);
            let mut st = series_stroke(c, w, s.alpha.max(0.6), s.dash);
            let d = w.min(2.0).max(1.5);
            st.dash = s.dash.then_some((3.0 * d, 2.2 * d));
            cv.line(&[(x, y), (x + 16.0, y)], st);
        }
    }
    cv.text(x + 22.0, y + 3.8, 11.0, INK_LEGEND, &s.label);
}
fn legend_w(s: &Series) -> f64 {
    22.0 + text_w(&s.label, 11.0) + 14.0
}

/// Where everything in a 2D panel goes: axis ranges, margins [left, right, top, bottom], the
/// legend entries and their positions.
struct Layout<'a> {
    x: (f64, f64),
    y: (f64, f64),
    m: [f64; 4],
    legend: Vec<&'a Series>,
    place: Vec<(f64, f64)>,
}

/// The layout of a panel. `fixed` margins (a figure aligning its panels) win over the
/// panel's own; otherwise margins fit the tick labels, axis labels, title and legend.
fn panel_ranges(p: &Panel, padding: f64) -> Option<[(f64, f64); 2]> {
    let (xr, yr, floor0) = extent(p);
    let cat = p.yticks.len();
    let has_data = xr.0 <= xr.1 || yr.0 <= yr.1;
    if !has_data && !((!p.xticks.is_empty() || p.xlims.iter().all(|v| v.is_finite())) && (cat > 0 || p.ylims.iter().all(|v| v.is_finite()))) {
        return None;
    }
    let x = if !p.xticks.is_empty() {
        let lo = if p.xlims[0].is_finite() { p.xlims[0] } else { 0.4 };
        let hi = if p.xlims[1].is_finite() { p.xlims[1] } else { p.xticks.len() as f64 + 0.6 };
        (lo, hi)
    } else {
        resolve(xr, p.xlims, false, padding)
    };
    let y = if cat > 0 {
        let lo = if p.ylims[0].is_finite() { p.ylims[0] } else { 0.4 };
        let hi = if p.ylims[1].is_finite() { p.ylims[1] } else { cat as f64 + 0.6 };
        (lo, hi)
    } else {
        resolve(yr, p.ylims, floor0, padding)
    };
    Some([x, y])
}

fn panel_legend(p: &Panel) -> Vec<&Series> {
    let mut seen: Vec<(&str, &str)> = Vec::new();
    p
        .series
        .iter()
        .filter(|s| {
            let key = (s.label.as_str(), s.color.as_str());
            let new = p.legend && !s.label.is_empty() && !seen.contains(&key);
            if new {
                seen.push(key);
            }
            new
        })
        .collect()
}

fn layout<'a>(p: &'a Panel, left: f64, top: f64, width: f64, height: f64, fixed: Option<[f64; 4]>) -> Option<Layout<'a>> {
    let [x, y] = panel_ranges(p, 0.04)?;
    let title_h = if p.title.is_empty() { 0.0 } else { 22.0 };
    let legend = panel_legend(p);
    let own = fixed.or(p.margins);
    let (ml, mr, mb) = match own {
        Some(m) => (m[0], m[1], m[3]),
        None => {
            let (_, l) = y_ticks(p, y, height - 110.0);
            let lw = l.iter().map(|s| text_w(s, 11.0)).fold(0.0, f64::max);
            let ml = 10.0 + if p.ylabel.is_empty() { 0.0 } else { 20.0 } + if p.yaxis { lw + 8.0 } else { 4.0 };
            let mb = 10.0 + if p.xaxis { 18.0 } else { 0.0 } + if p.xlabel.is_empty() { 0.0 } else { 20.0 };
            (ml, 16.0, mb)
        }
    };
    let pl = left + ml;
    let pr = (left + width - mr).max(pl + 20.0);
    // legend: on the title line, right-aligned, when it fits; otherwise rows under the title
    let total: f64 = legend.iter().map(|s| legend_w(s)).sum();
    let inline = !legend.is_empty() && total <= (pr - pl) - text_w(&p.title, 14.0) - 24.0;
    let mut place: Vec<(f64, f64)> = Vec::new();
    let mut rows = 0.0;
    if inline {
        let mut x = pr - total + 14.0;
        for s in &legend {
            place.push((x, top + 8.0 + 11.0));
            x += legend_w(s);
        }
    } else if !legend.is_empty() {
        let (mut x, mut row) = (pl, 0.0);
        for s in &legend {
            if x > pl && x + legend_w(s) - 14.0 > pr {
                x = pl;
                row += 1.0;
            }
            place.push((x, top + 8.0 + title_h + 11.0 + 18.0 * row));
            x += legend_w(s);
        }
        rows = row + 1.0;
    }
    let head = if inline { title_h.max(18.0) } else { title_h + 18.0 * rows };
    let mt = match own {
        Some(m) => m[2],
        None => 8.0 + head + if head > 0.0 { 10.0 } else { 4.0 },
    };
    Some(Layout { x, y, m: [ml, mr, mt, mb], legend, place })
}

/// Tick positions and labels on the y axis: the categories, or nice numbers for a plot area
/// `h` pixels high.
fn y_ticks(p: &Panel, y: (f64, f64), h: f64) -> (Vec<f64>, Vec<String>) {
    if !p.yticks.is_empty() {
        return ((1..=p.yticks.len()).map(|k| k as f64).collect(), p.yticks.clone());
    }
    let (t, step) = nice_ticks(y.0, y.1, (h / 36.0).clamp(3.0, 8.0));
    let l = tick_labels(&t, step);
    (t, l)
}

/// Tick positions and labels on the x axis: the categories, or nice numbers for a plot area
/// `w` pixels wide.
fn x_ticks(p: &Panel, x: (f64, f64), w: f64) -> (Vec<f64>, Vec<String>) {
    if !p.xticks.is_empty() {
        return ((1..=p.xticks.len()).map(|k| k as f64).collect(), p.xticks.clone());
    }
    let (t, step) = nice_ticks(x.0, x.1, (w / 78.0).clamp(2.0, 10.0));
    let l = tick_labels(&t, step);
    (t, l)
}

#[allow(clippy::too_many_arguments)]
fn render_panel(cv: &mut Canvas, p: &Panel, left: f64, top: f64, width: f64, height: f64, fixed: Option<[f64; 4]>) {
    let Some(Layout { x: (mut x0, mut x1), y: (mut y0, mut y1), m: [ml, mr, mt, mb], legend, place }) = layout(p, left, top, width, height, fixed) else {
        cv.text(left + 20.0, top + height / 2.0, 13.0, INK_TICK, "No finite data");
        return;
    };
    let cat = p.yticks.len();
    let pl = left + ml;
    let pr = (left + width - mr).max(pl + 20.0);
    let pt = top + mt;
    let pb = (top + height - mb).max(pt + 20.0);
    // a diagram of nodes and arrows (`_diagram_plot`) has no scales, and its circles stay round
    let diagram = !p.xaxis && !p.yaxis && p.series.iter().any(|s| s.kind == Kind::Polygon);
    if diagram {
        let unit = ((x1 - x0) / (pr - pl)).max((y1 - y0) / (pb - pt));
        let (dx, dy) = ((unit * (pr - pl) - (x1 - x0)) / 2.0, (unit * (pb - pt) - (y1 - y0)) / 2.0);
        (x0, x1, y0, y1) = (x0 - dx, x1 + dx, y0 - dy, y1 + dy);
    }
    let sx = |x: f64| pl + (x - x0) / (x1 - x0) * (pr - pl);
    let sy = |y: f64| pb - (y - y0) / (y1 - y0) * (pb - pt);

    if !p.title.is_empty() {
        cv.text(pl, top + 8.0 + 14.0, 14.0, INK_TITLE, &p.title).bold = true;
    }
    for (s, &(x, y)) in legend.iter().zip(&place) {
        legend_item(cv, s, x, y);
    }
    // grid and tick labels
    let (yt, yl) = y_ticks(p, (y0, y1), pb - pt);
    for (t, l) in yt.iter().zip(&yl) {
        if *t < y0.min(y1) || *t > y0.max(y1) || !p.yaxis {
            continue;
        }
        let y = sy(*t);
        cv.line(&[(pl, y), (pr, y)], stroke(GRID_Y, 1.0));
        cv.text(pl - 7.0, y + 3.8, 11.0, if cat > 0 { INK_LABEL } else { INK_TICK }, l).anchor = Anchor::End;
    }
    let (xt, xl) = x_ticks(p, (x0, x1), pr - pl);
    for (t, l) in xt.iter().zip(xl) {
        if *t < x0.min(x1) || *t > x0.max(x1) || diagram {
            continue;
        }
        let x = sx(*t);
        if cat == 0 && p.xticks.is_empty() {
            cv.line(&[(x, pt), (x, pb)], stroke(GRID_X, 1.0));
        }
        if p.xaxis {
            cv.text(x, pb + 16.0, 11.0, if p.xticks.is_empty() { INK_TICK } else { INK_LABEL }, &l).anchor = Anchor::Middle;
        }
    }
    if !diagram {
        cv.line(&[(pl, pb), (pr, pb)], stroke(AXIS, 1.0));
    }
    if p.yaxis && cat == 0 {
        cv.line(&[(pl, pt), (pl, pb)], stroke(AXIS, 1.0));
    }
    render_data(cv, p, [(x0, x1), (y0, y1)], [pl, pt, pr, pb], false);
    if !p.xlabel.is_empty() {
        cv.text((pl + pr) / 2.0, pb + if p.xaxis { 36.0 } else { 18.0 }, 12.0, INK_LABEL, &p.xlabel).anchor = Anchor::Middle;
    }
    if !p.ylabel.is_empty() {
        let t = cv.text(left + 16.0, (pt + pb) / 2.0, 12.0, INK_LABEL, &p.ylabel);
        t.anchor = Anchor::Middle;
        t.vertical = true;
    }
}

fn terminal_ticks((a, b): (f64, f64), categories: &[String], show: bool) -> Vec<(f64, String)> {
    if !show {
        return Vec::new();
    }
    if categories.is_empty() {
        return vec![(0.0, minus(tick_label(a))), (1.0, minus(tick_label(b)))];
    }
    let mut ticks: Vec<_> = categories.iter().enumerate().filter_map(|(i, name)| {
        let position = ((i + 1) as f64 - a) / (b - a);
        (0.0..=1.0).contains(&position).then(|| (position, name.clone()))
    }).collect();
    ticks.sort_by(|a, b| a.0.total_cmp(&b.0));
    ticks
}

fn render_terminal_panel(cv: &mut Canvas, p: &Panel, slot: [f64; 4]) {
    let Some(ranges @ [(x0, x1), (y0, y1)]) = panel_ranges(p, 0.0) else {
        cv.text(slot[0], slot[1] + slot[3] / 2.0, 13.0, INK_TICK, "No finite data");
        return;
    };
    let legend: Vec<_> = panel_legend(p).into_iter().map(|s| (s.label.as_str(), s.color.as_str())).collect();
    let frame = crate::plotterm::Frame {
        title: &p.title,
        xlabel: &p.xlabel,
        ylabel: &p.ylabel,
        xticks: &terminal_ticks((x0, x1), &p.xticks, p.xaxis),
        yticks: &terminal_ticks((y0, y1), &p.yticks, p.yaxis),
        legend: &legend,
    };
    let Some(bounds @ [pl, pt, pr, pb]) = frame.draw(cv, slot) else { return };
    // As in UnicodePlots, show the zero axes only when they cross the plot interior.
    if p.xaxis && p.xticks.is_empty() && x0.min(x1) < 0.0 && x0.max(x1) > 0.0 {
        let x = pl - x0 / (x1 - x0) * (pr - pl);
        cv.line(&[(x, pt), (x, pb)], stroke(AXIS, 1.0));
    }
    if p.yaxis && p.yticks.is_empty() && y0.min(y1) < 0.0 && y0.max(y1) > 0.0 {
        let y = pb + y0 / (y1 - y0) * (pb - pt);
        cv.line(&[(pl, y), (pr, y)], stroke(AXIS, 1.0));
    }
    render_data(cv, p, ranges, bounds, true);
}

fn density_backdrop(band: &Series, line: &Series) -> bool {
    band.kind == Kind::Band && band.label.is_empty() && line.kind == Kind::Lines
        && band.color == line.color && band.x == line.x && band.y.iter().all(|&y| y == 0.0)
        && band.y2.iter().zip(&line.y).all(|(&a, &b)| a == b || (a.is_nan() && !b.is_finite()))
}

fn render_data(cv: &mut Canvas, p: &Panel, [(x0, x1), (y0, y1)]: [(f64, f64); 2], [pl, pt, pr, pb]: [f64; 4], terminal: bool) {
    let sx = |x: f64| pl + (x - x0) / (x1 - x0) * (pr - pl);
    let sy = |y: f64| pb - (y - y0) / (y1 - y0) * (pb - pt);

    cv.ops.push(Op::ClipBegin([pl, pt - 2.0, pr - pl, pb - pt + 4.0]));
    for (i, s) in p.series.iter().enumerate() {
        if terminal && p.series.get(i + 1).is_some_and(|line| density_backdrop(s, line)) {
            continue;
        }
        let c = &s.color;
        let n = s.x.len().max(s.y.len());
        let fin = |v: &[f64]| v.iter().all(|v| v.is_finite());
        match s.kind {
            Kind::Lines => {
                // a non-finite point breaks the line
                let mut subs: Vec<plotdraw::Sub> = vec![];
                let mut run: Vec<(f64, f64)> = vec![];
                for i in 0..=n {
                    if i < n && fin(&[s.x[i], s.y[i]]) {
                        run.push((sx(s.x[i]), sy(s.y[i])));
                    } else if !run.is_empty() {
                        subs.push((std::mem::take(&mut run), false));
                    }
                }
                let st = Stroke { join_round: true, cap_round: true, ..series_stroke(c, s.width, s.alpha, s.dash) };
                cv.ops.push(Op::Path { subs, fill: None, stroke: Some(st) });
            }
            Kind::Scatter => {
                let pts = (0..n).filter(|&i| fin(&[s.x[i], s.y[i]])).map(|i| (sx(s.x[i]), sy(s.y[i]))).collect();
                cv.ops.push(Op::Circles { pts, r: s.width, fill: paint(c, s.alpha) });
            }
            Kind::Band => {
                let mut subs: Vec<plotdraw::Sub> = vec![];
                let mut run: Vec<usize> = Vec::new();
                for i in 0..=n {
                    if i < n && fin(&[s.x[i], s.y[i], s.y2[i]]) {
                        run.push(i);
                        continue;
                    }
                    if run.len() >= 2 {
                        let lo = run.iter().map(|&j| (sx(s.x[j]), sy(s.y[j])));
                        let hi = run.iter().rev().map(|&j| (sx(s.x[j]), sy(s.y2[j])));
                        subs.push((lo.chain(hi).collect(), true));
                    }
                    run.clear();
                }
                cv.ops.push(Op::Path { subs, fill: Some(paint(c, s.alpha)), stroke: None });
            }
            Kind::Rect => {
                let rects = (0..n)
                    .filter(|&i| fin(&[s.x[i], s.x2[i], s.y[i], s.y2[i]]))
                    .filter_map(|i| {
                        let (a, b, e, f) = (sx(s.x[i]), sx(s.x2[i]), sy(s.y[i]), sy(s.y2[i]));
                        ((f - e).abs() >= 0.05).then_some([a.min(b), e.min(f), (b - a).abs(), (f - e).abs()])
                    })
                    .collect();
                let gap = (s.width > 0.0).then(|| stroke("white", s.width));
                cv.ops.push(Op::Rects { rects, fill: paint(c, s.alpha), stroke: gap, radius: 0.0 });
            }
            Kind::Segments | Kind::HLine | Kind::VLine => {
                let subs = (0..n)
                    .map(|i| match s.kind {
                        Kind::Segments => [s.x[i], s.y[i], s.x2[i], s.y2[i]],
                        Kind::HLine => [x0, s.y[i], x1, s.y[i]],
                        _ => [s.x[i], y0, s.x[i], y1],
                    })
                    .filter(|g| fin(g))
                    .map(|g| (vec![(sx(g[0]), sy(g[1])), (sx(g[2]), sy(g[3]))], false))
                    .collect();
                cv.ops.push(Op::Path { subs, fill: None, stroke: Some(series_stroke(c, s.width, s.alpha, s.dash)) });
            }
            Kind::Polygon => {
                let pts: Vec<_> = (0..n).filter(|&i| fin(&[s.x[i], s.y[i]])).map(|i| (sx(s.x[i]), sy(s.y[i]))).collect();
                cv.ops.push(Op::Path { subs: vec![(pts, true)], fill: Some(paint(c, s.alpha)), stroke: None });
            }
            Kind::Text | Kind::Label => {}
        }
    }
    cv.ops.push(Op::ClipEnd);
    for s in p.series.iter().filter(|s| s.kind == Kind::Label) {
        for i in 0..s.x.len() {
            // (the baseline is about a third of the font size below the middle of the letters)
            cv.text(sx(s.x[i]), sy(s.y[i]) + 0.35 * s.width, s.width, &s.color, &s.text[i]).anchor = Anchor::Middle;
        }
    }
    // point labels, unclipped so they can sit beside a point at the edge; flipped below a point
    // near the top and to the left of one near the right
    for s in p.series.iter().filter(|s| s.kind == Kind::Text) {
        for i in 0..s.x.len() {
            let (x, y) = (sx(s.x[i]), sy(s.y[i]));
            if !(x.is_finite() && y.is_finite()) || x < pl - 0.5 || x > pr + 0.5 || y < pt - 0.5 || y > pb + 0.5 {
                continue;
            }
            let right = x + 6.0 + text_w(&s.text[i], s.width) > pr;
            let below = y - 4.0 - s.width < pt;
            let t = cv.text(
                if right { x - 5.0 } else { x + 5.0 },
                if below { y + 4.0 + s.width } else { y - 4.0 },
                s.width,
                &s.color,
                &s.text[i],
            );
            if right {
                t.anchor = Anchor::End;
            }
        }
    }
}

/// Relative sizes (empty: equal) scaled to `total`, as offsets and lengths.
fn spans(it: &Interp, rel: &[f64], n: usize, start: f64, total: f64) -> Result<Vec<(f64, f64)>, Ctrl> {
    let rel: Vec<f64> = if rel.is_empty() { vec![1.0; n] } else { rel.to_vec() };
    if rel.len() != n || rel.iter().any(|v| !v.is_finite() || *v <= 0.0) {
        return Err(it.err("ArgumentError: figure column widths and row heights must be positive, one per column (row)"));
    }
    let sum: f64 = rel.iter().sum();
    let mut at = start;
    Ok(rel
        .iter()
        .map(|r| {
            let len = total * r / sum;
            at += len;
            (at - len, len)
        })
        .collect())
}

/// A document width for TikZ or CeTZ, in the target's points: nothing (automatic), a number of
/// points, or a string with a unit such as "12cm".
fn doc_width(it: &Interp, v: &Value, f: Format) -> Result<Option<f64>, Ctrl> {
    // TeX's pt is 1/72.27 in; Typst's is 1/72 in
    let inch = if f == Format::Tikz { 72.27 } else { 72.0 };
    let bad = || it.err("ArgumentError: width must be a number of points or a length such as \"12cm\"");
    let w = match v {
        Value::Nothing => return Ok(None),
        Value::Str(s) => {
            let s = s.trim();
            let split = s.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(s.len());
            let n: f64 = s[..split].trim().parse().map_err(|_| bad())?;
            n * match &s[split..] {
                "" | "pt" => 1.0,
                "bp" => inch / 72.0,
                "in" => inch,
                "cm" => inch / 2.54,
                "mm" => inch / 25.4,
                _ => return Err(bad()),
            }
        }
        v => v.as_f64().ok_or_else(bad)?,
    };
    if !(w.is_finite() && w > 0.0) {
        return Err(bad());
    }
    Ok(Some(w))
}

/// `_plot_svg(p)`: the SVG of a Plot, Plot3 or PlotFigure. `_plot_svg(p, :tikz | :cetz, width)`:
/// the same drawing as TikZ or CeTZ code `width` wide (nothing: the plot's own size, at most
/// 12 cm). The layout is redone at that width, keeping the aspect ratio, so text keeps its size.
pub fn b_svg(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "svg", a, 1, 3)?;
    let format = match a.get(1) {
        None => Format::Svg,
        Some(Value::Sym(s)) if &**s == "svg" => Format::Svg,
        Some(Value::Sym(s)) if &**s == "tikz" => Format::Tikz,
        Some(Value::Sym(s)) if &**s == "cetz" => Format::Cetz,
        Some(_) => return Err(it.err("ArgumentError: plot format must be :svg, :tikz or :cetz")),
    };
    render(it, &a[0], format, a.get(2)).map(|s| Value::str(&s))
}

/// `_plot_file(p, :pdf | :png, width, dpi, path)`: write the plot to a file, `width` wide (nothing:
/// its own size, at 96 pixels to the inch).
pub(crate) fn b_plot_file(it: &mut Interp, a: &mut Vec<Value>, _: Kw) -> R {
    nargs(it, "_plot_file", a, 5, 5)?;
    let path = string(it, &a[4])?.to_string();
    let bytes = match &a[1] {
        Value::Sym(s) if &**s == "pdf" => crate::plotraster::pdf(&draw(it, &a[0], Format::Pdf, Some(&a[2]))?),
        Value::Sym(s) if &**s == "png" => {
            let dpi = a[3].as_f64().filter(|d| (10.0..=2400.0).contains(d)).ok_or_else(|| it.err("ArgumentError: dpi must be between 10 and 2400"))?;
            let doc = draw(it, &a[0], Format::Png, Some(&a[2]))?;
            crate::plotraster::png(&doc, dpi / 96.0).map_err(|e| it.err(format!("savefig: {e}")))?
        }
        _ => return Err(it.err("ArgumentError: plot format must be :pdf or :png")),
    };
    std::fs::write(&path, bytes).map_err(|e| it.err(format!("SystemError: opening file {path:?}: {e}")))?;
    Ok(a[4].clone())
}

pub(crate) fn render(it: &Interp, value: &Value, format: Format, width: Option<&Value>) -> Result<String, Ctrl> {
    Ok(plotdraw::write(draw(it, value, format, width)?, format))
}

fn draw(it: &Interp, value: &Value, format: Format, width: Option<&Value>) -> Result<Doc, Ctrl> {
    let name = match value {
        Value::Struct(s) => it.types.structs[s.def as usize].name.to_string(),
        _ => return Err(no_method(it, "svg", std::slice::from_ref(value))),
    };
    let (panels, cols, mut w, mut h, title, colw, rowh) = match name.as_str() {
        "Plot" | "Plot3" => {
            let (n, wi) = if name == "Plot" { (14, 4) } else { (9, 7) };
            let f = fields(it, value, &name, n)?;
            let (w, h) = (number(it, &f[wi])?, number(it, &f[wi + 1])?);
            (vec![parse_pane(it, value)?], 1, w, h, String::new(), vec![], vec![])
        }
        "PlotFigure" => {
            let f = fields(it, value, "PlotFigure", 7)?;
            let panels = items(it, &f[0], "figure panels")?
                .iter()
                .map(|p| parse_pane(it, p))
                .collect::<Result<Vec<_>, _>>()?;
            let cols = number(it, &f[1])? as usize;
            (
                panels,
                cols,
                number(it, &f[2])?,
                number(it, &f[3])?,
                string(it, &f[4])?.to_string(),
                vector(it, &f[5])?,
                vector(it, &f[6])?,
            )
        }
        _ => return Err(no_method(it, "svg", std::slice::from_ref(value))),
    };
    if matches!(format, Format::Tikz | Format::Cetz | Format::Pdf | Format::Png) && w > 0.0 {
        // a pixel is 0.75 pt; by default code for a document is at most 12 cm wide
        let default = (w * 0.75).min(match format {
            Format::Tikz => 341.43,
            Format::Cetz => 340.16,
            _ => f64::INFINITY,
        });
        let target = doc_width(it, width.unwrap_or(&Value::Nothing), format)?.unwrap_or(default);
        let scale = target / 0.75 / w;
        (w, h) = (w * scale, h * scale);
    }
    if panels.is_empty()
        || cols == 0
        || cols > panels.len()
        || !(100.0..=8000.0).contains(&w)
        || !(80.0..=8000.0).contains(&h)
    {
        return Err(it.err("ArgumentError: invalid plot size or panel layout"));
    }
    let rows = panels.len().div_ceil(cols);
    let head = if title.is_empty() { 0.0 } else { 36.0 };
    let mut xs = spans(it, &colw, cols, 0.0, w)?;
    let mut ys = spans(it, &rowh, rows, head, h - head)?;
    if xs.iter().any(|s| s.1 < 60.0) || ys.iter().any(|s| s.1 < 50.0) {
        return Err(it.err("ArgumentError: figure panels are too small"));
    }
    if format == Format::Unicode {
        let (tw, th) = crate::plotterm::size(w, h, cols, rows);
        for (left, width) in &mut xs {
            *left *= tw / w;
            *width *= tw / w;
        }
        for (top, height) in &mut ys {
            *top *= th / h;
            *height *= th / h;
        }
        (w, h) = (tw, th);
    }
    let mut cv = Canvas::default();
    if !title.is_empty() {
        if format == Format::Unicode {
            cv.text(w / 2.0, 11.0, 16.0, INK_TITLE, &title).anchor = Anchor::Middle;
        } else {
            cv.text(16.0, 25.0, 16.0, INK_TITLE, &title).bold = true;
        }
    }
    // align the plot areas of a figure: each row takes its panels' largest top and bottom
    // margins, each column its largest left and right ones
    let mut row_m = vec![[0.0f64; 2]; rows];
    let mut col_m = vec![[0.0f64; 2]; cols];
    for (i, p) in panels.iter().enumerate() {
        let ((left, pw), (top, ph)) = (xs[i % cols], ys[i / cols]);
        if format != Format::Unicode && let Pane::P2(p) = p
            && let Some(l) = layout(p, left, top, pw, ph, None)
        {
            let (r, c) = (&mut row_m[i / cols], &mut col_m[i % cols]);
            *c = [c[0].max(l.m[0]), c[1].max(l.m[1])];
            *r = [r[0].max(l.m[2]), r[1].max(l.m[3])];
        }
    }
    for (i, p) in panels.iter().enumerate() {
        let ((left, pw), (top, ph)) = (xs[i % cols], ys[i / cols]);
        let (r, c) = (row_m[i / cols], col_m[i % cols]);
        let fixed = (panels.len() > 1).then_some([c[0], c[1], r[0], r[1]]);
        match p {
            Pane::P2(p) if format == Format::Unicode => render_terminal_panel(&mut cv, p, [left, top, pw, ph]),
            Pane::P2(p) => render_panel(&mut cv, p, left, top, pw, ph, fixed),
            Pane::P3(p) => render_panel3(&mut cv, p, left, top, pw, ph),
            Pane::Empty => {}
        }
    }
    let doc = Doc {
        w,
        h,
        title: if title.is_empty() { panels[0].title().to_string() } else { title.clone() },
        hash: doc_hash(&panels, w, h, &title),
        ops: cv.ops,
    };
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str) -> String {
        let mut it = Interp::new();
        let value = it.run_source(source).unwrap_or_else(|e| panic!("{}", it.format_error(&e)));
        let Value::Str(svg) = value else { panic!("plot did not return SVG") };
        svg.to_string()
    }

    #[test]
    fn scatter_escapes_text_and_skips_nonfinite_points() {
        let svg = render("svg(scatter([1.0, 2.0], [1.0, NaN]; title = \"A < B & C\"))");
        assert!(svg.contains("A &lt; B &amp; C"));
        assert_eq!(svg.matches("<circle ").count(), 1);
        assert!(svg.contains("<title>A &lt; B &amp; C</title>"));
        // clip ids depend on the data, so two inlined plots don't share them
        let other = render("svg(scatter([1.0, 3.0], [1.0, 2.0]))");
        let id = |s: &str| s.split("clipPath id=\"").nth(1).unwrap().split('"').next().unwrap().to_string();
        assert_ne!(id(&svg), id(&other));
    }

    #[test]
    fn every_series_kind_renders() {
        let svg = render(
            "p = band(1:3, [0.0, 0, 0], [1.0, 2, 1]; label = \"band\"); p = bar(p, [1, 2, 3], [0.5, 1, 0.5]; label = \"bar\");
             p = hline(vline(p, 2), 1.5); p = text(p, [1.0], [1.0], [\"a<b\"]); p = lines(p, 1:3, [1.0, NaN, 2]; linestyle = :dash);
             p = scatter(p, [1.0], [1.0]); svg(p)",
        );
        assert!(svg.contains("a&lt;b"));
        assert!(svg.contains("stroke-dasharray"));
        assert_eq!(svg.matches("<rect x=").count(), 6); // clip rect, three bars, two legend swatches
        assert!(svg.contains(">band<") && svg.contains(">bar<"));
    }

    #[test]
    fn model_and_chain_plots_have_expected_panels() {
        let model = render("m = lm([1.0 1; 1 2; 1 3; 1 4; 1 5], [1.1, 2.0, 2.9, 4.2, 4.8]); svg(plot(m))");
        assert_eq!(model.matches("<clipPath ").count(), 4);
        assert!(model.contains("Q-Q Residuals") && model.contains("Residuals vs Leverage"));
        let trace = render(
            "c = NutsChains([\"slope\"], reshape([0.1, 0.2, 0.3, 0.2, 0.3, 0.4], 6, 1), zeros(6, 7), 2, zeros(2, 2)); svg(traceplot(c; pars = \"slope\"))",
        );
        assert!(trace.contains("Chain 1") && trace.contains("Chain 2"));
    }

    #[test]
    fn figures_allow_empty_cells_and_relative_sizes() {
        let svg = render(
            "a = scatter([1.0, 2], [1.0, 2]); f = PlotFigure(Any[a, nothing, a, a], 2, 600, 500, \"F\", [2.0, 1.0], Float64[]); svg(f)",
        );
        assert_eq!(svg.matches("<clipPath ").count(), 3);
        let bad = Interp::new().run_source("svg(PlotFigure(Any[scatter([1.0], [1.0])], 1, 600, 400, \"\", [1.0, 2.0], Float64[]))");
        assert!(bad.is_err());
    }

    #[test]
    fn ticks_are_nice_and_labels_share_decimals() {
        let (t, step) = nice_ticks(-0.03, 1.07, 5.0);
        assert_eq!(step, 0.25);
        assert_eq!(tick_labels(&t, step), ["0.00", "0.25", "0.50", "0.75", "1.00"]);
        let (t, step) = nice_ticks(-12.0, 3.0, 4.0);
        assert_eq!(tick_labels(&t, step), ["\u{2212}10", "\u{2212}5", "0"]);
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
