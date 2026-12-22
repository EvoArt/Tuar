//! Terminal layout and Braille drawing adapted from UnicodePlots.jl (`show.jl`, `canvas.jl`,
//! and `canvas/braillecanvas.jl`, MIT, see THIRD_PARTY_LICENSES).
use crate::plot::{AXIS, GRID_X, GRID_Y};
use crate::plotdraw::{
    Anchor, Canvas, Doc, Op, Paint, Stroke, Text, clip_ops, clip_segment, hex, stroke,
};
use crate::value::{DISPLAY_COLOR, DISPLAY_WIDTH};
use std::fmt::Write;
use std::ops::Range;
use std::sync::atomic::Ordering;

const DOTS: [[u8; 2]; 4] = [[0x01, 0x08], [0x02, 0x10], [0x04, 0x20], [0x40, 0x80]];
const DITHER: [[u8; 4]; 4] = [[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]];
const CELL_WIDTH: f64 = 8.0;
const CELL_HEIGHT: f64 = 16.0;

/// Text around a 2D canvas. Tick positions are fractions from left or bottom.
pub(crate) struct Frame<'a> {
    pub title: &'a str,
    pub xlabel: &'a str,
    pub ylabel: &'a str,
    pub xticks: &'a [(f64, String)],
    pub yticks: &'a [(f64, String)],
    pub legend: &'a [(&'a str, &'a str)],
}

fn label(s: &str, width: usize) -> String {
    let mut chars = s.chars().map(|c| if c.is_control() { ' ' } else { c });
    let mut result: String = chars.by_ref().take(width).collect();
    if width > 0 && chars.next().is_some() {
        result.pop();
        result.push('…');
    }
    result
}

fn put(cv: &mut Canvas, col: usize, row: usize, s: &str) {
    cv.text(
        col as f64 * CELL_WIDTH,
        row as f64 * CELL_HEIGHT + 4.0,
        11.0,
        AXIS,
        s,
    );
}

impl Frame<'_> {
    /// Place the surrounding text and return the four edges of the data canvas in plot pixels.
    pub fn draw(&self, cv: &mut Canvas, [x, y, w, h]: [f64; 4]) -> Option<[f64; 4]> {
        let col = |p: f64| (p / CELL_WIDTH).round() as usize;
        let row = |p: f64| (p / CELL_HEIGHT).round() as usize;
        let (left, right, top, bottom) = (col(x), col(x + w), row(y), row(y + h));
        let (width, height) = (right - left, bottom - top);
        if width < 7 || height < 4 {
            put(cv, left, top, &label(self.title, width));
            return None;
        }

        let ylabel = label(self.ylabel, width / 5);
        let ylabels: Vec<_> = self
            .yticks
            .iter()
            .map(|(p, s)| (p, label(s, width / 5)))
            .collect();
        let tick_width = ylabels
            .iter()
            .map(|(_, s)| s.chars().count())
            .max()
            .unwrap_or(0);
        let caption_width = ylabel.chars().count();
        let left_margin = (tick_width
            + caption_width
            + usize::from(tick_width > 0)
            + usize::from(caption_width > 0))
        .min(width - 7);
        let legend_width = self
            .legend
            .iter()
            .map(|(s, _)| s.chars().count() + 3)
            .max()
            .unwrap_or(0)
            .min(width / 3)
            .min(width - left_margin - 7);
        let edge = left + left_margin;
        let body_left = edge + 1;
        let body_right = right - legend_width - 1;
        let body_width = body_right - body_left;
        let heading = usize::from(!self.title.is_empty());
        let ticks = usize::from(!self.xticks.is_empty());
        let caption = usize::from(!self.xlabel.is_empty());
        let body_top = top + heading + 1;
        let body_bottom = bottom - ticks - caption - 1;
        if body_bottom <= body_top {
            put(cv, left, top, &label(self.title, width));
            return None;
        }
        let body_height = body_bottom - body_top;

        let center = |cv: &mut Canvas, row, s: &str| {
            let s = label(s, body_width);
            put(
                cv,
                body_left + (body_width - s.chars().count()) / 2,
                row,
                &s,
            );
        };
        if heading > 0 {
            center(cv, top, self.title);
        }
        let horizontal = "─".repeat(body_width);
        put(cv, edge, body_top - 1, &format!("┌{horizontal}┐"));
        put(cv, edge, body_bottom, &format!("└{horizontal}┘"));
        for y in body_top..body_bottom {
            put(cv, edge, y, "│");
            put(cv, body_right, y, "│");
        }
        if caption_width > 0 && caption_width < left_margin {
            put(cv, left, body_top + (body_height - 1) / 2, &ylabel);
        }
        if left_margin >= 2 {
            for (fraction, s) in ylabels {
                let s = label(&s, left_margin.saturating_sub(caption_width + 1));
                let y = body_top + ((1.0 - fraction) * (body_height - 1) as f64).round() as usize;
                put(cv, edge - 1 - s.chars().count(), y, &s);
            }
        }
        if legend_width > 3 {
            let x = (body_right + 2) as f64 * CELL_WIDTH;
            for (i, &(entry, color)) in self.legend.iter().take(body_height).enumerate() {
                let row = body_top + i;
                let y = row as f64 * CELL_HEIGHT + CELL_HEIGHT / 2.0;
                cv.line(&[(x, y), (x + CELL_WIDTH / 2.0, y)], stroke(color, 1.0));
                put(cv, body_right + 4, row, &label(entry, legend_width - 3));
            }
        }
        if ticks > 0 {
            let mut occupied = body_left;
            for (fraction, name) in self.xticks {
                let s = label(name, body_width / 2);
                let size = s.chars().count();
                let pos = body_left + (fraction * (body_width - 1) as f64).round() as usize;
                let pos = pos
                    .saturating_sub(size / 2)
                    .clamp(body_left, body_right - size);
                if pos >= occupied {
                    put(cv, pos, body_bottom + 1, &s);
                    occupied = pos + size + 1;
                }
            }
        }
        if caption > 0 {
            center(cv, body_bottom + ticks + 1, self.xlabel);
        }
        Some([
            body_left as f64 * CELL_WIDTH,
            body_top as f64 * CELL_HEIGHT,
            body_right as f64 * CELL_WIDTH - CELL_WIDTH / 2.0,
            body_bottom as f64 * CELL_HEIGHT - CELL_HEIGHT / 4.0,
        ])
    }
}

#[derive(Clone, Copy, Default)]
struct Ink {
    color: Option<u32>,
    weight: u8,
}

impl Ink {
    fn paint(paint: &Paint, weight: u8) -> Self {
        let color = match paint.color.as_str() {
            AXIS | GRID_X | GRID_Y => None,
            color => u32::from_str_radix(&hex(color), 16).ok(),
        };
        Self { color, weight }
    }
}

#[derive(Clone, Default)]
struct Cell {
    dots: u8,
    ink: Ink,
    text: Option<char>,
}

struct Raster {
    columns: usize,
    rows: usize,
    sx: f64,
    sy: f64,
    cells: Vec<Cell>,
}

fn available_columns() -> usize {
    let width = DISPLAY_WIDTH.load(Ordering::Relaxed);
    if width == 0 { 80 } else { width.min(160) }
}

pub(crate) fn size(w: f64, h: f64, columns: usize, rows: usize) -> (f64, f64) {
    // The upstream default is a 40-column by 15-row Braille canvas. Leave room for labels.
    let width = ((w / 16.0).round() as usize + 16 * columns).min(available_columns());
    let height = ((h * 15.0 / 400.0).round() as usize + 5 * rows).clamp(5, 100);
    (width as f64 * CELL_WIDTH, height as f64 * CELL_HEIGHT)
}

pub(crate) fn write(doc: Doc) -> String {
    let columns = ((doc.w / CELL_WIDTH).round() as usize).clamp(1, available_columns());
    let rows = ((doc.h / CELL_HEIGHT).round() as usize).clamp(5, 100);
    let mut raster = Raster {
        columns,
        rows,
        sx: (2 * columns) as f64 / doc.w,
        sy: (4 * rows) as f64 / doc.h,
        cells: vec![Cell::default(); columns * rows],
    };
    for op in clip_ops(doc.ops) {
        match op {
            Op::Path { subs, fill, stroke } => {
                for (points, closed) in subs {
                    if let Some(fill) = &fill {
                        raster.polygon(&points, fill);
                    }
                    if let Some(stroke) = &stroke {
                        raster.path(&points, closed, stroke);
                    }
                }
            }
            Op::Circles { pts, r, fill } => raster.circles(&pts, r, &fill),
            Op::Rects {
                rects,
                fill,
                stroke,
                ..
            } => {
                for rect in rects {
                    raster.rect(rect, &fill, stroke.as_ref());
                }
            }
            Op::Text(text) => raster.text(text),
            Op::ClipBegin(_) | Op::ClipEnd => unreachable!("clips have been applied"),
        }
    }
    raster.output(DISPLAY_COLOR.load(Ordering::Relaxed))
}

fn range(start: f64, end: f64, limit: usize) -> Range<usize> {
    let bound = |v: f64| (v.ceil() as usize).min(limit);
    bound(start)..bound(end)
}

impl Raster {
    fn dot(&mut self, x: usize, y: usize, ink: Ink) {
        let cell = &mut self.cells[y / 4 * self.columns + x / 2];
        cell.dots |= DOTS[y % 4][x % 2];
        // One foreground colour per cell. Give strokes precedence over fills and grids.
        if ink.weight >= cell.ink.weight {
            cell.ink = ink;
        }
    }

    fn path(&mut self, points: &[(f64, f64)], closed: bool, stroke: &Stroke) {
        let Some(&first) = points.first() else { return };
        let mut previous = first;
        let mut offset = 0.0;
        let color = stroke.paint.color.as_str();
        let (weight, dash) = match color {
            GRID_X => return,
            GRID_Y => (1, Some((1.0, 23.0))),
            AXIS => (2, stroke.dash),
            _ => (4, stroke.dash),
        };
        let ink = Ink::paint(&stroke.paint, weight);
        if stroke.paint.alpha <= 0.0 {
            return;
        }
        let ends = points[1..].iter().copied().chain(closed.then_some(first));
        for next in ends {
            let length = (next.0 - previous.0).hypot(next.1 - previous.1);
            self.segment(previous, next, ink, dash, offset, length);
            offset += length;
            previous = next;
        }
    }

    fn segment(
        &mut self,
        a: (f64, f64),
        b: (f64, f64),
        ink: Ink,
        dash: Option<(f64, f64)>,
        offset: f64,
        length: f64,
    ) {
        let a = (a.0 * self.sx, a.1 * self.sy);
        let b = (b.0 * self.sx, b.1 * self.sy);
        let (dx, dy) = (b.0 - a.0, b.1 - a.1);
        if ![a.0, a.1, b.0, b.1, dx, dy].iter().all(|v| v.is_finite()) {
            return;
        }
        let bounds = (
            0.0,
            0.0,
            (2 * self.columns - 1) as f64,
            (4 * self.rows - 1) as f64,
        );
        let Some((start, end)) = clip_segment(a, b, bounds) else {
            return;
        };
        let span = ((end - start) * dx.abs().max(dy.abs())).ceil();
        let steps = span.min(bounds.2.max(bounds.3)) as usize;
        for step in 0..=steps {
            let t = start + (end - start) * step as f64 / steps.max(1) as f64;
            if dash.is_some_and(|(on, off)| (offset + t * length) % (on + off) >= on) {
                continue;
            }
            // DDA samples map into the containing dot, as in UnicodePlots' canvas.
            let x = (a.0 + t * dx).clamp(0.0, bounds.2).floor() as usize;
            let y = (a.1 + t * dy).clamp(0.0, bounds.3).floor() as usize;
            self.dot(x, y, ink);
        }
    }

    fn fill_span(&mut self, y: usize, start: f64, end: f64, ink: Ink, alpha: f64) {
        let density = (alpha * 16.0).round() as u8;
        for x in range(start, end, 2 * self.columns) {
            if DITHER[y % 4][x % 4] < density {
                self.dot(x, y, ink);
            }
        }
    }

    fn polygon(&mut self, points: &[(f64, f64)], fill: &Paint) {
        if points.len() < 3 || fill.alpha <= 0.0 {
            return;
        }
        let ink = Ink::paint(fill, 3);
        let (low, high) = points
            .iter()
            .map(|p| p.1 * self.sy)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), y| {
                (low.min(y), high.max(y))
            });
        let mut cuts = Vec::new();
        for y in range(low, high, 4 * self.rows) {
            let scan = y as f64 / self.sy;
            let edges = points.iter().zip(points.iter().cycle().skip(1));
            for (&(ax, ay), &(bx, by)) in edges {
                if (ay > scan) != (by > scan) {
                    cuts.push((ax + (scan - ay) * (bx - ax) / (by - ay)) * self.sx);
                }
            }
            cuts.sort_unstable_by(f64::total_cmp);
            for pair in cuts.chunks_exact(2) {
                self.fill_span(y, pair[0], pair[1], ink, fill.alpha);
            }
            cuts.clear();
        }
    }

    fn rect(&mut self, [x, y, w, h]: [f64; 4], fill: &Paint, stroke: Option<&Stroke>) {
        let ink = Ink::paint(fill, 3);
        // SVG uses a white stroke to separate adjacent bars. Leave a gap at terminal resolution.
        let gap = stroke
            .filter(|s| s.paint.color == "white")
            .map_or(0.0, |s| s.width / 2.0);
        let dx = gap.min(w / 4.0);
        let dy = gap.min(h / 4.0);
        for row in range((y + dy) * self.sy, (y + h - dy) * self.sy, 4 * self.rows) {
            self.fill_span(
                row,
                (x + dx) * self.sx,
                (x + w - dx) * self.sx,
                ink,
                fill.alpha,
            );
        }
    }

    fn circles(&mut self, points: &[(f64, f64)], radius: f64, fill: &Paint) {
        if fill.alpha <= 0.0 {
            return;
        }
        let ink = Ink::paint(fill, 4);
        for &(x, y) in points {
            let (x, y) = (x * self.sx, y * self.sy);
            let (rx, ry) = ((radius * self.sx).max(0.75), (radius * self.sy).max(0.75));
            for row in range(y - ry, y + ry, 4 * self.rows) {
                let d = (row as f64 - y) / ry;
                let span = rx * (1.0 - d * d).max(0.0).sqrt();
                for col in range(x - span, x + span, 2 * self.columns) {
                    self.dot(col, row, ink);
                }
            }
        }
    }

    fn text(&mut self, text: Text) {
        let (x, y) = (
            (text.x * self.sx / 2.0).round() as isize,
            ((text.y - 4.0) * self.sy / 4.0).floor() as isize,
        );
        let chars = text.s.chars().map(|c| if c.is_control() { ' ' } else { c });
        if text.vertical {
            let label: Vec<_> = chars.take(self.rows).collect();
            let start = (y - label.len() as isize / 2).clamp(0, (self.rows - label.len()) as isize);
            let x = (x - 1).max(0);
            if (0..self.columns as isize).contains(&x)
                && (start..start + label.len() as isize).all(|row| {
                    self.cells[row as usize * self.columns + x as usize]
                        .text
                        .is_none()
                })
            {
                for (i, c) in label.into_iter().enumerate() {
                    self.cells[(start as usize + i) * self.columns + x as usize].text = Some(c);
                }
            }
        } else if (0..self.rows as isize).contains(&y) {
            let label: Vec<_> = chars.take(self.columns).collect();
            let shift = match text.anchor {
                Anchor::Start => 0,
                Anchor::Middle => label.len() / 2,
                Anchor::End => label.len(),
            };
            let start = (x - shift as isize).clamp(0, (self.columns - label.len()) as isize);
            let index = y as usize * self.columns + start as usize;
            let cells = &mut self.cells[index..index + label.len()];
            if cells.iter().all(|c| c.text.is_none()) {
                for (cell, c) in cells.iter_mut().zip(label) {
                    cell.text = Some(c);
                }
            }
        }
    }

    fn output(&self, color: bool) -> String {
        let mut out = String::new();
        let rows = self.cells.chunks_exact(self.columns);
        let has_content = |row: &[Cell]| row.iter().any(|c| c.dots != 0 || c.text.is_some());
        let Some(first) = rows.clone().position(has_content) else {
            return out;
        };
        let last = rows.clone().rposition(has_content).unwrap();
        for row in rows.skip(first).take(last - first + 1) {
            let mut active = None;
            let end = row
                .iter()
                .rposition(|c| c.text != Some(' ') && (c.dots != 0 || c.text.is_some()));
            for cell in &row[..end.map_or(0, |i| i + 1)] {
                let (ch, ink) = match (cell.text, cell.dots) {
                    (Some(c), _) => (c, None),
                    (None, 0) => (' ', None),
                    (None, dots) => (
                        char::from_u32(0x2800 + u32::from(dots)).unwrap(),
                        cell.ink.color,
                    ),
                };
                if color && ch != ' ' && ink != active {
                    match ink {
                        Some(rgb) => {
                            let _ = write!(
                                out,
                                "\x1b[38;2;{};{};{}m",
                                rgb >> 16,
                                (rgb >> 8) & 255,
                                rgb & 255
                            );
                        }
                        None => out.push_str("\x1b[39m"),
                    }
                    active = ink;
                }
                out.push(ch);
            }
            if active.is_some() {
                out.push_str("\x1b[39m");
            }
            out.push('\n');
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn braille_dots_and_clipping() {
        // A 2-column, 1-row terminal exposes four-by-four addressable dots.
        let mut raster = Raster {
            columns: 2,
            rows: 1,
            sx: 1.0,
            sy: 1.0,
            cells: vec![Cell::default(); 2],
        };
        let ink = Ink::default();
        raster.dot(0, 0, ink);
        raster.dot(1, 3, ink);
        assert_eq!(raster.output(false), "⢁\n");
        raster.segment((-10.0, 1.0), (10.0, 1.0), ink, None, 0.0, 20.0);
        assert_eq!(raster.output(false), "⢓⠒\n");
    }

    #[test]
    fn frame_places_labels_outside_the_drawing() {
        let mut canvas = Canvas::default();
        let frame = Frame {
            title: "Example",
            xlabel: "x",
            ylabel: "response",
            xticks: &[(0.0, "−2".into()), (1.0, "2".into())],
            yticks: &[(0.0, "0".into()), (1.0, "0.4".into())],
            legend: &[("sample", "blue")],
        };
        let [l, t, r, b] = frame.draw(&mut canvas, [0.0, 0.0, 416.0, 320.0]).unwrap();
        canvas.line(&[(l, b), (r, t)], stroke("blue", 1.0));
        let output = write(Doc {
            w: 416.0,
            h: 320.0,
            title: String::new(),
            hash: 0,
            ops: canvas.ops,
        });
        let rows: Vec<_> = output.lines().collect();
        assert_eq!(rows[0].trim(), "Example");
        assert!(rows[1].contains('┌') && rows[1].contains('┐'));
        assert!(
            rows.iter()
                .any(|row| row.contains("response") && row.contains('│'))
        );
        assert!(
            rows.iter()
                .any(|row| row.contains("sample") && row.contains('│'))
        );
        assert!(rows[rows.len() - 3].contains('└') && rows[rows.len() - 3].contains('┘'));
        assert!(rows[rows.len() - 2].trim().starts_with("−2"));
        assert_eq!(rows.last().unwrap().trim(), "x");
    }
}
