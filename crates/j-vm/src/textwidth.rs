//! Terminal column width of characters, for `textwidth`: Julia's own table (utf8proc's
//! `charwidth`), generated into `textwidth_table.rs` by `tools/unicode/gen_textwidth.jl`.

#[path = "textwidth_table.rs"]
mod table;

fn in_table(t: &[(u32, u32)], c: u32) -> bool {
    t.binary_search_by(|&(lo, hi)| {
        if hi < c {
            std::cmp::Ordering::Less
        } else if lo > c {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    })
    .is_ok()
}

/// Columns a character occupies in a terminal (0, 1 or 2), as Julia's `textwidth(::Char)`.
pub fn char_width(c: char) -> usize {
    let u = c as u32;
    if (0x20..0x7F).contains(&u) {
        1
    } else if in_table(table::ZERO, u) {
        0
    } else if in_table(table::WIDE, u) {
        2
    } else {
        1
    }
}

/// Columns a string occupies, as Julia's `textwidth(::String)`.
pub fn str_width(s: &str) -> usize {
    s.chars().map(char_width).sum()
}
