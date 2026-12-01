//! Tuar surface syntax: lexer and parser producing a Julia-`Expr`-shaped tree.
//!
//! The tree deliberately mirrors Julia's `Expr` (same heads, same argument order) so that parses
//! can be checked against Julia itself (see `tools/syntax` and `tests/syntax`).

pub mod conformance;
pub mod expr;
pub mod fmt;
pub mod lexer;
pub mod ops_table;
pub mod parser;
pub mod sexpr;

pub use expr::Expr;
pub use parser::{parse_toplevel, parse_toplevel_at, ParseError};
