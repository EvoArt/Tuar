//! Tokeniser for Tuar (Julia syntax subset).
use crate::ops_table::{Prec, SYM_OPS, WORD_OPS};

#[derive(Clone, Debug, PartialEq)]
pub enum StrPart {
    Lit(String),
    /// `$name`
    Var(String),
    /// `$( source )`: parsed recursively by the parser.
    Interp(String, u32),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Tok {
    Int(i64),
    /// `0x..`, `0b..`, `0o..`: the value and its width in bits (8, 16, 32, 64), as Julia types them
    UInt(u64, u8),
    /// An integer literal too large for `Int64` / `UInt64`: Julia's macro for it
    /// (`Core.@int128_str`, `Core.@uint128_str`, `Core.@big_str`) and the literal's text.
    BigLit(&'static str, String),
    Float(f64),
    Str(Vec<StrPart>),
    Char(char),
    Ident(String),
    /// `var"end"`: a keyword's spelling used as a name
    VarIdent(String),
    /// Operator spelling, including a leading `.` for dotted operators (`.+`).
    Op(String),
    /// Postfix adjoint `'`
    Prime,
    Macro(String),
    /// backtick command literal (raw text)
    Cmd(String),
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Comma,
    Semi,
    Newline,
    Eof,
}

#[derive(Clone, Debug)]
pub struct Token {
    pub tok: Tok,
    pub line: u32,
    /// Whitespace (not newline) immediately before this token.
    pub ws: bool,
    pub start: usize,
    pub end: usize,
    /// Precedence group, if it is an operator (`parser::op_prec`).
    pub prec: Option<Prec>,
}

#[derive(Debug, Clone)]
pub struct LexError {
    pub msg: String,
    pub line: u32,
    pub incomplete: bool,
}

pub fn is_word_op(s: &str) -> bool {
    WORD_OPS.iter().any(|(w, _)| *w == s)
}

fn is_ident_start(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic() || c == '_';
    }
    c.is_alphabetic() || c == '_' || (c as u32 > 0x7f && is_unicode_ident_extra(c))
}

/// Non-letter Unicode characters Julia accepts in identifiers (maths symbols, emoji, ...).
fn is_unicode_ident_extra(c: char) -> bool {
    matches!(c, '∇' | '∂' | 'ℯ' | '℘' | '℮' | '∞' | '∑' | '∏' | '∐' | '∅' | 'ℏ' | '°')
        || ('\u{2100}'..='\u{214F}').contains(&c)
        // box drawing and block elements: `Λ▔` (Combinatorics.jl)
        || ('\u{2500}'..='\u{259F}').contains(&c)
        || ('\u{1D400}'..='\u{1D7FF}').contains(&c)
        || ('\u{1F300}'..='\u{1FAFF}').contains(&c)
}

fn is_combining(c: char) -> bool {
    ('\u{0300}'..='\u{036F}').contains(&c)
        || ('\u{1AB0}'..='\u{1AFF}').contains(&c)
        || ('\u{1DC0}'..='\u{1DFF}').contains(&c)
        || ('\u{20D0}'..='\u{20FF}').contains(&c)
        || ('\u{FE20}'..='\u{FE2F}').contains(&c)
}

fn is_ident_char(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_' || c == '!';
    }
    c.is_alphanumeric()
        || c == '_'
        || c == '!'
        || c == '′'
        || c == '″'
        || c == '‴'
        || is_combining(c)
        || ('\u{2070}'..='\u{209F}').contains(&c)
        || is_unicode_ident_extra(c)
}

pub struct Lexer<'a> {
    src: &'a str,
    /// byte position in `src`, always at a character
    i: usize,
    line: u32,
    toks: Vec<Token>,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str, first_line: u32) -> Self {
        Lexer { src, i: 0, line: first_line, toks: Vec::with_capacity(src.len() / 5 + 4) }
    }

    /// The character `k` characters ahead.
    #[inline]
    fn peekc(&self, k: usize) -> Option<char> {
        match self.src.as_bytes().get(self.i..self.i + k + 1) {
            Some(b) if b.is_ascii() => Some(b[k] as char),
            _ => self.src.get(self.i..)?.chars().nth(k),
        }
    }
    /// Skip `c`, the character at the cursor.
    #[inline]
    fn skip(&mut self, c: char) {
        self.i += c.len_utf8();
    }
    fn pos(&self) -> usize {
        self.i
    }
    /// Advance to the next byte for which `stop` holds (or the end), and return the text passed.
    /// `stop` must hold only for ASCII bytes.
    fn run_until(&mut self, stop: impl Fn(u8) -> bool) -> &'a str {
        let rest = &self.src[self.i..];
        let n = rest.bytes().position(stop).unwrap_or(rest.len());
        self.i += n;
        &rest[..n]
    }
    fn err<T>(&self, msg: impl Into<String>, incomplete: bool) -> Result<T, LexError> {
        Err(LexError { msg: msg.into(), line: self.line, incomplete })
    }

    pub fn tokenize(mut self) -> Result<Vec<Token>, LexError> {
        loop {
            let mut ws = false;
            // skip whitespace and comments (not newlines)
            loop {
                match self.peekc(0) {
                    Some(' ') | Some('\t') | Some('\r') => {
                        self.i += 1;
                        ws = true;
                    }
                    Some('\\') if self.peekc(1) == Some('\n') => {
                        self.i += 1; // line continuation is not Julia, but harmless
                    }
                    Some('#') => {
                        if self.peekc(1) == Some('=') {
                            self.block_comment()?;
                        } else {
                            self.run_until(|b| b == b'\n');
                        }
                        ws = true;
                    }
                    _ => break,
                }
            }
            let start = self.pos();
            let line = self.line;
            let Some(c) = self.peekc(0) else {
                self.push(Tok::Eof, line, ws, start);
                break;
            };
            let tok = match c {
                '\n' => {
                    self.i += 1;
                    self.line += 1;
                    Tok::Newline
                }
                '(' => {
                    self.i += 1;
                    Tok::LParen
                }
                ')' => {
                    self.i += 1;
                    Tok::RParen
                }
                '[' => {
                    self.i += 1;
                    Tok::LBracket
                }
                ']' => {
                    self.i += 1;
                    Tok::RBracket
                }
                '{' => {
                    self.i += 1;
                    Tok::LBrace
                }
                '}' => {
                    self.i += 1;
                    Tok::RBrace
                }
                ',' => {
                    self.i += 1;
                    Tok::Comma
                }
                ';' => {
                    self.i += 1;
                    Tok::Semi
                }
                '"' => {
                    // `name"..."` is a string macro: raw contents, no escapes or interpolation
                    let raw = !ws && matches!(self.toks.last().map(|t| &t.tok), Some(Tok::Ident(_)));
                    // `var"#self#"`: an identifier with any characters
                    if raw && matches!(self.toks.last().map(|t| &t.tok), Some(Tok::Ident(s)) if s == "var") {
                        let prev = self.toks.pop().unwrap();
                        let name = match self.raw_string()? {
                            Tok::Str(parts) => parts
                                .iter()
                                .map(|p| match p {
                                    StrPart::Lit(s) => s.as_str(),
                                    _ => "",
                                })
                                .collect::<String>(),
                            _ => String::new(),
                        };
                        let tok = if crate::parser::is_reserved(&name) || is_word_op(&name) { Tok::VarIdent(name) } else { Tok::Ident(name) };
                        self.toks.push(Token { tok, end: self.i, ..prev });
                        continue;
                    }
                    if raw { self.raw_string()? } else { self.string()? }
                }
                '`' => {
                    self.i += 1;
                    let mut s = String::new();
                    loop {
                        match self.peekc(0) {
                            None => return self.err("unterminated command literal", true),
                            Some('`') => {
                                self.i += 1;
                                break;
                            }
                            Some(c) => {
                                if c == '\n' {
                                    self.line += 1;
                                }
                                s.push(c);
                                self.skip(c);
                            }
                        }
                    }
                    Tok::Cmd(s)
                }
                '\'' => {
                    if self.prime_allowed(ws) {
                        self.i += 1;
                        Tok::Prime
                    } else {
                        self.char_lit()?
                    }
                }
                '@' => {
                    self.i += 1;
                    if self.peekc(0) == Some('.') {
                        self.i += 1;
                        Tok::Macro("@__dot__".into())
                    } else {
                        let name = self.ident_str();
                        if name.is_empty() {
                            return self.err("expected macro name after `@`", false);
                        }
                        Tok::Macro(format!("@{name}"))
                    }
                }
                c if c.is_ascii_digit() => self.number()?,
                '.' if self.peekc(1).is_some_and(|d| d.is_ascii_digit()) && !self.prev_is_value() => self.number()?,
                c if is_ident_start(c) => {
                    let s = self.ident_str();
                    Tok::Ident(s)
                }
                _ => self.operator()?,
            };
            self.push(tok, line, ws, start);
        }
        Ok(self.toks)
    }

    fn push(&mut self, tok: Tok, line: u32, ws: bool, start: usize) {
        let end = self.pos();
        let prec = if let Tok::Op(o) = &tok { crate::parser::op_prec(o) } else { None };
        self.toks.push(Token { tok, line, ws, start, end, prec });
    }

    fn prev_is_value(&self) -> bool {
        matches!(
            self.toks.last().map(|t| &t.tok),
            Some(Tok::Ident(_) | Tok::VarIdent(_) | Tok::Int(_) | Tok::UInt(..) | Tok::BigLit(..) | Tok::Float(_) | Tok::RParen | Tok::RBracket | Tok::RBrace | Tok::Prime | Tok::Str(_))
        )
    }

    fn prime_allowed(&self, ws: bool) -> bool {
        if ws {
            return false;
        }
        match self.toks.last().map(|t| &t.tok) {
            Some(Tok::Ident(s)) => !crate::parser::is_reserved(s) || s == "end",
            Some(Tok::VarIdent(_) | Tok::Int(_) | Tok::UInt(..) | Tok::BigLit(..) | Tok::Float(_) | Tok::RParen | Tok::RBracket | Tok::RBrace | Tok::Prime) => true,
            _ => false,
        }
    }

    fn block_comment(&mut self) -> Result<(), LexError> {
        // at "#="
        self.i += 2;
        let mut depth = 1;
        while depth > 0 {
            match self.peekc(0) {
                None => return self.err("unterminated block comment", true),
                Some('#') if self.peekc(1) == Some('=') => {
                    depth += 1;
                    self.i += 2;
                }
                Some('=') if self.peekc(1) == Some('#') => {
                    depth -= 1;
                    self.i += 2;
                }
                Some('\n') => {
                    self.line += 1;
                    self.i += 1;
                }
                Some(c) => self.skip(c),
            }
        }
        Ok(())
    }

    fn ident_str(&mut self) -> String {
        let start = self.i;
        while let Some(c) = self.peekc(0) {
            if self.i == start && !is_ident_start(c) {
                break;
            }
            if !is_ident_char(c) {
                break;
            }
            // `a!=b` is `a != b`
            if c == '!' && self.peekc(1) == Some('=') {
                break;
            }
            self.skip(c);
        }
        self.src[start..self.i].to_string()
    }

    fn number(&mut self) -> Result<Tok, LexError> {
        let start = self.i;
        // hex / binary / octal
        if self.peekc(0) == Some('0') && matches!(self.peekc(1), Some('x' | 'b' | 'o')) {
            let radix = match self.peekc(1) {
                Some('x') => 16,
                Some('b') => 2,
                _ => 8,
            };
            self.i += 2;
            let mut digits = String::new();
            while let Some(c) = self.peekc(0) {
                if c.is_digit(radix) {
                    digits.push(c);
                } else if c != '_' {
                    break;
                }
                self.i += 1;
            }
            // Julia's type: the fewest bits that hold the value and the same number of digits with
            // a leading 1 (`0x01` is a `UInt8`, `0x001` a `UInt16`)
            let per = match radix {
                16 => 4,
                8 => 3,
                _ => 1,
            };
            let need = (digits.len().max(1) as u32 - 1) * per + 1;
            let text = format!("0{}{digits}", match radix {
                16 => 'x',
                8 => 'o',
                _ => 'b',
            });
            return match u128::from_str_radix(&digits, radix) {
                Ok(v) => {
                    let need = need.max(128 - v.leading_zeros());
                    Ok(match need {
                        0..=64 => Tok::UInt(v as u64, [8u8, 16, 32, 64].into_iter().find(|b| *b as u32 >= need).unwrap()),
                        65..=128 => Tok::BigLit("Core.@uint128_str", text),
                        _ => Tok::BigLit("Core.@big_str", text),
                    })
                }
                Err(_) if !digits.is_empty() && digits.chars().all(|c| c.is_digit(radix)) => Ok(Tok::BigLit("Core.@big_str", text)),
                Err(_) => self.err("invalid integer literal", false),
            };
        }
        let mut text = String::new();
        let mut is_float = false;
        let mut digits = |lx: &mut Self, text: &mut String| {
            while let Some(c) = lx.peekc(0) {
                if c.is_ascii_digit() {
                    text.push(c);
                } else if c == '_' && lx.peekc(1).is_some_and(|d| d.is_ascii_digit()) {
                } else {
                    break;
                }
                lx.i += 1;
            }
        };
        digits(self, &mut text);
        if self.peekc(0) == Some('.') {
            let next = self.peekc(1);
            let take = match next {
                Some(d) if d.is_ascii_digit() => true,
                // `1.` followed by something that can't start an operator/field: still a float
                None => true,
                Some(c) => c.is_whitespace() || matches!(c, ')' | ']' | '}' | ',' | ';') || (c == 'e' && self.peekc(2).is_some_and(|d| d.is_ascii_digit() || d == '-' || d == '+')),
            };
            // never eat `..` (range-ish) or `.op`
            if take && next != Some('.') {
                is_float = true;
                text.push('.');
                self.i += 1;
                digits(self, &mut text);
            }
        }
        if matches!(self.peekc(0), Some('e' | 'E' | 'f')) {
            let sign = matches!(self.peekc(1), Some('+' | '-'));
            let d = self.peekc(if sign { 2 } else { 1 });
            if d.is_some_and(|d| d.is_ascii_digit()) {
                is_float = true;
                text.push('e');
                self.i += 1;
                if sign {
                    text.push(self.peekc(0).unwrap());
                    self.i += 1;
                }
                digits(self, &mut text);
            }
        }
        if text.starts_with('.') {
            text.insert(0, '0');
        }
        let _ = start;
        if is_float {
            text.parse::<f64>().map(Tok::Float).or_else(|_| self.err("invalid float literal", false))
        } else {
            match text.parse::<i64>() {
                Ok(v) => Ok(Tok::Int(v)),
                // Julia's `Int128`, then `BigInt`
                Err(_) if text.parse::<i128>().is_ok() => Ok(Tok::BigLit("Core.@int128_str", text)),
                Err(_) => Ok(Tok::BigLit("Core.@big_str", text)),
            }
        }
    }

    fn escape(&mut self) -> Result<char, LexError> {
        // after backslash
        let Some(c) = self.peekc(0) else { return self.err("unterminated escape", true) };
        self.skip(c);
        Ok(match c {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            '0' => '\0',
            'e' => '\u{1b}',
            'a' => '\u{7}',
            'b' => '\u{8}',
            'f' => '\u{c}',
            'v' => '\u{b}',
            '\\' => '\\',
            '"' => '"',
            '\'' => '\'',
            '$' => '$',
            'x' | 'u' | 'U' => {
                let max = match c {
                    'x' => 2,
                    'u' => 4,
                    _ => 8,
                };
                let braced = self.peekc(0) == Some('{');
                if braced {
                    self.i += 1;
                }
                let mut v = 0u32;
                let mut n = 0;
                while let Some(h) = self.peekc(0) {
                    if (!braced && n >= max) || !h.is_ascii_hexdigit() {
                        break;
                    }
                    v = v * 16 + h.to_digit(16).unwrap();
                    n += 1;
                    self.i += 1;
                }
                if braced && self.peekc(0) == Some('}') {
                    self.i += 1;
                }
                char::from_u32(v).unwrap_or('\u{fffd}')
            }
            '`' => '`',
            other => return self.err(format!("invalid escape sequence \\{other}"), false),
        })
    }

    fn string(&mut self) -> Result<Tok, LexError> {
        let triple = self.peekc(1) == Some('"') && self.peekc(2) == Some('"');
        self.i += if triple { 3 } else { 1 };
        let mut parts: Vec<StrPart> = Vec::new();
        let mut lit = String::new();
        loop {
            lit.push_str(self.run_until(|b| matches!(b, b'"' | b'\\' | b'$' | b'\n')));
            let Some(c) = self.peekc(0) else { return self.err("unterminated string", true) };
            if c == '"' {
                if !triple {
                    self.i += 1;
                    break;
                }
                if self.peekc(1) == Some('"') && self.peekc(2) == Some('"') {
                    self.i += 3;
                    break;
                }
            }
            self.i += 1;
            match c {
                '\\' => {
                    if triple && self.peekc(0) == Some('\n') {
                        // line continuation inside triple-quoted string
                        self.i += 1;
                        self.line += 1;
                        continue;
                    }
                    let e = self.escape()?;
                    lit.push(e)
                }
                '$' => {
                    if self.peekc(0) == Some('(') {
                        self.i += 1;
                        let line = self.line;
                        let s0 = self.pos();
                        let mut depth = 1;
                        while depth > 0 {
                            match self.peekc(0) {
                                None => return self.err("unterminated interpolation", true),
                                Some('(') => depth += 1,
                                Some(')') => depth -= 1,
                                Some('\n') => self.line += 1,
                                Some('"') => {
                                    // nested string inside interpolation: skip it
                                    let save_line = self.line;
                                    self.string()?;
                                    let _ = save_line;
                                    continue;
                                }
                                _ => {}
                            }
                            let c = self.peekc(0).unwrap();
                            self.skip(c);
                        }
                        // (before the closing parenthesis)
                        let s1 = self.i - 1;
                        if !lit.is_empty() {
                            parts.push(StrPart::Lit(std::mem::take(&mut lit)));
                        }
                        parts.push(StrPart::Interp(self.src[s0..s1].to_string(), line));
                    } else {
                        let name = self.ident_str();
                        if name.is_empty() {
                            return self.err("invalid interpolation syntax: `$` must be followed by a name or `(`", false);
                        }
                        if !lit.is_empty() {
                            parts.push(StrPart::Lit(std::mem::take(&mut lit)));
                        }
                        parts.push(StrPart::Var(name));
                    }
                }
                '\n' => {
                    self.line += 1;
                    lit.push('\n')
                }
                c => lit.push(c),
            }
        }
        if !lit.is_empty() || parts.is_empty() {
            parts.push(StrPart::Lit(lit));
        }
        if triple {
            dedent_triple(&mut parts);
        }
        Ok(Tok::Str(parts))
    }

    /// Contents of a string macro literal: kept verbatim except `\"` becomes `"`.
    fn raw_string(&mut self) -> Result<Tok, LexError> {
        let triple = self.peekc(1) == Some('"') && self.peekc(2) == Some('"');
        self.i += if triple { 3 } else { 1 };
        let mut lit = String::new();
        loop {
            lit.push_str(self.run_until(|b| matches!(b, b'"' | b'\\' | b'\n')));
            let Some(c) = self.peekc(0) else { return self.err("unterminated string", true) };
            if c == '"' {
                if !triple {
                    self.i += 1;
                    break;
                }
                if self.peekc(1) == Some('"') && self.peekc(2) == Some('"') {
                    self.i += 3;
                    break;
                }
            }
            if c == '\\' && self.peekc(1) == Some('"') {
                lit.push('"');
                self.i += 2;
                continue;
            }
            if c == '\n' {
                self.line += 1;
            }
            lit.push(c);
            self.i += 1;
        }
        let mut parts = vec![StrPart::Lit(lit)];
        if triple {
            dedent_triple(&mut parts);
        }
        Ok(Tok::Str(parts))
    }

    fn char_lit(&mut self) -> Result<Tok, LexError> {
        self.i += 1; // opening '
        let c = match self.peekc(0) {
            None => return self.err("unterminated character literal", true),
            Some('\\') => {
                self.i += 1;
                self.escape()?
            }
            Some(c) => {
                self.skip(c);
                c
            }
        };
        if self.peekc(0) != Some('\'') {
            return self.err("character literal must contain exactly one character", false);
        }
        self.i += 1;
        Ok(Tok::Char(c))
    }

    fn operator(&mut self) -> Result<Tok, LexError> {
        let rest = &self.src[self.pos()..];
        // dotted operator: `.+`, `.==`, `.=` ...
        if let Some(after) = rest.strip_prefix('.') {
            if !after.starts_with('.') {
                if let Some((op, prec, dottable)) = longest_op(after) {
                    if dottable && op != "." {
                        let n = 1 + op.len();
                        self.i += n;
                        let suffix = self.op_suffix(op, prec);
                        return Ok(Tok::Op(format!(".{op}{suffix}")));
                    }
                }
            }
        }
        match longest_op(rest) {
            Some((op, prec, _)) => {
                self.i += op.len();
                let suffix = self.op_suffix(op, prec);
                Ok(Tok::Op(format!("{op}{suffix}")))
            }
            None => {
                let c = self.peekc(0).unwrap();
                self.err(format!("unexpected character `{c}`"), false)
            }
        }
    }
}

impl Lexer<'_> {
    /// Subscripts, superscripts and primes right after an operator belong to it: `+₁`, `∗ₚ`,
    /// `==′` (Julia's operator suffixes; not on syntactic operators such as `=` or `&&`).
    fn op_suffix(&mut self, op: &str, prec: crate::ops_table::Prec) -> String {
        use crate::ops_table::Prec;
        let takes = matches!(prec, Prec::Arrow | Prec::Comparison | Prec::Plus | Prec::Bitshift | Prec::Times | Prec::Rational | Prec::Power)
            && !matches!(op, "->" | "-->" | "<:" | ">:");
        let mut s = String::new();
        while takes {
            match self.peekc(0) {
                Some(c) if is_op_suffix(c) => {
                    s.push(c);
                    self.skip(c);
                }
                _ => break,
            }
        }
        s
    }
}

/// A character that may follow an operator as part of it (Julia's operator suffixes).
pub fn is_op_suffix(c: char) -> bool {
    matches!(c, '\u{B2}' | '\u{B3}' | '\u{B9}' | '\u{2057}')
        || ('\u{2032}'..='\u{2037}').contains(&c)
        || ('\u{2070}'..='\u{209C}').contains(&c)
        || ('\u{1D62}'..='\u{1D6A}').contains(&c)
}

fn longest_op(s: &str) -> Option<(&'static str, crate::ops_table::Prec, bool)> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    type Entry = (&'static str, crate::ops_table::Prec, bool);
    // operators by first character, longest first (SYM_OPS is sorted longest-first)
    static ASCII: OnceLock<Vec<Vec<Entry>>> = OnceLock::new();
    static OTHER: OnceLock<HashMap<char, Vec<Entry>>> = OnceLock::new();
    let c = s.chars().next()?;
    let ops = if c.is_ascii() {
        let table = ASCII.get_or_init(|| {
            let mut t = vec![Vec::new(); 128];
            for e in SYM_OPS.iter().filter(|e| e.0.as_bytes()[0] < 128) {
                t[e.0.as_bytes()[0] as usize].push(*e);
            }
            t
        });
        &table[c as usize]
    } else {
        let table = OTHER.get_or_init(|| {
            let mut m: HashMap<char, Vec<Entry>> = HashMap::new();
            for e in SYM_OPS.iter().filter(|e| e.0.as_bytes()[0] >= 128) {
                m.entry(e.0.chars().next().unwrap()).or_default().push(*e);
            }
            m
        });
        table.get(&c)?
    };
    ops.iter().find(|(op, _, _)| s.starts_with(op)).copied()
}

/// Julia's triple-quoted string rules: drop a leading newline, remove common indentation.
fn dedent_triple(parts: &mut [StrPart]) {
    if let Some(StrPart::Lit(first)) = parts.first_mut() {
        if let Some(stripped) = first.strip_prefix('\n') {
            *first = stripped.to_string();
        } else if let Some(stripped) = first.strip_prefix("\r\n") {
            *first = stripped.to_string();
        }
    }
    // compute minimum indentation of lines across literal parts (line starts only)
    let mut min_indent: Option<usize> = None;
    let mut at_line_start = true;
    let nparts = parts.len();
    for (pi, p) in parts.iter().enumerate() {
        match p {
            StrPart::Lit(s) => {
                let lines: Vec<&str> = s.split('\n').collect();
                for (li, l) in lines.iter().enumerate() {
                    let starts = if li == 0 { at_line_start } else { true };
                    if starts {
                        let ind = l.chars().take_while(|c| *c == ' ' || *c == '\t').count();
                        let is_last_line = pi == nparts - 1 && li == lines.len() - 1;
                        let blank = ind == l.chars().count();
                        if !blank || is_last_line {
                            min_indent = Some(min_indent.map_or(ind, |m| m.min(ind)));
                        }
                    }
                }
                at_line_start = s.ends_with('\n');
            }
            _ => {
                if at_line_start {
                    min_indent = Some(0);
                }
                at_line_start = false;
            }
        }
    }
    let Some(k) = min_indent else { return };
    if k == 0 {
        return;
    }
    let mut at_line_start = true;
    for p in parts.iter_mut() {
        if let StrPart::Lit(s) = p {
            let mut out = String::new();
            for (li, l) in s.split('\n').enumerate() {
                if li > 0 {
                    out.push('\n');
                }
                let starts = if li == 0 { at_line_start } else { true };
                if starts {
                    let drop = l.chars().take(k).take_while(|c| *c == ' ' || *c == '\t').count();
                    out.push_str(&l.chars().skip(drop).collect::<String>());
                } else {
                    out.push_str(l);
                }
            }
            at_line_start = s.ends_with('\n');
            *s = out;
        } else {
            at_line_start = false;
        }
    }
}

pub fn tokenize(src: &str, first_line: u32) -> Result<Vec<Token>, LexError> {
    Lexer::new(src, first_line).tokenize()
}
