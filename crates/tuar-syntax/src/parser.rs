//! Recursive-descent parser for Tuar's Julia-subset syntax. Structure follows JuliaSyntax's
//! precedence chain (lowest first):
//!
//! assignment → comma → pair → conditional → arrow → `||` → `&&` → comparison → `<|` → `|>`
//! → range → plus → bitshift → times → rational → where → juxtapose → unary → power → decl
//! → call/postfix → atom
use crate::expr::Expr;
use crate::lexer::{is_word_op, tokenize, StrPart, Tok, Token};
use crate::ops_table::{Prec, SYM_OPS, WORD_OPS};
use std::rc::Rc;

#[derive(Debug, Clone)]
pub struct ParseError {
    pub msg: String,
    pub line: u32,
    /// Input ended early (the REPL uses this to ask for more lines).
    pub incomplete: bool,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "syntax error (line {}): {}", self.line, self.msg)
    }
}

type PResult<T> = Result<T, ParseError>;

const RESERVED: &[&str] = &[
    "baremodule", "begin", "break", "catch", "const", "continue", "do", "else", "elseif", "end",
    "export", "finally", "for", "function", "global", "if", "import", "let", "local", "macro",
    "module", "quote", "return", "struct", "try", "using", "while",
];

pub fn is_reserved(s: &str) -> bool {
    RESERVED.contains(&s)
}

/// Precedence group of an operator spelling (dotted operators share their base operator's group).
pub fn op_prec(op: &str) -> Option<Prec> {
    use std::collections::HashMap;
    use std::sync::OnceLock;
    static PREC: OnceLock<HashMap<&'static str, Prec>> = OnceLock::new();
    let table = PREC.get_or_init(|| {
        let mut m: HashMap<&'static str, Prec> = HashMap::with_capacity(SYM_OPS.len() + WORD_OPS.len());
        // first match wins, as the linear search did
        for (o, p, _) in SYM_OPS.iter().rev() {
            m.insert(o, *p);
        }
        for (w, p) in WORD_OPS.iter().rev() {
            m.insert(w, *p);
        }
        m
    });
    let base = if op.len() > 1 && op.starts_with('.') && op != ".." && op != "..." { &op[1..] } else { op };
    // `+₁` has the precedence of `+`
    let base = base.trim_end_matches(crate::lexer::is_op_suffix);
    table.get(base).copied()
}

fn is_dotted(op: &str) -> bool {
    op.len() > 1 && op.starts_with('.') && op != ".." && op != "..."
}

#[derive(Clone, Copy)]
struct Ctx {
    /// Newlines are statement separators (false inside parens/braces).
    nl: bool,
    /// Whitespace separates elements (inside `[...]` and macro arguments).
    space: bool,
    /// Parsing the `then` branch of `a ? b : c`: a spaced `:` ends the expression.
    ternary: bool,
    /// Inside indexing brackets: `end`/`begin` are values.
    index: bool,
    /// Inside a `for` spec / generator: `in`, `∈` and `=` end the iteration variable.
    no_eq: bool,
    /// Directly inside `[...]` (not in parentheses or call arguments within it): a macro's
    /// space-separated arguments end at `for`, so `[@m f(x) for x in xs]` is a comprehension.
    in_bracket: bool,
}

/// A token by position: cheap to hold while the parser moves on (tokens own their text, and a
/// docstring's is long).
struct TokRef {
    toks: Rc<[Token]>,
    i: usize,
}

impl std::ops::Deref for TokRef {
    type Target = Token;
    fn deref(&self) -> &Token {
        &self.toks[self.i]
    }
}

pub struct Parser {
    toks: Rc<[Token]>,
    pos: usize,
    ctx: Vec<Ctx>,
}

impl Parser {
    pub fn new(toks: Vec<Token>) -> Self {
        Parser { toks: toks.into(), pos: 0, ctx: vec![Ctx { nl: true, space: false, ternary: false, index: false, no_eq: false, in_bracket: false }] }
    }

    // ---------------------------------------------------------------- token access

    fn cx(&self) -> Ctx {
        *self.ctx.last().unwrap()
    }
    fn push_ctx(&mut self, f: impl FnOnce(&mut Ctx)) {
        let mut c = self.cx();
        f(&mut c);
        self.ctx.push(c);
    }
    fn pop_ctx(&mut self) {
        self.ctx.pop();
    }

    fn skip_insignificant_nl(&mut self) {
        if !self.cx().nl {
            while matches!(self.toks[self.pos].tok, Tok::Newline) {
                self.pos += 1;
            }
        }
    }
    fn peek(&mut self) -> &Token {
        self.skip_insignificant_nl();
        &self.toks[self.pos]
    }
    fn peek_tok(&mut self) -> Tok {
        self.peek().tok.clone()
    }
    /// Token after the current one (raw, no newline skipping).
    fn peek2(&mut self) -> &Token {
        self.skip_insignificant_nl();
        let i = (self.pos + 1).min(self.toks.len() - 1);
        &self.toks[i]
    }
    /// The token at `i`, to keep while the parser moves on.
    fn hold(&self, i: usize) -> TokRef {
        TokRef { toks: self.toks.clone(), i }
    }
    fn hold_peek(&mut self) -> TokRef {
        self.skip_insignificant_nl();
        self.hold(self.pos)
    }
    fn hold_peek2(&mut self) -> TokRef {
        self.skip_insignificant_nl();
        self.hold((self.pos + 1).min(self.toks.len() - 1))
    }
    /// The current token is an operator of precedence `p`: its spelling.
    fn op_of(&mut self, p: Prec) -> Option<&str> {
        let t = self.peek();
        match &t.tok {
            Tok::Op(o) if t.prec == Some(p) => Some(o),
            _ => None,
        }
    }
    fn next(&mut self) -> TokRef {
        self.skip_insignificant_nl();
        let t = self.hold(self.pos);
        if !matches!(t.tok, Tok::Eof) {
            self.pos += 1;
        }
        t
    }
    fn line(&mut self) -> u32 {
        self.peek().line
    }
    fn skip_newlines(&mut self) {
        while matches!(self.toks[self.pos].tok, Tok::Newline) {
            self.pos += 1;
        }
    }
    fn at_eof(&mut self) -> bool {
        matches!(self.peek().tok, Tok::Eof)
    }

    fn err<T>(&mut self, msg: impl Into<String>) -> PResult<T> {
        let t = self.hold_peek();
        Err(ParseError { msg: msg.into(), line: t.line, incomplete: matches!(t.tok, Tok::Eof) })
    }

    fn is_op(&mut self, s: &str) -> bool {
        matches!(&self.peek().tok, Tok::Op(o) if o == s)
    }
    fn is_ident(&mut self, s: &str) -> bool {
        matches!(&self.peek().tok, Tok::Ident(o) if o == s)
    }
    fn expect(&mut self, t: Tok, what: &str) -> PResult<()> {
        if self.peek().tok == t {
            self.next();
            Ok(())
        } else {
            let found = describe(&self.peek().tok);
            self.err(format!("expected {what}, found {found}"))
        }
    }
    fn expect_end(&mut self, what: &str) -> PResult<()> {
        self.skip_newlines_and_semis();
        if self.is_ident("end") {
            self.next();
            Ok(())
        } else {
            let found = describe(&self.peek().tok);
            self.err(format!("expected `end` to close {what}, found {found}"))
        }
    }
    fn skip_newlines_and_semis(&mut self) {
        while matches!(self.toks[self.pos].tok, Tok::Newline | Tok::Semi) {
            self.pos += 1;
        }
    }

    /// Is the current token an expression terminator for statement purposes?
    fn at_stmt_end(&mut self) -> bool {
        let t = &self.peek().tok;
        match t {
            Tok::Newline | Tok::Semi | Tok::Eof | Tok::RParen | Tok::RBracket | Tok::RBrace | Tok::Comma => true,
            Tok::Ident(s) => matches!(s.as_str(), "end" | "else" | "elseif" | "catch" | "finally"),
            _ => false,
        }
    }

    // ---------------------------------------------------------------- statements

    pub fn parse_toplevel(&mut self) -> PResult<Expr> {
        let mut out = Vec::new();
        loop {
            self.skip_newlines_and_semis();
            if self.at_eof() {
                break;
            }
            let line = self.line();
            let mut stmts = vec![self.parse_docstring_stmt()?];
            while matches!(self.toks[self.pos].tok, Tok::Semi) {
                self.pos += 1;
                if matches!(self.toks[self.pos].tok, Tok::Newline | Tok::Eof) {
                    break;
                }
                stmts.push(self.parse_docstring_stmt()?);
            }
            out.push(Expr::Line(line));
            if stmts.len() == 1 {
                out.push(stmts.pop().unwrap());
            } else {
                let mut v = Vec::new();
                for s in stmts {
                    v.push(Expr::Line(line));
                    v.push(s);
                }
                out.push(Expr::node("toplevel", v));
            }
            match self.toks[self.pos].tok {
                Tok::Newline | Tok::Eof => {}
                _ => {
                    let found = describe(&self.toks[self.pos].tok);
                    return self.err(format!("extra token {found} after end of expression"));
                }
            }
        }
        Ok(Expr::node("toplevel", out))
    }

    /// A statement, attaching a preceding docstring if present.
    fn parse_docstring_stmt(&mut self) -> PResult<Expr> {
        let e = self.parse_stmt()?;
        let is_doc = matches!(e, Expr::Str(_)) || e.is_head("string");
        if is_doc && matches!(self.toks[self.pos].tok, Tok::Newline) {
            let save = self.pos;
            self.pos += 1;
            let next_ok = !matches!(&self.toks[self.pos].tok, Tok::Newline | Tok::Eof)
                && !matches!(&self.toks[self.pos].tok, Tok::Ident(s) if matches!(s.as_str(), "end" | "catch" | "finally" | "else" | "elseif"));
            if next_ok {
                let def = self.parse_stmt()?;
                return Ok(Expr::node("macrocall", vec![Expr::sym("Core.@doc"), e, def]));
            }
            self.pos = save;
        }
        Ok(e)
    }

    fn parse_stmt(&mut self) -> PResult<Expr> {
        self.parse_eq()
    }

    /// Block of statements until one of the terminator keywords (not consumed).
    fn parse_block(&mut self, terms: &[&str]) -> PResult<Expr> {
        self.parse_block_docs(terms, false)
    }

    /// `docs`: strings before definitions are docstrings (top level, `begin`, `module`).
    fn parse_block_docs(&mut self, terms: &[&str], docs: bool) -> PResult<Expr> {
        self.push_ctx(|c| {
            c.nl = true;
            c.space = false;
            c.in_bracket = false;
            c.ternary = false;
            c.index = false;
            c.no_eq = false;
        });
        let mut out = Vec::new();
        loop {
            self.skip_newlines_and_semis();
            match &self.toks[self.pos].tok {
                Tok::Eof => {
                    self.pop_ctx();
                    return self.err("unexpected end of input (missing `end`?)");
                }
                Tok::Ident(s) if terms.contains(&s.as_str()) => break,
                _ => {}
            }
            let line = self.toks[self.pos].line;
            out.push(Expr::Line(line));
            let s = if docs { self.parse_docstring_stmt()? } else { self.parse_stmt()? };
            out.push(s);
            match &self.toks[self.pos].tok {
                Tok::Newline | Tok::Semi | Tok::Eof => {}
                Tok::Ident(s) if terms.contains(&s.as_str()) => {}
                t => {
                    let found = describe(t);
                    self.pop_ctx();
                    return self.err(format!("extra token {found} after end of expression"));
                }
            }
        }
        self.pop_ctx();
        Ok(Expr::node("block", out))
    }

    // ---------------------------------------------------------------- expressions

    /// Assignment level, commas allowed (statement context).
    pub fn parse_eq(&mut self) -> PResult<Expr> {
        self.parse_assignment(true)
    }
    /// Assignment level, commas not allowed (arguments, elements).
    fn parse_eq_star(&mut self) -> PResult<Expr> {
        self.parse_assignment(false)
    }

    fn parse_assignment(&mut self, comma: bool) -> PResult<Expr> {
        let lhs = if comma { self.parse_comma()? } else { self.parse_pair()? };
        let Some(op) = self.op_of(Prec::Assignment).map(str::to_string) else { return Ok(lhs) };
        if self.cx().no_eq && op == "=" {
            return Ok(lhs);
        }
        if self.cx().space && op == "~" {
            // `[a ~b]`: unary ~ in space-sensitive context
            let t = self.hold_peek();
            let n = self.hold_peek2();
            if t.ws && !n.ws {
                return Ok(lhs);
            }
        }
        self.next();
        self.skip_newlines();
        let rhs_line = self.line();
        let rhs = self.parse_assignment(comma)?;
        Ok(match op.as_str() {
            "=" => {
                if is_short_function_lhs(&lhs) {
                    let rhs = if rhs.is_head("block") { rhs } else { wrap_block(rhs, rhs_line) };
                    Expr::node("=", vec![lhs, rhs])
                } else {
                    Expr::node("=", vec![lhs, rhs])
                }
            }
            "~" => Expr::call("~", vec![lhs, rhs]),
            _ => Expr::Node(op, vec![lhs, rhs]),
        })
    }

    fn parse_comma(&mut self) -> PResult<Expr> {
        let first = self.parse_pair()?;
        if !matches!(self.peek().tok, Tok::Comma) {
            return Ok(first);
        }
        let mut items = vec![first];
        while matches!(self.peek().tok, Tok::Comma) {
            self.next();
            if self.at_stmt_end() || self.is_assignment_op() {
                break;
            }
            items.push(self.parse_pair()?);
        }
        Ok(Expr::node("tuple", items))
    }

    fn is_assignment_op(&mut self) -> bool {
        self.op_of(Prec::Assignment).is_some()
    }

    fn parse_pair(&mut self) -> PResult<Expr> {
        let lhs = self.parse_cond()?;
        let op = if self.is_op("=>") { "=>" } else { ".=>" };
        if self.is_op(op) {
            self.next();
            self.skip_newlines();
            let rhs = self.parse_pair()?;
            return Ok(Expr::call(op, vec![lhs, rhs]));
        }
        Ok(lhs)
    }

    fn parse_cond(&mut self) -> PResult<Expr> {
        let c = self.parse_arrow()?;
        if !self.is_op("?") {
            return Ok(c);
        }
        self.next();
        self.skip_newlines();
        self.push_ctx(|c| c.ternary = true);
        let a = self.parse_eq_star();
        self.pop_ctx();
        let a = a?;
        self.skip_newlines();
        if !self.is_op(":") {
            return self.err("expected `:` in ternary `a ? b : c`");
        }
        self.next();
        self.skip_newlines();
        let b = self.parse_eq_star()?;
        Ok(Expr::node("if", vec![c, a, b]))
    }

    fn parse_arrow(&mut self) -> PResult<Expr> {
        let lhs = self.parse_or()?;
        let t = self.peek();
        let op = match &t.tok {
            Tok::Op(o) if t.prec == Some(Prec::Arrow) || o == "->" => o.clone(),
            _ => return Ok(lhs),
        };
        if op == "->" {
            return self.parse_lambda(lhs);
        }
        self.next();
        self.skip_newlines();
        let rhs = self.parse_arrow()?;
        Ok(Expr::Node("call".into(), vec![Expr::Sym(op), lhs, rhs]))
    }

    fn parse_or(&mut self) -> PResult<Expr> {
        let lhs = self.parse_and()?;
        if self.is_op("||") || self.is_op(".||") {
            let op = self.next();
            self.skip_newlines();
            let rhs = self.parse_or()?;
            return Ok(lazy_node(op, lhs, rhs));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> PResult<Expr> {
        let lhs = self.parse_comparison()?;
        if self.is_op("&&") || self.is_op(".&&") {
            let op = self.next();
            self.skip_newlines();
            let rhs = self.parse_and()?;
            return Ok(lazy_node(op, lhs, rhs));
        }
        Ok(lhs)
    }

    fn comparison_op(&mut self) -> Option<String> {
        let cx = self.cx();
        let t = self.peek();
        match &t.tok {
            Tok::Op(o) if t.prec == Some(Prec::Comparison) => Some(o.clone()),
            Tok::Ident(w) if (w == "in" || w == "isa") && !cx.no_eq => Some(w.clone()),
            _ => None,
        }
    }

    fn parse_comparison(&mut self) -> PResult<Expr> {
        let first = self.parse_pipe_lt()?;
        let Some(op) = self.comparison_op() else { return Ok(first) };
        if self.cx().no_eq && (op == "∈" || op == "in") {
            return Ok(first);
        }
        if self.space_breaks() {
            return Ok(first);
        }
        self.next();
        self.skip_newlines();
        let second = self.parse_pipe_lt()?;
        let mut ops = vec![op];
        let mut operands = vec![first, second];
        while let Some(op) = self.comparison_op() {
            if self.space_breaks() {
                break;
            }
            self.next();
            self.skip_newlines();
            ops.push(op);
            operands.push(self.parse_pipe_lt()?);
        }
        if ops.len() == 1 {
            let op = ops.pop().unwrap();
            let b = operands.pop().unwrap();
            let a = operands.pop().unwrap();
            if op == "<:" || op == ">:" {
                return Ok(Expr::Node(op, vec![a, b]));
            }
            return Ok(Expr::Node("call".into(), vec![Expr::Sym(op), a, b]));
        }
        let mut args = Vec::new();
        let mut operands = operands.into_iter();
        args.push(operands.next().unwrap());
        for (op, x) in ops.into_iter().zip(operands) {
            args.push(Expr::Sym(op));
            args.push(x);
        }
        Ok(Expr::node("comparison", args))
    }

    fn parse_pipe_lt(&mut self) -> PResult<Expr> {
        let lhs = self.parse_pipe_gt()?;
        if self.is_op("<|") || self.is_op(".<|") {
            let op = op_string(self.next());
            self.skip_newlines();
            let rhs = self.parse_pipe_lt()?;
            return Ok(Expr::Node("call".into(), vec![Expr::Sym(op), lhs, rhs]));
        }
        Ok(lhs)
    }

    fn parse_pipe_gt(&mut self) -> PResult<Expr> {
        let mut lhs = self.parse_range()?;
        while self.is_op("|>") || self.is_op(".|>") {
            let op = op_string(self.next());
            self.skip_newlines();
            let rhs = self.parse_range()?;
            lhs = Expr::Node("call".into(), vec![Expr::Sym(op), lhs, rhs]);
        }
        Ok(lhs)
    }

    fn parse_range(&mut self) -> PResult<Expr> {
        let first = self.parse_plus()?;
        let mut parts = vec![first];
        while self.is_op(":") || self.is_op("..") {
            let t = self.hold_peek();
            if self.cx().ternary && t.ws {
                break;
            }
            if self.cx().space && t.ws && !self.peek2().ws && !matches!(self.peek2().tok, Tok::Newline) {
                break;
            }
            let n2 = self.peek2().tok.clone();
            // `a[1, :]`-style trailing colon is an atom, handled elsewhere
            if matches!(n2, Tok::Comma | Tok::RBracket | Tok::RParen) {
                break;
            }
            let is_dots = matches!(&t.tok, Tok::Op(o) if o == "..");
            self.next();
            self.skip_newlines();
            parts.push(self.parse_plus()?);
            if is_dots {
                let b = parts.pop().unwrap();
                let a = parts.pop().unwrap();
                parts.push(Expr::call("..", vec![a, b]));
                continue;
            }
            if parts.len() == 3 {
                break;
            }
        }
        let mut e = if parts.len() == 1 { parts.pop().unwrap() } else { Expr::call(":", parts) };
        if self.is_op("...") {
            self.next();
            e = Expr::node("...", vec![e]);
        }
        Ok(e)
    }

    /// In a space-sensitive context (`[a -b]`), a `+`/`-` with space before and none after
    /// starts a new element instead of being a binary operator.
    fn space_breaks(&mut self) -> bool {
        if !self.cx().space {
            return false;
        }
        let t = self.hold_peek();
        if !t.ws {
            return false;
        }
        let is_unaryish = matches!(&t.tok, Tok::Op(o) if matches!(o.as_str(), "+" | "-" | "~" | "&" | "!" | ".+" | ".-" | "√" | "$"));
        // (an operator ending the line is binary: `@test a ≈ b +` continues on the next line)
        is_unaryish && !self.peek2().ws && !matches!(self.peek2().tok, Tok::Newline)
    }

    /// Generic left-associative binary level. `chain` operators (e.g. `+`, `*`) become n-ary
    /// calls when repeated: `a + b + c` → `(call + a b c)`.
    fn parse_binary_level(&mut self, prec: Prec, chain: &[&str], next: fn(&mut Self) -> PResult<Expr>) -> PResult<Expr> {
        let mut lhs = next(self)?;
        // operator that built `lhs` in this loop (so parenthesised operands are never merged)
        let mut last_op: Option<String> = None;
        loop {
            let Some(op) = self.op_of(prec).map(str::to_string) else { break };
            if self.space_breaks() {
                break;
            }
            self.next();
            self.skip_newlines();
            let rhs = next(self)?;
            if chain.contains(&op.as_str()) && last_op.as_deref() == Some(op.as_str()) {
                if let Expr::Node(_, args) = &mut lhs {
                    args.push(rhs);
                    continue;
                }
            }
            lhs = Expr::Node("call".into(), vec![Expr::Sym(op.clone()), lhs, rhs]);
            last_op = Some(op);
        }
        Ok(lhs)
    }

    fn parse_plus(&mut self) -> PResult<Expr> {
        self.parse_binary_level(Prec::Plus, &["+", "++"], Self::parse_shift)
    }
    fn parse_shift(&mut self) -> PResult<Expr> {
        self.parse_binary_level(Prec::Bitshift, &[], Self::parse_times)
    }
    fn parse_times(&mut self) -> PResult<Expr> {
        self.parse_binary_level(Prec::Times, &["*"], Self::parse_rational)
    }
    fn parse_rational(&mut self) -> PResult<Expr> {
        self.parse_binary_level(Prec::Rational, &[], Self::parse_where)
    }

    fn parse_where(&mut self) -> PResult<Expr> {
        let mut e = self.parse_juxtapose()?;
        while self.is_ident("where") {
            self.next();
            self.skip_newlines();
            let mut args = vec![e];
            if matches!(self.peek().tok, Tok::LBrace) {
                self.next();
                self.push_ctx(|c| {
                    c.nl = false;
                    c.space = false;
                    c.in_bracket = false;
                });
                while !matches!(self.peek().tok, Tok::RBrace) {
                    args.push(self.parse_comparison()?);
                    if matches!(self.peek().tok, Tok::Comma) {
                        self.next();
                    }
                }
                self.pop_ctx();
                self.next();
            } else {
                args.push(self.parse_comparison_no_where()?);
            }
            e = Expr::node("where", args);
        }
        Ok(e)
    }

    fn parse_comparison_no_where(&mut self) -> PResult<Expr> {
        // `where T <: Real`
        let a = self.parse_juxtapose()?;
        if self.is_op("<:") || self.is_op(">:") {
            let op = op_string(self.next());
            let b = self.parse_juxtapose()?;
            return Ok(Expr::Node(op, vec![a, b]));
        }
        Ok(a)
    }

    fn parse_juxtapose(&mut self) -> PResult<Expr> {
        let e = self.parse_unary()?;
        let mut terms = vec![e];
        if matches!(terms[0], Expr::Int(_) | Expr::Float(_)) {
            let t = self.hold_peek();
            let juxt = !t.ws
                && match &t.tok {
                    Tok::Ident(s) => !is_reserved(s) && !is_word_op(s),
                    Tok::LParen => true,
                    _ => false,
                };
            if juxt {
                terms.push(self.parse_unary()?);
            }
        }
        // An identifier right after `)`, `]` or a postfix `'` multiplies: `(a - b)x` is
        // `(a - b) * x`, `f(x)y` is `f(x) * y`, `X'X` is `X' * X`, `2(a)x` is `2 * a * x`
        while self.pos > 0 && matches!(self.toks[self.pos - 1].tok, Tok::Prime | Tok::RParen | Tok::RBracket) {
            let t = self.hold_peek();
            let juxt = !t.ws && matches!(&t.tok, Tok::Ident(s) if !is_reserved(s) && !is_word_op(s));
            if !juxt {
                break;
            }
            terms.push(self.parse_unary()?);
        }
        Ok(if terms.len() == 1 { terms.pop().unwrap() } else { Expr::call("*", terms) })
    }

    fn parse_unary(&mut self) -> PResult<Expr> {
        let t = self.hold_peek();
        let Tok::Op(op) = &t.tok else { return self.parse_factor() };
        let unary_ok = matches!(
            op.as_str(),
            "-" | "+" | "!" | "~" | "¬" | "√" | "∛" | "∜" | ".-" | ".+" | ".!" | ".~" | "<:" | ">:" | "&" | "±" | "∓"
        );
        if !unary_ok {
            return self.parse_factor();
        }
        let n = self.hold_peek2();
        // `+(a, b)`: operator used as a function name; but with one parenthesized operand it is
        // the unary operator, binding looser than `^`, postfix and `::` as usual: `-(x)^2` is
        // `-(x ^ 2)`, `-(x)[1]` is `-(x[1])` (Julia), while `-(a, b)^2` and `-(x...)^2` are calls
        if matches!(n.tok, Tok::LParen) && !n.ws {
            let unary_paren = matches!(op.as_str(), "-" | "+" | "!" | "~" | "¬" | "√" | "∛" | "∜" | ".-" | ".+" | ".!" | ".~" | "±" | "∓");
            if !unary_paren || !self.single_paren_operand(self.pos + 1) {
                return self.parse_factor();
            }
            self.next();
            let arg = self.parse_unary()?;
            let u = Expr::Node("call".into(), vec![Expr::Sym(op.clone()), arg]);
            // `-(x)y` is `-x * y` (juxtaposition, as after a call `f(x)y`)
            let t = self.hold_peek();
            if !t.ws && matches!(&t.tok, Tok::Ident(s) if !is_reserved(s) && !is_word_op(s)) {
                let rhs = self.parse_unary()?;
                return Ok(Expr::call("*", vec![u, rhs]));
            }
            return Ok(u);
        }
        // operator on its own as a value, e.g. `map(+, xs)` / `reduce(-, v)`
        if matches!(n.tok, Tok::Comma | Tok::RParen | Tok::RBracket | Tok::Semi | Tok::Newline | Tok::Eof) {
            self.next();
            return Ok(Expr::Sym(op.clone()));
        }
        // negative numeric literal: `-2`, `-2x`, but `-2^2` is `-(2^2)`
        if (op == "-" || op == "+") && !n.ws && (matches!(n.tok, Tok::Int(_) | Tok::Float(_)) || is_dec_big(&n.tok)) {
            let after = self.toks.get(self.pos + 2).map(|t| t.tok.clone());
            let power_follows = matches!(&after, Some(Tok::Op(o)) if op_prec(o) == Some(Prec::Power));
            let call_follows = matches!(&after, Some(Tok::LBracket | Tok::Prime)) && !self.toks[self.pos + 2].ws;
            if !power_follows && !call_follows {
                self.next();
                let num = self.next();
                let neg = op == "-";
                let lit = match num.tok.clone() {
                    Tok::Int(i) => Expr::Int(if neg { i.wrapping_neg() } else { i }),
                    Tok::Float(x) => Expr::Float(if neg { -x } else { x }),
                    Tok::BigLit(m, s) => big_lit(m, &s, neg),
                    _ => unreachable!(),
                };
                // `-5::T` annotates the literal -5 (`-x::T` is `-(x::T)`)
                return self.parse_annotations(lit);
            }
        }
        self.next();
        let arg = self.parse_unary()?;
        if op == "<:" || op == ">:" {
            return Ok(Expr::Node(op.clone(), vec![arg]));
        }
        if op == "&" {
            return Ok(Expr::Node(op.clone(), vec![arg]));
        }
        Ok(Expr::Node("call".into(), vec![Expr::Sym(op.clone()), arg]))
    }

    /// True when the parenthesis at token `at` holds exactly one operand: not empty, no comma
    /// at its own level, not a splat `x...`.
    fn single_paren_operand(&self, at: usize) -> bool {
        let mut depth = 0usize;
        let mut prev_dots = false;
        let mut empty = true;
        for t in &self.toks[at..] {
            match &t.tok {
                Tok::LParen | Tok::LBracket | Tok::LBrace => depth += 1,
                Tok::RParen | Tok::RBracket | Tok::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        return !empty && !prev_dots;
                    }
                }
                Tok::Comma if depth == 1 => return false,
                Tok::Eof => return false,
                _ => {}
            }
            if depth >= 1 && !matches!(t.tok, Tok::LParen) || depth > 1 {
                empty = false;
            }
            prev_dots = depth == 1 && matches!(&t.tok, Tok::Op(o) if o == "...");
        }
        false
    }

    fn parse_factor(&mut self) -> PResult<Expr> {
        let base = self.parse_decl()?;
        let Some(op) = self.op_of(Prec::Power).map(str::to_string) else { return Ok(base) };
        if self.space_breaks() {
            return Ok(base);
        }
        self.next();
        self.skip_newlines();
        let rhs = self.parse_power_rhs()?;
        Ok(Expr::Node("call".into(), vec![Expr::Sym(op), base, rhs]))
    }

    fn parse_power_rhs(&mut self) -> PResult<Expr> {
        // right-assoc, unary allowed: `2^-1`, `a^b^c`
        let t = self.hold_peek();
        if let Tok::Op(o) = &t.tok {
            if o == "-" || o == "+" {
                let n = self.hold_peek2();
                if (matches!(n.tok, Tok::Int(_) | Tok::Float(_)) || is_dec_big(&n.tok)) && !n.ws {
                    self.next();
                    let num = self.next();
                    let lit = match num.tok.clone() {
                        Tok::Int(i) => Expr::Int(if o == "-" { -i } else { i }),
                        Tok::Float(x) => Expr::Float(if o == "-" { -x } else { x }),
                        Tok::BigLit(m, s) => big_lit(m, &s, o == "-"),
                        _ => unreachable!(),
                    };
                    return Ok(lit);
                }
                return self.parse_unary();
            }
        }
        self.parse_factor()
    }

    /// The type after `::`; in a quote it may be interpolated, `x::$T` → (:: x ($ T)).
    fn parse_type_after_colons(&mut self) -> PResult<Expr> {
        if self.is_op("$") {
            self.next();
            let a = self.parse_atom()?;
            // `d::$D{K, V}`
            return self.parse_postfix(Expr::node("$", vec![a]));
        }
        self.parse_call()
    }

    fn parse_decl(&mut self) -> PResult<Expr> {
        let e = self.parse_call()?;
        self.parse_annotations(e)
    }

    /// `e::T`, `e::T::U`; then `-> body`, which binds tighter on its left than any binary or
    /// unary operator: `x |> p -> f(p)` is `x |> (p -> f(p))`
    fn parse_annotations(&mut self, mut e: Expr) -> PResult<Expr> {
        while self.is_op("::") {
            self.next();
            let t = self.parse_type_after_colons()?;
            e = Expr::node("::", vec![e, t]);
        }
        if self.is_op("->") { self.parse_lambda(e) } else { Ok(e) }
    }

    /// `-> body` after the parameters of an anonymous function.
    fn parse_lambda(&mut self, params: Expr) -> PResult<Expr> {
        self.next();
        self.skip_newlines();
        let line = self.line();
        let body = self.parse_eq_star()?;
        let body = if body.is_head("block") { body } else { Expr::node("block", vec![Expr::Line(line), body]) };
        Ok(Expr::node("->", vec![params, body]))
    }

    // ---------------------------------------------------------------- postfix

    fn parse_call(&mut self) -> PResult<Expr> {
        let e = self.parse_atom()?;
        self.parse_postfix(e)
    }

    /// Calls, indexing, `{...}`, field access and string macros after `e`.
    fn parse_postfix(&mut self, mut e: Expr) -> PResult<Expr> {
        loop {
            let t = self.hold(self.pos);
            match &t.tok {
                // `2(x+1)` is juxtaposition, handled by parse_juxtapose
                Tok::LParen if !t.ws && matches!(e, Expr::Int(_) | Expr::Float(_)) => break,
                Tok::LParen if !t.ws => {
                    self.next();
                    let (args, params) = self.parse_call_args(Tok::RParen)?;
                    let mut v = vec![e];
                    if let Some(p) = params {
                        v.push(p);
                    }
                    v.extend(args);
                    e = Expr::node("call", v);
                    // do-block
                    if self.is_ident("do") {
                        e = self.parse_do(e)?;
                    }
                }
                Tok::LBracket if !t.ws => {
                    self.next();
                    // indexing shares the bracket grammar: a[i, j], T[a b], T[a; b], T[x for x in xs]
                    self.push_ctx(|c| {
                        c.nl = true;
                        c.space = true;
                        c.ternary = false;
                        c.index = true;
                        c.no_eq = false;
                    });
                    let inner = self.parse_bracket_inner();
                    self.pop_ctx();
                    let Expr::Node(h, args) = inner? else { unreachable!() };
                    let head = match h.as_str() {
                        "vect" => "ref",
                        "hcat" => "typed_hcat",
                        "vcat" => "typed_vcat",
                        "comprehension" => "typed_comprehension",
                        "ncat" => "typed_ncat",
                        other => return self.err(format!("unexpected `{other}` in indexing")),
                    };
                    let mut v = vec![e];
                    v.extend(args);
                    e = Expr::node(head, v);
                }
                Tok::LBrace if !t.ws => {
                    self.next();
                    let (args, _) = self.parse_call_args(Tok::RBrace)?;
                    let mut v = vec![e];
                    v.extend(args);
                    e = Expr::node("curly", v);
                }
                Tok::Prime => {
                    self.next();
                    e = Expr::node("'", vec![e]);
                }
                Tok::Op(o) if o == "." && !t.ws => {
                    let n = self.hold(self.pos + 1);
                    match &n.tok {
                        Tok::LParen => {
                            self.pos += 2;
                            let (args, params) = self.parse_call_args(Tok::RParen)?;
                            let mut v = Vec::new();
                            if let Some(p) = params {
                                v.push(p);
                            }
                            v.extend(args);
                            e = Expr::node(".", vec![e, Expr::node("tuple", v)]);
                        }
                        Tok::Ident(name) | Tok::VarIdent(name) => {
                            self.pos += 2;
                            e = Expr::node(".", vec![e, Expr::node("inert", vec![Expr::Sym(name.clone())])]);
                        }
                        Tok::Op(o2) if o2 == "$" => {
                            // `Base.$f` in a quote → (. Base (inert ($ f)))
                            self.pos += 2;
                            let a = self.parse_atom()?;
                            e = Expr::node(".", vec![e, Expr::node("inert", vec![Expr::node("$", vec![a])])]);
                        }
                        Tok::Op(o2) if o2 == ":" => {
                            // `Base.:+`, `Base.:(==)`
                            self.pos += 2;
                            let opt = self.next();
                            let name = match opt.tok.clone() {
                                Tok::Op(o) => o,
                                Tok::Ident(s) => s,
                                Tok::LParen => {
                                    let inner = self.next();
                                    let n = match inner.tok.clone() {
                                        Tok::Op(o) => o,
                                        Tok::Ident(s) => s,
                                        _ => return self.err("expected operator in `.:(op)`"),
                                    };
                                    self.expect(Tok::RParen, "`)`")?;
                                    n
                                }
                                _ => return self.err("expected operator after `.:`"),
                            };
                            e = Expr::node(".", vec![e, Expr::node("inert", vec![Expr::Sym(name)])]);
                        }
                        Tok::Macro(m) => {
                            self.pos += 2;
                            let m = m.clone();
                            let inner = self.parse_macrocall_rest(m)?;
                            // `A.@m args` → (macrocall (. A (inert @m)) args)
                            if let Expr::Node(h, mut a) = inner {
                                let name = a.remove(0);
                                a.insert(0, Expr::node(".", vec![e, Expr::node("inert", vec![name])]));
                                e = Expr::Node(h, a);
                            }
                        }
                        _ => break,
                    }
                }
                Tok::Str(_) if !t.ws => {
                    // string macro: r"..."
                    if let Expr::Sym(name) = &e {
                        let name = name.clone();
                        let s = self.next();
                        let lit = match s.tok.clone() {
                            Tok::Str(parts) => raw_concat(&parts),
                            _ => unreachable!(),
                        };
                        let mut m = vec![Expr::Sym(format!("@{name}_str")), Expr::Str(lit)];
                        // flags: r"..."i
                        if let Tok::Ident(flags) = &self.toks[self.pos].tok {
                            if !self.toks[self.pos].ws {
                                m.push(Expr::Str(flags.clone()));
                                self.pos += 1;
                            }
                        }
                        e = Expr::node("macrocall", m);
                    } else {
                        break;
                    }
                }
                _ => break,
            }
        }
        Ok(e)
    }

    fn parse_do(&mut self, call: Expr) -> PResult<Expr> {
        self.next(); // do
        let mut params = Vec::new();
        self.push_ctx(|c| c.nl = true);
        while !matches!(self.toks[self.pos].tok, Tok::Newline | Tok::Semi) {
            params.push(self.parse_pair()?);
            if matches!(self.toks[self.pos].tok, Tok::Comma) {
                self.pos += 1;
            } else {
                break;
            }
        }
        self.pop_ctx();
        let body = self.parse_block(&["end"])?;
        self.expect_end("`do` block")?;
        Ok(Expr::node("do", vec![call, Expr::node("->", vec![Expr::node("tuple", params), body])]))
    }

    /// Arguments of a call (after the opening paren). Returns (args, parameters-after-`;`).
    fn parse_call_args(&mut self, close: Tok) -> PResult<(Vec<Expr>, Option<Expr>)> {
        self.push_ctx(|c| {
            c.nl = false;
            c.space = false;
            c.in_bracket = false;
            c.ternary = false;
            c.no_eq = false;
        });
        let mut args = Vec::new();
        let mut params: Option<Vec<Expr>> = None;
        loop {
            if self.peek().tok == close {
                self.next();
                break;
            }
            if matches!(self.peek().tok, Tok::Semi) {
                self.next();
                params = Some(Vec::new());
                continue;
            }
            let mut a = self.parse_eq_star()?;
            if self.is_ident("for") {
                a = self.parse_generator(a)?;
            }
            let a = eq_to_kw(a);
            match &mut params {
                Some(p) => p.push(a),
                None => args.push(a),
            }
            match self.peek().tok.clone() {
                Tok::Comma => {
                    self.next();
                }
                Tok::Semi => {}
                ref t if *t == close => {}
                ref t => {
                    let found = describe(t);
                    self.pop_ctx();
                    return self.err(format!("expected `,` or closing bracket in argument list, found {found}"));
                }
            }
        }
        self.pop_ctx();
        Ok((args, params.map(|p| Expr::node("parameters", p))))
    }

    /// `elt for x in xs, y in ys if cond`; a further `for` nests: `(flatten (generator inner outer))`
    fn parse_generator(&mut self, elt: Expr) -> PResult<Expr> {
        self.next(); // for
        self.push_ctx(|c| {
            c.space = false;
            c.in_bracket = false;
            c.nl = false;
        });
        let r = self.parse_generator_rest(elt);
        self.pop_ctx();
        r
    }

    fn parse_generator_rest(&mut self, elt: Expr) -> PResult<Expr> {
        let mut specs = Vec::new();
        loop {
            specs.push(self.parse_iter_spec()?);
            if matches!(self.peek().tok, Tok::Comma) {
                self.next();
                continue;
            }
            break;
        }
        let specs = if self.is_ident("if") {
            self.next();
            let cond = self.parse_pair()?;
            let mut f = vec![cond];
            f.extend(specs);
            vec![Expr::node("filter", f)]
        } else {
            specs
        };
        if self.is_ident("for") {
            self.next();
            let inner = self.parse_generator_rest(elt)?;
            let mut g = vec![inner];
            g.extend(specs);
            return Ok(Expr::node("flatten", vec![Expr::node("generator", g)]));
        }
        let mut gen_args = vec![elt];
        gen_args.extend(specs);
        Ok(Expr::node("generator", gen_args))
    }

    /// `x in xs`, `x = xs`, `x ∈ xs` → `(= x xs)`
    fn parse_iter_spec(&mut self) -> PResult<Expr> {
        self.push_ctx(|c| c.no_eq = true);
        let var = self.parse_pair();
        self.pop_ctx();
        let var = var?;
        let ok = self.is_op("=") || self.is_op("∈") || self.is_ident("in");
        if !ok {
            return self.err("expected `in`, `=` or `∈` in iteration specification");
        }
        self.next();
        self.skip_newlines();
        let iter = self.parse_pair()?;
        Ok(Expr::node("=", vec![var, iter]))
    }

    // ---------------------------------------------------------------- atoms

    fn parse_atom(&mut self) -> PResult<Expr> {
        let t = self.hold_peek();
        match &t.tok {
            Tok::Int(i) => {
                self.next();
                Ok(Expr::Int(*i))
            }
            Tok::UInt(u, bits) => {
                self.next();
                Ok(Expr::UInt(*u, *bits))
            }
            Tok::BigLit(m, s) => {
                let e = big_lit(m, s, false);
                self.next();
                Ok(e)
            }
            Tok::Float(x) => {
                self.next();
                Ok(Expr::Float(*x))
            }
            Tok::Char(c) => {
                self.next();
                Ok(Expr::Char(*c))
            }
            Tok::Str(parts) => {
                self.next();
                self.string_expr(parts.clone())
            }
            Tok::Macro(m) => {
                self.next();
                self.parse_macrocall_rest(m.clone())
            }
            Tok::LParen => {
                self.next();
                self.parse_paren()
            }
            Tok::LBracket => {
                self.next();
                self.parse_bracket()
            }
            // interpolation: `$x`, `$(x)`, `$(xs...)`, as tight as a name (`$f(x)` calls `$f`)
            Tok::Op(o) if o == "$" && !matches!(self.toks[self.pos + 1].tok, Tok::RParen | Tok::Comma | Tok::Eof | Tok::Newline) => {
                self.next();
                let a = self.parse_atom()?;
                let a = match a {
                    Expr::Node(h, mut v) if h == "tuple" && v.len() == 1 && v[0].is_head("...") => v.pop().unwrap(),
                    a => a,
                };
                Ok(Expr::node("$", vec![a]))
            }
            Tok::Op(o) if o == ":" => {
                self.next();
                let n = self.hold(self.pos);
                if !n.ws {
                    match &n.tok {
                        Tok::Ident(s) => {
                            self.next();
                            return Ok(Expr::node("inert", vec![Expr::Sym(s.clone())]));
                        }
                        // `:(::)`, `:(+)`: a quoted operator (`::` cannot stand alone in parentheses)
                        Tok::LParen
                            if matches!(&self.toks[self.pos + 1].tok, Tok::Op(_))
                                && matches!(self.toks.get(self.pos + 2).map(|t| &t.tok), Some(Tok::RParen)) =>
                        {
                            let Tok::Op(op) = self.toks[self.pos + 1].tok.clone() else { unreachable!() };
                            self.pos += 3;
                            return Ok(Expr::node("inert", vec![Expr::Sym(op)]));
                        }
                        Tok::LParen => {
                            self.next();
                            let inner = self.parse_paren()?;
                            return Ok(Expr::node("quote", vec![inner]));
                        }
                        Tok::Op(op) => {
                            self.next();
                            return Ok(Expr::node("inert", vec![Expr::Sym(op.clone())]));
                        }
                        // `:1`, `:1.5`: a quoted number is the number (Julia's QuoteNode(1))
                        Tok::Int(i) => {
                            let i = *i;
                            self.next();
                            return Ok(Expr::node("inert", vec![Expr::Int(i)]));
                        }
                        Tok::Float(x) => {
                            let x = *x;
                            self.next();
                            return Ok(Expr::node("inert", vec![Expr::Float(x)]));
                        }
                        _ => {}
                    }
                }
                Ok(Expr::sym(":"))
            }
            Tok::Op(o) if o == "::" => {
                // unnamed typed parameter: f(::Int)
                self.next();
                let t = self.parse_type_after_colons()?;
                Ok(Expr::node("::", vec![t]))
            }
            Tok::Cmd(c) => {
                self.next();
                Ok(Expr::node("macrocall", vec![Expr::sym("Core.@cmd"), Expr::Str(c.clone())]))
            }
            Tok::Op(o) => {
                // operator as a value / function name: `+(a, b)`, `(+)`, `x = ∗`, `const ∗ₚ = 1`,
                // `export f, ∗`
                let n = self.hold(self.pos + 1);
                let ends = matches!(n.tok, Tok::RParen | Tok::Comma | Tok::RBracket | Tok::Semi | Tok::Newline | Tok::Eof)
                    || matches!(&n.tok, Tok::Op(e) if e == "=");
                if (matches!(n.tok, Tok::LParen) && !n.ws) || ends {
                    self.next();
                    return Ok(Expr::Sym(o.clone()));
                }
                let found = describe(&t.tok);
                self.err(format!("unexpected {found}"))
            }
            Tok::VarIdent(s) => {
                self.next();
                Ok(Expr::Sym(s.clone()))
            }
            Tok::Ident(s) => self.parse_ident_or_keyword(s.clone()),
            Tok::Eof => self.err("unexpected end of input"),
            other => {
                let found = describe(other);
                self.err(format!("unexpected {found}"))
            }
        }
    }

    fn string_expr(&mut self, parts: Vec<StrPart>) -> PResult<Expr> {
        if parts.len() == 1 {
            if let StrPart::Lit(s) = &parts[0] {
                return Ok(Expr::Str(s.clone()));
            }
        }
        let mut args = Vec::new();
        for p in parts {
            match p {
                StrPart::Lit(s) => {
                    if !s.is_empty() {
                        args.push(Expr::Str(s))
                    }
                }
                StrPart::Var(v) => args.push(Expr::Sym(v)),
                StrPart::Interp(src, line) => {
                    let toks = tokenize(&src, line).map_err(|e| ParseError { msg: e.msg, line: e.line, incomplete: false })?;
                    let mut p = Parser::new(toks);
                    p.push_ctx(|c| c.nl = false);
                    let e = p.parse_eq()?;
                    args.push(e);
                }
            }
        }
        Ok(Expr::node("string", args))
    }

    fn parse_macrocall_rest(&mut self, name: String) -> PResult<Expr> {
        let mut args = vec![Expr::Sym(name)];
        let t = self.hold(self.pos);
        if matches!(t.tok, Tok::LParen) && !t.ws {
            self.next();
            let (a, params) = self.parse_call_args(Tok::RParen)?;
            if let Some(p) = params {
                args.push(p);
            }
            // macro args keep `=` as assignment, not kw
            args.extend(a.into_iter().map(kw_to_eq));
            return Ok(Expr::node("macrocall", args));
        }
        self.push_ctx(|c| c.space = true);
        loop {
            if self.at_stmt_end() || (self.cx().in_bracket && self.is_ident("for")) {
                break;
            }
            // each argument is a full assignment with commas (JuliaSyntax's `parse_eq`):
            // `@m a, b` is `@m((a, b))`, `@inline f(x) = a, b` returns a tuple
            let a = self.parse_eq();
            match a {
                Ok(a) => args.push(a),
                Err(e) => {
                    self.pop_ctx();
                    return Err(e);
                }
            }
        }
        self.pop_ctx();
        Ok(Expr::node("macrocall", args))
    }

    /// After `(`: parenthesised expression, tuple, named tuple or block.
    fn parse_paren(&mut self) -> PResult<Expr> {
        self.push_ctx(|c| {
            c.nl = false;
            c.space = false;
            c.in_bracket = false;
            c.ternary = false;
            // `index` inherited: a[(end - 1)]
            c.no_eq = false;
        });
        let r = self.parse_paren_inner();
        self.pop_ctx();
        r
    }

    fn parse_paren_inner(&mut self) -> PResult<Expr> {
        if matches!(self.peek().tok, Tok::RParen) {
            self.next();
            return Ok(Expr::node("tuple", vec![]));
        }
        if matches!(self.peek().tok, Tok::Semi) {
            // `(; a = 1)` named tuple with parameters only
            self.next();
            let mut items = Vec::new();
            while !matches!(self.peek().tok, Tok::RParen) {
                items.push(eq_to_kw(self.parse_eq_star()?));
                if matches!(self.peek().tok, Tok::Comma) {
                    self.next();
                }
            }
            self.next();
            return Ok(Expr::node("tuple", vec![Expr::node("parameters", items)]));
        }
        let first = self.parse_eq_star()?;
        match self.peek().tok.clone() {
            Tok::RParen => {
                self.next();
                Ok(first)
            }
            Tok::Ident(ref s) if s == "for" => {
                let g = self.parse_generator(first)?;
                self.expect(Tok::RParen, "`)`")?;
                Ok(g)
            }
            Tok::Comma => {
                let mut items = vec![first];
                let mut params = None;
                while matches!(self.peek().tok, Tok::Comma) {
                    self.next();
                    if matches!(self.peek().tok, Tok::RParen | Tok::Semi) {
                        break;
                    }
                    items.push(self.parse_eq_star()?);
                }
                if matches!(self.peek().tok, Tok::Semi) {
                    self.next();
                    let mut p = Vec::new();
                    while !matches!(self.peek().tok, Tok::RParen) {
                        p.push(eq_to_kw(self.parse_eq_star()?));
                        if matches!(self.peek().tok, Tok::Comma) {
                            self.next();
                        }
                    }
                    params = Some(Expr::node("parameters", p));
                }
                self.expect(Tok::RParen, "`)`")?;
                let mut v = Vec::new();
                if let Some(p) = params {
                    v.push(p);
                }
                v.extend(items);
                Ok(Expr::node("tuple", v))
            }
            Tok::Semi => {
                // block: (a; b)
                let mut items = vec![first];
                while matches!(self.peek().tok, Tok::Semi) {
                    self.next();
                    if matches!(self.peek().tok, Tok::RParen) {
                        break;
                    }
                    items.push(self.parse_eq()?);
                }
                self.expect(Tok::RParen, "`)`")?;
                Ok(Expr::node("block", items))
            }
            ref t => {
                let found = describe(t);
                self.err(format!("expected `)`, found {found}"))
            }
        }
    }

    /// After `[`: vect / hcat / vcat / comprehension.
    fn parse_bracket(&mut self) -> PResult<Expr> {
        self.push_ctx(|c| {
            c.nl = true;
            c.space = true;
            c.in_bracket = true;
            c.ternary = false;
            // `index` inherited: a[[1, end]]
            c.no_eq = false;
        });
        let r = self.parse_bracket_inner();
        self.pop_ctx();
        r
    }

    fn parse_bracket_inner(&mut self) -> PResult<Expr> {
        self.skip_newlines();
        if matches!(self.peek().tok, Tok::RBracket) {
            self.next();
            return Ok(Expr::node("vect", vec![]));
        }
        let first = self.parse_eq_star()?;
        let save = self.pos;
        self.skip_newlines();
        if self.is_ident("for") {
            let g = self.parse_generator(first)?;
            self.skip_newlines();
            self.expect(Tok::RBracket, "`]`")?;
            return Ok(Expr::node("comprehension", vec![g]));
        }
        self.pos = save;
        // comma-separated vector
        if matches!(self.peek().tok, Tok::Comma) {
            let mut items = vec![first];
            self.push_ctx(|c| {
                c.nl = false;
                c.space = false;
                c.in_bracket = false;
            });
            while matches!(self.peek().tok, Tok::Comma) {
                self.next();
                if matches!(self.peek().tok, Tok::RBracket) {
                    break;
                }
                items.push(self.parse_eq_star()?);
            }
            self.pop_ctx();
            self.skip_newlines();
            self.expect(Tok::RBracket, "`]`")?;
            return Ok(Expr::node("vect", items));
        }
        // rows: whitespace separates columns, `;`/newline separates rows
        let mut rows: Vec<Vec<Expr>> = vec![vec![first]];
        let mut saw_row_sep = false;
        loop {
            let t = self.hold(self.pos);
            match t.tok.clone() {
                Tok::RBracket => {
                    self.next();
                    break;
                }
                Tok::Semi | Tok::Newline => {
                    let mut semi = matches!(t.tok, Tok::Semi);
                    self.pos += 1;
                    while matches!(self.toks[self.pos].tok, Tok::Newline | Tok::Semi) {
                        semi |= matches!(self.toks[self.pos].tok, Tok::Semi);
                        self.pos += 1;
                    }
                    if matches!(self.toks[self.pos].tok, Tok::RBracket) {
                        // `[1:3;]` is a vcat
                        saw_row_sep |= semi;
                        continue;
                    }
                    saw_row_sep = true;
                    rows.push(vec![self.parse_eq_star()?]);
                }
                Tok::Eof => return self.err("unexpected end of input in `[...]`"),
                _ => {
                    let e = self.parse_eq_star()?;
                    rows.last_mut().unwrap().push(e);
                }
            }
        }
        if !saw_row_sep {
            let row = rows.pop().unwrap();
            if row.len() == 1 {
                return Ok(Expr::node("vect", row));
            }
            return Ok(Expr::node("hcat", row));
        }
        let items = rows
            .into_iter()
            .map(|mut r| if r.len() == 1 { r.pop().unwrap() } else { Expr::node("row", r) })
            .collect();
        Ok(Expr::node("vcat", items))
    }

    fn parse_ident_or_keyword(&mut self, s: String) -> PResult<Expr> {
        let line = self.line();
        match s.as_str() {
            "true" => {
                self.next();
                Ok(Expr::Bool(true))
            }
            "false" => {
                self.next();
                Ok(Expr::Bool(false))
            }
            "end" | "begin" if self.cx().index && !(s == "begin" && self.block_follows()) => {
                self.next();
                Ok(Expr::Sym(s))
            }
            "begin" => {
                self.next();
                let b = self.parse_block_docs(&["end"], true)?;
                self.expect_end("`begin`")?;
                Ok(b)
            }
            "quote" => {
                self.next();
                let b = self.parse_block(&["end"])?;
                self.expect_end("`quote`")?;
                Ok(Expr::node("quote", vec![b]))
            }
            "if" => {
                self.next();
                self.parse_if()
            }
            "while" => {
                self.next();
                let cond = self.parse_cond_header()?;
                let body = self.parse_block(&["end"])?;
                self.expect_end("`while`")?;
                Ok(Expr::node("while", vec![cond, body]))
            }
            "for" => {
                self.next();
                self.push_ctx(|c| c.nl = true);
                let mut specs = Vec::new();
                loop {
                    specs.push(self.parse_iter_spec()?);
                    if matches!(self.toks[self.pos].tok, Tok::Comma) {
                        self.pos += 1;
                        self.skip_newlines();
                        continue;
                    }
                    break;
                }
                self.pop_ctx();
                let body = self.parse_block(&["end"])?;
                self.expect_end("`for`")?;
                let head = if specs.len() == 1 { specs.pop().unwrap() } else { Expr::node("block", specs) };
                Ok(Expr::node("for", vec![head, body]))
            }
            "function" => {
                self.next();
                self.parse_function(line)
            }
            "macro" => {
                self.next();
                self.push_ctx(|c| c.nl = true);
                let sig = self.parse_where();
                self.pop_ctx();
                let sig = sig?;
                let body = self.parse_block(&["end"])?;
                self.expect_end("`macro`")?;
                Ok(Expr::node("macro", vec![sig, body]))
            }
            "return" => {
                self.next();
                if self.at_stmt_end() {
                    return Ok(Expr::node("return", vec![Expr::Nothing]));
                }
                let e = self.parse_eq()?;
                Ok(Expr::node("return", vec![e]))
            }
            "break" | "continue" => {
                self.next();
                Ok(Expr::Node(s, vec![]))
            }
            "let" => {
                self.next();
                let mut binds = Vec::new();
                self.push_ctx(|c| c.nl = true);
                while !matches!(self.toks[self.pos].tok, Tok::Newline | Tok::Semi) {
                    binds.push(self.parse_eq_star()?);
                    if matches!(self.toks[self.pos].tok, Tok::Comma) {
                        self.pos += 1;
                        // `let a = 1,` goes on over line ends
                        self.skip_newlines();
                    } else {
                        break;
                    }
                }
                self.pop_ctx();
                let body = self.parse_block(&["end"])?;
                self.expect_end("`let`")?;
                let head = if binds.len() == 1 { binds.pop().unwrap() } else { Expr::node("block", binds) };
                Ok(Expr::node("let", vec![head, body]))
            }
            "struct" => {
                self.next();
                self.parse_struct(false)
            }
            "mutable" if matches!(&self.peek2().tok, Tok::Ident(n) if n == "struct") => {
                self.next();
                self.next();
                self.parse_struct(true)
            }
            "abstract" if matches!(&self.peek2().tok, Tok::Ident(n) if n == "type") => {
                self.next();
                self.next();
                self.push_ctx(|c| c.nl = true);
                let name = self.parse_comparison();
                self.pop_ctx();
                let name = name?;
                self.expect_end("`abstract type`")?;
                Ok(Expr::node("abstract", vec![name]))
            }
            // `primitive type T <: S 8 end`
            "primitive" if matches!(&self.peek2().tok, Tok::Ident(n) if n == "type") => {
                self.next();
                self.next();
                // (space-sensitive: `primitive type $(T) <: S $(n) end`)
                self.push_ctx(|c| {
                    c.nl = true;
                    c.space = true
                });
                let name = self.parse_comparison();
                let bits = if name.is_ok() { self.parse_comparison() } else { Ok(Expr::Nothing) };
                self.pop_ctx();
                let (name, bits) = (name?, bits?);
                self.expect_end("`primitive type`")?;
                Ok(Expr::node("primitive", vec![name, bits]))
            }
            "const" | "local" | "global" => {
                self.next();
                let e = self.parse_eq()?;
                Ok(Expr::Node(s, vec![e]))
            }
            "try" => {
                self.next();
                self.parse_try()
            }
            "module" | "baremodule" => {
                self.next();
                let name = match self.next().tok.clone() {
                    Tok::Ident(n) => n,
                    _ => return self.err("expected module name"),
                };
                let body = self.parse_block_docs(&["end"], true)?;
                self.expect_end("`module`")?;
                Ok(Expr::node("module", vec![Expr::Bool(s == "module"), Expr::Sym(name), body]))
            }
            "using" | "import" => {
                self.next();
                self.parse_using(s)
            }
            "export" | "public" if s == "export" || matches!(self.peek2().tok, Tok::Ident(_)) => {
                self.next();
                // `export` alone on its line, names on the lines below (common in packages)
                if s == "export" {
                    self.skip_newlines();
                }
                let mut names = Vec::new();
                loop {
                    match self.next().tok.clone() {
                        Tok::Ident(n) => names.push(Expr::Sym(n)),
                        Tok::Macro(m) => names.push(Expr::Sym(m)),
                        Tok::Op(o) => names.push(Expr::Sym(o)),
                        _ => return self.err("expected name in export list"),
                    }
                    if matches!(self.toks[self.pos].tok, Tok::Comma) {
                        self.pos += 1;
                        self.skip_newlines();
                    } else {
                        break;
                    }
                }
                Ok(Expr::Node(s, names))
            }
            "else" | "elseif" | "end" | "catch" | "finally" | "do" => self.err(format!("unexpected `{s}`")),
            _ => {
                self.next();
                Ok(Expr::Sym(s))
            }
        }
    }

    /// Inside an index, `begin` is a value unless it starts a block (rare); we assume a value.
    fn block_follows(&self) -> bool {
        false
    }

    /// A condition after `if`/`while`/`elseif`: ends at newline or `;`.
    fn parse_cond_header(&mut self) -> PResult<Expr> {
        self.push_ctx(|c| {
            c.nl = true;
            c.space = false;
            c.in_bracket = false;
            c.ternary = false;
        });
        let e = self.parse_eq();
        self.pop_ctx();
        e
    }

    fn parse_if(&mut self) -> PResult<Expr> {
        let cond = self.parse_cond_header()?;
        let then = self.parse_block(&["else", "elseif", "end"])?;
        let mut args = vec![cond, then];
        self.skip_newlines_and_semis();
        if self.is_ident("elseif") {
            let line = self.line();
            self.next();
            let inner = self.parse_if_tail(line)?;
            args.push(inner);
            return Ok(Expr::node("if", args));
        }
        if self.is_ident("else") {
            self.next();
            let e = self.parse_block(&["end"])?;
            args.push(e);
        }
        self.expect_end("`if`")?;
        Ok(Expr::node("if", args))
    }

    /// After `elseif`: `(elseif (block cond) then [else])`, consuming the final `end`.
    fn parse_if_tail(&mut self, line: u32) -> PResult<Expr> {
        let cond = self.parse_cond_header()?;
        let then = self.parse_block(&["else", "elseif", "end"])?;
        let mut args = vec![Expr::node("block", vec![Expr::Line(line), cond]), then];
        self.skip_newlines_and_semis();
        if self.is_ident("elseif") {
            let line = self.line();
            self.next();
            args.push(self.parse_if_tail(line)?);
            return Ok(Expr::node("elseif", args));
        }
        if self.is_ident("else") {
            self.next();
            args.push(self.parse_block(&["end"])?);
        }
        self.expect_end("`if`")?;
        Ok(Expr::node("elseif", args))
    }

    fn parse_function(&mut self, _line: u32) -> PResult<Expr> {
        // `function f end`
        if let Tok::Ident(name) = self.peek_tok() {
            if matches!(&self.toks[self.pos + 1].tok, Tok::Ident(e) if e == "end") {
                self.next();
                self.next();
                return Ok(Expr::node("function", vec![Expr::Sym(name)]));
            }
        }
        // `function (x) ... end`: an anonymous function of one argument; its signature is the
        // tuple `(x,)` (`(x)` alone would read as the name `x`; `(xs...)` stays as it is, as in Julia)
        let anon = matches!(self.peek_tok(), Tok::LParen);
        self.push_ctx(|c| {
            c.nl = true;
            c.space = false;
            c.in_bracket = false;
        });
        let sig = self.parse_where();
        self.pop_ctx();
        let mut sig = sig?;
        if anon && (matches!(sig, Expr::Sym(_)) || sig.is_head("::")) {
            sig = Expr::node("tuple", vec![sig]);
        }
        let body = self.parse_block(&["end"])?;
        self.expect_end("`function`")?;
        Ok(Expr::node("function", vec![sig, body]))
    }

    fn parse_struct(&mut self, mutable: bool) -> PResult<Expr> {
        self.push_ctx(|c| c.nl = true);
        let name = self.parse_comparison();
        self.pop_ctx();
        let name = name?;
        let body = self.parse_block(&["end"])?;
        self.expect_end("`struct`")?;
        Ok(Expr::node("struct", vec![Expr::Bool(mutable), name, body]))
    }

    fn parse_try(&mut self) -> PResult<Expr> {
        let body = self.parse_block(&["catch", "finally", "end"])?;
        let mut catch_var = Expr::Bool(false);
        let mut catch_body = Expr::Bool(false);
        let mut finally_body = None;
        self.skip_newlines_and_semis();
        if self.is_ident("catch") {
            self.next();
            if let Tok::Ident(v) = self.toks[self.pos].tok.clone() {
                if !is_reserved(&v) {
                    self.pos += 1;
                    catch_var = Expr::Sym(v);
                }
            }
            catch_body = self.parse_block(&["finally", "end"])?;
        }
        self.skip_newlines_and_semis();
        if self.is_ident("finally") {
            self.next();
            finally_body = Some(self.parse_block(&["end"])?);
        }
        self.expect_end("`try`")?;
        let mut args = vec![body, catch_var, catch_body];
        if let Some(f) = finally_body {
            args.push(f);
        }
        Ok(Expr::node("try", args))
    }

    fn parse_dotted_path(&mut self) -> PResult<Expr> {
        let mut parts = Vec::new();
        loop {
            match self.next().tok.clone() {
                Tok::Ident(n) => parts.push(Expr::Sym(n)),
                Tok::Macro(m) => parts.push(Expr::Sym(m)),
                Tok::Op(o) if o == "." || o == ".." || o == "..." => {
                    for _ in 0..o.len() {
                        parts.push(Expr::sym("."));
                    }
                    continue;
                }
                Tok::Op(o) => parts.push(Expr::Sym(o)),
                _ => return self.err("expected module path"),
            }
            if matches!(&self.toks[self.pos].tok, Tok::Op(o) if o == ".") && !self.toks[self.pos].ws {
                self.pos += 1;
                continue;
            }
            // `Base.+` lexes as `Base` `.+`
            if let Tok::Op(o) = &self.toks[self.pos].tok {
                if o.len() > 1 && o.starts_with('.') && !self.toks[self.pos].ws && o != ".." && o != "..." {
                    parts.push(Expr::Sym(o[1..].to_string()));
                    self.pos += 1;
                }
            }
            break;
        }
        let path = Expr::node(".", parts);
        if self.is_ident("as") {
            self.next();
            let name = match self.next().tok.clone() {
                Tok::Ident(n) => n,
                Tok::Macro(m) => m,
                _ => return self.err("expected name after `as`"),
            };
            return Ok(Expr::node("as", vec![path, Expr::Sym(name)]));
        }
        Ok(path)
    }

    fn parse_using(&mut self, kw: String) -> PResult<Expr> {
        let first = self.parse_dotted_path()?;
        if self.is_op(":") {
            self.next();
            self.skip_newlines();
            let mut names = vec![first];
            loop {
                names.push(self.parse_dotted_path()?);
                if matches!(self.toks[self.pos].tok, Tok::Comma) {
                    self.pos += 1;
                    self.skip_newlines();
                } else {
                    break;
                }
            }
            return Ok(Expr::Node(kw, vec![Expr::node(":", names)]));
        }
        let mut paths = vec![first];
        while matches!(self.toks[self.pos].tok, Tok::Comma) {
            self.pos += 1;
            self.skip_newlines();
            paths.push(self.parse_dotted_path()?);
        }
        Ok(Expr::Node(kw, paths))
    }
}

fn op_string(t: TokRef) -> String {
    match t.tok.clone() {
        Tok::Op(o) => o,
        _ => unreachable!(),
    }
}

fn lazy_node(op: TokRef, lhs: Expr, rhs: Expr) -> Expr {
    let o = op_string(op);
    Expr::Node(o, vec![lhs, rhs])
}

fn wrap_block(e: Expr, line: u32) -> Expr {
    Expr::node("block", vec![Expr::Line(line), e])
}

fn is_short_function_lhs(e: &Expr) -> bool {
    match e {
        Expr::Node(h, a) if h == "call" => !a.is_empty(),
        Expr::Node(h, a) if h == "where" || h == "::" => a.first().is_some_and(is_short_function_lhs),
        _ => false,
    }
}

fn eq_to_kw(e: Expr) -> Expr {
    match e {
        Expr::Node(h, a) if h == "=" => Expr::Node("kw".into(), a),
        e => e,
    }
}

fn kw_to_eq(e: Expr) -> Expr {
    match e {
        Expr::Node(h, a) if h == "kw" => Expr::Node("=".into(), a),
        e => e,
    }
}

fn raw_concat(parts: &[StrPart]) -> String {
    let mut s = String::new();
    for p in parts {
        match p {
            StrPart::Lit(l) => s.push_str(l),
            StrPart::Var(v) => {
                s.push('$');
                s.push_str(v)
            }
            StrPart::Interp(src, _) => {
                s.push_str("$(");
                s.push_str(src);
                s.push(')');
            }
        }
    }
    s
}

fn describe(t: &Tok) -> String {
    match t {
        Tok::Int(i) => format!("`{i}`"),
        Tok::UInt(u, _) => format!("`0x{u:x}`"),
        Tok::BigLit(_, s) => format!("`{s}`"),
        Tok::Float(x) => format!("`{x}`"),
        Tok::Str(_) => "string".into(),
        Tok::Char(c) => format!("`'{c}'`"),
        Tok::Ident(s) | Tok::VarIdent(s) => format!("`{s}`"),
        Tok::Op(o) => format!("`{o}`"),
        Tok::Prime => "`'`".into(),
        Tok::Macro(m) => format!("`{m}`"),
        Tok::Cmd(_) => "command literal".into(),
        Tok::LParen => "`(`".into(),
        Tok::RParen => "`)`".into(),
        Tok::LBracket => "`[`".into(),
        Tok::RBracket => "`]`".into(),
        Tok::LBrace => "`{`".into(),
        Tok::RBrace => "`}`".into(),
        Tok::Comma => "`,`".into(),
        Tok::Semi => "`;`".into(),
        Tok::Newline => "newline".into(),
        Tok::Eof => "end of input".into(),
    }
}

/// Parse a whole source file/cell into `(toplevel ...)`.
pub fn parse_toplevel(src: &str) -> Result<Expr, ParseError> {
    parse_toplevel_at(src, 1)
}

/// Parse source that starts at line `first_line` of its file (line numbers in the tree count from there).
pub fn parse_toplevel_at(src: &str, first_line: u32) -> Result<Expr, ParseError> {
    let toks = tokenize(src, first_line).map_err(|e| ParseError { msg: e.msg, line: e.line, incomplete: e.incomplete })?;
    let mut p = Parser::new(toks);
    p.parse_toplevel()
}

/// A decimal integer literal too large for `Int64` (which a `-` before it folds into).
fn is_dec_big(t: &Tok) -> bool {
    matches!(t, Tok::BigLit(_, s) if s.bytes().all(|c| c.is_ascii_digit()))
}

/// Julia's form of an integer literal too large for `Int64` / `UInt64`:
/// `(macrocall Core.@int128_str nothing "...")`. A negated decimal literal is folded in, and may
/// then fit a smaller type (`-9223372036854775808` is an `Int64`).
fn big_lit(m: &str, s: &str, neg: bool) -> Expr {
    let text = if neg { format!("-{s}") } else { s.to_string() };
    if neg {
        if let Ok(i) = text.parse::<i64>() {
            return Expr::Int(i);
        }
    }
    let m = if neg && text.parse::<i128>().is_ok() { "Core.@int128_str" } else { m };
    Expr::node("macrocall", vec![Expr::sym(m), Expr::Nothing, Expr::Str(text)])
}
