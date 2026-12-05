/// A surface syntax tree node, shaped like Julia's `Expr`.
#[derive(Clone, Debug, PartialEq)]
pub enum Expr {
    Int(i64),
    /// An unsigned literal (`0x1f`): the value and its width in bits (8, 16, 32, 64)
    UInt(u64, u8),
    Float(f64),
    Str(String),
    Char(char),
    Bool(bool),
    Nothing,
    Sym(String),
    /// Source line marker (Julia's `LineNumberNode`); placed before statements in blocks.
    Line(u32),
    /// `(head args...)`
    Node(String, Vec<Expr>),
}

impl Expr {
    pub fn node(head: &str, args: Vec<Expr>) -> Expr {
        Expr::Node(head.to_string(), args)
    }
    pub fn sym(s: &str) -> Expr {
        Expr::Sym(s.to_string())
    }
    pub fn call(f: &str, args: Vec<Expr>) -> Expr {
        let mut v = Vec::with_capacity(args.len() + 1);
        v.push(Expr::sym(f));
        v.extend(args);
        Expr::node("call", v)
    }
    pub fn head(&self) -> Option<&str> {
        match self {
            Expr::Node(h, _) => Some(h.as_str()),
            _ => None,
        }
    }
    pub fn is_head(&self, h: &str) -> bool {
        self.head() == Some(h)
    }
    pub fn args(&self) -> &[Expr] {
        match self {
            Expr::Node(_, a) => a,
            _ => &[],
        }
    }
    pub fn as_sym(&self) -> Option<&str> {
        match self {
            Expr::Sym(s) => Some(s.as_str()),
            _ => None,
        }
    }
    /// Arguments with line markers removed.
    pub fn stmts(&self) -> impl Iterator<Item = &Expr> {
        self.args().iter().filter(|e| !matches!(e, Expr::Line(_)))
    }
}
