//! Typed SSA: the JIT's central IR, independent of Cranelift.
//!
//! A function is a list of basic blocks with block parameters (instead of phi nodes). Every
//! instruction defines exactly one value. Arrays are values: `x[i] = v` is `x2 = setindex(x1, i, v)`,
//! and the code generator updates in place only because `build.rs` proved that no other version of
//! the buffer is live afterwards. Types are not stored here: one `Func` is built per method and
//! shared by all its specialisations, each of which infers its own type per value (`infer.rs`).
use j_vm::lower::BinOp;
use j_vm::value::{Sym, Type, Value};
use std::fmt::Write;

/// SSA value.
pub type V = u32;
/// Basic block; block 0 is the entry, whose parameters are the function's parameters.
pub type B = u32;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Lit {
    Nothing,
    Bool(bool),
    Int(i64),
    Float(f64),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// `ArgumentError: step cannot be zero` if the operand (an Int step) is zero.
    StepNonzero,
}

pub enum Op {
    /// A variable read before any assignment on some path. Never used by an instruction (the
    /// builder rejects that), only passed along to block parameters on paths that do not use it.
    Undef,
    Const(Lit),
    Bin(BinOp, V, V),
    Neg(V),
    Not(V),
    /// Non-short-circuit boolean and/or.
    And(V, V),
    Or(V, V),
    /// Call of a constant function or type; `site` numbers the calls of a function so that each
    /// specialisation can record its own resolution.
    Call {
        f: Value,
        name: Sym,
        args: Vec<V>,
        site: u32,
    },
    /// Number of elements of an array.
    Len(V),
    /// `v[i]` for a vector being iterated (`1 <= i <= length(v)` is known; no bounds check).
    Elt(V, V),
    /// Bounds-checked `a[i]` / `a[i, j]`.
    Index(V, Vec<V>),
    /// `a[idx...] = v`; the result is the updated array.
    SetIndex(V, Vec<V>, V),
    /// `v::T`; the result is `v`.
    TypeAssert(V, Type),
    /// Raise an error if the check fails; the result is `nothing`.
    Check(Check, V),
}

impl Op {
    pub fn operands(&self) -> Vec<V> {
        match self {
            Op::Undef | Op::Const(_) => vec![],
            Op::Neg(a) | Op::Not(a) | Op::Len(a) | Op::TypeAssert(a, _) | Op::Check(_, a) => {
                vec![*a]
            }
            Op::Bin(_, a, b) | Op::And(a, b) | Op::Or(a, b) | Op::Elt(a, b) => vec![*a, *b],
            Op::Call { args, .. } => args.clone(),
            Op::Index(a, idx) => std::iter::once(*a).chain(idx.iter().copied()).collect(),
            Op::SetIndex(a, idx, v) => std::iter::once(*a).chain(idx.iter().copied()).chain(std::iter::once(*v)).collect(),
        }
    }

    pub fn map_operands(&mut self, f: &mut dyn FnMut(V) -> V) {
        match self {
            Op::Undef | Op::Const(_) => {}
            Op::Neg(a) | Op::Not(a) | Op::Len(a) | Op::TypeAssert(a, _) | Op::Check(_, a) => *a = f(*a),
            Op::Bin(_, a, b) | Op::And(a, b) | Op::Or(a, b) | Op::Elt(a, b) => {
                *a = f(*a);
                *b = f(*b);
            }
            Op::Call { args, .. } => args.iter_mut().for_each(|a| *a = f(*a)),
            Op::Index(a, idx) => {
                *a = f(*a);
                idx.iter_mut().for_each(|x| *x = f(*x));
            }
            Op::SetIndex(a, idx, v) => {
                *a = f(*a);
                idx.iter_mut().for_each(|x| *x = f(*x));
                *v = f(*v);
            }
        }
    }
}

pub struct Inst {
    pub dst: V,
    pub op: Op,
    /// Source line, for error messages and stack traces.
    pub line: u32,
}

#[derive(Clone, Debug)]
pub struct Edge {
    pub to: B,
    pub args: Vec<V>,
}

#[derive(Clone, Debug)]
pub enum Term {
    /// Control never reaches the end of the block (also: block still being built).
    Unreachable,
    Jump(Edge),
    /// Branch on a Bool.
    Br(V, Edge, Edge),
    Ret(V),
}

impl Term {
    pub fn edges(&self) -> Vec<&Edge> {
        match self {
            Term::Jump(e) => vec![e],
            Term::Br(_, a, b) => vec![a, b],
            _ => vec![],
        }
    }
    pub fn edges_mut(&mut self) -> Vec<&mut Edge> {
        match self {
            Term::Jump(e) => vec![e],
            Term::Br(_, a, b) => vec![a, b],
            _ => vec![],
        }
    }
    /// Values the terminator itself uses (not edge arguments).
    pub fn uses(&self) -> Option<V> {
        match self {
            Term::Br(c, ..) => Some(*c),
            Term::Ret(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Default)]
pub struct Block {
    pub params: Vec<V>,
    pub insts: Vec<Inst>,
    pub term: Option<Term>,
}

pub struct Func {
    pub name: Sym,
    pub blocks: Vec<Block>,
    pub nvals: u32,
    pub nparams: usize,
    /// Reachable blocks in reverse postorder (dominators first). Other blocks are dead.
    pub rpo: Vec<B>,
    /// The variable each value was assigned to, if any (for printing and messages).
    pub var: Vec<Option<Sym>>,
    pub ncalls: u32,
    /// Parameters whose buffer is updated in place (`x[i] = v`): the caller makes them unique.
    pub mutated: Vec<bool>,
    /// Does the function call other functions (needs a stack-overflow check)?
    pub calls_user: bool,
    /// `!` function: the caller takes back the final value of the first parameter.
    pub inout: bool,
}

impl Func {
    pub fn term(&self, b: B) -> &Term {
        self.blocks[b as usize].term.as_ref().unwrap_or(&Term::Unreachable)
    }

    /// Text listing; `ty` gives an optional type annotation per value.
    pub fn display(&self, ty: &dyn Fn(V) -> Option<String>) -> String {
        let name = |v: V| -> String {
            match &self.var[v as usize] {
                Some(s) => format!("%{v}<{s}>"),
                None => format!("%{v}"),
            }
        };
        let decl = |v: V| -> String {
            match ty(v) {
                Some(t) => format!("{}::{t}", name(v)),
                None => name(v),
            }
        };
        let list = |vs: &[V]| vs.iter().map(|v| name(*v)).collect::<Vec<_>>().join(", ");
        let edge = |e: &Edge| {
            if e.args.is_empty() { format!("b{}", e.to) } else { format!("b{}({})", e.to, list(&e.args)) }
        };
        let mut out = String::new();
        for &b in &self.rpo {
            let blk = &self.blocks[b as usize];
            let ps = blk.params.iter().map(|v| decl(*v)).collect::<Vec<_>>().join(", ");
            let _ = writeln!(out, "b{b}({ps}):");
            for inst in &blk.insts {
                let rhs = match &inst.op {
                    Op::Undef => "undef".to_string(),
                    Op::Const(l) => match l {
                        Lit::Nothing => "nothing".into(),
                        Lit::Bool(x) => x.to_string(),
                        Lit::Int(x) => x.to_string(),
                        Lit::Float(x) => j_syntax::fmt::fmt_float(*x),
                    },
                    Op::Bin(op, a, b) => format!("{} {} {}", name(*a), op.name(), name(*b)),
                    Op::Neg(a) => format!("-{}", name(*a)),
                    Op::Not(a) => format!("!{}", name(*a)),
                    Op::And(a, b) => format!("{} & {}", name(*a), name(*b)),
                    Op::Or(a, b) => format!("{} | {}", name(*a), name(*b)),
                    Op::Call { name: f, args, .. } => format!("call {f}({})", list(args)),
                    Op::Len(a) => format!("length({})", name(*a)),
                    Op::Elt(a, i) => format!("elt {}[{}]", name(*a), name(*i)),
                    Op::Index(a, idx) => format!("{}[{}]", name(*a), list(idx)),
                    Op::SetIndex(a, idx, v) => {
                        format!("setindex {}[{}] = {}", name(*a), list(idx), name(*v))
                    }
                    Op::TypeAssert(a, t) => format!("{}::{t:?}", name(*a)),
                    Op::Check(c, a) => format!("check {c:?}({})", name(*a)),
                };
                let _ = writeln!(out, "    {} = {rhs}", decl(inst.dst));
            }
            let t = match self.term(b) {
                Term::Unreachable => "unreachable".to_string(),
                Term::Jump(e) => format!("jump {}", edge(e)),
                Term::Br(c, a, e) => format!("br {}, {}, {}", name(*c), edge(a), edge(e)),
                Term::Ret(v) => format!("return {}", name(*v)),
            };
            let _ = writeln!(out, "    {t}");
        }
        out
    }
}
