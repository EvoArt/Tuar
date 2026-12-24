//! Typed SSA: the JIT's central IR, independent of Cranelift.
//!
//! A function is a list of basic blocks with block parameters (instead of phi nodes). Every
//! instruction defines exactly one value. Types are not stored here: one `Func` is built per method
//! (`build.rs`) and shared by all its specialisations, each of which infers its own type per value
//! (`infer.rs`) and then gets its own copy with reference counting made explicit (`rc.rs`).
//!
//! Arrays are values with value semantics: `x[i] = v` is `x2 = setindex(x1, i, v)`. Physically,
//! array values are reference-counted buffers. After `rc.rs`, every array value is either borrowed
//! (a parameter only read) or owned (holds one reference), `inc`/`dec` are explicit, and every
//! in-place update operates on a buffer known to be unique (statically, or by a `unique`
//! copy-on-write check just before it).
use tuar_vm::lower::{BinOp, Lambda};
use tuar_vm::value::{Sym, Type, Value};
use std::fmt::Write;
use std::rc::Rc;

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
    /// A function constant (generic function id), e.g. the `abs2` in `sum(abs2, x)`.
    Func(u32),
    /// Another constant (a string, ...), by index into `tuar_vm::tier`'s constant pool.
    Const(u32),
    /// An array (of a `const` global), by index into `tuar_vm::tier`'s array pool.
    Arr(u32),
}

/// No place to split a loop; beyond the bounds of any loop that is split.
pub const NO_CUT: i64 = -(1 << 62);

impl Lit {
    /// The same constant, bit for bit.
    pub fn same(self, o: Lit) -> bool {
        match (self, o) {
            (Lit::Float(a), Lit::Float(b)) => a.to_bits() == b.to_bits(),
            (a, b) => a == b,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// `ArgumentError: step cannot be zero` if the operand (an Int step) is zero.
    StepNonzero,
    /// `DimensionMismatch` if the operand (a Bool: do a broadcast's lengths agree?) is false.
    BroadcastLen,
    /// The bounds error of a fixed-size array or tuple of this kind if the operand (an Int) is no index of it.
    FixedIndex(tuar_vm::tier::Kind),
    /// What a comprehension runs over is not a matrix (whose shape the result would have): decided
    /// when types are inferred, nothing at run time.
    NotMatrix,
}

#[derive(Clone)]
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
    /// `c ? a : b` without branching (both evaluated).
    Select(V, V, V),
    /// The operand if it is an Int, else `NO_CUT`: what a loop variable is compared with, for a
    /// loop to be split there (`build::emit_split_loop`).
    Cut(V),
    /// Call of a constant function or type; `site` numbers the calls of a function so that each
    /// specialisation can record its own resolution. `inout`: `f!(x, ...)` with `x` = `args[0]`;
    /// the callee's final `x` is the value of the `Final` instruction that follows.
    Call {
        f: Value,
        name: Sym,
        args: Vec<V>,
        site: u32,
        inout: bool,
    },
    /// Call of a value (a parameter, a closure, ...): what it calls follows from its kind.
    /// `comptime::specialise` turns it into a `Call` once the kind is known. `inout`: called as
    /// `f!(...)`, with a `FinalAt` for every argument that is a variable (those the callee does
    /// not hand back become the argument itself once the callee is known).
    CallVal {
        f: V,
        args: Vec<V>,
        site: u32,
        inout: bool,
    },
    /// `f.(args...)` of a value `f` (becomes a `Bcast`, or a loop).
    BcastVal {
        f: V,
        args: Vec<V>,
        site: u32,
    },
    /// A closure with its captured values; takes a reference to arrays among them.
    MkClosure(Rc<Lambda>, Vec<V>),
    /// Code the JIT does not support: a specialisation that can reach it stays in T0.
    Bail(Rc<str>),
    /// The final value of the in-out argument of the call that defines the operand.
    Final(V),
    /// The final value of in-out argument `k` (not the first) of the call that defines the
    /// operand (the callee's `Func::inout_more` has `k`).
    FinalAt(V, u32),
    /// Number of elements of an array.
    Len(V),
    /// `a[i]` (linear) / `a[i, j]` where the indices are known to be in bounds: no check.
    Elt(V, Vec<V>),
    /// Bounds-checked `a[i]` / `a[i, j]`.
    Index(V, Vec<V>),
    /// `a[idx...] = v`; the result is the updated array.
    SetIndex(V, Vec<V>, V),
    /// `a[idx...] = v` with the indices known to be in bounds (filling a new vector, or a loop
    /// whose guard proved them); the result is the array.
    SetElt(V, Vec<V>, V),
    /// Are the arrays' indices in bounds over a whole loop? Per dimension `(lo, hi)`: the least
    /// and greatest index used (one pair: linear indexing). Bool; computed once before a loop to
    /// pick its unchecked copy.
    InBounds(V, Vec<(V, V)>),
    /// A new array of the given dimensions (1 or 2) filled with the value (`zeros`, `ones`, `fill`).
    Fill(V, Vec<V>),
    /// A new vector of the given length, to be filled with `SetElt`. Its element type is the type
    /// of `like` (a value computed later; a type witness only, not a use). T0 makes an empty
    /// comprehension a `Vector{Any}`, and so does this.
    NewVec {
        len: V,
        like: V,
        /// Empty: `Vector{Any}` (as T0's comprehensions) rather than of the element type.
        any: bool,
    },
    /// Vector literal `[a, b, ...]`.
    VecLit(Vec<V>),
    /// A new struct `def` from its field values (the constructor's arguments, converted to the
    /// declared field types).
    NewStruct(u32, Vec<V>),
    /// `x.field` of a struct.
    GetField(V, Sym),
    /// Element `i` of the tuple, named tuple or closure in `x.field`, `x` a struct held by
    /// reference: only that element is read (`split_fields`).
    FieldPart(V, Sym, u32),
    /// A tuple of the operands (`(a, b)`); takes a reference to arrays among them.
    MkTuple(Vec<V>),
    /// A named tuple with these names (`(; a = x, b = y)`), held as a tuple of the operands.
    MkNamed(Rc<[Sym]>, Vec<V>),
    /// A fixed-size array of kind `SArr(id)` with these elements (column-major), each converted
    /// to the element kind.
    MkFixed(u32, Vec<V>),
    /// Element `i` (0-based) of a tuple (`t[i + 1]`, destructuring); an array element comes with
    /// a reference of its own.
    Part(V, u32),
    /// `f.(args...)` / `a .op b` (not fused): computed by the runtime's broadcast.
    Bcast {
        f: Value,
        op: Option<BinOp>,
        args: Vec<V>,
    },
    /// `v::T`; the result is `v`.
    TypeAssert(V, Type),
    /// Raise an error if the check fails; the result is `nothing`.
    Check(Check, V),
    /// Reference counting, inserted by `rc.rs`. `Inc`/`Dec`: the result is `nothing`.
    Inc(V),
    Dec(V),
    /// Copy-on-write: the result is the operand if its buffer is unique, else a copy (and the
    /// operand's reference is released). Consumes the operand.
    Unique(V),
    /// Derivative code (`ad`): push a scalar (Float, Int or Bool) onto the tape of the running
    /// call; the result is `nothing`.
    Push(V),
    /// Pop the last scalar pushed (of this kind) off the tape.
    Pop(tuar_vm::tier::Kind),
}

impl Op {
    /// Values the operation reads (`NewVec`'s type witness is not one).
    pub fn operands(&self) -> Vec<V> {
        match self {
            Op::Undef | Op::Const(_) | Op::Pop(_) | Op::Bail(_) => vec![],
            Op::Neg(a)
            | Op::Not(a)
            | Op::Len(a)
            | Op::Cut(a)
            | Op::TypeAssert(a, _)
            | Op::Check(_, a)
            | Op::Final(a)
            | Op::FinalAt(a, _)
            | Op::Inc(a)
            | Op::Dec(a)
            | Op::Unique(a)
            | Op::GetField(a, _)
            | Op::FieldPart(a, ..)
            | Op::Push(a)
            | Op::Part(a, _) => vec![*a],
            Op::NewVec { len, .. } => vec![*len],
            Op::Bin(_, a, b) | Op::And(a, b) | Op::Or(a, b) => vec![*a, *b],
            Op::Call { args, .. } | Op::VecLit(args) | Op::Bcast { args, .. } | Op::NewStruct(_, args) | Op::MkTuple(args) | Op::MkNamed(_, args) | Op::MkFixed(_, args) | Op::MkClosure(_, args) => args.clone(),
            Op::CallVal { f, args, .. } | Op::BcastVal { f, args, .. } => std::iter::once(*f).chain(args.iter().copied()).collect(),
            Op::Index(a, idx) | Op::Elt(a, idx) | Op::Fill(a, idx) => std::iter::once(*a).chain(idx.iter().copied()).collect(),
            Op::SetIndex(a, idx, v) | Op::SetElt(a, idx, v) => std::iter::once(*a).chain(idx.iter().copied()).chain(std::iter::once(*v)).collect(),
            Op::Select(a, i, v) => vec![*a, *i, *v],
            Op::InBounds(a, rs) => std::iter::once(*a).chain(rs.iter().flat_map(|(l, h)| [*l, *h])).collect(),
        }
    }

    pub fn map_operands(&mut self, f: &mut dyn FnMut(V) -> V) {
        match self {
            Op::Undef | Op::Const(_) | Op::Pop(_) | Op::Bail(_) => {}
            Op::Neg(a)
            | Op::Not(a)
            | Op::Len(a)
            | Op::Cut(a)
            | Op::TypeAssert(a, _)
            | Op::Check(_, a)
            | Op::Final(a)
            | Op::FinalAt(a, _)
            | Op::Inc(a)
            | Op::Dec(a)
            | Op::Unique(a)
            | Op::GetField(a, _)
            | Op::FieldPart(a, ..)
            | Op::Push(a)
            | Op::Part(a, _) => *a = f(*a),
            Op::NewVec { len, .. } => *len = f(*len),
            Op::Bin(_, a, b) | Op::And(a, b) | Op::Or(a, b) => {
                *a = f(*a);
                *b = f(*b);
            }
            Op::Call { args, .. } | Op::VecLit(args) | Op::Bcast { args, .. } | Op::NewStruct(_, args) | Op::MkTuple(args) | Op::MkNamed(_, args) | Op::MkFixed(_, args) | Op::MkClosure(_, args) => {
                args.iter_mut().for_each(|a| *a = f(*a))
            }
            Op::CallVal { f: g, args, .. } | Op::BcastVal { f: g, args, .. } => {
                *g = f(*g);
                args.iter_mut().for_each(|a| *a = f(*a));
            }
            Op::Index(a, idx) | Op::Elt(a, idx) | Op::Fill(a, idx) => {
                *a = f(*a);
                idx.iter_mut().for_each(|x| *x = f(*x));
            }
            Op::SetIndex(a, idx, v) | Op::SetElt(a, idx, v) => {
                *a = f(*a);
                idx.iter_mut().for_each(|x| *x = f(*x));
                *v = f(*v);
            }
            Op::Select(a, i, v) => {
                *a = f(*a);
                *i = f(*i);
                *v = f(*v);
            }
            Op::InBounds(a, rs) => {
                *a = f(*a);
                for (l, h) in rs.iter_mut() {
                    *l = f(*l);
                    *h = f(*h);
                }
            }
        }
    }

    /// The array operand whose buffer the operation updates in place (the result is the
    /// updated array).
    pub fn updates(&self) -> Option<V> {
        match self {
            Op::SetIndex(a, ..) | Op::SetElt(a, ..) => Some(*a),
            _ => None,
        }
    }
}

/// What compiled code releases when an instruction raises an error (filled in by `rc.rs`).
#[derive(Clone, Default, Debug)]
pub struct Unwind {
    /// Owned values to release.
    pub dec: Vec<V>,
    /// The instruction is a call of an in-out function that is not this function's own in-out
    /// argument: release the final value the callee handed back.
    pub drop_callee_final: bool,
    /// In-out function: hand this value (the current value of the in-out argument) back to the
    /// caller, which writes it back as T0 does.
    pub set_final: Option<V>,
    /// `set_final` is borrowed: take a reference for the caller first.
    pub final_inc: bool,
}

#[derive(Clone)]
pub struct Inst {
    pub dst: V,
    pub op: Op,
    /// Source line, for error messages and stack traces (`inline::split_line`).
    pub line: u32,
    /// In-out functions: the value of the in-out argument (slot 0) at this instruction.
    pub x0: Option<V>,
    pub unwind: Unwind,
}

impl Inst {
    pub fn new(dst: V, op: Op, line: u32) -> Inst {
        Inst { dst, op, line, x0: None, unwind: Unwind::default() }
    }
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
    /// Return a value; in-out functions also hand back the final values of their in-out
    /// arguments (`Func::inout_mask`, in order).
    Ret(V, Vec<V>),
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
    pub fn uses(&self) -> Vec<V> {
        match self {
            Term::Br(c, ..) => vec![*c],
            Term::Ret(v, x) => std::iter::once(*v).chain(x.iter().copied()).collect(),
            _ => vec![],
        }
    }
    pub fn map_uses(&mut self, f: &mut dyn FnMut(V) -> V) {
        match self {
            Term::Br(c, ..) => *c = f(*c),
            Term::Ret(v, x) => {
                *v = f(*v);
                for x in x {
                    *x = f(*x);
                }
            }
            _ => {}
        }
    }
}

#[derive(Default, Clone)]
pub struct Block {
    pub params: Vec<V>,
    pub insts: Vec<Inst>,
    pub term: Option<Term>,
}

#[derive(Clone)]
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
    /// Parameters whose buffer is updated (in place, or by passing it to an in-out call): such an
    /// array parameter is owned (the caller passes a unique reference), others are borrowed.
    pub updated: Vec<bool>,
    /// Does the function call other functions (needs a stack-overflow check)?
    pub calls_user: bool,
    /// `!` function: the caller takes back the final value of the first parameter.
    pub inout: bool,
    /// Other in-out parameters (bit k: parameter k; `Interp::inout_mask`): the caller takes back
    /// their final values too.
    pub inout_more: u64,
    /// The calls inlined here (`inline.rs`): what the high bits of `Inst::line` refer to.
    pub inlined: Vec<crate::inline::Inlined>,
    /// Unrolled loop bodies (candidates for SIMD code).
    pub unrolled: Vec<Unrolled>,
    /// Non-constant globals the function reads, passed as its last parameters (only when built
    /// for derivative code, `build_with`).
    pub globals: Vec<u32>,
    /// Values that must have these (non-scalar) types: inference bails otherwise. No code.
    pub asserts: Vec<(V, Type)>,
}

/// A loop body that is one block holding several copies of the same code, one per iteration
/// (`build::emit_counted`). Copy `k` defines the values in `bounds[k]..bounds[k + 1]`; later
/// passes may add instructions outside these ranges (then the block is left as it is).
#[derive(Clone, Debug)]
pub struct Unrolled {
    pub block: B,
    pub bounds: Vec<V>,
}

impl Func {
    /// The in-out parameters (bit k: parameter k).
    pub fn inout_mask(&self) -> u64 {
        self.inout as u64 | self.inout_more
    }

    pub fn term(&self, b: B) -> &Term {
        self.blocks[b as usize].term.as_ref().unwrap_or(&Term::Unreachable)
    }

    pub fn new_val(&mut self, name: Option<Sym>) -> V {
        self.var.push(name);
        self.nvals += 1;
        self.nvals - 1
    }

    /// Recompute `rpo` (after adding blocks).
    pub fn compute_rpo(&mut self) {
        let blocks = &self.blocks;
        let mut seen = vec![false; blocks.len()];
        let mut post = Vec::new();
        // iterative DFS: (block, next edge index)
        let mut stack: Vec<(B, usize)> = vec![(0, 0)];
        seen[0] = true;
        while let Some(&mut (b, ref mut i)) = stack.last_mut() {
            let succs: Vec<B> = blocks[b as usize].term.as_ref().map(|t| t.edges().iter().map(|e| e.to).collect()).unwrap_or_default();
            if *i < succs.len() {
                let s = succs[*i];
                *i += 1;
                if !seen[s as usize] {
                    seen[s as usize] = true;
                    stack.push((s, 0));
                }
            } else {
                post.push(b);
                stack.pop();
            }
        }
        post.reverse();
        self.rpo = post;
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
                        Lit::Float(x) => tuar_syntax::fmt::fmt_float(*x),
                        Lit::Func(fid) => format!("function#{fid}"),
                        Lit::Const(id) => match tuar_vm::tier::const_value(*id) {
                            Value::Str(t) => format!("{:?}", &*t),
                            Value::Char(ch) => format!("{ch:?}"),
                            Value::Sym(t) => format!(":{t}"),
                            Value::Type(t) => format!("{:?}", &*t),
                            _ => format!("constant#{id}"),
                        },
                        Lit::Arr(id) => format!("array#{id}"),
                    },
                    Op::Bin(op, a, b) => format!("{} {} {}", name(*a), op.name(), name(*b)),
                    Op::Neg(a) => format!("-{}", name(*a)),
                    Op::Not(a) => format!("!{}", name(*a)),
                    Op::Cut(a) => format!("cut {}", name(*a)),
                    Op::And(a, b) => format!("{} & {}", name(*a), name(*b)),
                    Op::Or(a, b) => format!("{} | {}", name(*a), name(*b)),
                    Op::Select(c, a, b) => format!("{} ? {} : {}", name(*c), name(*a), name(*b)),
                    Op::Call { name: f, args, inout, .. } => format!("call{} {f}({})", if *inout { " inout" } else { "" }, list(args)),
                    Op::CallVal { f, args, inout, .. } => format!("call{} {}({})", if *inout { " inout" } else { "" }, name(*f), list(args)),
                    Op::BcastVal { f, args, .. } => format!("broadcast {}.({})", name(*f), list(args)),
                    Op::MkClosure(lam, xs) => format!("closure {}[{}]", lam.name, list(xs)),
                    Op::Bail(why) => format!("unsupported: {why}"),
                    Op::Final(c) => format!("final {}", name(*c)),
                    Op::FinalAt(c, k) => format!("final {} #{}", name(*c), k + 1),
                    Op::Len(a) => format!("length({})", name(*a)),
                    Op::Elt(a, idx) => format!("elt {}[{}]", name(*a), list(idx)),
                    Op::Index(a, idx) => format!("{}[{}]", name(*a), list(idx)),
                    Op::SetIndex(a, idx, v) => format!("setindex {}[{}] = {}", name(*a), list(idx), name(*v)),
                    Op::SetElt(a, idx, v) => format!("setelt {}[{}] = {}", name(*a), list(idx), name(*v)),
                    Op::InBounds(a, rs) => format!("inbounds {}[{}]", name(*a), rs.iter().map(|(l, h)| format!("{}:{}", name(*l), name(*h))).collect::<Vec<_>>().join(", ")),
                    Op::Fill(v, dims) => format!("fill({}, {})", name(*v), list(dims)),
                    Op::NewVec { len, like, .. } => format!("newvec({}) like {}", name(*len), name(*like)),
                    Op::VecLit(xs) => format!("[{}]", list(xs)),
                    Op::NewStruct(def, xs) => format!("new struct#{def}({})", list(xs)),
                    Op::GetField(a, fld) => format!("{}.{fld}", name(*a)),
                    Op::FieldPart(a, fld, i) => format!("{}.{fld}[{}]", name(*a), i + 1),
                    Op::MkTuple(xs) => format!("({}{})", list(xs), if xs.len() == 1 { "," } else { "" }),
                    Op::MkNamed(ns, xs) => format!("(; {})", ns.iter().zip(xs).map(|(n, x)| format!("{n} = {}", name(*x))).collect::<Vec<_>>().join(", ")),
                    Op::MkFixed(_, xs) => format!("fixed[{}]", list(xs)),
                    Op::Part(a, i) => format!("part {}[{}]", name(*a), i + 1),
                    Op::Bcast { op: Some(op), args, .. } => format!("broadcast {}({})", op.name(), list(args)),
                    Op::Bcast { args, .. } => format!("broadcast f.({})", list(args)),
                    Op::TypeAssert(a, t) => format!("{}::{t:?}", name(*a)),
                    Op::Check(c, a) => format!("check {c:?}({})", name(*a)),
                    Op::Inc(a) => format!("inc {}", name(*a)),
                    Op::Dec(a) => format!("dec {}", name(*a)),
                    Op::Unique(a) => format!("unique {}", name(*a)),
                    Op::Push(a) => format!("push {}", name(*a)),
                    Op::Pop(k) => format!("pop {}", k.name()),
                };
                let mut line = match &inst.op {
                    Op::Inc(_) | Op::Dec(_) | Op::Push(_) => format!("    {rhs}"),
                    _ => format!("    {} = {rhs}", decl(inst.dst)),
                };
                let u = &inst.unwind;
                let may_raise =
                    matches!(inst.op, Op::Call { .. } | Op::Bcast { .. } | Op::Index(..) | Op::SetIndex(..) | Op::Check(..) | Op::Bin(BinOp::Pow | BinOp::Rem | BinOp::IntDiv, ..));
                if may_raise && (!u.dec.is_empty() || u.drop_callee_final || u.set_final.is_some()) {
                    let mut parts = Vec::new();
                    if !u.dec.is_empty() {
                        parts.push(format!("dec {}", list(&u.dec)));
                    }
                    if u.drop_callee_final {
                        parts.push("drop callee final".into());
                    }
                    if let Some(x) = u.set_final {
                        parts.push(format!("final {}", name(x)));
                    }
                    let _ = write!(line, "    ; on error: {}", parts.join(", "));
                }
                let _ = writeln!(out, "{line}");
            }
            let t = match self.term(b) {
                Term::Unreachable => "unreachable".to_string(),
                Term::Jump(e) => format!("jump {}", edge(e)),
                Term::Br(c, a, e) => format!("br {}, {}, {}", name(*c), edge(a), edge(e)),
                Term::Ret(v, x) if x.is_empty() => format!("return {}", name(*v)),
                Term::Ret(v, x) => format!("return {} (final {})", name(*v), x.iter().map(|x| name(*x)).collect::<Vec<_>>().join(", ")),
            };
            let _ = writeln!(out, "    {t}");
        }
        out
    }
}

/// Reads of a tuple-like field of a struct held by reference that are only taken apart
/// (`data.counts[:a]`, `s.fs[1]`) become reads of the elements used, where the field was read.
pub fn split_fields(f: &Func, tys: &[crate::infer::Ty]) -> Option<Func> {
    use crate::infer::Ty;
    use tuar_vm::tier::Kind;
    let kind = |v: V| match tys.get(v as usize) {
        Some(Ty::K(k)) => Some(*k),
        _ => None,
    };
    // the reads, with the elements used (`None`: used in another way)
    let mut reads: std::collections::HashMap<V, Option<Vec<(u32, V)>>> = std::collections::HashMap::new();
    for &b in &f.rpo {
        for i in &f.blocks[b as usize].insts {
            if let Op::GetField(o, _) = &i.op {
                if matches!(kind(*o), Some(Kind::MRef(_) | Kind::Rec(_))) && matches!(kind(i.dst), Some(Kind::Tuple(_) | Kind::NTuple(_) | Kind::Closure(_))) {
                    reads.insert(i.dst, Some(Vec::new()));
                }
            }
        }
    }
    if reads.is_empty() {
        return None;
    }
    for &b in &f.rpo {
        let blk = &f.blocks[b as usize];
        for i in &blk.insts {
            if let Op::Part(t, j) = &i.op {
                if let Some(Some(ps)) = reads.get_mut(t) {
                    ps.push((*j, i.dst));
                }
            } else {
                for v in i.op.operands() {
                    if let Some(r) = reads.get_mut(&v) {
                        *r = None;
                    }
                }
            }
            if let Some(r) = i.x0.and_then(|v| reads.get_mut(&v)) {
                *r = None;
            }
        }
        if let Some(t) = &blk.term {
            let mut t = t.clone();
            t.map_uses(&mut |v| {
                if let Some(r) = reads.get_mut(&v) {
                    *r = None;
                }
                v
            });
            for e in t.edges() {
                for v in &e.args {
                    if let Some(r) = reads.get_mut(v) {
                        *r = None;
                    }
                }
            }
        }
    }
    reads.retain(|_, r| r.as_ref().is_some_and(|ps| !ps.is_empty()));
    if reads.is_empty() {
        return None;
    }
    let mut g = f.clone();
    let mut subst = std::collections::HashMap::new();
    for &b in &f.rpo {
        let insts = std::mem::take(&mut g.blocks[b as usize].insts);
        let mut out = Vec::with_capacity(insts.len());
        for i in insts {
            match &i.op {
                Op::GetField(o, fld) if reads.contains_key(&i.dst) => {
                    let mut got: Vec<(u32, V)> = Vec::new();
                    for (j, d) in reads[&i.dst].as_ref().expect("retained") {
                        match got.iter().find(|(k, _)| k == j) {
                            Some((_, first)) => {
                                subst.insert(*d, *first);
                            }
                            None => {
                                got.push((*j, *d));
                                let mut x = i.clone();
                                x.dst = *d;
                                x.op = Op::FieldPart(*o, fld.clone(), *j);
                                out.push(x);
                            }
                        }
                    }
                }
                Op::Part(t, _) if reads.contains_key(t) => {}
                _ => out.push(i),
            }
        }
        g.blocks[b as usize].insts = out;
    }
    crate::ad::apply_subst(&mut g, &subst);
    Some(g)
}
