//! Precompiled standard library: native code built into the `tuar` binary.
//!
//! At build time (`tuar-cli/build.rs`), [`build_image`] runs the Tuar interpreter on a precompile
//! workload (`tuar-vm/src/stdlib/precompile.tuar`: calls of common standard-library functions with
//! Float64/Int64 arguments) with the JIT writing into an object file instead of memory. Every
//! specialisation the workload compiles goes into the image, with a manifest naming each one.
//!
//! At run time, the first compile request loads the image ([`load`]): the code is copied into
//! executable memory and relocated (calls to runtime helpers, to the image's own functions, and
//! runtime-call descriptors). A call of a precompiled specialisation then uses this code from its
//! first call, and JIT-compiled user code calls it instead of recompiling it.
//!
//! Everything in the image that depends on the running interpreter is by name: functions (and
//! methods, by signature), struct types and constants in runtime-call descriptors are resolved
//! when first used; error sites have ids with [`AOT_SITE_BIT`] set (`JitCtx::aot_sites`).
//! The code targets x86-64-v2 (SSE4.2), so a binary built on one machine runs on others.
use crate::rt::{RtDesc, RtFn};
use tuar_vm::interp::Interp;
use tuar_vm::lower::BinOp;
use tuar_vm::tier::Kind;
use tuar_vm::value::{Sym, Type, Value};
use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt::Write as _;
use std::rc::Rc;
use std::sync::OnceLock;

/// Site ids of precompiled code have this bit set.
pub const AOT_SITE_BIT: u32 = 1 << 31;

/// What compiling into the image records besides the code.
#[derive(Default)]
pub struct AotOut {
    pub descs: Vec<RtDesc>,
    pub sites: Vec<tuar_vm::interp::Frame>,
    /// One manifest line per compiled specialisation.
    pub specs: Vec<String>,
    pub next_fn: usize,
}

// ------------------------------------------------------------------------------ names and kinds

/// The global name a function is reachable by (constructors: their struct's name).
pub fn fid_name(it: &Interp, fid: u32) -> Option<String> {
    let name = &it.fns[fid as usize].name;
    match it.global_value(name) {
        Some(Value::Func(f)) if *f == fid => return Some(name.to_string()),
        Some(Value::Type(t)) => {
            if let Type::Struct(id) = **t {
                if it.types.structs[id as usize].ctor == fid {
                    return Some(name.to_string());
                }
            }
        }
        _ => {}
    }
    // e.g. the hidden `new` of a struct with inner constructors (`#new#Normal`)
    it.global_names.iter().zip(&it.globals).find(|(_, v)| matches!(v, Value::Func(f) if *f == fid)).map(|(n, _)| n.to_string())
}

fn fid_of(it: &Interp, name: &str) -> Option<u32> {
    match it.global_value(name)? {
        Value::Func(f) => Some(*f),
        Value::Type(t) => match **t {
            Type::Struct(id) => Some(it.types.structs[id as usize].ctor),
            _ => None,
        },
        _ => None,
    }
}

fn struct_of(it: &Interp, name: &str) -> Option<u32> {
    match it.global_value(name)? {
        Value::Type(t) => match **t {
            Type::Struct(id) => Some(id),
            _ => None,
        },
        _ => None,
    }
}

fn hex(s: &str) -> String {
    s.bytes().map(|b| format!("{b:02x}")).collect()
}

fn unhex(s: &str) -> Option<String> {
    let bytes: Option<Vec<u8>> = (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect();
    String::from_utf8(bytes?).ok()
}

pub fn kind_ser(it: &Interp, k: Kind) -> Option<String> {
    Some(match k {
        Kind::Nothing => "n".into(),
        Kind::Bool => "b".into(),
        Kind::Int => "i".into(),
        Kind::Float => "f".into(),
        Kind::VecF => "vf".into(),
        Kind::VecI => "vi".into(),
        Kind::VecB => "vb".into(),
        Kind::MatF => "mf".into(),
        Kind::Struct(def) => format!("s:{}", it.types.structs[def as usize].name),
        // `t[k;k;...]`: no `,` or `|`, which separate kinds and fields of the manifest
        Kind::Tuple(id) => format!("t[{}]", tuar_vm::tier::tuple_elts(id).iter().map(|k| kind_ser(it, *k)).collect::<Option<Vec<_>>>()?.join(";")),
        Kind::Func(fid) => format!("fn:{}", fid_name(it, fid)?),
        Kind::Closure(_) | Kind::SArr(_) | Kind::NTuple(_) | Kind::MatI | Kind::Arr3F | Kind::Arr3I | Kind::VecG | Kind::MatG | Kind::IdxG | Kind::Rec(_) | Kind::MRef(_) => return None,
        Kind::Const(id) => match tuar_vm::tier::const_value(id) {
            Value::Str(s) => format!("cs:{}", hex(&s)),
            Value::Char(c) => format!("cc:{}", hex(&c.to_string())),
            Value::Sym(s) => format!("cy:{}", hex(&s)),
            Value::Type(t) => match *t {
                Type::Int64 => "ct:Int64".into(),
                Type::Float64 => "ct:Float64".into(),
                Type::Bool => "ct:Bool".into(),
                _ => return None,
            },
            _ => return None,
        },
    })
}

pub fn kind_de(it: &Interp, s: &str) -> Option<Kind> {
    Some(match s {
        "n" => Kind::Nothing,
        "b" => Kind::Bool,
        "i" => Kind::Int,
        "f" => Kind::Float,
        "vf" => Kind::VecF,
        "vi" => Kind::VecI,
        "vb" => Kind::VecB,
        "mf" => Kind::MatF,
        _ if s.starts_with("t[") && s.ends_with(']') => {
            let inner = &s[2..s.len() - 1];
            // split at the `;`s outside nested tuples
            let mut elts = Vec::new();
            let (mut depth, mut start) = (0, 0);
            for (i, c) in inner.char_indices() {
                match c {
                    '[' => depth += 1,
                    ']' => depth -= 1,
                    ';' if depth == 0 => {
                        elts.push(kind_de(it, &inner[start..i])?);
                        start = i + 1;
                    }
                    _ => {}
                }
            }
            if !inner.is_empty() {
                elts.push(kind_de(it, &inner[start..])?);
            }
            tuar_vm::tier::tuple_kind(&elts)
        }
        _ => {
            let (tag, rest) = s.split_once(':')?;
            match tag {
                "s" => Kind::Struct(struct_of(it, rest)?),
                "fn" => Kind::Func(fid_of(it, rest)?),
                "cs" => Kind::Const(tuar_vm::tier::const_id(&Value::str(&unhex(rest)?))),
                "cc" => Kind::Const(tuar_vm::tier::const_id(&Value::Char(unhex(rest)?.chars().next()?))),
                "cy" => Kind::Const(tuar_vm::tier::const_id(&Value::Sym(Rc::from(unhex(rest)?.as_str())))),
                "ct" => {
                    let t = match rest {
                        "Int64" => Type::Int64,
                        "Float64" => Type::Float64,
                        "Bool" => Type::Bool,
                        _ => return None,
                    };
                    Kind::Const(tuar_vm::tier::const_id(&Value::Type(Rc::new(t))))
                }
                _ => return None,
            }
        }
    })
}

/// `name|signature|kinds`: identifies a specialisation independently of the interpreter's
/// numbering (methods by their declared signature, not their index).
pub fn spec_key(it: &Interp, fid: u32, m: u32, kinds: &[Kind]) -> Option<String> {
    let method = &it.fns.get(fid as usize)?.methods.get(m as usize)?;
    let sig: Vec<String> = method.sig.iter().map(|t| it.types.type_name(t)).collect();
    let ks: Option<Vec<String>> = kinds.iter().map(|k| kind_ser(it, *k)).collect();
    Some(format!("{}|{}{}|{}", fid_name(it, fid)?, sig.join(","), if method.vararg { "..." } else { "" }, ks?.join(",")))
}

fn desc_ser(it: &Interp, d: &RtDesc) -> Option<String> {
    let f = match &d.f {
        RtFn::Builtin(fid) => format!("B {}", fid_name(it, *fid)?),
        RtFn::Broadcast(Value::Func(fid), op) => format!("X {} {}", fid_name(it, *fid)?, op.map_or("-", |o| o.name())),
        RtFn::Broadcast(..) => return None,
    };
    let args: Option<Vec<String>> = d.args.iter().map(|k| kind_ser(it, *k)).collect();
    Some(format!("{f}\t{}\t{}\t{}", kind_ser(it, d.ret)?, d.inout as u8, args?.join(",")))
}

/// Resolve a precompiled runtime-call descriptor (on its first call).
pub fn resolve_desc(it: &Interp, d: &mut RtDesc, s: &str) -> Result<(), String> {
    let bad = || format!("cannot resolve runtime call `{s}`");
    let mut fields = s.split('\t');
    let f = fields.next().ok_or_else(bad)?;
    let ret = kind_de(it, fields.next().ok_or_else(bad)?).ok_or_else(bad)?;
    let inout = fields.next() == Some("1");
    let args: Option<Vec<Kind>> = match fields.next() {
        Some("") | None => Some(vec![]),
        Some(a) => a.split(',').map(|k| kind_de(it, k)).collect(),
    };
    let mut fp = f.split(' ');
    d.f = match (fp.next(), fp.next(), fp.next()) {
        (Some("B"), Some(name), None) => RtFn::Builtin(fid_of(it, name).ok_or_else(bad)?),
        (Some("X"), Some(name), Some(op)) => {
            let op = if op == "-" { None } else { Some(BinOp::from_name(op).ok_or_else(bad)?) };
            RtFn::Broadcast(Value::Func(fid_of(it, name).ok_or_else(bad)?), op)
        }
        _ => return Err(bad()),
    };
    d.args = args.ok_or_else(bad)?;
    d.ret = ret;
    d.inout = inout;
    Ok(())
}

/// One manifest line: `F key ret owned inout native entry`.
pub fn spec_line(it: &Interp, key: &str, ret: Kind, owned: &[bool], inout: u64, native: &str, entry: &str) -> Option<String> {
    let owned: String = owned.iter().map(|o| if *o { '1' } else { '0' }).collect();
    Some(format!("F\t{key}\t{}\t{owned}\t{inout}\t{native}\t{entry}", kind_ser(it, ret)?))
}

pub fn manifest(it: &Interp, out: &AotOut) -> Result<String, String> {
    let mut m = String::new();
    for (name, line, _) in &out.sites {
        let _ = writeln!(m, "S\t{}\t{line}", hex(name));
    }
    for d in &out.descs {
        let s = desc_ser(it, d).ok_or("a runtime call in precompiled code cannot be described by name")?;
        let _ = writeln!(m, "D\t{s}");
    }
    for s in &out.specs {
        let _ = writeln!(m, "{s}");
    }
    Ok(m)
}

// ------------------------------------------------------------------------------------- building

/// The target of precompiled code: this machine's architecture and calling convention, ELF
/// (loaded by `load`, never linked), and x86-64-v2 features only.
pub fn isa() -> Result<cranelift_codegen::isa::OwnedTargetIsa, String> {
    use cranelift_codegen::settings::{self, Configurable};
    let mut flags = settings::builder();
    flags.set("opt_level", "speed").unwrap();
    flags.set("use_colocated_libcalls", "false").unwrap();
    flags.set("is_pic", "false").unwrap();
    flags.set("enable_multi_ret_implicit_sret", "true").unwrap();
    let mut triple = target_lexicon::Triple::host();
    if triple.architecture != target_lexicon::Architecture::X86_64 {
        return Err(format!("precompiled code is only built for x86-64 (this is {})", triple.architecture));
    }
    triple.binary_format = target_lexicon::BinaryFormat::Elf;
    let mut b = cranelift_codegen::isa::lookup(triple).map_err(|e| e.to_string())?;
    for f in ["has_sse3", "has_ssse3", "has_sse41", "has_sse42", "has_popcnt"] {
        b.enable(f).map_err(|e| e.to_string())?;
    }
    b.finish(settings::Flags::new(flags)).map_err(|e| e.to_string())
}

/// Can this CPU run precompiled code?
fn cpu_ok() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("sse4.2") && is_x86_feature_detected!("popcnt") && is_x86_feature_detected!("ssse3")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Shares the build-time JIT between the interpreter (which drives it) and the caller (which
/// finishes the image).
struct Shared(Rc<RefCell<crate::Jit>>);

impl tuar_vm::tier::JitBackend for Shared {
    fn compile(&mut self, it: &mut Interp, fid: u32, m: u32, args: &[Value]) -> Result<Rc<tuar_vm::tier::NativeEntry>, String> {
        self.0.borrow_mut().compile(it, fid, m, args)
    }
    fn describe(&mut self, _: &mut Interp, _: u32, _: u32, _: &[Value], _: bool) -> String {
        String::new()
    }
}

/// Build the precompiled image: (ELF object, manifest). Runs the workload with every standard
/// library file loaded and every call compiled.
pub fn build_image(workload: &str) -> Result<(Vec<u8>, String), String> {
    let jit = Rc::new(RefCell::new(crate::Jit::new_aot()?));
    let mut it = Interp::new();
    for i in 0..tuar_vm::interp::STDLIB.len() {
        it.load_stdlib(i).map_err(|e| e.msg)?;
    }
    it.jit = Some(Box::new(Shared(jit.clone())));
    it.jit_mode = tuar_vm::tier::JitMode::Always;
    it.capture = true;
    it.run_source(workload).map_err(|e| format!("precompile workload, line {}: {}", e.line, e.msg))?;
    it.jit = None;
    let jit = Rc::try_unwrap(jit).map_err(|_| "JIT still in use")?.into_inner();
    jit.finish_aot(&it)
}

// -------------------------------------------------------------------------------------- loading

static IMAGE: OnceLock<(&'static [u8], &'static str)> = OnceLock::new();
/// Addresses of the image's functions (`jaot_f<n>`), for the JIT's symbol lookup.
static SYMS: OnceLock<HashMap<String, usize>> = OnceLock::new();

/// Register the image built into the binary (loaded on first use).
pub fn install_image(obj: &'static [u8], manifest: &'static str) {
    if !obj.is_empty() {
        let _ = IMAGE.set((obj, manifest));
    }
}

/// Address of a function of the loaded image (JIT-compiled code calling precompiled code).
pub fn symbol(name: &str) -> Option<*const u8> {
    SYMS.get()?.get(name).map(|a| *a as *const u8)
}

pub struct AotSpec {
    pub ret: String,
    pub owned: Vec<bool>,
    pub inout: u64,
    pub native: String,
    pub entry: usize,
}

pub struct Loaded {
    pub specs: HashMap<String, AotSpec>,
    pub sites: Vec<tuar_vm::interp::Frame>,
}

thread_local! {
    static LOADED: RefCell<Option<Option<Rc<Loaded>>>> = const { RefCell::new(None) };
}

/// The loaded image (loading it on first use), if there is one and it loads on this machine.
pub fn loaded() -> Option<Rc<Loaded>> {
    LOADED.with(|l| {
        let mut l = l.borrow_mut();
        if l.is_none() {
            let off = std::env::var("TUAR_AOT").is_ok_and(|v| v == "0");
            let r = match IMAGE.get() {
                Some((obj, man)) if cpu_ok() && !off => match load(obj, man) {
                    Ok(x) => Some(Rc::new(x)),
                    Err(e) => {
                        if std::env::var("TUAR_JIT_LOG").is_ok() {
                            eprintln!("[jit] precompiled standard library not used: {e}");
                        }
                        None
                    }
                },
                _ => None,
            };
            *l = Some(r);
        }
        l.clone().unwrap()
    })
}

/// Is there precompiled code for this call? (cheap enough for every new call signature)
pub fn has(it: &Interp, fid: u32, m: u32, args: &[Value]) -> bool {
    if IMAGE.get().is_none() || !it.fns[fid as usize].base || std::env::var_os("TUAR_AOT").is_some_and(|v| v == "0") {
        return false;
    }
    let Some(kinds) = args.iter().map(Kind::of).collect::<Option<Vec<_>>>() else { return false };
    let Some(img) = loaded() else { return false };
    spec_key(it, fid, m, &kinds).is_some_and(|k| img.specs.contains_key(&k))
}

fn load(obj: &[u8], manifest: &str) -> Result<Loaded, String> {
    use object::{Object, ObjectSection, ObjectSymbol, RelocationKind, RelocationTarget, SectionKind};
    let file = object::File::parse(obj).map_err(|e| e.to_string())?;
    // manifest
    let mut sites = Vec::new();
    let mut descs: Vec<usize> = Vec::new();
    let mut specs = HashMap::new();
    for line in manifest.lines() {
        let mut f = line.splitn(2, '\t');
        match (f.next(), f.next()) {
            (Some("S"), Some(rest)) => {
                let (name, l) = rest.split_once('\t').ok_or("bad site")?;
                sites.push((Rc::from(unhex(name).ok_or("bad site")?.as_str()), l.parse().map_err(|_| "bad site")?, Rc::from("")));
            }
            (Some("D"), Some(rest)) => {
                let mut d = RtDesc::new(RtFn::Builtin(u32::MAX), vec![], Kind::Nothing, false);
                d.pending = Some(rest.into());
                descs.push(Box::into_raw(Box::new(d)) as usize);
            }
            (Some("F"), Some(rest)) => {
                let p: Vec<&str> = rest.split('\t').collect();
                let [key, ret, owned, inout, native, entry] = p[..] else { return Err("bad spec line".into()) };
                specs.insert(key.to_string(), (ret.to_string(), owned.chars().map(|c| c == '1').collect::<Vec<_>>(), inout.parse::<u64>().map_err(|_| "bad spec line".to_string())?, native.to_string(), entry.to_string()));
            }
            _ => return Err(format!("bad manifest line `{line}`")),
        }
    }
    // lay out the allocated sections in one block
    let mut offsets: HashMap<object::SectionIndex, usize> = HashMap::new();
    let mut total = 0usize;
    for s in file.sections() {
        if matches!(s.kind(), SectionKind::Text | SectionKind::Data | SectionKind::ReadOnlyData | SectionKind::ReadOnlyString | SectionKind::UninitializedData) {
            let align = (s.align() as usize).max(16);
            total = total.div_ceil(align) * align;
            offsets.insert(s.index(), total);
            total += s.size() as usize;
        }
    }
    if total == 0 {
        return Err("empty image".into());
    }
    let mem = region::alloc(total, region::Protection::READ_WRITE).map_err(|e| e.to_string())?;
    let base = mem.as_ptr::<u8>() as usize;
    // the code lives as long as the process
    std::mem::forget(mem);
    for s in file.sections() {
        if let Some(off) = offsets.get(&s.index()) {
            if s.kind() != SectionKind::UninitializedData {
                let data = s.data().map_err(|e| e.to_string())?;
                // SAFETY: inside the block allocated above
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), (base + off) as *mut u8, data.len()) };
            }
        }
    }
    // symbols defined by the image
    let mut defined: HashMap<String, usize> = HashMap::new();
    for sym in file.symbols() {
        if let (Some(si), Ok(name)) = (sym.section_index(), sym.name()) {
            if let Some(off) = offsets.get(&si) {
                defined.insert(name.to_string(), base + off + sym.address() as usize);
            }
        }
    }
    let helpers: HashMap<&str, usize> = crate::rt::helpers().into_iter().map(|(n, p, _, _)| (n, p as usize)).collect();
    let resolve = |name: &str| -> Option<usize> {
        if let Some(a) = defined.get(name) {
            return Some(*a);
        }
        if let Some(a) = helpers.get(name) {
            return Some(*a);
        }
        let k: usize = name.strip_prefix("jaot_d")?.parse().ok()?;
        descs.get(k).copied()
    };
    for s in file.sections() {
        let Some(&soff) = offsets.get(&s.index()) else { continue };
        for (off, r) in s.relocations() {
            let place = base + soff + off as usize;
            let target = match r.target() {
                RelocationTarget::Symbol(i) => {
                    let sym = file.symbol_by_index(i).map_err(|e| e.to_string())?;
                    match sym.section_index().and_then(|si| offsets.get(&si)) {
                        Some(o) if sym.name().map_or(true, |n| n.is_empty()) => base + o + sym.address() as usize,
                        _ => {
                            let name = sym.name().map_err(|e| e.to_string())?;
                            resolve(name).ok_or_else(|| format!("unresolved symbol `{name}`"))?
                        }
                    }
                }
                RelocationTarget::Section(si) => base + offsets.get(&si).ok_or("relocation to an unloaded section")?,
                _ => return Err("unsupported relocation target".into()),
            };
            let v = (target as i64).wrapping_add(r.addend());
            // SAFETY: `place` is inside the block (the relocation's offset is in its section)
            unsafe {
                match (r.kind(), r.size()) {
                    (RelocationKind::Absolute, 64) => std::ptr::write_unaligned(place as *mut u64, v as u64),
                    (RelocationKind::Relative | RelocationKind::PltRelative, 32) => {
                        let rel = v - place as i64;
                        let rel32 = i32::try_from(rel).map_err(|_| "relative relocation out of range")?;
                        std::ptr::write_unaligned(place as *mut i32, rel32);
                    }
                    (k, n) => return Err(format!("unsupported relocation {k:?}/{n}")),
                }
            }
        }
    }
    // SAFETY: the block holds the relocated code; it is never written again
    unsafe { region::protect(base as *const u8, total, region::Protection::READ_EXECUTE) }.map_err(|e| e.to_string())?;
    let mut out = HashMap::new();
    let mut syms = HashMap::new();
    for (key, (ret, owned, inout, native, entry)) in specs {
        let e = *defined.get(&entry).ok_or("missing entry symbol")?;
        let n = *defined.get(&native).ok_or("missing native symbol")?;
        syms.insert(native.clone(), n);
        out.insert(key, AotSpec { ret, owned, inout, native, entry: e });
    }
    let _ = SYMS.set(syms);
    Ok(Loaded { specs: out, sites })
}
