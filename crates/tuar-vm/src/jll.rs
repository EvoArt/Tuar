//! `using X_jll`: Julia's binary library packages (docs/ccall.md).
//!
//! A JLL package is a generated wrapper around an artifact, a folder of compiled libraries that
//! Julia's Pkg downloaded to `<depot>/artifacts/<hash>`. Its Julia code (JLLWrappers' macros) only
//! finds that folder, so Tuar reads the same files, `Artifacts.toml` and `src/wrappers/<platform>.jl`,
//! and runs a small module with the names Julia's would have. No library is opened before a call
//! needs it.
use crate::pkg::{Section, TomlVal, depots, read_toml};
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;

thread_local! {
    /// Libraries of the JLLs seen so far, with those they depend on first.
    static LIBRARIES: RefCell<HashMap<String, Vec<String>>> = RefCell::new(HashMap::new());
    /// By library: the JLLs it depends on that Tuar cannot load.
    static MISSING: RefCell<HashMap<String, Vec<String>>> = RefCell::new(HashMap::new());
}

const OS: &str = if cfg!(windows) { "windows" } else if cfg!(target_os = "macos") { "macos" } else if cfg!(target_os = "freebsd") { "freebsd" } else { "linux" };
const LIBC: &str = if cfg!(target_env = "musl") { "musl" } else { "glibc" };

/// The best artifact of `sections` for this machine: (score, its section).
fn pick<'a>(sections: &'a [Section], name: &str) -> Option<&'a Section> {
    let get = |s: &Section, k: &str| s.get(k).and_then(TomlVal::as_str).map(str::to_string);
    let mut best: Option<(i32, &Section)> = None;
    for s in sections.iter().filter(|s| s.header.len() == 1 && s.header[0] == name) {
        let is = |k: &str, want: &str| get(s, k).is_none_or(|v| v == want);
        if !is("arch", std::env::consts::ARCH) || !is("os", OS) || !is("libc", LIBC) || get(s, "sanitize").is_some() {
            continue;
        }
        // builds that differ in the compiler's ABI: Julia 1.10 and later use these
        let mut score = 0;
        // (and Julia's default MPI, for libraries built once for each)
        let mpi = if cfg!(windows) { "microsoftmpi" } else { "mpich" };
        for (k, want) in [("libgfortran_version", "5"), ("cxxstring_abi", "cxx11"), ("mpi", mpi)] {
            if let Some(v) = get(s, k) {
                score += if v.starts_with(want) { 1 } else { -1 };
            }
        }
        if best.is_none_or(|(b, _)| score > b) {
            best = Some((score, s));
        }
    }
    best.map(|(_, s)| s)
}

/// An artifact to install: name, git tree hash, and addresses with the sha256 of what is there.
pub type Artifact = (String, String, Vec<(String, Option<String>)>);

/// The artifacts that `Artifacts.toml` in `dir` names for this machine, without those fetched only
/// when asked for.
pub fn wanted_artifacts(dir: &Path) -> Vec<Artifact> {
    let Some(s) = crate::pkg::read_toml(dir, &["JuliaArtifacts.toml", "Artifacts.toml"]) else { return vec![] };
    let mut names: Vec<&String> = s.iter().filter(|x| x.header.len() == 1).map(|x| &x.header[0]).collect();
    names.dedup();
    let text = |x: &Section, k: &str| x.get(k).and_then(TomlVal::as_str).map(str::to_string);
    let mut out = Vec::new();
    for n in names {
        let Some(best) = pick(&s, n) else { continue };
        let lazy = matches!(best.get("lazy"), Some(TomlVal::Other(l)) if l == "true");
        let (Some(hash), false) = (text(best, "git-tree-sha1"), lazy) else { continue };
        let at = s.iter().position(|x| std::ptr::eq(x, best)).unwrap_or(0);
        let urls = s[at + 1..].iter().take_while(|x| x.header.len() == 2 && x.header[1] == "download").filter_map(|x| Some((text(x, "url")?, text(x, "sha256")))).collect();
        out.push((n.clone(), hash, urls));
    }
    out
}

/// The name of a platform's wrapper file (`Base.BinaryPlatforms.triplet`).
fn triplet(s: &Section) -> String {
    let get = |k: &str| s.get(k).and_then(TomlVal::as_str);
    let mut t = format!("{}-", get("arch").unwrap_or(std::env::consts::ARCH));
    t += match OS {
        "windows" => "w64-mingw32",
        "macos" => "apple-darwin",
        "freebsd" => "unknown-freebsd",
        _ if LIBC == "musl" => "linux-musl",
        _ => "linux-gnu",
    };
    t += get("call_abi").unwrap_or("");
    if let Some(v) = get("libgfortran_version") {
        t += &format!("-libgfortran{}", v.split('.').next().unwrap_or(v));
    }
    if let Some(v) = get("cxxstring_abi") {
        t += &format!("-{v}");
    }
    if let Some(v) = get("mpi") {
        t += &format!("-mpi+{v}");
    }
    t
}

/// `(variable, path in the artifact)` of each `JLLWrappers.@init_<kind>_product(variable, "path", ...)`.
fn products(src: &str, kind: &str) -> Vec<(String, String)> {
    let mac = format!("@init_{kind}_product(");
    src.split(&mac)
        .skip(1)
        .filter_map(|rest| {
            let (var, rest) = rest.split_once(',')?;
            let mut path = String::new();
            let mut chars = rest.split_once('"')?.1.chars();
            while let Some(c) = chars.next().filter(|c| *c != '"') {
                path.push(if c == '\\' { chars.next()? } else { c });
            }
            Some((var.trim().to_string(), path))
        })
        .collect()
}

/// Can Tuar load the JLL whose entry file is `entry`? Not one whose library is part of Julia itself
/// (no artifact), nor one in the newer format without wrapper files (`LazyLibrary`).
fn loadable(entry: &Path) -> bool {
    let root = entry.parent().and_then(Path::parent).unwrap_or(Path::new("."));
    root.join("Artifacts.toml").is_file() && root.join("src").join("wrappers").is_dir()
}

/// The Tuar code of module `name`, whose Julia package is `entry` (`.../src/<name>.jl`). Its
/// dependencies are looked for from `start`, the directory the running program's packages are.
pub fn module_source(name: &str, entry: &Path, start: &Path) -> Result<String, String> {
    let root = entry.parent().and_then(Path::parent).unwrap_or(Path::new("."));
    let base = name.trim_end_matches("_jll");
    let Some(toml) = read_toml(root, &["Artifacts.toml", "JuliaArtifacts.toml"]) else {
        return Err(format!("package `{name}` has no Artifacts.toml: its library is part of Julia itself, which Tuar does not use"));
    };
    if !loadable(entry) {
        return Err(format!("package `{name}` is in a newer JLL format (without wrapper files) that Tuar does not read yet"));
    }
    let mut out = format!("module {name}\n");
    let quote = |p: &str| format!("{p:?}").replace('$', "\\$");
    let Some(art) = pick(&toml, base) else {
        // (as in Julia: the module loads and says it has nothing for this platform)
        LIBRARIES.with(|l| l.borrow_mut().insert(name.to_string(), vec![]));
        return Ok(out + "is_available() = false\nend\n");
    };
    let sha = art.get("git-tree-sha1").and_then(TomlVal::as_str).unwrap_or("");
    let Some(dir) = depots().into_iter().map(|d| d.join("artifacts").join(sha)).find(|d| d.is_dir()) else {
        return Err(format!("the library of package `{name}` is not installed (artifact {sha}). Run `julia -e 'using Pkg; Pkg.add(\"{name}\")'`, or `Pkg.instantiate()` in the project that needs it"));
    };
    let wrapper = root.join("src").join("wrappers").join(format!("{}.jl", triplet(art)));
    let src = std::fs::read_to_string(&wrapper).map_err(|e| format!("package `{name}`: cannot read {}: {e}", wrapper.display()))?;
    // `using Dep_jll`: its libraries are opened before this package's. Without a dependency Tuar
    // cannot load, the system may still have the library; if not, opening this one says so.
    let mut needs: Vec<String> = Vec::new();
    let mut missing: Vec<String> = Vec::new();
    for dep in src.lines().filter_map(|l| l.trim().strip_prefix("using ")).map(str::trim).filter(|d| d.ends_with("_jll")) {
        if crate::pkg::find_package(dep, start).is_ok_and(|e| loadable(&e)) {
            out += &format!("using {dep}\n");
            needs.push(dep.to_string());
        } else {
            missing.push(dep.to_string());
        }
    }
    let mut libs = Vec::new();
    let mut vars = Vec::new();
    for (kind, is_lib) in [("library", true), ("executable", false), ("file", false)] {
        for (var, path) in products(&src, kind) {
            let full = path.split(['/', '\\']).fold(dir.clone(), |d, p| d.join(p)).display().to_string();
            let q = quote(&full);
            out += &format!("const {var}_path = {q}\nget_{var}_path() = {var}_path\n");
            out += &match kind {
                "executable" => format!("{var}(f::Function) = f({var}_path)\n{var}() = {var}_path\n"),
                _ => format!("const {var} = {q}\n"),
            };
            vars.push(var);
            if is_lib {
                libs.push(full);
            }
        }
    }
    if !vars.is_empty() {
        out += &format!("export {}\n", vars.join(", "));
    }
    out += &format!("const artifact_dir = {}\nis_available() = true\nend\n", quote(&dir.display().to_string()));
    if !missing.is_empty() {
        MISSING.with(|m| libs.iter().for_each(|l| drop(m.borrow_mut().insert(l.clone(), missing.clone()))));
    }
    register(name, libs, needs);
    Ok(out)
}

/// Note `name`'s libraries, and that they need those of the JLLs `deps` (looked up when one is
/// opened: `deps` are loaded after this).
fn register(name: &str, libs: Vec<String>, deps: Vec<String>) {
    for l in &libs {
        crate::ffi::add_library_needs(l, deps.clone());
    }
    LIBRARIES.with(|m| m.borrow_mut().insert(name.to_string(), libs));
}

/// For the error when library `lib` cannot be opened: the JLLs it needs that Tuar could not load.
pub fn missing_note(lib: &str) -> String {
    match MISSING.with(|m| m.borrow().get(lib).cloned()) {
        Some(d) => format!(" (it depends on {}, which Tuar cannot load)", d.join(", ")),
        None => String::new(),
    }
}

/// The libraries of JLL `name`, if it was loaded.
pub fn libraries(name: &str) -> Vec<String> {
    LIBRARIES.with(|m| m.borrow().get(name).cloned()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_products() {
        let src = "JLLWrappers.@init_library_product(\n        libfoo,\n        \"bin\\\\libfoo.dll\",\n        RTLD_LAZY,\n    )\nJLLWrappers.@init_library_product(libbar, \"lib/libbar.so\", nothing)";
        assert_eq!(products(src, "library"), [("libfoo".to_string(), "bin\\libfoo.dll".to_string()), ("libbar".to_string(), "lib/libbar.so".to_string())]);
        assert!(products(src, "executable").is_empty());
    }

    #[test]
    fn picks_this_platform() {
        let entry = |arch: &str, os: &str, extra: &str| format!("[[x]]\narch = \"{arch}\"\nos = \"{os}\"\n{extra}git-tree-sha1 = \"{arch}{os}{}\"\n\n    [[x.download]]\n    url = \"u\"\n\n", extra.len());
        let libc = if OS == "linux" { format!("libc = \"{LIBC}\"\n") } else { String::new() };
        let here = std::env::consts::ARCH;
        let src = entry("m68k", OS, "") + &entry(here, OS, &format!("{libc}libgfortran_version = \"3.0.0\"\n")) + &entry(here, OS, &format!("{libc}libgfortran_version = \"5.0.00\"\n")) + &entry(here, "plan9", "");
        let t = crate::pkg::parse_toml(&src);
        let s = pick(&t, "x").unwrap();
        assert_eq!(s.get("libgfortran_version").and_then(TomlVal::as_str), Some("5.0.00"));
        assert!(triplet(s).ends_with("-libgfortran5"));
    }
}
