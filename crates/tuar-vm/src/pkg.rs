//! Finding a package's source through Julia's own environment files (docs/packages.md).
//!
//! `tuar add X` (crates/tuar-pkg) or Julia's Pkg installs packages; Tuar reads what they wrote. An environment is
//! a directory with `Project.toml` and `Manifest.toml` (or `JuliaManifest.toml`). Environments are
//! searched in this order:
//!
//! 1. `TUAR_PROJECT` (a directory or a `Project.toml`), then `JULIA_PROJECT`;
//! 2. the nearest `Project.toml` above the script (the working directory for `-e` and the REPL);
//! 3. Tuar's shared one, `~/.tuar/environment`, then Julia's default environment, `<depot>/environments/v1.N` (newest first).
//!
//! In an environment, package `X` is the project itself (`name = "X"`: `src/X.jl`), or a manifest
//! entry: `path = ...` (a `dev`ed package) or `uuid` + `git-tree-sha1`, installed at
//! `<depot>/packages/X/<slug>`. Failing all that, the newest `<depot>/packages/X/*` or
//! `<depot>/dev/X` is used. Depots are `JULIA_DEPOT_PATH`, else `~/.julia`.

use std::path::{Path, PathBuf};

// ------------------------------------------------------------------------ TOML (a subset)

#[derive(Debug, Clone)]
pub enum TomlVal {
    Str(String),
    Array(Vec<TomlVal>),
    /// numbers, booleans, dates, inline tables: kept as written
    Other(String),
}

impl TomlVal {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            TomlVal::Str(s) => Some(s),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub struct Section {
    /// `[a.b]` → ["a", "b"]; the top level is []
    pub header: Vec<String>,
    /// `[[a.b]]` (an array-of-tables entry)
    pub array: bool,
    pub kv: Vec<(String, TomlVal)>,
}

impl Section {
    pub fn get(&self, k: &str) -> Option<&TomlVal> {
        self.kv.iter().find(|(x, _)| x == k).map(|(_, v)| v)
    }
}

/// Parse the TOML that Julia writes in `Project.toml` and `Manifest.toml`: tables, arrays of
/// tables, `key = value` with strings and (multi-line) arrays of strings. Anything else is kept as
/// text.
pub fn parse_toml(src: &str) -> Vec<Section> {
    let mut out = vec![Section { header: vec![], array: false, kv: vec![] }];
    let chars: Vec<char> = src.chars().collect();
    let mut i = 0;
    let n = chars.len();
    let skip_ws = |i: &mut usize| {
        while *i < n && (chars[*i] == ' ' || chars[*i] == '\t') {
            *i += 1;
        }
    };
    while i < n {
        skip_ws(&mut i);
        if i >= n {
            break;
        }
        match chars[i] {
            '\n' | '\r' => i += 1,
            '#' => {
                while i < n && chars[i] != '\n' {
                    i += 1;
                }
            }
            '[' => {
                let array = i + 1 < n && chars[i + 1] == '[';
                i += if array { 2 } else { 1 };
                let mut header = Vec::new();
                loop {
                    skip_ws(&mut i);
                    if i >= n || chars[i] == ']' {
                        break;
                    }
                    let (k, j) = parse_key(&chars, i);
                    header.push(k);
                    i = j;
                    skip_ws(&mut i);
                    if i < n && chars[i] == '.' {
                        i += 1;
                    }
                }
                while i < n && chars[i] != '\n' {
                    i += 1;
                }
                out.push(Section { header, array, kv: vec![] });
            }
            _ => {
                let (k, j) = parse_key(&chars, i);
                i = j;
                skip_ws(&mut i);
                if i < n && chars[i] == '=' {
                    i += 1;
                }
                skip_ws(&mut i);
                let (v, j) = parse_value(&chars, i);
                i = j;
                out.last_mut().unwrap().kv.push((k, v));
                while i < n && chars[i] != '\n' {
                    i += 1;
                }
            }
        }
    }
    out
}

fn parse_key(c: &[char], mut i: usize) -> (String, usize) {
    if i < c.len() && (c[i] == '"' || c[i] == '\'') {
        if let (TomlVal::Str(s), j) = parse_value(c, i) {
            return (s, j);
        }
    }
    let start = i;
    while i < c.len() && (c[i].is_alphanumeric() || c[i] == '_' || c[i] == '-') {
        i += 1;
    }
    if i == start {
        // not a key: skip the character so parsing always advances
        return (String::new(), i + 1);
    }
    (c[start..i].iter().collect(), i)
}

fn parse_value(c: &[char], mut i: usize) -> (TomlVal, usize) {
    let n = c.len();
    if i >= n {
        return (TomlVal::Other(String::new()), i);
    }
    match c[i] {
        '"' => {
            // basic string (Julia writes no multi-line strings in these files)
            let mut s = String::new();
            i += 1;
            while i < n && c[i] != '"' {
                if c[i] == '\\' && i + 1 < n {
                    i += 1;
                    s.push(match c[i] {
                        'n' => '\n',
                        't' => '\t',
                        x => x,
                    });
                } else {
                    s.push(c[i]);
                }
                i += 1;
            }
            (TomlVal::Str(s), i + 1)
        }
        '\'' => {
            let start = i + 1;
            i += 1;
            while i < n && c[i] != '\'' {
                i += 1;
            }
            (TomlVal::Str(c[start..i.min(n)].iter().collect()), i + 1)
        }
        '[' => {
            let mut items = Vec::new();
            i += 1;
            loop {
                while i < n && (c[i].is_whitespace() || c[i] == ',') {
                    i += 1;
                }
                if i < n && c[i] == '#' {
                    while i < n && c[i] != '\n' {
                        i += 1;
                    }
                    continue;
                }
                if i >= n || c[i] == ']' {
                    break;
                }
                let (v, j) = parse_value(c, i);
                items.push(v);
                i = j;
            }
            (TomlVal::Array(items), i + 1)
        }
        '{' => {
            let start = i;
            let mut depth = 0;
            while i < n {
                if c[i] == '{' {
                    depth += 1;
                } else if c[i] == '}' {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                i += 1;
            }
            (TomlVal::Other(c[start..(i + 1).min(n)].iter().collect()), i + 1)
        }
        _ => {
            let start = i;
            while i < n && !matches!(c[i], ',' | ']' | '\n' | '\r' | '#') {
                i += 1;
            }
            (TomlVal::Other(c[start..i].iter().collect::<String>().trim().to_string()), i)
        }
    }
}

// ----------------------------------------------------------------------- slugs (Julia's)

fn crc32c(mut crc: u32, data: &[u8]) -> u32 {
    crc = !crc;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0x82F6_3B78 } else { crc >> 1 };
        }
    }
    !crc
}

fn parse_hex(s: &str) -> Option<Vec<u8>> {
    let s: String = s.chars().filter(|c| *c != '-').collect();
    if s.len() % 2 != 0 {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(&s[i..i + 2], 16).ok()).collect()
}

/// `Base.version_slug(uuid, tree_sha1)`: the directory name under `packages/<Name>/`.
pub fn version_slug(uuid: &str, tree_sha1: &str) -> Option<String> {
    let u = parse_hex(uuid)?;
    if u.len() != 16 {
        return None;
    }
    // Julia hashes the UUID's UInt128 value, little-endian
    let mut ule = u.clone();
    ule.reverse();
    let h = parse_hex(tree_sha1)?;
    let crc = crc32c(crc32c(0, &ule), &h);
    const CHARS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    let mut y = crc;
    let mut s = String::new();
    for _ in 0..5 {
        let d = y % CHARS.len() as u32;
        y /= CHARS.len() as u32;
        s.push(CHARS[d as usize] as char);
    }
    Some(s)
}

// ---------------------------------------------------------------------------- searching

/// Where `tuar add` puts packages: `TUAR_DEPOT`, else `~/.tuar`.
pub fn tuar_depot() -> PathBuf {
    let home = || std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).map(PathBuf::from).unwrap_or_default();
    std::env::var_os("TUAR_DEPOT").filter(|p| !p.is_empty()).map(PathBuf::from).unwrap_or_else(|| home().join(".tuar"))
}

/// The package manager, for `Pkg.add` and the rest in code: (command, arguments, where from, what
/// to do with each line it says). Set by the program (crates/tuar-cli).
pub type Manager = fn(&str, &[String], &Path, &mut dyn FnMut(&str)) -> Result<(), String>;
pub static MANAGER: std::sync::OnceLock<Manager> = std::sync::OnceLock::new();
/// The bytes at a URL, for `Downloads.download`. Set by the program (crates/tuar-cli).
pub type Fetch = fn(&str) -> Result<Vec<u8>, String>;
pub static FETCH: std::sync::OnceLock<Fetch> = std::sync::OnceLock::new();

/// Tuar's own depot, then Julia's.
pub fn depots() -> Vec<PathBuf> {
    let mut v = vec![tuar_depot()];
    v.extend(julia_depots());
    v
}

fn julia_depots() -> Vec<PathBuf> {
    if let Ok(p) = std::env::var("JULIA_DEPOT_PATH") {
        let sep = if cfg!(windows) { ';' } else { ':' };
        let v: Vec<PathBuf> = p.split(sep).filter(|s| !s.is_empty()).map(PathBuf::from).collect();
        if !v.is_empty() {
            return v;
        }
    }
    let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
    home.map(|h| vec![PathBuf::from(h).join(".julia")]).unwrap_or_default()
}

/// Environment directories to search, in order.
pub fn environments(start: &Path) -> Vec<PathBuf> {
    let mut envs = Vec::new();
    for var in ["TUAR_PROJECT", "JULIA_PROJECT"] {
        if let Ok(p) = std::env::var(var) {
            if p.is_empty() || p == "@." {
                continue;
            }
            let p = PathBuf::from(p);
            let d = if p.is_file() { p.parent().map(Path::to_path_buf).unwrap_or_default() } else { p };
            envs.push(d);
        }
    }
    let mut d = Some(start);
    while let Some(dir) = d {
        if dir.join("Project.toml").is_file() || dir.join("JuliaProject.toml").is_file() {
            envs.push(dir.to_path_buf());
            break;
        }
        d = dir.parent();
    }
    let shared = tuar_depot().join("environment");
    if shared.join("Project.toml").is_file() {
        envs.push(shared);
    }
    for depot in julia_depots() {
        let Ok(rd) = std::fs::read_dir(depot.join("environments")) else { continue };
        let mut vs: Vec<(Vec<u32>, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let name = e.file_name().to_string_lossy().to_string();
                let v: Option<Vec<u32>> = name.strip_prefix('v')?.split('.').map(|x| x.parse().ok()).collect();
                Some((v?, e.path()))
            })
            .collect();
        vs.sort();
        envs.extend(vs.into_iter().rev().map(|(_, p)| p));
    }
    envs
}

/// A package's `[extensions]`: each extension's name and the packages that trigger it.
pub fn extensions(root: &Path) -> Vec<(String, Vec<String>)> {
    let Some(proj) = read_toml(root, &["JuliaProject.toml", "Project.toml"]) else { return vec![] };
    let Some(s) = proj.iter().find(|s| !s.array && s.header.len() == 1 && s.header[0] == "extensions") else { return vec![] };
    s.kv.iter()
        .map(|(k, v)| {
            let triggers = match v {
                TomlVal::Str(t) => vec![t.clone()],
                TomlVal::Array(a) => a.iter().filter_map(TomlVal::as_str).map(str::to_string).collect(),
                TomlVal::Other(_) => vec![],
            };
            (k.clone(), triggers)
        })
        .collect()
}

pub(crate) fn read_toml(dir: &Path, names: &[&str]) -> Option<Vec<Section>> {
    for n in names {
        if let Ok(s) = std::fs::read_to_string(dir.join(n)) {
            return Some(parse_toml(&s));
        }
    }
    None
}

/// Manifest entries for `name` (format 2: `[[deps.X]]`; format 1: `[[X]]`).
fn manifest_entries<'a>(m: &'a [Section], name: &str) -> Vec<&'a Section> {
    m.iter()
        .filter(|s| s.array && ((s.header.len() == 2 && s.header[0] == "deps" && s.header[1] == name) || (s.header.len() == 1 && s.header[0] == name)))
        .collect()
}

fn entry_file(dir: &Path, name: &str) -> Option<PathBuf> {
    let f = dir.join("src").join(format!("{name}.jl"));
    f.is_file().then_some(f)
}

/// The entry file (`src/<name>.jl`) of package `name`, or an error saying where Tuar looked.
pub fn find_package(name: &str, start: &Path) -> Result<PathBuf, String> {
    let envs = environments(start);
    let depots = depots();
    for env in &envs {
        if let Some(proj) = read_toml(env, &["JuliaProject.toml", "Project.toml"]) {
            if proj[0].get("name").and_then(TomlVal::as_str) == Some(name) {
                if let Some(f) = entry_file(env, name) {
                    return Ok(f);
                }
            }
        }
        let Some(man) = read_toml(env, &["JuliaManifest.toml", "Manifest.toml"]) else { continue };
        for e in manifest_entries(&man, name) {
            if let Some(p) = e.get("path").and_then(TomlVal::as_str) {
                let dir = env.join(p);
                if let Some(f) = entry_file(&dir, name) {
                    return Ok(f);
                }
            }
            match (e.get("uuid").and_then(TomlVal::as_str), e.get("git-tree-sha1").and_then(TomlVal::as_str)) {
                (Some(u), Some(h)) => {
                    if let Some(slug) = version_slug(u, h) {
                        for d in &depots {
                            if let Some(f) = entry_file(&d.join("packages").join(name).join(&slug), name) {
                                return Ok(f);
                            }
                        }
                    }
                }
                (Some(_), None) if e.get("path").is_none() => {
                    return Err(format!(
                        "package `{name}` is a Julia standard library that Tuar does not provide (Tuar's own standard library covers Statistics, LinearAlgebra, Random and Printf)"
                    ))
                }
                _ => {}
            }
        }
    }
    // not in any manifest: the newest installed copy, or a `dev`ed one
    for d in &depots {
        let Ok(rd) = std::fs::read_dir(d.join("packages").join(name)) else { continue };
        let mut cands: Vec<(std::time::SystemTime, PathBuf)> = rd
            .flatten()
            .filter_map(|e| {
                let f = entry_file(&e.path(), name)?;
                let t = e.metadata().and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH);
                Some((t, f))
            })
            .collect();
        cands.sort();
        if let Some((_, f)) = cands.pop() {
            return Ok(f);
        }
    }
    for d in &depots {
        if let Some(f) = entry_file(&d.join("dev").join(name), name) {
            return Ok(f);
        }
    }
    let searched: Vec<String> = envs.iter().map(|p| p.display().to_string()).collect();
    Err(format!(
        "package `{name}` not found. Run `tuar add {name}`, or set TUAR_PROJECT to an environment that has it. Searched: {}",
        if searched.is_empty() { "no environments".to_string() } else { searched.join(", ") }
    ))
}

/// What a `Project.toml` says Tuar should use in place of Julia package `name`, if anything:
/// `"stdlib"` (Tuar's standard-library module of the same name), `"stdlib:M"` (module `M`), or
/// the name of another package. Asked, in order:
///
/// 1. the package being loaded (`loader`, a file inside it), then the active environments, in a
///    table `[tuar.replace]` with `name = "..."`: a user of `name` asks for the replacement;
/// 2. the package itself, `[tuar]` with `replace = "..."`: its maintainer says Tuar has its own.
pub fn replacement(name: &str, start: &Path, loader: Option<&Path>) -> Option<String> {
    let in_table = |dir: &Path| -> Option<String> {
        let proj = read_toml(dir, &["JuliaProject.toml", "Project.toml"])?;
        let s = proj.iter().find(|s| !s.array && s.header.len() == 2 && s.header[0] == "tuar" && s.header[1] == "replace")?;
        s.get(name).and_then(TomlVal::as_str).map(str::to_string)
    };
    // the package directory around a file (the nearest folder with a Project.toml)
    if let Some(mut d) = loader.and_then(Path::parent) {
        loop {
            if d.join("Project.toml").is_file() || d.join("JuliaProject.toml").is_file() {
                if let Some(r) = in_table(d) {
                    return Some(r);
                }
                break;
            }
            match d.parent() {
                Some(p) => d = p,
                None => break,
            }
        }
    }
    for env in environments(start) {
        if let Some(r) = in_table(&env) {
            return Some(r);
        }
    }
    let entry = find_package(name, start).ok()?;
    let dir = entry.parent()?.parent()?;
    let proj = read_toml(dir, &["JuliaProject.toml", "Project.toml"])?;
    let s = proj.iter().find(|s| !s.array && s.header.len() == 1 && s.header[0] == "tuar")?;
    s.get("replace").and_then(TomlVal::as_str).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slug_matches_julia() {
        // Base.version_slug(UUID("77ba4419-..."), SHA1("cc0a5dee...")) in Julia 1.10
        assert_eq!(version_slug("77ba4419-2d1f-58cd-9bb1-8ffee604a2e3", "cc0a5deefdb12ab3a096f00a6d42133af4560d71").as_deref(), Some("WmXzZ"));
    }

    #[test]
    fn toml_manifest() {
        let src = "julia_version = \"1.11.1\"\nmanifest_format = \"2.0\"\n\n[[deps.Foo]]\ndeps = [\"Bar\",\n  \"Baz\"]\npath = \"dev/Foo\"\nuuid = \"0000\"\nversion = \"0.1.0\"\n\n    [deps.Foo.weakdeps]\n    Q = \"1\"\n\n[[deps.Bar]]\ngit-tree-sha1 = \"ab\" # comment\nuuid = 'cd'\n";
        let m = parse_toml(src);
        let foo = manifest_entries(&m, "Foo");
        assert_eq!(foo.len(), 1);
        assert_eq!(foo[0].get("path").and_then(TomlVal::as_str), Some("dev/Foo"));
        match foo[0].get("deps") {
            Some(TomlVal::Array(v)) => assert_eq!(v.len(), 2),
            x => panic!("{x:?}"),
        }
        let bar = manifest_entries(&m, "Bar");
        assert_eq!(bar[0].get("git-tree-sha1").and_then(TomlVal::as_str), Some("ab"));
        assert_eq!(bar[0].get("uuid").and_then(TomlVal::as_str), Some("cd"));
        assert_eq!(m[0].get("manifest_format").and_then(TomlVal::as_str), Some("2.0"));
    }
}
