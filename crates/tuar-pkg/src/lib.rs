//! Tuar's package manager: `tuar add X`, and `Pkg.add("X")` in code.
//!
//! Packages are named in Julia's General registry (plain TOML files) or given as a git address.
//! They are downloaded from Julia's package server or from GitHub into Tuar's own depot
//! (`~/.tuar`, or `TUAR_DEPOT`), checked against the git tree hash the registry or commit names,
//! and written to the environment's `Project.toml` and `Manifest.toml`, which Tuar and Julia both
//! read. Packages that Tuar's standard library provides are never downloaded.
mod fetch;
mod registry;
mod resolve;

use fetch::Tree;
use registry::Registry;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use tuar_vm::pkg::{self, Section, TomlVal};

pub type Res<T> = Result<T, String>;

/// A package in the manifest.
#[derive(Clone, Debug, Default)]
pub struct Entry {
    pub name: String,
    pub uuid: String,
    pub version: Option<String>,
    pub tree: Option<String>,
    pub path: Option<String>,
    /// address, revision asked for, commit, subdirectory
    pub repo: Option<(String, String, Option<String>)>,
    pub deps: Vec<(String, String)>,
}

/// What was asked to be added.
#[derive(Clone, Debug, Default)]
pub struct Spec {
    pub name: String,
    pub version: Option<String>,
    pub url: Option<String>,
    pub rev: Option<String>,
    pub subdir: Option<String>,
    pub path: Option<String>,
}

pub struct Env {
    pub dir: PathBuf,
    /// The rest of `Project.toml`, kept as it is.
    text: String,
    pub deps: BTreeMap<String, String>,
    pub entries: Vec<Entry>,
}

/// Does Tuar's standard library, or Julia's, have this package? Then there is nothing to install.
fn provided(name: &str) -> bool {
    const JULIA: &[&str] = &[
        "ArgTools", "Artifacts", "Base64", "CRC32c", "Dates", "DelimitedFiles", "Distributed", "Downloads", "FileWatching", "Future", "InteractiveUtils", "JLLWrappers", "LazyArtifacts",
        "LibCURL", "LibGit2", "Libdl", "LinearAlgebra", "Logging", "Markdown", "Mmap", "NetworkOptions", "Pkg", "Preferences", "Printf", "Profile", "REPL", "Random", "SHA", "Serialization",
        "SharedArrays", "Sockets", "SparseArrays", "Statistics", "StyledStrings", "SuiteSparse", "TOML", "Tar", "Test", "UUIDs", "Unicode", "PrecompileTools",
    ];
    tuar_vm::lower::KNOWN_MODULES.contains(&name) || JULIA.contains(&name) || tuar_vm::interp::stdlib_provides(name)
}

/// The directory of Tuar's own packages.
pub fn depot() -> PathBuf {
    pkg::tuar_depot()
}

impl Env {
    /// The environment for `start`: `TUAR_PROJECT`, the nearest `Project.toml` above (inside the home
    /// folder: one lying in it, or above, is not a project), or Tuar's shared one.
    pub fn find(start: &Path) -> Env {
        let dir = std::env::var_os("TUAR_PROJECT").map(PathBuf::from).map(|p| if p.extension().is_some_and(|e| e == "toml") { p.parent().map(Path::to_path_buf).unwrap_or_default() } else { p });
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")).and_then(|h| std::fs::canonicalize(h).ok());
        let outside = |d: &Path| home.as_ref().is_some_and(|h| std::fs::canonicalize(d).is_ok_and(|d| h.starts_with(d)));
        let above = start.ancestors().take_while(|d| !outside(d)).find(|d| d.join("Project.toml").is_file()).map(Path::to_path_buf);
        Env::open(&dir.or(above).unwrap_or_else(|| depot().join("environment")))
    }

    pub fn open(dir: &Path) -> Env {
        let text = std::fs::read_to_string(dir.join("Project.toml")).unwrap_or_default().replace("\r\n", "\n");
        let deps = pkg::parse_toml(&text).iter().find(|s| !s.array && s.header == ["deps"]).map(|s| s.kv.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect()).unwrap_or_default();
        let manifest = std::fs::read_to_string(dir.join("Manifest.toml")).unwrap_or_default();
        Env { dir: dir.to_path_buf(), text, deps, entries: entries(&manifest) }
    }

    fn save(&self) -> Res<()> {
        let io = |e: std::io::Error| format!("cannot write {}: {e}", self.dir.display());
        std::fs::create_dir_all(&self.dir).map_err(io)?;
        // `[deps]` is written anew and everything else kept
        let mut rest = String::new();
        let mut inside = false;
        for l in self.text.lines() {
            if l.trim_start().starts_with('[') {
                inside = l.trim() == "[deps]";
            }
            if !inside {
                rest += l;
                rest.push('\n');
            }
        }
        let mut table = String::from("[deps]\n");
        for (n, u) in &self.deps {
            table += &format!("{n} = \"{u}\"\n");
        }
        let cut = rest.find("\n[").map(|i| i + 1).or_else(|| rest.starts_with('[').then_some(0)).unwrap_or(rest.len());
        let (head, tail) = rest.split_at(cut);
        let join = |a: &str, b: &str| if a.trim().is_empty() { b.trim_start().to_string() } else if b.trim().is_empty() { format!("{}\n", a.trim_end()) } else { format!("{}\n\n{}", a.trim_end(), b.trim_start()) };
        std::fs::write(self.dir.join("Project.toml"), join(&join(head, &table), tail)).map_err(io)?;
        std::fs::write(self.dir.join("Manifest.toml"), manifest(&self.entries)).map_err(io)
    }
}

fn entries(text: &str) -> Vec<Entry> {
    let get = |s: &Section, k: &str| s.get(k).and_then(TomlVal::as_str).map(str::to_string);
    let sections = pkg::parse_toml(text);
    let mut out: Vec<Entry> = Vec::new();
    for s in &sections {
        match &s.header[..] {
            [d, name] if s.array && d == "deps" => {
                let deps = match s.get("deps") {
                    Some(TomlVal::Array(a)) => a.iter().filter_map(|x| Some((x.as_str()?.to_string(), String::new()))).collect(),
                    _ => vec![],
                };
                out.push(Entry {
                    name: name.clone(),
                    uuid: get(s, "uuid").unwrap_or_default(),
                    version: get(s, "version"),
                    tree: get(s, "git-tree-sha1"),
                    path: get(s, "path"),
                    repo: get(s, "repo-url").map(|u| (u, get(s, "repo-rev").unwrap_or_default(), get(s, "repo-subdir"))),
                    deps,
                });
            }
            [d, _, k] if d == "deps" && k == "deps" => {
                if let Some(e) = out.last_mut() {
                    e.deps = s.kv.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect();
                }
            }
            _ => {}
        }
    }
    // names stand for the entry of that name
    let ids: BTreeMap<String, String> = out.iter().map(|e| (e.name.clone(), e.uuid.clone())).collect();
    for e in &mut out {
        for (n, u) in &mut e.deps {
            if u.is_empty() {
                *u = ids.get(n).cloned().unwrap_or_default();
            }
        }
    }
    out
}

fn manifest(entries: &[Entry]) -> String {
    let quote = |s: &str| format!("\"{}\"", s.replace('\\', "\\\\"));
    let mut es: Vec<&Entry> = entries.iter().collect();
    es.sort_by(|a, b| (&a.name, &a.uuid).cmp(&(&b.name, &b.uuid)));
    let mut out = String::from("# This file is machine-generated - editing it directly is not advised\n\njulia_version = \"1.10.0\"\nmanifest_format = \"2.0\"\n");
    for e in es {
        out += &format!("\n[[deps.{}]]\n", e.name);
        if !e.deps.is_empty() {
            let names: Vec<String> = e.deps.iter().map(|d| quote(&d.0)).collect();
            out += &format!("deps = [{}]\n", names.join(", "));
        }
        if let Some(t) = &e.tree {
            out += &format!("git-tree-sha1 = {}\n", quote(t));
        }
        if let Some(p) = &e.path {
            out += &format!("path = {}\n", quote(p));
        }
        if let Some((url, rev, sub)) = &e.repo {
            out += &format!("repo-rev = {}\n", quote(rev));
            if let Some(s) = sub {
                out += &format!("repo-subdir = {}\n", quote(s));
            }
            out += &format!("repo-url = {}\n", quote(url));
        }
        out += &format!("uuid = {}\n", quote(&e.uuid));
        if let Some(v) = &e.version {
            out += &format!("version = {}\n", quote(v));
        }
    }
    out
}

/// Where a package with this tree is installed: Tuar's depot, or Julia's if it is there already.
fn installed(e: &Entry) -> Option<PathBuf> {
    let slug = pkg::version_slug(&e.uuid, e.tree.as_deref()?)?;
    pkg::depots().into_iter().map(|d| d.join("packages").join(&e.name).join(&slug)).find(|p| p.is_dir())
}

fn install(e: &Entry, tree: &Tree, log: &mut dyn FnMut(&str)) -> Res<PathBuf> {
    let hash = e.tree.as_deref().ok_or("no tree hash")?;
    let slug = pkg::version_slug(&e.uuid, hash).ok_or_else(|| format!("{}: bad uuid or tree hash", e.name))?;
    let to = depot().join("packages").join(&e.name).join(slug);
    tree.unpack(&to)?;
    log(&format!("  installed {}{}", e.name, e.version.as_ref().map_or(String::new(), |v| format!(" v{v}"))));
    Ok(to)
}

/// The compiled libraries a package's `Artifacts.toml` names for this machine.
fn artifacts(dir: &Path, log: &mut dyn FnMut(&str)) -> Res<()> {
    for (name, hash, urls) in tuar_vm::jll::wanted_artifacts(dir) {
        if pkg::depots().iter().any(|d| d.join("artifacts").join(&hash).is_dir()) {
            continue;
        }
        let tree = fetch::tree(&hash, &format!("artifact/{hash}"), &urls).map_err(|e| format!("artifact {name}: {e}"))?;
        tree.unpack(&depot().join("artifacts").join(&hash))?;
        log(&format!("  installed the library {name}"));
    }
    Ok(())
}

/// Name, uuid, version, dependencies and their version limits from a package's `Project.toml`.
fn describe(text: &str) -> Res<(String, String, Option<String>, Vec<(String, String)>, BTreeMap<String, String>)> {
    let s = pkg::parse_toml(text);
    let top = |k: &str| s.iter().find(|x| x.header.is_empty()).and_then(|x| x.get(k)).and_then(TomlVal::as_str).map(str::to_string);
    let table = |h: &str| s.iter().find(|x| !x.array && x.header == [h]).map(|x| x.kv.iter().filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string()))).collect::<Vec<_>>()).unwrap_or_default();
    let name = top("name").ok_or("its Project.toml has no name: this is not a package")?;
    let uuid = top("uuid").ok_or_else(|| format!("{name}: its Project.toml has no uuid"))?;
    let weak: Vec<String> = table("weakdeps").into_iter().map(|d| d.0).collect();
    let deps = table("deps").into_iter().filter(|d| !weak.contains(&d.0)).collect();
    Ok((name, uuid, top("version"), deps, table("compat").into_iter().collect()))
}

/// Install what the manifest names and is not there yet.
pub fn instantiate(env: &Env, log: &mut dyn FnMut(&str)) -> Res<()> {
    for e in env.entries.iter().filter(|e| e.path.is_none() && e.tree.is_some()) {
        let dir = match installed(e) {
            Some(d) => d,
            None => {
                let hash = e.tree.as_deref().unwrap_or_default();
                let mut urls = Vec::new();
                if let Some((url, rev, sub)) = &e.repo {
                    let (_, tree) = fetch::repo(url, Some(rev.as_str()), sub.as_deref())?;
                    if tree.hash() != hash {
                        return Err(format!("{}: {url} at {rev} is no longer what the manifest names. Run `tuar update {}`", e.name, e.name));
                    }
                    let d = install(e, &tree, log)?;
                    artifacts(&d, log)?;
                    continue;
                }
                if let Some(r) = Registry::load(false, log)?.repo(&e.uuid) {
                    urls.extend(fetch::github_tree(&r, hash));
                }
                let tree = fetch::tree(hash, &format!("package/{}/{hash}", e.uuid), &urls).map_err(|m| format!("{}: {m}", e.name))?;
                install(e, &tree, log)?
            }
        };
        artifacts(&dir, log)?;
    }
    Ok(())
}

/// Add packages, or update them if they are there.
pub fn add(env: &mut Env, specs: &[Spec], log: &mut dyn FnMut(&str)) -> Res<()> {
    let mut fixed: BTreeMap<String, (Entry, BTreeMap<String, String>)> = BTreeMap::new();
    let mut want: Vec<(String, String)> = env.deps.iter().map(|(n, u)| (n.clone(), u.clone())).collect();
    let mut limits: Vec<(String, String)> = Vec::new();
    let mut keep: BTreeMap<String, String> = env.entries.iter().filter_map(|e| Some((e.uuid.clone(), e.version.clone()?))).collect();
    // packages that came from an address or a folder stay as they are
    for e in env.entries.iter().filter(|e| e.path.is_some() || e.repo.is_some()) {
        let dir = e.path.as_ref().map(|p| env.dir.join(p)).or_else(|| installed(e));
        let compat = dir.and_then(|d| std::fs::read_to_string(d.join("Project.toml")).ok()).and_then(|t| describe(&t).ok()).map(|d| d.4).unwrap_or_default();
        fixed.insert(e.uuid.clone(), (e.clone(), compat));
    }
    for s in specs {
        if let Some(p) = &s.path {
            let dir = std::path::absolute(p).map_err(|e| format!("{p}: {e}"))?;
            let text = std::fs::read_to_string(dir.join("Project.toml")).map_err(|e| format!("{}: {e}", dir.join("Project.toml").display()))?;
            let (name, uuid, version, deps, compat) = describe(&text)?;
            log(&format!("  {name} from {}", dir.display()));
            want.push((name.clone(), uuid.clone()));
            fixed.insert(uuid.clone(), (Entry { name, uuid, version, deps, path: Some(dir.to_string_lossy().replace('\\', "/")), ..Entry::default() }, compat));
        } else if let Some(url) = &s.url {
            let (commit, tree) = fetch::repo(url, s.rev.as_deref(), s.subdir.as_deref())?;
            let text = tree.text("Project.toml").ok_or_else(|| format!("{url} has no Project.toml{}: it is not a package", s.subdir.as_ref().map_or(String::new(), |d| format!(" in {d}"))))?;
            let (name, uuid, version, deps, compat) = describe(&text)?;
            let e = Entry { name: name.clone(), uuid: uuid.clone(), version, tree: Some(tree.hash()), path: None, repo: Some((url.clone(), s.rev.clone().unwrap_or(commit), s.subdir.clone())), deps };
            if installed(&e).is_none() {
                install(&e, &tree, log)?;
            }
            want.push((name, uuid.clone()));
            fixed.insert(uuid, (e, compat));
        } else {
            if provided(&s.name) {
                log(&format!("  {} is part of Tuar: there is nothing to install", s.name));
                continue;
            }
            let reg = Registry::load(false, log)?;
            let uuid = match reg.uuid(&s.name) {
                Some(u) => u,
                // perhaps it is newer than the copy of the registry
                None => Registry::load(true, log)?.uuid(&s.name).ok_or_else(|| format!("no package `{}` in the General registry{}", s.name, reg.similar(&s.name)))?,
            };
            keep.remove(&uuid);
            fixed.remove(&uuid);
            if let Some(v) = &s.version {
                limits.push((uuid.clone(), v.clone()));
            }
            want.push((s.name.clone(), uuid));
        }
    }
    want.sort();
    want.dedup();
    let solved = resolve::resolve(&want, &fixed, &limits, &keep, &provided, log)?;
    let before: BTreeMap<String, Option<String>> = env.entries.iter().map(|e| (e.uuid.clone(), e.version.clone())).collect();
    let next = Env { dir: env.dir.clone(), text: env.text.clone(), deps: want.into_iter().filter(|w| !provided(&w.0)).collect(), entries: solved };
    instantiate(&next, log)?;
    next.save()?;
    for e in &next.entries {
        let v = e.version.clone().unwrap_or_default();
        match before.get(&e.uuid) {
            None => log(&format!("  + {} v{v}", e.name)),
            Some(old) if *old != e.version => log(&format!("  ^ {} v{} -> v{v}", e.name, old.clone().unwrap_or_default())),
            _ => {}
        }
    }
    *env = next;
    Ok(())
}

/// Newer versions of `names` (all of them if empty).
pub fn update(env: &mut Env, names: &[String], log: &mut dyn FnMut(&str)) -> Res<()> {
    Registry::load(true, log)?;
    let mut specs = Vec::new();
    for (n, u) in env.deps.clone() {
        if !names.is_empty() && !names.contains(&n) {
            continue;
        }
        let e = env.entries.iter().find(|e| e.uuid == u);
        match e {
            Some(Entry { path: Some(_), .. }) => {}
            Some(Entry { repo: Some((url, rev, sub)), .. }) => {
                // a branch moves on; a commit does not
                specs.push(Spec { url: Some(url.clone()), rev: (!fetch::is_commit(rev)).then(|| rev.clone()), subdir: sub.clone(), ..Spec::default() });
            }
            _ => specs.push(Spec { name: n, ..Spec::default() }),
        }
    }
    if names.is_empty() {
        // dependencies of dependencies too
        env.entries.retain(|e| e.path.is_some() || e.repo.is_some());
    }
    add(env, &specs, log)
}

pub fn remove(env: &mut Env, names: &[String], log: &mut dyn FnMut(&str)) -> Res<()> {
    for n in names {
        if env.deps.remove(n).is_none() {
            return Err(format!("`{n}` is not in {}", env.dir.join("Project.toml").display()));
        }
    }
    // what is still needed
    let mut need: Vec<String> = env.deps.values().cloned().collect();
    let mut i = 0;
    while i < need.len() {
        if let Some(e) = env.entries.iter().find(|e| e.uuid == need[i]) {
            for (_, u) in &e.deps {
                if !need.contains(u) {
                    need.push(u.clone());
                }
            }
        }
        i += 1;
    }
    env.entries.retain(|e| {
        let stay = need.contains(&e.uuid);
        if !stay {
            log(&format!("  - {} v{}", e.name, e.version.clone().unwrap_or_default()));
        }
        stay
    });
    env.save()
}

pub fn status(env: &Env) -> String {
    let mut out = format!("{}\n", env.dir.join("Project.toml").display());
    for (n, u) in &env.deps {
        let e = env.entries.iter().find(|e| e.uuid == *u);
        let v = e.and_then(|e| e.version.clone()).map_or(String::new(), |v| format!(" v{v}"));
        let from = match e {
            Some(Entry { path: Some(p), .. }) => format!("  {p}"),
            Some(Entry { repo: Some((url, rev, _)), .. }) => format!("  {url} {}", &rev[..rev.len().min(12)]),
            Some(e) if installed(e).is_none() => "  not installed: run `tuar instantiate`".into(),
            Some(_) => String::new(),
            None => "  not in the manifest: run `tuar update`".into(),
        };
        out += &format!("  {n}{v}{from}\n");
    }
    if env.deps.is_empty() {
        out += "  no packages\n";
    }
    out
}

/// What a word on the command line, or a string given to `Pkg.add`, asks for: `Name`,
/// `Name@1.2`, an address (`https://...`, with `#revision` and `:subdirectory`) or a folder.
pub fn spec(word: &str) -> Spec {
    let web = word.starts_with("https://") || word.starts_with("http://") || word.starts_with("git@");
    if web || word.ends_with(".git") {
        // the subdirectory comes last, or (as Julia writes it) before the revision
        let (address, rev) = word.split_once('#').map_or((word, None), |(a, b)| (a, Some(b)));
        let (rev, mut subdir) = rev.map_or((None, None), |r| r.split_once(':').map_or((Some(r), None), |(a, b)| (Some(a), Some(b))));
        let start = address.find("://").map_or(address.len(), |i| i + 3);
        let mut url = address;
        if let Some(i) = address[start..].rfind(':').map(|i| start + i) {
            // (`host:8080/...` is a port)
            if !address[i + 1..].starts_with(|c: char| c.is_ascii_digit()) {
                (url, subdir) = (&address[..i], Some(&address[i + 1..]));
            }
        }
        return Spec { url: Some(url.to_string()), rev: rev.filter(|r| !r.is_empty()).map(str::to_string), subdir: subdir.map(str::to_string), ..Spec::default() };
    }
    if word.starts_with('.') || word.contains('/') || word.contains('\\') {
        return Spec { path: Some(word.to_string()), ..Spec::default() };
    }
    let (name, version) = word.split_once('@').map_or((word, None), |(a, b)| (a, Some(b.to_string())));
    Spec { name: name.trim_end_matches(".jl").to_string(), version, ..Spec::default() }
}

#[cfg(test)]
mod tests {
    use super::spec;

    #[test]
    fn words_on_the_command_line() {
        let s = |w: &str| {
            let s = spec(w);
            [Some(s.name), s.version, s.url, s.rev, s.subdir, s.path].map(|x| x.unwrap_or_default()).join("|")
        };
        assert_eq!(s("Plotato"), "Plotato|||||");
        assert_eq!(s("Plotato.jl@1.2"), "Plotato|1.2||||");
        assert_eq!(s("https://a.org/b/c"), "||https://a.org/b/c|||");
        assert_eq!(s("https://a.org/b/c#dev:julia/x"), "||https://a.org/b/c|dev|julia/x|");
        assert_eq!(s("https://a.org/b/c:julia#dev"), "||https://a.org/b/c|dev|julia|");
        assert_eq!(s("https://a.org:8080/b.git"), "||https://a.org:8080/b.git|||");
        assert_eq!(s("../Mine"), "|||||../Mine");
    }
}

/// The commands `tuar add`, `rm`, `update`, `instantiate`, `status` and `develop`.
pub fn command(cmd: &str, args: &[String], start: &Path, log: &mut dyn FnMut(&str)) -> Res<()> {
    let mut env = Env::find(start);
    if !matches!(cmd, "status" | "st") {
        log(&format!("{}", env.dir.join("Project.toml").display()));
    }
    match cmd {
        "add" | "develop" | "dev" if args.is_empty() => Err(format!("usage: tuar {cmd} Name[@version] | https://address[#revision][:subdirectory] | ./folder")),
        "add" => add(&mut env, &args.iter().map(|a| spec(a)).collect::<Vec<_>>(), log),
        "develop" | "dev" => add(&mut env, &args.iter().map(|a| Spec { path: Some(a.clone()), ..Spec::default() }).collect::<Vec<_>>(), log),
        "rm" | "remove" => remove(&mut env, args, log),
        "update" | "up" => update(&mut env, args, log),
        "instantiate" => instantiate(&env, log),
        "status" | "st" => {
            log(status(&env).trim_end());
            Ok(())
        }
        _ => Err(format!("unknown command `{cmd}`")),
    }
}

/// The bytes at `url`, for `Downloads.download` in programs.
pub fn download(url: &str) -> Result<Vec<u8>, String> {
    fetch::get(url, None)
}
