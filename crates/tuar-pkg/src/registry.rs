//! Julia's General registry: an archive of TOML files, kept as it is and read in memory.
use crate::resolve::{Range, Ver};
use crate::{Res, depot, fetch};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Read;
use std::rc::Rc;
use tuar_vm::pkg::{self, Section, TomlVal};

const GENERAL: &str = "23338594-aafe-5451-b93e-139f81909106";

#[derive(Default)]
pub struct Registry {
    tar: Vec<u8>,
    /// where each file is in `tar`
    files: HashMap<String, (usize, usize)>,
    /// uuid -> (name, folder)
    packages: HashMap<String, (String, String)>,
    names: HashMap<String, String>,
    info: RefCell<HashMap<String, Rc<Info>>>,
}

/// A registered package: its versions, newest first, and what each depends on.
pub struct Info {
    pub name: String,
    pub versions: Vec<(Ver, String)>,
    deps: Vec<(Range, Vec<(String, String)>)>,
    compat: Vec<(Range, Vec<(String, Vec<Range>)>)>,
}

impl Info {
    /// (name, uuid, allowed versions) for each dependency of version `v`.
    pub fn deps(&self, v: &Ver) -> Vec<(String, String, Vec<Range>)> {
        let limits: HashMap<&String, &Vec<Range>> = self.compat.iter().filter(|(r, _)| r.has(v)).flat_map(|(_, c)| c.iter().map(|(n, r)| (n, r))).collect();
        let mine = self.deps.iter().filter(|(r, _)| r.has(v)).flat_map(|(_, d)| d.iter());
        mine.map(|(n, u)| (n.clone(), u.clone(), limits.get(n).map_or_else(|| vec![Range::any()], |r| r.to_vec()))).collect()
    }
}

thread_local! {
    static LOADED: RefCell<Option<Rc<Registry>>> = const { RefCell::new(None) };
    static ASKED: Cell<bool> = const { Cell::new(false) };
}

fn tables<T>(sections: &[Section], value: impl Fn(&TomlVal) -> Option<T>) -> Vec<(Range, Vec<(String, T)>)> {
    let one = |s: &Section| Some((Range::parse(&s.header[0])?, s.kv.iter().filter_map(|(k, v)| Some((k.clone(), value(v)?))).collect()));
    sections.iter().filter(|s| s.header.len() == 1).filter_map(one).collect()
}

impl Registry {
    /// `fresh`: ask the server whether there is a newer one (once per run).
    pub fn load(fresh: bool, log: &mut dyn FnMut(&str)) -> Res<Rc<Registry>> {
        let dir = depot().join("registries");
        let (file, tag) = (dir.join("General.tar.gz"), dir.join("General.tree"));
        if (fresh && !ASKED.get()) || !file.is_file() {
            let list = fetch::get(&format!("{}/registries", fetch::server()), None)?;
            let list = String::from_utf8_lossy(&list).to_string();
            let hash = list.lines().find_map(|l| l.trim().strip_prefix(&format!("/registry/{GENERAL}/")).map(str::to_string)).ok_or("the package server has no General registry")?;
            ASKED.set(true);
            if !file.is_file() || std::fs::read_to_string(&tag).unwrap_or_default().trim() != hash {
                log("  downloading the General registry");
                let gz = fetch::get(&format!("{}/registry/{GENERAL}/{hash}", fetch::server()), None)?;
                if fetch::Tree::read(&gz, false, None)?.hash() != hash {
                    return Err("the registry is not what the package server says it is (its tree hash differs)".into());
                }
                let io = |e: std::io::Error| format!("cannot write {}: {e}", file.display());
                std::fs::create_dir_all(&dir).map_err(io)?;
                let part = dir.join(format!("General.part{}", std::process::id()));
                std::fs::write(&part, &gz).map_err(io)?;
                std::fs::rename(&part, &file).map_err(io)?;
                std::fs::write(&tag, &hash).map_err(io)?;
                LOADED.with(|l| *l.borrow_mut() = None);
            }
        }
        if let Some(r) = LOADED.with(|l| l.borrow().clone()) {
            return Ok(r);
        }
        let gz = std::fs::read(&file).map_err(|e| format!("{}: {e}", file.display()))?;
        let r = Rc::new(Registry::read(&gz)?);
        LOADED.with(|l| *l.borrow_mut() = Some(r.clone()));
        Ok(r)
    }

    pub fn read(gz: &[u8]) -> Res<Registry> {
        let bad = |e: std::io::Error| format!("the registry cannot be read: {e}");
        let mut r = Registry::default();
        flate2::read::GzDecoder::new(gz).read_to_end(&mut r.tar).map_err(bad)?;
        for e in tar::Archive::new(&r.tar[..]).entries().map_err(bad)? {
            let e = e.map_err(bad)?;
            let path = e.path().map_err(bad)?.to_string_lossy().trim_start_matches("./").to_string();
            r.files.insert(path, (e.raw_file_position() as usize, e.size() as usize));
        }
        // `uuid = { name = "X", path = "X/X" }`
        let (mut packages, mut names) = (HashMap::new(), HashMap::new());
        for l in r.text("Registry.toml").ok_or("the registry has no Registry.toml")?.lines() {
            let Some((uuid, rest)) = l.split_once(" = {") else { continue };
            let field = |k: &str| rest.split_once(&format!("{k} = \"")).and_then(|x| x.1.split_once('"')).map(|x| x.0.to_string());
            if let (Some(name), Some(path)) = (field("name"), field("path")) {
                names.insert(name.clone(), uuid.to_string());
                packages.insert(uuid.to_string(), (name, path));
            }
        }
        (r.packages, r.names) = (packages, names);
        Ok(r)
    }

    fn text(&self, path: &str) -> Option<&str> {
        let (at, n) = self.files.get(path)?;
        std::str::from_utf8(self.tar.get(*at..at + n)?).ok()
    }

    pub fn uuid(&self, name: &str) -> Option<String> {
        self.names.get(name).cloned()
    }

    pub fn repo(&self, uuid: &str) -> Option<String> {
        let s = pkg::parse_toml(self.text(&format!("{}/Package.toml", self.packages.get(uuid)?.1))?);
        s.first()?.get("repo")?.as_str().map(str::to_string)
    }

    /// ": did you mean ...?" for a name that is nearly right.
    pub fn similar(&self, name: &str) -> String {
        let low = name.to_lowercase();
        let mut near: Vec<&String> = self.names.keys().filter(|n| n.to_lowercase() == low || (low.len() > 3 && n.to_lowercase().starts_with(&low))).collect();
        near.sort_by_key(|n| (n.len(), n.to_string()));
        if near.is_empty() { String::new() } else { format!(": did you mean {}?", near.iter().take(3).map(|n| format!("`{n}`")).collect::<Vec<_>>().join(" or ")) }
    }

    pub fn info(&self, uuid: &str) -> Res<Rc<Info>> {
        if let Some(i) = self.info.borrow().get(uuid) {
            return Ok(i.clone());
        }
        let (name, path) = self.packages.get(uuid).ok_or_else(|| format!("the General registry has no package {uuid}"))?;
        let toml = |f: &str| self.text(&format!("{path}/{f}")).map(pkg::parse_toml).unwrap_or_default();
        let yanked = |s: &Section| matches!(s.get("yanked"), Some(TomlVal::Other(y)) if y == "true");
        let mut versions: Vec<(Ver, String)> = toml("Versions.toml")
            .iter()
            .filter(|s| s.header.len() == 1 && !yanked(s))
            .filter_map(|s| Some((Ver::parse(&s.header[0])?, s.get("git-tree-sha1")?.as_str()?.to_string())))
            .collect();
        versions.sort_by(|a, b| b.0.cmp(&a.0));
        let deps = tables(&toml("Deps.toml"), |v| v.as_str().map(str::to_string));
        let compat = tables(&toml("Compat.toml"), |v| match v {
            TomlVal::Str(s) => Some(vec![Range::parse(s)?]),
            TomlVal::Array(a) => a.iter().map(|x| Range::parse(x.as_str()?)).collect(),
            TomlVal::Other(_) => None,
        });
        let i = Rc::new(Info { name: name.clone(), versions, deps, compat });
        self.info.borrow_mut().insert(uuid.to_string(), i.clone());
        Ok(i)
    }
}
