//! Downloads, and the git tree hashes they are checked against.
use crate::Res;
use sha1::{Digest, Sha1};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

const LIMIT: u64 = 2 << 30;

pub fn server() -> String {
    let s = std::env::var("JULIA_PKG_SERVER").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "https://pkg.julialang.org".into());
    if s.contains("://") { s } else { format!("https://{s}") }
}

pub fn get(url: &str, accept: Option<&str>) -> Res<Vec<u8>> {
    let agent = ureq::AgentBuilder::new().timeout_connect(std::time::Duration::from_secs(20)).timeout_read(std::time::Duration::from_secs(120)).user_agent("tuar").build();
    let mut r = agent.get(url);
    if let Some(a) = accept {
        r = r.set("Accept", a);
    }
    let resp = r.call().map_err(|e| match e {
        ureq::Error::Status(404, _) => format!("{url} does not exist"),
        ureq::Error::Status(c, _) => format!("{url}: the server answered {c}"),
        e => format!("cannot download {url}: {e}"),
    })?;
    let mut out = Vec::new();
    resp.into_reader().take(LIMIT).read_to_end(&mut out).map_err(|e| format!("{url}: {e}"))?;
    Ok(out)
}

enum Kind {
    File(Vec<u8>),
    Exec(Vec<u8>),
    Link(String),
}

/// A directory held in memory: its files by path.
pub struct Tree(BTreeMap<String, Kind>);

/// A path inside the archive as `a/b/c`; an error if it leads out of it.
fn inside(p: &Path) -> Res<String> {
    let unsafe_path = || format!("unsafe path {} in the archive", p.display());
    let mut parts = Vec::new();
    for c in p.components() {
        match c {
            std::path::Component::Normal(x) => parts.push(x.to_str().ok_or("a file name that is not UTF-8")?.to_string()),
            std::path::Component::CurDir => {}
            _ => return Err(unsafe_path()),
        }
    }
    if parts.iter().any(|x| x.contains(['\\', ':'])) {
        return Err(unsafe_path());
    }
    Ok(parts.join("/"))
}

impl Tree {
    /// `strip`: the archive holds everything in one folder (GitHub's). `sub`: only this folder.
    pub fn read(gz: &[u8], strip: bool, sub: Option<&str>) -> Res<Tree> {
        let bad = |e: std::io::Error| format!("not a readable archive: {e}");
        let mut files = BTreeMap::new();
        let mut tar = tar::Archive::new(flate2::read::GzDecoder::new(gz));
        for e in tar.entries().map_err(bad)? {
            let mut e = e.map_err(bad)?;
            let kind = e.header().entry_type();
            if !(kind.is_file() || kind.is_symlink()) {
                continue;
            }
            let mut path = inside(&e.path().map_err(bad)?)?;
            if strip {
                path = path.split_once('/').map(|x| x.1.to_string()).unwrap_or_default();
            }
            if let Some(s) = sub {
                match path.strip_prefix(s.trim_matches('/')).and_then(|p| p.strip_prefix('/')) {
                    Some(p) => path = p.to_string(),
                    None => continue,
                }
            }
            if path.is_empty() {
                continue;
            }
            let v = if kind.is_symlink() {
                Kind::Link(e.link_name().map_err(bad)?.map(|l| l.to_string_lossy().replace('\\', "/")).unwrap_or_default())
            } else {
                let exec = e.header().mode().map_err(bad)? & 0o100 != 0;
                let mut data = Vec::new();
                e.read_to_end(&mut data).map_err(bad)?;
                if exec { Kind::Exec(data) } else { Kind::File(data) }
            };
            files.insert(path, v);
        }
        if files.is_empty() {
            return Err(sub.map_or("the archive is empty".into(), |s| format!("there is no folder {s}")));
        }
        Ok(Tree(files))
    }

    pub fn text(&self, path: &str) -> Option<String> {
        match self.0.get(path)? {
            Kind::File(d) | Kind::Exec(d) => String::from_utf8(d.clone()).ok(),
            Kind::Link(_) => None,
        }
    }

    /// The hash git gives a directory with these contents.
    pub fn hash(&self) -> String {
        // files of one folder must be next to each other: sort by path components
        let mut files: Vec<(&str, &Kind)> = self.0.iter().map(|(p, k)| (p.as_str(), k)).collect();
        files.sort_by(|a, b| a.0.split('/').cmp(b.0.split('/')));
        hex(&folder(&files))
    }

    /// Write the files to `to`, all or nothing.
    pub fn unpack(&self, to: &Path) -> Res<()> {
        if to.is_dir() {
            return Ok(());
        }
        let io = |e: std::io::Error| format!("cannot write {}: {e}", to.display());
        let part = to.with_extension(format!("part{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&part);
        std::fs::create_dir_all(&part).map_err(io)?;
        let mut links = Vec::new();
        for (p, k) in &self.0 {
            let f = part.join(p);
            std::fs::create_dir_all(f.parent().unwrap_or(&part)).map_err(io)?;
            match k {
                Kind::File(d) => std::fs::write(&f, d).map_err(io)?,
                Kind::Exec(d) => {
                    std::fs::write(&f, d).map_err(io)?;
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::PermissionsExt;
                        std::fs::set_permissions(&f, std::fs::Permissions::from_mode(0o755)).map_err(io)?;
                    }
                }
                Kind::Link(t) => links.push((p, f, t)),
            }
        }
        // links to files of the package only; where links are not allowed (Windows), a copy
        for (p, f, t) in links {
            let out = || format!("the link {p} leads out of the package");
            let mut at: Vec<&str> = p.split('/').collect();
            at.pop();
            for c in t.split('/') {
                match c {
                    ".." => {
                        at.pop().ok_or_else(out)?;
                    }
                    "." | "" => {}
                    c => at.push(c),
                }
            }
            if t.starts_with('/') || t.contains(':') {
                return Err(out());
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(t, &f).map_err(io)?;
            #[cfg(not(unix))]
            {
                let from = part.join(at.join("/"));
                if from.is_file() {
                    std::fs::copy(&from, &f).map_err(io)?;
                }
            }
        }
        // (on Windows a virus scanner may still hold the new files open: wait for it)
        let mut wait = 20;
        loop {
            match std::fs::rename(&part, to) {
                Ok(()) => return Ok(()),
                // another process was first
                Err(_) if to.is_dir() => return std::fs::remove_dir_all(&part).map_err(io),
                Err(e) if wait > 3000 => {
                    let _ = std::fs::remove_dir_all(&part);
                    return Err(io(e));
                }
                Err(_) => {
                    std::thread::sleep(std::time::Duration::from_millis(wait));
                    wait *= 2;
                }
            }
        }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|b| format!("{b:02x}")).collect()
}

/// A git object's hash.
fn object(kind: &str, data: &[u8]) -> [u8; 20] {
    let mut h = Sha1::new();
    h.update(format!("{kind} {}\0", data.len()));
    h.update(data);
    h.finalize().into()
}

fn folder(files: &[(&str, &Kind)]) -> [u8; 20] {
    // (name as git sorts it, mode, name, hash)
    let mut rows: Vec<(String, &str, String, [u8; 20])> = Vec::new();
    let mut i = 0;
    while i < files.len() {
        match files[i].0.split_once('/') {
            None => {
                let (mode, data) = match files[i].1 {
                    Kind::File(d) => ("100644", &d[..]),
                    Kind::Exec(d) => ("100755", &d[..]),
                    Kind::Link(t) => ("120000", t.as_bytes()),
                };
                rows.push((files[i].0.to_string(), mode, files[i].0.to_string(), object("blob", data)));
                i += 1;
            }
            Some((d, _)) => {
                let inner: Vec<(&str, &Kind)> = files[i..].iter().map_while(|(p, k)| p.split_once('/').filter(|x| x.0 == d).map(|x| (x.1, *k))).collect();
                i += inner.len();
                rows.push((format!("{d}/"), "40000", d.to_string(), folder(&inner)));
            }
        }
    }
    rows.sort();
    let mut data = Vec::new();
    for (_, mode, name, hash) in rows {
        data.extend(format!("{mode} {name}\0").into_bytes());
        data.extend(hash);
    }
    object("tree", &data)
}

/// The tree with this hash, from the package server, else from one of `urls` (with the sha256 the
/// archive must have, if one is known).
pub fn tree(hash: &str, path: &str, urls: &[(String, Option<String>)]) -> Res<Tree> {
    let mut why = Vec::new();
    let mut tries: Vec<(String, Option<String>, bool)> = vec![(format!("{}/{path}", server()), None, false)];
    tries.extend(urls.iter().map(|(u, s)| (u.clone(), s.clone(), u.contains("codeload.github.com"))));
    for (url, sha, strip) in tries {
        let r = get(&url, None).and_then(|gz| {
            if let Some(want) = &sha {
                if !hex(&sha2::Sha256::digest(&gz)).eq_ignore_ascii_case(want) {
                    return Err(format!("{url} is not the file it should be (its sha256 differs)"));
                }
            }
            let t = Tree::read(&gz, strip, None)?;
            // (an archive whose own checksum was right may still hash differently: some are packed
            // on systems without executable bits)
            if sha.is_none() && t.hash() != hash {
                return Err(format!("{url} is not what the registry names (its tree hash differs)"));
            }
            Ok(t)
        });
        match r {
            Ok(t) => return Ok(t),
            Err(e) => why.push(e),
        }
    }
    Err(why.join("; "))
}

/// `owner/name` of a GitHub address.
fn github(url: &str) -> Option<String> {
    let rest = url.strip_prefix("https://github.com/").or_else(|| url.strip_prefix("git@github.com:"))?;
    let mut p = rest.trim_end_matches('/').trim_end_matches(".git").split('/');
    Some(format!("{}/{}", p.next()?, p.next()?))
}

/// Where GitHub serves the tree of a registered package.
pub fn github_tree(repo: &str, hash: &str) -> Option<(String, Option<String>)> {
    Some((format!("https://codeload.github.com/{}/tar.gz/{hash}", github(repo)?), None))
}

pub fn is_commit(rev: &str) -> bool {
    rev.len() == 40 && rev.chars().all(|c| c.is_ascii_hexdigit())
}

/// A repository at a branch, tag or commit (its default branch if none is given): the commit and
/// its files.
pub fn repo(url: &str, rev: Option<&str>, sub: Option<&str>) -> Res<(String, Tree)> {
    let named = |e: String| format!("{url}: {e}");
    if let Some(r) = github(url) {
        let rev = rev.unwrap_or("HEAD");
        let commit = if is_commit(rev) {
            rev.to_string()
        } else {
            let sha = get(&format!("https://api.github.com/repos/{r}/commits/{rev}"), Some("application/vnd.github.sha"))?;
            String::from_utf8_lossy(&sha).trim().to_string()
        };
        let gz = get(&format!("https://codeload.github.com/{r}/tar.gz/{commit}"), None)?;
        return Ok((commit, Tree::read(&gz, true, sub).map_err(named)?));
    }
    // anywhere else: git itself
    let dir = std::env::temp_dir().join(format!("tuar-git-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let at = dir.to_string_lossy().to_string();
    let r = clone(url, rev, &at).and_then(|(commit, gz)| Ok((commit, Tree::read(&gz, false, sub).map_err(named)?)));
    let _ = std::fs::remove_dir_all(&dir);
    r
}

fn clone(url: &str, rev: Option<&str>, at: &str) -> Res<(String, Vec<u8>)> {
    let git = |args: &[&str]| -> Res<Vec<u8>> {
        let o = std::process::Command::new("git").args(args).output().map_err(|e| format!("{url} needs git, which did not start: {e}"))?;
        if o.status.success() { Ok(o.stdout) } else { Err(format!("{url}: {}", String::from_utf8_lossy(&o.stderr).trim())) }
    };
    git(&["clone", "--quiet", "--no-checkout", "--", url, at])?;
    let rev = rev.unwrap_or("HEAD");
    let find = |r: String| git(&["-C", at, "rev-parse", "--verify", "--quiet", "--end-of-options", &format!("{r}^{{commit}}")]);
    let commit = find(format!("origin/{rev}")).or_else(|_| find(rev.to_string())).map_err(|_| format!("{url} has no {rev}"))?;
    let commit = String::from_utf8_lossy(&commit).trim().to_string();
    let gz = git(&["-C", at, "archive", "--format=tar.gz", &commit])?;
    Ok((commit, gz))
}
