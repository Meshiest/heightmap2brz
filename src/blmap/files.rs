//! The files that a map names. They are in its own add-on or in another one
//! beside it, each a zip or a folder, or in the game's `base` folder.

use std::{
    collections::HashMap,
    fs,
    io::{Cursor, Read},
    path::{Path, PathBuf},
    sync::Arc,
};

use zip::ZipArchive;

/// The largest file read from an add-on.
const MAX_FILE: u64 = 64 << 20;

enum AddOn {
    Zip {
        archive: Box<ZipArchive<Cursor<Arc<[u8]>>>>,
        /// Entry numbers by path in lower case.
        names: HashMap<String, usize>,
    },
    Folder(PathBuf),
}

/// Reads files by the paths that Torque uses, such as
/// `Add-Ons/Map_Slate/slate.dif`. Upper and lower case are the same.
pub struct Files {
    add_ons: Option<PathBuf>,
    games: Vec<PathBuf>,
    mounted: HashMap<String, Option<AddOn>>,
}

impl Files {
    /// `add_ons` is the folder with the map's add-on and those it uses, if
    /// they are not all added as zips.
    /// `games` are Blockland folders, the ones that have `base` in them. The
    /// first with a file wins.
    pub fn new(add_ons: Option<PathBuf>, games: Vec<PathBuf>) -> Self {
        Self {
            add_ons,
            games,
            mounted: HashMap::new(),
        }
    }

    /// Adds an add-on's zip. Says whether it could be read.
    pub fn add_zip(&mut self, stem: &str, bytes: Arc<[u8]>) -> bool {
        let stem = stem.to_ascii_lowercase();
        let add_on = mount_zip(&stem, bytes);
        let good = add_on.is_some();
        self.mounted.insert(stem, add_on);
        good
    }

    pub fn read(&mut self, path: &str) -> Option<Vec<u8>> {
        let parts = clean(path)?;
        let (first, rest) = parts.split_first()?;
        if first != "add-ons" {
            return self.stock(&parts);
        }
        let (stem, rest) = rest.split_first()?;
        let found = self.add_on(stem).and_then(|add_on| read_from(add_on, stem, rest));
        found.or_else(|| self.stock(&parts))
    }

    fn stock(&self, parts: &[String]) -> Option<Vec<u8>> {
        self.games.iter().find_map(|game| read_below(game, parts))
    }

    /// The paths of the files in an add-on that end with `extension`.
    pub fn list(&mut self, stem: &str, extension: &str) -> Vec<String> {
        let stem = stem.to_ascii_lowercase();
        let mut out: Vec<String> = match self.add_on(&stem) {
            Some(AddOn::Zip { names, .. }) => names.keys().cloned().collect(),
            Some(AddOn::Folder(dir)) => fs::read_dir(dir)
                .into_iter()
                .flatten()
                .flatten()
                .map(|e| e.file_name().to_string_lossy().to_ascii_lowercase())
                .collect(),
            None => vec![],
        };
        out.retain(|n| n.ends_with(extension));
        out.sort();
        out.iter().map(|n| format!("add-ons/{stem}/{n}")).collect()
    }

    fn add_on(&mut self, stem: &str) -> Option<&mut AddOn> {
        if !self.mounted.contains_key(stem) {
            let found = self.add_ons.as_deref().and_then(|dir| mount(dir, stem));
            self.mounted.insert(stem.into(), found);
        }
        self.mounted.get_mut(stem)?.as_mut()
    }
}

/// The parts of a path in lower case, or `None` when it leaves its folder.
fn clean(path: &str) -> Option<Vec<String>> {
    let mut out: Vec<String> = vec![];
    for part in path.split(['/', '\\']) {
        match part {
            "" | "." => {}
            ".." => {
                out.pop()?;
            }
            p if p.contains(':') => return None,
            p => out.push(p.to_ascii_lowercase()),
        }
    }
    Some(out)
}

fn mount(add_ons: &Path, stem: &str) -> Option<AddOn> {
    let entry = |name: &str| {
        fs::read_dir(add_ons)
            .ok()?
            .flatten()
            .find(|e| e.file_name().eq_ignore_ascii_case(name))
            .map(|e| e.path())
    };
    if let Some(dir) = entry(stem).filter(|p| p.is_dir()) {
        return Some(AddOn::Folder(dir));
    }
    mount_zip(stem, fs::read(entry(&format!("{stem}.zip"))?).ok()?.into())
}

fn mount_zip(stem: &str, bytes: Arc<[u8]>) -> Option<AddOn> {
    let mut archive = Box::new(ZipArchive::new(Cursor::new(bytes)).ok()?);
    let mut names = HashMap::new();
    for i in 0..archive.len() {
        let Ok(file) = archive.by_index_raw(i) else {
            continue;
        };
        if let Some(parts) = clean(file.name()) {
            // some zips hold the add-on's folder, and most hold what is in it
            let inside = parts.strip_prefix(&[stem.to_owned()][..]).unwrap_or(&parts);
            names.insert(inside.join("/"), i);
        }
    }
    Some(AddOn::Zip { archive, names })
}

fn read_from(add_on: &mut AddOn, stem: &str, rest: &[String]) -> Option<Vec<u8>> {
    match add_on {
        AddOn::Zip { archive, names } => {
            let index = *names.get(&rest.join("/"))?;
            let mut out = vec![];
            let file = archive.by_index(index).ok()?;
            file.take(MAX_FILE + 1).read_to_end(&mut out).ok()?;
            if out.len() as u64 > MAX_FILE {
                log::warn!("{stem}/{} is too large and was left out", rest.join("/"));
                return None;
            }
            Some(out)
        }
        AddOn::Folder(dir) => read_below(dir, rest),
    }
}

/// Reads a file below `root`, whatever the case of the names on the disk.
fn read_below(root: &Path, parts: &[String]) -> Option<Vec<u8>> {
    let mut path = root.to_path_buf();
    for part in parts {
        let direct = path.join(part);
        path = if direct.exists() {
            direct
        } else {
            fs::read_dir(&path)
                .ok()?
                .flatten()
                .find(|e| e.file_name().eq_ignore_ascii_case(part))?
                .path()
        };
    }
    let meta = fs::metadata(&path).ok()?;
    (meta.is_file() && meta.len() <= MAX_FILE)
        .then(|| fs::read(path).ok())
        .flatten()
}

/// What a mission's or script's file name means: `./` is the folder of the
/// file that names it, and `~/` is `Add-Ons`.
pub fn expand(name: &str, folder: &str) -> String {
    if let Some(rest) = name.strip_prefix("./") {
        format!("{folder}/{rest}")
    } else if let Some(rest) = name.strip_prefix("~/") {
        format!("add-ons/{rest}")
    } else {
        name.into()
    }
}

/// A path's folder.
pub fn folder_of(path: &str) -> &str {
    path.rsplit_once(['/', '\\']).map_or("", |(d, _)| d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn paths_stay_in_their_folder() {
        assert_eq!(clean("Add-Ons/Map_A/../B/x.DIF").unwrap(), ["add-ons", "b", "x.dif"]);
        assert_eq!(clean("a\\.\\b").unwrap(), ["a", "b"]);
        assert!(clean("a/../../b").is_none());
        assert!(clean("C:/windows/x").is_none());
    }

    #[test]
    fn short_names_expand() {
        assert_eq!(expand("./a.dif", "add-ons/map_a"), "add-ons/map_a/a.dif");
        assert_eq!(expand("~/Map_B/a.ter", "add-ons/map_a"), "add-ons/Map_B/a.ter");
        assert_eq!(expand("base/x.png", "add-ons/map_a"), "base/x.png");
    }
}
