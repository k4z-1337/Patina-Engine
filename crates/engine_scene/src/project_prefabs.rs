//! Prefab discovery shared by native scene authoring clients.
use crate::{PrefabDocument, PrefabRegistry};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

/// The report for `other`, a project file that `owner` shadows: both define `id`, and `owner`
/// comes later in path order, so the map uses its defaults.
pub(crate) fn duplicate(id: &str, owner: &str, other: &str) -> String {
    format!(
        "Prefab `{other}` uses prefab_id `{id}`, which `{owner}` also defines. The map uses `{owner}`, the last in path order. Give `{other}` a unique prefab_id and reopen it."
    )
}

impl PrefabRegistry {
    /// Update the defaults from a successfully opened or saved project draft, under the
    /// rule discovery uses: of the project files defining one prefab ID, the last in path
    /// order supplies its defaults. A draft of a file another, later file shadows writes its
    /// own file but leaves the map's defaults alone, so a fresh host and this one agree.
    pub fn register_project_draft(&mut self, path: &str, doc: PrefabDocument) {
        if let Some(source) = self.project_sources.get(&doc.prefab_id)
            && Path::new(source) > Path::new(path)
        {
            return;
        }
        // The file is there again.
        self.gone_sources.remove(&doc.prefab_id);
        self.project_sources
            .insert(doc.prefab_id.clone(), path.to_owned());
        self.register(doc);
    }

    /// The project file whose definition of `prefab_id` the map uses, if a project file
    /// defines it.
    pub fn project_source(&self, prefab_id: &str) -> Option<&str> {
        self.project_sources.get(prefab_id).map(String::as_str)
    }

    /// Keep the registered source attached to a renamed file, including undo.
    pub fn relocate_project_prefab(&mut self, old: &str, new: &str) {
        for path in self.project_sources.values_mut().filter(|p| *p == old) {
            new.clone_into(path);
        }
    }

    /// Whether `id` is kept only for the entities still made from it: the project file that
    /// defined it is gone, so a new one may take the ID.
    #[cfg(feature = "project-files")]
    pub(crate) fn source_is_gone(&self, id: &str) -> bool {
        self.gone_sources.contains(id)
    }

    /// Drops the prefab project file `path` defined, once that file's creation is undone.
    pub fn forget_project_prefab(&mut self, path: &str) {
        let prefabs = &mut self.prefabs;
        self.project_sources.retain(|id, source| {
            let keep = source != path;
            if !keep {
                prefabs.remove(id);
            }
            keep
        });
    }

    /// Load regular *.prefab.json files beneath the project's Prefabs directories.
    /// Nested paths are sorted, and when several files define one prefab ID the last of them
    /// supplies its defaults, on every scan and every host, whatever was loaded before. Each
    /// shadowed file is reported, naming the file that wins. A broken asset is reported
    /// independently and the remaining files are still usable.
    pub fn load_project_prefabs(&mut self, root: &Path) -> Vec<String> {
        #[cfg(feature = "material-authoring")]
        {
            self.project_root = Some(root.to_path_buf());
        }
        let mut errors = Vec::new();
        let mut dirs = Vec::new();
        let mut files = Vec::new();
        let mut scan = |dir: &Path, top: bool, dirs: &mut Vec<PathBuf>| -> io::Result<()> {
            for entry in fs::read_dir(dir)? {
                let entry = entry?;
                let kind = entry.file_type()?;
                let name = entry.file_name();
                if kind.is_dir() && (!top || name.eq_ignore_ascii_case("prefabs")) {
                    dirs.push(entry.path());
                } else if !top && kind.is_file() && name.to_string_lossy().ends_with(".prefab.json")
                {
                    files.push(entry.path());
                }
            }
            Ok(())
        };
        if let Err(error) = scan(root, true, &mut dirs) {
            errors.push(format!("{}: {error}", root.display()));
        }
        while let Some(dir) = dirs.pop() {
            if let Err(error) = scan(&dir, false, &mut dirs) {
                errors.push(format!("{}: {error}", dir.display()));
            }
        }
        files.sort();
        self.gone_sources
            .extend(std::mem::take(&mut self.project_sources).into_keys());
        // Every file defining each ID, in path order: the last one wins.
        let mut defined: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for path in files {
            match read_prefab(&path) {
                Ok(asset) => {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    defined
                        .entry(asset.prefab_id.clone())
                        .or_default()
                        .push(rel.clone());
                    self.project_sources.insert(asset.prefab_id.clone(), rel);
                    // Registered all the same: skipping one this build cannot open would let
                    // another definition of its ID stand in for it, or call it missing. Using
                    // it in a map of the other space is refused by name
                    // (`EntityRecord::resolve_components_in`).
                    if let Err(error) = crate::document::check_prefab_opens(&asset) {
                        errors.push(format!("{}: {error}", path.display()));
                    }
                    self.register(asset);
                }
                Err(error) => errors.push(format!("{}: {error}", path.display())),
            }
        }
        self.gone_sources
            .retain(|id| !self.project_sources.contains_key(id));
        for (id, paths) in &defined {
            if let Some((winner, shadowed)) = paths.split_last() {
                for path in shadowed {
                    errors.push(duplicate(id, winner, path));
                }
            }
        }
        errors
    }
}

fn read_prefab(path: &Path) -> Result<PrefabDocument, String> {
    const MAX_BYTES: u64 = 32 * 1024 * 1024;
    let mut bytes = Vec::new();
    fs::File::open(path)
        .and_then(|file| file.take(MAX_BYTES + 1).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_BYTES {
        return Err("prefab exceeds 32 MiB".into());
    }
    PrefabDocument::from_json(std::str::from_utf8(&bytes).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())
}

#[cfg(all(test, feature = "project-files"))]
mod tests {
    use super::*;

    #[test]
    fn a_reopened_prefab_is_no_longer_gone() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("prefabs/lamp.prefab.json");
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        let lamp = PrefabDocument::new("lamp", "Lamp", "Props");
        fs::write(&file, lamp.to_json_pretty().unwrap()).unwrap();
        let mut prefabs = PrefabRegistry::new();
        assert!(prefabs.load_project_prefabs(dir.path()).is_empty());
        assert!(!prefabs.source_is_gone("lamp"));
        fs::remove_file(&file).unwrap();
        prefabs.load_project_prefabs(dir.path());
        assert!(prefabs.source_is_gone("lamp"));
        prefabs.register_project_draft("prefabs/lamp.prefab.json", lamp);
        assert!(!prefabs.source_is_gone("lamp"));
    }
}
