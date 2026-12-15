//! Prefab discovery shared by native scene authoring clients.
use crate::{PrefabDocument, PrefabRegistry};
use std::{
    fs,
    io::{self, Read},
    path::{Path, PathBuf},
};

pub(crate) fn duplicate(id: &str, owner: &str, other: &str) -> String {
    format!(
        "Prefab `{other}` uses prefab_id `{id}` already defined by `{owner}`. Give `{other}` a unique prefab_id and reopen it."
    )
}

impl PrefabRegistry {
    /// Update the defaults from a successfully opened or saved project draft.
    pub fn register_project_draft(&mut self, path: &str, doc: PrefabDocument) {
        self.project_sources
            .insert(doc.prefab_id.clone(), path.to_owned());
        self.register(doc);
    }

    /// Keep the registered source attached to a renamed file, including undo.
    pub fn relocate_project_prefab(&mut self, old: &str, new: &str) {
        for path in self.project_sources.values_mut().filter(|p| *p == old) {
            new.clone_into(path);
        }
    }

    /// Load regular *.prefab.json files beneath the project's Prefabs directories.
    /// Nested paths are sorted so conflicting IDs resolve identically on every host.
    /// A broken asset is reported independently and the remaining files are still usable.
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
        let previous = std::mem::take(&mut self.project_sources);
        let mut rejected = Vec::new();
        for path in files {
            match read_prefab(&path) {
                Ok(asset) => {
                    let rel = path
                        .strip_prefix(root)
                        .unwrap_or(&path)
                        .to_string_lossy()
                        .replace('\\', "/");
                    // Prefer a still-present owner of this particular ID on
                    // rescan, even if a copy sorts earlier or changed its ID.
                    let id = &asset.prefab_id;
                    if let Some(owner) = self.project_sources.get(id) {
                        if previous.get(id) != Some(&rel) {
                            rejected.push((id.clone(), rel));
                            continue;
                        }
                        rejected.push((id.clone(), owner.clone()));
                    }
                    self.register_project_draft(&rel, asset);
                }
                Err(error) => errors.push(format!("{}: {error}", path.display())),
            }
        }
        for (id, path) in rejected {
            if let Some(owner) = self.project_sources.get(&id) {
                errors.push(duplicate(&id, owner, &path));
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
