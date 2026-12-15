use super::{SpriteDocument, files};
use engine_aseprite::import::ImportSettings;
use engine_scene::sprite_source::{native, relative};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
};

/// A user-selected source. Studio reads its explicitly dropped files; MCP resolves input
/// paths inside its open project. Both feed the same bytes into the import transaction.
pub struct SourceFile {
    pub name: String,
    pub bytes: Vec<u8>,
}
pub(super) struct Bundle {
    pub prefix: String,
    pub media: BTreeMap<String, Vec<u8>>,
    pub initial: Value,
    pub installed: bool,
}
fn safe_name(s: &str) -> bool {
    relative(s) && !s.contains('/') && !s.starts_with('.') && s.len() <= 180
}
impl SpriteDocument {
    /// Prepare an import into a new `sprites/<name>` directory. No files are written until save.
    pub fn stage(root: &Path, name: &str, inputs: Vec<SourceFile>) -> Result<Self, String> {
        if !safe_name(name)
            || !name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
        {
            return Err(
                "choose a sprite ID containing ASCII letters, digits, hyphens or underscores"
                    .into(),
            );
        }
        if inputs.is_empty() || inputs.len() > 256 {
            return Err("stage one native Aseprite file or 1..256 PNG/PSD files".into());
        }
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        let prefix = format!("sprites/{name}");
        if root.join(&prefix).exists() {
            return Err(format!(
                "{prefix} already exists; reopen the existing sprite"
            ));
        }
        let mut media = BTreeMap::new();
        let mut refs = vec![];
        let mut native_asset = None;
        let count = inputs.len();
        let mut total = 0usize;
        for (i, input) in inputs.into_iter().enumerate() {
            let path = format!("{prefix}/{}", input.name);
            if !safe_name(&input.name) {
                return Err("input name must be a portable basename".into());
            }
            total = total
                .checked_add(input.bytes.len())
                .ok_or("source bytes overflow")?;
            if total > 64 * 1024 * 1024 {
                return Err("sprite sources exceed 64 MiB".into());
            }
            if native(&path) && count == 1 {
                native_asset = Some(path.clone());
            } else if input.name.to_ascii_lowercase().ends_with(".png")
                || input.name.to_ascii_lowercase().ends_with(".psd")
            {
                refs.push(json!({"id":format!("image_{i}"),"path":path}));
            } else {
                return Err("stage one .ase/.aseprite or a list of PNG/PSD files".into());
            }
            if media
                .keys()
                .any(|existing: &String| existing.eq_ignore_ascii_case(&path))
            {
                return Err("duplicate source basename".into());
            }
            media.insert(path, input.bytes);
        }
        let (source, metadata, initial) = if let Some(path) = native_asset {
            (
                path.clone(),
                ImportSettings::sidecar_path(&path),
                json!(ImportSettings::default()),
            )
        } else {
            let p = format!("{prefix}/{name}.sprite.json");
            (
                p.clone(),
                p,
                json!({"version":1,"id":name,"name":name,"sources":refs,"layout":{"kind":"images"},"clips":[]}),
            )
        };
        Ok(Self {
            root,
            source,
            metadata,
            baseline: None,
            value: None,
            history: Default::default(),
            verified_sources: None,
            bundle: Some(Bundle {
                prefix,
                media,
                initial,
                installed: false,
            }),
        })
    }
    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn stage_project_files(root: &Path, name: &str, paths: &[String]) -> Result<Self, String> {
        if paths.is_empty() || paths.len() > 256 {
            return Err("stage 1..256 source files".into());
        }
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        let mut files = Vec::new();
        let mut left = 64 * 1024 * 1024;
        for path in paths {
            let bytes = files::read(&root, path, left)?;
            left -= bytes.len();
            let name = path.rsplit('/').next().unwrap_or("").to_owned();
            files.push(SourceFile { name, bytes });
        }
        Self::stage(&root, name, files)
    }
}
impl Bundle {
    fn target(&self, root: &Path) -> Result<PathBuf, String> {
        let parent = root.join("sprites");
        if fs::symlink_metadata(&parent).is_ok_and(|m| m.is_symlink() || !m.is_dir()) {
            return Err("sprites must be a project directory".into());
        }
        fs::create_dir_all(&parent).map_err(|e| e.to_string())?;
        Ok(root.join(&self.prefix))
    }
    fn expected<'a>(
        &'a self,
        metadata: &'a str,
        settings: &'a [u8],
    ) -> impl Iterator<Item = (&'a str, &'a [u8])> {
        self.media
            .iter()
            .map(|(p, b)| (p.as_str(), b.as_slice()))
            .chain(std::iter::once((metadata, settings)))
    }
    fn matches(&self, dir: &Path, metadata: &str, settings: &[u8]) -> Result<bool, String> {
        if fs::symlink_metadata(dir).is_ok_and(|m| m.is_symlink() || !m.is_dir()) {
            return Ok(false);
        }
        let count = fs::read_dir(dir).map_err(|e| e.to_string())?.count();
        if count != self.media.len() + 1 {
            return Ok(false);
        }
        for (path, bytes) in self.expected(metadata, settings) {
            let leaf = Path::new(path)
                .file_name()
                .ok_or("missing asset basename")?;
            let actual = files::read(
                dir,
                leaf.to_str().ok_or("invalid asset basename")?,
                bytes.len(),
            )?;
            if actual != bytes {
                return Ok(false);
            }
        }
        Ok(true)
    }
    pub(super) fn persist(
        &mut self,
        root: &Path,
        metadata: &str,
        old: &Option<Vec<u8>>,
        new: &Option<Vec<u8>>,
    ) -> Result<bool, String> {
        if self.installed && new.is_some() {
            return Ok(false);
        }
        if !self.installed && new.is_none() {
            return Ok(true);
        }
        let target = self.target(root)?;
        let parent = target.parent().ok_or("missing sprite directory")?;
        // A directory rename publishes original media and metadata together, including on Windows.
        let temp = tempfile::Builder::new()
            .prefix(".patina-import-")
            .tempdir_in(parent)
            .map_err(|e| e.to_string())?;
        let staged = temp.path().join("asset");
        if let Some(bytes) = new {
            if fs::symlink_metadata(&target).is_ok() {
                return Err("sprite directory appeared on disk; reopen the existing asset".into());
            }
            fs::create_dir(&staged).map_err(|e| e.to_string())?;
            for (path, data) in self.expected(metadata, bytes) {
                let file = staged.join(
                    Path::new(path)
                        .file_name()
                        .ok_or("missing asset basename")?,
                );
                let mut f = File::create_new(file).map_err(|e| e.to_string())?;
                f.write_all(data)
                    .and_then(|()| f.sync_all())
                    .map_err(|e| e.to_string())?;
            }
            fs::rename(staged, &target).map_err(|e| e.to_string())?;
            self.installed = true;
        } else {
            let settings = old.as_deref().ok_or("no saved bundle metadata")?;
            if !self.matches(&target, metadata, settings)? {
                return Err("the imported folder contains changed or additional files; undo would discard edits".into());
            }
            fs::rename(&target, staged).map_err(|e| e.to_string())?;
            self.installed = false;
        }
        Ok(true)
    }
}
