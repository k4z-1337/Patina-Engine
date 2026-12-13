//! Shared authoring command for a project's first manifest and map.
use super::SceneDocument;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    fs, io,
    path::{Path, PathBuf},
};

pub const MANIFEST: &str = "patina.project.json";
pub const FIRST_SCENE: &str = "scenes/main.scene.json";

/// Project paths stay in the host's capability grant. The portable command contains only data.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmptyProject {
    pub name: String,
    pub tile_size: u32,
}

impl EmptyProject {
    pub fn schema() -> Value {
        json!({"type":"object","properties":{"name":{"type":"string","minLength":1,"maxLength":128},
            "tile_size":{"type":"integer","minimum":1,"maximum":256}},
            "required":["name","tile_size"],"additionalProperties":false})
    }

    fn validate(&self) -> Result<(), String> {
        if self.name.trim().is_empty()
            || self.name.chars().count() > 128
            || self.name.chars().any(char::is_control)
        {
            return Err("Use a project name of 1 to 128 printable characters.".into());
        }
        if !(1..=256).contains(&self.tile_size) {
            return Err("Tile size must be 1 to 256 pixels.".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ProjectHistory {
    Undo,
    Redo,
}

/// A fresh project's creation transaction. Preview, apply and undo are memory-only.
/// Persist publishes the initial map first and the manifest last.
#[derive(Default)]
pub struct ProjectDraft {
    revision: u64,
    active: Option<EmptyProject>,
    undone: Option<EmptyProject>,
    audit: Vec<Value>,
}

impl ProjectDraft {
    pub fn revision(&self) -> u64 {
        self.revision
    }
    pub fn inspect(&self) -> Value {
        json!({"revision": self.revision.to_string(), "project": self.active,
            "can_redo": self.undone.is_some(), "scene": FIRST_SCENE, "audit": self.audit})
    }
    fn check(&self, expected: u64) -> Result<(), String> {
        if expected != self.revision {
            Err("Stale project creation revision.".into())
        } else {
            Ok(())
        }
    }
    fn record(&mut self, actor: &str, command: &str) {
        self.revision += 1;
        if self.audit.len() == 64 {
            self.audit.remove(0);
        }
        self.audit
            .push(json!({"actor":actor,"command":command,"revision":self.revision.to_string()}));
    }
    pub fn create(
        &mut self,
        expected: u64,
        project: EmptyProject,
        dry_run: bool,
        actor: &str,
    ) -> Result<Value, String> {
        self.check(expected)?;
        project.validate()?;
        if self.active.is_some() {
            return Err("Undo the staged creation before replacing it.".into());
        }
        if dry_run {
            return Ok(
                json!({"revision":self.revision.to_string(),"project":project,"scene":FIRST_SCENE,"dry_run":true}),
            );
        }
        self.active = Some(project);
        self.undone = None;
        self.record(actor, "project_create");
        Ok(self.inspect())
    }
    pub fn history(
        &mut self,
        expected: u64,
        op: ProjectHistory,
        actor: &str,
    ) -> Result<Value, String> {
        self.check(expected)?;
        match op {
            ProjectHistory::Undo => {
                self.undone = Some(self.active.take().ok_or("Nothing to undo.")?)
            }
            ProjectHistory::Redo => {
                self.active = Some(self.undone.take().ok_or("Nothing to redo.")?)
            }
        }
        self.record(
            actor,
            match op {
                ProjectHistory::Undo => "project_undo",
                ProjectHistory::Redo => "project_redo",
            },
        );
        Ok(self.inspect())
    }
    /// Save the staged documents in a new or empty directory. Existing project files never get overwritten.
    pub fn persist(&self, expected: u64, root: &Path) -> Result<(), String> {
        self.check(expected)?;
        let project = self.active.as_ref().ok_or("Stage a project first.")?;
        let scene = SceneDocument::new_template("Main", project.tile_size)
            .to_json_pretty()
            .map_err(|e| e.to_string())?;
        let manifest = serde_json::to_string_pretty(
            &json!({"name":project.name, "default_scene":FIRST_SCENE, "include_sample_assets":false}),
        )
        .map_err(|e| e.to_string())?;
        storage::publish(root, &manifest, &scene).map_err(|e| e.to_string())
    }
}

#[derive(Deserialize)]
struct Manifest {
    default_scene: Option<String>,
    include_sample_assets: Option<bool>,
}

fn read_manifest(root: &Path) -> io::Result<Option<Manifest>> {
    use std::io::Read;
    let p = root.join(MANIFEST);
    let meta = match fs::symlink_metadata(&p) {
        Ok(v) => v,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e),
    };
    if !meta.file_type().is_file() {
        return Err(io::Error::other("Project manifest must be a regular file."));
    }
    let mut data = Vec::new();
    fs::File::open(p)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut data)?;
    if data.len() > 1024 * 1024 {
        return Err(io::Error::other("Project manifest exceeds 1 MiB."));
    }
    Ok(Some(serde_json::from_slice(&data)?))
}

/// Older Studio projects provide the built-in sample catalog by default. A fresh empty
/// project opts out, so its Place and Files panes contain only its own imported assets.
pub fn include_sample_assets(root: &Path) -> bool {
    read_manifest(root)
        .ok()
        .flatten()
        .and_then(|m| m.include_sample_assets)
        .unwrap_or(true)
}

/// Find the entry point written by Studio or another authoring host. The host validates the
/// selected scene again (including symlink confinement) before opening it.
pub fn manifest_scene(root: &Path) -> io::Result<Option<PathBuf>> {
    let Some(m) = read_manifest(root)? else {
        return Ok(None);
    };
    let path = PathBuf::from(m.default_scene.ok_or_else(|| {
        io::Error::other("Project manifest has no default_scene. Supply --scene.")
    })?);
    if !plain_names(&path)
        || !path
            .to_str()
            .is_some_and(|p| p.ends_with(".scene.json") && !p.contains('\\') && !p.contains(':'))
    {
        return Err(io::Error::other("Invalid project default_scene path."));
    }
    Ok(Some(path))
}

/// Whether `path` is only plain names: no root, drive, `.` or `..` (an empty segment, or a `.`
/// between names, is no name and is skipped).
fn plain_names(path: &Path) -> bool {
    path.components()
        .all(|c| matches!(c, std::path::Component::Normal(_)))
}

/// Manifest default scene `rel` in the project at `root`, when a host may open it: named by
/// plain names, as [`manifest_scene`] requires, and a regular file inside the project once links
/// are followed, with its folder, as MCP's session requires before opening a scene. `None`
/// otherwise (outside the project, through a link that leads out, a folder, or no such file),
/// so Studio opens its fallback map, as for a default scene the project lacks. Nothing outside
/// the project is opened; the suffix, backslash and colon rules of [`manifest_scene`] are not
/// applied here.
pub fn default_scene_in(root: &Path, rel: &str) -> Option<PathBuf> {
    let rel = Path::new(rel);
    if !plain_names(rel) {
        return None;
    }
    let path = root.join(rel);
    let real_root = root.canonicalize().ok()?;
    let real = path.canonicalize().ok()?;
    let folder = path.parent()?.canonicalize().ok()?;
    let inside = real.starts_with(&real_root) && folder.starts_with(&real_root);
    (inside && real.is_file()).then_some(path)
}

mod storage;
pub use storage::check_destination;
