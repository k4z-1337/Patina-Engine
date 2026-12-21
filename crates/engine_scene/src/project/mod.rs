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

/// What a new project's first map starts with. Studio's New project panel and MCP's
/// `project_create` choose from the same values.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProjectStart {
    /// An empty map. Place and Tiles list only the project's own imported assets.
    #[default]
    Empty,
    /// A first game: Studio's blank map with the starter player spawn, ready for Play, with
    /// the built-in starter tiles and characters in Place and Tiles.
    Playable,
}

/// Project paths stay in the host's capability grant. The portable command contains only data.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct EmptyProject {
    pub name: String,
    pub tile_size: u32,
    /// Omitted by older clients, which always made an empty project.
    #[serde(default)]
    pub start: ProjectStart,
}

impl EmptyProject {
    pub fn schema() -> Value {
        json!({"type":"object","properties":{"name":{"type":"string","minLength":1,"maxLength":128},
            "tile_size":{"type":"integer","minimum":1,"maximum":256},
            "start":{"enum":["empty","playable"],"default":"empty"}},
            "required":["name","tile_size"],"additionalProperties":false})
    }

    /// The first map this project gets when it is saved.
    fn first_map(&self) -> SceneDocument {
        match self.start {
            ProjectStart::Empty => SceneDocument::new_template("Main", self.tile_size),
            ProjectStart::Playable => {
                let mut registry = crate::ComponentRegistry::with_engine_defaults();
                let mut prefabs = crate::PrefabRegistry::new();
                crate::starter::register_starter_pack(&mut registry, &mut prefabs);
                crate::starter::maps::blank("Main", self.tile_size, &registry, &prefabs)
            }
        }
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
        let starter = crate::starter::maps::BLANK_TILE_SIZES;
        if self.start == ProjectStart::Playable && !starter.contains(&self.tile_size) {
            return Err(format!(
                "A playable start needs a tile size of {} to {} pixels. Choose a larger tile size or an empty project.",
                starter.start(),
                starter.end()
            ));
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

/// What a creation stages: a new project's first map, a copy of a bundled template, or a
/// built-in starter/recipe sample project.
#[derive(Clone, Debug)]
enum Staged {
    Project(EmptyProject),
    Template(Template),
    Sample {
        sample: crate::starter::maps::Sample,
        scripts: Vec<(&'static str, &'static str)>,
    },
}

/// Manifest-last publication order (`pre_manifest` followed by [`MANIFEST`]).
pub(super) fn manifest_last_files(
    pre_manifest: impl IntoIterator<Item = &'static str>,
) -> Vec<&'static str> {
    let mut files: Vec<&'static str> = pre_manifest.into_iter().collect();
    files.push(MANIFEST);
    files
}

fn sample_published_files(
    sample: crate::starter::maps::Sample,
    scripts: &[(&'static str, &'static str)],
) -> Vec<&'static str> {
    manifest_last_files(
        scripts
            .iter()
            .map(|(path, _)| *path)
            .chain(std::iter::once(sample.scene())),
    )
}

impl Staged {
    fn scene(&self) -> &'static str {
        match self {
            Self::Project(_) => FIRST_SCENE,
            Self::Template(t) => t.scene(),
            Self::Sample { sample, .. } => sample.scene(),
        }
    }

    fn files(&self) -> Vec<&'static str> {
        match self {
            Self::Project(_) => manifest_last_files([FIRST_SCENE]),
            Self::Template(t) => t.published_files(),
            Self::Sample { sample, scripts } => sample_published_files(*sample, scripts),
        }
    }

    fn describe_choice(&self) -> (&'static str, Value) {
        match self {
            Self::Project(p) => ("project", json!(p)),
            Self::Template(t) => ("template", t.describe()),
            Self::Sample { sample, scripts } => ("sample", describe_sample(*sample, scripts)),
        }
    }
}

fn describe_sample(
    sample: crate::starter::maps::Sample,
    scripts: &[(&'static str, &'static str)],
) -> Value {
    json!({
        "sample": sample,
        "title": sample.title(),
        "scene": sample.scene(),
        "tile_size": 32,
        "files": sample_published_files(sample, scripts),
    })
}

/// A fresh project's creation transaction. Preview, apply and undo are memory-only.
/// Persist publishes the initial map (or the template's files) first and the manifest last.
#[derive(Default)]
pub struct ProjectDraft {
    revision: u64,
    active: Option<Staged>,
    undone: Option<Staged>,
    audit: Vec<Value>,
}

impl ProjectDraft {
    pub fn revision(&self) -> u64 {
        self.revision
    }
    /// The creation draft's recorded command audit entries.
    pub fn audit(&self) -> &[Value] {
        &self.audit
    }
    fn inspect_state(
        revision: u64,
        active: Option<&Staged>,
        undone: Option<&Staged>,
        audit: &[Value],
    ) -> Value {
        let mut out = json!({
            "revision": revision.to_string(),
            "project": Value::Null,
            "template": Value::Null,
            "sample": Value::Null,
            "files": active.map(Staged::files).unwrap_or_default(),
            "can_undo": active.is_some(),
            "can_redo": undone.is_some(),
            "scene": active.map_or(FIRST_SCENE, Staged::scene),
            "audit": audit,
        });
        if let Some((key, detail)) = active.map(Staged::describe_choice) {
            out[key] = detail;
        }
        out
    }
    /// The staged creation. `project` is a new project's settings, `template` a template
    /// being copied, and `sample` a built-in starter/recipe project; at most one is set.
    pub fn inspect(&self) -> Value {
        Self::inspect_state(
            self.revision,
            self.active.as_ref(),
            self.undone.as_ref(),
            &self.audit,
        )
    }
    /// The files the currently staged project, template copy, or sample will write on persist,
    /// manifest last.
    pub fn planned_files(&self) -> Option<Vec<&'static str>> {
        self.active.as_ref().map(Staged::files)
    }
    /// The map persist publishes and opens: the staged template's, sample's, or a new project's first.
    pub fn scene(&self) -> &'static str {
        self.active.as_ref().map_or(FIRST_SCENE, Staged::scene)
    }
    /// The staged template, if a copy is staged.
    pub fn template(&self) -> Option<Template> {
        match self.active {
            Some(Staged::Template(t)) => Some(t),
            _ => None,
        }
    }
    /// The staged built-in starter/recipe sample, if one is staged.
    pub fn sample(&self) -> Option<crate::starter::maps::Sample> {
        match self.active {
            Some(Staged::Sample { sample, .. }) => Some(sample),
            _ => None,
        }
    }
    /// The files a staged sample will write on persist, manifest last.
    pub fn sample_files(&self) -> Option<Vec<&'static str>> {
        match &self.active {
            Some(staged @ Staged::Sample { .. }) => Some(staged.files()),
            _ => None,
        }
    }
    /// The settings of a staged or undone new project (not a template copy).
    pub fn project(&self, undone: bool) -> Option<&EmptyProject> {
        match if undone { &self.undone } else { &self.active } {
            Some(Staged::Project(p)) => Some(p),
            _ => None,
        }
    }
    fn check(&self, expected: u64) -> Result<(), String> {
        if expected != self.revision {
            Err("Stale project creation revision.".into())
        } else {
            Ok(())
        }
    }
    /// The revision the next change takes, checked before anything changes: the counter never
    /// wraps (AGENTS.md pointer-width rule 5).
    fn next_revision(&self) -> Result<u64, String> {
        self.revision.checked_add(1).ok_or_else(|| {
            "The project creation draft has used every revision; restart the session.".into()
        })
    }
    fn command_receipt(mut value: Value, dry_run: bool) -> Value {
        value["dry_run"] = json!(dry_run);
        value["tier"] = json!(crate::tier::Tier::Write.as_str());
        value
    }
    fn record(&mut self, revision: u64, actor: &str, command: &str) {
        self.revision = revision;
        if self.audit.len() == 64 {
            self.audit.remove(0);
        }
        self.audit.push(json!({
            "actor": actor,
            "command": command,
            "tier": crate::tier::Tier::Write.as_str(),
            "revision": self.revision.to_string(),
        }));
    }
    fn stage_checked(
        &mut self,
        staged: Staged,
        dry_run: bool,
        actor: &str,
    ) -> Result<Value, String> {
        if self.active.is_some() {
            return Err("Undo the staged creation before replacing it.".into());
        }
        let next = self.next_revision()?;
        if dry_run {
            let (key, detail) = staged.describe_choice();
            let mut preview = json!({
                "revision": self.revision.to_string(),
                "files": staged.files(),
                "scene": staged.scene(),
            });
            preview[key] = detail;
            return Ok(Self::command_receipt(preview, true));
        }
        self.active = Some(staged);
        self.undone = None;
        self.record(next, actor, "project_create");
        Ok(Self::command_receipt(self.inspect(), false))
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
        self.stage_checked(Staged::Project(project), dry_run, actor)
    }
    /// Stage a copy of a bundled template, as [`Self::create`] stages a new project. Persist
    /// writes the template's files unchanged into the chosen folder; the bundled template is
    /// never opened or written.
    pub fn copy_template(
        &mut self,
        expected: u64,
        template: Template,
        dry_run: bool,
        actor: &str,
    ) -> Result<Value, String> {
        self.check(expected)?;
        self.stage_checked(Staged::Template(template), dry_run, actor)
    }
    /// Stage a built-in starter or recipe sample project in a fresh folder, publishing its map,
    /// referenced starter scripts and manifest together when persisted.
    pub fn create_sample(
        &mut self,
        expected: u64,
        sample: crate::starter::maps::Sample,
        scripts: Vec<(&'static str, &'static str)>,
        dry_run: bool,
        actor: &str,
    ) -> Result<Value, String> {
        self.check(expected)?;
        self.stage_checked(Staged::Sample { sample, scripts }, dry_run, actor)
    }
    pub fn history(
        &mut self,
        expected: u64,
        op: ProjectHistory,
        actor: &str,
    ) -> Result<Value, String> {
        self.history_with(expected, op, false, actor)
    }
    /// Preview (`dry_run: true`) or apply (`dry_run: false`) an undo or redo step on the
    /// staged creation draft.
    pub fn history_with(
        &mut self,
        expected: u64,
        op: ProjectHistory,
        dry_run: bool,
        actor: &str,
    ) -> Result<Value, String> {
        self.check(expected)?;
        let next = self.next_revision()?;
        if dry_run {
            let preview = match op {
                ProjectHistory::Undo => {
                    let staged = self.active.as_ref().ok_or("Nothing to undo.")?;
                    Self::inspect_state(self.revision, None, Some(staged), &self.audit)
                }
                ProjectHistory::Redo => {
                    let staged = self.undone.as_ref().ok_or("Nothing to redo.")?;
                    Self::inspect_state(self.revision, Some(staged), None, &self.audit)
                }
            };
            return Ok(Self::command_receipt(preview, true));
        }
        match op {
            ProjectHistory::Undo => {
                self.undone = Some(self.active.take().ok_or("Nothing to undo.")?)
            }
            ProjectHistory::Redo => {
                self.active = Some(self.undone.take().ok_or("Nothing to redo.")?)
            }
        }
        self.record(
            next,
            actor,
            match op {
                ProjectHistory::Undo => "project_undo",
                ProjectHistory::Redo => "project_redo",
            },
        );
        Ok(Self::command_receipt(self.inspect(), false))
    }
    /// Validate a persist step without writing any files or creating folders on disk, returning
    /// the planned files in publication order (manifest last).
    #[doc(hidden)]
    pub fn preview_persist(
        &self,
        expected: u64,
        root: &Path,
    ) -> Result<Vec<&'static str>, engine_upgrade::fs::CreateFailure> {
        self.check(expected).map_err(io::Error::other)?;
        let files = self
            .planned_files()
            .ok_or_else(|| io::Error::other("Stage a project first."))?;
        storage::check_destination(root)?;
        Ok(files)
    }
    /// Save the staged documents in a new or empty directory. Existing project files never get overwritten.
    pub fn persist(&self, expected: u64, root: &Path) -> Result<(), String> {
        self.persist_checked(expected, root)
            .map_err(|e| e.error.to_string())
    }

    /// Like [`Self::persist`], preserving whether a failed publication may have left files.
    #[doc(hidden)]
    pub fn persist_checked(
        &self,
        expected: u64,
        root: &Path,
    ) -> Result<(), engine_upgrade::fs::CreateFailure> {
        self.check(expected).map_err(io::Error::other)?;
        let project = match self.active.as_ref() {
            None => return Err(io::Error::other("Stage a project first.").into()),
            Some(Staged::Template(t)) => {
                return storage::publish_files(root, t.files(), t.manifest());
            }
            Some(Staged::Sample { sample, scripts }) => {
                let mut registry = crate::ComponentRegistry::with_engine_defaults();
                let mut prefabs = crate::PrefabRegistry::new();
                crate::starter::register_starter_pack(&mut registry, &mut prefabs);
                let doc = sample.build(&registry, &prefabs);
                let scene = doc.to_json_pretty().map_err(io::Error::other)?;
                let manifest = serde_json::to_string_pretty(&json!({
                    "name": doc.name,
                    "format_version": crate::upgrade::MANIFEST_FORMAT_VERSION,
                    "default_scene": sample.scene(),
                    "include_sample_assets": true,
                }))
                .map_err(io::Error::other)?;
                let mut files: Vec<(&str, &[u8])> = scripts
                    .iter()
                    .map(|(path, source)| (*path, source.as_bytes()))
                    .collect();
                files.push((sample.scene(), scene.as_bytes()));
                return storage::publish_files(root, &files, manifest.as_bytes());
            }
            Some(Staged::Project(project)) => project,
        };
        let scene = project
            .first_map()
            .to_json_pretty()
            .map_err(io::Error::other)?;
        let samples = project.start == ProjectStart::Playable;
        let manifest = serde_json::to_string_pretty(
            &json!({"name":project.name, "format_version":crate::upgrade::MANIFEST_FORMAT_VERSION,
                "default_scene":FIRST_SCENE, "include_sample_assets":samples}),
        )
        .map_err(io::Error::other)?;
        storage::publish(root, &manifest, &scene)
    }
}

#[derive(Deserialize)]
struct Manifest {
    default_scene: Option<String>,
    include_sample_assets: Option<bool>,
}

/// The manifest as JSON, if the project has one: a regular file of at most 1 MiB.
pub fn read_manifest_value(root: &Path) -> io::Result<Option<Value>> {
    engine_upgrade::fs::with_project_read(root, || read_manifest_bytes(root))
        .map_err(io::Error::other)?
}

fn read_manifest_bytes(root: &Path) -> io::Result<Option<Value>> {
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

fn read_manifest(root: &Path) -> io::Result<Option<Manifest>> {
    let Some(raw) = read_manifest_value(root)? else {
        return Ok(None);
    };
    check_manifest_version(&raw).map_err(io::Error::other)?;
    Ok(Some(serde_json::from_value(raw)?))
}

/// Refuses a manifest from a newer Patina: a `format_version` above
/// [`crate::upgrade::MANIFEST_FORMAT_VERSION`], or one that is not a whole number. Older and
/// current manifests (and ones with no version, from before versions) pass.
pub fn check_manifest_version(manifest: &Value) -> Result<(), String> {
    let current = crate::upgrade::MANIFEST_FORMAT_VERSION;
    match engine_upgrade::version_field(manifest, "format_version", 0) {
        Ok(found) if found <= current => Ok(()),
        Ok(found) => Err(format!(
            "This project was made by a newer Patina (project format {}; this build reads up to {current}). Open it with that Patina or a newer one.",
            manifest
                .get("format_version")
                .map_or_else(|| found.to_string(), Value::to_string)
        )),
        Err(_) => Err(format!(
            "This project's format_version is not a whole number, so no Patina wrote it; this build reads up to {current}. Fix patina.project.json."
        )),
    }
}

/// Refuses to open a project whose manifest a newer Patina wrote ([`check_manifest_version`]).
/// Older projects may have no readable manifest. An unfinished transaction must
/// be recovered before opening even when the caller supplies a map path.
pub fn refuse_newer_project(root: &Path) -> Result<(), crate::SceneSdkError> {
    match read_manifest_value(root) {
        Ok(Some(raw)) => check_manifest_version(&raw).map_err(crate::SceneSdkError::NewerProject),
        Err(e)
            if e.get_ref()
                .is_some_and(|cause| cause.is::<engine_upgrade::fs::UpgradeError>()) =>
        {
            Err(crate::SceneSdkError::Io(e.to_string()))
        }
        _ => Ok(()),
    }
}

/// The manifest a new copy of the Meadowbrook sample gets (Studio's sample project and the
/// distribution's template): the map it opens, the sample catalog it shows, and this build's
/// manifest version. It is what upgrading a Preview 1 Meadowbrook project writes.
pub fn sample_manifest_text() -> String {
    let manifest = json!({"default_scene": "scenes/meadowbrook.scene.json",
        "format_version": crate::upgrade::MANIFEST_FORMAT_VERSION, "include_sample_assets": true});
    engine_upgrade::pretty_json(&manifest).unwrap_or_default()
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
        || !path.to_str().is_some_and(|p| {
            crate::project_path::has_scene_json_suffix(p) && !p.contains('\\') && !p.contains(':')
        })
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

/// Manifest default scene `rel` in the project at `root`, spelled by its plain names alone
/// ([`crate::project_path::plain_rel`]), when a host may open it: named by
/// plain names, as [`manifest_scene`] requires, and a regular file inside the project once links
/// are followed, with its folder, as MCP's session requires before opening a scene. `None`
/// otherwise (outside the project, through a link that leads out, a folder, or no such file),
/// so Studio opens its fallback map, as for a default scene the project lacks. Nothing outside
/// the project is opened; the suffix, backslash and colon rules of [`manifest_scene`] are not
/// applied here.
pub fn default_scene_in(root: &Path, rel: &str) -> Option<PathBuf> {
    // A separator or `.` after the file name names no map. Decided from the text, because
    // the platforms disagree: Windows drops a trailing `.` and opens the file, macOS
    // realpath(3) passes over a trailing separator, and Linux refuses both.
    if matches!(rel.rsplit(['/', '\\']).next(), Some("" | ".")) {
        return None;
    }
    let rel = Path::new(rel);
    if !plain_names(rel) {
        return None;
    }
    let path = root.join(rel);
    let real_root = root.canonicalize().ok()?;
    let real = path.canonicalize().ok()?;
    let folder = path.parent()?.canonicalize().ok()?;
    let inside = real.starts_with(&real_root) && folder.starts_with(&real_root);
    // A regular file as written, and as resolved; opened as Files spells it, so the map is
    // keyed by the name Files lists.
    if !(inside && path.is_file() && real.is_file()) {
        return None;
    }
    Some(root.join(crate::project_path::plain_rel(rel)?))
}

mod storage;
mod template;
pub use storage::{
    LockGuard, UNSAVED_LOCK, WRITER_LOCK, check_destination, exclude_unsaved_work,
    hold_unsaved_lock, take_writer_lock,
};
pub use template::{Template, TemplateFile};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejected_creation_preserves_the_persist_error_and_writes_nothing() {
        let draft = ProjectDraft::default();
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("new");
        for (revision, message) in [
            (0, "Stage a project first."),
            (1, "Stale project creation revision."),
        ] {
            let failure = draft.persist_checked(revision, &root).unwrap_err();
            assert!(!failure.incomplete);
            assert_eq!(failure.error.to_string(), message);
            assert_eq!(draft.persist(revision, &root).unwrap_err(), message);
            assert!(!root.exists());
        }
    }

    /// A separator after the map's file name names no map, on every platform.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_separator_after_the_default_scene_names_no_map() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("scenes")).unwrap();
        std::fs::write(dir.path().join("scenes/a.scene.json"), "{}").unwrap();
        assert_eq!(
            default_scene_in(dir.path(), "scenes/a.scene.json"),
            Some(dir.path().join("scenes/a.scene.json"))
        );
        assert_eq!(
            default_scene_in(dir.path(), "scenes/./a.scene.json"),
            Some(dir.path().join("scenes/a.scene.json")),
            "a `.` between names is skipped"
        );
        for rel in [
            "scenes/a.scene.json/",
            "scenes/a.scene.json/.",
            "scenes/a.scene.json/./",
            "scenes/a.scene.json//",
            "scenes/a.scene.json\\",
            "scenes/a.scene.json\\.",
        ] {
            assert_eq!(default_scene_in(dir.path(), rel), None, "{rel}");
        }
    }

    /// A template copy is the same reviewed command as a new project: previewed, undone and
    /// redone in memory, then published as the template's own bytes, manifest last.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_template_copy_previews_undoes_and_publishes_the_bundled_bytes() {
        for template in Template::ALL {
            let mut draft = ProjectDraft::default();
            let dir = tempfile::tempdir().unwrap();
            let root = dir.path().join("mine");
            let preview = draft.copy_template(0, template, true, "agent").unwrap();
            assert_eq!(preview["dry_run"], true);
            assert_eq!(
                preview["template"]["files"]
                    .as_array()
                    .unwrap()
                    .last()
                    .unwrap(),
                MANIFEST
            );
            assert_eq!(draft.revision(), 0, "a preview changes nothing");
            let staged = draft.copy_template(0, template, false, "agent").unwrap();
            assert_eq!(staged["template"]["template"], template.id());
            assert!(staged["project"].is_null());
            assert_eq!(staged["scene"], template.scene());
            assert_eq!(draft.scene(), template.scene());
            assert_eq!(
                draft
                    .copy_template(1, template, false, "agent")
                    .unwrap_err(),
                "Undo the staged creation before replacing it."
            );
            draft.history(1, ProjectHistory::Undo, "studio").unwrap();
            assert!(draft.template().is_none() && draft.persist(2, &root).is_err());
            assert!(!root.exists(), "nothing is written before persist");
            draft.history(2, ProjectHistory::Redo, "agent").unwrap();
            assert_eq!(draft.template(), Some(template));
            draft.persist(3, &root).unwrap();
            for (rel, bytes) in template.files() {
                assert_eq!(std::fs::read(root.join(rel)).unwrap(), *bytes, "{rel}");
            }
            assert_eq!(
                std::fs::read(root.join(MANIFEST)).unwrap(),
                template.manifest()
            );
            assert_eq!(
                manifest_scene(&root).unwrap().unwrap(),
                PathBuf::from(template.scene())
            );
            crate::SceneDocument::from_json(
                &std::fs::read_to_string(root.join(template.scene())).unwrap(),
            )
            .unwrap();
            let audit = draft.inspect()["audit"].clone();
            let commands: Vec<_> = audit
                .as_array()
                .unwrap()
                .iter()
                .map(|a| a["command"].as_str().unwrap())
                .collect();
            assert_eq!(commands, ["project_create", "project_undo", "project_redo"]);
            assert!(
                draft.persist(3, &root).is_err(),
                "a second copy never overwrites"
            );
        }
    }

    /// A playable start is the same reviewed command as an empty one: previewed, validated,
    /// undone and redone in memory, and published only on persist with the starter catalog.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn a_playable_start_previews_validates_undoes_and_publishes_a_spawn_with_samples() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("First game");
        let project = |tile_size: u32| -> EmptyProject {
            serde_json::from_value(
                json!({"name": "First game", "tile_size": tile_size, "start": "playable"}),
            )
            .unwrap()
        };
        let mut draft = ProjectDraft::default();
        // Unknown starts and starter-incompatible tiles are refused before anything changes.
        assert!(
            serde_json::from_value::<EmptyProject>(
                json!({"name": "x", "tile_size": 16, "start": "platformer"})
            )
            .is_err()
        );
        let small = draft.create(0, project(8), false, "test").unwrap_err();
        assert!(small.contains("16 to 256"), "{small}");
        let preview = draft.create(0, project(32), true, "test").unwrap();
        assert_eq!(preview["dry_run"], true);
        assert_eq!(preview["project"]["start"], "playable");
        assert_eq!(
            (draft.revision(), draft.inspect()["project"].is_null()),
            (0, true)
        );
        draft.create(0, project(32), false, "test").unwrap();
        draft.history(1, ProjectHistory::Undo, "test").unwrap();
        assert!(draft.persist(2, &root).is_err());
        let redone = draft.history(2, ProjectHistory::Redo, "test").unwrap();
        assert_eq!(redone["project"]["start"], "playable");
        assert!(!root.exists());
        draft.persist(3, &root).unwrap();
        assert!(include_sample_assets(&root));
        let doc = crate::SceneDocument::from_json(
            &std::fs::read_to_string(root.join(FIRST_SCENE)).unwrap(),
        )
        .unwrap();
        assert_eq!((doc.name.as_str(), doc.tile_size), ("Main", 32));
        let spawns: Vec<_> = doc
            .entities
            .values()
            .filter(|e| e.prefab.as_deref() == Some("player.spawn"))
            .collect();
        assert_eq!(spawns.len(), 1);
        // An older client's empty project is unchanged.
        let empty: EmptyProject =
            serde_json::from_value(json!({"name": "Empty", "tile_size": 8})).unwrap();
        assert_eq!(empty.start, ProjectStart::Empty);
        assert!(empty.first_map().entities.is_empty());
    }

    /// The creation draft's revision counter refuses its last step rather than wrap, and
    /// changes nothing when it does — both on dry-run previews and committed calls.
    #[test]
    fn the_creation_revision_never_wraps() {
        let mut draft = ProjectDraft {
            revision: u64::MAX,
            ..ProjectDraft::default()
        };
        let project: EmptyProject =
            serde_json::from_value(json!({"name": "Wrap", "tile_size": 16})).unwrap();
        for dry_run in [true, false] {
            let refused = draft
                .create(u64::MAX, project.clone(), dry_run, "test")
                .unwrap_err();
            assert!(refused.contains("every revision"), "{refused}");
            let refused_tpl = draft
                .copy_template(u64::MAX, Template::Meadowbrook, dry_run, "test")
                .unwrap_err();
            assert!(refused_tpl.contains("every revision"), "{refused_tpl}");
            let refused_sample = draft
                .create_sample(
                    u64::MAX,
                    crate::starter::maps::Sample::TrialCourtyard,
                    vec![("behaviors/steward_trial.pscript", "")],
                    dry_run,
                    "test",
                )
                .unwrap_err();
            assert!(
                refused_sample.contains("every revision"),
                "{refused_sample}"
            );
            let refused_undo = draft
                .history_with(u64::MAX, ProjectHistory::Undo, dry_run, "test")
                .unwrap_err();
            assert!(refused_undo.contains("every revision"), "{refused_undo}");
            let refused_redo = draft
                .history_with(u64::MAX, ProjectHistory::Redo, dry_run, "test")
                .unwrap_err();
            assert!(refused_redo.contains("every revision"), "{refused_redo}");
            assert_eq!(draft.revision(), u64::MAX);
            assert!(draft.active.is_none() && draft.undone.is_none() && draft.audit.is_empty());
        }
    }

    #[test]
    fn history_and_persist_dry_runs_preview_without_mutating_draft_or_disk() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("Previewed");
        let mut draft = ProjectDraft::default();
        assert_eq!(
            draft
                .history_with(0, ProjectHistory::Undo, true, "agent")
                .unwrap_err(),
            "Nothing to undo."
        );
        assert_eq!(
            draft
                .preview_persist(0, &root)
                .unwrap_err()
                .error
                .to_string(),
            "Stage a project first."
        );
        let project: EmptyProject =
            serde_json::from_value(json!({"name": "Previewed", "tile_size": 16})).unwrap();
        let created = draft.create(0, project, false, "agent").unwrap();
        assert_eq!(created["tier"], "write");
        assert_eq!(created["dry_run"], false);
        assert_eq!(created["can_undo"], true);
        assert_eq!(created["can_redo"], false);
        assert_eq!(
            created["files"],
            json!(["scenes/main.scene.json", "patina.project.json"])
        );
        assert_eq!(created["audit"][0]["tier"], "write");
        let before = draft.inspect();
        let undo_preview = draft
            .history_with(1, ProjectHistory::Undo, true, "agent")
            .unwrap();
        assert_eq!(undo_preview["dry_run"], true);
        assert_eq!(undo_preview["tier"], "write");
        assert_eq!(undo_preview["revision"], "1");
        assert_eq!(undo_preview["project"], Value::Null);
        assert_eq!(undo_preview["can_undo"], false);
        assert_eq!(undo_preview["can_redo"], true);
        assert_eq!(draft.inspect(), before, "dry_run undo mutates nothing");

        let planned = draft.preview_persist(1, &root).unwrap();
        assert_eq!(planned, vec![FIRST_SCENE, MANIFEST]);
        assert!(!root.exists(), "preview_persist touches zero bytes on disk");

        draft.history(1, ProjectHistory::Undo, "agent").unwrap();
        let before_redo = draft.inspect();
        let redo_preview = draft
            .history_with(2, ProjectHistory::Redo, true, "agent")
            .unwrap();
        assert_eq!(redo_preview["dry_run"], true);
        assert_eq!(redo_preview["tier"], "write");
        assert_eq!(redo_preview["revision"], "2");
        assert_eq!(redo_preview["project"]["name"], "Previewed");
        assert_eq!(redo_preview["can_undo"], true);
        assert_eq!(redo_preview["can_redo"], false);
        assert_eq!(draft.inspect(), before_redo, "dry_run redo mutates nothing");
    }

    #[test]
    fn planned_and_previewed_files_stay_manifest_last_across_project_template_and_sample() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("ManifestLast");

        let mut project_draft = ProjectDraft::default();
        let project: EmptyProject =
            serde_json::from_value(json!({"name": "Plain", "tile_size": 16})).unwrap();
        let project_preview = project_draft
            .create(0, project.clone(), true, "agent")
            .unwrap();
        let project_committed = project_draft.create(0, project, false, "agent").unwrap();
        let project_files = project_draft.planned_files().unwrap();
        assert_eq!(project_files, vec![FIRST_SCENE, MANIFEST]);
        assert_eq!(project_files.last(), Some(&MANIFEST));
        assert_eq!(project_preview["files"], json!(project_files));
        assert_eq!(project_committed["files"], json!(project_files));
        assert_eq!(project_draft.inspect()["files"], json!(project_files));
        assert_eq!(
            project_draft.preview_persist(1, &root).unwrap(),
            project_files
        );
        assert!(!root.exists());

        for template in Template::ALL {
            let mut tpl_draft = ProjectDraft::default();
            let tpl_preview = tpl_draft.copy_template(0, template, true, "agent").unwrap();
            let tpl_committed = tpl_draft
                .copy_template(0, template, false, "agent")
                .unwrap();
            let tpl_files = tpl_draft.planned_files().unwrap();
            assert_eq!(tpl_files.last(), Some(&MANIFEST));
            assert_eq!(tpl_preview["files"], json!(tpl_files));
            assert_eq!(tpl_preview["template"]["files"], json!(tpl_files));
            assert_eq!(tpl_committed["files"], json!(tpl_files));
            assert_eq!(tpl_committed["template"]["files"], json!(tpl_files));
            assert_eq!(tpl_draft.preview_persist(1, &root).unwrap(), tpl_files);
            let undo_preview = tpl_draft
                .history_with(1, ProjectHistory::Undo, true, "agent")
                .unwrap();
            assert_eq!(undo_preview["files"], json!([]));
            assert!(!root.exists());
        }

        let scripts = vec![
            ("behaviors/steward_trial.pscript", "// a"),
            ("behaviors/helper.pscript", "// b"),
        ];
        let mut sample_draft = ProjectDraft::default();
        let sample_preview = sample_draft
            .create_sample(
                0,
                crate::starter::maps::Sample::TrialCourtyard,
                scripts.clone(),
                true,
                "agent",
            )
            .unwrap();
        let sample_committed = sample_draft
            .create_sample(
                0,
                crate::starter::maps::Sample::TrialCourtyard,
                scripts,
                false,
                "agent",
            )
            .unwrap();
        let sample_files = sample_draft.planned_files().unwrap();
        assert_eq!(
            sample_files,
            vec![
                "behaviors/steward_trial.pscript",
                "behaviors/helper.pscript",
                crate::starter::maps::Sample::TrialCourtyard.scene(),
                MANIFEST,
            ]
        );
        assert_eq!(sample_files.last(), Some(&MANIFEST));
        assert_eq!(sample_draft.sample_files().as_ref(), Some(&sample_files));
        assert_eq!(sample_preview["files"], json!(sample_files));
        assert_eq!(sample_preview["sample"]["files"], json!(sample_files));
        assert_eq!(sample_committed["files"], json!(sample_files));
        assert_eq!(sample_committed["sample"]["files"], json!(sample_files));
        assert_eq!(
            sample_draft.preview_persist(1, &root).unwrap(),
            sample_files
        );
        assert!(!root.exists());
    }
}
