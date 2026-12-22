//! Revisioned material authoring, shared by Studio and the native stdio host.
use super::{MaterialInstance2d, material_path};
use crate::{ComponentRegistry, EditorCommand, PrefabRegistry, SceneSdkError, UndoStack};
use engine_material::MaterialDef;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{
    any::Any,
    fs,
    io::{Read, Write},
    path::{Path, PathBuf},
};

const MAX_SOURCE: u64 = 1024 * 1024;
fn read_text(path: &Path) -> Result<String, String> {
    let mut text = String::new();
    fs::File::open(path)
        .and_then(|f| f.take(MAX_SOURCE + 1).read_to_string(&mut text))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if u64::try_from(text.len()).unwrap_or(u64::MAX) > MAX_SOURCE {
        return Err(format!("{} exceeds 1 MiB", path.display()));
    }
    Ok(text)
}
fn resolved(root: &Path, relative: &str, create: bool) -> Result<PathBuf, String> {
    if !engine_material::logical_path(relative) {
        return Err(format!("invalid project-relative asset path {relative:?}"));
    }
    let path = root.join(relative);
    let parent = path
        .parent()
        .ok_or("expected an asset directory")?
        .canonicalize()
        .map_err(|e| format!("{relative}: {e}"))?;
    if !parent.starts_with(root) {
        return Err(format!("asset directory outside the project: {relative}"));
    }
    match fs::symlink_metadata(&path) {
        Ok(meta) => {
            if create && meta.file_type().is_symlink() {
                return Err(format!(
                    "a writable material must be a regular project file: {relative}"
                ));
            }
            let real = path
                .canonicalize()
                .map_err(|e| format!("{relative}: {e}"))?;
            if !real.starts_with(root) || !real.is_file() {
                return Err(format!("expected a file inside the project: {relative}"));
            }
            Ok(real)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound && create => {
            Ok(parent.join(path.file_name().ok_or("missing asset name")?))
        }
        Err(e) => Err(format!("{relative}: {e}")),
    }
}
fn load_definition(root: &Path, path: &str) -> Result<MaterialDef, String> {
    if !material_path(path) {
        return Err("expected a project-relative .material.json".into());
    }
    let file = resolved(root, path, false)?;
    MaterialDef::from_file_json(read_text(&file)?.as_bytes()).map_err(|e| format!("{path}: {e}"))
}
fn read_hook(root: &Path, logical: &str) -> Result<String, String> {
    let path = resolved(root, logical, false)?;
    if !logical.ends_with(".wgsl") || path.extension().and_then(|s| s.to_str()) != Some("wgsl") {
        return Err(format!(
            "expected a project-relative WGSL source file: {logical}"
        ));
    }
    read_text(&path)
}

fn validate_source(root: &Path, def: &MaterialDef) -> Result<String, String> {
    def.validate()?;
    let shader = read_hook(root, &def.shader)?;
    for tex in &def.textures {
        resolved(root, &tex.path, false)?;
    }
    def.validate_hook(&shader)
        .map_err(|e| format!("{} ({}): {e}", def.id, def.shader))?;
    def.validate_webgl2_hook(&shader)
        .map_err(|e| format!("{} ({}), WebGL2: {e}", def.id, def.shader))?;
    Ok(shader)
}
pub fn validate_in_project(instance: &MaterialInstance2d, root: &Path) -> Result<(), String> {
    if instance.material.is_empty() {
        return if instance.overrides.is_empty() {
            Ok(())
        } else {
            Err("assign a material before adding overrides".into())
        };
    }
    let root = root.canonicalize().map_err(|e| e.to_string())?;
    let def = load_definition(&root, &instance.material)?;
    instance.parameters(&def)?;
    Ok(())
}
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", deny_unknown_fields)]
pub enum MaterialEdit {
    #[serde(rename = "material.replace")]
    Replace { definition: MaterialDef },
}
struct Replace {
    old: Option<MaterialDef>,
    new: Option<MaterialDef>,
}
impl EditorCommand<Option<MaterialDef>> for Replace {
    fn label(&self) -> &str {
        "Edit material definition"
    }
    fn apply(
        &mut self,
        d: &mut Option<MaterialDef>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if d != &self.old {
            return Err(SceneSdkError::Io("material document changed".into()));
        }
        d.clone_from(&self.new);
        Ok(())
    }
    fn undo(
        &mut self,
        d: &mut Option<MaterialDef>,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        if d != &self.new {
            return Err(SceneSdkError::Io("material document changed".into()));
        }
        d.clone_from(&self.old);
        Ok(())
    }
    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}
pub struct ProjectMaterial {
    root: PathBuf,
    relative: String,
    path: PathBuf,
    baseline: Option<String>,
    def: Option<MaterialDef>,
    history: UndoStack<Option<MaterialDef>>,
}
impl ProjectMaterial {
    /// A missing final filename starts an empty in-memory document. Its parent must exist.
    pub fn open(root: &Path, relative: &str) -> Result<Self, String> {
        if !material_path(relative) {
            return Err("expected a project-relative .material.json filename".into());
        }
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        let path = resolved(&root, relative, true)?;
        let baseline = if path.exists() {
            Some(read_text(&path)?)
        } else {
            None
        };
        let def = baseline
            .as_deref()
            .map(|text| MaterialDef::from_file_json(text.as_bytes()))
            .transpose()
            .map_err(|e| format!("{relative}: {e}"))?;
        Ok(Self {
            root,
            relative: relative.into(),
            path,
            baseline,
            def,
            history: UndoStack::new(),
        })
    }
    pub fn relative(&self) -> &str {
        &self.relative
    }
    pub fn revision(&self) -> u64 {
        self.history.revision()
    }
    pub fn dirty(&self) -> bool {
        self.history.is_dirty()
    }
    pub fn definition(&self) -> Option<&MaterialDef> {
        self.def.as_ref()
    }
    pub fn source(&self) -> Result<Option<String>, String> {
        self.def
            .as_ref()
            .map(|def| read_hook(&self.root, &def.shader))
            .transpose()
    }
    pub fn inspect(&self) -> Value {
        serde_json::json!({"path":self.relative,"revision":self.revision().to_string(),"dirty":self.dirty(),"definition":self.def,"undo_count":self.history.undo_len(),"redo_count":self.history.redo_len()})
    }
    fn require(&self, revision: u64) -> Result<(), String> {
        if self.revision() != revision {
            return Err(format!(
                "stale material revision {revision}; current revision is {}",
                self.revision()
            ));
        }
        Ok(())
    }
    pub fn edit(
        &mut self,
        revision: u64,
        edit: MaterialEdit,
        dry_run: bool,
    ) -> Result<Value, String> {
        self.require(revision)?;
        let MaterialEdit::Replace { definition } = edit;
        validate_source(&self.root, &definition)?;
        let changes = serde_json::json!({"before":self.def,"after":definition});
        if !dry_run && self.def.as_ref() != Some(&definition) {
            let cmd = Replace {
                old: self.def.clone(),
                new: Some(definition),
            };
            self.history
                .execute(
                    &mut self.def,
                    &ComponentRegistry::new(),
                    &PrefabRegistry::new(),
                    cmd,
                )
                .map_err(|e| e.to_string())?;
        }
        Ok(changes)
    }
    pub fn history(&mut self, revision: u64, redo: bool) -> Result<(), String> {
        self.require(revision)?;
        let registry = ComponentRegistry::new();
        let prefabs = PrefabRegistry::new();
        let result = if redo {
            self.history.redo(&mut self.def, &registry, &prefabs)
        } else {
            self.history.undo(&mut self.def, &registry, &prefabs)
        };
        result
            .map_err(|e| e.to_string())?
            .ok_or("empty material history")?;
        Ok(())
    }
    pub fn save(&mut self, revision: u64) -> Result<(), String> {
        self.require(revision)?;
        if let Some(def) = &self.def {
            validate_source(&self.root, def)?;
        }
        // Studio and stdio may each have opened this file before the other editor saved it.
        let lock_path = self.root.join(".patina-material.lock");
        if fs::symlink_metadata(&lock_path).is_ok_and(|m| !m.file_type().is_file()) {
            return Err("material lock must be a regular file".into());
        }
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .map_err(|e| e.to_string())?;
        lock.lock().map_err(|e| e.to_string())?;
        let path = resolved(&self.root, &self.relative, true)?;
        let disk = if path.exists() {
            Some(read_text(&path)?)
        } else {
            None
        };
        if self.path != path || self.baseline != disk {
            return Err("material changed on disk; reopen before saving".into());
        }
        let Some(def) = self.def.as_ref() else {
            // Only undo of this session's creation can transition a persisted file to None.
            if self.baseline.is_some() {
                fs::remove_file(&path).map_err(|e| e.to_string())?;
                self.baseline = None;
            }
            self.history.mark_saved();
            return Ok(());
        };
        // An unedited file is left as it is: saving never rewrites a material the session did
        // not change (an older file is upgraded only by the project upgrade).
        if !self.dirty() && self.baseline.is_some() {
            return Ok(());
        }
        let text = def.file_json()?;
        if self.baseline.as_ref() != Some(&text) {
            crate::document::write_replacement(&self.path, |f| f.write_all(text.as_bytes()))
                .map_err(|e| e.to_string())?;
            self.baseline = Some(text);
        }
        self.history.mark_saved();
        Ok(())
    }
}

/// Reconstruct only edited material instances, then check the completed atomic batch.
/// Assigning a new asset and replacing its previous overrides works in either edit order.
pub(crate) fn validate_bindings(
    doc: &crate::SceneDocument,
    edits: &[crate::command_bus::SceneEdit],
    registry: &ComponentRegistry,
    prefabs: &PrefabRegistry,
) -> Result<(), (u32, SceneSdkError)> {
    use crate::command_bus::SceneEdit;
    use std::collections::BTreeMap;
    let Some(root) = &prefabs.project_root else {
        return Ok(());
    };
    // The edit itself is refused in 3D, which has no use for the component.
    if doc.require_2d().is_err() {
        return Ok(());
    }
    let mut changed = BTreeMap::new();
    for (index, edit) in edits.iter().enumerate() {
        let index = u32::try_from(index).expect("bounded scene transaction");
        match edit {
            SceneEdit::SpawnEntity { components, .. } => {
                if let Some(raw_mat) = components.get(super::COMPONENT) {
                    let instance: MaterialInstance2d = serde_json::from_value(raw_mat.clone())
                        .map_err(|e| {
                            (
                                index,
                                SceneSdkError::ValidationFailed {
                                    component: super::COMPONENT.into(),
                                    field: "material".into(),
                                    reason: e.to_string(),
                                },
                            )
                        })?;
                    validate_in_project(&instance, root).map_err(|reason| {
                        (
                            index,
                            SceneSdkError::ValidationFailed {
                                component: super::COMPONENT.into(),
                                field: "material".into(),
                                reason,
                            },
                        )
                    })?;
                }
                continue;
            }
            SceneEdit::DeleteEntity { entity } => {
                changed.remove(entity);
                continue;
            }
            SceneEdit::DeleteEntities { entities } => {
                for entity in entities {
                    changed.remove(entity);
                }
                continue;
            }
            SceneEdit::RemoveComponent { entity, component } if component == super::COMPONENT => {
                changed.remove(entity);
                continue;
            }
            SceneEdit::Set {
                entity,
                component,
                field,
                value,
            } if component == super::COMPONENT => {
                let record = doc
                    .entity(*entity)
                    .ok_or((index, SceneSdkError::UnknownEntity(entity.0)))?;
                let entry = match changed.entry(*entity) {
                    std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
                    std::collections::btree_map::Entry::Vacant(e) => {
                        let components = record
                            .resolve_components(registry, prefabs)
                            .map_err(|err| (index, err))?;
                        e.insert((
                            index,
                            field.as_str(),
                            components
                                .get(component)
                                .cloned()
                                .unwrap_or_else(|| serde_json::json!({})),
                        ))
                    }
                };
                entry.0 = index;
                entry.1 = field;
                let map = entry.2.as_object_mut().ok_or_else(|| {
                    (
                        index,
                        SceneSdkError::ValidationFailed {
                            component: component.clone(),
                            field: field.clone(),
                            reason: "stored material binding is not an object".into(),
                        },
                    )
                })?;
                map.insert(field.clone(), value.clone());
            }
            _ => continue,
        }
    }
    for (_, (index, field, value)) in changed {
        let result = serde_json::from_value::<MaterialInstance2d>(value)
            .map_err(|e| e.to_string())
            .and_then(|b| validate_in_project(&b, root));
        result.map_err(|reason| {
            (
                index,
                SceneSdkError::ValidationFailed {
                    component: super::COMPONENT.into(),
                    field: field.into(),
                    reason,
                },
            )
        })?;
    }
    Ok(())
}

/// Discover project-root material files and nested files in Materials/ and Assets/.
/// Symlinks are skipped, and the result is sorted by its portable logical path.
pub fn discover(root: &Path) -> Result<Vec<String>, String> {
    let mut dirs = vec![root.to_owned()];
    let mut files = Vec::new();
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).map_err(|e| e.to_string())? {
            let entry = entry.map_err(|e| e.to_string())?;
            let path = entry.path();
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if kind.is_dir()
                && (dir != root
                    || ["assets", "materials"]
                        .iter()
                        .any(|n| entry.file_name().eq_ignore_ascii_case(n)))
            {
                dirs.push(path);
            } else if kind.is_file() {
                let relative = path
                    .strip_prefix(root)
                    .map_err(|e| e.to_string())?
                    .to_string_lossy()
                    .replace('\\', "/");
                if material_path(&relative) {
                    files.push(relative);
                }
            }
        }
    }
    files.sort();
    Ok(files)
}

#[cfg(test)]
mod tests {
    use super::{MaterialEdit, ProjectMaterial};
    use std::fs;

    const PREVIEW: &str = "../../testdata/upgrade/preview1/materials";

    fn preview_water() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(PREVIEW);
        for f in ["water.material.json", "water.wgsl"] {
            fs::copy(src.join(f), dir.path().join(f)).unwrap();
        }
        dir
    }

    /// A Preview 1 material (no version) opens; saving it unedited writes nothing, and saving
    /// an edit writes the current version first.
    #[test]
    fn an_unversioned_material_is_rewritten_only_when_edited() {
        let dir = preview_water();
        let path = dir.path().join("water.material.json");
        let before = fs::read_to_string(&path).unwrap();
        let mut m = ProjectMaterial::open(dir.path(), "water.material.json").unwrap();
        m.save(m.revision()).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), before);

        let mut def = m.definition().unwrap().clone();
        def.uniforms[0].default = engine_material::Parameter::Float(3.0);
        m.edit(
            m.revision(),
            MaterialEdit::Replace {
                definition: def.clone(),
            },
            false,
        )
        .unwrap();
        m.save(m.revision()).unwrap();
        let saved = fs::read_to_string(&path).unwrap();
        assert!(
            saved.starts_with("{\n  \"version\": 1,\n  \"id\": \"water\""),
            "{saved}"
        );
        let read = engine_material::MaterialDef::from_file_json(saved.as_bytes()).unwrap();
        assert_eq!(read, def);
        assert!(
            !m.inspect()["definition"]
                .as_object()
                .unwrap()
                .contains_key("version")
        );
    }

    /// A material from a newer Patina is refused plainly and never rewritten.
    #[test]
    fn a_newer_material_is_refused() {
        let dir = preview_water();
        let path = dir.path().join("water.material.json");
        let newer = fs::read_to_string(&path)
            .unwrap()
            .replacen('{', "{\n  \"version\": 2,", 1);
        fs::write(&path, &newer).unwrap();
        let err = ProjectMaterial::open(dir.path(), "water.material.json")
            .err()
            .unwrap();
        assert!(err.contains("newer Patina (material version 2"), "{err}");
        assert_eq!(fs::read_to_string(&path).unwrap(), newer);
    }
}
