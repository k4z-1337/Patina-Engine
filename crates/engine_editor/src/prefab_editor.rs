//! Per-tab prefab drafts and reversible component-default edits. Instances resolve these
//! defaults through the shared registry; instance overrides stay attached to their scene.
use crate::StudioState;
use crate::project_files::{OpenTabKind, ProjectItemKind};
use engine_scene::{PrefabDocument, SceneSdkError};
use std::collections::VecDeque;

pub(crate) struct PrefabDraft {
    pub value: PrefabDocument,
    saved: PrefabDocument,
    #[cfg(not(target_family = "wasm"))]
    existed_on_disk: bool,
    undo: VecDeque<PrefabDocument>,
    redo: Vec<PrefabDocument>,
    last_group: Option<u64>,
    /// The prefab file whose crash-recovery file this draft last wrote.
    #[cfg(not(target_family = "wasm"))]
    recovery: Option<std::path::PathBuf>,
}

impl PrefabDraft {
    fn new(value: PrefabDocument, existed_on_disk: bool) -> Self {
        #[cfg(target_family = "wasm")]
        let _ = existed_on_disk;
        Self {
            saved: value.clone(),
            value,
            #[cfg(not(target_family = "wasm"))]
            existed_on_disk,
            undo: VecDeque::new(),
            redo: Vec::new(),
            last_group: None,
            #[cfg(not(target_family = "wasm"))]
            recovery: None,
        }
    }
    /// Write the unsaved draft as `file`'s crash-recovery file.
    #[cfg(not(target_family = "wasm"))]
    pub fn write_recovery(&mut self, file: &std::path::Path) -> Result<(), String> {
        let text = self.value.to_json_pretty().map_err(|e| e.to_string())?;
        crate::draft_recovery::write(file, text.as_bytes())?;
        self.recovery = Some(file.to_path_buf());
        Ok(())
    }
    /// Remove the crash-recovery file this draft wrote, if any: it was saved, discarded or
    /// moved.
    pub fn forget_recovery(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if let Some(file) = self.recovery.take() {
            crate::draft_recovery::remove(&file);
        }
    }
    #[cfg(not(target_family = "wasm"))]
    pub fn history(&self) -> (usize, usize) {
        (self.undo.len(), self.redo.len())
    }
    pub fn dirty(&self) -> bool {
        self.saved != self.value
    }
    pub fn discard(&mut self) {
        self.forget_recovery();
        self.value.clone_from(&self.saved);
        self.undo.clear();
        self.redo.clear();
        self.last_group = None;
    }
    pub fn edit(&mut self, new: PrefabDocument, group: Option<u64>) {
        if self.value == new {
            return;
        }
        if group.is_none() || self.last_group != group {
            if self.undo.len() == 128 {
                self.undo.pop_front();
            }
            self.undo.push_back(self.value.clone());
        }
        self.value = new;
        self.last_group = group;
        self.redo.clear();
    }
    pub fn undo(&mut self) -> Option<String> {
        let prev = self.undo.pop_back()?;
        self.redo.push(std::mem::replace(&mut self.value, prev));
        self.last_group = None;
        Some("Edit prefab".into())
    }
    pub fn redo(&mut self) -> Option<String> {
        let next = self.redo.pop()?;
        self.undo
            .push_back(std::mem::replace(&mut self.value, next));
        self.last_group = None;
        Some("Edit prefab".into())
    }
}

impl StudioState {
    pub(crate) fn active_prefab_draft(&mut self) -> Option<&mut PrefabDraft> {
        let tab = self.files.open_tabs.get(self.files.active_tab)?;
        match tab {
            OpenTabKind::AssetPreview {
                rel_path,
                kind: ProjectItemKind::Prefab,
                is_missing: false,
            } => self.prefab_drafts.get_mut(rel_path),
            _ => None,
        }
    }

    pub(crate) fn open_prefab_draft(&mut self, path: &str) -> Result<(), SceneSdkError> {
        if self.prefab_drafts.contains_key(path) {
            return Ok(());
        }
        let entry = self
            .files
            .entries
            .get(path)
            .ok_or_else(|| SceneSdkError::Io(format!("Unknown prefab file {path}")))?;
        #[cfg(not(target_family = "wasm"))]
        if let Some(root) = &self.files.project_root {
            let file = root.join(path);
            match std::fs::read_to_string(&file) {
                Ok(data) => {
                    let document = PrefabDocument::from_json(&data)?;
                    self.prefabs.register(document.clone());
                    let mut draft = PrefabDraft::new(document, true);
                    // Edits that were unsaved when Studio stopped come back unsaved.
                    let recovered = crate::draft_recovery::read(&file, &file)
                        .and_then(|text| PrefabDocument::from_json(&text).ok())
                        .filter(|r| r.prefab_id == draft.saved.prefab_id && *r != draft.saved);
                    if let Some(recovered) = recovered {
                        draft.edit(recovered, None);
                        draft.recovery = Some(file);
                        self.log(
                            crate::state::LogLevel::Warn,
                            format!(
                                "Recovered unsaved edits to prefab `{path}` from its autosave. \
                                 Save to keep them, or discard to return to the file on disk."
                            ),
                        );
                    }
                    self.prefab_drafts.insert(path.into(), draft);
                    return Ok(());
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(SceneSdkError::Io(e.to_string())),
            }
        }
        let id = entry.placeable_prefab.as_deref().unwrap_or(path);
        let doc = self
            .prefabs
            .get(id)
            .ok_or_else(|| SceneSdkError::UnknownPrefab(id.into()))?;
        self.prefab_drafts
            .insert(path.into(), PrefabDraft::new(doc.clone(), false));
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_prefab_draft(&mut self, path: &str) -> Result<(), SceneSdkError> {
        let draft = self
            .prefab_drafts
            .get_mut(path)
            .ok_or_else(|| SceneSdkError::Io(format!("Prefab tab {path} is unavailable")))?;
        if !draft.dirty() {
            return Ok(());
        }
        let root = self.files.project_root.as_ref().ok_or_else(|| {
            SceneSdkError::Io("Open a project folder to save prefab edits".into())
        })?;
        let file = root.join(path);
        match std::fs::read_to_string(&file) {
            Ok(raw) if draft.existed_on_disk && PrefabDocument::from_json(&raw)? == draft.saved => {
            }
            Err(e) if !draft.existed_on_disk && e.kind() == std::io::ErrorKind::NotFound => {}
            Ok(_) | Err(_) => {
                return Err(SceneSdkError::Io(format!(
                    "Prefab {path} changed on disk or cannot be read. Reopen it to reload the file."
                )));
            }
        }
        for (id, fields) in &draft.value.components {
            if let Some(desc) = self.registry.get(id) {
                desc.validate_object(fields)?;
            }
        }
        draft.value.save_to_path(&file)?;
        draft.forget_recovery();
        crate::draft_recovery::remove(&file);
        self.prefabs.register(draft.value.clone());
        draft.saved = draft.value.clone();
        draft.existed_on_disk = true;
        draft.last_group = None;
        self.refresh_validation();
        Ok(())
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn draw_tab(
    root: &mut egui::Ui,
    studio: &mut StudioState,
    ui_state: &mut crate::ui::StudioUiInteraction,
    path: &str,
) {
    use engine_scene::SceneEntityId;
    egui::CentralPanel::default().show(root, |ui| {
        let Some(draft) = studio.prefab_drafts.get(path) else {
            ui.label("Prefab could not be loaded");
            return;
        };
        let mut value = draft.value.clone();
        let can_undo = !draft.undo.is_empty();
        let can_redo = !draft.redo.is_empty();
        let dirty = draft.dirty();
        ui.heading(&value.prefab_id);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(dirty, egui::Button::new("Save prefab"))
                .clicked()
            {
                studio.last_error_banner =
                    studio.save_prefab_draft(path).err().map(|e| e.to_string());
            }
            if ui
                .add_enabled(can_undo, egui::Button::new("Undo"))
                .clicked()
                && let Some(draft) = studio.prefab_drafts.get_mut(path)
            {
                draft.undo();
            }
            if ui
                .add_enabled(can_redo, egui::Button::new("Redo"))
                .clicked()
                && let Some(draft) = studio.prefab_drafts.get_mut(path)
            {
                draft.redo();
            }
        });
        if let Some(msg) = &studio.last_error_banner {
            ui.colored_label(ui.visuals().error_fg_color, msg);
        }
        // Re-read after history actions. Unchanged controls never create a history entry. A save
        // or reload can drop the draft in between; the next frame shows that.
        let Some(draft) = studio.prefab_drafts.get(path) else {
            return;
        };
        value.clone_from(&draft.value);
        let mut group = None;
        egui::ScrollArea::vertical().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Name");
                ui.text_edit_singleline(&mut value.display_name);
            });
            ui.horizontal(|ui| {
                ui.label("Category");
                ui.text_edit_singleline(&mut value.category);
            });
            let mut thumbnail = value.thumbnail.clone().unwrap_or_default();
            ui.horizontal(|ui| {
                ui.label("Thumbnail");
                if ui.text_edit_singleline(&mut thumbnail).changed() {
                    value.thumbnail = (!thumbnail.is_empty()).then_some(thumbnail);
                }
            });
            let mut remove = None;
            for (id, obj) in &mut value.components {
                ui.push_id((path, id), |ui| {
                    let Some(desc) = studio.registry.get(id).cloned() else {
                        ui.label(format!("{id} (plugin unavailable)"));
                        return;
                    };
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.strong(desc.display_name);
                        if ui.button("Remove").clicked() {
                            remove = Some(id.clone());
                        }
                    });
                    for field in desc.fields.iter().filter(|f| !f.hidden) {
                        ui.push_id(field.name, |ui| {
                            ui.label(field.label);
                            let current = obj
                                .get(field.name)
                                .cloned()
                                .unwrap_or_else(field.default_value);
                            if let Some((v, g)) = crate::ui::render_field_widget(
                                ui,
                                SceneEntityId(0),
                                id,
                                field,
                                &current,
                                ui_state,
                                &mut || studio.allocate_interaction_group(),
                            ) && field.validate(id, &v).is_ok()
                            {
                                obj[field.name] = v;
                                group = g;
                            }
                        });
                    }
                });
            }
            if let Some(id) = remove {
                value.components.remove(&id);
            }
            ui.menu_button("Add component", |ui| {
                for desc in studio.registry.iter() {
                    if !value.components.contains_key(desc.stable_id)
                        && ui.button(desc.display_name).clicked()
                    {
                        value
                            .components
                            .insert(desc.stable_id.into(), (desc.default_json)());
                        ui.close();
                    }
                }
            });
        });
        if let Some(draft) = studio.prefab_drafts.get_mut(path) {
            draft.edit(value, group);
        }
    });
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::CommandAction;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn studio_with_prefab_file(root: &std::path::Path, path: &str) -> StudioState {
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(root.to_owned());
        studio
            .files
            .register_prefab_entry(path, Some("npc.villager".into()));
        studio
    }

    #[test]
    fn an_unsaved_prefab_draft_is_autosaved_recovered_and_cleared_by_save_or_discard() {
        let dir = tempfile::tempdir().unwrap();
        let path = "prefabs/villager.prefab.json";
        let file = dir.path().join(path);
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        let mut studio = studio_with_prefab_file(dir.path(), path);
        studio
            .prefabs
            .get("npc.villager")
            .unwrap()
            .clone()
            .save_to_path(&file)
            .unwrap();
        studio.open_project_file(path);
        let draft = studio.active_prefab_draft().unwrap();
        let mut edited = draft.value.clone();
        edited.components.get_mut("sample.npc").unwrap()["display_name"] = json!("Unsaved default");
        draft.edit(edited.clone(), None);
        assert!(studio.is_project_path_dirty(path));
        assert!(!studio.undo.is_dirty());
        studio.tick_autosave(61.0);
        let sidecar = engine_scene::document::autosave_path_for(&file);
        let text = fs::read_to_string(&sidecar).expect("a dirty prefab needs a recovery file");
        assert_eq!(PrefabDocument::from_json(&text).unwrap(), edited);

        // Studio stops; the next session gets the edit back, unsaved, file untouched.
        let on_disk = fs::read_to_string(&file).unwrap();
        let mut next = studio_with_prefab_file(dir.path(), path);
        next.open_project_file(path);
        assert_eq!(next.active_prefab_draft().unwrap().value, edited);
        assert!(next.is_project_path_dirty(path));
        assert_eq!(fs::read_to_string(&file).unwrap(), on_disk);
        // Discarding returns to the file and forgets the recovery.
        next.active_prefab_draft().unwrap().discard();
        assert!(!sidecar.exists());

        // Saving clears it too.
        studio.tick_autosave(61.0);
        assert!(sidecar.exists());
        studio.save_prefab_draft(path).unwrap();
        assert!(!sidecar.exists(), "saving clears the prefab recovery file");
        let mut third = studio_with_prefab_file(dir.path(), path);
        third.open_project_file(path);
        assert!(!third.is_project_path_dirty(path));
    }

    /// A prefab recovery copy Studio would not read whole, or reaches through a symlink, is not
    /// offered and is left byte-identical, as is the prefab; a good copy is still offered. The
    /// symlink is Unix only: a link elsewhere needs a privilege a test cannot count on.
    #[test]
    fn a_prefab_recovery_copy_over_the_limit_or_linked_is_not_offered_and_left_alone() {
        let path = "prefabs/villager.prefab.json";
        let edited = |studio: &StudioState| {
            let mut doc = studio.prefabs.get("npc.villager").unwrap().clone();
            doc.components.get_mut("sample.npc").unwrap()["display_name"] = json!("Unsaved");
            doc
        };
        for case in [
            "over the limit",
            #[cfg(unix)]
            "a symlink",
            "good",
        ] {
            let dir = tempfile::tempdir().unwrap();
            let file = dir.path().join(path);
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            let studio = studio_with_prefab_file(dir.path(), path);
            studio
                .prefabs
                .get("npc.villager")
                .unwrap()
                .clone()
                .save_to_path(&file)
                .unwrap();
            let draft = edited(&studio).to_json_pretty().unwrap();
            let copy = engine_scene::document::autosave_path_for(&file);
            match case {
                "over the limit" => crate::draft_recovery::over_limit_copy(&copy, &draft),
                #[cfg(unix)]
                "a symlink" => {
                    let real = dir.path().join("real.json");
                    fs::write(&real, &draft).unwrap();
                    std::os::unix::fs::symlink(real, &copy).unwrap();
                }
                "good" => fs::write(&copy, &draft).unwrap(),
                _ => unreachable!("{case}"),
            }
            let (prefab, kept) = (fs::read(&file).unwrap(), fs::read(&copy).unwrap());
            let mut next = studio_with_prefab_file(dir.path(), path);
            next.open_project_file(path);
            assert_eq!(next.is_project_path_dirty(path), case == "good", "{case}");
            assert_eq!(
                fs::read(&file).unwrap(),
                prefab,
                "{case}: the prefab is untouched"
            );
            assert_eq!(
                fs::read(&copy).unwrap(),
                kept,
                "{case}: the copy is untouched"
            );
            assert_eq!(copy.is_symlink(), case == "a symlink", "{case}");
        }
    }

    #[test]
    fn editable_tab_saves_defaults_and_preserves_instance_overrides_and_conflicting_disk_edits() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!(
                "studio-prefab-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
        fs::create_dir_all(&dir).unwrap();
        let mut studio = StudioState::new_with_sample();
        let id = "npc.villager";
        let initial = studio.prefabs.get(id).unwrap().clone();
        let path = "prefabs/villager.prefab.json";
        let file = dir.join(path);
        initial.save_to_path(&file).unwrap();
        studio.files.project_root = Some(dir.clone());
        studio.files.register_prefab_entry(path, Some(id.into()));
        let a = studio.place_prefab_at(id, glam::Vec2::ZERO).unwrap();
        let b = studio.place_prefab_at(id, glam::Vec2::new(4., 9.)).unwrap();
        studio
            .set_entity_property(
                b,
                "sample.npc",
                "display_name",
                json!("Instance override"),
                None,
            )
            .unwrap();
        studio.open_project_file(path);
        let tab = studio.files.active_tab;
        let draft = studio.active_prefab_draft().unwrap();
        let mut edited = draft.value.clone();
        edited.components.get_mut("sample.npc").unwrap()["display_name"] = json!("Changed default");
        draft.edit(edited.clone(), None);
        assert!(studio.is_project_path_dirty(path));
        let renamed = studio.rename_project_file(path, "resident").unwrap();
        assert_eq!(renamed, "prefabs/resident.prefab.json");
        assert!(studio.is_project_path_dirty(&renamed));
        assert_eq!(studio.document_history_counts(), (1, 0));
        studio.undo_file_operation().unwrap();
        assert!(studio.is_project_path_dirty(path));
        studio.undo().unwrap();
        assert!(!studio.is_project_path_dirty(path));
        studio.redo().unwrap();
        studio.activate_open_tab(0);
        studio.activate_open_tab(tab);
        studio.request_close_tab(tab);
        assert_eq!(studio.files.pending_close_dirty_tab, Some(tab));
        studio.confirm_save_and_close_tab(tab).unwrap();
        assert!(!studio.is_project_path_dirty(path));
        assert_eq!(
            PrefabDocument::from_json(&fs::read_to_string(&file).unwrap()).unwrap(),
            edited
        );
        for (entity, name) in [(a, "Changed default"), (b, "Instance override")] {
            assert_eq!(
                studio
                    .doc
                    .get_effective_property(
                        entity,
                        "sample.npc",
                        "display_name",
                        &studio.registry,
                        &studio.prefabs
                    )
                    .unwrap(),
                Some(json!(name))
            );
        }
        studio.open_project_file(path);
        let draft = studio.active_prefab_draft().unwrap();
        let mut changed = draft.value.clone();
        changed.category = "People".into();
        draft.edit(changed, None);
        initial.save_to_path(&file).unwrap();
        studio.execute_command_action(CommandAction::SaveScene);
        assert!(
            studio
                .last_error_banner
                .as_ref()
                .unwrap()
                .contains("changed on disk")
        );
        assert!(studio.is_project_path_dirty(path));
        let tab = studio.files.active_tab;
        studio.force_discard_and_close_tab(tab);
        studio.open_project_file(path);
        assert_eq!(studio.active_prefab_draft().unwrap().value, initial);
        assert_eq!(studio.prefabs.get(id), Some(&initial));
        fs::remove_dir_all(dir).unwrap();
    }

    /// The villager prefab on disk with keys this Patina does not know on the document and as a
    /// whole component.
    fn villager_with_unknown_keys(
        studio: &StudioState,
        file: &std::path::Path,
    ) -> serde_json::Value {
        let mut v = serde_json::to_value(studio.prefabs.get("npc.villager").unwrap()).unwrap();
        v["x_tool"] = json!({"made_by": "prefab-kit", "rev": [1, 2]});
        v["x_count"] = json!(12345678901234567890u64);
        v["components"]["x.custom"] = json!({"v": 1});
        fs::create_dir_all(file.parent().unwrap()).unwrap();
        fs::write(file, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        v
    }

    fn unknown(v: &serde_json::Value) -> serde_json::Value {
        json!([v["x_tool"], v["x_count"], v["components"]["x.custom"]])
    }

    fn read_json(file: &std::path::Path) -> serde_json::Value {
        serde_json::from_str(&fs::read_to_string(file).unwrap()).unwrap()
    }

    #[test]
    fn a_prefab_draft_save_autosave_and_recovery_keep_unknown_keys() {
        let dir = tempfile::tempdir().unwrap();
        let path = "prefabs/villager.prefab.json";
        let file = dir.path().join(path);
        let mut studio = studio_with_prefab_file(dir.path(), path);
        let original = villager_with_unknown_keys(&studio, &file);
        studio.open_project_file(path);
        let draft = studio.active_prefab_draft().unwrap();
        let mut edited = draft.value.clone();
        edited.components.get_mut("sample.npc").unwrap()["display_name"] = json!("Unsaved default");
        draft.edit(edited, None);

        // The recovery file carries the keys, and recovering it then saving keeps them.
        studio.tick_autosave(61.0);
        let sidecar = engine_scene::document::autosave_path_for(&file);
        assert_eq!(unknown(&read_json(&sidecar)), unknown(&original));
        let mut next = studio_with_prefab_file(dir.path(), path);
        next.open_project_file(path);
        assert!(
            next.is_project_path_dirty(path),
            "the recovery matched the prefab"
        );
        next.save_prefab_draft(path).unwrap();
        assert!(!sidecar.exists(), "saving clears the prefab recovery file");
        let saved = read_json(&file);
        assert_eq!(unknown(&saved), unknown(&original));
        assert_eq!(
            saved["components"]["sample.npc"]["display_name"],
            "Unsaved default"
        );

        // A second edit and save in the same session passes the external-change check and
        // keeps them too; a further load and save writes the same bytes.
        let draft = next.active_prefab_draft().unwrap();
        let mut renamed = draft.value.clone();
        renamed.category = "People".into();
        draft.edit(renamed, None);
        next.save_prefab_draft(path).unwrap();
        let text = fs::read_to_string(&file).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert_eq!(saved["category"], "People");
        assert_eq!(unknown(&saved), unknown(&original));
        let mut third = studio_with_prefab_file(dir.path(), path);
        third.open_project_file(path);
        assert!(!third.is_project_path_dirty(path));
        PrefabDocument::from_json(&text)
            .unwrap()
            .save_to_path(&file)
            .unwrap();
        assert_eq!(fs::read_to_string(&file).unwrap(), text);
    }

    /// A field Patina does not know inside a component it does know is refused on save by the
    /// component's validation, as before: the save stops with the field named, and the file,
    /// the recovery file and the unsaved draft are left as they were. Nothing is dropped.
    #[test]
    fn a_prefab_with_an_unknown_field_in_a_known_component_is_refused_not_trimmed() {
        let dir = tempfile::tempdir().unwrap();
        let path = "prefabs/villager.prefab.json";
        let file = dir.path().join(path);
        let mut studio = studio_with_prefab_file(dir.path(), path);
        let mut v = villager_with_unknown_keys(&studio, &file);
        v["components"]["sample.npc"]["x_mood"] = json!(0.25);
        fs::write(&file, serde_json::to_string_pretty(&v).unwrap()).unwrap();
        let on_disk = fs::read_to_string(&file).unwrap();
        studio.open_project_file(path);
        let draft = studio.active_prefab_draft().unwrap();
        assert_eq!(draft.value.components["sample.npc"]["x_mood"], 0.25);
        let mut edited = draft.value.clone();
        edited.category = "People".into();
        draft.edit(edited, None);
        studio.tick_autosave(61.0);
        let sidecar = engine_scene::document::autosave_path_for(&file);
        assert_eq!(
            read_json(&sidecar)["components"]["sample.npc"]["x_mood"],
            0.25
        );
        assert!(matches!(
            studio.save_prefab_draft(path),
            Err(SceneSdkError::UnknownField { ref field, .. }) if field == "x_mood"
        ));
        assert_eq!(fs::read_to_string(&file).unwrap(), on_disk);
        assert!(sidecar.exists());
        assert!(studio.is_project_path_dirty(path));
    }
}
