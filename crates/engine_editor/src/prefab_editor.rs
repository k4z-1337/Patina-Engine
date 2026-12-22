//! Per-tab prefab drafts and reversible component-default edits. Instances resolve these
//! defaults through the shared registry; instance overrides stay attached to their scene.
use crate::StudioState;
use crate::project_files::{OpenTabKind, ProjectItemKind};
use engine_scene::SceneSdkError;
#[cfg(not(target_family = "wasm"))]
use engine_scene::document::Space;
use engine_scene::drafts::{PrefabDraftError, PrefabOp};

impl StudioState {
    /// The path of the prefab the active tab shows, when it is open as a draft.
    pub(crate) fn active_prefab_path(&self) -> Option<String> {
        match self.files.open_tabs.get(self.files.active_tab)? {
            OpenTabKind::AssetPreview {
                rel_path,
                kind: ProjectItemKind::Prefab,
                is_missing: false,
            } if self.prefab_drafts.contains(rel_path) => Some(rel_path.clone()),
            _ => None,
        }
    }

    /// One edit to open prefab `path`, through the edit path MCP's `prefab_edit` uses. One
    /// gesture (`group`) is one undo entry. Returns whether the prefab changed.
    pub(crate) fn edit_prefab(
        &mut self,
        path: &str,
        op: PrefabOp,
        group: Option<u64>,
    ) -> Result<bool, PrefabDraftError> {
        self.prefab_drafts
            .apply(path, None, op, &self.registry, group, false)
            .map(|applied| applied.changed)
    }

    /// Undoes or redoes the active prefab tab's newest edit (`Ctrl+Z`, `Ctrl+Y`): `None` when
    /// no prefab tab is active, `Some(None)` when there is nothing to take back.
    pub(crate) fn prefab_history_step(&mut self, op: PrefabOp) -> Option<Option<String>> {
        let path = self.active_prefab_path()?;
        Some(
            self.edit_prefab(&path, op, None)
                .ok()
                .map(|_| "Edit prefab".to_owned()),
        )
    }

    pub(crate) fn open_prefab_draft(&mut self, path: &str) -> Result<(), SceneSdkError> {
        if self.prefab_drafts.contains(path) {
            return Ok(());
        }
        let entry = self
            .files
            .entries
            .get(path)
            .ok_or_else(|| SceneSdkError::Io(format!("Unknown prefab file {path}")))?;
        let id = entry
            .placeable_prefab
            .clone()
            .unwrap_or_else(|| path.to_owned());
        #[cfg(not(target_family = "wasm"))]
        if let Some(root) = self.files.project_root.clone() {
            let opened = self
                .prefab_drafts
                .open(&root, path, &self.prefabs, &id)
                .map_err(|e| SceneSdkError::Io(e.message))?;
            if let Some(draft) = self.prefab_drafts.get(path)
                && draft.existed_on_disk()
            {
                self.prefabs
                    .register_project_draft(path, draft.saved().clone());
            }
            if opened.recovered {
                // Edits that were unsaved when Studio stopped come back unsaved.
                self.log(
                    crate::state::LogLevel::Warn,
                    format!(
                        "Recovered unsaved edits to prefab `{path}` from its autosave. \
                         Save to keep them, or discard to return to the file on disk."
                    ),
                );
            }
            return Ok(());
        }
        let doc = self
            .prefabs
            .get(&id)
            .ok_or_else(|| SceneSdkError::UnknownPrefab(id.clone()))?;
        self.prefab_drafts.hold(path, doc.clone(), false);
        Ok(())
    }

    /// Saves open prefab `path` through the save MCP's `prefab_edit` uses, then has the map
    /// use its new defaults.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_prefab_draft(&mut self, path: &str) -> Result<(), SceneSdkError> {
        let draft = self
            .prefab_drafts
            .get(path)
            .ok_or_else(|| SceneSdkError::Io(format!("Prefab tab {path} is unavailable")))?;
        if !draft.dirty() {
            return Ok(());
        }
        // The prefab can be byte-identical across a project upgrade, while
        // a newer window already owns a different recovery copy.
        let _generation = self.active_project_read()?;
        let root = self.files.project_root.clone().ok_or_else(|| {
            SceneSdkError::Io("Open a project folder to save prefab edits".into())
        })?;
        let saved = self
            .prefab_drafts
            .save(&root, path, None, &self.registry, false)
            .map_err(|e| SceneSdkError::Io(e.message))?;
        if saved == engine_scene::drafts::prefab::SaveOutcome::Written {
            self.after_prefab_saved(path);
        }
        Ok(())
    }

    /// Adopt the disk version with the same undoable operation as MCP.
    #[cfg(not(target_family = "wasm"))]
    fn reload_prefab_draft(&mut self, path: &str) -> Result<(), SceneSdkError> {
        // Reload can clear the recovery file as well as reading the prefab.
        let _generation = self.active_project_read()?;
        let root =
            self.files.project_root.as_deref().ok_or_else(|| {
                SceneSdkError::Io("Open a project folder to reload a prefab".into())
            })?;
        let applied = self
            .prefab_drafts
            .reload(root, path, None, false)
            .map_err(|e| SceneSdkError::Io(e.message))?;
        if applied.changed {
            self.after_prefab_saved(path);
        }
        Ok(())
    }

    /// Registers saved prefab `path`'s new defaults for the map, and checks the map again.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn after_prefab_saved(&mut self, path: &str) {
        if let Some(draft) = self.prefab_drafts.get(path) {
            self.prefabs
                .register_project_draft(path, draft.saved().clone());
        }
        self.refresh_validation();
    }
}

/// A labelled line of text. Returns the gesture its change belongs to when it changes: typing is
/// one while the box keeps focus.
#[cfg(not(target_family = "wasm"))]
fn text_row(
    ui: &mut egui::Ui,
    label: &str,
    text: &mut String,
    ui_state: &mut crate::ui::StudioUiInteraction,
    studio: &mut StudioState,
) -> Option<u64> {
    let edit = ui
        .horizontal(|ui| {
            ui.label(label);
            ui.text_edit_singleline(text)
        })
        .inner;
    // A prefab gesture edits no map: it is not watched there.
    edit.changed()
        .then(|| ui_state.typing_group(edit.id, &mut || studio.allocate_interaction_group()))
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
        let (undo, redo) = draft.history();
        let dirty = draft.dirty();
        ui.heading(&draft.value().prefab_id);
        ui.horizontal(|ui| {
            if ui
                .add_enabled(dirty, egui::Button::new("Save prefab"))
                .clicked()
            {
                if !studio.has_open_workspace() {
                    studio.pending_unrooted_save =
                        Some(crate::state::UnrootedSaveFollowUp::StayOpen);
                } else {
                    studio.last_error_banner =
                        studio.save_prefab_draft(path).err().map(|e| e.to_string());
                }
            }
            if ui
                .button("Reload")
                .on_hover_text("Read the prefab from disk. Undo restores your edits.")
                .clicked()
            {
                studio.last_error_banner = studio
                    .reload_prefab_draft(path)
                    .err()
                    .map(|e| e.to_string());
            }
            if ui
                .add_enabled(undo > 0, egui::Button::new("Undo"))
                .clicked()
            {
                studio.last_error_banner = studio
                    .edit_prefab(path, PrefabOp::Undo, None)
                    .err()
                    .map(|e| e.to_string());
            }
            if ui
                .add_enabled(redo > 0, egui::Button::new("Redo"))
                .clicked()
            {
                studio.last_error_banner = studio
                    .edit_prefab(path, PrefabOp::Redo, None)
                    .err()
                    .map(|e| e.to_string());
            }
        });
        if let Some(msg) = &studio.last_error_banner {
            ui.colored_label(ui.visuals().error_fg_color, msg);
        }
        // Re-read after history actions. Unchanged controls make no edit. A save or reload can
        // drop the draft in between; the next frame shows that.
        let Some(draft) = studio.prefab_drafts.get(path) else {
            return;
        };
        let value = draft.value().clone();
        let space = value.space().unwrap_or(Space::TwoD);
        // Each control's change is one edit through the shared edit path, made after the
        // controls are drawn.
        let mut edits: Vec<(PrefabOp, Option<u64>)> = Vec::new();
        egui::ScrollArea::vertical().show(ui, |ui| {
            let mut name = value.display_name.clone();
            if let Some(group) = text_row(ui, "Name", &mut name, ui_state, studio) {
                edits.push((PrefabOp::DisplayName(name), Some(group)));
            }
            let mut category = value.category.clone();
            if let Some(group) = text_row(ui, "Category", &mut category, ui_state, studio) {
                edits.push((PrefabOp::Category(category), Some(group)));
            }
            let mut thumbnail = value.thumbnail.clone().unwrap_or_default();
            if let Some(group) = text_row(ui, "Thumbnail", &mut thumbnail, ui_state, studio) {
                let thumbnail = (!thumbnail.is_empty()).then_some(thumbnail);
                edits.push((PrefabOp::Thumbnail(thumbnail), Some(group)));
            }
            for (id, obj) in &value.components {
                ui.push_id((path, id), |ui| {
                    let Some(desc) = studio.registry.get(id).cloned() else {
                        ui.label(format!("{id} (plugin unavailable)"));
                        return;
                    };
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.strong(desc.display_name);
                        let refused = desc.check_remove(space, obj).err();
                        let remove = ui.add_enabled(refused.is_none(), egui::Button::new("Remove"));
                        if remove.clicked() {
                            edits.push((PrefabOp::RemoveComponent(id.clone()), None));
                        }
                        if let Some(e) = refused {
                            remove.on_disabled_hover_text(e.to_string());
                        }
                    });
                    let unset = |name: &str| {
                        (
                            PrefabOp::UnsetField {
                                component: id.clone(),
                                field: name.to_owned(),
                            },
                            None,
                        )
                    };
                    // Why the prefab cannot use the component or a field stored in it.
                    if let Err(e) = desc.check_space(space) {
                        ui.colored_label(ui.visuals().warn_fg_color, e.to_string());
                    } else if let Some(fields) = obj.as_object() {
                        for (name, value) in fields
                            .iter()
                            .filter(|(name, _)| desc.effective_field(space, name).is_none())
                        {
                            ui.horizontal(|ui| {
                                let why = match desc.validate_field_in(space, name, value) {
                                    Err(e) if desc.field(name).is_some() => e.to_string(),
                                    _ => format!("Unknown field {name:?}"),
                                };
                                ui.colored_label(ui.visuals().warn_fg_color, why);
                                if ui.small_button("Unset").clicked() {
                                    edits.push(unset(name));
                                }
                            });
                        }
                    }
                    let mut whole = desc.default_for(space);
                    if let (Some(whole), Some(own)) = (whole.as_object_mut(), obj.as_object()) {
                        whole.extend(own.clone());
                    }
                    for field in desc.fields_in(space).filter(|f| !f.hidden) {
                        let locked = desc.creation_only(space, field.name, Some(obj));
                        ui.push_id(field.name, |ui| {
                            ui.horizontal(|ui| {
                                ui.label(field.label);
                                if let Some(detail) = locked {
                                    let color = ui.visuals().weak_text_color();
                                    crate::ui::draw_creation_only_note(
                                        ui,
                                        field.label,
                                        detail,
                                        color,
                                    );
                                } else if obj.get(field.name).is_some()
                                    && ui.small_button("Unset").clicked()
                                {
                                    edits.push(unset(field.name));
                                }
                            });
                            let current = obj
                                .get(field.name)
                                .cloned()
                                .unwrap_or_else(field.default_value);
                            let changed = crate::ui::render_component_field(
                                ui,
                                space,
                                SceneEntityId(0),
                                &desc,
                                &field,
                                Some(obj),
                                &whole,
                                &current,
                                ui_state,
                                // A prefab gesture edits no map: it is not watched there.
                                &mut || studio.allocate_interaction_group(),
                            );
                            if let Some((v, g)) = changed
                                && field.validate(id, &v).is_ok()
                            {
                                edits.push((
                                    PrefabOp::Field {
                                        component: id.clone(),
                                        field: field.name.to_owned(),
                                        value: v,
                                    },
                                    g,
                                ));
                            }
                        });
                    }
                });
            }
            ui.menu_button("Add component", |ui| {
                for desc in studio.registry.iter() {
                    if !value.components.contains_key(desc.stable_id)
                        && desc.check_add(space).is_ok()
                        && ui.button(desc.display_name).clicked()
                    {
                        edits.push((PrefabOp::AddComponent(desc.stable_id.to_owned()), None));
                        ui.close();
                    }
                }
            });
        });
        for (op, group) in edits {
            if let Err(e) = studio.edit_prefab(path, op, group) {
                studio.last_error_banner = Some(e.to_string());
            }
        }
    });
}

#[cfg(all(test, not(target_family = "wasm")))]
mod tests {
    use super::*;
    use crate::CommandAction;
    use engine_scene::PrefabDocument;
    use serde_json::json;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn value(studio: &StudioState, path: &str) -> engine_scene::PrefabDocument {
        studio.prefab_drafts.get(path).unwrap().value().clone()
    }

    fn set_name(studio: &mut StudioState, path: &str, name: &str) {
        studio
            .edit_prefab(
                path,
                PrefabOp::Field {
                    component: "sample.npc".into(),
                    field: "display_name".into(),
                    value: json!(name),
                },
                None,
            )
            .unwrap();
    }

    fn studio_with_prefab_file(root: &std::path::Path, path: &str) -> StudioState {
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(root.to_owned());
        studio
            .files
            .register_prefab_entry(path, Some("npc.villager".into()));
        studio
    }

    /// The prefab tab shows a stored creation-only field as set at creation: its number does
    /// not drag, and neither it nor its component can be removed. The other field can.
    #[test]
    fn the_prefab_tab_keeps_a_creation_only_field_read_only() {
        use crate::ui::{
            place_browser_tests::Window,
            viewport_tests::{badge, drag_number},
        };
        const PATH: &str = "prefabs/badge.prefab.json";
        let mut studio = StudioState::new_with_sample();
        studio.registry.register(badge());
        let prefab = PrefabDocument::new("game.badge", "Badge", "Game")
            .with_component("game.badge", json!({"team": 71, "rank": 35}));
        studio.prefab_drafts.hold(PATH, prefab.clone(), true);
        let mut window = Window::new(
            |ui, _, studio, state| draw_tab(ui, studio, state, PATH),
            egui::vec2(600.0, 900.0),
        );
        window.wait(&mut studio, 2);
        window.rect_where("note", |_, v, _| v == Some("Team is set at creation"));
        let unsets = window.rects_where(|l, _, _| l == "Unset");
        assert_eq!(unsets.len(), 1, "only Rank's");
        drag_number(&mut window, &mut studio, "71");
        window.click(&mut studio, "Remove");
        assert_eq!(value(&studio, PATH), prefab);
        drag_number(&mut window, &mut studio, "35");
        let badge = value(&studio, PATH).components["game.badge"].clone();
        assert_eq!(badge["team"], 71);
        assert_ne!(badge["rank"], 35, "the same drag edits an editable field");
    }

    /// The tab of a 2D prefab neither adds a component nor shows a field only 3D documents use,
    /// and says why a stored one is not used beside its Unset or Remove.
    #[test]
    fn the_prefab_tab_hides_what_only_3d_uses_and_clears_a_stored_one() {
        use crate::ui::{place_browser_tests::Window, viewport_tests::three_d_only};
        const PATH: &str = "prefabs/wing.prefab.json";
        let mut studio = StudioState::new_with_sample();
        for desc in three_d_only() {
            studio.registry.register(desc);
        }
        let prefab = PrefabDocument::new("game.wing", "Kite prefab", "Game")
            .with_component("game.beacon", json!({"span": 5}))
            .with_component("game.wing", json!({"lift": 2}));
        studio.prefab_drafts.hold(PATH, prefab, true);
        let mut window = Window::new(
            |ui, _, studio, state| draw_tab(ui, studio, state, PATH),
            egui::vec2(700.0, 900.0),
        );
        window.wait(&mut studio, 2);
        let shown = |window: &Window, text: &str| {
            !window
                .rects_where(|l, v, _| l == text || v == Some(text))
                .is_empty()
        };
        let unused = "it is used only in 3d documents, and this one is 2d";
        assert!(shown(
            &window,
            &format!("Invalid edit of `game.beacon`: {unused}")
        ));
        assert!(shown(
            &window,
            &format!("Invalid value for `game.wing.lift`: {unused}")
        ));
        assert!(shown(&window, "Span"), "the field a 2D prefab uses");
        assert!(!shown(&window, "Lift"));
        window.click(&mut studio, "Unset");
        assert_eq!(value(&studio, PATH).components["game.wing"], json!({}));
        for _ in 0..2 {
            window.click(&mut studio, "Remove");
        }
        assert!(value(&studio, PATH).components.is_empty());
        window.click(&mut studio, "Add component");
        window.wait(&mut studio, 1);
        assert!(shown(&window, "Wing"));
        assert!(!shown(&window, "Beacon"));
    }

    /// An invalid creation-only value is not changed by being shown; Apply repairs it once.
    #[test]
    fn the_prefab_tab_repairs_an_invalid_creation_only_value_only_on_apply() {
        use crate::ui::{place_browser_tests::Window, viewport_tests::bounded_badge};
        const PATH: &str = "prefabs/bounded.prefab.json";
        let mut studio = StudioState::new_with_sample();
        studio.registry.register(bounded_badge());
        let prefab = PrefabDocument::new("game.bounded", "Bounded", "Game")
            .with_component("game.bounded", json!({"team": 99, "weight": 0.1234}));
        studio.prefab_drafts.hold(PATH, prefab.clone(), true);
        let mut window = Window::new(
            |ui, _, studio, state| draw_tab(ui, studio, state, PATH),
            egui::vec2(600.0, 900.0),
        );
        window.wait(&mut studio, 3);
        assert_eq!(value(&studio, PATH), prefab);
        window.replace_text(&mut studio, "99", "7");
        assert_eq!(value(&studio, PATH), prefab, "a draft until applied");
        window.click(&mut studio, "Apply Team");
        let team = value(&studio, PATH).components["game.bounded"]["team"].clone();
        assert_eq!(team, 7);
        window.rect_where("note", |_, v, _| v == Some("Team is set at creation"));
        window.rect_where("weight", |_, v, _| v == Some("0.1234"));
    }

    /// Typing in a prefab's Name, Category or Thumbnail is one step to undo for each box.
    #[test]
    fn typing_a_prefabs_own_text_is_one_undo_step_for_each_box() {
        use crate::ui::place_browser_tests::Window;
        const PATH: &str = "prefabs/gate.prefab.json";
        let mut studio = StudioState::new_with_sample();
        let mut prefab = PrefabDocument::new("game.gate", "Badge", "Props");
        prefab.thumbnail = Some("art/a.png".into());
        studio.prefab_drafts.hold(PATH, prefab.clone(), true);
        let mut window = Window::new(
            |ui, _, studio, state| draw_tab(ui, studio, state, PATH),
            egui::vec2(600.0, 900.0),
        );
        window.wait(&mut studio, 2);
        for (steps, shown) in [(1, "Badge"), (2, "Props"), (3, "art/a.png")] {
            window.replace_text(&mut studio, shown, "g");
            for key in ["a", "t", "e"] {
                window.type_text(&mut studio, key);
            }
            let history = studio.prefab_drafts.get(PATH).unwrap().history();
            assert_eq!(history, (steps, 0), "{shown}");
        }
        let typed = value(&studio, PATH);
        assert_eq!(
            (typed.display_name.as_str(), typed.category.as_str()),
            ("gate", "gate")
        );
        assert_eq!(typed.thumbnail.as_deref(), Some("gate"));
        for _ in 0..3 {
            studio.edit_prefab(PATH, PrefabOp::Undo, None).unwrap();
        }
        assert_eq!(value(&studio, PATH), prefab);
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
        set_name(&mut studio, path, "Unsaved default");
        let edited = value(&studio, path);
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
        assert_eq!(value(&next, path), edited);
        assert!(next.is_project_path_dirty(path));
        assert_eq!(fs::read_to_string(&file).unwrap(), on_disk);
        // Discarding returns to the file and forgets the recovery.
        let tab = next.files.active_tab;
        next.force_discard_and_close_tab(tab);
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
        set_name(&mut studio, path, "Changed default");
        let edited = value(&studio, path);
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
        studio
            .edit_prefab(path, PrefabOp::Category("People".into()), None)
            .unwrap();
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
        assert_eq!(value(&studio, path), initial);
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
        set_name(&mut studio, path, "Unsaved default");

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
        next.edit_prefab(path, PrefabOp::Category("People".into()), None)
            .unwrap();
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

    #[test]
    fn stale_project_direct_prefab_reload_preserves_file_recovery_and_undo() {
        crate::state::studio_history_tests::assert_stale_prefab_action(
            StudioState::reload_prefab_draft,
        );
    }

    #[test]
    fn reload_after_a_formatting_conflict_keeps_the_previous_draft_undoable() {
        let dir = tempfile::tempdir().unwrap();
        let path = "prefabs/villager.prefab.json";
        let file = dir.path().join(path);
        let mut studio = studio_with_prefab_file(dir.path(), path);
        let original = villager_with_unknown_keys(&studio, &file);
        studio.open_project_file(path);
        set_name(&mut studio, path, "Mine");
        let mine = value(&studio, path);
        studio.tick_autosave(61.0);
        let sidecar = engine_scene::document::autosave_path_for(&file);
        let recovery = fs::read(&sidecar).unwrap();
        let bytes = serde_json::to_vec(&original).unwrap();
        fs::write(&file, &bytes).unwrap();
        let refused = studio.save_prefab_draft(path).unwrap_err();
        assert!(refused.to_string().contains("changed on disk"));
        assert_eq!(fs::read(&file).unwrap(), bytes);
        assert_eq!(fs::read(&sidecar).unwrap(), recovery);
        studio.reload_prefab_draft(path).unwrap();
        assert!(!sidecar.exists());
        assert!(!studio.is_project_path_dirty(path));
        assert_eq!(fs::read(&file).unwrap(), bytes);
        assert_eq!(
            studio.prefabs.get("npc.villager"),
            Some(&value(&studio, path))
        );
        studio.edit_prefab(path, PrefabOp::Undo, None).unwrap();
        assert_eq!(value(&studio, path), mine);
        studio.save_prefab_draft(path).unwrap();
        assert_eq!(read_json(&file), serde_json::to_value(mine).unwrap());
        assert_eq!(unknown(&read_json(&file)), unknown(&original));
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
        assert_eq!(
            value(&studio, path).components["sample.npc"]["x_mood"],
            0.25
        );
        studio
            .edit_prefab(path, PrefabOp::Category("People".into()), None)
            .unwrap();
        studio.tick_autosave(61.0);
        let sidecar = engine_scene::document::autosave_path_for(&file);
        assert_eq!(
            read_json(&sidecar)["components"]["sample.npc"]["x_mood"],
            0.25
        );
        let refused = studio.save_prefab_draft(path).unwrap_err().to_string();
        assert!(refused.contains("x_mood"), "{refused}");
        assert_eq!(fs::read_to_string(&file).unwrap(), on_disk);
        assert!(sidecar.exists());
        assert!(studio.is_project_path_dirty(path));

        studio
            .edit_prefab(
                path,
                PrefabOp::UnsetField {
                    component: "sample.npc".into(),
                    field: "x_mood".into(),
                },
                None,
            )
            .unwrap();
        studio.edit_prefab(path, PrefabOp::Undo, None).unwrap();
        assert_eq!(
            value(&studio, path).components["sample.npc"]["x_mood"],
            0.25
        );
        studio.edit_prefab(path, PrefabOp::Redo, None).unwrap();
        studio.save_prefab_draft(path).unwrap();
        v["components"]["sample.npc"]
            .as_object_mut()
            .unwrap()
            .remove("x_mood");
        v["category"] = json!("People");
        assert_eq!(read_json(&file), v);
        assert!(!sidecar.exists());
    }
}
