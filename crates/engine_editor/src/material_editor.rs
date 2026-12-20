//! Material files remain independent undoable documents when switching between effects.
use crate::StudioState;
use engine_scene::{
    SceneEntityId,
    command_bus::{SceneEdit, SceneTransaction},
    material::{COMPONENT, MaterialDef, Parameter, Stage, TILE_FILTER, project::discover},
};
use serde_json::{Map, Value, json};
use std::path::{Path, PathBuf};

use engine_scene::drafts::POST_TEMPLATE;
const SURFACE_TEMPLATE: &str = "{\n  \"id\": \"surface_effect\",\n  \"shader\": \"surface.wgsl\",\n  \"stage\": \"surface\",\n  \"blend\": \"replace\",\n  \"vertex_hook\": false,\n  \"uniforms\": []\n}";

/// The Material Editor window. The drafts it edits live in [`StudioState::material_drafts`];
/// the panel keeps only what it is showing.
#[derive(Default)]
pub(super) struct MaterialEditor {
    pub open: bool,
    root: Option<PathBuf>,
    paths: Vec<String>,
    target: String,
    selected: String,
    status: String,
}

fn default_overrides_json(def: &MaterialDef) -> Value {
    let mut map = Map::new();
    for u in &def.uniforms {
        let val = match u.default {
            Parameter::Float(v) => json!(v),
            Parameter::Vec2(v) => json!(v),
            Parameter::Vec4(v) => json!(v),
        };
        map.insert(u.name.clone(), val);
    }
    Value::Object(map)
}

fn format_parameter(param: Parameter) -> String {
    match param {
        Parameter::Float(v) => format!("f32({v})"),
        Parameter::Vec2([x, y]) => format!("vec2({x}, {y})"),
        Parameter::Vec4([x, y, z, w]) => format!("vec4({x}, {y}, {z}, {w})"),
    }
}

fn assign_material_to_entity(
    studio: &mut StudioState,
    id: SceneEntityId,
    material_path: &str,
    def: &MaterialDef,
    populate_defaults: bool,
    attach_tile_filter: bool,
) -> Result<String, String> {
    let mut edits = vec![SceneEdit::Set {
        entity: id,
        component: COMPONENT.to_owned(),
        field: "material".to_owned(),
        value: json!(material_path),
    }];
    if populate_defaults && !def.uniforms.is_empty() {
        edits.push(SceneEdit::Set {
            entity: id,
            component: COMPONENT.to_owned(),
            field: "overrides".to_owned(),
            value: default_overrides_json(def),
        });
    }
    if attach_tile_filter && def.stage == Stage::Surface {
        edits.push(SceneEdit::Set {
            entity: id,
            component: TILE_FILTER.to_owned(),
            field: "tile_id".to_owned(),
            value: json!(-1),
        });
    }
    let tx = SceneTransaction {
        expected_revision: studio.undo.revision(),
        label: "Assign 2D material",
        edits: &edits,
    };
    tx.run(
        &mut studio.doc,
        &mut studio.undo,
        &studio.registry,
        &studio.prefabs,
        false,
    )
    .map_err(|e| e.to_string())?;
    studio.last_error_banner = None;
    studio.refresh_validation();
    Ok(format!("Assigned {material_path} to entity {}.", id.0))
}

impl MaterialEditor {
    // Both validation and applying a revision load the project's shader.
    fn apply_material(
        studio: &mut StudioState,
        root: &Path,
        path: &str,
        preview: bool,
    ) -> Result<(), String> {
        let _generation = studio.active_project_read().map_err(|e| e.to_string())?;
        studio
            .material_drafts
            .get_mut(root, path)
            .ok_or_else(|| format!("Reopen material `{path}` before applying."))?
            .apply(preview)
    }

    fn save_material(studio: &mut StudioState, root: &Path, path: &str) -> Result<(), String> {
        let _generation = studio.active_project_read().map_err(|e| e.to_string())?;
        studio
            .material_drafts
            .get_mut(root, path)
            .ok_or_else(|| format!("Reopen material `{path}` before saving."))?
            .save()
    }

    pub fn show(&mut self, ctx: &egui::Context, studio: &mut StudioState) {
        if !self.open {
            return;
        }
        let Some(root) = studio.files.project_root.clone().or_else(|| {
            studio.scene_path.is_absolute().then(|| {
                crate::script_workspace::ScriptWorkspaceState::project_root_for_scene(
                    &studio.scene_path,
                )
            })
        }) else {
            let mut visible = true;
            egui::Window::new("2D materials")
                .open(&mut visible)
                .default_width(480.)
                .show(ctx, |ui| {
                    ui.label("Create or open a project folder before editing 2D materials.");
                });
            self.open = visible;
            return;
        };
        if self.root.as_ref() != Some(&root) {
            self.root = Some(root.clone());
            self.selected.clear();
            self.target.clear();
            self.refresh(&root);
        }
        let mut visible = true;
        egui::Window::new("2D materials")
            .open(&mut visible)
            .default_width(640.)
            .vscroll(true)
            .show(ctx, |ui| {
                ui.horizontal_wrapped(|ui| {
                    egui::ComboBox::from_id_salt("material_files")
                        .selected_text("Project assets")
                        .show_ui(ui, |ui| {
                            for path in &self.paths {
                                if ui.selectable_label(self.selected == *path, path).clicked() {
                                    self.target = path.clone();
                                }
                            }
                        });
                    if ui.button("Refresh list").clicked() {
                        self.refresh(&root);
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Asset path");
                    ui.text_edit_singleline(&mut self.target);
                    if ui.button("Open / create").clicked() {
                        match studio.material_drafts.open(&root, &self.target) {
                            Ok(_) => {
                                self.selected.clone_from(&self.target);
                                self.status.clear();
                            }
                            Err(e) => self.status = e,
                        }
                    }
                });
                let selected_entity = studio.selected_entity;
                let playing = studio.pie.is_some();
                // Actions that need the project pin or scene wait until the draft borrow ends.
                let mut assign = None;
                let mut apply = None;
                let mut save = false;
                if let Some(draft) = studio.material_drafts.get_mut(&root, &self.selected) {
                    ui.heading(&self.selected);
                    ui.label(format!(
                        "Revision {} · {}",
                        draft.document().revision(),
                        if draft.document().dirty() {
                            "Unsaved"
                        } else {
                            "Saved"
                        }
                    ));
                    if let Some(def) = draft.document().definition() {
                        let stage_label = match def.stage {
                            Stage::Surface => "Sprite / tile surface",
                            Stage::PostLights => "Post (lights)",
                            Stage::PostContactShadows => "Post (contact shadows)",
                            Stage::PostBloom => "Post (bloom)",
                            Stage::PostDepthOfField => "Post (depth of field)",
                            Stage::PostFog => "Post (fog)",
                        };
                        ui.small(format!(
                            "Stage: {stage_label} · Blend: {:?} · Vertex hook: {} · Uniforms: {} · Textures: {}",
                            def.blend,
                            if def.vertex_hook { "yes" } else { "no" },
                            def.uniforms.len(),
                            def.textures.len()
                        ));
                        if !def.uniforms.is_empty() {
                            let summary: Vec<String> = def
                                .uniforms
                                .iter()
                                .map(|u| format!("{} = {}", u.name, format_parameter(u.default)))
                                .collect();
                            ui.small(format!("Defaults: {}", summary.join(", ")));
                        }
                    }
                    ui.horizontal_wrapped(|ui| {
                        if ui.small_button("Surface template").clicked() {
                            draft.load_template(SURFACE_TEMPLATE);
                            self.status =
                                "Loaded sprite/tile surface material template.".to_owned();
                        }
                        if ui.small_button("Post template").clicked() {
                            draft.load_template(POST_TEMPLATE);
                            self.status = "Loaded post-process material template.".to_owned();
                        }
                    });
                    // Typing goes through `set_text`, the same edit every client of the draft uses.
                    let mut text = draft.text().to_owned();
                    if ui
                        .add(
                            egui::TextEdit::multiline(&mut text)
                                .code_editor()
                                .desired_rows(12)
                                .desired_width(f32::INFINITY),
                        )
                        .changed()
                    {
                        draft.set_text(text);
                    }
                    ui.horizontal_wrapped(|ui| {
                        if ui.button("Validate").clicked() {
                            apply = Some(true);
                        }
                        if ui.button("Apply").clicked() {
                            apply = Some(false);
                        }
                        for (label, redo) in [("Undo", false), ("Redo", true)] {
                            if ui.button(label).clicked() {
                                match draft.history(redo) {
                                    Ok(()) => self.status.clear(),
                                    Err(e) => self.status = e,
                                }
                            }
                        }
                        save = ui.button("Save material").clicked();
                        let can_assign =
                            !draft.document().dirty() && draft.document().definition().is_some() && !playing;
                        if let Some(id) = selected_entity {
                            if ui
                                .add_enabled(can_assign, egui::Button::new("Assign to selected entity"))
                                .clicked()
                                && let Some(def) = draft.document().definition().cloned()
                            {
                                assign = Some((id, def, false, false));
                            }
                            if let Some(def) = draft.document().definition().cloned() {
                                if !def.uniforms.is_empty()
                                    && ui
                                        .add_enabled(
                                            can_assign,
                                            egui::Button::new("Assign + default overrides"),
                                        )
                                        .clicked()
                                {
                                    assign = Some((id, def.clone(), true, false));
                                }
                                if def.stage == Stage::Surface
                                    && ui
                                        .add_enabled(
                                            can_assign,
                                            egui::Button::new("Assign + tile surface filter"),
                                        )
                                        .clicked()
                                {
                                    let populate_defaults = !def.uniforms.is_empty();
                                    assign = Some((id, def.clone(), populate_defaults, true));
                                }
                            }
                        }
                    });
                    ui.collapsing("WGSL source", |ui| match draft.source() {
                        Ok(Some(source)) => {
                            ui.monospace(source);
                        }
                        Ok(None) => {
                            ui.label("Apply a definition to view its shader.");
                        }
                        Err(e) => {
                            ui.colored_label(ui.visuals().error_fg_color, e);
                        }
                    });
                }
                if let Some(preview) = apply {
                    self.status = match Self::apply_material(studio, &root, &self.selected, preview) {
                        Ok(()) if preview => "WGSL validated for WebGPU and WebGL2.".into(),
                        Ok(()) => String::new(),
                        Err(e) => e,
                    };
                }
                if save {
                    self.status = Self::save_material(studio, &root, &self.selected)
                        .map(|()| "Material saved.".into())
                        .unwrap_or_else(|e| e);
                }
                if let Some((id, def, populate_defaults, tile_filter)) = assign {
                    self.status = assign_material_to_entity(
                        studio,
                        id,
                        &self.selected,
                        &def,
                        populate_defaults,
                        tile_filter,
                    )
                    .unwrap_or_else(|e| e);
                }
                if !self.status.is_empty() {
                    ui.label(&self.status);
                }
            });
        self.open = visible;
    }
    fn refresh(&mut self, root: &Path) {
        match discover(root) {
            Ok(paths) => {
                self.paths = paths;
                self.status.clear();
            }
            Err(e) => {
                self.paths.clear();
                self.status = e;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::drafts::{MaterialDraft, UnsavedDraft};

    #[test]
    fn stale_project_material_validate_and_apply_keep_pending_text_and_history() {
        use crate::state::studio_history_tests::{
            preview_before_upgrade, upgrade_in_another_window,
        };
        let (project, mut studio) = preview_before_upgrade();
        let root = project.path();
        let path = "river.material.json";
        std::fs::write(
            root.join("water.wgsl"),
            include_str!("../../../testdata/materials/water.wgsl"),
        )
        .unwrap();
        let text = include_str!("../../../testdata/materials/water.material.json");
        studio
            .material_drafts
            .open(root, path)
            .unwrap()
            .set_text(text.into());
        MaterialEditor::apply_material(&mut studio, root, path, true).unwrap();
        let draft = studio.material_drafts.get_mut(root, path).unwrap();
        assert!(draft.edited());
        assert_eq!(draft.document().revision(), 0);
        MaterialEditor::apply_material(&mut studio, root, path, false).unwrap();
        MaterialEditor::save_material(&mut studio, root, path).unwrap();
        upgrade_in_another_window(root);

        let draft = studio.material_drafts.get_mut(root, path).unwrap();
        let revision = draft.document().revision();
        let pending = text.replace("2.0", "3.0");
        draft.set_text(pending.clone());
        for preview in [true, false] {
            let reason =
                MaterialEditor::apply_material(&mut studio, root, path, preview).unwrap_err();
            assert!(reason.contains("upgrade.generation_changed"), "{reason}");
            let draft = studio.material_drafts.get_mut(root, path).unwrap();
            assert!(draft.edited());
            assert_eq!(draft.text(), pending);
            assert_eq!(draft.document().revision(), revision);
        }
        let draft = studio.material_drafts.get_mut(root, path).unwrap();
        draft.reset();
        draft.history(false).unwrap();
        assert_eq!(draft.text(), POST_TEMPLATE);
    }

    #[test]
    fn stale_project_material_save_keeps_pending_text_and_history() {
        use crate::state::studio_history_tests::{
            preview_before_upgrade, upgrade_in_another_window,
        };
        let (project, mut studio) = preview_before_upgrade();
        let root = project.path();
        let path = "river.material.json";
        std::fs::write(
            root.join("water.wgsl"),
            include_str!("../../../testdata/materials/water.wgsl"),
        )
        .unwrap();
        studio.material_drafts.open(root, path).unwrap();
        upgrade_in_another_window(root);
        let draft = studio.material_drafts.get_mut(root, path).unwrap();
        let text = include_str!("../../../testdata/materials/water.material.json");
        draft.set_text(text.into());
        draft.apply(false).unwrap();
        let revision = draft.document().revision();
        let pending = format!("{text}\n");
        draft.set_text(pending.clone());
        let reason = MaterialEditor::save_material(&mut studio, root, path).unwrap_err();
        assert!(reason.contains("upgrade.generation_changed"), "{reason}");
        assert!(!root.join(path).exists());
        let draft = studio.material_drafts.get_mut(root, path).unwrap();
        assert!(draft.edited());
        assert_eq!(draft.text(), pending);
        assert_eq!(draft.document().revision(), revision);
        draft.reset();
        draft.history(false).unwrap();
        assert_eq!(draft.text(), POST_TEMPLATE);
    }

    fn check_pending_material_history(redo: bool, pending: &str) {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(
            temp.path().join("water.wgsl"),
            include_str!("../../../testdata/materials/water.wgsl"),
        )
        .unwrap();
        let mut draft = MaterialDraft::open(temp.path(), "river.material.json").unwrap();
        draft.set_text(include_str!("../../../testdata/materials/water.material.json").into());
        draft.apply(false).unwrap();
        let applied = draft.text().to_owned();
        if redo {
            draft.history(false).unwrap();
        }
        let before = draft.document().inspect();
        let revision = draft.document().revision();
        draft.set_text(pending.into());
        draft.history(redo).unwrap_err();
        assert!(draft.edited());
        assert_eq!(draft.text(), pending);
        assert_eq!(draft.document().inspect(), before);

        // Explicitly dropping the text makes the very same history step available again.
        draft.reset();
        draft.history(redo).unwrap();
        assert_eq!(draft.document().revision(), revision + 1);
        assert_eq!(draft.text(), if redo { &applied } else { POST_TEMPLATE });
        assert!(!draft.edited());
        assert!(!temp.path().join("river.material.json").exists());
    }

    #[test]
    fn pending_material_history_undo_keeps_valid_unapplied_text() {
        let water = include_str!("../../../testdata/materials/water.material.json");
        check_pending_material_history(false, &water.replace("2.0", "3.0"));
    }

    #[test]
    fn pending_material_history_redo_keeps_incomplete_text() {
        check_pending_material_history(true, r#"{"id": "river","#);
    }

    #[test]
    fn an_unsaved_material_blocks_closing_until_the_prompt_saves_it() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(
            temp.path().join("water.wgsl"),
            include_str!("../../../testdata/materials/water.wgsl"),
        )
        .unwrap();
        let root = temp.path().to_path_buf();
        let mut ui = crate::ui::StudioUiInteraction::new();
        let mut studio = crate::StudioState::new_with_sample();
        let text = include_str!("../../../testdata/materials/water.material.json");
        studio
            .material_drafts
            .open(&root, "river.material.json")
            .unwrap()
            .set_text(text.into());
        // The draft is Studio state: it is read with the text the editor shows, no frame drawn.
        assert_eq!(
            studio.unsaved_drafts(),
            [UnsavedDraft::Material {
                path: "river.material.json".into(),
                text: text.into(),
                unapplied: true,
                revision: 0,
            }]
        );
        assert!(!studio.request_close_window(), "closing asks first");
        ui.save_unsaved_drafts(&mut studio).unwrap();
        assert!(root.join("river.material.json").is_file());
        assert!(studio.unsaved_drafts().is_empty());
        studio.modal = None;
        assert!(studio.request_close_window());

        // Applied but unsaved revisions count too, and Discard drops them without writing.
        std::fs::copy(root.join("water.wgsl"), root.join("lake.wgsl")).unwrap();
        let draft = studio
            .material_drafts
            .get_mut(&root, "river.material.json")
            .unwrap();
        let lake = draft.text().replace("water", "lake");
        draft.set_text(lake);
        draft.apply(false).unwrap();
        assert!(!draft.edited());
        assert_eq!(studio.material_drafts.unsaved(), ["river.material.json"]);
        assert!(matches!(
            &studio.unsaved_drafts()[..],
            [UnsavedDraft::Material { unapplied: false, revision: 2, text, .. }] if text.contains("lake")
        ));
        let saved = std::fs::read_to_string(root.join("river.material.json")).unwrap();
        ui.discard_unsaved_drafts(&mut studio);
        assert!(studio.unsaved_drafts().is_empty());
        assert!(!studio.has_any_unsaved_changes());
        assert_eq!(
            std::fs::read_to_string(root.join("river.material.json")).unwrap(),
            saved
        );
    }

    #[test]
    fn material_drafts_stay_per_file_and_per_project() {
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        let mut studio = crate::StudioState::new_with_sample();
        for root in [first.path(), second.path()] {
            studio
                .material_drafts
                .open(root, "a.material.json")
                .unwrap();
        }
        studio
            .material_drafts
            .open(first.path(), "a.material.json")
            .unwrap()
            .set_text("{\"edited\": 1}".into());
        studio
            .material_drafts
            .open(first.path(), "b.material.json")
            .unwrap();
        // Opening another file or project shows that file's own draft; the edit stays put.
        assert_eq!(
            studio
                .material_drafts
                .open(second.path(), "a.material.json")
                .unwrap()
                .text(),
            POST_TEMPLATE
        );
        assert_eq!(
            studio
                .material_drafts
                .get_mut(first.path(), "a.material.json")
                .unwrap()
                .text(),
            "{\"edited\": 1}"
        );
        assert_eq!(studio.material_drafts.unsaved(), ["a.material.json"]);
    }

    #[test]
    fn studio_draft_validates_without_writing_then_can_save_an_undone_creation() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::write(
            temp.path().join("water.wgsl"),
            include_str!("../../../testdata/materials/water.wgsl"),
        )
        .unwrap();
        let mut draft = MaterialDraft::open(temp.path(), "river.material.json").unwrap();
        draft.set_text(include_str!("../../../testdata/materials/water.material.json").into());
        draft.apply(true).unwrap();
        assert!(!temp.path().join("river.material.json").exists());
        assert_eq!(draft.document().revision(), 0);
        draft.save().unwrap();
        assert!(temp.path().join("river.material.json").is_file());
        draft.history(false).unwrap();
        draft.save().unwrap();
        assert!(!temp.path().join("river.material.json").exists());
    }

    #[test]
    fn dye_house_surface_material_assigns_defaults_and_tile_filter_undoably() {
        let temp = tempfile::tempdir().unwrap();
        std::fs::create_dir(temp.path().join("Materials")).unwrap();
        std::fs::write(
            temp.path().join("ink.wgsl"),
            include_str!("../../../testdata/materials/ink.wgsl"),
        )
        .unwrap();
        let mut draft = MaterialDraft::open(temp.path(), "Materials/ink.material.json").unwrap();
        draft.set_text(include_str!("../../../testdata/materials/ink.material.json").into());
        draft.save().unwrap();
        let def = draft.document().definition().unwrap().clone();
        assert_eq!(def.stage, Stage::Surface);
        assert_eq!(def.uniforms.len(), 2);

        let mut studio = StudioState::new_with_sample();
        studio.prefabs.load_project_prefabs(temp.path());
        let entity = studio.selected_entity.expect("selected sample entity");
        assign_material_to_entity(
            &mut studio,
            entity,
            "Materials/ink.material.json",
            &def,
            true,
            true,
        )
        .unwrap();
        let resolved = studio.resolve_effective_components(entity).unwrap();
        assert_eq!(
            resolved[COMPONENT]["material"],
            json!("Materials/ink.material.json")
        );
        assert_eq!(resolved[COMPONENT]["overrides"]["mirror"], json!(0.0));
        assert_eq!(resolved[TILE_FILTER]["tile_id"], json!(-1));

        // Atomic transaction reverts material, uniform overrides, and tile filter in ONE Undo!
        studio.undo().unwrap();
        let reverted = studio.resolve_effective_components(entity).unwrap();
        assert!(!reverted.contains_key(COMPONENT));
        assert!(!reverted.contains_key(TILE_FILTER));
    }
}
