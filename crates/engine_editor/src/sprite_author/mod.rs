//! Project sprite import, reimport, frame picking, hitboxes and preview for the Studio drop wizard.
mod clips;
mod hitboxes;
mod layout;
use crate::StudioState;
use engine_scene::{
    command_bus::SceneTransaction,
    sprite_source::{SpriteSource, asset_path, native},
};
use engine_sprite::project::{Preview, SourceFile, SpriteDocument, SpriteDraft, SpriteDrafts};
use serde_json::Value;
use std::{
    collections::BTreeMap,
    fs::File,
    io::Read,
    path::{Path, PathBuf},
};

const MAX_DROP_BYTES: u64 = 64 << 20;

/// Read one extra byte to distinguish EOF at the combined limit from a
/// truncated source. Only a complete source consumes the remaining budget.
fn read_dropped_source(source: impl Read, remaining: &mut u64) -> Result<Vec<u8>, String> {
    let limit = remaining
        .checked_add(1)
        .ok_or("sprite drop read limit overflow")?;
    let mut bytes = Vec::new();
    source
        .take(limit)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    let size = u64::try_from(bytes.len()).map_err(|_| "sprite source byte count overflow")?;
    *remaining = remaining.checked_sub(size).ok_or("drop exceeds 64 MiB")?;
    Ok(bytes)
}

/// What the panel shows for one sprite source: cached textures, playback and the pick and
/// hitbox editors. The source's draft itself lives in [`StudioState::sprite_drafts`].
struct View {
    textures: BTreeMap<usize, egui::TextureHandle>,
    textures_epoch: u64,
    playback_epoch: u64,
    clip: usize,
    play_ms: f64,
    playing: bool,
    picks: clips::Picks,
    hitboxes: hitboxes::HitboxEditor,
    json: String,
}
impl View {
    fn new(d: &SpriteDraft) -> Self {
        Self {
            textures: Default::default(),
            textures_epoch: d.textures_epoch(),
            playback_epoch: d.playback_epoch(),
            clip: 0,
            play_ms: 0.,
            playing: true,
            picks: Default::default(),
            hitboxes: Default::default(),
            json: String::new(),
        }
    }
    /// Drop cached textures and restart playback when the draft's preview says so.
    fn sync(&mut self, d: &SpriteDraft) {
        if self.textures_epoch != d.textures_epoch() {
            self.textures_epoch = d.textures_epoch();
            self.textures.clear();
        }
        if self.playback_epoch != d.playback_epoch() {
            self.playback_epoch = d.playback_epoch();
            self.play_ms = 0.;
        }
    }
    fn texture(
        &mut self,
        d: &SpriteDraft,
        ctx: &egui::Context,
        page: usize,
    ) -> Option<&egui::TextureHandle> {
        self.sync(d);
        let image = d.preview()?.pages.get(page)?;
        Some(self.textures.entry(page).or_insert_with(|| {
            ctx.load_texture(
                format!("sprite-import-{}-{page}", d.document().source()),
                egui::ColorImage::from_rgba_unmultiplied(
                    [image.width as usize, image.height as usize],
                    &image.rgba8,
                ),
                egui::TextureOptions::NEAREST,
            )
        }))
    }
    fn draw_frame(&mut self, d: &mut SpriteDraft, ui: &mut egui::Ui, dt: f32) -> Option<String> {
        self.sync(d);
        let preview = d.preview()?;
        if preview.clips.is_empty() {
            return None;
        }
        self.clip = self.clip.min(preview.clips.len() - 1);
        let mut clip = self.clip;
        egui::ComboBox::from_label("Animation preview")
            .selected_text(clip_label(&preview.clips[clip]))
            .show_ui(ui, |ui| {
                for (i, c) in preview.clips.iter().enumerate() {
                    ui.selectable_value(&mut clip, i, clip_label(c));
                }
            });
        if clip != self.clip {
            self.clip = clip;
            self.play_ms = 0.;
        }
        let clip_info = preview.clips[self.clip].clone();
        let playback = preview.playback(self.clip)?;
        let frame_count = playback.step_count().max(1);
        ui.horizontal(|ui| {
            if ui
                .button(if self.playing {
                    "Pause animation"
                } else {
                    "Play animation"
                })
                .clicked()
            {
                self.playing = !self.playing;
            }
            if ui.button("Prev frame").clicked() {
                self.playing = false;
                let step = playback.step_at(self.play_ms as u64);
                let prev = if step == 0 { frame_count - 1 } else { step - 1 };
                self.play_ms = playback.step_start_ms(prev) as f64;
            }
            if ui.button("Next frame").clicked() {
                self.playing = false;
                let step = playback.step_at(self.play_ms as u64);
                let next = (step + 1) % frame_count;
                self.play_ms = playback.step_start_ms(next) as f64;
            }
        });
        if self.playing {
            self.play_ms += f64::from(dt.clamp(0., 0.25)) * 1000.;
            ui.ctx()
                .request_repaint_after(std::time::Duration::from_millis(16));
        }
        let i = playback.at(self.play_ms as u64);
        let frame = preview.frames[i].clone();
        let [x, y, w, h]: [u32; 4] =
            serde_json::from_value(frame["rect"].clone()).unwrap_or_default();
        let source_size: [u32; 2] =
            serde_json::from_value(frame["source_size"].clone()).unwrap_or([w.max(1), h.max(1)]);
        let trim_offset: [f32; 2] =
            serde_json::from_value(frame["trim_offset"].clone()).unwrap_or([0.0, 0.0]);
        let pivot: [f32; 2] = serde_json::from_value(frame["pivot"].clone()).unwrap_or([0.0, 0.0]);
        let frame_id = frame["id"].as_str().unwrap_or("").to_owned();
        let clip_id = clip_info["id"].as_str().unwrap_or("").to_owned();
        let page = frame["page"].as_u64().unwrap_or_default() as usize;
        ui.label(format!(
            "{frame_id} · {} ms · {} × {} px",
            frame["duration_ms"].as_u64().unwrap_or(100),
            w,
            h
        ));
        let tex = self.texture(d, ui.ctx(), page)?.clone();
        let size = tex.size_vec2();
        let uv = egui::Rect::from_min_max(
            egui::pos2(x as f32 / size.x, y as f32 / size.y),
            egui::pos2((x + w) as f32 / size.x, (y + h) as f32 / size.y),
        );
        let view = hitboxes::FrameView {
            frame_id: &frame_id,
            clip_id: &clip_id,
            texture: &tex,
            uv,
            rect: [x, y, w, h],
            source_size,
            trim_offset,
            pivot,
        };
        let canvas_edit = self.hitboxes.draw_canvas(ui, d.definition(), &view);
        let panel_edit =
            self.hitboxes
                .draw_controls(ui, d.definition(), &frame_id, &clip_id, source_size);
        if let Some(edit) = canvas_edit.or(panel_edit) {
            return d.commit_hitbox_edit(edit).err();
        }
        None
    }
}
fn clip_label(c: &Value) -> String {
    format!(
        "{} · {}",
        c["sheet"].as_str().unwrap_or(""),
        c["name"].as_str().unwrap_or("")
    )
}
#[derive(Default)]
pub(super) struct Panel {
    views: BTreeMap<(PathBuf, String), View>,
    selected: Option<(PathBuf, String)>,
    pub(super) position: [f32; 2],
    tile_frame: u32,
    tile_view: Option<Value>,
    target: String,
    status: String,
}
impl Panel {
    /// Forget what the panel showed for sources whose drafts were dropped (Discard), so they
    /// reopen as saved.
    pub(super) fn forget_dropped(&mut self, drafts: &SpriteDrafts) {
        self.views
            .retain(|(root, source), _| drafts.contains(root, source));
        if self
            .selected
            .as_ref()
            .is_some_and(|(root, source)| !drafts.contains(root, source))
        {
            self.selected = None;
        }
    }
    fn select(
        &mut self,
        drafts: &mut SpriteDrafts,
        root: &Path,
        doc: SpriteDocument,
    ) -> Result<(), String> {
        let key = (root.to_owned(), doc.source().to_owned());
        let d = drafts.insert(root, doc);
        let view = self
            .views
            .entry(key.clone())
            .or_insert_with(|| View::new(d));
        let result = if d.preview().is_none() && d.definition() != &Value::Null {
            d.apply(true)
        } else {
            Ok(())
        };
        view.sync(d);
        result?;
        self.tile_view = None;
        self.tile_frame = 0;
        self.target = key.1.clone();
        self.selected = Some(key);
        Ok(())
    }
    pub(super) fn drop_files(
        &mut self,
        drafts: &mut SpriteDrafts,
        root: &Path,
        paths: &[PathBuf],
    ) -> Result<(), String> {
        if paths.is_empty() || paths.len() > 256 {
            return Err("drop 1..256 sprite sources".into());
        }
        let root = root.canonicalize().map_err(|e| e.to_string())?;
        if paths.len() == 1
            && let Ok(inside) = paths[0]
                .canonicalize()
                .map_err(|e| e.to_string())?
                .strip_prefix(&root)
        {
            let logical = inside.to_string_lossy().replace('\\', "/");
            if asset_path(&logical) {
                return self.select(drafts, &root, SpriteDocument::open(&root, &logical)?);
            }
        }
        let mut files = Vec::new();
        let mut left = MAX_DROP_BYTES;
        for path in paths {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or("source filename is not UTF-8")?
                .to_owned();
            let source = File::open(path).map_err(|e| e.to_string())?;
            let bytes = read_dropped_source(source, &mut left)?;
            files.push(SourceFile { name, bytes });
        }
        let id = paths[0]
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or("invalid sprite name")?
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect::<String>();
        let doc = SpriteDocument::stage(&root, &id, files)?;
        self.select(drafts, &root, doc)
    }
    pub(super) fn error(&mut self, error: String) {
        self.status = error;
    }
    pub(super) fn draw(&mut self, ui: &mut egui::Ui, studio: &mut StudioState, dt: f32) {
        let Some(project) = studio.files.project_root.as_ref() else {
            ui.label("Open a project folder to import a sprite.");
            return;
        };
        let root = match project.canonicalize() {
            Ok(root) => root,
            Err(e) => {
                let reason = if e.kind() == std::io::ErrorKind::NotFound {
                    crate::project_upgrade::missing_project(project)
                } else {
                    format!("Cannot open project `{}`: {e}", project.display())
                };
                ui.colored_label(ui.visuals().error_fg_color, reason);
                return;
            }
        };
        ui.label("Drop a native Aseprite file, a layered PSD file, a PNG sheet, or an ordered set of PNG/PSD frames.");
        ui.horizontal(|ui| {
            ui.label("Project asset");
            ui.text_edit_singleline(&mut self.target);
            if ui.button("Open sprite").clicked() {
                let result = SpriteDocument::open(&root, &self.target)
                    .and_then(|doc| self.select(&mut studio.sprite_drafts, &root, doc));
                self.status = result.err().unwrap_or_default();
            }
        });
        // The selected source's draft is taken out of Studio's state for the frame, so the
        // panel can place and bind through `studio` while editing it, and put back after.
        if let Some(key) = self.selected.clone()
            && key.0 == root
            && let Some(mut draft) = studio.sprite_drafts.take(&key.0, &key.1)
        {
            let d = &mut draft;
            let v = self
                .views
                .entry(key.clone())
                .or_insert_with(|| View::new(d));
            ui.label(d.document().source());
            for warning in d.preview().into_iter().flat_map(Preview::webgl2_warnings) {
                ui.colored_label(egui::Color32::from_rgb(230, 170, 60), warning);
            }
            let native_source = native(d.document().source());
            let (definition, preview) = d.definition_and_preview();
            if native_source {
                layout::native(ui, definition, preview);
            } else {
                layout::png(ui, definition, preview);
                v.picks.draw(ui, definition, preview);
            }
            ui.collapsing("Import JSON", |ui| {
                if ui.button("Load current settings as JSON").clicked() {
                    v.json = serde_json::to_string_pretty(d.definition()).unwrap_or_default();
                }
                ui.text_edit_multiline(&mut v.json);
                if ui.button("Use these settings").clicked() {
                    match serde_json::from_str(&v.json) {
                        Ok(value) => *d.definition_mut() = value,
                        Err(e) => self.status = e.to_string(),
                    }
                }
            });
            ui.horizontal_wrapped(|ui| {
                if ui.button("Preview import").clicked() {
                    self.status = d.apply(true).err().unwrap_or_default();
                }
                if ui.button("Apply settings").clicked() {
                    self.status = apply_settings(studio, d)
                        .map(|()| "Changes applied".to_owned())
                        .unwrap_or_else(|e| e);
                }
                if ui.button("Save sprite").clicked() {
                    self.status = save_sprite(studio, d, |_| Ok(()))
                        .map(|()| format!("Saved {}", d.document().source()))
                        .unwrap_or_else(|e| e);
                }
                for (button, redo) in [("Undo import", false), ("Redo import", true)] {
                    if ui.button(button).clicked() {
                        self.status = d.undo_redo(redo).err().unwrap_or_default();
                    }
                }
                if ui.button("Reimport source").clicked() {
                    self.status = d.apply(true).err().unwrap_or_default();
                }
            });
            if let Some(err) = v.draw_frame(d, ui, dt) {
                self.status = err;
            }
            ui.horizontal(|ui| {
                ui.label("Canvas position");
                ui.add(egui::DragValue::new(&mut self.position[0]).prefix("X "));
                ui.add(egui::DragValue::new(&mut self.position[1]).prefix("Y "));
            });
            if let Some(clip) = d.preview().and_then(|p| p.clips.get(v.clip)).cloned()
                && ui
                    .add_enabled(
                        studio.pie.is_none(),
                        egui::Button::new("Save and place sprite on canvas"),
                    )
                    .clicked()
            {
                let sprite = SpriteSource {
                    source: d.document().source().into(),
                    sheet: clip["sheet"].as_str().unwrap_or_default().into(),
                    clip: clip["id"].as_str().unwrap_or_default().into(),
                };
                self.status = save_sprite(studio, d, |studio| {
                    let edit = engine_sprite::project::place_sprite(&root, self.position, sprite)?;
                    place(studio, edit)
                })
                .map(|id| format!("Placed sprite {}", id.0))
                .unwrap_or_else(|e| e);
            }
            if d.preview()
                .and_then(|p| p.native.as_ref())
                .and_then(|v| v["tilesets"].as_array())
                .is_some_and(|v| !v.is_empty())
            {
                let hidden = d.definition()["include_hidden"].as_bool().unwrap_or(false);
                ui.collapsing("Tile Set import", |ui| {
                    ui.add(egui::DragValue::new(&mut self.tile_frame).prefix("Frame "));
                    if ui.button("Inspect tile layers").clicked() {
                        match d.tilemap(self.tile_frame, hidden, 0, 1) {
                            Ok(v) => self.tile_view = Some(v),
                            Err(e) => {
                                self.tile_view = None;
                                self.status = e;
                            }
                        }
                    }
                    if let Some(v) = &self.tile_view
                        && v["frame"] == self.tile_frame
                        && v["include_hidden"] == hidden
                    {
                        for layer in v["layers"].as_array().into_iter().flatten() {
                            ui.label(format!(
                                "{} · grid {} px · {} cells",
                                layer["name"].as_str().unwrap_or_default(),
                                layer["grid"],
                                layer["cells"]
                            ));
                        }
                    }
                    if ui
                        .add_enabled(
                            studio.pie.is_none(),
                            egui::Button::new("Save and place tilemap on canvas"),
                        )
                        .clicked()
                    {
                        let map = engine_scene::sprite_source::TileSource {
                            source: d.document().source().into(),
                            frame: self.tile_frame,
                            include_hidden: hidden,
                        };
                        self.status = save_sprite(studio, d, |studio| {
                            let edit =
                                engine_sprite::project::place_tilemap(&root, self.position, map)?;
                            place(studio, edit)
                        })
                        .map(|id| format!("Placed tilemap {}", id.0))
                        .unwrap_or_else(|e| e);
                    }
                });
            }
            if let Some(id) = studio.selected_entity
                && let Some(clip) = d.preview().and_then(|p| p.clips.get(v.clip)).cloned()
                && ui
                    .add_enabled(
                        studio.pie.is_none(),
                        egui::Button::new("Assign clip to selected entity"),
                    )
                    .clicked()
            {
                let s = SpriteSource {
                    source: d.document().source().into(),
                    sheet: clip["sheet"].as_str().unwrap_or_default().into(),
                    clip: clip["id"].as_str().unwrap_or_default().into(),
                };
                self.status = bind(studio, &root, id, &s)
                    .err()
                    .unwrap_or_else(|| "Assigned sprite animation".into());
            }
            studio.sprite_drafts.restore(&key.0, draft);
        }
        if !self.status.is_empty() {
            ui.label(&self.status);
        }
    }
}

// Applying an in-memory revision also reads source media for the preview.
fn apply_settings(studio: &mut StudioState, draft: &mut SpriteDraft) -> Result<(), String> {
    let _generation = studio.active_project_read().map_err(|e| e.to_string())?;
    draft.apply(false)
}

/// Save can apply pending settings. Guard it before that change and through
/// optional placement, which reads the saved source back into the scene.
fn save_sprite<T>(
    studio: &mut StudioState,
    draft: &mut SpriteDraft,
    after: impl FnOnce(&mut StudioState) -> Result<T, String>,
) -> Result<T, String> {
    let _generation = studio.active_project_read().map_err(|e| e.to_string())?;
    draft.save()?;
    after(studio)
}

fn place(
    studio: &mut StudioState,
    edit: engine_scene::command_bus::SceneEdit,
) -> Result<engine_scene::SceneEntityId, String> {
    let id = studio.doc.next_placement_id().map_err(|e| e.to_string())?;
    let tx = SceneTransaction {
        expected_revision: studio.undo.revision(),
        label: "Place imported artwork",
        edits: &[edit],
    };
    tx.run(
        &mut studio.doc,
        &mut studio.undo,
        &studio.registry,
        &studio.prefabs,
        false,
    )
    .map_err(|e| e.to_string())?;
    studio.select_entity(Some(id), false);
    Ok(id)
}
fn bind(
    studio: &mut StudioState,
    root: &Path,
    entity: engine_scene::SceneEntityId,
    selection: &SpriteSource,
) -> Result<(), String> {
    let edits = engine_sprite::project::binding(root, entity, selection)?;
    let tx = SceneTransaction {
        expected_revision: studio.undo.revision(),
        label: "Bind sprite animation",
        edits: &edits,
    };
    tx.run(
        &mut studio.doc,
        &mut studio.undo,
        &studio.registry,
        &studio.prefabs,
        false,
    )
    .map_err(|e| format!("{e:?}"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::drafts::UnsavedDraft;
    use engine_sprite::project::Edit;
    use serde_json::json;
    const ASE: &[u8] = include_bytes!("../../../../testdata/aseprite/basic-16x16.aseprite");
    const PNG: &[u8] = include_bytes!("../../../../testdata/aseprite/basic-16x16.png");

    #[test]
    fn sprite_drop_byte_budget_limits_reads_and_preserves_wide_counts() {
        let mut left = 3;
        assert_eq!(read_dropped_source(&b"a"[..], &mut left).unwrap(), b"a");
        let mut excess = &b"bcde"[..];
        assert_eq!(
            read_dropped_source(&mut excess, &mut left).unwrap_err(),
            "drop exceeds 64 MiB"
        );
        assert_eq!(excess, b"e");
        assert_eq!(left, 2);
        assert_eq!(read_dropped_source(&b"bc"[..], &mut left).unwrap(), b"bc");
        assert_eq!(left, 0);
        assert!(read_dropped_source(&b"d"[..], &mut left).is_err());

        // Exercise the reader arithmetic independently of the real 64 MiB cap.
        let mut wide = 1_u64 << 32;
        assert_eq!(read_dropped_source(&b"xy"[..], &mut wide).unwrap(), b"xy");
        assert_eq!(wide, (1_u64 << 32) - 2);
        let mut overflow = u64::MAX;
        assert!(read_dropped_source(&b""[..], &mut overflow).is_err());
    }

    #[test]
    fn stale_project_apply_settings_refuses_before_reading_media_or_changing_the_draft() {
        use crate::state::studio_history_tests::{
            preview_before_upgrade, upgrade_in_another_window,
        };
        let (project, mut studio) = preview_before_upgrade();
        let root = project.path();
        let source = root.join("hero.aseprite");
        std::fs::write(&source, ASE).unwrap();
        let mut draft = SpriteDraft::new(SpriteDocument::open(root, "hero.aseprite").unwrap());
        draft.definition_mut()["padding"] = json!(0);
        apply_settings(&mut studio, &mut draft).unwrap();
        save_sprite(&mut studio, &mut draft, |_| Ok(())).unwrap();
        let sidecar = root.join("hero.aseprite.import.json");
        let saved = std::fs::read(&sidecar).unwrap();
        upgrade_in_another_window(root);

        // Missing media would give a different error if the import ran first.
        let moved = root.join("moved.aseprite");
        std::fs::rename(&source, &moved).unwrap();
        assert!(draft.document().preview().is_err());
        draft.definition_mut()["padding"] = json!(2);
        let pending = draft.definition().clone();
        let applied = draft.document().definition();
        let revision = draft.document().revision();
        let epochs = (draft.textures_epoch(), draft.playback_epoch());
        let reason = apply_settings(&mut studio, &mut draft).unwrap_err();
        assert!(reason.contains("upgrade.generation_changed"), "{reason}");
        assert_eq!(draft.document().revision(), revision);
        assert_eq!(draft.document().definition(), applied);
        assert_eq!(draft.definition(), &pending);
        assert_eq!((draft.textures_epoch(), draft.playback_epoch()), epochs);
        assert!(draft.unapplied() && draft.unsaved());
        assert_eq!(std::fs::read(sidecar).unwrap(), saved);
        assert!(!source.try_exists().unwrap());
        assert_eq!(std::fs::read(moved).unwrap(), ASE);
    }

    #[test]
    fn stale_project_sprite_save_keeps_settings_and_history_without_placing() {
        use crate::state::studio_history_tests::{
            preview_before_upgrade, upgrade_in_another_window,
        };
        let (project, mut studio) = preview_before_upgrade();
        let ase = project.path().join("hero.aseprite");
        std::fs::write(&ase, ASE).unwrap();
        let mut panel = Panel::default();
        panel
            .drop_files(&mut studio.sprite_drafts, project.path(), &[ase])
            .unwrap();
        let (root, source) = panel.selected.unwrap();
        let mut draft = studio.sprite_drafts.take(&root, &source).unwrap();
        draft.definition_mut()["padding"] = json!(0);
        save_sprite(&mut studio, &mut draft, |_| Ok(())).unwrap();
        let saved = draft.document().definition().unwrap();
        upgrade_in_another_window(project.path());

        draft.definition_mut()["padding"] = json!(2);
        draft.apply(false).unwrap();
        let revision = draft.document().revision();
        draft.definition_mut()["padding"] = json!(3);
        let mut placed = false;
        let reason = save_sprite(&mut studio, &mut draft, |_| {
            placed = true;
            Ok(())
        })
        .unwrap_err();
        assert!(reason.contains("upgrade.generation_changed"), "{reason}");
        assert!(!placed);
        assert_eq!(draft.document().revision(), revision);
        assert_eq!(draft.definition()["padding"], 3);
        assert!(draft.unapplied() && draft.unsaved());
        assert_eq!(
            SpriteDocument::open(&root, &source)
                .unwrap()
                .definition()
                .unwrap(),
            saved
        );
        studio.sprite_drafts.restore(&root, draft);
        let draft = studio.sprite_drafts.get_mut(&root, &source).unwrap();
        draft.reload().unwrap();
        draft.undo_redo(false).unwrap();
        assert_eq!(draft.definition(), &saved);
    }

    #[test]
    fn settings_and_applied_edits_are_unsaved_until_saved_or_discarded() {
        let project = tempfile::tempdir().unwrap();
        let ase = project.path().join("hero.aseprite");
        std::fs::write(&ase, ASE).unwrap();
        let mut studio = StudioState::new_with_sample();
        let mut ui = crate::ui::StudioUiInteraction::new();
        let mut panel = Panel::default();
        panel
            .drop_files(&mut studio.sprite_drafts, project.path(), &[ase])
            .unwrap();
        studio.save_unsaved_drafts().unwrap();
        assert!(studio.unsaved_drafts().is_empty(), "a saved asset is clean");
        let (root, source) = panel.selected.clone().unwrap();
        fn draft<'a>(studio: &'a mut StudioState, key: &(PathBuf, String)) -> &'a mut SpriteDraft {
            studio.sprite_drafts.get_mut(&key.0, &key.1).unwrap()
        }
        let key = (root, source);
        draft(&mut studio, &key).definition_mut()["padding"] = json!(2);
        // The draft is Studio state: its unapplied settings are read with no frame drawn.
        let read = studio.unsaved_drafts();
        assert!(matches!(
            &read[..],
            [UnsavedDraft::Sprite { source, settings, unapplied: true, .. }]
                if source == "hero.aseprite" && settings["padding"] == 2
        ));
        assert!(!studio.request_close_window(), "closing asks first");
        studio.modal = None;
        draft(&mut studio, &key).apply(false).unwrap();
        assert_eq!(
            studio.sprite_drafts.unsaved(),
            ["hero.aseprite"],
            "applied but unsaved revisions are unsaved work"
        );
        assert!(matches!(
            &studio.unsaved_drafts()[..],
            [UnsavedDraft::Sprite {
                unapplied: false,
                ..
            }]
        ));
        ui.save_unsaved_drafts(&mut studio).unwrap();
        assert!(studio.unsaved_drafts().is_empty());

        draft(&mut studio, &key).definition_mut()["padding"] = json!(3);
        ui.discard_unsaved_drafts(&mut studio);
        panel.forget_dropped(&studio.sprite_drafts);
        assert!(studio.unsaved_drafts().is_empty());
        assert!(!studio.has_any_unsaved_changes());
        assert!(panel.selected.is_none());
    }

    fn check_pending_import_history(redo: bool) {
        use engine_sprite::project::{Hitbox, HitboxScope};

        let project = tempfile::tempdir().unwrap();
        let ase = project.path().join("hero.aseprite");
        std::fs::write(&ase, ASE).unwrap();
        let mut panel = Panel::default();
        let mut drafts = SpriteDrafts::default();
        panel
            .drop_files(&mut drafts, project.path(), &[ase])
            .unwrap();
        let (root, source) = panel.selected.unwrap();
        let draft = drafts.get_mut(&root, &source).unwrap();
        draft.definition_mut()["padding"] = json!(0);
        draft.save().unwrap();
        draft.definition_mut()["padding"] = json!(2);
        draft.apply(false).unwrap();
        if redo {
            draft.undo_redo(false).unwrap();
        }

        // A hitbox drawn with pending settings belongs to the preview until Apply or Save.
        let revision = draft.document().revision();
        let applied = draft.document().definition().unwrap();
        draft.definition_mut()["padding"] = json!(3);
        draft
            .commit_hitbox_edit(Edit::SetHitboxes {
                scope: HitboxScope::Frame,
                key: "0".into(),
                rectangles: Some(vec![Hitbox {
                    id: 0,
                    rect: [2, 2, 12, 12],
                    sensor: true,
                }]),
            })
            .unwrap();
        let pending = draft.definition().clone();
        assert_eq!(pending["hitboxes"]["frames"]["0"][0]["sensor"], true);
        assert!(draft.unapplied());
        let epochs = (draft.textures_epoch(), draft.playback_epoch());
        assert!(draft.undo_redo(redo).is_err());
        assert!(draft.undo_redo_at(revision, redo).is_err());
        assert_eq!((draft.textures_epoch(), draft.playback_epoch()), epochs);
        assert_eq!(draft.document().revision(), revision);
        assert_eq!(draft.document().definition().unwrap(), applied);
        assert_eq!(draft.definition(), &pending);
        assert!(draft.unapplied() && draft.unsaved());

        // Save recovers the exact edits, and history works again after they are applied.
        draft.save().unwrap();
        let reopened = SpriteDocument::open(&root, &source).unwrap();
        assert_eq!(reopened.definition().unwrap(), pending);
        draft.undo_redo(false).unwrap();
        assert_eq!(draft.definition(), &applied);
        draft.undo_redo(true).unwrap();
        assert_eq!(draft.definition(), &pending);
    }

    #[test]
    fn pending_import_history_undo_preserves_settings_and_hitboxes() {
        check_pending_import_history(false);
    }

    #[test]
    fn pending_import_history_redo_preserves_settings_and_hitboxes() {
        check_pending_import_history(true);
    }

    #[test]
    fn dropped_aseprite_reimports_the_actual_export_and_persists_a_clip_binding() {
        let project = tempfile::tempdir().unwrap();
        let inbox = tempfile::tempdir().unwrap();
        let src = inbox.path().join("pilot.aseprite");
        std::fs::write(&src, ASE).unwrap();
        let mut panel = Panel::default();
        let mut drafts = SpriteDrafts::default();
        panel
            .drop_files(&mut drafts, project.path(), &[src])
            .unwrap();
        let draft = {
            let (root, source) = panel.selected.clone().unwrap();
            drafts.get_mut(&root, &source).unwrap()
        };
        draft.definition_mut()["trim"] = json!(false);
        draft.definition_mut()["padding"] = json!(0);
        draft.apply(true).unwrap();
        assert!(!project.path().join(draft.document().source()).exists());
        draft.save().unwrap();
        let p = draft.document().preview().unwrap();
        let frame = &p.frames[0];
        let [x, y, w, h]: [u32; 4] = serde_json::from_value(frame["rect"].clone()).unwrap();
        let reference = engine_assets::ImageAsset::from_png_bytes(PNG).unwrap();
        assert_eq!((w, h), (16, 16));
        let page = &p.pages[frame["page"].as_u64().unwrap() as usize];
        for iy in 0..h {
            let row = ((iy + y) * page.width + x) as usize * 4;
            for ix in 0..w as usize {
                let offset = (iy as usize * w as usize + ix) * 4;
                let expected = &reference.rgba8[offset..offset + 4];
                let got = &page.rgba8[row + ix * 4..row + ix * 4 + 4];
                assert_eq!(got[3], expected[3]);
                if expected[3] > 0 {
                    assert_eq!(got, expected);
                }
            }
        }
        let mut studio = StudioState::new_with_sample();
        let entity = *studio.doc.entities.keys().next().unwrap();
        let selection = SpriteSource {
            source: draft.document().source().into(),
            sheet: "merged".into(),
            clip: p.clips[0]["id"].as_str().unwrap().into(),
        };
        bind(&mut studio, project.path(), entity, &selection).unwrap();
        assert_eq!(
            studio.doc.entities[&entity].components[engine_scene::sprite_source::COMPONENT],
            json!(selection)
        );
        studio.doc = engine_scene::SceneDocument::new_template("Empty", 16);
        studio.undo = engine_scene::UndoStack::new();
        let id = place(
            &mut studio,
            engine_sprite::project::place_sprite(project.path(), [25., -7.], selection.clone())
                .unwrap(),
        )
        .unwrap();
        assert_eq!(studio.selected_entity, Some(id));
        assert_eq!(
            studio.doc.entities[&id].components["engine.transform"]["xy"],
            json!([25., -7.])
        );
        studio
            .undo
            .undo(&mut studio.doc, &studio.registry, &studio.prefabs)
            .unwrap();
        assert!(studio.doc.entities.is_empty());
        studio
            .undo
            .redo(&mut studio.doc, &studio.registry, &studio.prefabs)
            .unwrap();
        assert_eq!(
            studio.doc.entities[&id].components[engine_scene::sprite_source::COMPONENT],
            json!(selection)
        );
        let ctx = egui::Context::default();
        let mut view = View::new(draft);
        let mut output = ctx.run_ui(Default::default(), |ui| {
            assert!(view.draw_frame(draft, ui, 0.016).is_none());
        });
        output.textures_delta.clear();
        assert_eq!(view.textures.len(), 1);
    }

    #[test]
    fn studio_hitbox_editor_commits_undoable_frame_and_clip_rectangles_for_native_and_png() {
        use engine_sprite::project::{Hitbox, HitboxScope};
        let project = tempfile::tempdir().unwrap();
        let ase = project.path().join("hero.aseprite");
        std::fs::write(&ase, ASE).unwrap();
        let mut panel = Panel::default();
        let mut drafts = SpriteDrafts::default();
        panel
            .drop_files(&mut drafts, project.path(), &[ase])
            .unwrap();
        let draft = {
            let (root, source) = panel.selected.clone().unwrap();
            drafts.get_mut(&root, &source).unwrap()
        };
        // Clip fallback on untagged native Aseprite ("default").
        draft
            .commit_hitbox_edit(Edit::SetHitboxes {
                scope: HitboxScope::Clip,
                key: "default".into(),
                rectangles: Some(vec![Hitbox {
                    id: 0,
                    rect: [2, 2, 12, 12],
                    sensor: false,
                }]),
            })
            .unwrap();
        assert_eq!(draft.document().revision(), 1);
        assert_eq!(
            draft.definition()["hitboxes"]["clips"]["default"][0]["id"],
            0
        );
        // Frame override with sensor rectangle.
        draft
            .commit_hitbox_edit(Edit::SetHitboxes {
                scope: HitboxScope::Frame,
                key: "0".into(),
                rectangles: Some(vec![
                    Hitbox {
                        id: 0,
                        rect: [2, 2, 12, 12],
                        sensor: false,
                    },
                    Hitbox {
                        id: 1,
                        rect: [10, 4, 6, 8],
                        sensor: true,
                    },
                ]),
            })
            .unwrap();
        assert_eq!(draft.document().revision(), 2);
        // Reject unknown frame target cleanly without advancing revision.
        assert!(
            draft
                .commit_hitbox_edit(Edit::SetHitboxes {
                    scope: HitboxScope::Frame,
                    key: "99".into(),
                    rectangles: Some(vec![Hitbox {
                        id: 0,
                        rect: [0, 0, 4, 4],
                        sensor: false,
                    }]),
                })
                .is_err()
        );
        assert_eq!(draft.document().revision(), 2);
        // Render interactive canvas and hitbox controls in headless egui.
        let ctx = egui::Context::default();
        let mut view = View::new(draft);
        let mut output = ctx.run_ui(Default::default(), |ui| {
            assert!(view.draw_frame(draft, ui, 0.016).is_none());
        });
        output.textures_delta.clear();
        // Undo reverts frame override while keeping clip fallback.
        draft.undo_redo(false).unwrap();
        assert!(draft.definition()["hitboxes"]["frames"].is_null());
        assert_eq!(
            draft.definition()["hitboxes"]["clips"]["default"][0]["id"],
            0
        );
        // Redo and persist, then reopen from disk through shared SpriteDocument.
        draft.undo_redo(true).unwrap();
        draft.save().unwrap();
        let reopened = SpriteDocument::open(project.path(), "hero.aseprite").unwrap();
        assert_eq!(
            reopened.definition().unwrap()["hitboxes"],
            draft.definition()["hitboxes"]
        );
    }

    #[test]
    fn dropped_png_sheet_uses_row_columns_margins_and_stable_ordered_timing() {
        let project = tempfile::tempdir().unwrap();
        let png = project.path().join("tiles.png");
        std::fs::write(&png, PNG).unwrap();
        let mut panel = Panel::default();
        let mut drafts = SpriteDrafts::default();
        panel
            .drop_files(&mut drafts, project.path(), &[png])
            .unwrap();
        let draft = {
            let (root, source) = panel.selected.clone().unwrap();
            drafts.get_mut(&root, &source).unwrap()
        };
        draft.definition_mut()["layout"] =
            json!({"kind":"sheet","source":"image_0","grid":{"kind":"count","columns":2,"rows":2}});
        draft.definition_mut()["clips"] = json!([{"id":"turn","name":"Turn","frames":[{"frame":"image_0@1,1","duration_ms":30},{"frame":"image_0@0,0","duration_ms":90}]}]);
        draft.apply(true).unwrap();
        let p = draft.preview().unwrap();
        assert_eq!(p.catalog.len(), 4);
        assert_eq!(p.frames[0]["id"], "image_0@1,1");
        assert_eq!(p.frames[1]["duration_ms"], 90);
        draft.save().unwrap();
        let asset = project.path().join(draft.document().source());
        assert!(asset.exists());
        draft.undo_redo(false).unwrap();
        draft.save().unwrap();
        assert!(!asset.exists());
    }

    #[test]
    fn dropped_layered_psd_previews_layers_switches_to_psd_layers_saves_and_places() {
        use engine_sprite_import::{PsdBlendMode, PsdWriteEntry, encode_psd_rgba8};

        let solid = |rgba: [u8; 4], w: usize, h: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(w * h * 4);
            for _ in 0..(w * h) {
                out.extend_from_slice(&rgba);
            }
            out
        };
        let body = solid([210, 72, 64, 255], 16, 16);
        let helm = solid([52, 188, 240, 255], 8, 6);
        let guide = solid([255, 0, 255, 255], 16, 16);
        let psd = encode_psd_rgba8(
            16,
            16,
            &[
                PsdWriteEntry::Pixel {
                    name: "Body",
                    left: 0,
                    top: 0,
                    width: 16,
                    height: 16,
                    opacity: 255,
                    visible: true,
                    blend: PsdBlendMode::Normal,
                    rgba8: &body,
                },
                PsdWriteEntry::GroupEnd,
                PsdWriteEntry::Pixel {
                    name: "Helmet",
                    left: 4,
                    top: 0,
                    width: 8,
                    height: 6,
                    opacity: 255,
                    visible: true,
                    blend: PsdBlendMode::Normal,
                    rgba8: &helm,
                },
                PsdWriteEntry::GroupHeader {
                    name: "Armor",
                    visible: true,
                    opacity: 255,
                },
                PsdWriteEntry::Pixel {
                    name: "Guide",
                    left: 0,
                    top: 0,
                    width: 16,
                    height: 16,
                    opacity: 255,
                    visible: false,
                    blend: PsdBlendMode::Normal,
                    rgba8: &guide,
                },
            ],
            true,
        )
        .unwrap();

        let project = tempfile::tempdir().unwrap();
        let inbox = tempfile::tempdir().unwrap();
        let src = inbox.path().join("knight.psd");
        std::fs::write(&src, &psd).unwrap();

        let mut panel = Panel::default();
        let mut drafts = SpriteDrafts::default();
        panel
            .drop_files(&mut drafts, project.path(), &[src])
            .unwrap();
        let draft = {
            let (root, source) = panel.selected.clone().unwrap();
            drafts.get_mut(&root, &source).unwrap()
        };
        let p = draft.preview().unwrap();
        assert_eq!(p.layers.len(), 4);
        assert_eq!(p.layers[0]["key"], "Guide");
        assert_eq!(p.layers[0]["visible"], false);
        assert_eq!(p.layers[1]["key"], "Armor");
        assert_eq!(p.layers[2]["key"], "Armor/Helmet");
        assert_eq!(p.layers[3]["key"], "Body");

        // Switch to psd_layers layout extracting visible pixel layers as frames.
        draft.definition_mut()["layout"] =
            json!({"kind": "psd_layers", "source": "image_0", "include_hidden": false});
        draft.apply(false).unwrap();
        let p2 = draft.preview().unwrap();
        assert_eq!(p2.catalog.len(), 2);
        assert_eq!(p2.catalog[0]["id"], "image_0@Body");
        assert_eq!(p2.catalog[1]["id"], "image_0@Armor/Helmet");

        // Save and place on an empty scene cleanly.
        draft.save().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.doc = engine_scene::SceneDocument::new_template("PsdStage", 16);
        studio.undo = engine_scene::UndoStack::new();
        let selection = SpriteSource {
            source: draft.document().source().into(),
            sheet: "merged".into(),
            clip: "default".into(),
        };
        let id = place(
            &mut studio,
            engine_sprite::project::place_sprite(project.path(), [32., 48.], selection).unwrap(),
        )
        .unwrap();
        assert_eq!(studio.selected_entity, Some(id));
        assert!(project.path().join("sprites/knight/knight.psd").is_file());
        assert!(
            project
                .path()
                .join("sprites/knight/knight.sprite.json")
                .is_file()
        );
    }
}
