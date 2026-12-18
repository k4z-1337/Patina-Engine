//! Studio's 20 Hz local play adapter and stable scene-object comment dock.
use crate::{
    StudioState,
    replay::{self, StudioIntent},
};
use engine_core::{Transform, ViewportConfig, jobs::JobCancelToken};
use engine_debug::{
    BuildProvenanceV1, CameraSnapshotV1, CommentJsonV1, HAssumptionSource, PinCategory, PinKind,
    PinSpace, ResolvedPin2d, RgbaImage,
    debug_pins::{
        WritePinBundleArgs,
        bundle::{StudioSceneRef, write_studio_pin_bundle},
        store::{edit_project_pin, list_project_pins, resolve_data_root, studio_project_prefix},
    },
    replay::{JournalWriter, SessionHeader},
};
use engine_render::ViewportLayout;
use engine_scene::{LdtkEntityMeta, SceneEntityId};
use glam::{UVec2, Vec2};
use std::{
    fs::File,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

struct PlayLog {
    id: String,
    dir: PathBuf,
    writer: Option<JournalWriter<File>>,
    recording_error: Option<String>,
    script_revisions: std::collections::BTreeMap<String, u64>,
    cancel: JobCancelToken,
    tick: u64,
    accumulator: f64,
    interactions: u64,
}
struct Entry {
    path: PathBuf,
    comment: CommentJsonV1,
}
#[derive(Default)]
pub(crate) struct StudioComments {
    data: Option<PathBuf>,
    prefix: String,
    entries: Vec<Entry>,
    play: Option<PlayLog>,
    request: bool,
    note: String,
    category: PinCategory,
    editing_id: Option<String>,
    edit_note: String,
    edit_category: PinCategory,
}

/// Opening the drawer must leave the current document and any drafts in place.
pub(crate) fn open_dock(studio: &mut StudioState) -> bool {
    use engine_scene::viewport::{
        ViewportOp,
        studio::{Drawer, StudioPatch},
    };
    let op = ViewportOp::Studio {
        controls: StudioPatch {
            drawer: Some(Drawer::Comments),
            focus: Some(false),
            ..Default::default()
        },
    };
    if let Err(error) = studio.apply_viewport(&[op], studio.view_revision(), false) {
        studio.last_error_banner = Some(error.to_string());
        return false;
    }
    true
}

impl StudioComments {
    fn data_root(&self) -> PathBuf {
        self.data.clone().unwrap_or_else(resolve_data_root)
    }
    fn root(&self) -> PathBuf {
        self.data_root().join("debug-sessions")
    }
    fn project_root(studio: &StudioState) -> PathBuf {
        studio.files.project_root.clone().unwrap_or_else(|| {
            crate::ScriptWorkspaceState::project_root_for_scene(&studio.scene_path)
        })
    }
    fn project_prefix(studio: &StudioState) -> String {
        studio_project_prefix(&Self::project_root(studio))
    }
    fn load_entries(&mut self, studio: &StudioState) -> Result<(), String> {
        let project = Self::project_root(studio);
        self.prefix = studio_project_prefix(&project);
        self.entries = list_project_pins(&self.data_root(), &project)?
            .into_iter()
            .map(|p| Entry {
                path: p.comment_dir,
                comment: p.comment,
            })
            .collect();
        Ok(())
    }
    fn start(&mut self, studio: &mut StudioState) {
        // Recording follows a running preview; without one there is nothing to record.
        let Some(pie) = studio.pie.as_ref() else {
            return;
        };
        let script_revisions = pie.running_script_revs.clone();
        let cancel = pie.session.cancel_token.clone();
        let prefix = Self::project_prefix(studio);
        if self.prefix != prefix
            && let Err(e) = self.load_entries(studio)
        {
            studio.last_error_banner = Some(e);
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let id = format!("{prefix}{}-{}", now.as_nanos(), std::process::id());
        let dir = self.root().join(&id);
        let Ok(starting_unix_secs) = i64::try_from(now.as_secs()) else {
            studio.last_error_banner = Some("System clock out of range for recording.".into());
            return;
        };
        let header = SessionHeader {
            schema_version: 1,
            fixed_hz: 20,
            session_seed: 0,
            encounter_seed: 0,
            starting_area: studio.doc.name.clone(),
            starting_unix_secs,
            build: Default::default(),
        };
        let (writer, recording_error) = match replay::start_recording(&dir, studio, header) {
            Ok(w) => (Some(w), None),
            Err(e) => (None, Some(format!("Journal unavailable: {e}"))),
        };
        self.play = Some(PlayLog {
            id,
            dir,
            writer,
            recording_error,
            script_revisions,
            cancel,
            tick: 0,
            accumulator: 0.,
            interactions: 0,
        });
    }
    pub fn stop(&mut self) {
        self.play = None;
        self.request = false;
    }
    pub fn toggle(&mut self, studio: &mut StudioState) {
        if studio.pie.is_some() {
            studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
                comment_paused: Some(!studio.comment_paused()),
                ..Default::default()
            });
        }
    }
    pub fn advance(&mut self, studio: &mut StudioState, dt: f32, movement: Vec2, interact: bool) {
        if self.play.as_ref().is_some_and(|s| s.cancel.is_cancelled()) {
            self.stop();
        }
        if self.play.is_none() {
            self.start(studio);
        }
        let Some(play) = self.play.as_mut() else {
            return;
        };
        if let Some(pie) = &studio.pie
            && play.writer.is_some()
            && (pie.temp_tweak_count > 0 || pie.running_script_revs != play.script_revisions)
        {
            play.writer = None;
            play.recording_error=Some("The preview changed through a temporary property edit or a hot-reloaded script. This pin contains a screenshot only.".to_owned());
        }
        // The menu's audio decoder needs frames even while the game is paused.
        studio.pump_menu_audio();
        // Under the scene's game menu, Play stands still: no fixed or script tick runs.
        if studio.comment_paused() || studio.game_menu_open() || !dt.is_finite() {
            return;
        }
        let Some(pending) = play.interactions.checked_add(u64::from(interact)) else {
            studio.last_error_banner =
                Some("Too many pending interactions. Start a new preview.".into());
            return;
        };
        play.interactions = pending;
        play.accumulator += f64::from(dt.clamp(0., 0.1));
        while play.accumulator >= 0.05 {
            let Some(next_tick) = play.tick.checked_add(1) else {
                studio.last_error_banner =
                    Some("Recording tick limit reached. Start a new preview.".into());
                return;
            };
            play.accumulator -= 0.05;
            play.tick = next_tick;
            studio.step_play(0.05, movement);
            let mut intents = Vec::new();
            for _ in 0..std::mem::take(&mut play.interactions) {
                if let Some(target) = studio.nearest_play_target() {
                    studio.interact_with_entity_in_play(target);
                    intents.push(StudioIntent::Interact { target });
                }
            }
            for hit in studio.take_play_hits() {
                // Queued hits were checked; one that no longer lands is not journaled.
                if studio.hit_in_play(&hit).is_ok() {
                    intents.push(hit.intent());
                }
            }
            if let Some(w) = &mut play.writer
                && let Err(e) = replay::record_tick(w, studio, play.tick, movement, &intents)
            {
                play.recording_error = Some(format!("Journal stopped: {e}"));
                play.writer = None;
            }
        }
    }
    pub fn capture_requested(&mut self) -> bool {
        std::mem::take(&mut self.request)
    }
    fn point(studio: &StudioState) -> Result<Vec2, String> {
        let pie = studio.pie.as_ref().ok_or("Start Play to pin the preview")?;
        let e = match studio.selected_entity {
            Some(id) => *pie
                .session
                .map
                .scene_to_ecs
                .get(&id)
                .ok_or("Selected entity is absent from preview")?,
            None => pie.player_entity,
        };
        let world = pie.session.world();
        let xy = world.get::<&Transform>(e).map_err(|e| e.to_string())?.xy();
        let ts = studio.doc.tile_size.max(1) as f32;
        let projection = studio.game_projection();
        let imported = projection == engine_core::GridProjection::Isometric2to1
            && pie
                .session
                .map
                .ecs_to_scene
                .get(&e)
                .and_then(|id| studio.resolve_effective_components(*id).ok())
                .is_some_and(|v| {
                    v.contains_key("engine.sprite_source")
                        || v.contains_key("engine.aseprite_tilemap")
                });
        Ok(if imported || world.get::<&LdtkEntityMeta>(e).is_ok() {
            xy
        } else {
            xy + engine_scene::starter::game_foot_offset(projection, ts)
        })
    }
    pub fn save(&mut self, studio: &StudioState, frame: &RgbaImage) -> Result<(), String> {
        let play = self.play.as_ref().ok_or("No recorded Play session")?;
        if play.cancel.is_cancelled() {
            return Err("Recording ended. Wait for a fresh Play frame before saving a pin.".into());
        }
        if !studio.comment_paused() {
            return Err("Pause a recorded Play session before saving a pin".into());
        }
        let xy = Self::point(studio)?;
        let size = UVec2::new(frame.width, frame.height);
        let center = crate::viewport_gpu::game_frame_center(studio);
        // The clean frame shows the game's view upscaled by a whole number, as the player does.
        let scale = crate::viewport_gpu::game_frame_zoom(size);
        let logical = size / scale;
        // At most a frame dimension over 180, so far inside `u16`.
        let zoom = f32::from(u16::try_from(scale).unwrap_or(u16::MAX));
        let point = studio.game_projection().to_view(xy);
        let px = ((point - center) * zoom + size.as_vec2() * 0.5).round();
        if px.min_element() < 0. || px.cmpge(size.as_vec2()).any() {
            return Err("The selected object is outside the captured game frame. Frame the object and retry.".into());
        }
        let pos = px.to_array();
        let tile = (xy / (studio.doc.tile_size.max(1) as f32))
            .floor()
            .as_ivec2()
            .to_array();
        let layout = ViewportLayout::compute(
            &ViewportConfig {
                internal_size: logical,
                ..Default::default()
            },
            size,
        );
        let resolved = ResolvedPin2d {
            kind: PinKind::Point,
            pin_space: PinSpace::World2d,
            window_physical_px: pos,
            window_logical_px: pos,
            region_box_physical_px: None,
            scene_texel: None,
            plane_xy: Some(xy.to_array()),
            foot_contact_xy: Some(xy.to_array()),
            h_assumption: 0.,
            h_assumption_source: HAssumptionSource::GroundZero,
            world_xyh: Some(xy.extend(0.).to_array()),
            tile_coord: Some(tile),
            sprite_hit: None,
            describer: None,
            drawn_layout: layout,
            effective_zoom_steps: 0,
        };
        let saved = write_studio_pin_bundle(
            WritePinBundleArgs {
                session_dir: &play.dir,
                session_id: &play.id,
                build: BuildProvenanceV1::default(),
                paused_at_frame: play.tick,
                paused_at_fixed_tick: play.tick,
                resolved_pin: &resolved,
                camera: CameraSnapshotV1 {
                    position: center.to_array(),
                    zoom: 1,
                    zoom_steps: 0,
                    viewport_logical_size: logical.to_array(),
                    viewport_surface_size: size.to_array(),
                    viewport_scale: scale,
                    scene_density: 1,
                    rig_look_at_xyh: None,
                },
                category: self.category,
                note: &self.note,
                clean_frame: frame,
                #[cfg(not(test))]
                clipboard: &engine_debug::SystemClipboard,
                #[cfg(test)]
                clipboard: &engine_debug::MemoryClipboard::new(),
            },
            StudioSceneRef {
                map: studio.current_map_path(),
                scene_entity_id: studio.selected_entity.map(|i| i.0),
                replay_unavailable: play.recording_error.clone(),
            },
        )?;
        self.entries.insert(
            0,
            Entry {
                path: saved.comment_dir,
                comment: saved.comment,
            },
        );
        self.note.clear();
        Ok(())
    }
    fn jump(studio: &mut StudioState, comment: &CommentJsonV1) -> Result<(), String> {
        let scene = comment
            .studio_scene
            .as_ref()
            .ok_or("Comment has no Studio scene")?;
        if studio.current_map_path() != scene.map {
            if studio.pie.is_some() {
                return Err("Stop Play to open a different map".into());
            }
            studio.open_project_file(&scene.map);
            if studio.current_map_path() != scene.map {
                return Err(format!("Map {} is unavailable", scene.map));
            }
        }
        if let Some(id) = scene.scene_entity_id {
            let id = SceneEntityId(id);
            if !studio.doc.entities.contains_key(&id) {
                return Err("This entity has been removed from the scene".into());
            }
            studio.select_entity(Some(id), false);
        }
        if let Some(xy) = comment.pin.plane_xy {
            studio
                .set_camera_center(Vec2::from_array(xy))
                .map_err(|error| error.to_string())?;
        }
        Ok(())
    }
    pub fn draw(&mut self, ui: &mut egui::Ui, studio: &mut StudioState) {
        if self.prefix != Self::project_prefix(studio)
            && let Err(e) = self.load_entries(studio)
        {
            studio.last_error_banner = Some(e);
        }
        ui.horizontal(|ui| {
            if studio.pie.is_some()
                && ui
                    .button(if studio.comment_paused() {
                        "Resume (F9)"
                    } else {
                        "Pause and pin (F9)"
                    })
                    .clicked()
            {
                self.toggle(studio);
            }
            if ui.button("Refresh pins").clicked() {
                studio.last_error_banner = self.load_entries(studio).err();
            }
            if let Some(s) = &self.play {
                ui.label(format!("Tick {} · 20 Hz", s.tick));
                if let Some(e) = &s.recording_error {
                    ui.label(e);
                }
            }
        });
        if studio.comment_paused() {
            let selected = studio
                .selected_entity
                .map_or("Preview player".into(), |id| {
                    format!("Scene object #{}", id.0)
                });
            ui.horizontal_wrapped(|ui| {
                egui::ComboBox::from_label("Pin target")
                    .selected_text(selected)
                    .show_ui(ui, |ui| {
                        let mut selection = studio.selected_entity;
                        ui.selectable_value(&mut selection, None, "Preview player");
                        for id in studio.doc.entities.keys() {
                            ui.selectable_value(
                                &mut selection,
                                Some(*id),
                                format!(
                                    "#{} {}",
                                    id.0,
                                    studio.doc.entities[id]
                                        .prefab
                                        .as_deref()
                                        .unwrap_or("Scene object")
                                ),
                            );
                        }
                        if selection != studio.selected_entity {
                            studio.select_entity(selection, false);
                        }
                    });
                egui::ComboBox::from_label("Category")
                    .selected_text(self.category.label())
                    .show_ui(ui, |ui| {
                        for c in PinCategory::ALL {
                            ui.selectable_value(&mut self.category, c, c.label());
                        }
                    });
                if ui.button("Frame target").clicked()
                    && let Ok(xy) = Self::point(studio)
                {
                    studio.focus_camera(xy);
                }
            });
            ui.horizontal_wrapped(|ui| {
                ui.add(
                    egui::TextEdit::multiline(&mut self.note)
                        .hint_text("Comment")
                        .desired_rows(1)
                        .desired_width(410.),
                );
                if ui
                    .add_enabled(
                        !self.note.trim().is_empty(),
                        egui::Button::new("Save comment"),
                    )
                    .clicked()
                {
                    self.request = true;
                }
            });
        }
        let mut pending_edit: Option<(String, String, PinCategory)> = None;
        let mut cancel_edit = false;
        let mut begin_edit: Option<(String, String, PinCategory)> = None;
        for entry in &self.entries {
            ui.horizontal_wrapped(|ui| {
                if ui.button(&entry.comment.comment_id).clicked() {
                    studio.last_error_banner = Self::jump(studio, &entry.comment).err();
                }
                ui.label(format!(
                    "{} · tick {}",
                    entry.comment.category.label(),
                    entry.comment.paused_at_fixed_tick
                ));
                if ui.small_button("Export ZIP").clicked() {
                    studio.last_error_banner = export(entry).err();
                }
                let is_editing = self
                    .editing_id
                    .as_deref()
                    .is_some_and(|id| id == entry.comment.comment_id);
                if is_editing {
                    egui::ComboBox::from_id_salt(("edit_cat", &entry.comment.comment_id))
                        .selected_text(self.edit_category.label())
                        .show_ui(ui, |ui| {
                            for c in PinCategory::ALL {
                                ui.selectable_value(&mut self.edit_category, c, c.label());
                            }
                        });
                    ui.text_edit_singleline(&mut self.edit_note);
                    if ui
                        .add_enabled(!self.edit_note.trim().is_empty(), egui::Button::new("Save"))
                        .clicked()
                    {
                        pending_edit = Some((
                            entry.comment.comment_id.clone(),
                            self.edit_note.clone(),
                            self.edit_category,
                        ));
                    }
                    if ui.small_button("Cancel").clicked() {
                        cancel_edit = true;
                    }
                } else {
                    if ui.small_button("Edit").clicked() {
                        begin_edit = Some((
                            entry.comment.comment_id.clone(),
                            entry.comment.note.clone(),
                            entry.comment.category,
                        ));
                    }
                    ui.label(&entry.comment.note);
                }
            });
        }
        if let Some((id, note, cat)) = begin_edit {
            self.editing_id = Some(id);
            self.edit_note = note;
            self.edit_category = cat;
        }
        if cancel_edit {
            self.editing_id = None;
            self.edit_note.clear();
        }
        if let Some((id, note, cat)) = pending_edit {
            let project = Self::project_root(studio);
            match edit_project_pin(&self.data_root(), &project, &id, Some(&note), Some(cat)) {
                Ok(updated) => {
                    if let Some(slot) = self
                        .entries
                        .iter_mut()
                        .find(|e| e.comment.comment_id == updated.comment.comment_id)
                    {
                        slot.comment = updated.comment;
                    }
                    self.editing_id = None;
                    self.edit_note.clear();
                }
                Err(e) => studio.last_error_banner = Some(e),
            }
        }
    }
}
fn export(entry: &Entry) -> Result<(), String> {
    let session = entry
        .path
        .parent()
        .and_then(Path::parent)
        .ok_or("Invalid local session directory")?;
    let out = session
        .join("exports")
        .join(format!("{}.zip", entry.comment.comment_id));
    engine_debug::export_bundle_zip(&entry.path, Some(session), &out)?;
    Ok(())
}

#[cfg(test)]
mod coordinates;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f9_refusal_preserves_the_recording_and_pending_input_until_the_dock_can_open() {
        use crate::ui::{StudioUiInteraction, draw_studio_ui};
        use egui::{Context, Event, Key, Modifiers, Pos2, RawInput, Rect, TextureId, vec2};

        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.start_play().unwrap();
        studio.set_workspace(engine_scene::viewport::studio::StudioPatch {
            focus: Some(true),
            drawer: Some(engine_scene::viewport::studio::Drawer::Console),
            ..Default::default()
        });
        let mut state = StudioUiInteraction::new();
        state.comments.data = Some(data.path().to_owned());
        state.comments.advance(&mut studio, 0., Vec2::ZERO, true);
        let ctx = Context::default();
        let frame = |studio: &mut StudioState, state: &mut StudioUiInteraction, pressed| {
            let input = RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, vec2(1280., 800.))),
                events: vec![Event::Key {
                    key: Key::F9,
                    physical_key: None,
                    pressed,
                    repeat: false,
                    modifiers: Modifiers::NONE,
                }],
                ..Default::default()
            };
            let texture = TextureId::default();
            ctx.run_ui(input, |ui| {
                draw_studio_ui(ui, studio, state, texture, texture, 0.)
            })
            .textures_delta
            .clear();
        };
        frame(&mut studio, &mut state, false);
        let gesture = studio.start_gesture();
        let controls = studio.controls();
        let revision = studio.view_revision();
        frame(&mut studio, &mut state, true);
        assert!(
            studio
                .last_error_banner
                .as_deref()
                .unwrap()
                .contains("view_gesture_active")
        );
        assert_eq!(studio.controls(), controls);
        assert_eq!(studio.view_revision(), revision);
        assert!(!state.visible_panels.contains(&"comments"));
        assert!(!studio.comment_paused());
        assert_eq!(state.comments.play.as_ref().unwrap().interactions, 1);

        studio.undo.end_gesture(gesture);
        frame(&mut studio, &mut state, false);
        frame(&mut studio, &mut state, true);
        assert!(state.visible_panels.contains(&"comments"));
        assert!(studio.comment_paused());
        assert_eq!(state.comments.play.as_ref().unwrap().interactions, 1);
        let opened = studio.view_revision();
        assert_eq!(opened, revision.checked_add(1).unwrap());
        frame(&mut studio, &mut state, false);
        frame(&mut studio, &mut state, true);
        assert!(!studio.comment_paused());
        assert_eq!(studio.view_revision(), opened.checked_add(1).unwrap());
        let undo = engine_scene::viewport::ViewportOp::Undo {};
        studio
            .apply_viewport(&[undo], studio.view_revision(), false)
            .unwrap();
        assert!(studio.comment_paused());
        studio
            .apply_viewport(&[undo], studio.view_revision(), false)
            .unwrap();
        assert!(controls.focus);
        assert_eq!(studio.controls(), controls);
        assert_eq!(state.comments.play.as_ref().unwrap().interactions, 1);
    }

    #[test]
    fn comment_pause_keeps_partial_ticks_and_inputs_until_a_successful_stop() {
        use engine_scene::viewport::{ViewportOp, studio::StudioPatch};

        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.start_play().unwrap();
        let mut dock = StudioComments {
            data: Some(data.path().to_owned()),
            ..Default::default()
        };
        dock.advance(&mut studio, 0.02, Vec2::ZERO, true);
        let pending = |dock: &StudioComments| {
            let log = dock.play.as_ref().unwrap();
            (log.tick, log.accumulator.to_bits(), log.interactions)
        };
        let before = pending(&dock);
        assert_eq!(before, (0, f64::from(0.02_f32).to_bits(), 1));
        dock.toggle(&mut studio);
        dock.advance(&mut studio, 0.1, Vec2::X, true);
        studio.step_play(0.1, Vec2::X);
        assert_eq!(
            studio.pie.as_ref().unwrap().elapsed_secs.to_bits(),
            0_f32.to_bits()
        );
        assert_eq!(pending(&dock), before);

        let undo = ViewportOp::Undo {};
        studio
            .apply_viewport(&[undo], studio.view_revision(), false)
            .unwrap();
        assert!(!studio.comment_paused());
        dock.advance(&mut studio, 0.04, Vec2::ZERO, false);
        assert_eq!(pending(&dock).0, 1);
        assert_eq!(pending(&dock).2, 0);
        dock.advance(&mut studio, 0., Vec2::ZERO, true);
        studio
            .apply_viewport(&[ViewportOp::Redo {}], studio.view_revision(), false)
            .unwrap();
        assert!(studio.comment_paused());

        let live = studio.controls();
        let before = pending(&dock);
        assert_eq!(before.2, 1);
        let token = studio.pie.as_ref().unwrap().session.cancel_token.clone();
        let stop = ViewportOp::Studio {
            controls: StudioPatch {
                playing: Some(false),
                ..Default::default()
            },
        };
        let revision = studio.view_revision();
        let proposed = studio
            .apply_viewport(&[stop], revision, true)
            .unwrap()
            .studio_controls
            .unwrap();
        assert!(!proposed.playing && !proposed.comment_paused);
        let gesture = studio.start_gesture();
        let refusal = studio.apply_viewport(&[stop], revision, false).unwrap_err();
        assert_eq!(refusal.code, "view_gesture_active");
        studio.undo.end_gesture(gesture);
        assert_eq!(studio.controls(), live);
        assert_eq!(studio.view_revision(), revision);
        assert!(!token.is_cancelled());
        assert_eq!(pending(&dock), before);

        studio.apply_viewport(&[stop], revision, false).unwrap();
        assert!(token.is_cancelled());
        assert!(!studio.comment_paused());
        // Stop and Undo Stop can both arrive before the next UI frame.
        studio
            .apply_viewport(&[undo], studio.view_revision(), false)
            .unwrap();
        assert_eq!(studio.controls(), live);
        let stale = dock.save(&studio, &RgbaImage::solid(640, 360, [0, 0, 0, 255]));
        assert!(stale.unwrap_err().contains("Recording ended"));
        dock.advance(&mut studio, 0.1, Vec2::ZERO, true);
        assert_eq!(pending(&dock), (0, 0_f64.to_bits(), 0));
        assert!(!dock.play.as_ref().unwrap().cancel.is_cancelled());
    }

    /// Without a running preview, advancing the recorder does nothing.
    #[test]
    fn advance_without_active_pie_is_noop() {
        let mut studio = StudioState::new_with_sample();
        assert!(studio.pie.is_none());
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("studio-comments-nopie-{}", std::process::id()));
        let mut dock = StudioComments {
            data: Some(root.clone()),
            ..Default::default()
        };
        dock.advance(&mut studio, 0.05, Vec2::ZERO, false);
        assert!(dock.play.is_none());
        let _ = std::fs::remove_dir_all(root);
    }
    /// F1 opens the scene's game menu over Play, which then stands still however long frames
    /// run, through the host the exported game drives: pages, Back, the unplayed cue, and
    /// closing on the starting page, after which Play runs on.
    #[test]
    fn under_the_game_menu_play_stands_still_until_back_closes_it() {
        use engine_ui::accessibility::{Input, pause::MenuChange};
        let mut studio = StudioState::new_with_sample();
        studio.doc.properties.insert(
            "accessible_menu".into(),
            serde_json::from_str(include_str!("../../../testdata/accessibility/menu.json"))
                .unwrap(),
        );
        studio.start_play().unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("studio-comments-menu-{}", std::process::id()));
        let mut dock = StudioComments {
            data: Some(root.clone()),
            ..Default::default()
        };
        let ticks = |dock: &StudioComments, studio: &StudioState| {
            (
                dock.play.as_ref().unwrap().tick,
                studio.pie.as_ref().unwrap().script_tick,
            )
        };
        let run = |dock: &mut StudioComments, studio: &mut StudioState| {
            for _ in 0..4 {
                dock.advance(studio, 0.1, Vec2::X, false);
            }
        };
        run(&mut dock, &mut studio);
        let before = ticks(&dock, &studio);
        assert_eq!(before.0, 8);
        assert!(!studio.game_menu_open());
        assert_eq!(studio.game_menu_key(), Some(MenuChange::Opened));
        assert!(studio.game_menu_open());
        for _ in 0..20 {
            dock.advance(&mut studio, 0.1, Vec2::X, true);
        }
        assert_eq!(ticks(&dock, &studio), before, "no tick runs under the menu");
        assert_eq!(
            studio.game_menu_act("speak", Input::Activate),
            Ok(Some(MenuChange::Page))
        );
        let cue = studio.console.iter().rev().find(|e| e.text.contains("cue"));
        assert_eq!(
            cue.map(|e| e.text.as_str()),
            Some(
                "Game menu cue \"bell\" on page ferry is not played: no sound mapped in menu_cue_sounds"
            )
        );
        assert_eq!(studio.game_menu_key(), Some(MenuChange::Page), "F1 is Back");
        assert_eq!(studio.game_menu_back(), Some(MenuChange::Closed));
        assert!(!studio.game_menu_open());
        run(&mut dock, &mut studio);
        assert_eq!(ticks(&dock, &studio).0, 16, "Play runs on once it closes");
        studio.stop_play();
        assert_eq!(studio.game_menu_key(), None, "no menu outside Play");
        let _ = std::fs::remove_dir_all(root);
    }

    #[test]
    fn studio_play_queues_the_named_sound_when_the_menu_shows_its_caption() {
        use engine_audio::{Audio, AudioSettings, encode_wav};
        use engine_ui::accessibility::{Input, pause::MenuChange};
        use serde_json::json;

        let project = tempfile::tempdir().unwrap();
        std::fs::write(
            project.path().join("chime.wav"),
            encode_wav(&[0.25; 80], 1, 8000),
        )
        .unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.files.project_root = Some(project.path().to_owned());
        let mut menu: serde_json::Value =
            serde_json::from_str(include_str!("../../../testdata/accessibility/menu.json"))
                .unwrap();
        menu["pages"]["ferry"]["items"][1]["cue"] = json!("horn");
        studio
            .set_scene_property("accessible_menu", Some(menu))
            .unwrap();
        let sounds = json!({"bell": "chime.wav", "horn": "absent.wav"});
        studio
            .set_scene_property("menu_cue_sounds", Some(sounds.clone()))
            .unwrap();
        let missing_horn = |s: &StudioState| {
            s.problems
                .iter()
                .any(|p| p.asset_ref.as_deref() == Some("absent.wav") && p.message.contains("horn"))
        };
        assert!(missing_horn(&studio));
        studio.undo().unwrap();
        assert!(!studio.doc.properties.contains_key("menu_cue_sounds"));
        assert!(!missing_horn(&studio));
        studio.redo().unwrap();
        assert_eq!(studio.doc.properties["menu_cue_sounds"], sounds);
        assert!(missing_horn(&studio));
        studio.start_play().unwrap();
        // Exercise the real queue and decoder without opening a device on the test machine.
        let res = &mut studio.pie.as_mut().unwrap().session.app.resources;
        res.insert(Audio::new(AudioSettings {
            enabled: false,
            ..Default::default()
        }));
        assert_eq!(studio.game_menu_key(), Some(MenuChange::Opened));
        assert!(
            !studio
                .console
                .iter()
                .any(|e| e.text.contains("Game menu cue"))
        );
        assert_eq!(
            studio.game_menu_act("speak", Input::Activate),
            Ok(Some(MenuChange::Page))
        );
        assert!(
            studio.console.iter().any(|e| {
                e.text.contains("cue \"horn\" on page ferry is not played")
                    && e.text.contains("absent.wav")
            }),
            "{:?}",
            studio.console
        );

        // The asynchronous decoder must finish even while the simulation stands still.
        let mut dock = StudioComments {
            data: Some(project.path().join("comments")),
            ..Default::default()
        };
        let tick = studio.pie.as_ref().unwrap().script_tick;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            dock.advance(&mut studio, 0.1, Vec2::ZERO, false);
            let pie = studio.pie.as_ref().unwrap();
            assert_eq!(pie.script_tick, tick);
            let audio = pie.session.app.resources.get::<Audio>().unwrap();
            if audio.resident_decoded_bytes() > 0 {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "{:?}", studio.console);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        dock.advance(&mut studio, 0.1, Vec2::ZERO, false);
        assert_eq!(studio.game_menu_back(), Some(MenuChange::Page));
        assert_eq!(studio.game_menu_back(), Some(MenuChange::Closed));
        dock.advance(&mut studio, 0.1, Vec2::ZERO, false);
        let warnings: Vec<_> = studio
            .console
            .iter()
            .filter(|e| e.text.contains("Game menu cue"))
            .collect();
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        assert_eq!(
            warnings[1].text,
            "Game menu cue \"bell\" on page ferry is not played: `chime.wav`: audio output is silent"
        );
    }

    #[test]
    fn uneven_frames_capture_exact_play_ticks_and_reopen_a_comment_at_its_scene_entity() {
        let mut studio = StudioState::new_with_sample();
        studio.start_play().unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("studio-comments-{}", std::process::id()));
        let mut dock = StudioComments {
            data: Some(root.clone()),
            ..Default::default()
        };
        for i in 0..120 {
            dock.advance(
                &mut studio,
                if i % 2 == 0 { 0.015 } else { 0.036 },
                if i < 60 { Vec2::X } else { Vec2::ZERO },
                i == 65,
            );
        }
        assert_eq!(dock.play.as_ref().unwrap().tick, 61);
        dock.toggle(&mut studio);
        dock.advance(&mut studio, 1., Vec2::Y, true);
        assert_eq!(dock.play.as_ref().unwrap().tick, 61);
        let id = studio.selected_entity.unwrap();
        studio
            .set_camera_center(StudioComments::point(&studio).unwrap())
            .unwrap();
        dock.note = "Crossing the east threshold".into();
        let clean = RgbaImage::solid(640, 360, [30, 80, 50, 255]);
        dock.save(&studio, &clean).unwrap();
        let entry = &dock.entries[0];
        assert_eq!(entry.comment.paused_at_fixed_tick, 61);
        assert_eq!(
            entry.comment.studio_scene.as_ref().unwrap().scene_entity_id,
            Some(id.0)
        );
        assert_eq!(entry.comment.pin.window_physical_px, [320., 180.]);
        assert_eq!(
            replay::verify_studio_pin(&entry.path, None, None)
                .unwrap()
                .verified_checkpoints,
            1
        );
        export(entry).unwrap();
        studio.stop_play();
        studio.select_entity(None, false);
        let mut reopened = StudioComments {
            data: Some(root.clone()),
            ..Default::default()
        };
        reopened.load_entries(&studio).unwrap();
        assert_eq!(reopened.entries.len(), 1);
        let edited_pin = edit_project_pin(
            &root,
            &StudioComments::project_root(&studio),
            &reopened.entries[0].comment.comment_id,
            Some("Updated note from shared store"),
            Some(PinCategory::Gameplay),
        )
        .unwrap();
        assert_eq!(edited_pin.comment.note, "Updated note from shared store");
        assert_eq!(edited_pin.comment.category, PinCategory::Gameplay);
        StudioComments::jump(&mut studio, &reopened.entries[0].comment).unwrap();
        assert_eq!(studio.selected_entity, Some(id));
        studio.start_play().unwrap();
        dock.advance(&mut studio, 0.05, Vec2::ZERO, false);
        studio
            .set_entity_property(
                id,
                "engine.transform",
                "xy",
                serde_json::json!([64, 64]),
                None,
            )
            .unwrap();
        dock.advance(&mut studio, 0.05, Vec2::ZERO, false);
        dock.toggle(&mut studio);
        studio
            .set_camera_center(StudioComments::point(&studio).unwrap())
            .unwrap();
        dock.note = "After a temporary preview edit".into();
        dock.save(&studio, &clean).unwrap();
        let edited = &dock.entries[0];
        assert!(
            edited
                .comment
                .studio_scene
                .as_ref()
                .unwrap()
                .replay_unavailable
                .is_some()
        );
        assert!(
            edited
                .comment
                .artifacts
                .iter()
                .all(|a| !a.filename.ends_with("jsonl"))
        );
        let out = root.join("edited.zip");
        let zip = engine_debug::export_bundle_zip(
            &edited.path,
            edited.path.parent().and_then(Path::parent),
            &out,
        )
        .unwrap();
        assert!(!zip.included_files.iter().any(|a| a.ends_with("jsonl")));
        std::fs::remove_dir_all(root).unwrap();
    }
}
