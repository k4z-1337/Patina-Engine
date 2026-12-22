//! Studio's stable scene-object comment dock. It pins the paused Play moment through
//! [`StudioState::plan_live_pin`] and [`StudioState::commit_live_pin`], the calls every door
//! shares; Play's journal is kept by Play itself ([`crate::play_pins`]).
use crate::{
    StudioState,
    play_pins::{LivePinReceipt, LivePinRequest, PinError, PinTarget},
    replay::{self as studio_replay, REPLAY_CANCELLED},
    state::LogLevel,
};
use engine_core::jobs::JobCancelToken;
use engine_debug::replay::ReplayReport;
use engine_debug::{
    CommentJsonV1, PinCategory, RgbaImage,
    debug_pins::{
        history::{PinCommand, PinEntry},
        store::{
            StoredPin, export_project_pin_zip, list_project_pins, list_trashed_pins,
            studio_project_prefix,
        },
    },
};
use engine_scene::SceneEntityId;
use glam::Vec2;
use std::{
    path::PathBuf,
    sync::mpsc::{self, TryRecvError},
    time::Duration,
};

/// The actor the person's pin changes are recorded and logged as.
const STUDIO_ACTOR: &str = engine_scene::actor::STUDIO;

/// What a Verify replay reports: the replayed final state's digest and what it checked, or why
/// it stopped.
type VerifyOutcome = Result<(String, ReplayReport), String>;

/// The dock's one running Verify replay. It replays on its own thread, so Studio's UI and Play
/// keep moving. Cancel cancels it, and so does dropping the job (another project's pins,
/// Studio quitting).
struct VerifyJob {
    /// The pin being verified.
    id: String,
    rx: mpsc::Receiver<VerifyOutcome>,
    cancel: JobCancelToken,
}

impl Drop for VerifyJob {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

#[derive(Default)]
pub(crate) struct StudioComments {
    prefix: String,
    /// [`StudioState::pins_revision`] when `entries` were read: a pin from any door reads them
    /// again.
    seen_revision: u64,
    entries: Vec<StoredPin>,
    /// The project's pins in Trash, as last read with `entries`.
    trashed: Vec<StoredPin>,
    request: bool,
    note: String,
    category: PinCategory,
    editing_id: Option<String>,
    edit_note: String,
    edit_category: PinCategory,
    /// The running Verify replay, at most one at a time.
    verify: Option<VerifyJob>,
    /// The last Verify replay's pin and outcome.
    verified: Option<(String, VerifyOutcome)>,
    /// A test holds the next Verify replay's thread until it sends on this.
    #[cfg(test)]
    hold_verify: Option<mpsc::Receiver<()>>,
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
    fn project_prefix(studio: &StudioState) -> String {
        studio_project_prefix(&studio.pin_project_root())
    }
    fn load_entries(&mut self, studio: &StudioState) -> Result<(), String> {
        let project = studio.pin_project_root();
        self.prefix = studio_project_prefix(&project);
        self.seen_revision = studio.pins_revision();
        let data = studio.pin_data_root();
        self.entries = list_project_pins(&data, &project)?;
        self.trashed = list_trashed_pins(&data, &project)?;
        // A pin moved to Trash or changed elsewhere is no longer edited here.
        if let Some(id) = &self.editing_id
            && !self.entries.iter().any(|e| &e.comment.comment_id == id)
        {
            self.editing_id = None;
            self.edit_note.clear();
        }
        Ok(())
    }
    /// The pins the dock lists under Trash, by ID, as it last read them.
    #[cfg(test)]
    pub(crate) fn listed_trash(&self) -> Vec<String> {
        self.trashed
            .iter()
            .map(|e| e.comment.comment_id.clone())
            .collect()
    }
    /// The pins the dock lists, by ID, as it last read them.
    #[cfg(test)]
    pub(crate) fn listed(&self) -> Vec<String> {
        self.entries
            .iter()
            .map(|e| e.comment.comment_id.clone())
            .collect()
    }
    /// Outside Play no pin can be saved, so a pending Save is dropped.
    pub fn stop(&mut self) {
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
    pub fn capture_requested(&mut self) -> bool {
        std::mem::take(&mut self.request)
    }
    /// The dock pins the selected object, or the Preview player when nothing is selected.
    fn target(studio: &StudioState) -> PinTarget {
        studio
            .selected_entity
            .map_or(PinTarget::Player, PinTarget::Entity)
    }
    fn point(studio: &StudioState) -> Result<Vec2, String> {
        studio
            .live_pin_point(Self::target(studio))
            .map_err(|e| e.banner())
    }
    fn pin_request(&self, studio: &StudioState) -> LivePinRequest {
        LivePinRequest {
            target: Self::target(studio),
            note: self.note.clone(),
            category: self.category,
            expected_tick: None,
        }
    }
    /// Pin the paused moment `frame` shows, as the person.
    pub fn save(
        &mut self,
        studio: &mut StudioState,
        frame: &RgbaImage,
    ) -> Result<LivePinReceipt, PinError> {
        let plan = studio.plan_live_pin(&self.pin_request(studio))?;
        #[cfg(not(test))]
        let clipboard = engine_debug::SystemClipboard;
        #[cfg(test)]
        let clipboard = engine_debug::MemoryClipboard::new();
        let receipt = studio.commit_live_pin(plan, frame, &clipboard, STUDIO_ACTOR)?;
        self.entries.insert(0, receipt.pin.clone());
        // Only this pin is new: another door's pin in between reads the list again.
        if self.seen_revision.checked_add(1) == Some(receipt.pins_revision) {
            self.seen_revision = receipt.pins_revision;
        }
        self.note.clear();
        Ok(receipt)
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
        self.tick(ui.ctx(), studio);
        if (self.prefix != Self::project_prefix(studio)
            || self.seen_revision != studio.pins_revision())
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
            // The pin history both doors share. Like Ctrl+Z on the map (which stays with the
            // map's history), these take the person's own newest step; Pin history below
            // reaches any step, an agent's too.
            let undo = studio
                .pin_history
                .next_undo_by(STUDIO_ACTOR)
                .map(|e| step_text("Undo", e));
            if ui
                .add_enabled(undo.is_some(), egui::Button::new("Undo pin change"))
                .on_hover_text(undo.unwrap_or_else(|| nothing_of_yours("undo")))
                .on_disabled_hover_text(nothing_of_yours("undo"))
                .clicked()
            {
                let done = studio.undo_pin_change(STUDIO_ACTOR).map(|_| ());
                self.finish(studio, done);
            }
            let redo = studio
                .pin_history
                .next_redo_by(STUDIO_ACTOR)
                .map(|e| step_text("Redo", e));
            if ui
                .add_enabled(redo.is_some(), egui::Button::new("Redo pin change"))
                .on_hover_text(redo.unwrap_or_else(|| nothing_of_yours("redo")))
                .on_disabled_hover_text(nothing_of_yours("redo"))
                .clicked()
            {
                let done = studio.redo_pin_change(STUDIO_ACTOR).map(|_| ());
                self.finish(studio, done);
            }
            if let Some(pie) = &studio.pie {
                if pie.map.space == engine_scene::document::Space::ThreeD {
                    ui.label(format!(
                        "Tick {} · {} Hz",
                        pie.world_tick,
                        engine_scene::SCENE_HZ_3D
                    ));
                } else if let Some(recorder) = &pie.recorder {
                    ui.label(format!("Tick {} · 20 Hz", pie.world_tick));
                    // As agents read it in display.studio.play.recording.
                    if let Some(e) = studio.replay_unavailable(recorder) {
                        ui.label(e);
                    }
                }
            }
        });
        self.draw_verify(ui);
        if studio.comment_paused() {
            if let Err(refused) = studio.check_pin_space("source") {
                ui.horizontal_wrapped(|ui| {
                    ui.add_enabled(false, egui::Button::new("Save comment"))
                        .on_disabled_hover_text(refused.banner());
                    ui.label(refused.banner());
                });
            } else {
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
                    // The same check the pin runs, without a file or a render.
                    let plan = studio.plan_live_pin(&self.pin_request(studio));
                    if ui
                        .add_enabled(plan.is_ok(), egui::Button::new("Save comment"))
                        .clicked()
                    {
                        self.request = true;
                    }
                    if let Err(e) = plan
                        && !self.note.trim().is_empty()
                    {
                        ui.label(e.banner());
                    }
                });
            }
        }
        let mut pending_edit: Option<(String, String, PinCategory)> = None;
        let mut cancel_edit = false;
        let mut begin_edit: Option<(String, String, PinCategory)> = None;
        let mut move_to_trash: Option<String> = None;
        let mut restore: Option<String> = None;
        let mut verify: Option<StoredPin> = None;
        let destructive = format!(
            "Destructive: {}",
            engine_scene::tier::description(PinCommand::Trash.id()).unwrap_or_default()
        );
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
                    studio.last_error_banner = export(studio, &entry.comment.comment_id).err();
                }
                if entry.has_replay()
                    && ui
                        .add_enabled(self.verify.is_none(), egui::Button::new("Verify replay"))
                        .on_hover_text(
                            "Replay this pin's journal and check every state digest, as \
                             debug_pins verify_replay does. Studio keeps running while it \
                             replays.",
                        )
                        .clicked()
                {
                    verify = Some(entry.clone());
                }
                if ui
                    .small_button("Move to Trash")
                    .on_hover_text(&destructive)
                    .clicked()
                {
                    move_to_trash = Some(entry.comment.comment_id.clone());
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
        if !self.trashed.is_empty() {
            egui::CollapsingHeader::new(format!("Trash ({})", self.trashed.len()))
                .id_salt("pin_trash")
                .show(ui, |ui| {
                    for pin in &self.trashed {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(&pin.comment.comment_id);
                            ui.label(format!(
                                "{} · tick {}",
                                pin.comment.category.label(),
                                pin.comment.paused_at_fixed_tick
                            ));
                            if ui.small_button("Restore").clicked() {
                                restore = Some(pin.comment.comment_id.clone());
                            }
                            ui.label(&pin.comment.note);
                        });
                    }
                });
        }
        let step = self.draw_history(ui, studio);
        if let Some(pin) = verify {
            studio.last_error_banner = self.start_verify(studio, &pin).err();
        }
        if let Some((entry, undo)) = step {
            let done = if undo {
                studio.undo_pin_entry(entry, STUDIO_ACTOR)
            } else {
                studio.redo_pin_entry(entry, STUDIO_ACTOR)
            };
            self.finish(studio, done.map(|_| ()));
        }
        if let Some(id) = move_to_trash {
            let moved = studio.trash_pin(&id, STUDIO_ACTOR, false).map(|_| ());
            self.finish(studio, moved);
        }
        if let Some(id) = restore {
            let restored = studio.restore_pin(&id, STUDIO_ACTOR, false).map(|_| ());
            self.finish(studio, restored);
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
        if let Some((id, note, cat)) = pending_edit
            && let Err(e) = self.edit(studio, &id, &note, cat)
        {
            studio.last_error_banner = Some(e);
        }
    }
    /// Start verifying `pin`'s replay on its own thread, with the verifier `debug_pins`
    /// `verify_replay` picks for it ([`StoredPin::is_studio_play`]). A Studio Play pin replays
    /// as `patina-studio --verify-replay` does: a fresh Studio opens the saved project and the
    /// pin's own map (that map alone when no project is open) and replays the journal, checking
    /// every state digest. A pin an agent's `debug_session` recorded replays its isolated
    /// debugger against the map shown, as a hosted agent's `verify_replay` does.
    pub(crate) fn start_verify(
        &mut self,
        studio: &StudioState,
        pin: &StoredPin,
    ) -> Result<(), String> {
        if let Some(job) = &self.verify {
            return Err(format!(
                "Verify replay of {} is still running; wait for it or Cancel it",
                job.id
            ));
        }
        let id = pin.comment.comment_id.clone();
        let comment_dir = pin.comment_dir.clone();
        let project = studio.files.project_root.clone();
        // A map key is project-relative, or with no project open the map's own path; a key
        // naming no file there is the built-in sample, which the verifier starts from.
        let scene: Option<PathBuf> =
            pin.comment
                .studio_scene
                .as_ref()
                .and_then(|scene| match &project {
                    Some(root) => Some(root.join(&scene.map)),
                    None => Some(PathBuf::from(&scene.map)).filter(|p| p.is_file()),
                });
        // An isolated pin replays against copies of the map shown, made here on the UI thread.
        let isolated = (!pin.is_studio_play()).then(|| {
            (
                pin.clone(),
                studio.doc.clone(),
                studio.registry.clone(),
                studio.prefabs.clone(),
                studio.pin_project_root(),
            )
        });
        let cancel = JobCancelToken::new();
        let token = cancel.clone();
        let (tx, rx) = mpsc::channel();
        #[cfg(test)]
        let hold = self.hold_verify.take();
        std::thread::Builder::new()
            .name("patina-verify-replay".into())
            .spawn(move || {
                #[cfg(test)]
                if let Some(hold) = hold {
                    // A test's gate: a dropped sender releases it too, and a verify run on
                    // the UI thread by mistake is released by the timeout, failing the test.
                    let _ = hold.recv_timeout(Duration::from_secs(20));
                }
                let out = match &isolated {
                    Some((pin, doc, registry, prefabs, root)) => {
                        engine_mcp::embed::verify_isolated_pin(
                            pin, doc, registry, prefabs, root, &token,
                        )
                    }
                    None => studio_replay::verify_studio_pin_cancellable(
                        &comment_dir,
                        project.as_deref(),
                        scene.as_deref(),
                        false,
                        &token,
                    ),
                };
                // The dock may have gone or moved on; then nobody waits for the outcome.
                let _ = tx.send(out);
            })
            .map_err(|e| format!("Could not start Verify replay of {id}: {e}"))?;
        self.verify = Some(VerifyJob { id, rx, cancel });
        self.verified = None;
        Ok(())
    }
    /// Take the running Verify replay's outcome when it has one, and log it.
    fn poll_verify(&mut self, ctx: &egui::Context, studio: &mut StudioState) {
        let Some(job) = &self.verify else {
            return;
        };
        let out = match job.rx.try_recv() {
            Ok(out) => out,
            Err(TryRecvError::Empty) => {
                ctx.request_repaint_after(Duration::from_millis(100));
                return;
            }
            Err(TryRecvError::Disconnected) => Err("Verify replay stopped without a result".into()),
        };
        let id = job.id.clone();
        self.verify = None;
        let (level, line) = verify_line(&id, &out);
        studio.log(level, format!("{STUDIO_ACTOR} {line}"));
        self.verified = Some((id, out));
    }
    /// Pin history: every step of the history both doors share, newest first, each with its
    /// own Undo or Redo, as the map's Undo History panel (ADR-0014 (g)). The step clicked, and
    /// whether to undo it.
    fn draw_history(&self, ui: &mut egui::Ui, studio: &StudioState) -> Option<(u64, bool)> {
        let history = &studio.pin_history;
        if history.undo_entries().is_empty() && history.redo_entries().is_empty() {
            return None;
        }
        let mut step = None;
        egui::CollapsingHeader::new("Pin history")
            .id_salt("pin_history")
            .show(ui, |ui| {
                for (entries, undo, way) in [
                    (history.undo_entries(), true, "Undo"),
                    (history.redo_entries(), false, "Redo"),
                ] {
                    for e in entries.iter().rev() {
                        ui.horizontal_wrapped(|ui| {
                            if ui
                                .small_button(format!("{way} step {}", e.entry))
                                .on_hover_text(step_text(way, e))
                                .clicked()
                            {
                                step = Some((e.entry, undo));
                            }
                            ui.label(format!("{} {}", e.actor, e.label));
                        });
                    }
                }
            });
        step
    }
    /// What the dock does every frame, drawn or not: a running Verify replay is polled, so its
    /// outcome reaches the console while another drawer tab shows, and another project's pins
    /// cancel it. [`Self::draw`] runs it too.
    pub(crate) fn tick(&mut self, ctx: &egui::Context, studio: &mut StudioState) {
        if self.prefix != Self::project_prefix(studio) {
            // Another project's pins: a verify of this one's stops (dropping it cancels).
            self.verify = None;
            self.verified = None;
        }
        self.poll_verify(ctx, studio);
    }
    /// The running Verify replay with its Cancel, or the last one's outcome.
    fn draw_verify(&mut self, ui: &mut egui::Ui) {
        if let Some(job) = &self.verify {
            let cancelling = job.cancel.is_cancelled();
            ui.horizontal_wrapped(|ui| {
                ui.spinner();
                ui.label(if cancelling {
                    format!("Cancelling Verify replay of {}…", job.id)
                } else {
                    format!("Verifying replay of {}…", job.id)
                });
                if ui
                    .add_enabled(!cancelling, egui::Button::new("Cancel"))
                    .clicked()
                {
                    job.cancel.cancel();
                }
            });
        } else if let Some((id, out)) = &self.verified {
            ui.label(verify_line(id, out).1);
        }
    }
    /// The last Verify replay's pin and outcome.
    #[cfg(test)]
    pub(crate) fn verified(&self) -> Option<&(String, VerifyOutcome)> {
        self.verified.as_ref()
    }
    /// After the person's trash, restore, undo or redo: the list read again, or the refusal in
    /// the banner.
    fn finish(
        &mut self,
        studio: &mut StudioState,
        done: Result<(), engine_debug::debug_pins::history::PinRefusal>,
    ) {
        studio.last_error_banner = match done {
            Ok(()) => self.load_entries(studio).err(),
            Err(e) => Some(e.banner()),
        };
    }
    /// The person's Save of an edited pin note and category.
    fn edit(
        &mut self,
        studio: &mut StudioState,
        id: &str,
        note: &str,
        category: PinCategory,
    ) -> Result<(), String> {
        // An edit is one step of the pin history both doors share, so it moves the pins
        // revision as an agent's edit does.
        let before = studio.pins_revision();
        let updated = studio
            .edit_pin(id, Some(note), Some(category), STUDIO_ACTOR, false)
            .map_err(|e| e.banner())?;
        // Only this edit is new: another door's change in between reads the list again.
        if self.seen_revision == before {
            self.seen_revision = updated.revision;
        }
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.comment.comment_id == updated.pin.comment.comment_id)
        {
            slot.comment = updated.pin.comment;
        }
        self.editing_id = None;
        self.edit_note.clear();
        Ok(())
    }
}
/// How the dock and the console report a Verify replay's outcome.
fn verify_line(id: &str, out: &VerifyOutcome) -> (LogLevel, String) {
    match out {
        Ok((digest, report)) => (
            LogLevel::Info,
            format!(
                "verified {id}: {} checkpoints across {} fixed ticks, final state {}",
                report.verified_checkpoints,
                report.simulated_ticks,
                digest.get(..16).unwrap_or(digest)
            ),
        ),
        Err(e) if e == REPLAY_CANCELLED => {
            (LogLevel::Info, format!("cancelled Verify replay of {id}"))
        }
        Err(e) => (LogLevel::Warn, format!("could not verify {id}: {e}")),
    }
}
/// Why Undo or Redo pin change is unavailable while the history may hold others' steps.
fn nothing_of_yours(verb: &str) -> String {
    format!("No pin change of yours to {verb}. Pin history lists every step, an agent's too.")
}
/// What an Undo or Redo pin change button would take back or do again, naming its actor:
/// "Undo stdio:artist's Move to Trash of DBG-… (step 3)".
fn step_text(way: &str, e: &PinEntry) -> String {
    let what = match e.command {
        PinCommand::CreateLive | PinCommand::Create => "pin",
        PinCommand::Edit => "edit",
        PinCommand::Trash => "Move to Trash",
        PinCommand::Restore => "Restore",
        PinCommand::Undo => "undo",
        PinCommand::Redo => "redo",
    };
    format!(
        "{way} {}'s {what} of {} (step {})",
        e.actor, e.pin_id, e.entry
    )
}
/// Write the pin's allow-listed ZIP to its session's `exports` folder.
fn export(studio: &StudioState, id: &str) -> Result<(), String> {
    export_project_pin_zip(&studio.pin_data_root(), &studio.pin_project_root(), id).map(|_| ())
}

#[cfg(test)]
mod coordinates;

#[cfg(test)]
mod trash;

#[cfg(test)]
mod verify;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{play_pins::PlayRecorder, replay};
    use engine_debug::BuildProvenanceV1;
    use std::path::Path;

    fn recorder(studio: &StudioState) -> &PlayRecorder {
        studio.pie.as_ref().unwrap().recorder.as_ref().unwrap()
    }

    /// The journal is read back from `data`'s only session with its wall-clock start set to 0.
    fn recorded_session(data: &Path) -> (String, String) {
        let sessions: Vec<_> = std::fs::read_dir(data.join("debug-sessions"))
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        assert_eq!(sessions.len(), 1, "{sessions:?}");
        let journal = std::fs::read_to_string(sessions[0].join("session_journal.jsonl")).unwrap();
        let (header, rest) = journal.split_once('\n').unwrap();
        let key = "\"starting_unix_secs\":";
        let at = header.find(key).unwrap() + key.len();
        let digits = header[at..].find(|c: char| !c.is_ascii_digit()).unwrap();
        let header = format!("{}0{}", &header[..at], &header[at + digits..]);
        let save =
            std::fs::read_to_string(sessions[0].join("starting_save_redacted.json")).unwrap();
        (format!("{header}\n{rest}"), save)
    }

    /// The sample with a brick wall to hit and a greeting on the signpost to interact with.
    fn golden_fixture() -> (StudioState, SceneEntityId) {
        let (mut studio, wall) = crate::replay::tests::walled();
        let path = "behaviors/guide.pscript".to_owned();
        let sign = studio
            .doc
            .entities
            .values_mut()
            .find(|e| e.prefab.as_deref() == Some("prop.signpost"))
            .unwrap();
        sign.components
            .insert("patina.behavior".into(), serde_json::json!({"asset": path}));
        let doc = crate::script_workspace::ScriptDocument::new(
            path.clone(),
            include_str!(
                "../../../tools/distribution/templates/Meadowbrook/behaviors/guide.pscript"
            )
            .to_owned(),
            true,
            &studio.scripts.drafts.behavior_registry,
        );
        assert!(
            doc.compile.artifact.is_some(),
            "{:?}",
            doc.compile.diagnostics
        );
        studio.scripts.drafts.documents.insert(path, doc);
        studio.scripts.recompile_all_package();
        (studio, wall)
    }

    /// Recorded by the recorder before it moved into Play (`crate::play_pins`): a scripted
    /// 61-tick run with two movement changes, an interact and a queued hit. Moving the
    /// recorder must leave every byte of the journal and the starting save as they were.
    #[test]
    fn studio_play_journal_and_starting_save_bytes_are_golden() {
        let data = tempfile::tempdir().unwrap();
        let (mut studio, wall) = golden_fixture();
        studio.start_play().unwrap();
        studio.pin_store_root = Some(data.path().to_owned());
        for frame in 1..=61_u32 {
            let movement = match frame {
                ..10 => Vec2::X,
                10..40 => Vec2::new(-1.0, -0.25),
                _ => Vec2::ZERO,
            };
            if frame == 30 {
                studio
                    .queue_hit_in_play(crate::replay::PlayHit {
                        target: wall,
                        kind: engine_destruction::journal::DamageKind::Melee,
                        amount: 400.0,
                        position: [160.0, 88.0],
                    })
                    .unwrap();
            }
            studio.advance_play(0.05, movement, frame == 45);
        }
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, 61);
        assert_eq!(studio.play_recording_tick(), Some(61));
        studio.stop_play();
        let (journal, save) = recorded_session(data.path());
        let profile = BuildProvenanceV1::default().build_profile;
        let golden = GOLDEN_JOURNAL.replace(
            "\"build_profile\":\"debug\"",
            &format!("\"build_profile\":\"{profile}\""),
        );
        assert_eq!(journal, golden);
        assert_eq!(save, GOLDEN_SAVE);
    }
    /// The header is normalised to `starting_unix_secs` 0 and a `debug` build profile.
    const GOLDEN_JOURNAL: &str = r#"{"kind":"header","schema_version":1,"fixed_hz":20,"session_seed":0,"encounter_seed":0,"starting_unix_secs":0,"starting_area":"Meadowbrook Sample","build":{"engine_git_sha":"unknown","game_git_sha":"unknown","git_dirty":false,"build_profile":"debug"}}
{"kind":"tick","tick":1,"input":{"movement":[1.0,0.0]}}
{"kind":"tick","tick":10,"input":{"movement":[-1.0,-0.25]}}
{"kind":"tick","tick":30,"intents":[{"action":"hit","amount":400.0,"kind":"melee","position":[160.0,88.0],"target":12}]}
{"kind":"tick","tick":40,"input":{"movement":[0.0,0.0]}}
{"kind":"tick","tick":45,"intents":[{"action":"interact","target":4}]}
{"kind":"tick","tick":60,"digest":"cf26d0eccb919685413a1a1b628fbdf456c336bbc814e924742f1e8d2670b401"}
"#;
    const GOLDEN_SAVE: &str = r#"{"studio_project_digest":"b3f4ec443c04562d666ea84370d64ca9778b493bc1d6221db888ef68ef72e2a7"}"#;

    /// The dock's Save and a direct call with another actor pin the same paused moment through
    /// one function: the same tick, point, camera, scene and journal, differing only in what
    /// names the pin and when. The dock shows the other door's pin on its next draw.
    #[test]
    fn the_dock_and_a_direct_call_pin_one_paused_moment_alike() {
        use crate::play_pins::{LivePinRequest, PinTarget};
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.path().to_owned());
        studio.start_play().unwrap();
        for _ in 0..61 {
            studio.advance_play(0.05, Vec2::X, false);
        }
        let mut dock = StudioComments::default();
        dock.toggle(&mut studio);
        let guide = studio.selected_entity.unwrap();
        studio
            .set_camera_center(StudioComments::point(&studio).unwrap())
            .unwrap();
        let frame = RgbaImage::solid(640, 360, [30, 80, 50, 255]);

        // The person's door trims the note and caps it as an agent's is.
        for (note, got) in [(" \n ", "0 bytes"), (&*"x".repeat(4097), "4097 bytes")] {
            dock.note = note.to_owned();
            let refused = dock.save(&mut studio, &frame).unwrap_err();
            assert_eq!((refused.code, refused.path), ("invalid_arguments", "note"));
            assert_eq!(refused.got, got);
        }
        assert_eq!(studio.pins_revision(), 0);
        assert!(
            !data
                .path()
                .join("debug-sessions")
                .read_dir()
                .unwrap()
                .any(|session| { session.unwrap().path().join("comments").exists() })
        );
        dock.note = "  Guide by the path \n".into();
        let person = dock.save(&mut studio, &frame).unwrap();
        assert_eq!(person.pin.comment.note, "Guide by the path");
        assert!(dock.note.is_empty());

        let mut request = LivePinRequest {
            target: PinTarget::Entity(guide),
            note: "Seen by an agent".into(),
            category: PinCategory::default(),
            expected_tick: Some(60),
        };
        let stale = studio.plan_live_pin(&request).unwrap_err();
        assert_eq!(
            (stale.code, stale.path, &*stale.expected, &*stale.got),
            ("pin_tick_conflict", "expected_tick", "60", "61")
        );
        request.expected_tick = Some(61);
        let plan = studio.plan_live_pin(&request).unwrap();
        let clipboard = engine_debug::MemoryClipboard::new();
        let agent = studio
            .commit_live_pin(plan, &frame, &clipboard, "agent")
            .unwrap();
        assert_eq!((person.pins_revision, agent.pins_revision), (1, 2));
        for (actor, pin) in [("studio", &person.pin), ("agent", &agent.pin)] {
            assert!(pin.has_replay());
            assert_eq!(pin.comment.paused_at_fixed_tick, 61);
            assert_eq!(pin.comment.session_id, recorder(&studio).id);
            let line = format!("{actor} pinned {} at tick 61", pin.comment.comment_id);
            assert!(studio.console.iter().any(|e| e.text == line), "{line}");
            let report = replay::verify_studio_pin(&pin.comment_dir, None, None).unwrap();
            assert_eq!(report.simulated_ticks, 61);
        }
        let same = |pin: &StoredPin| {
            let mut v = serde_json::to_value(&pin.comment).unwrap();
            let fields = v.as_object_mut().unwrap();
            for key in ["comment_id", "created_at_utc", "save_latency_ms", "note"] {
                fields.remove(key).unwrap();
            }
            // The annotated frame's badge names the pin.
            fields["artifacts"]
                .as_array_mut()
                .unwrap()
                .retain(|a| a["filename"] != "frame_annotated.png");
            v
        };
        assert_eq!(same(&person.pin), same(&agent.pin));

        // No Refresh: the dock reads the store again because the pins revision moved.
        assert_eq!(dock.entries.len(), 1);
        let ctx = egui::Context::default();
        ctx.run_ui(egui::RawInput::default(), |ui| dock.draw(ui, &mut studio))
            .textures_delta
            .clear();
        let shown: Vec<_> = dock.entries.iter().map(|e| &e.comment.comment_id).collect();
        assert_eq!(shown.len(), 2, "{shown:?}");
        assert!(shown.contains(&&agent.pin.comment.comment_id));

        // The person's edit moves the pins revision, as an agent's edit of the pin does, and
        // the dock that made it stays current without reading the store again.
        let id = agent.pin.comment.comment_id.clone();
        dock.edit(
            &mut studio,
            &id,
            "Edited by the person",
            PinCategory::Gameplay,
        )
        .unwrap();
        assert_eq!(studio.pins_revision(), 3);
        assert_eq!(dock.seen_revision, 3);
        let edited = dock.entries.iter().find(|e| e.comment.comment_id == id);
        assert_eq!(
            edited.map(|e| e.comment.note.as_str()),
            Some("Edited by the person")
        );
    }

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
        studio.pin_store_root = Some(data.path().to_owned());
        studio.advance_play(0., Vec2::ZERO, true);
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
        assert_eq!(recorder(&studio).interactions, 1);

        studio.undo.end_gesture(gesture);
        frame(&mut studio, &mut state, false);
        frame(&mut studio, &mut state, true);
        assert!(state.visible_panels.contains(&"comments"));
        assert!(studio.comment_paused());
        assert_eq!(recorder(&studio).interactions, 1);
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
        assert_eq!(recorder(&studio).interactions, 1);
    }

    #[test]
    fn comment_pause_keeps_partial_ticks_and_inputs_until_a_successful_stop() {
        use engine_scene::viewport::{ViewportOp, studio::StudioPatch};

        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.start_play().unwrap();
        studio.pin_store_root = Some(data.path().to_owned());
        let mut dock = StudioComments::default();
        studio.advance_play(0.02, Vec2::ZERO, true);
        let pending = |studio: &StudioState| {
            let log = recorder(studio);
            (
                studio.pie.as_ref().unwrap().world_tick,
                log.accumulator.to_bits(),
                log.interactions,
            )
        };
        let before = pending(&studio);
        assert_eq!(before, (0, f64::from(0.02_f32).to_bits(), 1));
        dock.toggle(&mut studio);
        studio.advance_play(0.1, Vec2::X, true);
        studio.step_play(0.1, Vec2::X);
        assert_eq!(
            studio.pie.as_ref().unwrap().elapsed_secs.to_bits(),
            0_f32.to_bits()
        );
        assert_eq!(pending(&studio), before);

        let undo = ViewportOp::Undo {};
        studio
            .apply_viewport(&[undo], studio.view_revision(), false)
            .unwrap();
        assert!(!studio.comment_paused());
        studio.advance_play(0.04, Vec2::ZERO, false);
        assert_eq!(pending(&studio).0, 1);
        assert_eq!(pending(&studio).2, 0);
        studio.advance_play(0., Vec2::ZERO, true);
        studio
            .apply_viewport(&[ViewportOp::Redo {}], studio.view_revision(), false)
            .unwrap();
        assert!(studio.comment_paused());

        let live = studio.controls();
        let before = pending(&studio);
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
        assert_eq!(pending(&studio), before);

        studio.apply_viewport(&[stop], revision, false).unwrap();
        assert!(token.is_cancelled());
        assert!(!studio.comment_paused());
        // Stop and Undo Stop can both arrive before the next UI frame.
        studio
            .apply_viewport(&[undo], studio.view_revision(), false)
            .unwrap();
        assert_eq!(studio.controls(), live);
        // Undo Stop starts a fresh Play, which records from its first frame.
        assert!(studio.pie.as_ref().unwrap().recorder.is_none());
        dock.note = "Before the first frame".into();
        let stale = dock.save(&mut studio, &RgbaImage::solid(640, 360, [0, 0, 0, 255]));
        assert_eq!(stale.unwrap_err().code, "recording_not_started");
        studio.advance_play(0.1, Vec2::ZERO, true);
        assert_eq!(pending(&studio), (0, 0_f64.to_bits(), 0));
        let pie = studio.pie.as_ref().unwrap();
        assert!(!pie.session.cancel_token.is_cancelled());
        assert!(recorder(&studio).journaling());
    }

    /// Without a running preview, advancing the recorder does nothing.
    #[test]
    fn advance_without_active_pie_is_noop() {
        let mut studio = StudioState::new_with_sample();
        assert!(studio.pie.is_none());
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!("studio-comments-nopie-{}", std::process::id()));
        studio.pin_store_root = Some(root.clone());
        studio.advance_play(0.05, Vec2::ZERO, false);
        assert!(studio.pie.is_none());
        assert!(!root.exists());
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
        studio.pin_store_root = Some(root.clone());
        let ticks = |studio: &StudioState| {
            (
                studio.play_recording_tick().unwrap(),
                studio.pie.as_ref().unwrap().script_tick,
            )
        };
        let run = |studio: &mut StudioState| {
            for _ in 0..4 {
                studio.advance_play(0.1, Vec2::X, false);
            }
        };
        run(&mut studio);
        let before = ticks(&studio);
        assert_eq!(before.0, 8);
        assert!(!studio.game_menu_open());
        assert_eq!(studio.game_menu_key(), Some(MenuChange::Opened));
        assert!(studio.game_menu_open());
        for _ in 0..20 {
            studio.advance_play(0.1, Vec2::X, true);
        }
        assert_eq!(ticks(&studio), before, "no tick runs under the menu");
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
        run(&mut studio);
        assert_eq!(ticks(&studio).0, 16, "Play runs on once it closes");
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
        studio.pin_store_root = Some(project.path().join("comments"));
        let tick = studio.pie.as_ref().unwrap().script_tick;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        loop {
            studio.advance_play(0.1, Vec2::ZERO, false);
            let pie = studio.pie.as_ref().unwrap();
            assert_eq!(pie.script_tick, tick);
            let audio = pie.session.app.resources.get::<Audio>().unwrap();
            if audio.resident_decoded_bytes() > 0 {
                break;
            }
            assert!(std::time::Instant::now() < deadline, "{:?}", studio.console);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        studio.advance_play(0.1, Vec2::ZERO, false);
        assert_eq!(studio.game_menu_back(), Some(MenuChange::Page));
        assert_eq!(studio.game_menu_back(), Some(MenuChange::Closed));
        studio.advance_play(0.1, Vec2::ZERO, false);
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
        studio.pin_store_root = Some(root.clone());
        let mut dock = StudioComments::default();
        for i in 0..120 {
            studio.advance_play(
                if i % 2 == 0 { 0.015 } else { 0.036 },
                if i < 60 { Vec2::X } else { Vec2::ZERO },
                i == 65,
            );
        }
        assert_eq!(studio.play_recording_tick(), Some(61));
        dock.toggle(&mut studio);
        studio.advance_play(1., Vec2::Y, true);
        assert_eq!(studio.play_recording_tick(), Some(61));
        let id = studio.selected_entity.unwrap();
        studio
            .set_camera_center(StudioComments::point(&studio).unwrap())
            .unwrap();
        dock.note = "Crossing the east threshold".into();
        let clean = RgbaImage::solid(640, 360, [30, 80, 50, 255]);
        dock.save(&mut studio, &clean).unwrap();
        let entry = &dock.entries[0];
        assert_eq!(entry.comment.paused_at_fixed_tick, 61);
        assert_eq!(
            entry.comment.studio_scene.as_ref().unwrap().scene_entity_id,
            Some(id.0)
        );
        assert_eq!(entry.comment.pin.window_physical_px, [320., 180.]);
        assert_eq!(
            replay::verify_studio_pin(&entry.comment_dir, None, None)
                .unwrap()
                .verified_checkpoints,
            1
        );
        export(&studio, &entry.comment.comment_id).unwrap();
        studio.stop_play();
        studio.select_entity(None, false);
        let mut reopened = StudioComments::default();
        reopened.load_entries(&studio).unwrap();
        assert_eq!(reopened.entries.len(), 1);
        let pin_id = reopened.entries[0].comment.comment_id.clone();
        let edited_pin = studio
            .edit_pin(
                &pin_id,
                Some("Updated note from shared store"),
                Some(PinCategory::Gameplay),
                STUDIO_ACTOR,
                false,
            )
            .unwrap()
            .pin;
        assert_eq!(edited_pin.comment.note, "Updated note from shared store");
        assert_eq!(edited_pin.comment.category, PinCategory::Gameplay);
        // The edit is one step of the shared pin history: it undoes and redoes.
        let note = |studio: &StudioState| {
            engine_debug::debug_pins::store::find_project_pin(
                &root,
                &studio.pin_project_root(),
                &pin_id,
            )
            .unwrap()
            .comment
        };
        let undone = studio.undo_pin_change(STUDIO_ACTOR).unwrap();
        assert_eq!(undone.pin.comment.note, "Crossing the east threshold");
        let restored = note(&studio);
        assert_eq!(
            (restored.note.as_str(), restored.category),
            ("Crossing the east threshold", PinCategory::default())
        );
        studio.redo_pin_change(STUDIO_ACTOR).unwrap();
        assert_eq!(note(&studio).note, "Updated note from shared store");
        StudioComments::jump(&mut studio, &reopened.entries[0].comment).unwrap();
        assert_eq!(studio.selected_entity, Some(id));
        studio.start_play().unwrap();
        studio.advance_play(0.05, Vec2::ZERO, false);
        studio
            .set_entity_property(
                id,
                "engine.transform",
                "xy",
                serde_json::json!([64, 64]),
                None,
            )
            .unwrap();
        studio.advance_play(0.05, Vec2::ZERO, false);
        dock.toggle(&mut studio);
        studio
            .set_camera_center(StudioComments::point(&studio).unwrap())
            .unwrap();
        dock.note = "After a temporary preview edit".into();
        dock.save(&mut studio, &clean).unwrap();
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
            &edited.comment_dir,
            edited.comment_dir.parent().and_then(Path::parent),
            &out,
        )
        .unwrap();
        assert!(!zip.included_files.iter().any(|a| a.ends_with("jsonl")));
        std::fs::remove_dir_all(root).unwrap();
    }
}
