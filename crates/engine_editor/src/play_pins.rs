//! Studio Play's 20 Hz journal recorder, and the one function that pins a paused Play moment.
//!
//! The recorder lives in the running preview ([`crate::state::LivePieRuntime`]), so it starts
//! and ends with Play and travels with it, and Play's own `world_tick` is the only tick the
//! journal, the dock and a pin read. The pin is planned without touching disk or rendering
//! ([`StudioState::plan_live_pin`]) and then written ([`StudioState::commit_live_pin`]); the
//! person's Comments dock pins through the same two calls an agent will.
//!
//! Native only, like the Comments dock: Studio on the web records no Play, so the identical
//! journal bytes on `wasm32` that the engine's own replay goldens prove cannot be shown for
//! Studio Play journals.
use crate::{
    StudioState,
    replay::{self, StudioIntent},
};
use engine_core::{Transform, ViewportConfig};
use engine_debug::{
    BuildProvenanceV1, CameraSnapshotV1, ClipboardProvider, HAssumptionSource, PinCategory,
    PinKind, PinSpace, ResolvedPin2d, RgbaImage,
    debug_pins::{
        WritePinBundleArgs,
        bundle::{StudioSceneRef, write_studio_pin_bundle},
        history::{PinCommand, PinRefusal, create_label},
        store::{MAX_NOTE_BYTES, StoredPin, resolve_data_root, studio_project_prefix},
    },
    replay::{JournalWriter, ReplayGame, SessionHeader},
};
use engine_render::ViewportLayout;
use engine_scene::{LdtkEntityMeta, SceneEntityId};
use glam::{UVec2, Vec2};
use serde_json::{Value, json};
use std::{
    collections::BTreeMap,
    fs::File,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

/// Why a recording keeps only screenshots after a temporary edit or a hot reload.
const PREVIEW_CHANGED: &str = "The preview changed through a temporary property edit or a \
     hot-reloaded script. This pin contains a screenshot only.";

/// The journal of one Play session, kept by that Play ([`crate::state::LivePieRuntime`]).
pub(crate) struct PlayRecorder {
    /// The session folder's name, `studio-<project prefix><nanos>-<pid>`.
    pub(crate) id: String,
    pub(crate) dir: PathBuf,
    writer: Option<JournalWriter<File>>,
    /// Why this session no longer journals, once it does not.
    pub(crate) recording_error: Option<String>,
    script_revisions: BTreeMap<String, u64>,
    /// Seconds toward the next 20 Hz step.
    pub(crate) accumulator: f64,
    /// Interact presses waiting for the next step.
    pub(crate) interactions: u64,
    /// The last tick the journal holds: Play's tick when the recorder began, then each tick
    /// it recorded. A pin at any other tick would replay to a moment nobody saw.
    last_recorded_tick: u64,
}

impl PlayRecorder {
    /// Whether a pin made now would carry the journal.
    pub(crate) fn journaling(&self) -> bool {
        self.writer.is_some()
    }
}

/// What a pin points at: Studio's no-selection default is the Preview player.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PinTarget {
    Player,
    Entity(SceneEntityId),
}

impl PinTarget {
    fn scene_entity(self) -> Option<SceneEntityId> {
        match self {
            Self::Player => None,
            Self::Entity(id) => Some(id),
        }
    }
}

/// A request to pin the paused Play moment, from either door.
#[derive(Debug, Clone)]
pub(crate) struct LivePinRequest {
    pub(crate) target: PinTarget,
    pub(crate) note: String,
    pub(crate) category: PinCategory,
    /// The paused tick the caller saw; a different live tick refuses the pin.
    pub(crate) expected_tick: Option<u64>,
}

/// A checked pin, ready to write: everything but the frame.
#[derive(Debug, Clone)]
pub(crate) struct LivePinPlan {
    pub(crate) target: PinTarget,
    pub(crate) tick: u64,
    pub(crate) session_id: String,
    pub(crate) session_dir: PathBuf,
    pub(crate) note: String,
    pub(crate) category: PinCategory,
    pub(crate) resolved: ResolvedPin2d,
    pub(crate) camera: CameraSnapshotV1,
    pub(crate) scene: StudioSceneRef,
}

/// A written pin.
#[derive(Debug, Clone)]
pub(crate) struct LivePinReceipt {
    pub(crate) pin: StoredPin,
    /// [`StudioState::pins_revision`] after this pin.
    pub(crate) pins_revision: u64,
    /// The pin history entry that records it: the step Undo pin change or an agent's `undo`
    /// takes back.
    pub(crate) entry: u64,
}

/// A refused pin, with what an agent or the dock's banner needs to fix it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct PinError {
    pub(crate) code: &'static str,
    pub(crate) path: &'static str,
    pub(crate) message: String,
    pub(crate) expected: String,
    pub(crate) got: String,
    pub(crate) hint: &'static str,
}

impl PinError {
    fn new(
        code: &'static str,
        path: &'static str,
        message: impl Into<String>,
        expected: impl Into<String>,
        got: impl Into<String>,
        hint: &'static str,
    ) -> Self {
        Self {
            code,
            path,
            message: message.into(),
            expected: expected.into(),
            got: got.into(),
            hint,
        }
    }

    /// What the dock's banner shows.
    pub(crate) fn banner(&self) -> String {
        format!("{} {}", self.message, self.hint)
    }

    /// The refusal as an agent reads it: nothing was changed.
    pub(crate) fn wire(&self) -> Value {
        json!({
            "code": self.code, "path": self.path, "mutated": false, "message": self.message,
            "expected": self.expected, "got": self.got, "hint": self.hint,
        })
    }
}

impl From<PinRefusal> for PinError {
    fn from(e: PinRefusal) -> Self {
        let e = e.into_detail();
        Self::new(e.code, e.path, e.message, e.expected, e.got, e.hint)
    }
}

impl LivePinPlan {
    /// The pin as `debug_pins` reports it, planned (`receipt` `None`) or written. Ticks keep the
    /// JSON number every `debug_pins` result gives them; the pin counter is a decimal string.
    pub(crate) fn wire(
        &self,
        receipt: Option<&LivePinReceipt>,
        pins_revision: u64,
        actor: &str,
    ) -> Value {
        let target = match self.target {
            PinTarget::Player => json!("player"),
            PinTarget::Entity(id) => json!({"entity": id.0.to_string()}),
        };
        let pin = receipt.map(|r| &r.pin);
        json!({
            "mutated": receipt.is_some(),
            "dry_run": receipt.is_none(),
            "source": "studio_play",
            "id": pin.map(|p| &p.comment.comment_id),
            "session_id": self.session_id,
            "tick": self.tick,
            "category": self.category.label(),
            "note": self.note,
            "map": self.scene.map,
            "target": target,
            "window_px": self.resolved.window_physical_px,
            "plane_xy": self.resolved.plane_xy,
            "tile_coord": self.resolved.tile_coord,
            "has_replay": pin.map_or(self.scene.replay_unavailable.is_none(), StoredPin::has_replay),
            "replay_unavailable": self.scene.replay_unavailable,
            "artifacts": pin.map(|p| &p.comment.artifacts),
            "actor": actor,
            "pins_revision": pins_revision.to_string(),
            "op": "create",
            "command": PinCommand::CreateLive.id(),
            "entry": receipt.map(|r| r.entry.to_string()),
            "tier": "write",
            "trashed": false,
            // The label the history records; a plan has no ID to name yet.
            "label": pin.map(|p| create_label(&p.comment)),
        })
    }
}

struct RecordedTickOutcome {
    interacted: Option<SceneEntityId>,
    dialogue: Option<(String, String)>,
}

fn play_tick_overflow(cur: u64, ticks: u32) -> Value {
    PinError::new(
        "play_tick_overflow",
        "play.ticks",
        "Requested ticks exceed the Play session's u64 clock budget.",
        "ticks within u64 clock budget",
        format!("tick {cur} + {ticks}"),
        "Restart Play with viewport.studio {playing:false} then {playing:true}.",
    )
    .wire()
}

fn interaction_wire(pair: Option<&(String, String)>) -> Value {
    match pair {
        Some((speaker, text)) => json!({"speaker": speaker, "text": text}),
        None => Value::Null,
    }
}

impl StudioState {
    /// The local debugger data root pins and Play journals are kept under: the injected
    /// [`Self::pin_store_root`], else `PATINA_DEBUG_DATA_ROOT` or the platform data folder.
    pub fn pin_data_root(&self) -> PathBuf {
        self.pin_store_root
            .clone()
            .unwrap_or_else(resolve_data_root)
    }

    /// The pin history's revision: it moves once for every pin change from either door, so a
    /// view of the pins knows to read them again.
    pub fn pins_revision(&self) -> u64 {
        self.pin_history.revision()
    }

    /// Why a pin made now would keep a screenshot only, or `None` when it would carry Play's
    /// journal: what the dock shows, `display.studio.play.recording` reports and a pin records.
    pub(crate) fn replay_unavailable(&self, recorder: &PlayRecorder) -> Option<String> {
        if !recorder.journaling() {
            return recorder.recording_error.clone();
        }
        if self.preview_changed(recorder) {
            return Some(PREVIEW_CHANGED.to_owned());
        }
        // Play stepped outside the recorder with no Studio frame since to stop the journal.
        let tick = self.pie.as_ref().map(|pie| pie.world_tick)?;
        (tick != recorder.last_recorded_tick)
            .then(|| moved_outside_recorder(recorder.last_recorded_tick, tick))
    }

    /// Recorded Play as agents read it in `display.studio.play.recording`: the live tick (a
    /// decimal string), the session, and whether a pin now would replay; null outside Play or
    /// before its first Studio frame.
    pub(crate) fn play_recording_wire(&self) -> Value {
        let Some((pie, recorder)) = self
            .pie
            .as_ref()
            .and_then(|pie| Some((pie, pie.recorder.as_ref()?)))
        else {
            return Value::Null;
        };
        let unavailable = self.replay_unavailable(recorder);
        json!({
            "tick": pie.world_tick.to_string(),
            "session_id": recorder.id,
            "replay": unavailable.is_none(),
            "replay_unavailable": unavailable,
        })
    }

    pub(crate) fn pin_project_root(&self) -> PathBuf {
        self.files.project_root.clone().unwrap_or_else(|| {
            crate::ScriptWorkspaceState::project_root_for_scene(&self.scene_path)
        })
    }

    /// The live Play tick the recorder journals and a pin records, while Play runs.
    pub fn play_recording_tick(&self) -> Option<u64> {
        let pie = self.pie.as_ref()?;
        pie.recorder.as_ref().map(|_| pie.world_tick)
    }

    /// Advance recorded Play by one UI frame of `dt` seconds, at 20 Hz fixed steps, and journal
    /// each step with its movement and the interactions and hits it landed.
    ///
    /// Recording starts here, on Play's first frame, and only at world tick 0: verification,
    /// journeys and tests start Play without recording it.
    pub fn advance_play(&mut self, dt: f32, movement: Vec2, interact: bool) {
        let Some(pie) = self.pie.as_ref() else {
            return;
        };
        if pie.map.space == engine_scene::document::Space::ThreeD {
            if !self.comment_paused() && dt.is_finite() {
                self.step_play_3d_dt(dt);
            }
            return;
        }
        if pie.recorder.is_none() {
            let Some(recorder) = self.start_recorder() else {
                return;
            };
            if let Some(pie) = self.pie.as_mut() {
                pie.recorder = Some(recorder);
            }
        }
        let Some(mut recorder) = self.pie.as_mut().and_then(|pie| pie.recorder.take()) else {
            return;
        };
        self.advance_recorder(&mut recorder, dt, movement, interact);
        // A recording ends with its Play: a step that stopped Play drops it.
        if let Some(pie) = self.pie.as_mut()
            && !pie.session.cancel_token.is_cancelled()
        {
            pie.recorder = Some(recorder);
        }
    }

    fn start_recorder(&mut self) -> Option<PlayRecorder> {
        let pie = self.pie.as_ref()?;
        let script_revisions = pie.running_script_revs.clone();
        let world_tick = pie.world_tick;
        let prefix = studio_project_prefix(&self.pin_project_root());
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let id = format!("{prefix}{}-{}", now.as_nanos(), std::process::id());
        let dir = self.pin_data_root().join("debug-sessions").join(&id);
        let Ok(starting_unix_secs) = i64::try_from(now.as_secs()) else {
            self.last_error_banner = Some("System clock out of range for recording.".into());
            return None;
        };
        let (writer, recording_error) = if world_tick != 0 {
            // The journal replays from Play's start; one begun later would replay wrongly.
            (
                None,
                Some(format!(
                    "Play reached tick {world_tick} before recording began. This pin contains a \
                     screenshot only."
                )),
            )
        } else {
            let header = SessionHeader {
                schema_version: 1,
                fixed_hz: 20,
                session_seed: 0,
                encounter_seed: 0,
                starting_area: self.doc.name.clone(),
                starting_unix_secs,
                build: Default::default(),
            };
            match replay::start_recording(&dir, self, header) {
                Ok(w) => (Some(w), None),
                Err(e) => (None, Some(format!("Journal unavailable: {e}"))),
            }
        };
        Some(PlayRecorder {
            id,
            dir,
            writer,
            recording_error,
            script_revisions,
            accumulator: 0.,
            interactions: 0,
            last_recorded_tick: world_tick,
        })
    }

    /// Whether Play has changed since `recorder` began in a way its journal cannot replay.
    fn preview_changed(&self, recorder: &PlayRecorder) -> bool {
        self.pie.as_ref().is_some_and(|pie| {
            pie.temp_tweak_count > 0 || pie.running_script_revs != recorder.script_revisions
        })
    }

    fn stop_journal_if_preview_changed(&self, recorder: &mut PlayRecorder) {
        if recorder.writer.is_some() && self.preview_changed(recorder) {
            recorder.writer = None;
            recorder.recording_error = Some(PREVIEW_CHANGED.to_owned());
        }
    }

    fn advance_recorder(
        &mut self,
        play: &mut PlayRecorder,
        dt: f32,
        movement: Vec2,
        interact: bool,
    ) {
        self.stop_journal_if_preview_changed(play);
        // The menu's audio decoder needs frames even while the game is paused.
        self.pump_menu_audio();
        // Under the scene's game menu, Play stands still: no fixed or script tick runs.
        if self.comment_paused() || self.game_menu_open() || !dt.is_finite() {
            return;
        }
        let Some(pending) = play.interactions.checked_add(u64::from(interact)) else {
            self.last_error_banner =
                Some("Too many pending interactions. Start a new preview.".into());
            return;
        };
        play.interactions = pending;
        play.accumulator += f64::from(dt.clamp(0., 0.1));
        while play.accumulator >= 0.05 {
            if self.pie.is_none() {
                return;
            }
            play.accumulator -= 0.05;
            let pending = std::mem::take(&mut play.interactions);
            if self.step_recorded_tick(play, movement, pending).is_none() {
                return;
            }
        }
    }

    fn step_recorded_tick(
        &mut self,
        play: &mut PlayRecorder,
        movement: Vec2,
        interactions: u64,
    ) -> Option<RecordedTickOutcome> {
        self.step_play(0.05, movement);
        let tick = self.pie.as_ref().map(|pie| pie.world_tick)?;
        let from = play.last_recorded_tick;
        if from.checked_add(1) != Some(tick) && play.writer.is_some() {
            // Something else stepped or rewound Play: the journal no longer matches it.
            play.writer = None;
            play.recording_error = Some(moved_outside_recorder(from, tick));
        }
        let mut intents = Vec::new();
        let mut interacted = None;
        let mut dialogue = None;
        for _ in 0..interactions {
            if let Some(target) = self.nearest_play_target() {
                let line = self.interact_with_entity_in_play(target);
                interacted = Some(target);
                if let Some(pair) = line {
                    dialogue = Some(pair);
                }
                intents.push(StudioIntent::Interact { target });
            }
        }
        for hit in self.take_play_hits() {
            // Queued hits were checked; one that no longer lands is not journaled.
            if self.hit_in_play(&hit).is_ok() {
                intents.push(hit.intent());
            }
        }
        if let Some(w) = &mut play.writer {
            match replay::record_tick(w, self, tick, movement, &intents) {
                Ok(()) => play.last_recorded_tick = tick,
                Err(e) => {
                    play.recording_error = Some(format!("Journal stopped: {e}"));
                    play.writer = None;
                }
            }
        }
        Some(RecordedTickOutcome {
            interacted,
            dialogue,
        })
    }

    /// Deterministically advance live Studio Play by bounded fixed 20 Hz ticks over MCP,
    /// journaling into [`PlayRecorder`] identically to [`Self::advance_play`] so live pins replay.
    pub(crate) fn step_live_play(
        &mut self,
        call: engine_mcp::embed::LivePlayStep<'_>,
    ) -> Result<Value, Value> {
        let Some(pie) = self.pie.as_ref() else {
            return Err(PinError::new(
                "studio_not_playing",
                "play",
                "Start Studio Play before stepping it.",
                "Studio Play running",
                "stopped",
                "Press F5 in Studio, or send viewport ops [{\"op\":\"viewport.studio\",\"controls\":{\"playing\":true}}] with --write --execute.",
            )
            .wire());
        };
        if pie.session.cancel_token.is_cancelled() {
            return Err(PinError::new(
                "recording_ended",
                "play",
                "Play session has stopped.",
                "a running Play session",
                "stopped",
                "Start a fresh Play session before stepping.",
            )
            .wire());
        }
        if self.game_menu_open() {
            let page = pie.game_menu.as_ref().map_or("menu", |m| m.menu().page());
            return Err(PinError::new(
                "play_game_menu_open",
                "play",
                "Close the game menu before stepping Play.",
                "Play without an open game menu",
                format!("game menu open ({page})"),
                "Close the game menu in Studio (F1 or Back), or restart Play with viewport.studio {playing:false} then {playing:true}.",
            )
            .wire());
        }
        let tick_before = pie.world_tick;
        if let Some(expected) = call.expected_tick
            && expected != tick_before
        {
            return Err(PinError::new(
                "play_tick_conflict",
                "play.expected_tick",
                "Play is at a different tick.",
                expected.to_string(),
                tick_before.to_string(),
                "Read viewport (display.studio.play.tick) or pause Play with comment_paused:true and retry.",
            )
            .wire());
        }
        let ticks_u64 = u64::from(call.ticks);
        let Some(planned_tick_after) = tick_before.checked_add(ticks_u64) else {
            return Err(play_tick_overflow(tick_before, call.ticks));
        };
        if ticks_u64
            .checked_add(u64::from(call.interact))
            .and_then(|d| pie.script_tick.checked_add(d))
            .is_none()
            || (call.interact && pie.next_intent_seq.checked_add(1).is_none())
        {
            return Err(play_tick_overflow(tick_before, call.ticks));
        }
        let clean_axis = |v: f32| if v == 0.0 { 0.0 } else { v };
        let movement_arr = [clean_axis(call.movement[0]), clean_axis(call.movement[1])];
        let movement = Vec2::from_array(movement_arr);
        let is_3d = pie.map.space == engine_scene::document::Space::ThreeD;
        if is_3d {
            if movement != Vec2::ZERO {
                return Err(PinError::new(
                    "space_unsupported",
                    "play.movement",
                    "2D player movement is not supported during 3D Play.",
                    "[0.0, 0.0] on a 3D map",
                    format!("[{}, {}]", movement_arr[0], movement_arr[1]),
                    "Omit movement or pass [0, 0] to step deterministic 60 Hz 3D ticks.",
                )
                .wire());
            }
            if call.interact {
                return Err(PinError::new(
                    "space_unsupported",
                    "play.interact",
                    "2D player interaction is not supported during 3D Play.",
                    "false on a 3D map",
                    "true",
                    "Omit interact or pass false to step deterministic 60 Hz 3D ticks.",
                )
                .wire());
            }
        }

        let sample_state_digest = |studio: &Self| -> Result<Option<String>, Value> {
            let Some(p) = studio.pie.as_ref() else {
                return Ok(None);
            };
            let res = if p.map.space == engine_scene::document::Space::ThreeD {
                studio.play_state_digest_3d()
            } else {
                studio
                    .canonical_state()
                    .and_then(engine_core::digest::canonical_digest)
            };
            res.map(Some).map_err(|why| {
                PinError::new(
                    "play_state_unavailable",
                    "play",
                    "Could not compute Play state digest.",
                    "canonical Play state",
                    why,
                    "Inspect active Play entities and transforms.",
                )
                .wire()
            })
        };
        let sample_player_xy = |studio: &Self| -> Value {
            studio
                .pie
                .as_ref()
                .filter(|p| p.map.space == engine_scene::document::Space::TwoD)
                .and_then(|p| p.session.world().get::<&Transform>(p.player_entity).ok())
                .map_or(Value::Null, |t| json!(t.position.truncate().to_array()))
        };

        if call.dry_run {
            let state_digest = sample_state_digest(self)?;
            let player_xy = sample_player_xy(self);
            let pie = self.pie.as_ref().expect("checked above");
            let active = interaction_wire(pie.active_interaction.as_ref());
            let script_tick = if is_3d {
                Value::Null
            } else {
                json!(pie.script_tick.saturating_sub(1).to_string())
            };
            let recording = if is_3d {
                Value::Null
            } else if pie.recorder.is_some() {
                let mut rec = self.play_recording_wire();
                rec["tick"] = json!(planned_tick_after.to_string());
                rec
            } else if tick_before == 0 {
                json!({
                    "tick": planned_tick_after.to_string(),
                    "session_id": Value::Null,
                    "replay": true,
                    "replay_unavailable": Value::Null,
                })
            } else {
                Value::Null
            };
            return Ok(json!({
                "mutated": false,
                "dry_run": true,
                "tier": "execute",
                "actor": call.actor,
                "playing": true,
                "comment_paused": self.comment_paused(),
                "tick_before": tick_before.to_string(),
                "tick_after": planned_tick_after.to_string(),
                "script_tick": script_tick,
                "ticks_requested": call.ticks,
                "ticks_advanced": 0,
                "movement": movement_arr,
                "interact": call.interact,
                "interacted": Value::Null,
                "dialogue": Value::Null,
                "active_interaction": active,
                "player_xy": player_xy,
                "state_digest": state_digest,
                "recording": recording,
            }));
        }

        if is_3d {
            let mut ticks_advanced = 0_u32;
            if let Some(pie) = self.pie.as_mut() {
                for _ in 0..call.ticks {
                    if pie.session.cancel_token.is_cancelled() {
                        break;
                    }
                    engine_scene::step_scene_3d(
                        &mut pie.session.app.world,
                        &mut pie.session.app.resources,
                        &mut pie.clock_3d,
                    )
                    .map_err(|err| {
                        PinError::new(
                            "play_step_failed",
                            "play",
                            "3D Play step failed validation.",
                            "valid 3D transforms and linear motion",
                            err.to_string(),
                            "Inspect active 3D entity transforms and linear_motion3d bounds.",
                        )
                        .wire()
                    })?;
                    pie.world_tick = pie.clock_3d.completed_ticks();
                    ticks_advanced = ticks_advanced.saturating_add(1);
                }
                if ticks_advanced > 0 {
                    engine_scene::freeze_scene_3d(&mut pie.session.app.world);
                }
            }
            let state_digest = sample_state_digest(self)?;
            let playing = self
                .pie
                .as_ref()
                .is_some_and(|p| !p.session.cancel_token.is_cancelled());
            let tick_after = self
                .pie
                .as_ref()
                .map_or(tick_before.saturating_add(u64::from(ticks_advanced)), |p| {
                    p.world_tick
                });
            return Ok(json!({
                "mutated": true,
                "dry_run": false,
                "tier": "execute",
                "actor": call.actor,
                "playing": playing,
                "comment_paused": self.comment_paused(),
                "tick_before": tick_before.to_string(),
                "tick_after": tick_after.to_string(),
                "script_tick": Value::Null,
                "ticks_requested": call.ticks,
                "ticks_advanced": ticks_advanced,
                "movement": [0.0, 0.0],
                "interact": false,
                "interacted": Value::Null,
                "dialogue": Value::Null,
                "active_interaction": Value::Null,
                "player_xy": Value::Null,
                "state_digest": state_digest,
                "recording": Value::Null,
            }));
        }

        if self.pie.as_ref().is_some_and(|p| p.recorder.is_none())
            && let Some(rec) = self.start_recorder()
            && let Some(pie) = self.pie.as_mut()
        {
            pie.recorder = Some(rec);
        }
        let mut recorder = self.pie.as_mut().and_then(|p| p.recorder.take());
        if let Some(rec) = recorder.as_mut() {
            self.stop_journal_if_preview_changed(rec);
        }
        let was_paused = self.comment_paused();
        if let Some(pie) = self.pie.as_mut() {
            pie.comment_paused = false;
        }
        let mut ticks_advanced = 0_u32;
        let mut interacted = None;
        let mut dialogue = None;
        for step in 1..=call.ticks {
            if self
                .pie
                .as_ref()
                .is_none_or(|p| p.session.cancel_token.is_cancelled())
            {
                break;
            }
            let fire_interact = u64::from(call.interact && step == call.ticks);
            if let Some(rec) = recorder.as_mut() {
                let Some(outcome) = self.step_recorded_tick(rec, movement, fire_interact) else {
                    break;
                };
                if outcome.interacted.is_some() {
                    interacted = outcome.interacted;
                }
                if outcome.dialogue.is_some() {
                    dialogue = outcome.dialogue;
                }
            } else {
                self.step_play(0.05, movement);
                if self.pie.is_none() {
                    break;
                }
                if fire_interact > 0
                    && let Some(target) = self.nearest_play_target()
                {
                    dialogue = self.interact_with_entity_in_play(target);
                    interacted = Some(target);
                }
                for hit in self.take_play_hits() {
                    let _ = self.hit_in_play(&hit);
                }
            }
            ticks_advanced = ticks_advanced.saturating_add(1);
        }
        if let Some(pie) = self.pie.as_mut() {
            pie.comment_paused = was_paused;
            if !pie.session.cancel_token.is_cancelled() {
                pie.recorder = recorder;
            }
        }
        let state_digest = sample_state_digest(self)?;
        let player_xy = sample_player_xy(self);
        let playing = self
            .pie
            .as_ref()
            .is_some_and(|p| !p.session.cancel_token.is_cancelled());
        let tick_after = self
            .pie
            .as_ref()
            .map_or(tick_before.saturating_add(u64::from(ticks_advanced)), |p| {
                p.world_tick
            });
        let script_tick = self
            .pie
            .as_ref()
            .map(|p| p.script_tick.saturating_sub(1).to_string());
        let active = self.pie.as_ref().map_or(Value::Null, |p| {
            interaction_wire(p.active_interaction.as_ref())
        });
        let dialogue_wire = interaction_wire(dialogue.as_ref());
        Ok(json!({
            "mutated": true,
            "dry_run": false,
            "tier": "execute",
            "actor": call.actor,
            "playing": playing,
            "comment_paused": self.comment_paused(),
            "tick_before": tick_before.to_string(),
            "tick_after": tick_after.to_string(),
            "script_tick": script_tick,
            "ticks_requested": call.ticks,
            "ticks_advanced": ticks_advanced,
            "movement": movement_arr,
            "interact": call.interact,
            "interacted": interacted.map(|id| id.0.to_string()),
            "dialogue": dialogue_wire,
            "active_interaction": active,
            "player_xy": player_xy,
            "state_digest": state_digest,
            "recording": self.play_recording_wire(),
        }))
    }

    /// The world point a pin on `target` marks: an object's feet, as the game draws them.
    pub(crate) fn live_pin_point(&self, target: PinTarget) -> Result<Vec2, PinError> {
        self.check_pin_space("source")?;
        let pie = self.pie.as_ref().ok_or_else(|| self.not_playing())?;
        let e = match target {
            PinTarget::Entity(id) => *pie.session.map.scene_to_ecs.get(&id).ok_or_else(|| {
                PinError::new(
                    "pin_target_absent",
                    "entity",
                    "Selected entity is absent from preview.",
                    "an entity in the running preview",
                    id.0.to_string(),
                    "Pick an object Play has, or the Preview player.",
                )
            })?,
            PinTarget::Player => pie.player_entity,
        };
        let world = pie.session.world();
        let xy = world
            .get::<&Transform>(e)
            .map_err(|error| {
                PinError::new(
                    "pin_target_absent",
                    "entity",
                    "The pin target has no position in the preview.",
                    "an entity with a transform",
                    error.to_string(),
                    "Pick another object, or the Preview player.",
                )
            })?
            .xy();
        let ts = self.doc.tile_size.max(1) as f32;
        let projection = self.game_projection();
        let imported = projection == engine_core::GridProjection::Isometric2to1
            && pie
                .session
                .map
                .ecs_to_scene
                .get(&e)
                .and_then(|id| self.resolve_effective_components(*id).ok())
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

    /// Check a pin of the paused Play moment and work out everything it records but the frame.
    /// Reads only: no file, render or clipboard.
    pub(crate) fn plan_live_pin(&self, req: &LivePinRequest) -> Result<LivePinPlan, PinError> {
        self.check_pin_space("source")?;
        let pie = self.pie.as_ref().ok_or_else(|| self.not_playing())?;
        if !self.comment_paused() {
            return Err(PinError::new(
                "play_not_paused",
                "source",
                "Pause a recorded Play session before saving a pin.",
                "paused Play",
                "running",
                "Press F9, or send viewport studio {comment_paused:true} with execute.",
            ));
        }
        let recorder = pie.recorder.as_ref().ok_or_else(|| {
            PinError::new(
                "recording_not_started",
                "source",
                "No recorded Play session yet.",
                "a recorded Play session",
                "Play without a Studio frame since it started",
                "Wait for the next Studio frame.",
            )
        })?;
        if pie.session.cancel_token.is_cancelled() {
            return Err(PinError::new(
                "recording_ended",
                "source",
                "Recording ended.",
                "a running Play session",
                "stopped",
                "Wait for a fresh Play frame before saving a pin.",
            ));
        }
        let tick = pie.world_tick;
        if let Some(expected) = req.expected_tick
            && expected != tick
        {
            return Err(PinError::new(
                "pin_tick_conflict",
                "expected_tick",
                "Play is paused at a different tick.",
                expected.to_string(),
                tick.to_string(),
                "Read the paused tick again and retry.",
            ));
        }
        let note = req.note.trim();
        if note.is_empty() || note.len() > MAX_NOTE_BYTES {
            return Err(PinError::new(
                "invalid_arguments",
                "note",
                "A pin needs a comment of 1 to 4096 bytes.",
                "1..=4096 bytes after trimming",
                format!("{} bytes", note.len()),
                "Describe what you see.",
            ));
        }
        let replay_unavailable = self.replay_unavailable(recorder);
        let xy = self.live_pin_point(req.target)?;
        let [width, height] = engine_mcp::embed::GAME_FRAME_SIZE;
        let size = UVec2::new(width, height);
        let center = crate::viewport_gpu::game_frame_center(self);
        // The clean frame shows the game's view upscaled by a whole number, as the player does.
        let scale = crate::viewport_gpu::game_frame_zoom(size);
        let logical = size / scale;
        // At most a frame dimension over 180, so far inside `u16`.
        let zoom = f32::from(u16::try_from(scale).unwrap_or(u16::MAX));
        let point = self.game_projection().to_view(xy);
        let px = ((point - center) * zoom + size.as_vec2() * 0.5).round();
        if px.min_element() < 0. || px.cmpge(size.as_vec2()).any() {
            return Err(PinError::new(
                "pin_target_outside_frame",
                "entity",
                "The selected object is outside the captured game frame.",
                format!("pixel inside {width}x{height}"),
                format!("[{}, {}]", px.x, px.y),
                "Frame the object and retry.",
            ));
        }
        let pos = px.to_array();
        let tile = (xy / (self.doc.tile_size.max(1) as f32))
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
        Ok(LivePinPlan {
            target: req.target,
            tick,
            session_id: recorder.id.clone(),
            session_dir: recorder.dir.clone(),
            note: note.to_owned(),
            category: req.category,
            resolved,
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
            scene: StudioSceneRef {
                map: self.current_map_path(),
                scene_entity_id: req.target.scene_entity().map(|id| id.0),
                replay_unavailable,
            },
        })
    }

    /// Write `plan` with `frame`, the clean game frame of the same paused moment, for `actor`.
    pub(crate) fn commit_live_pin(
        &mut self,
        plan: LivePinPlan,
        frame: &RgbaImage,
        clipboard: &dyn ClipboardProvider,
        actor: &str,
    ) -> Result<LivePinReceipt, PinError> {
        self.check_pin_space("source")?;
        let [width, height] = engine_mcp::embed::GAME_FRAME_SIZE;
        if (frame.width, frame.height) != (width, height) {
            return Err(PinError::new(
                "game_frame_failed",
                "game_frame",
                "The captured game frame has the wrong size.",
                format!("{width}x{height}"),
                format!("{}x{}", frame.width, frame.height),
                "Capture the game frame again.",
            ));
        }
        let pie = self.pie.as_ref().ok_or_else(|| self.not_playing())?;
        let live = pie
            .recorder
            .as_ref()
            .is_some_and(|r| r.id == plan.session_id);
        if !live || pie.world_tick != plan.tick {
            return Err(PinError::new(
                "pin_tick_conflict",
                "expected_tick",
                "Play moved on since this pin was planned.",
                plan.tick.to_string(),
                pie.world_tick.to_string(),
                "Pause Play and pin again.",
            ));
        }
        // A full pin counter refuses before anything is written.
        self.pin_history.next_revision()?;
        // A journal the plan found unreplayable stops now, as the next frame would stop it.
        if let Some(mut recorder) = self.pie.as_mut().and_then(|pie| pie.recorder.take()) {
            self.stop_journal_if_preview_changed(&mut recorder);
            if let Some(pie) = self.pie.as_mut() {
                pie.recorder = Some(recorder);
            }
        }
        let saved = write_studio_pin_bundle(
            WritePinBundleArgs {
                session_dir: &plan.session_dir,
                session_id: &plan.session_id,
                build: BuildProvenanceV1::default(),
                paused_at_frame: plan.tick,
                paused_at_fixed_tick: plan.tick,
                resolved_pin: &plan.resolved,
                camera: plan.camera,
                category: plan.category,
                note: &plan.note,
                clean_frame: frame,
                clipboard,
            },
            plan.scene,
        )
        .map_err(|e| {
            PinError::new(
                "debug_pin_error",
                "create",
                "The pin could not be saved.",
                "a writable local data folder",
                e,
                "Check local data permissions.",
            )
        })?;
        let pin = StoredPin {
            comment_dir: saved.comment_dir,
            session_dir: saved.session_dir,
            comment: saved.comment,
        };
        let (pins_revision, entry) =
            self.pin_history
                .record_create(actor, PinCommand::CreateLive, &pin)?;
        // "{actor} pinned {id} at tick {tick}", through the one feed every pin change takes.
        self.log_pin_changes();
        Ok(LivePinReceipt {
            pin,
            pins_revision,
            entry,
        })
    }
}

/// Why a journal stopped matching Play: its tick moved from `from` to `to` outside the recorder.
fn moved_outside_recorder(from: u64, to: u64) -> String {
    format!(
        "Play tick moved outside the recorder (from {from} to {to}). This pin contains a \
         screenshot only."
    )
}

/// A 3D map does not support v1 2D debug pins yet (`S4`).
fn no_pin_in_3d(refused: &engine_scene::document::SpaceRefusal, path: &'static str) -> PinError {
    PinError::new(
        refused.code,
        path,
        "3D debug pins are not supported yet.",
        "a 2D map",
        "a 3D map",
        refused.hint,
    )
}

impl StudioState {
    pub(crate) fn check_pin_space(&self, path: &'static str) -> Result<(), PinError> {
        match self.no_game() {
            Some(refused) => Err(no_pin_in_3d(&refused, path)),
            None => Ok(()),
        }
    }

    fn not_playing(&self) -> PinError {
        self.no_game()
            .map_or_else(not_playing, |refused| no_pin_in_3d(&refused, "source"))
    }

    /// Why the map of `origin`, parked behind another tab, cannot save a live pin there: it is 3D.
    pub(crate) fn no_parked_pin(&self, origin: u64, path: &'static str) -> Option<PinError> {
        let tab = self
            .parked_maps
            .values()
            .find(|tab| tab.undo.origin() == origin)?;
        match tab.doc.require_2d() {
            Err(engine_scene::SceneSdkError::Space(refused)) => Some(no_pin_in_3d(&refused, path)),
            _ => None,
        }
    }
}

fn not_playing() -> PinError {
    PinError::new(
        "studio_not_playing",
        "source",
        "Start Play to pin the preview.",
        "Studio Play running",
        "stopped",
        "Press F5, or send viewport studio {playing:true} with execute.",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_debug::MemoryClipboard;
    use engine_scene::viewport::studio::StudioPatch;

    fn pause(studio: &mut StudioState, paused: bool) {
        studio.set_workspace(StudioPatch {
            comment_paused: Some(paused),
            ..Default::default()
        });
        assert_eq!(studio.comment_paused(), paused);
    }

    /// Pin the Preview player at the paused moment, framed first.
    fn pin_player(studio: &mut StudioState) -> LivePinReceipt {
        let xy = studio.live_pin_point(PinTarget::Player).unwrap();
        studio.set_camera_center(xy).unwrap();
        let plan = studio
            .plan_live_pin(&LivePinRequest {
                target: PinTarget::Player,
                note: "Here".into(),
                category: PinCategory::default(),
                expected_tick: None,
            })
            .unwrap();
        let frame = RgbaImage::solid(640, 360, [30, 80, 50, 255]);
        studio
            .commit_live_pin(plan, &frame, &MemoryClipboard::new(), "test")
            .unwrap()
    }

    /// Play's own tick is the tick the journal records, the dock shows and a pin keeps, through
    /// pauses, an interact and a hit: the pin's journal replays to exactly that tick.
    #[test]
    fn the_journal_dock_and_pin_share_plays_own_tick() {
        let data = tempfile::tempdir().unwrap();
        let (mut studio, wall) = crate::replay::tests::walled();
        studio.pin_store_root = Some(data.path().to_owned());
        studio.start_play().unwrap();
        for frame in 0..200_u32 {
            match frame {
                50 => pause(&mut studio, true),
                60 => pause(&mut studio, false),
                80 => studio
                    .queue_hit_in_play(crate::replay::PlayHit {
                        target: wall,
                        kind: engine_destruction::journal::DamageKind::Melee,
                        amount: 400.0,
                        position: [160.0, 88.0],
                    })
                    .unwrap(),
                _ => {}
            }
            let movement = if frame < 100 { Vec2::X } else { Vec2::NEG_Y };
            studio.advance_play(0.05, movement, frame == 120);
            assert_eq!(
                studio.play_recording_tick(),
                studio.pie.as_ref().map(|pie| pie.world_tick)
            );
        }
        assert_eq!(studio.play_recording_tick(), Some(190));
        pause(&mut studio, true);
        let pin = pin_player(&mut studio);
        assert!(pin.pin.has_replay());
        assert_eq!(pin.pin.comment.paused_at_fixed_tick, 190);
        let report = crate::replay::tests::verify_walled_pin(&pin.pin.comment_dir);
        assert_eq!(report.simulated_ticks, 190);
        assert_eq!(report.verified_checkpoints, 3);
    }

    /// A journal replays from Play's start, so a recorder that would begin later records
    /// nothing and says why.
    #[test]
    fn a_recorder_starts_only_at_world_tick_zero() {
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.path().to_owned());
        studio.start_play().unwrap();
        studio.step_play(0.05, Vec2::ZERO);
        studio.advance_play(0.05, Vec2::ZERO, false);
        let recorder = studio.pie.as_ref().unwrap().recorder.as_ref().unwrap();
        assert!(!recorder.journaling());
        let error = recorder.recording_error.clone().unwrap();
        assert!(error.contains("tick 1 before recording began"), "{error}");
        assert!(!recorder.dir.exists(), "no journal is started");
        pause(&mut studio, true);
        let pin = pin_player(&mut studio);
        assert!(!pin.pin.has_replay());
        let scene = pin.pin.comment.studio_scene.unwrap();
        assert_eq!(scene.replay_unavailable, Some(error));
        assert_eq!(pin.pin.comment.paused_at_fixed_tick, 2);
    }

    /// Play stepped by anything but the recorder no longer matches its journal: the next pin
    /// keeps a screenshot only.
    #[test]
    fn a_tick_moved_outside_the_recorder_leaves_the_next_pin_without_replay() {
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.path().to_owned());
        studio.start_play().unwrap();
        for _ in 0..3 {
            studio.advance_play(0.05, Vec2::ZERO, false);
        }
        assert!(
            studio
                .pie
                .as_ref()
                .unwrap()
                .recorder
                .as_ref()
                .unwrap()
                .journaling()
        );
        studio.step_play(0.05, Vec2::ZERO);
        studio.advance_play(0.05, Vec2::ZERO, false);
        let recorder = studio.pie.as_ref().unwrap().recorder.as_ref().unwrap();
        assert!(!recorder.journaling());
        assert!(recorder.recording_error.is_some());
        pause(&mut studio, true);
        let pin = pin_player(&mut studio);
        assert_eq!(pin.pin.comment.paused_at_fixed_tick, 5);
        assert!(!pin.pin.has_replay());
        assert!(
            pin.pin
                .comment
                .studio_scene
                .unwrap()
                .replay_unavailable
                .is_some()
        );
    }

    /// A tick stepped outside the recorder just before a pause, with no Studio frame after it
    /// to notice, still leaves the pin without replay: the journal ends a tick short of it.
    #[test]
    fn a_tick_stepped_outside_the_recorder_just_before_a_pause_leaves_the_pin_without_replay() {
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.path().to_owned());
        studio.start_play().unwrap();
        for _ in 0..3 {
            studio.advance_play(0.05, Vec2::ZERO, false);
        }
        studio.step_play(0.05, Vec2::X);
        pause(&mut studio, true);
        assert_eq!(studio.play_recording_tick(), Some(4));
        assert_eq!(studio.play_recording_wire()["replay"], false);
        let plan = studio
            .plan_live_pin(&LivePinRequest {
                target: PinTarget::Player,
                note: "Unseen".into(),
                category: PinCategory::default(),
                expected_tick: Some(4),
            })
            .unwrap();
        let why = plan.scene.replay_unavailable.clone().unwrap_or_default();
        assert!(why.contains("from 3 to 4"), "{why}");
        assert_eq!(plan.wire(None, 0, "test")["has_replay"], false);
        let pin = pin_player(&mut studio);
        assert_eq!(pin.pin.comment.paused_at_fixed_tick, 4);
        assert!(!pin.pin.has_replay());
    }

    /// A temporary edit while paused makes the very next pin screenshot-only, before any
    /// Studio frame runs, and planning one writes and counts nothing.
    #[test]
    fn a_paused_temporary_edit_reaches_the_next_pin_and_planning_writes_nothing() {
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.path().to_owned());
        studio.start_play().unwrap();
        studio.advance_play(0.05, Vec2::ZERO, false);
        pause(&mut studio, true);
        let id = studio.selected_entity.unwrap();
        studio
            .set_entity_property(
                id,
                "engine.transform",
                "xy",
                serde_json::json!([64, 64]),
                None,
            )
            .unwrap();
        assert!(studio.pie.as_ref().unwrap().temp_tweak_count > 0);
        let listing = |data: &std::path::Path| {
            let mut all = Vec::new();
            let mut stack = vec![data.to_owned()];
            while let Some(dir) = stack.pop() {
                for e in std::fs::read_dir(dir).unwrap() {
                    let path = e.unwrap().path();
                    if path.is_dir() {
                        stack.push(path.clone());
                    }
                    all.push(path);
                }
            }
            all.sort();
            all
        };
        let before = listing(data.path());
        let request = LivePinRequest {
            target: PinTarget::Player,
            note: "Moved".into(),
            category: PinCategory::default(),
            expected_tick: Some(1),
        };
        let plan = studio.plan_live_pin(&request).unwrap();
        assert_eq!(
            plan.scene.replay_unavailable.as_deref(),
            Some(PREVIEW_CHANGED)
        );
        assert_eq!(listing(data.path()), before);
        assert_eq!(studio.pins_revision(), 0);
        assert!(
            studio
                .pie
                .as_ref()
                .unwrap()
                .recorder
                .as_ref()
                .unwrap()
                .journaling()
        );
        let pin = pin_player(&mut studio);
        assert!(!pin.pin.has_replay());
        assert!(
            !studio
                .pie
                .as_ref()
                .unwrap()
                .recorder
                .as_ref()
                .unwrap()
                .journaling()
        );
        assert_eq!(studio.pins_revision(), 1);
    }

    /// Each refusal names its code and path, so either door can say what to fix.
    #[test]
    fn pins_outside_paused_recorded_play_are_refused_with_their_reason() {
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.path().to_owned());
        let request = |target| LivePinRequest {
            target,
            note: "Why".into(),
            category: PinCategory::default(),
            expected_tick: None,
        };
        let code = |studio: &StudioState, target| {
            let e = studio.plan_live_pin(&request(target)).unwrap_err();
            (e.code, e.path)
        };
        assert_eq!(
            code(&studio, PinTarget::Player),
            ("studio_not_playing", "source")
        );
        studio.start_play().unwrap();
        assert_eq!(
            code(&studio, PinTarget::Player),
            ("play_not_paused", "source")
        );
        pause(&mut studio, true);
        assert_eq!(
            code(&studio, PinTarget::Player),
            ("recording_not_started", "source")
        );
        studio.advance_play(0.05, Vec2::ZERO, false);
        let absent = PinTarget::Entity(SceneEntityId(u64::MAX));
        assert_eq!(code(&studio, absent), ("pin_target_absent", "entity"));
        let far = studio.live_pin_point(PinTarget::Player).unwrap() + Vec2::new(5000., 0.);
        studio.set_camera_center(far).unwrap();
        assert_eq!(
            code(&studio, PinTarget::Player),
            ("pin_target_outside_frame", "entity")
        );
        let plan = {
            studio
                .set_camera_center(studio.live_pin_point(PinTarget::Player).unwrap())
                .unwrap();
            studio.plan_live_pin(&request(PinTarget::Player)).unwrap()
        };
        let small = RgbaImage::solid(320, 180, [0, 0, 0, 255]);
        let refused = studio
            .commit_live_pin(plan, &small, &MemoryClipboard::new(), "test")
            .unwrap_err();
        assert_eq!(
            (refused.code, &*refused.got),
            ("game_frame_failed", "320x180")
        );
        assert_eq!(studio.pins_revision(), 0);
    }

    /// A Studio Play pin is one step of the shared history: Undo pin change moves it to Trash,
    /// Redo pin change restores it with the same ID and bytes, and the console names each.
    #[test]
    fn a_live_pin_is_one_step_undone_by_trash_and_redone_by_restore() {
        use engine_debug::debug_pins::store::{find_project_pin, find_trashed_pin};
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.pin_store_root = Some(data.path().to_owned());
        studio.start_play().unwrap();
        studio.advance_play(0.05, Vec2::ZERO, false);
        pause(&mut studio, true);
        let receipt = pin_player(&mut studio);
        assert_eq!((receipt.entry, receipt.pins_revision), (1, 1));
        let id = receipt.pin.comment.comment_id.clone();
        let bytes = std::fs::read(receipt.pin.comment_dir.join("comment.json")).unwrap();
        let project = studio.pin_project_root();
        let step = studio.pin_history.next_undo().unwrap();
        assert_eq!(
            (step.entry, step.command, step.actor.as_str()),
            (1, PinCommand::CreateLive, "test")
        );

        // Undo pin change takes only the actor's own steps, as Ctrl+Z does on the map.
        let none = studio.undo_pin_change("studio").unwrap_err();
        assert_eq!((none.code, studio.pins_revision()), ("empty_history", 1));
        let undone = studio.undo_pin_change("test").unwrap();
        assert!(undone.trashed);
        assert_eq!(studio.pins_revision(), 2);
        let trashed = find_trashed_pin(data.path(), &project, &id).unwrap();
        assert_eq!(
            std::fs::read(trashed.comment_dir.join("comment.json")).unwrap(),
            bytes
        );
        assert!(find_project_pin(data.path(), &project, &id).is_err());
        assert!(studio.pin_history.next_undo().is_none());

        let redone = studio.redo_pin_change("test").unwrap();
        assert!(!redone.trashed);
        assert_eq!(studio.pins_revision(), 3);
        let live = find_project_pin(data.path(), &project, &id).unwrap();
        assert_eq!(live.comment_dir, receipt.pin.comment_dir);
        assert_eq!(
            std::fs::read(live.comment_dir.join("comment.json")).unwrap(),
            bytes
        );
        let lines: Vec<_> = studio
            .console
            .iter()
            .map(|e| e.text.as_str())
            .filter(|t| t.contains(&id))
            .collect();
        let tick = receipt.pin.comment.paused_at_fixed_tick;
        assert_eq!(
            lines,
            [
                format!("test pinned {id} at tick {tick}"),
                format!("test undid pinned {id} at tick {tick}"),
                format!("test redid pinned {id} at tick {tick}"),
            ]
        );
    }

    #[test]
    fn live_play_step_matches_diagonal_input_journals_cold_and_paused_pins_and_guards_clocks() {
        use engine_mcp::embed::LivePlayStep;

        for projection in [
            engine_core::GridProjection::Orthogonal,
            engine_core::GridProjection::Isometric2to1,
        ] {
            let dir_a = tempfile::tempdir().unwrap();
            let dir_b = tempfile::tempdir().unwrap();
            let mut human = StudioState::new_with_sample();
            human
                .bootstrap_and_open_sample_project(dir_a.path())
                .unwrap();
            human
                .set_scene_property("game_projection", Some(json!(projection)))
                .unwrap();
            human.save_scene_to(&human.scene_path.clone()).unwrap();
            let mut agent = StudioState::new_with_sample();
            agent
                .bootstrap_and_open_sample_project(dir_b.path())
                .unwrap();
            agent
                .set_scene_property("game_projection", Some(json!(projection)))
                .unwrap();
            agent.save_scene_to(&agent.scene_path.clone()).unwrap();

            let pins_a = tempfile::tempdir().unwrap();
            let pins_b = tempfile::tempdir().unwrap();
            human.pin_store_root = Some(pins_a.path().to_owned());
            agent.pin_store_root = Some(pins_b.path().to_owned());

            human.start_play().unwrap();
            agent.start_play().unwrap();
            for _ in 0..8 {
                human.advance_play(0.05, Vec2::new(-1.0, 1.0), false);
            }
            let stepped = agent
                .step_live_play(LivePlayStep {
                    ticks: 8,
                    movement: [-1.0, 1.0],
                    interact: false,
                    expected_tick: Some(0),
                    dry_run: false,
                    actor: "stdio:test",
                })
                .unwrap();
            assert_eq!(stepped["tick_after"], "8");
            assert_eq!(stepped["recording"]["replay"], true);
            assert_eq!(
                human.canonical_state().unwrap(),
                agent.canonical_state().unwrap()
            );
        }

        // Cold MCP Play start (zero UI frames) -> multi-tick walk + edge-triggered interact ->
        // F9 pause -> step while paused -> live pin -> verify_studio_pin replays cleanly!
        let proj = tempfile::tempdir().unwrap();
        let data = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(proj.path())
            .unwrap();
        studio.pin_store_root = Some(data.path().to_owned());
        assert_eq!(
            studio
                .step_live_play(LivePlayStep {
                    ticks: 1,
                    movement: [0.0, 0.0],
                    interact: false,
                    expected_tick: None,
                    dry_run: false,
                    actor: "stdio:test",
                })
                .unwrap_err()["code"],
            "studio_not_playing"
        );
        studio.start_play().unwrap();

        let preview = studio
            .step_live_play(LivePlayStep {
                ticks: 10,
                movement: [-1.0, 0.0],
                interact: false,
                expected_tick: Some(0),
                dry_run: true,
                actor: "stdio:reader",
            })
            .unwrap();
        assert_eq!(preview["mutated"], false);
        assert_eq!(preview["tick_after"], "10");
        assert!(studio.pie.as_ref().unwrap().recorder.is_none());
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, 0);

        let walked = studio
            .step_live_play(LivePlayStep {
                ticks: 31,
                movement: [-1.0, 0.0],
                interact: false,
                expected_tick: Some(0),
                dry_run: false,
                actor: "stdio:test",
            })
            .unwrap();
        assert_eq!(walked["tick_after"], "31");

        // Multi-tick step with `interact: true` triggers once on the final tick (greeting, not farewell).
        let greeted = studio
            .step_live_play(LivePlayStep {
                ticks: 9,
                movement: [0.0, -1.0],
                interact: true,
                expected_tick: Some(31),
                dry_run: false,
                actor: "stdio:test",
            })
            .unwrap();
        assert_eq!(greeted["tick_after"], "40");
        assert_eq!(greeted["interacted"], "2");
        assert!(
            greeted["dialogue"]["text"]
                .as_str()
                .is_some_and(|s| s.contains("Welcome to Meadowbrook")),
            "{greeted}"
        );

        // Pause with F9 (`comment_paused: true`), step 2 more ticks while paused, and verify pin replay.
        pause(&mut studio, true);
        let paused_step = studio
            .step_live_play(LivePlayStep {
                ticks: 2,
                movement: [0.0, 0.0],
                interact: false,
                expected_tick: Some(40),
                dry_run: false,
                actor: "stdio:test",
            })
            .unwrap();
        assert_eq!(paused_step["tick_after"], "42");
        assert_eq!(paused_step["comment_paused"], true);
        assert!(studio.comment_paused());
        assert_eq!(
            studio
                .step_live_play(LivePlayStep {
                    ticks: 1,
                    movement: [0.0, 0.0],
                    interact: false,
                    expected_tick: Some(40),
                    dry_run: false,
                    actor: "stdio:test",
                })
                .unwrap_err()["code"],
            "play_tick_conflict"
        );

        let receipt = pin_player(&mut studio);
        assert!(receipt.pin.has_replay());
        let verified = crate::replay::verify_studio_pin(
            &receipt.pin.comment_dir,
            Some(&studio.pin_project_root()),
            Some(&studio.scene_path),
        )
        .unwrap();
        assert_eq!(verified.simulated_ticks, 42);

        // Synthetic u64 overflow preflight refuses atomically before tick 1.
        studio.pie.as_mut().unwrap().world_tick = u64::MAX - 2;
        let overflow = studio
            .step_live_play(LivePlayStep {
                ticks: 5,
                movement: [0.0, 0.0],
                interact: false,
                expected_tick: None,
                dry_run: false,
                actor: "stdio:test",
            })
            .unwrap_err();
        assert_eq!(overflow["code"], "play_tick_overflow");
        assert_eq!(overflow["mutated"], false);
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, u64::MAX - 2);

        studio.pie.as_mut().unwrap().world_tick = 42;
        studio.pie.as_mut().unwrap().next_intent_seq = u64::MAX;
        assert_eq!(
            studio
                .step_live_play(LivePlayStep {
                    ticks: 1,
                    movement: [0.0, 0.0],
                    interact: true,
                    expected_tick: None,
                    dry_run: false,
                    actor: "stdio:test",
                })
                .unwrap_err()["code"],
            "play_tick_overflow"
        );

        // Cancelled Play session refuses with `recording_ended`.
        studio.pie.as_ref().unwrap().session.cancel_token.cancel();
        assert_eq!(
            studio
                .step_live_play(LivePlayStep {
                    ticks: 1,
                    movement: [0.0, 0.0],
                    interact: false,
                    expected_tick: None,
                    dry_run: false,
                    actor: "stdio:test",
                })
                .unwrap_err()["code"],
            "recording_ended"
        );
    }
}
