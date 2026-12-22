//! Hosting the shared live session inside a program that holds the map itself: Patina Studio
//! (ADR-0014 Phase 2).
//!
//! The program keeps its own document, history, registries and map-file tracker. For each batch
//! of agent requests it lends them to an [`EmbeddedHost`] with [`EmbeddedHost::pump`], on the
//! thread that owns them. The requests are answered against the lent map exactly as a
//! `patina-mcp --host` answers them against its own, and the map is handed back with its history
//! naming the program (`studio`) again, also if answering panics. Agents attach with
//! `patina-mcp --stdio` as they attach to any shared session.
//!
//! An agent's `project_file_edit` runs between lends against the program's own project
//! ([`LentFiles`], with [`EmbeddedHost::pump_with`]), as the program's own Files panel runs it,
//! so the maps, scripts and prefabs it holds open follow a rename. A program that lends only its
//! map ([`EmbeddedHost::pump`]) refuses file actions.
//!
//! An agent cannot stop the program's hosting: that is the person's decision, a security
//! boundary rather than a missing tool. `project_upgrade` is refused with
//! `session_hosted_by_studio`, naming what to ask the person to do.
use crate::{
    Permissions,
    project::Host,
    session::Session,
    shared::{Admission, Event, Hub},
};
use engine_scene::{
    ChangeKind, ComponentRegistry, PrefabRegistry, SceneDocument, UndoStack,
    document::KnownMapFiles, file_ops::ProjectFileHost, project::LockGuard, viewport::LayerSet,
};
use engine_session::{Endpoint, SessionError};
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    path::Path,
    sync::Arc,
    time::{Duration, Instant},
};

/// The map a program lends for one [`EmbeddedHost::pump`]: everything a request may read or
/// change. All of it is the program's own, and all of it is handed back.
pub struct LentMap<'a> {
    pub doc: &'a mut SceneDocument,
    pub history: &'a mut UndoStack,
    pub registry: &'a mut ComponentRegistry,
    pub prefabs: &'a mut PrefabRegistry,
    /// The program's map-file tracker: an agent's save goes through it, so the program's next
    /// save knows it, and the reverse.
    pub known: &'a mut KnownMapFiles,
    /// The program's unsaved material and sprite-source edits: an agent's material and sprite
    /// tools edit these, so each side sees the other's unsaved edits and saves them alike.
    pub materials: &'a mut engine_scene::drafts::MaterialDrafts,
    pub sprites: &'a mut engine_sprite::project::SpriteDrafts,
    /// The program's script drafts: an agent's `script_read` and `script_edit` hold and edit
    /// these, as the program's Script view does.
    pub scripts: &'a mut engine_script::drafts::ScriptDrafts,
    /// The program's open prefabs: an agent's `prefab_read` and `prefab_edit` hold and edit
    /// these, as the program's prefab tabs do.
    pub prefab_drafts: &'a mut engine_scene::drafts::PrefabDrafts,
    /// The host's loop tabs. Hosted sound_loop edits stay here until an explicit save.
    pub loop_drafts: &'a mut engine_sprite::project::sound_loop::LoopDrafts,
    /// The program's pin history: an agent's `debug_pins` writes record into it, as the
    /// program's own pin changes do, and its revision is the pins revision both doors read.
    pub pins: &'a mut engine_debug::debug_pins::history::PinHistory,
    /// This map's two-player preview, including its separate, transient undo history.
    pub play_pair: &'a mut engine_scene::net::pair::PlayPair,
    /// The file the program holds `doc` as now. A pump lends nothing when it is not the map
    /// hosting started on (the program opened or saved another map since): see
    /// [`PumpReport::closed`].
    pub scene_path: &'a Path,
    /// The tile layers locked in this map's view, by index in scene order, as the program's
    /// own tile edits honour them: a `transaction_apply` writing one is refused `layer_locked`.
    /// Read only; locks change through the view (`viewport`'s `locked_layers`). A program
    /// without layer locks lends [`LayerSet::default`].
    pub locked_layers: LayerSet,
}

/// The GPU the hosting program draws with, as `session_info.host_gpu` reports it to agents.
/// Read only: nothing an agent sends changes it.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct HostGpu {
    /// The graphics API in use, as wgpu names it: `vulkan`, `metal`, `dx12` or `gl`.
    pub backend: String,
    /// The adapter's name as its driver reports it.
    pub adapter: String,
}

/// An owner-thread snapshot of a single sharing session, independent of map changes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HostActivity {
    /// Currently connected, named actors in connection order, as of the last pump.
    /// Labels are for display only. They do not authenticate the client.
    pub agents: Vec<String>,
    /// Completed JSON-RPC tools/call requests, including refusals. Completion
    /// means the host produced an answer, even if transport delivery fails.
    /// Excludes notifications, invalid envelopes and all other methods.
    pub calls_served: u64,
    /// Monotonic milliseconds since hosting started. Both counters saturate at u64::MAX.
    pub uptime_ms: u64,
}

impl HostActivity {
    /// Session counters and display names, independent of the visible tab.
    /// Both counters are decimal strings so JavaScript clients preserve u64.
    pub fn wire(&self) -> Value {
        json!({
            "agents": self.agents,
            "calls_served": self.calls_served.to_string(),
            "uptime_ms": self.uptime_ms.to_string(),
        })
    }
}

/// The game's 320 × 180 view, nearest-neighbour upscaled by Studio to 2×.
pub const GAME_FRAME_SIZE: [u32; 2] = [640, 360];

/// The PNG before base64 encoding. Even uncompressed RGBA fits with room for PNG framing.
pub const MAX_GAME_FRAME_PNG_BYTES: u64 = 1024 * 1024;

/// Total serialized metadata, before MCP mirrors it as text.
pub const MAX_GAME_FRAME_METADATA_BYTES: u64 = 64 * 1024;
/// The journey host may place at most four ordered samples in a single PNG.
pub const MAX_GAME_FRAME_SAMPLES: u32 = 4;

/// A view inside the presented 640 × 360 game image, in top-left pixel coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GameFrameRequest {
    pub crop: [u32; 4],
    pub state: bool,
    pub entity: Option<u64>,
}

impl Default for GameFrameRequest {
    fn default() -> Self {
        let [width, height] = GAME_FRAME_SIZE;
        Self {
            crop: [0, 0, width, height],
            state: false,
            entity: None,
        }
    }
}

/// One PNG and, when requested, one state record per sample from the same read.
#[derive(Debug)]
pub struct GameFrame {
    pub size: [u32; 2],
    pub png: Vec<u8>,
    pub frames: Vec<Value>,
}

/// A session without a renderer must never substitute a schematic for the game frame.
pub fn game_frame_unavailable(got: &str) -> Value {
    json!({
        "code":"game_frame_unavailable", "path":"game_frame", "mutated":false,
        "message":"The session cannot render Studio's game frame.",
        "expected":"a Studio-hosted session with a renderer", "got":got,
        "hint":"Attach to a map shared by Studio, or use debug_session capture with execute permission for a CPU schematic of a 2D map or a GPU picture of a 3D one."
    })
}

/// The reply that carries `refused`, the same at every door.
#[must_use]
pub fn play_3d_reply(refused: &engine_scene::Play3dRefusal) -> Value {
    crate::session::play_3d_reply(refused)
}

/// Why a 3D map does not play, the same at every door that would play it: Studio Play,
/// `game_frame` and `debug_session`.
#[must_use]
pub fn play_3d_refused(error: engine_scene::SceneSdkError) -> Value {
    let mut refused = crate::session::scene_error(error);
    refused["mutated"] = json!(false);
    refused
}

/// Refuses a 3D `doc` for a host's game view, as the tools refuse it.
///
/// # Errors
/// `scene_space_unsupported`, as an agent reads it.
pub fn require_2d(doc: &engine_scene::SceneDocument) -> Result<(), Value> {
    doc.require_2d().map_err(crate::session::scene_error)
}

/// Maximum fixed ticks one `viewport` `play` step call may advance: 30 seconds of a 2D map at
/// 20 Hz, 10 seconds of a 3D one at 60 Hz.
pub const MAX_PLAY_STEP_TICKS: u32 = 600;

/// One bounded, deterministic fixed-tick input and step request for live Studio Play.
#[derive(Clone, Copy, Debug)]
pub struct LivePlayStep<'a> {
    pub ticks: u32,
    pub movement: [f32; 2],
    pub interact: bool,
    pub expected_tick: Option<u64>,
    pub dry_run: bool,
    pub actor: &'a str,
}

/// A Studio Play pin is refused when no shared, active Play map can take it. `got` names why:
/// `standalone`, `no shared display`, `shared map is parked` or `host without Play pins`.
pub fn studio_play_unavailable(got: &str) -> Value {
    json!({
        "code":"studio_play_unavailable", "path":"source", "mutated":false,
        "message":"This session cannot pin Studio Play.",
        "expected":"a session attached to the map Studio is playing, in its active tab", "got":got,
        "hint":"Attach to the map Studio is playing and keep it the active tab, or use source debug_session."
    })
}

pub fn studio_play_step_unavailable(got: &str) -> Value {
    json!({
        "code":"studio_play_unavailable", "path":"play", "mutated":false,
        "message":"This session cannot step Studio Play.",
        "expected":"a session attached to the map Studio is playing", "got":got,
        "hint":"Attach to the map Studio is playing, or use debug_session or playtest_bot_run with --execute."
    })
}

/// Validated 3D screenshot capture parameters dispatched through [`LentFiles::capture_3d`].
#[derive(Clone, Copy, Debug)]
pub struct Capture3dCall<'a> {
    pub size: [u32; 2],
    pub crop: Option<[u32; 4]>,
    pub glb: Option<&'a str>,
    pub camera_patch: Option<engine_scene::viewport::Camera3dPatch>,
}

/// Structured refusal when no hardware/software 3D GPU renderer is available for `capture_3d`.
pub fn capture_3d_unavailable(got: &str) -> Value {
    json!({
        "code": "capture_3d_unavailable",
        "path": "capture_3d",
        "mutated": false,
        "message": "3D screenshot capture is unavailable in this session.",
        "expected": "a usable hardware or software wgpu 3D renderer",
        "got": got,
        "hint": "Run Studio with a GPU or provide a usable Vulkan, Metal, Direct3D 12 or OpenGL adapter (e.g. Mesa lavapipe or llvmpipe)."
    })
}

/// The Comments dock's Verify replay of a pin an agent's `debug_session` recorded
/// (`isolated_preview_v1`): the same check `debug_pins` `verify_replay` runs, against `doc`,
/// `registry` and `prefabs` (the map an agent attached to it would see) under `project_root`.
/// It returns the replayed final state digest and what it checked, or why it stopped;
/// `cancel` stops it with [`engine_debug::replay::REPLAY_CANCELLED`] at the next tick.
///
/// # Errors
/// A changed scene fingerprint, an unsupported adapter, a damaged pin or a divergent tick.
pub fn verify_isolated_pin(
    pin: &engine_debug::debug_pins::store::StoredPin,
    doc: &engine_scene::SceneDocument,
    registry: &engine_scene::ComponentRegistry,
    prefabs: &engine_scene::PrefabRegistry,
    project_root: &std::path::Path,
    cancel: &engine_core::jobs::JobCancelToken,
) -> Result<(String, engine_debug::replay::ReplayReport), String> {
    crate::debugger::verify_isolated_pin(
        pin,
        crate::debugger::IsolatedScene {
            doc,
            registry,
            prefabs,
            project_root,
        },
        cancel,
    )
}

/// An agent's checked request to pin the paused Studio Play moment ([`Lender::live_pin`]).
#[derive(Clone, Copy, Debug)]
pub struct LivePinCall<'a> {
    /// The scene entity to pin; `None` pins the Preview player, Studio's no-selection default.
    pub entity: Option<u64>,
    /// Trimmed, 1 to 4,096 bytes.
    pub note: &'a str,
    pub category: engine_debug::PinCategory,
    /// The paused tick the agent read; a different live tick refuses the pin.
    pub expected_tick: Option<u64>,
    /// Plan only: no file, render, clipboard or counter change.
    pub dry_run: bool,
    /// Who pins, as the audit and Studio's log name them.
    pub actor: &'a str,
}

/// A validated, saved map. Compare these bytes with held baselines before
/// committing. Keep any existing live document and its history.
pub struct MapTarget<'a> {
    pub path: &'a Path,
    pub relative: &'a str,
    pub doc: SceneDocument,
    pub bytes: &'a [u8],
    pub outgoing: &'a [u8],
}

/// The history the next pump should lend. Preview uses only the dirty flag.
pub struct OpenedMap {
    pub origin: u64,
    pub revision: u64,
    pub dirty: bool,
}

/// Validated arguments supplied by the session. The owner provides the center.
#[derive(Clone, Copy)]
pub struct ViewEdit<'a> {
    /// The authenticated connection's own execution grant, including the host ceiling.
    pub allow_execution: bool,
    pub ops: &'a [engine_scene::viewport::ViewportOp],
    pub expected_revision: u64,
    pub dry_run: bool,
    pub actor: &'a str,
}

impl<'a> ViewEdit<'a> {
    pub fn request(self, logical_center: glam::Vec2) -> engine_scene::viewport::ViewRequest<'a> {
        engine_scene::viewport::ViewRequest {
            ops: self.ops,
            expected_revision: self.expected_revision,
            actor: self.actor,
            dry_run: self.dry_run,
            logical_center,
        }
    }
}

/// Outcome of restoring the previous Studio tab when undoing a map-tab focus change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TabReturn {
    /// Studio switched back to the previous open tab.
    Restored,
    /// The previous tab was closed since the map was focused; the view entry was undone without switching tabs.
    Closed,
    /// No previous tab was recorded for this view entry; the view entry was undone without switching tabs.
    Missing,
}

/// The held map's own history and the result of a read, preview or commit.
/// Only the projected status is hypothetical in a preview.
pub struct LentView<'a> {
    /// Held scene, including its authored grid and per-layer offsets.
    pub document: &'a engine_scene::SceneDocument,
    /// Actual game projection, which may be a Play snapshot.
    pub game_projection: engine_core::GridProjection,
    pub history: &'a engine_scene::viewport::Viewport,
    pub status: engine_scene::viewport::ViewStatus,
    pub logical_center: glam::Vec2,
    /// Actual camera center including shake, even while previewing a different projection.
    pub display_center: glam::Vec2,
    pub shake: glam::Vec2,
    pub zoom: f32,
    pub scale: f32,
    pub playing: bool,
    /// The view's eyes and locks; `None` from a host without them.
    pub layers: Option<LentLayers>,
    /// Outcome of restoring the previous Studio tab when undoing an `active_tab: true` edit.
    pub tab_return: Option<TabReturn>,
}

/// The layer eyes and locks a program holds in the view of the map it lends, read as
/// `viewport`'s `layers` also when the map is parked and `studio_controls` is null.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LentLayers {
    /// Tile layers whose eye is closed in the editor's view, by index in scene order. Never
    /// the Collision layer: its eye is `collision`.
    pub hidden: LayerSet,
    /// Tile layers locked against tile edits from every door.
    pub locked: LayerSet,
    /// The Collision layer's eye: whether its overlay is drawn.
    pub collision: bool,
}

/// Project and view access between lends of the hosted map.
pub trait LentFiles {
    /// Pick against the same live or parked display that lends its camera.
    fn pick_entity(
        &self,
        _view_px: glam::Vec2,
    ) -> Result<Option<engine_scene::SceneEntityId>, engine_scene::viewport::ViewError> {
        Err(engine_scene::viewport::ViewError {
            code: "viewport_unavailable",
            path: "pick",
            expected: "a viewport with entity picking".into(),
            got: "map only".into(),
            hint: "Pick through Studio or open a standalone map.",
        })
    }

    /// Read or edit the hosted map's own transient view between map lends.
    /// A bare lender has no display and must never get a substitute view. A host with layer
    /// eyes and locks reports them in [`LentView::layers`], for a parked map too, and lends
    /// the same locks as [`LentMap::locked_layers`].
    fn viewport(
        &mut self,
        _edit: Option<ViewEdit<'_>>,
    ) -> Result<LentView<'_>, engine_scene::viewport::ViewError> {
        Err(engine_scene::viewport::ViewError {
            code: "viewport_unavailable",
            path: "viewport",
            expected: "a hosted viewport".into(),
            got: "map only".into(),
            hint: "Use Studio or a standalone session for projection commands.",
        })
    }

    /// The latest completed Studio stats sample for the hosted map, read as `viewport`'s
    /// `display.stats` (Studio stats contract v1). `None` when the host has no telemetry, has
    /// not presented a frame for this map, or the map is parked. The value is passed to the agent
    /// unchanged, so the host must never return another scene's sample. Reading it must not
    /// change the map, its history or its view.
    fn studio_stats(&self) -> Option<Value> {
        None
    }

    /// The program's interface state for the hosted map, read as `viewport`'s `display.studio`
    /// (Studio interface contract v1): project, selection, workspace, viewport, play, window and
    /// MCP status from the last actual layout. `None` before a layout or when the active scene is
    /// not the shared map. The value is passed to the agent unchanged, so the host must leave out
    /// absolute paths, credentials and unsaved document content.
    fn studio_interface(&self) -> Option<Value> {
        None
    }

    /// The host's session-wide First steps checklist (`FirstSteps::wire`), read as `viewport`'s
    /// `display.first_steps` even before the first frame or while the shared map is parked.
    fn studio_first_steps(&self) -> Option<Value> {
        None
    }

    /// An agent ran and stopped Play on the hosted map (`playtest_bot_run` journey or
    /// `debug_session` stop).
    fn note_played(&mut self) {}

    /// What the last [`Self::viewport`] edit that asked a 3D map to play came to, once: its
    /// warnings, or the refusal every door gives that map ([`play_3d_refused`]). `None` when
    /// none did.
    fn take_play_start(&mut self) -> Option<Result<Vec<Value>, Value>> {
        None
    }

    /// Advance live Studio Play by bounded fixed ticks between lends: 20 Hz on a 2D map,
    /// journaling into the running `PlayRecorder` so live debug pins still replay, and 60 Hz on
    /// a 3D one, which keeps no journal.
    fn step_play(&mut self, _call: LivePlayStep<'_>) -> Result<Value, Value> {
        Err(studio_play_step_unavailable("host without Studio Play"))
    }

    /// Capture an offscreen M7 3D PNG screenshot of the hosted map's 3D Viewport Stage (or of a
    /// project `.glb` asset when `call.glb` is set) using the host's live GPU renderer without
    /// changing Studio's active tab, camera, selection, `renderer_3d_status`, undo history or
    /// revision.
    fn capture_3d(
        &mut self,
        _call: Capture3dCall<'_>,
    ) -> Result<
        (
            crate::renderer3d::Capture3dRaw,
            engine_scene::viewport::Camera3dState,
        ),
        Value,
    > {
        Err(capture_3d_unavailable("host without 3D capture"))
    }

    /// Return the original absolute spelling of a held target, including aliases.
    fn held_map(&self, _path: &Path) -> Option<std::path::PathBuf> {
        None
    }
    /// Between lends, verify both baselines and prepare the destination. On
    /// success the current lend still belongs to the outgoing map until pump returns.
    fn open_map(&mut self, _target: MapTarget<'_>, _dry_run: bool) -> Result<OpenedMap, Value> {
        Err(crate::session::hosted_by_studio(
            "project_file_edit",
            "This host lends only one map.",
        ))
    }

    /// The program's project, as its own Files panel changes it: its file list, and the maps,
    /// scripts and prefabs it holds open.
    fn files(&mut self) -> &mut dyn ProjectFileHost;
    /// Unapplied edits outside the hosted map's history, such as animator drafts.
    fn has_map_drafts(&self) -> bool {
        false
    }
    /// The hosted map's history.
    fn history(&self) -> &UndoStack;
    /// Where the program holds the hosted map now, project-relative and `/`-separated; `None`
    /// when it no longer holds it. A file action that renamed or moved it (or undid that) moves
    /// the session there.
    fn shared_map(&self) -> Option<String>;
    /// Names who makes the entries recorded from now on, in the history of every map the
    /// program holds.
    fn set_actor(&mut self, actor: &str);
}

/// A program that lends its map, and its project's files, for [`EmbeddedHost::pump_with`].
pub trait Lender: LentFiles {
    /// The map to lend now: the one hosting started on, wherever the program holds it.
    fn lend(&mut self) -> LentMap<'_>;

    /// Render the shared map between lends, returning a PNG at [`GAME_FRAME_SIZE`].
    /// The host supplies its backend and adapter through [`EmbeddedHost::set_host_gpu`].
    fn game_frame(&mut self) -> Result<Vec<u8>, Value> {
        Err(game_frame_unavailable("host without game frame capture"))
    }

    /// Capture image and state under the same map lend. Existing image-only
    /// hosts retain the empty request and explicitly decline richer evidence.
    fn observe_game_frame(&mut self, request: GameFrameRequest) -> Result<GameFrame, Value> {
        if request != GameFrameRequest::default() {
            return Err(game_frame_unavailable(
                "host without cropped or paired game frames",
            ));
        }
        Ok(GameFrame {
            size: GAME_FRAME_SIZE,
            png: self.game_frame()?,
            frames: Vec::new(),
        })
    }

    /// Unapplied animators across the program's open maps. Requested between
    /// lends for draft inspection, authored playtests and budget checks.
    /// Idle pumps and ordinary scene validation never copy definitions.
    fn unsaved_animators(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        Vec::new()
    }

    /// Whether this live editing session itself wrote the shared map's `.autosave.json`
    /// recovery sidecar (as opposed to an unreviewed crash-recovery copy present before open).
    fn shared_map_autosave_owned(&self) -> bool {
        false
    }

    /// The `(origin, save_count, entry_id, sha256)` receipt of an explicit crash-recovery copy
    /// accepted in Studio for the shared map, so `playtest_bot_run` accepts only that exact
    /// recovered `.autosave.json` before the next save.
    fn shared_map_accepted_recovery(&self) -> Option<(u64, u64, u64, String)> {
        None
    }

    /// Pin the paused Play moment the person sees, between lends, as the program's own pin
    /// door does: the receipt (or, for a dry run, the plan) as `debug_pins` returns it, or a
    /// structured refusal. A host without Play refuses `studio_play_unavailable`.
    fn live_pin(&mut self, _call: LivePinCall<'_>) -> Result<Value, Value> {
        Err(studio_play_unavailable("host without Play pins"))
    }

    /// The local debugger data root the program keeps its pins under, so an agent's
    /// `debug_pins` reads and writes the same store; `None` uses `PATINA_DEBUG_DATA_ROOT` or
    /// the platform data folder.
    fn pin_data_root(&self) -> Option<std::path::PathBuf> {
        None
    }
}

/// One change an agent made to the lent map during a pump.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForeignChange {
    /// The revision it made (the last, for a drag's merged frames).
    pub revision: u64,
    pub actor: Option<String>,
    /// The entry it made, undid or redid.
    pub entry: u64,
    pub kind: ChangeKind,
    /// The paths the entry touched, when it is still in the history.
    pub touched: Vec<String>,
}

/// What one [`EmbeddedHost::pump`] did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PumpReport {
    /// Requests and notifications answered.
    pub answered: u32,
    pub revision_before: u64,
    pub revision_after: u64,
    /// An agent saved the map.
    pub saved: bool,
    /// An agent ran and stopped Play on the map (`playtest_bot_run` journey or `debug_session` stop).
    pub played: bool,
    /// Each committed loop save and its new saved baseline, in request order.
    pub loop_saves: Vec<(String, u64, [u64; 2])>,
    /// Each committed loop reload and its new saved baseline, in request order.
    pub loop_reloads: Vec<(String, u64, [u64; 2])>,
    /// The changes agents made, oldest first.
    pub foreign: Vec<ForeignChange>,
    /// Every path an agent's change touched during the pump: of the entries agents made, and
    /// of every entry an undo or redo moved, a cascade's included. Sorted, without repeats.
    pub touched: Vec<String>,
    /// The map lent is not the map hosting started on, so nothing was lent or answered: stop
    /// hosting ([`EmbeddedHost::stop`]), and start again on the map now held to share it.
    pub closed: bool,
    /// The pump stopped at its budget with work still waiting: pump again soon. The wake is not
    /// called again for that work.
    pub more: bool,
    /// An agent renamed or moved the hosted map; it is now here (project-relative), and the
    /// session follows it.
    pub moved_to: Option<String>,
    /// Switch after processing this report for the old history. Contains the
    /// new project-relative path and history origin.
    pub opened: Option<(String, u64)>,
}

/// Why [`EmbeddedHost::start`] could not host. The writer lock is handed back.
pub struct StartError {
    pub error: SessionError,
    pub writer: LockGuard,
}

/// The shared session of one map, hosted by the program that holds the map.
pub struct EmbeddedHost {
    hub: Hub,
    host: Host,
}

impl EmbeddedHost {
    /// Snapshot this host's activity without pumping requests or consulting the project.
    pub fn activity(&self) -> HostActivity {
        self.hub.activity()
    }

    /// Share a different saved map through the same command as a bridge.
    pub fn open_map(
        &mut self,
        files: &mut dyn LentFiles,
        path: &str,
        expected_revision: &str,
        dry_run: bool,
    ) -> Result<Value, Value> {
        let session = self.host.session_mut().ok_or_else(|| {
            crate::session::failure(
                "document_changed",
                "Sharing stopped",
                "session",
                "Start sharing the map.",
            )
        })?;
        session.studio_open(
            self.hub.studio_binding(),
            files,
            json!({
                "op":"open", "path":path, "expected_revision":expected_revision, "dry_run":dry_run
            }),
        )
    }

    /// Current map lease as seen by the person, matching session_info.lease.
    pub fn lease_info(&mut self) -> Value {
        self.host
            .session_mut()
            .map_or(Value::Null, Session::lease_info)
    }

    /// Dispatch the same lease command as an attached writer, as the person.
    pub fn lease_command(
        &mut self,
        op: &str,
        lease_id: Option<&str>,
        dry_run: bool,
    ) -> Result<Value, Value> {
        let s = self.host.session_mut().ok_or_else(|| {
            crate::session::failure(
                "lease_unavailable",
                "Sharing stopped",
                "session",
                "Start sharing the map.",
            )
        })?;
        let mut args = json!({"op":op,"dry_run":dry_run});
        if let Some(id) = lease_id {
            args["lease_id"] = json!(id);
        }
        s.lease_command(args)
    }

    /// Preflight a change to the hosted map. Even its holder must release before replacement.
    pub fn check_lease(&mut self, replacing: bool) -> Result<(), Value> {
        if let Some(s) = self.host.session_mut() {
            s.check_lease(replacing)?;
        }
        Ok(())
    }

    /// Refresh the person's write guard and the revision used for the lease audit.
    pub fn sync_lease(&mut self, history: &mut UndoStack) {
        if let Some(s) = self.host.session_mut() {
            s.sync_lease(history);
        }
    }

    /// The live Studio pump renews only the person's own lease.
    pub fn renew_studio_lease(&mut self) {
        if let Some(s) = self.host.session_mut() {
            s.renew_studio_lease();
        }
    }

    /// Names the GPU the program draws with, for `session_info.host_gpu`. Call it again
    /// whenever the program changes device; until called, `host_gpu` is null.
    pub fn set_host_gpu(&mut self, gpu: HostGpu) {
        if let Some(session) = self.host.session_mut() {
            session.set_host_gpu(gpu);
        }
    }

    /// Seeds or replaces this hosted session's audit log (carrying creation provenance or a
    /// prior share of the same project in Studio).
    pub fn continue_audit(&mut self, audit: std::collections::VecDeque<Value>) {
        if let Some(session) = self.host.session_mut() {
            session.continue_audit(audit);
        }
    }

    /// Watch changes under the same actor labels Studio shows. A cascade's
    /// additional paths are attributed to all actors of this pump. Keep the
    /// individual connections separate from the combined display label.
    pub fn note_gesture_changes(&self, history: &mut UndoStack, report: &PumpReport) {
        let mut actors = Vec::new();
        let mut recipients = Vec::new();
        for change in &report.foreign {
            let actor = change.actor.as_deref().unwrap_or("An agent");
            let recipient = self.hub.gesture_recipient(actor, change.revision);
            history.note_foreign_for(actor, &change.touched, recipient.as_slice());
            if !actors.contains(&actor) {
                actors.push(actor);
                recipients.extend(recipient);
            }
        }
        if !actors.is_empty() {
            history.note_foreign_for(&actors.join(" and "), &report.touched, &recipients);
        }
    }

    /// Starts hosting map `scene` (project-relative, as `--scene` names it) of project `root`,
    /// which the program holds and will lend. `writer` is the project's writer lock, which the
    /// program took; [`Self::stop`] hands it back. The endpoint is published in `session_dir`
    /// (the user's own session folder when `None`). `wake` is called, from another thread, when
    /// agent requests arrive and the program should [`Self::pump`].
    ///
    /// # Errors
    /// The map's path is not a map inside the project, another host already serves the
    /// project, or the endpoint cannot be published.
    pub fn start(
        root: &Path,
        scene: &Path,
        writer: LockGuard,
        permissions: Permissions,
        session_dir: Option<&Path>,
        wake: Arc<dyn Fn() + Send + Sync>,
    ) -> Result<Self, StartError> {
        let fail = |error: SessionError, writer: LockGuard| StartError { error, writer };
        let mut session = match Session::lent(root, scene, permissions) {
            Ok(s) => s,
            Err(e) => {
                let why = SessionError::new(
                    "session_map_unusable",
                    format!("Could not host this map: {e}"),
                    "Save the map inside the project folder, then start sharing again.",
                );
                return Err(fail(why, writer));
            }
        };
        let bound = match session_dir {
            Some(dir) => Endpoint::bind_in(dir, session.root()),
            None => Endpoint::bind(session.root()),
        };
        let endpoint = match bound {
            Ok(e) => e,
            Err(why) => return Err(fail(why, writer)),
        };
        let admission = Admission::new(session.scene_path(), permissions);
        session.adopt_writer(Some(writer));
        Ok(Self {
            hub: Hub::start(endpoint, admission, wake),
            host: Host::lent(session, permissions),
        })
    }

    /// Answers waiting agent requests against `lent`, in arrival order, until none is waiting,
    /// `max` are answered, or `budget` has passed. Everything lent is handed back before this
    /// returns, also if answering panics, with the history's actor `studio` again. A file
    /// action is refused: this program lends only its map ([`Self::pump_with`] lends files too).
    pub fn pump(&mut self, mut lent: LentMap<'_>, budget: Duration, max: u32) -> PumpReport {
        let start = Instant::now();
        let Some((mut report, sides)) = self.begin(&lent) else {
            return PumpReport {
                closed: true,
                ..PumpReport::default()
            };
        };
        let before = report.revision_before;
        let _ = self.drain(&mut lent, &mut report, start, budget, max, false);
        report.revision_after = lent.history.revision();
        report.foreign = foreign_changes(lent.history, before);
        report.touched = touched(lent.history, &report.foreign, &sides);
        report
    }

    /// [`Self::pump`], with the program's project lent too: an agent's `project_file_edit` is
    /// answered between lends of the map, against `lender`'s project ([`LentFiles`]), and counts
    /// as one request.
    pub fn pump_with(&mut self, lender: &mut dyn Lender, budget: Duration, max: u32) -> PumpReport {
        let start = Instant::now();
        if lender.shared_map().is_none() {
            return PumpReport {
                closed: true,
                ..PumpReport::default()
            };
        }
        let Some((mut report, sides)) = self.begin(&lender.lend()) else {
            return PumpReport {
                closed: true,
                ..PumpReport::default()
            };
        };
        let before = report.revision_before;
        loop {
            let before_played = report.played;
            let call = {
                let mut lent = lender.lend();
                self.drain(&mut lent, &mut report, start, budget, max, true)
            };
            if !before_played && report.played {
                lender.note_played();
            }
            let Some((event, kind)) = call else {
                break;
            };
            match kind {
                LenderCall::FileEdit { opening } => {
                    // The session preflights the agent by connection before any file
                    // changes. The next lend reinstalls the person's guard.
                    if !opening {
                        lender.lend().history.set_lease_guard(None);
                    }
                    self.hub.handle_with(event, &mut self.host, Some(lender));
                    if lender.shared_map().is_none() {
                        report.closed = true;
                        report.answered = report.answered.saturating_add(1);
                        return report;
                    }
                    if let Some(opened) =
                        self.host.session_mut().and_then(|s| s.opened_target.take())
                    {
                        report.opened = Some(opened);
                        report.more = true;
                        report.answered = report.answered.saturating_add(1);
                        break;
                    }
                    if let Some(moved) = self.host.session_mut().and_then(Session::take_moved) {
                        self.hub.hosted_map_moved(&moved);
                        report.moved_to = Some(moved);
                    }
                }
                LenderCall::Viewport | LenderCall::GameFrame | LenderCall::Pins { live: true } => {
                    self.hub.handle_with(event, &mut self.host, Some(lender));
                }
                LenderCall::Pins { live: false } => {
                    // Every other pin call, and an isolated debugger session whose journal its
                    // pins join, reads the lent map and the program's own pin store.
                    // A write records into the lent pin history, which moves its revision.
                    let root = lender.pin_data_root();
                    with_lent(&mut self.host, &mut lender.lend(), |host| {
                        if let Some(session) = host.session_mut() {
                            session.lent_pin_root = root;
                        }
                        self.hub.handle(event, host);
                    });
                }
                LenderCall::Loop { path, reload } => {
                    // Only Studio knows about hidden as well as visible sound tabs.
                    // Check between lends, after any Files actions in this pump.
                    let tabbed = reload.then(|| {
                        lender
                            .files()
                            .files()
                            .open_tabs
                            .iter()
                            .any(|tab| tab.canonical_path() == path)
                    });
                    let mut lent = lender.lend();
                    let revision = lent.loop_drafts.get(&path).map(|d| d.revision());
                    with_lent(&mut self.host, &mut lent, |host| {
                        if let Some(session) = host.session_mut() {
                            session.lent_loop_tab = tabbed;
                        }
                        self.hub.handle(event, host);
                    });
                    if let Some(draft) = lent.loop_drafts.get(&path)
                        && Some(draft.revision()) != revision
                    {
                        let commits = if reload {
                            &mut report.loop_reloads
                        } else {
                            &mut report.loop_saves
                        };
                        commits.push((path, draft.revision(), draft.saved_range()));
                    }
                }
                LenderCall::SessionInfo => {
                    let dirty = lender.has_map_drafts();
                    with_lent(&mut self.host, &mut lender.lend(), |host| {
                        if let Some(session) = host.session_mut() {
                            session.lent_map_drafts = dirty;
                            session.lent_activity = Some(self.hub.activity());
                        }
                        self.hub.handle(event, host);
                    });
                }
                LenderCall::UnsavedDrafts => {
                    // Read every map while the program has them all, then lend
                    // the hosted map again for the other shared draft stores.
                    let animators = lender.unsaved_animators();
                    let autosave_owned = lender.shared_map_autosave_owned();
                    let accepted_recovery = lender.shared_map_accepted_recovery();
                    with_lent(&mut self.host, &mut lender.lend(), |host| {
                        if let Some(session) = host.session_mut() {
                            session.lend_animators(animators);
                            session.lent_autosave_owned = autosave_owned;
                            session.lent_accepted_recovery =
                                accepted_recovery.map(|(origin, save_count, entry_id, sha256)| {
                                    crate::session::AcceptedRecovery {
                                        origin,
                                        save_count,
                                        entry_id,
                                        sha256,
                                    }
                                });
                        }
                        self.hub.handle(event, host);
                    });
                }
            }
            if self.host.session_mut().is_some_and(Session::take_played) {
                if !report.played {
                    lender.note_played();
                }
                report.played = true;
            }
            report.answered = report.answered.saturating_add(1);
        }
        let lent = lender.lend();
        report.revision_after = lent.history.revision();
        report.foreign = foreign_changes(lent.history, before);
        report.touched = touched(lent.history, &report.foreign, &sides);
        report
    }

    /// The report a pump starts with, and its history's sides; `None` when `lent` is not the
    /// map hosting started on. Lending another map would answer agents about it as the hosted
    /// one, and their save would write it over the hosted map's file.
    fn begin(&mut self, lent: &LentMap<'_>) -> Option<(PumpReport, Sides)> {
        let hosted = self
            .host
            .session_mut()
            .is_some_and(|s| same_file(s.opened(), lent.scene_path));
        if !hosted {
            return None;
        }
        let before = lent.history.revision();
        Some((
            PumpReport {
                revision_before: before,
                revision_after: before,
                ..PumpReport::default()
            },
            Sides::of(lent.history),
        ))
    }

    /// Answers waiting requests against `lent` until none is waiting or the budget is spent;
    /// with a lender, returns any request needing the whole project with the map handed back.
    fn drain(
        &mut self,
        lent: &mut LentMap<'_>,
        report: &mut PumpReport,
        start: Instant,
        budget: Duration,
        max: u32,
        has_lender: bool,
    ) -> Option<(Event, LenderCall)> {
        let hub = &mut self.hub;
        with_lent(&mut self.host, lent, |host| {
            let call = loop {
                if report.answered >= max || start.elapsed() >= budget {
                    report.more = true;
                    break None;
                }
                let Some(event) = hub.try_recv() else {
                    break None;
                };
                if has_lender && let Some(kind) = lender_call(&event) {
                    break Some((event, kind));
                }
                let frame = matches!(event, Event::Frame(..));
                // A stop never comes here: only the program stops its hosting.
                hub.handle(event, host);
                if frame {
                    report.answered = report.answered.saturating_add(1);
                }
            };
            report.saved |= host.session_mut().is_some_and(Session::take_saved);
            report.played |= host.session_mut().is_some_and(Session::take_played);
            call
        })
    }

    /// The program renamed or moved the hosted map itself (its own Files panel, or an undo of
    /// a rename): the session and the endpoint follow it to `relative` (project-relative).
    pub fn follow_map(&mut self, relative: &str) {
        if let Some(s) = self.host.session_mut() {
            s.hosted_map_moved(relative);
            s.take_moved();
        }
        self.hub.hosted_map_moved(relative);
    }

    /// Stops hosting: agents are disconnected (each request still waiting is answered
    /// `session_host_gone`), the endpoint is withdrawn, and the writer lock is handed back.
    pub fn stop(self) -> Option<LockGuard> {
        self.stop_with_audit().0
    }

    /// Like [`Self::stop`], also returning the session's accumulated audit entries (including any
    /// lease-disconnect events recorded while disconnecting clients).
    pub fn stop_with_audit(mut self) -> (Option<LockGuard>, std::collections::VecDeque<Value>) {
        self.hub.disconnect_all(&mut self.host);
        let (writer, audit) = match self.host.session_mut() {
            Some(s) => (s.take_writer(), s.take_audit()),
            None => (None, std::collections::VecDeque::new()),
        };
        self.hub.close();
        (writer, audit)
    }
}

/// Convert a persisted [`engine_scene::project::ProjectDraft`]'s command history into initial
/// `history_list["actions"]` entries for the opened scene session at `map_revision`.
pub fn project_creation_audit(
    draft: &engine_scene::project::ProjectDraft,
    persist_actor: &str,
    scene: &str,
    map_revision: u64,
) -> std::collections::VecDeque<Value> {
    crate::project::project_creation_audit(draft, persist_actor, scene, map_revision)
}

/// Runs `f` with `lent` swapped into `host`'s session, and swaps it back however `f` ends
/// (a panic included), leaving the history's actor `studio`.
fn with_lent<R>(host: &mut Host, lent: &mut LentMap<'_>, f: impl FnOnce(&mut Host) -> R) -> R {
    struct Lend<'h, 'l, 'a> {
        host: &'h mut Host,
        lent: &'l mut LentMap<'a>,
    }
    impl Lend<'_, '_, '_> {
        fn swap(&mut self) {
            if let Some(s) = self.host.session_mut() {
                s.swap_lent(self.lent);
            }
        }
    }
    impl Drop for Lend<'_, '_, '_> {
        fn drop(&mut self) {
            self.swap();
            // The session names each request's client on the lent history; the program's own
            // edits after the lend are the program's.
            self.lent.history.set_actor(engine_scene::actor::STUDIO);
            if let Some(s) = self.host.session_mut() {
                s.sync_lease(self.lent.history);
            }
        }
    }
    let mut lend = Lend { host, lent };
    lend.lent.history.set_lease_guard(None);
    lend.swap();
    f(lend.host)
}

enum LenderCall {
    FileEdit {
        opening: bool,
    },
    Loop {
        path: String,
        reload: bool,
    },
    SessionInfo,
    Viewport,
    GameFrame,
    /// `debug_pins` or `debug_session`, against the program's pin store; `live` when it pins
    /// the paused Studio Play moment.
    Pins {
        live: bool,
    },
    UnsavedDrafts,
}

/// Calls that need the program's other maps as well as the one it hosts.
fn lender_call(event: &Event) -> Option<LenderCall> {
    let Event::Frame(_, frame, _) = event else {
        return None;
    };
    let request = serde_json::from_slice::<serde_json::Value>(frame).ok()?;
    if request["method"] != "tools/call" {
        return None;
    }
    let args = &request["params"]["arguments"];
    match request["params"]["name"].as_str()? {
        "project_file_edit" => Some(LenderCall::FileEdit {
            opening: args["op"] == "open",
        }),
        "sound_loop" => {
            let reload = match args["op"].as_str()? {
                "save" => false,
                "reload" => true,
                _ => return None,
            };
            Some(LenderCall::Loop {
                path: args["path"].as_str()?.to_owned(),
                reload,
            })
        }
        "session_info" => Some(LenderCall::SessionInfo),
        "viewport" => Some(LenderCall::Viewport),
        "game_frame" => Some(LenderCall::GameFrame),
        "debug_pins" => Some(LenderCall::Pins {
            live: args["source"] == "studio_play",
        }),
        // An isolated debugger session journals into the store its pins are listed from.
        "debug_session" => Some(LenderCall::Pins { live: false }),
        "unsaved_drafts" => Some(LenderCall::UnsavedDrafts),
        "playtest_bot_run"
            if ["journey", "replay", "bisect"]
                .iter()
                .any(|key| args.get(*key).is_some()) =>
        {
            Some(LenderCall::UnsavedDrafts)
        }
        "scene_validate" if args["budget"].is_object() => Some(LenderCall::UnsavedDrafts),
        _ => None,
    }
}

/// Impact of a Files action on the leased map. A move supplies both paths,
/// Trash just the source and Undo neither. Some(true) changes map identity,
/// Some(false) rewrites references and None leaves this map alone.
pub fn lease_file_impact(
    host: &mut dyn ProjectFileHost,
    map: &str,
    from: Option<&str>,
    to: Option<&str>,
) -> Option<bool> {
    use engine_scene::project_files::FileUndoRecord;
    let root = host.files().project_root.clone();
    let affects = |rel: &str| {
        let rel = rel.trim().replace('\\', "/");
        if engine_scene::project_path::validate_rel(&rel).is_err() {
            // Leave invalid spellings to the normal Files validator.
            return false;
        }
        Path::new(map).starts_with(&rel)
            || root.as_ref().is_some_and(|root| {
                let path = root.join(&rel);
                let scene = root.join(map);
                same_file(&path, &scene)
                    || matches!((path.canonicalize(),scene.canonicalize()),
                (Ok(parent),Ok(file)) if file.starts_with(&parent))
            })
    };
    let Some(from) = from else {
        return match host.files().file_undo_stack.last()? {
            FileUndoRecord::RenamedOrMoved {
                old_rel,
                new_rel,
                references,
                recovery,
                ..
            } => {
                if affects(old_rel) || affects(new_rel) {
                    Some(true)
                } else {
                    (references.iter().any(|r| affects(&r.map))
                        || recovery.iter().any(|r| affects(&r.file)))
                    .then_some(false)
                }
            }
            FileUndoRecord::Trashed { entry, .. } => affects(&entry.rel_path).then_some(true),
            FileUndoRecord::CreatedMap { rel_path, .. } => affects(rel_path).then_some(true),
            FileUndoRecord::Created { .. } => None,
        };
    };
    if affects(from) || to.is_some_and(affects) {
        return Some(true);
    }
    let to = to?;
    let old = from.trim().replace('\\', "/");
    // Include recovery copies and held tabs, before the first disk rewrite.
    // A failed plan cannot prove the operation disjoint.
    match engine_scene::file_ops::preview_references(host, &old, to) {
        Ok(plan) => (plan.maps.iter().any(|r| affects(&r.map))
            || plan.recovery.iter().any(|r| affects(&r.file)))
        .then_some(false),
        Err(_) => Some(false),
    }
}

/// Match the same spelling or the same resolved file.
fn same_file(a: &Path, b: &Path) -> bool {
    a == b || matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// Which entries were live and which undone before a pump.
struct Sides {
    done: BTreeSet<u64>,
    undone: BTreeSet<u64>,
}

impl Sides {
    fn of(history: &UndoStack) -> Self {
        Self {
            done: history.summaries().iter().map(|e| e.id).collect(),
            undone: history.redo_summaries().iter().map(|e| e.id).collect(),
        }
    }
}

/// The paths agents' changes touched: of the entries they made, and of every entry that moved
/// between live and undone during the pump (all of a cascade, whoever made each entry).
fn touched(history: &UndoStack, foreign: &[ForeignChange], before: &Sides) -> Vec<String> {
    if foreign.is_empty() {
        return Vec::new();
    }
    let after = Sides::of(history);
    let moved = after
        .done
        .intersection(&before.undone)
        .chain(after.undone.intersection(&before.done));
    let made = foreign
        .iter()
        .filter(|c| c.kind == ChangeKind::Edit)
        .map(|c| &c.entry);
    let ids: BTreeSet<u64> = moved.chain(made).copied().collect();
    let paths: BTreeSet<String> = ids
        .into_iter()
        .filter_map(|id| history.touched_of(id))
        .flatten()
        .collect();
    paths.into_iter().collect()
}

/// The changes since revision `before` that the program did not make, oldest first.
fn foreign_changes(history: &UndoStack, before: u64) -> Vec<ForeignChange> {
    let touched = |id: u64| history.touched_of(id).unwrap_or_default();
    history
        .log()
        .filter(|c| c.revision > before && c.actor.as_deref() != Some(engine_scene::actor::STUDIO))
        .map(|c| ForeignChange {
            revision: c.revision,
            actor: c.actor.as_deref().map(str::to_owned),
            entry: c.entry,
            kind: c.kind,
            touched: touched(c.entry),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_scene::PaintTileCommand;
    use glam::IVec2;

    #[test]
    fn authored_runs_and_budget_checks_borrow_the_same_animator_snapshot_as_draft_inspection() {
        let request = |tool: &str, arguments: Value| {
            let bytes = serde_json::to_vec(&json!({
                "jsonrpc":"2.0","id":1,"method":"tools/call",
                "params":{"name":tool,"arguments":arguments}
            }))
            .unwrap();
            lender_call(&Event::Frame(1, bytes, 0))
        };
        for (tool, args) in [
            ("unsaved_drafts", json!({})),
            ("playtest_bot_run", json!({"journey":{}})),
            ("playtest_bot_run", json!({"replay":{}})),
            ("playtest_bot_run", json!({"bisect":{}})),
            ("scene_validate", json!({"budget":{}})),
        ] {
            assert!(
                matches!(request(tool, args.clone()), Some(LenderCall::UnsavedDrafts)),
                "{tool} {args}"
            );
        }
        assert!(request("scene_validate", json!({})).is_none());
        assert!(request("scene_validate", json!({"budget":false})).is_none());
        assert!(
            request(
                "playtest_bot_run",
                json!({"scenario":"trigger-corridor","profile":true})
            )
            .is_none()
        );
    }

    /// A project holding one saved map, `scenes/a.scene.json`.
    fn project() -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("scenes")).unwrap();
        let doc = SceneDocument::new_template("A", 32);
        std::fs::write(
            dir.path().join("scenes/a.scene.json"),
            doc.to_json_pretty().unwrap(),
        )
        .unwrap();
        dir
    }

    #[test]
    fn viewport_commit_checks_expiry_without_consuming_a_revision_on_refusal() {
        let dir = project();
        let mut s = Session::open(
            dir.path(),
            Path::new("scenes/a.scene.json"),
            Permissions {
                write: true,
                execute: false,
            },
            ComponentRegistry::with_engine_defaults(),
        )
        .unwrap();
        let start = Instant::now();
        s.set_lease_time(start);
        s.set_connection(Some((1, &Arc::default())));
        s.set_actor("stdio:first");
        s.lease_command(json!({"op":"acquire","dry_run":false}))
            .unwrap();
        s.set_connection(None);
        s.set_connection(Some((2, &Arc::default())));
        s.set_actor("stdio:second");
        let edit = json!({"expected_revision":"0","expected_view_revision":"0","dry_run":false,
            "ops":[{"op":"viewport.set_projection","projection":"isometric_2_to_1"}]});
        let apply = |s: &mut Session| {
            s.call_with(
                "viewport",
                crate::schema::Access::PreviewOrWrite,
                edit.clone(),
                None,
            )
        };
        assert_eq!(apply(&mut s).unwrap_err()["code"], "lease_held");
        s.set_lease_time(start + Duration::from_secs(31));
        let view = apply(&mut s).unwrap();
        assert_eq!(view["revision"], "0");
        assert_eq!(view["view_revision"], "1");
        assert_eq!(view["audit"][0]["actor"], "stdio:second");
        let audit = s.take_audit();
        assert_eq!(audit[1]["command"], "session.lease.expired");
        assert_eq!(audit[2]["view_revision"], "1");
        assert_eq!(audit.len(), 3);
    }

    #[test]
    fn studio_lease_survives_synchronous_agent_work_but_not_an_idle_timeout() {
        let dir = project();
        let mut s = Session::lent(
            dir.path(),
            Path::new("scenes/a.scene.json"),
            Permissions {
                write: true,
                execute: true,
            },
        )
        .unwrap();
        let start = Instant::now();
        let at = |seconds| start + Duration::from_secs(seconds);
        let acquire = json!({"op":"acquire","dry_run":false});
        let mut history = UndoStack::new();
        let receipts = Arc::default();
        s.set_lease_time(start);
        let lease = s.lease_command(acquire).unwrap()["lease"].clone();
        assert_eq!(lease["holder"], "studio");

        // Same boundaries as Hub::handle_with, Caller::drop and the return
        // from a lend. The second request alone lasts more than two TTLs.
        for (begin, end) in [(9, 34), (43, 108)] {
            s.set_lease_time(at(begin));
            s.set_connection(Some((1, &receipts)));
            s.set_lease_time(at(end));
            if end == 108 {
                // A late preflight inside a request must also see the lease.
                let refusal = s.check_lease(false).unwrap_err();
                assert_eq!(refusal["code"], "lease_held");
                assert_eq!(refusal["lease_id"], lease["lease_id"]);
            }
            s.set_connection(None);
            s.sync_lease(&mut history);
            let after = s.lease_info();
            assert_eq!(after["lease_id"], lease["lease_id"]);
            assert_eq!(after["mine"], true);
            assert_eq!(after["expires_in_ms"], 30_000);
        }
        let audit = s.take_audit();
        assert_eq!(audit.len(), 1);
        assert_eq!(audit[0]["command"], "session.lease.acquire");

        // A late request cannot revive a lease already lost while idle.
        s.set_lease_time(at(138));
        s.set_connection(Some((1, &receipts)));
        s.check_lease(false).unwrap();
        s.set_connection(None);
        s.renew_studio_lease();
        assert!(s.lease_info().is_null());
        let audit = s.take_audit();
        assert_eq!(audit.len(), 1);
        assert_eq!(audit[0]["command"], "session.lease.expired");
        assert_eq!(audit[0]["lease_id"], lease["lease_id"]);
    }

    #[test]
    fn answering_a_request_in_studio_never_renews_a_bridge_lease() {
        let dir = project();
        let mut s = Session::lent(
            dir.path(),
            Path::new("scenes/a.scene.json"),
            Permissions {
                write: true,
                execute: true,
            },
        )
        .unwrap();
        s.adopt_writer(Some(crate::session::take_writer_lock(dir.path()).unwrap()));
        let start = Instant::now();
        let receipts = Arc::default();
        s.set_lease_time(start);
        s.set_connection(Some((1, &receipts)));
        s.set_actor("stdio:alice");
        s.lease_command(json!({"op":"acquire","dry_run":false}))
            .unwrap();
        s.set_connection(None);
        s.set_lease_time(start + Duration::from_secs(9));
        s.set_connection(Some((1, &receipts)));
        s.set_lease_time(start + Duration::from_secs(34));
        s.set_connection(None);
        assert!(s.lease_info().is_null());
        let audit = s.take_audit();
        assert_eq!(audit.len(), 2);
        assert_eq!(audit[1]["command"], "session.lease.expired");
        assert_eq!(audit[1]["actor"], "stdio:alice");
    }

    /// A panic while the map is lent hands everything back, with the history's actor `studio`.
    #[test]
    fn a_panic_while_lent_hands_the_map_back() {
        let dir = project();
        let session = Session::lent(
            dir.path(),
            Path::new("scenes/a.scene.json"),
            Permissions {
                write: true,
                execute: true,
            },
        )
        .unwrap();
        let mut host = Host::lent(session, Permissions::default());
        let mut doc = SceneDocument::new_template("Studio's", 32);
        let mut history = UndoStack::new();
        history.set_actor(engine_scene::actor::STUDIO);
        let (mut registry, mut prefabs) = (ComponentRegistry::new(), PrefabRegistry::new());
        let mut known = KnownMapFiles::default();
        let original = doc.clone();
        let path = dir.path().join("scenes/a.scene.json");
        let mut lent = LentMap {
            doc: &mut doc,
            history: &mut history,
            registry: &mut registry,
            prefabs: &mut prefabs,
            known: &mut known,
            materials: &mut Default::default(),
            sprites: &mut Default::default(),
            scripts: &mut engine_script::drafts::ScriptDrafts::new(
                engine_script::scene_play::script_registry(),
            ),
            prefab_drafts: &mut Default::default(),
            loop_drafts: &mut Default::default(),
            pins: &mut Default::default(),
            play_pair: &mut Default::default(),
            scene_path: &path,
            locked_layers: LayerSet::default(),
        };
        with_lent(&mut host, &mut lent, |host| {
            host.session_mut().unwrap().lent_loop_tab = Some(true);
        });
        assert_eq!(host.session_mut().unwrap().lent_loop_tab, None);
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            with_lent(&mut host, &mut lent, |host| {
                let s = host.session_mut().unwrap();
                s.set_actor("stdio:agent-a");
                s.lent_loop_tab = Some(false);
                panic!("answering failed");
            })
        }));
        assert!(unwound.is_err());
        assert_eq!(host.session_mut().unwrap().lent_loop_tab, None);
        assert_eq!(*lent.doc, original, "the document is back");
        // An edit now is Studio's, not the agent's the lend named last.
        lent.history
            .execute(
                lent.doc,
                lent.registry,
                lent.prefabs,
                PaintTileCommand::single("Ground", IVec2::ZERO, 3, None),
            )
            .unwrap();
        assert_eq!(
            lent.history.entries().last().unwrap().actor,
            Some(engine_scene::actor::STUDIO)
        );
        let s = host.session_mut().unwrap();
        assert_eq!(
            s.call_with(
                "session_info",
                crate::schema::Access::Read,
                serde_json::json!({}),
                None,
            )
            .unwrap_err()["code"],
            "session_map_not_lent",
            "nothing is lent now"
        );
    }
}
