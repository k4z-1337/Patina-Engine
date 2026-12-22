//! Headless-testable state machine for **Patina Studio** (`StudioState`), including:
//! - E1 authoring commands (`PaintTileCommand`, `PlaceEntityCommand`, `SetPropertyCommand`, `DeleteEntityCommand`)
//! - Bounded flood-fill, grid snapping, integer zoom & pan camera
//! - `EditorPlugin` (`S8`) & `StudioSceneValidator` (`S9` Problems panel)
//! - Cancel-safe modal workflows (`StartScreen`, `Open`, `Save As`, `New`, `ControlsHelp`)
//! - Isolated `PreviewSession` Play-In-Editor simulation (`F5` / `Esc`) with player walk & NPC patrol.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
#[cfg(not(target_family = "wasm"))]
use std::path::{Path, PathBuf};

use engine_core::{Entity, Transform};
use engine_ecs::Name;
use engine_net::{LoopbackTransport, NetEvent, Transport};
use engine_scene::command_bus::SceneEdit;
use engine_scene::document::Space;
use engine_scene::first_steps::FirstSteps;
use engine_scene::starter::maps;
#[cfg(not(target_family = "wasm"))]
use engine_scene::starter::maps::{Sample, map_slug, new_scene_target};
use engine_scene::viewport::gizmo3d::document_space;
use engine_scene::{
    ComponentRegistry, LdtkEntityMeta, PrefabRegistry, PreviewSession, ProblemSeverity,
    SceneDocument, SceneEntityId, SceneLayerKind, SceneSdkError, SceneValidator, UndoStack,
    ValidationProblem,
};
use engine_script::{
    CompileResult, DiagnosticSeverity, InteractionIntent, PatinaBehavior, ScriptCardKind,
    ScriptRuntime, ScriptValue, Span,
};
use glam::{IVec2, UVec2, Vec2};

pub use camera::CameraRig3d;
pub(crate) use camera::SNAP_TRANSLATE_3D_M;
#[cfg(not(target_family = "wasm"))]
pub(crate) use camera::{CAMERA_3D_CLOSER, CAMERA_3D_FARTHER};
/// The exported game's camera view in world pixels: the authored-scene player renders this
/// `internal_size` and clamps its camera with half of it. Studio's game frame shows the same
/// view, at a whole-number zoom (`2` in its `640 × 360` captures).
pub const GAME_VIEW_PX: UVec2 = UVec2::new(320, 180);
use serde_json::{Value, json};

use crate::project_files::{
    LeftRailMode, OpenTabKind, ProjectExplorerState, ProjectItemKind, VisibleTreeRow,
};
use crate::sample::{PlayerSpawn, SampleNpc, SampleProp, build_meadowbrook_sample_scene};
use crate::script_workspace::{
    BehaviorTemplateKind, ScriptDocument, ScriptViewMode, ScriptWorkspaceState, WorkspaceSurface,
};

/// The prefab Place has selected in a fresh session, and again after opening another project.
const FRESH_PLACE_PREFAB: &str = "npc.villager";
/// The category Place lists in a fresh session, and again after opening another project.
const FRESH_PLACE_CATEGORY: &str = "All";

/// Active viewport authoring tool (`EDITOR_DESIGN.md` Sec 2.2–2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudioTool {
    /// Select entities (`V`).
    Select,
    /// Move selected entity with optional grid snap (`W`).
    Move,
    /// Rotate selected entity in the 3D viewport (`R`).
    Rotate,
    /// Scale selected entity in the 3D viewport (`T`).
    Scale,
    /// Paint selected tile onto active layer (`B`).
    Brush,
    /// Erase tiles to `0` on active layer (`E`).
    Eraser,
    /// Flood-fill contiguous matching tiles within a bounded region (`G`).
    Fill,
}

impl StudioTool {
    /// Short display title.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Select => "Select",
            Self::Move => "Move",
            Self::Rotate => "Rotate",
            Self::Scale => "Scale",
            Self::Brush => "Brush",
            Self::Eraser => "Eraser",
            Self::Fill => "Fill",
        }
    }

    /// Single-key shortcut badge.
    pub const fn shortcut(self) -> &'static str {
        match self {
            Self::Select => "V",
            Self::Move => "W",
            Self::Rotate => "R",
            Self::Scale => "T",
            Self::Brush => "B",
            Self::Eraser => "E",
            Self::Fill => "G",
        }
    }
}

/// Top-level Studio layout mode (`EDITOR_DESIGN.md` Sec 3 & `docs/studio-design/`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiMode {
    /// Streamlined 3-tab contextual workflow (`Tiles | Place | Inspector`) with one primary `Play` header action.
    Simple,
    /// Full docked desktop layout (`Asset Browser`, `Hierarchy`, `Viewport`, `Inspector`, `Bottom Dock`).
    Advanced,
}

/// Contextual side-panel tab in `UiMode::Simple` (`#185` / `T-25`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimpleTab {
    /// Paint terrain & decor tiles and manage layers.
    Tiles,
    /// Place & move prefabs and browse scene instances.
    Place,
    /// Inspect & tweak component properties.
    Inspector,
}

/// Active tab in the bottom dock (`UiMode::Advanced`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BottomTab {
    /// Tile Palette swatches.
    TilePalette,
    /// Scene validation diagnostics (`S9`).
    Problems,
    /// Undo/Redo command stack (`S7`).
    UndoHistory,
    /// Timestamped Studio & Play-In-Editor log.
    Console,
    /// Locally recorded Play-In-Editor comments.
    Comments,
}

/// Visual colour scheme for Patina Studio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StudioTheme {
    /// Oxidized bronze, verdigris teal & deep slate dark theme.
    PatinaDark,
    /// Warm parchment & verdigris studio light theme.
    PatinaLight,
}

/// Destructive document replacement or exit gated behind Save / Discard / Cancel when `undo.is_dirty()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PendingDestructiveAction {
    /// Replace current scene with `"Meadowbrook Sample"`.
    OpenSample,
    /// Replace current scene with `"Trial Courtyard"` (`T-78` gated 3v3 trial template).
    OpenTrialTemplate,
    /// Replace current scene with `"Approach Road"` (`T-83` tease-and-return road template).
    OpenApproachTemplate,
    /// Replace current scene with `"Supply Waystation"` (`T-88` coin-checked counter + free rest template).
    OpenSupplyTemplate,
    /// Replace current scene with `"Roster Gate"` (`T-93` safe-hub party / roster gate template).
    OpenRosterTemplate,
    /// Replace current scene with `"Reconnect Digest"` (`T-103` While You Were Away digest template).
    OpenDigestTemplate,
    /// Replace current scene with `"Errand / Notice Board"` recipe template.
    OpenErrandTemplate,
    /// Replace current scene with `"Practice Trial"` tactical recipe template.
    OpenPracticeTrialTemplate,
    /// Replace current scene with a blank template.
    NewScene {
        /// Chosen here for good: a map never changes space.
        space: Space,
        /// New scene name.
        name: String,
        /// Logical grid size (`32` or `64`).
        tile_size: u32,
    },
    /// Replace current scene by loading `path` from disk.
    OpenScene {
        /// Path to `*.scene.json`.
        path: String,
    },
    /// Replace current scene by importing an LDtk level (`*.ldtk`).
    ImportLdtk {
        /// Path to `*.ldtk`.
        path: String,
        /// Optional level identifier (`None` = first level).
        level: Option<String>,
    },
    /// Replace current scene with crash-recovery `.autosave.json`.
    RecoverAutosave,
    /// Open an existing project folder (or open the project directory chooser when `path` is `None`).
    #[cfg(not(target_family = "wasm"))]
    OpenProject {
        /// Optional resolved project folder path.
        path: Option<String>,
    },
    /// Open the New Project dialog (optionally pre-selecting a bundled `Template` or `Sample`).
    #[cfg(not(target_family = "wasm"))]
    NewProject {
        /// Optional bundled template to preselect.
        template: Option<engine_scene::project::Template>,
        /// Optional built-in starter sample to preselect.
        sample: Option<engine_scene::starter::maps::Sample>,
    },
    /// Close the Patina Studio desktop window.
    CloseWindow,
}

/// Recent project / scene entry displayed on the Start Screen (`studio-workspace.md` §1).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecentProjectEntry {
    /// Display title (e.g. `"Meadowbrook"`).
    pub name: String,
    /// Relative or absolute project/scene path.
    pub path: String,
    /// Human-readable timestamp / status caption.
    pub opened_label: String,
    /// Whether this entry's file/folder was moved or deleted (`Locate…` / `Remove`).
    pub is_missing: bool,
}

/// Modal dialogs that preserve the in-memory authoring document when cancelled.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StudioModal {
    /// Welcome / Start Screen (`Open Sample`, `New Blank`, `Open File`, `Import LDtk`, `Cancel`).
    StartScreen,
    /// Open an existing `*.scene.json` from disk.
    OpenScene {
        /// Editable file path text.
        input_path: String,
    },
    /// Import an existing LDtk (`*.ldtk`) level into a `SceneDocument`.
    ImportLdtk {
        /// Editable `.ldtk` file path text.
        input_path: String,
        /// Optional level identifier (blank = first level).
        level_name: String,
    },
    /// Save current scene to a chosen `*.scene.json` path.
    SaveSceneAs {
        /// Editable file path text.
        input_path: String,
    },
    /// Create a fresh blank template scene.
    NewScene {
        space: Space,
        /// New scene display name.
        name: String,
        /// Logical grid size in pixels (`32` or `64`).
        tile_size: u32,
        /// Why creating it was refused (its file already exists), shown in the dialog until
        /// the name changes.
        refused: Option<String>,
    },
    /// Unsaved changes guard (`Save`, `Discard`, `Cancel`) protecting dirty documents (`#166`).
    UnsavedChangesPrompt {
        /// Action executed only after `Save` succeeds or `Discard` is chosen.
        pending: PendingDestructiveAction,
    },
    /// Discoverable keyboard & mouse controls cheat-sheet (`F1`).
    ControlsHelp,
}

/// Follow-up action to run once an unrooted session is saved into a newly chosen project folder.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum UnrootedSaveFollowUp {
    /// Keep the saved map open in the newly adopted project folder.
    StayOpen,
    /// Finish the pending action from `UnsavedChangesPrompt` (`Save & Continue`).
    ContinuePending(PendingDestructiveAction),
    /// Close the tab whose dirty-close prompt requested `Save`.
    CloseTab(usize),
    /// Share the saved map with agents: the person chose **Save and share…** in the MCP menu.
    Share,
}

/// Queued project chooser modal to open on the next UI frame after saving or discarding an unrooted session.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum QueuedProjectPicker {
    /// Open existing project chooser (`create = false`).
    Open,
    /// Open New Project chooser (`create = true`), optionally pre-selecting a template or sample.
    Create {
        template: Option<engine_scene::project::Template>,
        sample: Option<engine_scene::starter::maps::Sample>,
    },
}

mod camera;
#[cfg(not(target_family = "wasm"))]
mod diamond_sprites;
pub(crate) mod game_projection;
#[cfg(test)]
mod layer_tests;
#[cfg(not(target_family = "wasm"))]
mod particles;
mod workspace;
use camera::MapView;
#[cfg(not(target_family = "wasm"))]
pub(crate) use workspace::LAYERS_PAST_CAP;

/// Logged when a whole replaced map brought another layer list ([`StudioState::sync_layers`]).
const LAYERS_RESTARTED: &str =
    "Layer list changed; view history restarted, every layer shown and unlocked.";

/// Seconds of unsaved edits before Studio writes a crash-recovery copy.
#[cfg(not(target_family = "wasm"))]
const AUTOSAVE_SECS: f32 = 60.0;

/// An autosave timer whose document was clean at the last tick. Its first dirty tick starts
/// the minute from zero instead of adding the time since that clean tick.
#[cfg(not(target_family = "wasm"))]
const CLEAN_AT_LAST_TICK: f32 = -1.0;
pub use engine_scene::viewport::GridProjection;

/// Viewport 2D camera with integer zoom steps, HiDPI whole-pixel scaling, projection mode, and overlay toggles.
#[derive(Debug, Clone)]
pub struct ViewportCamera {
    /// Camera center in projected view-world pixels.
    pub center_world: Vec2,
    /// Active grid projection (`Orthogonal` or `Isometric2to1`).
    pub projection: GridProjection,
    /// Zoom step index into `ZOOM_SCALES` (`0 -> 50%`, `1 -> 100%`, `2 -> 200%`, `3 -> 300%`, `4 -> 400%`).
    pub zoom_index: usize,
    /// Display scale factor (`ctx.pixels_per_point()`, `1.0` in headless tests) for whole-pixel art scaling.
    pub pixels_per_point: f32,
    /// Draw logical tile grid lines.
    pub show_grid: bool,
    /// Draw translucent collision overlay tiles.
    pub show_collision: bool,
    /// Draw entity selection & bounding boxes.
    pub show_bounds: bool,
    /// Draw the game's [`GAME_VIEW_PX`] camera frame guide (`art-2p5d-4k` v2).
    pub show_camera_frame: bool,
}

/// Supported pixel-clean logical zoom multipliers (`0.5x` overview + `1x..4x` integer pixel steps).
pub const ZOOM_SCALES: [f32; 5] = [0.5, 1.0, 2.0, 3.0, 4.0];

/// The fill window, shared with MCP's `tile.fill`.
pub use engine_scene::{FLOOD_FILL_AHEAD, FLOOD_FILL_BEHIND};

impl Default for ViewportCamera {
    fn default() -> Self {
        Self {
            center_world: Vec2::ZERO,
            projection: GridProjection::Orthogonal,
            zoom_index: 2, // 200% crisp pixel-art default on desktop (`map-workspace-dark`)
            pixels_per_point: 1.0,
            show_grid: true,
            show_collision: false,
            show_bounds: true,
            show_camera_frame: true,
        }
    }
}

impl ViewportCamera {
    /// Active logical zoom factor (`0.5`..=`4.0`).
    pub fn scale(&self) -> f32 {
        ZOOM_SCALES[self.zoom_index.min(ZOOM_SCALES.len() - 1)]
    }

    /// Physical pixels per art pixel on the offscreen render target (whole integer `>= 1.0` for `>= 100%` zoom).
    pub fn effective_px_scale(&self) -> f32 {
        let ppp = self.pixels_per_point.max(0.5);
        let logical = self.scale();
        if logical >= 1.0 {
            (logical * ppp).round().max(1.0)
        } else {
            (logical * ppp).max(0.5)
        }
    }

    /// Steps zoom in (`delta > 0`) or out (`delta < 0`) in discrete integer steps.
    pub fn step_zoom(&mut self, delta: i32) {
        if delta > 0 {
            self.zoom_index = (self.zoom_index + 1).min(ZOOM_SCALES.len() - 1);
        } else if delta < 0 {
            self.zoom_index = self.zoom_index.saturating_sub(1);
        }
    }

    /// Projects a logical world position `(gx * ts, gy * ts)` into 2D camera view-world coordinates.
    pub fn logical_to_view(&self, logical_pos: Vec2, _tile_size: f32) -> Vec2 {
        self.projection.to_view(logical_pos)
    }

    /// Unprojects a view-world coordinate into logical world pixels.
    pub fn view_to_logical(&self, view_pos: Vec2, _tile_size: f32) -> Vec2 {
        self.projection.to_logical(view_pos)
    }

    /// Converts a viewport-local physical pixel coordinate `(px, py)` inside `(vp_w, vp_h)` to logical world space.
    pub fn screen_to_world(&self, local_px: Vec2, viewport_size: Vec2, tile_size: f32) -> Vec2 {
        let view_pos =
            self.center_world + (local_px - viewport_size * 0.5) / self.effective_px_scale();
        self.view_to_logical(view_pos, tile_size)
    }

    /// Converts a logical world-space coordinate to viewport-local physical pixel coordinates.
    pub fn world_to_screen(&self, logical_pos: Vec2, viewport_size: Vec2, tile_size: f32) -> Vec2 {
        let view_pos = self.logical_to_view(logical_pos, tile_size);
        (view_pos - self.center_world) * self.effective_px_scale() + viewport_size * 0.5
    }
}

/// Extension trait allowing games to register custom components, prefabs, and validators (`S8`).
pub trait EditorPlugin {
    /// Human-readable plugin name.
    fn name(&self) -> &str;
    /// Registers custom components, prefabs, or `SceneValidator`s into Patina Studio.
    fn build(&self, studio: &mut StudioState);
}

/// Built-in Studio validator checking spawn presence, map bounds, and NPC patrol sanity (`S9`).
/// It lives with the starter pack so MCP's `scene_validate` runs the same checks.
pub use engine_scene::starter::StarterSceneValidator as StudioSceneValidator;

/// Console log severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogLevel {
    /// Informational event.
    Info,
    /// Authoring or validation warning.
    Warn,
    /// Rejected edit or I/O error.
    Error,
}

/// Single entry in Patina Studio's Console panel.
#[derive(Debug, Clone)]
pub struct ConsoleEntry {
    /// Severity level.
    pub level: LogLevel,
    /// Human-readable message.
    pub text: String,
}

#[derive(Debug, Clone, Copy)]
struct NpcPatrolState {
    origin: Vec2,
    direction: f32,
}

/// The scene's cue map and project at Play start. The output device and sound assets live
/// in the isolated preview and are opened only when a page first needs them.
#[cfg(not(target_family = "wasm"))]
struct PlayMenuAudio {
    sounds: engine_audio::MenuSounds,
    project: Option<PathBuf>,
    reader: engine_core::EventReader<engine_assets::AssetEvent<engine_assets::AudioAsset>>,
}

#[cfg(not(target_family = "wasm"))]
fn menu_cue_warning(page: &str, cue: &str, reason: &str) -> String {
    format!("Game menu cue \"{cue}\" on page {page} is not played: {reason}")
}

/// A validated fork. Starting Play takes ownership of this same world.
struct PreparedPlay {
    session: PreviewSession,
    fixed_controller: bool,
    attached_behaviors: Vec<(SceneEntityId, String, BTreeMap<String, ScriptValue>)>,
}

/// Only an actual attempt to start Play can publish script diagnostics.
enum PlayFeedback {
    Ready,
    Missing(String),
    Blocked(String),
    Diagnostic {
        banner: String,
        asset: String,
        owner: SceneEntityId,
        span: Span,
    },
}

/// Live Play-In-Editor runtime wrapping an isolated `PreviewSession` (`S4`).
pub struct LivePieRuntime {
    // The F9 pause belongs to this preview. Its only setter is the hosted
    // viewport command, independent of the game menu.
    pub(crate) comment_paused: bool,
    /// Isolated ECS `App` + `World` forked from `SceneDocument`.
    pub session: PreviewSession,
    /// Controlled player entity inside `session.world()`.
    pub player_entity: Entity,
    /// Per-NPC patrol origin & current direction (`+1.0` or `-1.0`).
    npc_patrols: HashMap<Entity, NpcPatrolState>,
    /// Projected camera center at Play start. Stop projects the saved logical
    /// center into the current view, which may use a different projection.
    pub saved_camera_center: Vec2,
    saved_logical_center: Vec2,
    /// Authoring selection saved at Play start and restored on Stop.
    pub saved_selection: Option<SceneEntityId>,
    /// Authoring tool saved at Play start and restored on Stop (`T-28`).
    pub saved_tool: StudioTool,
    /// Authoring Simple-mode tab saved at Play start and restored on Stop (`T-28`).
    pub saved_simple_tab: SimpleTab,
    /// Authoring workspace surface (`Map` vs `Script`) saved at Play start and restored on Stop (`T-21`).
    pub saved_surface: WorkspaceSurface,
    /// Elapsed preview simulation time in seconds.
    pub elapsed_secs: f32,
    /// Active proximity dialogue or sign caption `(speaker, text)`.
    pub active_interaction: Option<(String, String)>,
    /// Authoritative fixed-tick Patina Script runtime (`S1`).
    pub script_runtime: ScriptRuntime,
    pub(crate) scene_tweens: engine_scene::tween::SceneTweens,
    /// The scene's camera shakes, played on the player's camera from script cues
    /// (`engine_script::camera`), as the exported game plays them.
    pub(crate) scene_camera: engine_script::camera::SceneCamera,
    /// The scene's game menu (`accessible_menu`), which F1 opens over the paused Play through
    /// the host the exported game drives (`engine_ui::accessibility::pause`). `None` when the
    /// scene has none, or it does not read. Studio on the web has no game menu in Play.
    #[cfg(not(target_family = "wasm"))]
    pub game_menu: Option<engine_ui::accessibility::pause::DetachedMenu>,
    #[cfg(not(target_family = "wasm"))]
    menu_audio: PlayMenuAudio,
    /// The shake offset (view px) added to the camera centre on the last frame, taken back off
    /// before the follow, so the follow never sees it.
    pub(crate) camera_shake: Vec2,
    /// Map of `asset_path -> running draft_rev` currently active in `script_runtime`.
    pub running_script_revs: BTreeMap<String, u64>,
    /// Authored map revision used to fork this world. Later edits keep their own revision.
    pub play_revision: u64,
    /// Completed 20 Hz world steps. One-shot interactions may advance only the script clock.
    pub world_tick: u64,
    /// Next simulation tick for `script_runtime`.
    pub script_tick: u64,
    pub(crate) sensor_reader: engine_core::EventReader<engine_ecs::physics2d::SensorEvent2d>,
    /// Accumulated seconds toward the next `20 Hz` (`0.05 s`) fixed script tick.
    pub fixed_tick_accum: f32,
    /// Accumulated seconds toward the next `60 Hz` optional dynamic physics step.
    pub dynamics_accum: f32,
    /// Monotonic `60 Hz` step counter for optional dynamic physics in Play mode.
    pub dynamics_tick: u64,
    /// Hits queued in Play for the next fixed tick, where the Play recorder applies and
    /// journals them (see [`crate::replay::PlayHit`]).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) pending_hits: Vec<crate::replay::PlayHit>,
    /// What became of the scripts' destructible hits (`patina.destruction_damage`), newest
    /// last, at most [`SCRIPT_DAMAGE_REPORTS`]. Studio on the web has no destruction runtime.
    #[cfg(not(target_family = "wasm"))]
    pub script_damage: VecDeque<ScriptDamageReport>,
    /// Script effects Play did not play (`engine_script::unplayed`), newest last, at most
    /// [`SCRIPT_NOT_PLAYED_REPORTS`].
    pub script_not_played: VecDeque<engine_script::unplayed::NotPlayed>,
    /// Accumulated seconds toward the next `60 Hz` 2D skeletal rig tick.
    pub rig_accum: f32,
    /// Next monotonic interaction sequence number for the `"local"` preview session.
    pub next_intent_seq: u64,
    /// Latest dialogue cue `(speaker, text)` emitted by a `.pscript` handler during Play.
    pub scripted_dialogue: Option<(String, String)>,
    /// Notice set if user clicks authoring tools or tweaks temporary Inspector properties while Play mode is running.
    pub discarded_edit_notice: Option<String>,
    /// Client half of the in-process `LoopbackTransport` PIE channel (`editor-sdk-v1` §3).
    pub client_transport: LoopbackTransport,
    /// Server half of the in-process `LoopbackTransport` PIE channel (`editor-sdk-v1` §3).
    pub server_transport: LoopbackTransport,
    /// Count of client->server->client frames exchanged over `LoopbackTransport` during this Play session.
    pub loopback_frames_exchanged: u64,
    /// Temporary Play-mode Inspector overrides (`entity -> component -> field -> value`), discarded on Stop!
    pub temp_overrides: BTreeMap<SceneEntityId, BTreeMap<String, Value>>,
    /// Number of temporary Inspector tweaks applied during Play mode.
    pub temp_tweak_count: usize,
    /// Fixed 60 Hz 3D simulation clock (`0` on 2D maps).
    pub(crate) clock_3d: engine_scene::SceneClock,
    /// Integer nanosecond×60 presentation pacer for 3D Play (`unused` on 2D maps).
    pub(crate) pacer_3d: engine_scene::ScenePacer3d,
    /// Frozen 32-byte play content identity for `"world3d/1"` digests during 3D Play.
    pub(crate) content_identity_3d: [u8; 32],
    /// The map as Play started on it, which Play keeps (ADR-0014 (i)).
    pub(crate) map: PlayMap,
    /// This Play's journal, begun on its first Studio frame ([`StudioState::advance_play`]).
    /// It ends with Play, and Undo Stop starts a fresh one.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) recorder: Option<crate::play_pins::PlayRecorder>,
}

/// What of the map Play reads each step, taken when Play starts: an agent's edit during Play
/// changes the map, not the game being played.
pub(crate) struct PlayMap {
    pub(crate) space: Space,
    projection: GridProjection,
    /// Use the exported game's fixed controller and swept colliders.
    fixed_controller: bool,
    /// Logical offset to the actor's foot, or None for a map without an actor.
    follow_offset: Option<Vec2>,
    /// The map's tile size in pixels, at least 1.
    tile_size: f32,
    /// The painted map's bounds in world pixels, `(min, max)`.
    bounds: Option<(Vec2, Vec2)>,
    /// The `Collision` layer, if the map had one; shared so a step need not copy it.
    collision: Option<std::sync::Arc<engine_scene::TileLayerDoc>>,
}

/// Not-played script effect reports a Play session keeps.
pub const SCRIPT_NOT_PLAYED_REPORTS: usize = 64;

/// Script damage reports a Play session keeps.
#[cfg(not(target_family = "wasm"))]
pub const SCRIPT_DAMAGE_REPORTS: usize = 64;

/// What became of one script hit in Play: the destruction tick it landed on and the bonds it
/// broke, or why it was refused, changing nothing.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, Clone, PartialEq)]
pub struct ScriptDamageReport {
    /// Script tick the hit was committed on.
    pub script_tick: u64,
    /// Destructible the script named.
    pub entity: u64,
    pub outcome: Result<(u64, u32), engine_destruction::Issue>,
}

impl LivePieRuntime {
    /// Sample the actual Play world for every kind of script tick, including
    /// a direct interaction before the first movement after reopening a slot.
    fn sample_script_player(&mut self) {
        self.script_runtime
            .set_player_cell(engine_script::scene_play::player_cell(
                self.session.world(),
                self.player_entity,
                self.map.tile_size,
            ));
    }

    /// The prompt, input, recorded intent and exported game must choose the same actor.
    fn interactable(&self, player: Vec2) -> Option<SceneEntityId> {
        engine_script::scene_play::nearest_interactable(
            player,
            self.session
                .world()
                .query::<(Entity, &Transform, &PatinaBehavior)>()
                .iter()
                .filter_map(|(entity, transform, _)| {
                    let id = self.session.map.ecs_to_scene.get(&entity)?;
                    Some((id.0, transform.position.truncate()))
                }),
            self.map.tile_size,
        )
        .map(SceneEntityId)
    }

    /// Land a committed script tick's destructible hits through the destruction runtime, as
    /// the exported game does, and keep and log what became of each.
    #[cfg(not(target_family = "wasm"))]
    fn apply_destruction_damage(&mut self, tick: &engine_script::TickOutcome) {
        use engine_destruction_2d::runtime::{Destruction2d, ScriptHit, land_script_hits};
        let mut wanted = Vec::new();
        for hit in engine_script::damage::destruction_damage(tick) {
            match hit {
                Ok(h) => wanted.push(ScriptHit {
                    entity: h.entity,
                    at_px: h.at_px,
                    kind: h.kind,
                    amount_j: h.amount_j,
                }),
                Err(m) => log::warn!(
                    "Script damage at script tick {}: argument {} is missing or of the wrong type",
                    tick.tick,
                    m.argument
                ),
            }
        }
        if wanted.is_empty() {
            return;
        }
        let out = land_script_hits(
            self.session.app.resources.get_mut::<Destruction2d>(),
            &wanted,
        );
        for (hit, result) in wanted.iter().zip(out) {
            let outcome = result.map(|(at, events)| {
                let broke = events
                    .iter()
                    .filter(|e| matches!(e, engine_destruction::JournalEvent::BondBroken { .. }))
                    .count();
                (at, u32::try_from(broke).unwrap_or(u32::MAX))
            });
            match &outcome {
                Ok((at, broke)) => log::info!(
                    "Script damage on entity {} landed at destruction tick {at}, {broke} bonds broke",
                    hit.entity
                ),
                Err(i) => log::warn!(
                    "Script damage on entity {} refused: {} at {} (expected {}, got {}). {}",
                    hit.entity,
                    i.code,
                    i.path,
                    i.expected,
                    i.got,
                    i.hint
                ),
            }
            if self.script_damage.len() == SCRIPT_DAMAGE_REPORTS {
                self.script_damage.pop_front();
            }
            self.script_damage.push_back(ScriptDamageReport {
                script_tick: tick.tick,
                entity: hit.entity,
                outcome,
            });
        }
    }

    /// Studio on the web is built without destruction: each script hit is reported and
    /// changes nothing, as in a game built without it.
    #[cfg(target_family = "wasm")]
    fn apply_destruction_damage(&mut self, tick: &engine_script::TickOutcome) {
        for hit in engine_script::damage::destruction_damage(tick)
            .into_iter()
            .flatten()
        {
            log::warn!(
                "Script damage on entity {} refused: destruction.not_built (Studio on the web is built without destruction, so the hit changes nothing)",
                hit.entity
            );
        }
    }

    /// Play a committed script tick's effects beyond dialogue, as the exported game does:
    /// tweens, destructible hits, camera shakes, then a report of everything not played
    /// (`engine_script::unplayed`), logged and kept.
    fn apply_script_tick(
        &mut self,
        registry: &ComponentRegistry,
        tick: &engine_script::TickOutcome,
    ) {
        let result = engine_script::tween::step(
            tick,
            &mut self.scene_tweens,
            registry,
            &self.session.map,
            &mut self.session.app.world,
        );
        self.apply_destruction_damage(tick);
        for shake in self.scene_camera.play(tick) {
            log::info!("Script camera shake: {shake}");
        }
        for n in engine_script::unplayed::tween_failures(tick.tick, result.errors)
            .into_iter()
            .chain(engine_script::unplayed::not_played(
                tick,
                &self.scene_camera,
            ))
        {
            log::warn!("Script effect not played: {n}");
            if self.script_not_played.len() == SCRIPT_NOT_PLAYED_REPORTS {
                self.script_not_played.pop_front();
            }
            self.script_not_played.push_back(n);
        }
    }
}

#[cfg(not(target_family = "wasm"))]
impl LivePieRuntime {
    /// Restore the patrol phase only when all actors and their spawn points
    /// still match the newly opened map. Verify the entire set before writing.
    pub(crate) fn restore_journey_patrols(
        &mut self,
        saved: &BTreeMap<u64, [u32; 3]>,
    ) -> Result<(), String> {
        let current = self.patrol_checkpoint();
        if current.keys().ne(saved.keys()) || current.len() != self.npc_patrols.len() {
            return Err("The saved patrol actors differ from the opened scene.".into());
        }
        let mut updates = Vec::with_capacity(saved.len());
        for (&id, &[x, y, direction]) in saved {
            let [start_x, start_y, _] = current[&id];
            if [x, y] != [start_x, start_y]
                || ![1.0_f32.to_bits(), (-1.0_f32).to_bits()].contains(&direction)
            {
                return Err(format!(
                    "Invalid patrol origin or direction for scene entity {id}."
                ));
            }
            let Some(&entity) = self
                .session
                .map
                .scene_to_ecs
                .get(&SceneEntityId(id))
                .filter(|e| self.npc_patrols.contains_key(*e))
            else {
                return Err(format!("No patrol for scene entity {id}."));
            };
            updates.push((entity, f32::from_bits(direction)));
        }
        for (entity, direction) in updates {
            if let Some(patrol) = self.npc_patrols.get_mut(&entity) {
                patrol.direction = direction;
            }
        }
        Ok(())
    }

    pub(crate) fn patrol_checkpoint(&self) -> BTreeMap<u64, [u32; 3]> {
        self.npc_patrols
            .iter()
            .filter_map(|(e, p)| {
                self.session.map.ecs_to_scene.get(e).map(|id| {
                    (
                        id.0,
                        [
                            p.origin.x.to_bits(),
                            p.origin.y.to_bits(),
                            p.direction.to_bits(),
                        ],
                    )
                })
            })
            .collect()
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
enum PieClientPacket {
    Step {
        move_xy: [f32; 2],
        dt: f32,
    },
    Interact {
        target: u64,
    },
    UiAction {
        target: u64,
        verb: String,
        arg: String,
    },
}

#[derive(serde::Serialize, serde::Deserialize)]
enum PieServerPacket {
    PlayerState { xy: [f32; 2] },
    Dialogue { speaker: String, text: String },
}

/// Searchable Command Palette action identifier (`Ctrl+P`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CommandAction {
    OpenStartScreen,
    LoadSampleScene,
    NewBlankScene,
    OpenSceneModal,
    ImportLdtkModal,
    SaveScene,
    SaveAll,
    SaveSceneAsModal,
    Undo,
    Redo,
    SelectTool(StudioTool),
    SelectLayerGround,
    SelectLayerDecor,
    SelectLayerCollision,
    TogglePlayStop,
    ToggleUiMode,
    ToggleFocusView,
    ToggleProjection,
    ToggleTheme,
    ToggleGrid,
    ToggleCollisionOverlay,
    ToggleBounds,
    ToggleCameraFrame,
    ToggleSnapToGrid,
    ToggleView3d,
    ToggleGizmoSpace,
    ToggleRenderer3dResolution,
    ResetRenderer3d,
    ResetCameraView,
    ShowControlsHelp,
    FindProjectFile,
    ToggleProjectFiles,
    DeleteSelectedEntity,
    /// Share the open map with agents on this computer, or stop sharing it (ADR-0014).
    ToggleSharingWithAgents,
}

impl CommandAction {
    /// Whether this acts on tiles, layers or a view that only a 2D map has.
    pub fn needs_2d_map(self) -> bool {
        matches!(
            self,
            Self::SelectTool(StudioTool::Brush | StudioTool::Eraser | StudioTool::Fill)
                | Self::SelectLayerGround
                | Self::SelectLayerDecor
                | Self::SelectLayerCollision
                | Self::ToggleProjection
                | Self::ToggleCollisionOverlay
                | Self::ToggleBounds
                | Self::ToggleCameraFrame
                | Self::ToggleView3d
        )
    }
}

/// Metadata row displayed in the `Ctrl+P` Command Palette.
#[derive(Debug, Clone, Copy)]
pub struct CommandPaletteEntry {
    /// Action triggered on Enter/Click.
    pub action: CommandAction,
    /// Display title.
    pub label: &'static str,
    /// Grouping badge.
    pub category: &'static str,
    /// Visible keyboard shortcut hint.
    pub shortcut: &'static str,
}

/// Full list of discoverable studio commands in `Ctrl+P`.
pub static STUDIO_COMMANDS: &[CommandPaletteEntry] = &[
    CommandPaletteEntry {
        action: CommandAction::TogglePlayStop,
        label: "Play / Stop Scene in Viewport",
        category: "Preview",
        shortcut: "F5 / Esc",
    },
    CommandPaletteEntry {
        action: CommandAction::FindProjectFile,
        label: "Find Project File...",
        category: "File",
        shortcut: "Ctrl+Shift+F",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleProjectFiles,
        label: "Show / Focus Project Files Tree",
        category: "View",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleSharingWithAgents,
        label: "Share Map with Agents / Stop Sharing",
        category: "File",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::SaveScene,
        label: "Save Active Document",
        category: "File",
        shortcut: "Ctrl+S",
    },
    CommandPaletteEntry {
        action: CommandAction::SaveAll,
        label: "Save All",
        category: "File",
        shortcut: "Ctrl+Alt+S",
    },
    CommandPaletteEntry {
        action: CommandAction::SaveSceneAsModal,
        label: "Save Scene As...",
        category: "File",
        shortcut: "Ctrl+Shift+S",
    },
    CommandPaletteEntry {
        action: CommandAction::OpenSceneModal,
        label: "Open Scene File...",
        category: "File",
        shortcut: "Ctrl+O",
    },
    CommandPaletteEntry {
        action: CommandAction::ImportLdtkModal,
        label: "Import LDtk Level (*.ldtk)...",
        category: "File",
        shortcut: "Ctrl+Shift+I",
    },
    CommandPaletteEntry {
        action: CommandAction::LoadSampleScene,
        label: "Open Meadowbrook Sample Scene",
        category: "File",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::NewBlankScene,
        label: "New Scene from Template...",
        category: "File",
        shortcut: "Ctrl+N",
    },
    CommandPaletteEntry {
        action: CommandAction::OpenStartScreen,
        label: "Show Welcome / Start Screen",
        category: "Help",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ShowControlsHelp,
        label: "Controls & Shortcuts Guide",
        category: "Help",
        shortcut: "F1",
    },
    CommandPaletteEntry {
        action: CommandAction::Undo,
        label: "Undo Last Edit",
        category: "Edit",
        shortcut: "Ctrl+Z",
    },
    CommandPaletteEntry {
        action: CommandAction::Redo,
        label: "Redo Edit",
        category: "Edit",
        shortcut: "Ctrl+Y",
    },
    CommandPaletteEntry {
        action: CommandAction::DeleteSelectedEntity,
        label: "Delete Selected Entity",
        category: "Edit",
        shortcut: "Delete",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectTool(StudioTool::Select),
        label: "Tool: Select Entity",
        category: "Tools",
        shortcut: "V",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectTool(StudioTool::Move),
        label: "Tool: Move / Translate Entity",
        category: "Tools",
        shortcut: "W",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectTool(StudioTool::Rotate),
        label: "Tool: Rotate Entity (3D Gizmo)",
        category: "Tools",
        shortcut: "R",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectTool(StudioTool::Scale),
        label: "Tool: Scale Entity (3D Gizmo)",
        category: "Tools",
        shortcut: "T",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectTool(StudioTool::Brush),
        label: "Tool: Tile Brush",
        category: "Tools",
        shortcut: "B",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectTool(StudioTool::Eraser),
        label: "Tool: Tile Eraser",
        category: "Tools",
        shortcut: "E",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectTool(StudioTool::Fill),
        label: "Tool: Tile Flood Fill",
        category: "Tools",
        shortcut: "G",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectLayerGround,
        label: "Active Layer: Ground",
        category: "Layers",
        shortcut: "Alt+1",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectLayerDecor,
        label: "Active Layer: Decor",
        category: "Layers",
        shortcut: "Alt+2",
    },
    CommandPaletteEntry {
        action: CommandAction::SelectLayerCollision,
        label: "Active Layer: Collision",
        category: "Layers",
        shortcut: "Alt+3",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleUiMode,
        label: "Switch Simple / Advanced Layout Mode",
        category: "View",
        shortcut: "F4",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleFocusView,
        label: "Focus Map View (Hide Side Docks)",
        category: "View",
        shortcut: "F11",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleProjection,
        label: "Switch Projection: Top down ↔ Diamond isometric",
        category: "View",
        shortcut: "I",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleView3d,
        label: "Toggle 3D Perspective Gizmo Viewport",
        category: "View",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleGizmoSpace,
        label: "Switch 3D Gizmo Frame: Local ↔ World",
        category: "Tools",
        shortcut: "X",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleRenderer3dResolution,
        label: "3D Renderer: Switch Pixel Art ↔ Native Resolution",
        category: "View",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ResetRenderer3d,
        label: "3D Renderer: Reset Controls to Defaults",
        category: "View",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleTheme,
        label: "Switch Patina Dark / Light Theme",
        category: "View",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleGrid,
        label: "Toggle Tile Grid Overlay",
        category: "View",
        shortcut: "H",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleCollisionOverlay,
        label: "Toggle Collision Layer Overlay",
        category: "View",
        shortcut: "C",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleBounds,
        label: "Toggle Entity Bounds",
        category: "View",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleCameraFrame,
        label: "Toggle 320×180 Camera Frame",
        category: "View",
        shortcut: "",
    },
    CommandPaletteEntry {
        action: CommandAction::ToggleSnapToGrid,
        label: "Toggle Grid Snap on Place/Move",
        category: "Tools",
        shortcut: "Alt+S",
    },
    CommandPaletteEntry {
        action: CommandAction::ResetCameraView,
        label: "Reset Viewport Camera to Origin",
        category: "View",
        shortcut: "Home",
    },
];

/// A fresh history for a map Studio holds. Its entries are Studio's, and its revisions continue
/// above any this process has issued, so an `expected_revision` read before the map was
/// replaced, reopened or discarded never matches again (ADR-0014 (d)). `saved`: the map as
/// held is what its file holds.
pub(crate) fn studio_history(saved: bool) -> UndoStack {
    let mut history = if saved {
        UndoStack::new()
    } else {
        UndoStack::default()
    }
    .continuing();
    history.set_actor(engine_scene::actor::STUDIO);
    history
}

/// Editor-owned state of one open map while a different map occupies the viewport.
pub(crate) struct MapTabState {
    pub(crate) doc: SceneDocument,
    #[cfg(not(target_family = "wasm"))]
    pub(crate) scene_path: PathBuf,
    pub(crate) undo: UndoStack,
    pub(crate) play_pair: engine_scene::net::pair::PlayPair,
    #[cfg(not(target_family = "wasm"))]
    animator_drafts: crate::animator_drafts::AnimatorDrafts,
    view: MapView,
    selected_entity: Option<SceneEntityId>,
    secondary_selection: BTreeSet<SceneEntityId>,
    cursor_tile: IVec2,
    active_layer: String,
    pending_fit_to_map: bool,
    pub(crate) autosave_timer_secs: f32,
    #[cfg(not(target_family = "wasm"))]
    pub(crate) autosave_owned: Option<String>,
    #[cfg(not(target_family = "wasm"))]
    pub(crate) accepted_recovery: Option<(u64, u64, String)>,
    problems: Vec<ValidationProblem>,
    script_owner: Option<SceneEntityId>,
}

impl MapTabState {
    /// This parked map's locked tile layers, which still refuse an agent's tile edits.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn locked_layers(&self) -> engine_scene::viewport::LayerSet {
        self.view.layers.locked
    }

    pub(crate) fn dirty(&self) -> bool {
        #[cfg(not(target_family = "wasm"))]
        if self.animator_drafts.is_dirty() {
            return true;
        }
        self.undo.is_dirty()
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn new(doc: SceneDocument, scene_path: PathBuf) -> Self {
        let mut view = MapView::default();
        view.reset(doc.game_projection().unwrap_or_default(), &doc);
        Self {
            scene_path,
            selected_entity: doc.entities.keys().next().copied(),
            secondary_selection: Default::default(),
            active_layer: doc
                .tile_layers
                .first()
                .map_or_else(|| "Ground".to_owned(), |l| l.name.clone()),
            doc,
            undo: studio_history(true),
            play_pair: Default::default(),
            animator_drafts: Default::default(),
            view,
            cursor_tile: IVec2::ZERO,
            pending_fit_to_map: true,
            autosave_timer_secs: 0.0,
            autosave_owned: None,
            accepted_recovery: None,
            problems: Vec::new(),
            script_owner: None,
        }
    }

    pub(crate) fn swap_with_active(&mut self, active: &mut StudioState) {
        use std::mem::swap;
        swap(&mut self.doc, &mut active.doc);
        #[cfg(not(target_family = "wasm"))]
        swap(&mut self.scene_path, &mut active.scene_path);
        swap(&mut self.undo, &mut active.undo);
        swap(&mut self.play_pair, &mut active.play_pair);
        #[cfg(not(target_family = "wasm"))]
        swap(&mut self.animator_drafts, &mut active.animator_drafts);
        swap(&mut self.view, &mut active.view);
        swap(&mut self.selected_entity, &mut active.selected_entity);
        swap(
            &mut self.secondary_selection,
            &mut active.secondary_selection,
        );
        active.stamp_corner = None;
        swap(&mut self.cursor_tile, &mut active.cursor_tile);
        swap(&mut self.active_layer, &mut active.active_layer);
        swap(&mut self.pending_fit_to_map, &mut active.pending_fit_to_map);
        swap(
            &mut self.autosave_timer_secs,
            &mut active.autosave_timer_secs,
        );
        #[cfg(not(target_family = "wasm"))]
        swap(&mut self.autosave_owned, &mut active.autosave_owned);
        #[cfg(not(target_family = "wasm"))]
        swap(&mut self.accepted_recovery, &mut active.accepted_recovery);
        swap(&mut self.problems, &mut active.problems);
        swap(&mut self.script_owner, &mut active.scripts.owner_entity);
    }
}

/// What was on disk at a map's recovery copy when Studio judged it: the path, the entry's own
/// type (a link is not followed), length, time and, on Unix, the file itself. Studio's own
/// autosave replaces the copy with a new file, so each one is judged afresh.
#[cfg(not(target_family = "wasm"))]
#[derive(Debug, PartialEq)]
struct RecoveryStamp {
    copy: PathBuf,
    /// The open map's space, which the copy must share.
    space: Space,
    kind: std::fs::FileType,
    len: u64,
    modified: Option<std::time::SystemTime>,
    file: Option<(u64, u64)>,
}

#[cfg(not(target_family = "wasm"))]
impl RecoveryStamp {
    fn of(copy: PathBuf, space: Space, meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        let file = {
            use std::os::unix::fs::MetadataExt;
            Some((meta.dev(), meta.ino()))
        };
        #[cfg(not(unix))]
        let file = None;
        Self {
            copy,
            space,
            kind: meta.file_type(),
            len: meta.len(),
            modified: meta.modified().ok(),
            file,
        }
    }
}

/// An Undo History panel step that needs other entries to go with it, shown for confirmation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HistoryPrompt {
    /// Undo (true) or redo (false).
    pub undo: bool,
    pub entry: u64,
    /// The entries that would go with it.
    pub with: Vec<engine_scene::EntryRef>,
}

/// Complete authoring, validation, and preview state for **Patina Studio**.
pub struct StudioState {
    /// Active authoring `SceneDocument` (`*.scene.json`).
    pub doc: SceneDocument,
    /// Stable string-slugged `ComponentRegistry`.
    pub registry: ComponentRegistry,
    /// Loaded `PrefabDocument` templates.
    pub prefabs: PrefabRegistry,
    /// Reversible command stack (`Ctrl+Z` / `Ctrl+Y`).
    pub undo: UndoStack,
    /// In-memory two-player preview, scoped to this map and independent of scene edits.
    pub play_pair: engine_scene::net::pair::PlayPair,
    /// Registered custom `SceneValidator`s (`StudioSceneValidator` + plugin validators).
    validators: Vec<Box<dyn SceneValidator>>,
    /// Cached `ValidationProblem` diagnostics for the Problems badge & panel.
    pub problems: Vec<ValidationProblem>,
    /// Currently selected `SceneEntityId` in the Viewport / Hierarchy / Inspector.
    pub selected_entity: Option<SceneEntityId>,
    pub(crate) secondary_selection: BTreeSet<SceneEntityId>,
    pub tile_stamp: Option<crate::TileStamp>,
    pub stamp_enabled: bool,
    pub stamp_corner: Option<IVec2>,
    /// Active viewport pointer tool.
    pub active_tool: StudioTool,
    /// Coordinate frame (`Local` or `World`) for 3D viewport gizmos.
    pub gizmo_space: engine_scene::viewport::studio::GizmoSpace,
    /// Active tile layer name (`"Ground"`, `"Decor"`, `"Collision"`).
    pub active_layer: String,
    /// Brush square cell footprint (`1`, `2`, or `3` for `1×1`, `2×2`, `3×3`).
    pub brush_footprint: u8,
    /// Selected tile ID (`1..=8`) in the Tile Palette.
    pub selected_tile_id: i32,
    /// Selected prefab ID (`"npc.villager"`, etc.) in the Asset/Prefab Browser.
    pub selected_prefab_id: String,
    /// Category the Place browser lists (`"All"`, `"Characters"`, etc.).
    pub place_category_filter: String,
    /// Whether Place offers the starter prefabs: in projects that include the sample assets, and
    /// once the person picks a sample or template map. They resolve in every project either way.
    pub place_offers_starter: bool,
    /// The Undo History panel lists only Studio's own map entries.
    pub history_only_studio: bool,
    /// Snap entity placement and dragging to `doc.tile_size`.
    pub snap_to_grid: bool,
    /// Simple (3-tab) or Advanced (docked panels) UI layout.
    pub ui_mode: UiMode,
    /// Active tab in `UiMode::Simple`.
    pub simple_tab: SimpleTab,
    /// Active tab in the bottom dock (`UiMode::Advanced`).
    pub bottom_tab: BottomTab,
    /// Active Studio colour theme.
    pub theme: StudioTheme,
    /// 2D viewport camera state.
    view: MapView,
    /// Fit map bounds into the viewport automatically once the first desktop frame measures panel size.
    pub pending_fit_to_map: bool,
    /// Request restoring keyboard focus to the pre-Play widget on the frame after `Stop`.
    pub restore_focus_after_stop: bool,
    /// Target file path on desktop (`scenes/meadowbrook_sample.scene.json`).
    #[cfg(not(target_family = "wasm"))]
    pub scene_path: PathBuf,
    /// Accumulated dirty seconds toward the 60s crash-recovery autosave.
    pub autosave_timer_secs: f32,
    /// SHA-256 digest of the `.autosave.json` sidecar written by this live session, if any.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) autosave_owned: Option<String>,
    /// `(save_count, entry_id, sha256)` of an explicit crash-recovery copy accepted in Studio.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) accepted_recovery: Option<(u64, u64, String)>,
    /// When the autosave clocks last advanced on the wall clock ([`Self::tick_autosave_at`]).
    /// `None` before the first tick and while Play runs.
    #[cfg(not(target_family = "wasm"))]
    autosave_clock: Option<web_time::Instant>,
    /// Seconds since unsaved script, prefab and loop drafts were last written to their
    /// recovery files.
    #[cfg(not(target_family = "wasm"))]
    pub draft_autosave_timer_secs: f32,
    /// Seconds accumulated while dirty in an unrooted session toward the one-shot autosave skip notice.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) unrooted_autosave_timer_secs: f32,
    /// Whether this unrooted session has already logged that crash-recovery autosave awaits a project folder.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) logged_unrooted_autosave_skip: bool,
    /// The open map's recovery copy as last judged ([`StudioState::autosave_recovery`]), with
    /// what was on disk when it was judged.
    #[cfg(not(target_family = "wasm"))]
    recovery_offer: std::cell::RefCell<Option<(RecoveryStamp, Result<(), String>)>>,
    /// The open project's upgrade offer, judged when it opened ([`crate::project_upgrade`]).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) upgrade_offer: Option<engine_upgrade::fs::Inspection>,
    /// A folder refused at open. It is available to recovery only, never to the Files panel.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) upgrade_recovery_root: Option<PathBuf>,
    /// Project and applied upgrades from the last successful grouped load.
    #[cfg(not(target_family = "wasm"))]
    loaded_generation: Option<(PathBuf, String)>,
    /// Whether the Project upgrade window should open on its own for a fresh offer.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) upgrade_prompt: bool,
    /// Optional modal dialog (closing via `cancel_modal` preserves `doc` & `undo`).
    pub modal: Option<StudioModal>,
    /// Whether the `Ctrl+P` searchable Command Palette is open.
    pub command_palette_open: bool,
    /// One-shot focus flag set ONLY on the frame Command Palette opens (`#195`).
    pub command_palette_just_opened: bool,
    /// Highlighted row index inside `Ctrl+P` Command Palette (`ArrowUp` / `ArrowDown`).
    pub command_palette_selected: usize,
    /// Search filter inside `Ctrl+P`.
    pub command_palette_query: String,
    /// Windowed host preference, independent of the map. Headless Play leaves it unknown.
    pub(crate) play_reduced_motion: Option<bool>,
    /// Active Play-In-Editor session (`Some` while playing, `None` while editing).
    pub pie: Option<LivePieRuntime>,
    /// Where pins and Play journals are kept, in place of the user's debugger data folder
    /// ([`Self::pin_data_root`]). Tests and hosts set it; `None` is the user's own.
    #[cfg(not(target_family = "wasm"))]
    pub pin_store_root: Option<PathBuf>,
    /// Pin changes made in this Studio, from either door: agents' hosted `debug_pins` calls
    /// record here too ([`engine_mcp::embed::LentMap::pins`]). Its revision is
    /// [`Self::pins_revision`]. In memory only.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) pin_history: engine_debug::debug_pins::history::PinHistory,
    /// The pin history revision Studio's console has logged up to
    /// ([`Self::log_pin_changes`]).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) pins_logged: u64,
    /// Monotonic counter generating unique drag/stroke coalescing IDs (`merge_with`).
    next_interaction_group: u64,
    /// Rolling Console entries.
    pub console: Vec<ConsoleEntry>,
    /// Latest validation/command error surfaced visibly in the Inspector & status bar.
    pub last_error_banner: Option<String>,
    /// The first-five-minutes checklist (E1), read through [`Self::first_steps`].
    pub(crate) first_steps: FirstSteps,
    /// Keyboard-navigable map cell cursor (`Arrow` keys + `Enter` to paint/place).
    pub cursor_tile: IVec2,
    /// Full-viewport Focus View toggle (`F11`) hiding side/bottom docks temporarily.
    pub focus_map_view: bool,
    pub(crate) workspace: workspace::Workspace,
    /// Standalone `640x360` `1x` Reconnect Digest banner preview (`--digest-banner`).
    pub digest_banner_preview: bool,
    /// Patina Script (`.pscript`) dual-view workspace, compiler, and offline `F1` manual (`T-21`).
    pub scripts: ScriptWorkspaceState,
    /// Project `Files` explorer, filter, and persistent Document Tabs (`T-35`).
    pub files: ProjectExplorerState,
    pub(crate) parked_maps: BTreeMap<String, MapTabState>,
    /// The project folder and the lock that says this window has unsaved work there
    /// (`engine_scene::project::UNSAVED_LOCK`), held while it has any, so an upgrade elsewhere
    /// refuses rather than rewrite files under it.
    #[cfg(not(target_family = "wasm"))]
    unsaved_lock: Option<(PathBuf, engine_scene::project::LockGuard)>,
    /// The map files Studio read or wrote, with what it last read or wrote there, so a save never
    /// silently replaces a map another host saved since (`engine_scene::document::KnownMapFiles`).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) known_maps: engine_scene::document::KnownMapFiles,
    /// The shared live session Studio hosts for one of its maps, while it shares
    /// ([`crate::live_session`]).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) sharing: Option<crate::live_session::Sharing>,
    /// Only a real present may publish a display to a shared map.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) presented: Option<Box<crate::live_session::interface::Presented>>,
    /// Wakes Studio's window when agent requests arrive; set by the window that runs Studio.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) session_wake: Option<std::sync::Arc<dyn Fn() + Send + Sync>>,
    /// The session folder the last share named, used again when the person shares from the
    /// Command Palette or the History panel; `None` is the user's own.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) session_dir: Option<std::path::PathBuf>,
    /// The GPU Studio's window draws with, once chosen; agents read it in
    /// `session_info.host_gpu` while Studio shares.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) host_gpu: Option<engine_mcp::embed::HostGpu>,
    /// Session audit entries carried from project creation or a previous share of this project root.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) carried_session_audit:
        Option<(std::path::PathBuf, std::collections::VecDeque<Value>)>,
    /// Shared loop-point drafts keyed by track path.
    #[cfg(not(target_family = "wasm"))]
    pub loop_drafts: engine_sprite::project::sound_loop::LoopDrafts,
    /// An undo or redo from the Undo History panel waiting for the user to confirm that the
    /// entries it needs go too (ADR-0014 (g): a cascade is never silent).
    pub history_prompt: Option<HistoryPrompt>,
    /// Open prefab tabs' drafts, shared with agents while Studio hosts the map.
    pub prefab_drafts: engine_scene::drafts::PrefabDrafts,
    /// Cached import checks for the scene's imported sprites and tilemaps (Problems list).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) import_checks: engine_sprite::project_checks::ImportChecks,
    /// Recent projects & scenes shown on the Start Screen (`studio-workspace.md` §1).
    pub recent_projects: Vec<RecentProjectEntry>,
    /// Search filter on the Start Screen (`"Search templates and tutorials"`).
    pub start_search_query: String,
    /// Category filter on the Start Screen (`"All"`, `"Maps"`, `"Tutorials"`).
    pub start_category_filter: String,
    /// Optional inline `Locate…` path editor `(recent_idx, candidate_path)` for moved projects.
    pub locating_recent_index: Option<(usize, String)>,
    /// One-shot flag requesting initial keyboard focus on `Open sample` when Start Screen opens.
    pub start_screen_just_opened: bool,
    /// Request restoring keyboard focus to the pre-modal control after closing `ControlsHelp` / `StartScreen`.
    pub restore_focus_after_modal: bool,
    /// True when Studio entered cold Welcome (`StartScreen` with no workspace and no unrooted CLI showcase),
    /// so closing auxiliary modals (`ControlsHelp`, project picker) returns to `StartScreen`.
    pub(crate) cold_welcome_active: bool,
    /// True when Studio was launched directly into an unrooted showcase/CLI document (`--demo-e1`, `--trial-template`, etc.).
    pub(crate) entered_unrooted_workspace: bool,
    /// Queued request to open `new_project::Panel` in current-session save mode on the next UI frame.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) pending_unrooted_save: Option<UnrootedSaveFollowUp>,
    /// Queued request to open `new_project::Panel` in Open or Create mode after saving/discarding an unrooted session.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) pending_project_picker: Option<QueuedProjectPicker>,
    /// Set to `true` when window close is confirmed (clean or after Save/Discard).
    pub should_exit_app: bool,
    /// Material files open in the Material Editor, with their unapplied text and unsaved
    /// revisions. Read them with [`Self::unsaved_drafts`]. Native only, like the editor.
    #[cfg(not(target_family = "wasm"))]
    pub material_drafts: engine_scene::drafts::MaterialDrafts,
    /// Sprite sources open in the sprite author, with their unapplied import settings and
    /// unsaved revisions. Read them with [`Self::unsaved_drafts`]. Native only.
    #[cfg(not(target_family = "wasm"))]
    pub sprite_drafts: engine_sprite::project::SpriteDrafts,
    /// The Inspector animator's unapplied state-machine edits, per entity. Read them with
    /// [`Self::unsaved_drafts`]. Native only.
    #[cfg(not(target_family = "wasm"))]
    pub animator_drafts: crate::animator_drafts::AnimatorDrafts,
    /// Latest live GPU runtime status from the embedded M7 3D preview renderer (`#5507`).
    #[cfg(not(target_family = "wasm"))]
    pub(crate) renderer_3d_runtime_status: Option<engine_scene::viewport::Renderer3dRuntimeStatus>,
}

impl Default for StudioState {
    fn default() -> Self {
        Self::new_with_sample()
    }
}

/// What the Inspector's behavior card shows of an entity's script ([`StudioState::behavior_card`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BehaviorCard {
    /// The behavior's asset as the scene names it: shown, and opened by Edit script.
    pub asset: String,
    /// Errors in Studio's copy of that script (the badge); 0 when Studio holds none.
    pub errors: usize,
    /// The `param`s its compiled copy exposes: stable id, authored name and default.
    pub params: Vec<(String, String, ScriptValue)>,
}

/// Where Files' "Make an editable copy in Scripts" puts the project's editable copy of the
/// installed dialogue kit ([`StudioState::make_editable_library_copy`]).
pub const EDITABLE_LIBRARY_COPY: &str = "behaviors/dialogue_kit_local.pscript";

impl StudioState {
    // A replacement map starts with a fresh view as well as a fresh document.
    fn reset_map_history(&mut self, saved: bool) {
        self.reset_document_history(saved);
        self.view
            .reset(self.doc.game_projection().unwrap_or_default(), &self.doc);
        self.reconcile_tool_for_active_view();
    }

    fn reset_document_history(&mut self, saved: bool) {
        // Count what the outgoing history recorded (a save just made from a prompt, say)
        // before it is gone.
        self.first_steps();
        self.undo = studio_history(saved);
        #[cfg(not(target_family = "wasm"))]
        {
            self.animator_drafts = Default::default();
            self.autosave_owned = None;
            self.accepted_recovery = None;
        }
    }

    pub(crate) fn active_map_dirty(&self) -> bool {
        #[cfg(not(target_family = "wasm"))]
        if self.animator_drafts.is_dirty() {
            return true;
        }
        self.undo.is_dirty()
    }

    /// Creates a new `StudioState` initialized with engine defaults, the Studio sample pack,
    /// and the `"Meadowbrook Sample"` starter scene.
    pub fn new_with_sample() -> Self {
        let mut registry = ComponentRegistry::with_engine_defaults();
        let mut prefabs = PrefabRegistry::new();
        // As the MCP host builds its own, so a map validates the same in both.
        engine_script::register_authoring(&mut registry, &mut prefabs);

        let doc = build_meadowbrook_sample_scene(&registry, &prefabs);
        let first_npc = doc
            .entities
            .iter()
            .find(|(_, r)| r.prefab.as_deref() == Some("npc.ranger"))
            .map(|(&id, _)| id)
            .or_else(|| doc.entities.keys().next().copied());

        let mut scripts = ScriptWorkspaceState::new_with_sample();
        scripts.owner_entity = first_npc;

        let view = MapView::of(&doc);

        let mut studio = Self {
            doc,
            registry,
            prefabs,
            undo: studio_history(true),
            play_pair: Default::default(),
            validators: vec![Box::new(StudioSceneValidator)],
            problems: Vec::new(),
            selected_entity: first_npc,
            secondary_selection: Default::default(),
            tile_stamp: None,
            stamp_enabled: false,
            stamp_corner: None,
            active_tool: StudioTool::Brush,
            gizmo_space: engine_scene::viewport::studio::GizmoSpace::Local,
            active_layer: "Ground".to_owned(),
            brush_footprint: 1,
            selected_tile_id: 3, // Dirt Path ready to paint out of the box
            selected_prefab_id: FRESH_PLACE_PREFAB.to_owned(),
            place_category_filter: FRESH_PLACE_CATEGORY.to_owned(),
            place_offers_starter: true,
            history_only_studio: false,
            snap_to_grid: true,
            ui_mode: UiMode::Simple, // Simple Mode by default; Advanced Dock opt-in (`#190`/`#195`)
            simple_tab: SimpleTab::Tiles,
            bottom_tab: BottomTab::TilePalette,
            theme: StudioTheme::PatinaDark,
            view,
            pending_fit_to_map: true,
            restore_focus_after_stop: false,
            #[cfg(not(target_family = "wasm"))]
            scene_path: PathBuf::from("scenes/meadowbrook_sample.scene.json"),
            autosave_timer_secs: 0.0,
            #[cfg(not(target_family = "wasm"))]
            autosave_owned: None,
            #[cfg(not(target_family = "wasm"))]
            accepted_recovery: None,
            #[cfg(not(target_family = "wasm"))]
            autosave_clock: None,
            #[cfg(not(target_family = "wasm"))]
            draft_autosave_timer_secs: 0.0,
            #[cfg(not(target_family = "wasm"))]
            unrooted_autosave_timer_secs: 0.0,
            #[cfg(not(target_family = "wasm"))]
            logged_unrooted_autosave_skip: false,
            #[cfg(not(target_family = "wasm"))]
            recovery_offer: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            upgrade_offer: None,
            #[cfg(not(target_family = "wasm"))]
            upgrade_recovery_root: None,
            #[cfg(not(target_family = "wasm"))]
            loaded_generation: None,
            #[cfg(not(target_family = "wasm"))]
            upgrade_prompt: false,
            modal: None,
            command_palette_open: false,
            command_palette_just_opened: false,
            command_palette_selected: 0,
            command_palette_query: String::new(),
            play_reduced_motion: None,
            pie: None,
            #[cfg(not(target_family = "wasm"))]
            pin_store_root: None,
            #[cfg(not(target_family = "wasm"))]
            pin_history: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            pins_logged: 0,
            next_interaction_group: 1,
            console: Vec::new(),
            last_error_banner: None,
            first_steps: FirstSteps::default(),
            cursor_tile: IVec2::ZERO,
            focus_map_view: false,
            workspace: Default::default(),
            digest_banner_preview: false,
            scripts,
            files: ProjectExplorerState::new_with_sample(),
            parked_maps: BTreeMap::new(),
            #[cfg(not(target_family = "wasm"))]
            unsaved_lock: None,
            #[cfg(not(target_family = "wasm"))]
            known_maps: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            sharing: None,
            #[cfg(not(target_family = "wasm"))]
            presented: None,
            #[cfg(not(target_family = "wasm"))]
            session_wake: None,
            #[cfg(not(target_family = "wasm"))]
            session_dir: None,
            #[cfg(not(target_family = "wasm"))]
            host_gpu: None,
            #[cfg(not(target_family = "wasm"))]
            carried_session_audit: None,
            prefab_drafts: engine_scene::drafts::PrefabDrafts::new(),
            history_prompt: None,
            #[cfg(not(target_family = "wasm"))]
            import_checks: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            loop_drafts: Default::default(),
            recent_projects: vec![
                RecentProjectEntry {
                    name: "Meadowbrook".to_owned(),
                    path: "scenes/meadowbrook_sample.scene.json".to_owned(),
                    opened_label: "Sample · playable".to_owned(),
                    is_missing: false,
                },
                RecentProjectEntry {
                    name: "Old Crossing".to_owned(),
                    path: "scenes/moved_crossing.scene.json".to_owned(),
                    opened_label: "This file was moved or deleted".to_owned(),
                    is_missing: true,
                },
            ],
            start_search_query: String::new(),
            start_category_filter: "All".to_owned(),
            locating_recent_index: None,
            start_screen_just_opened: false,
            restore_focus_after_modal: false,
            cold_welcome_active: false,
            entered_unrooted_workspace: false,
            #[cfg(not(target_family = "wasm"))]
            pending_unrooted_save: None,
            #[cfg(not(target_family = "wasm"))]
            pending_project_picker: None,
            should_exit_app: false,
            #[cfg(not(target_family = "wasm"))]
            material_drafts: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            sprite_drafts: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            animator_drafts: Default::default(),
            #[cfg(not(target_family = "wasm"))]
            renderer_3d_runtime_status: None,
        };
        studio.refresh_validation();
        studio.log(
            LogLevel::Info,
            "Welcome to Patina Studio! Press F1 for Controls, Ctrl+P for Command Palette, or F5 to Play.",
        );
        studio
    }

    /// Registers a game-specific `EditorPlugin` (`S8`).
    pub fn register_plugin(&mut self, plugin: &dyn EditorPlugin) {
        plugin.build(self);
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("Registered editor plugin `{}`.", plugin.name()),
        );
    }

    /// Registers an additional `SceneValidator` (`S9`).
    pub fn add_validator(&mut self, validator: Box<dyn SceneValidator>) {
        self.validators.push(validator);
        self.refresh_validation();
    }

    /// Allocates a fresh interaction group ID for coalescing brush strokes or slider/move drags.
    pub fn allocate_interaction_group(&mut self) -> u64 {
        let id = self.next_interaction_group;
        self.next_interaction_group += 1;
        id
    }

    /// A gesture of the person's (a drag, a stroke, typing in a field): its edits merge into one
    /// entry, and the open map's history watches it, so its edit reaching what an agent changed
    /// after it began is refused (ADR-0014 (d)). End it with `self.undo.end_gesture`.
    pub fn start_gesture(&mut self) -> u64 {
        let id = self.allocate_interaction_group();
        self.undo.watch_gesture(id);
        id
    }

    /// Appends a message to the Studio Console.
    pub fn log(&mut self, level: LogLevel, msg: impl Into<String>) {
        let text = msg.into();
        if self.console.len() >= 250 {
            self.console.remove(0);
        }
        self.console.push(ConsoleEntry { level, text });
    }

    /// Whether an authoring project folder or an explicit disk scene is open. Cold startup
    /// (`new_with_sample`) has neither until the person chooses or creates a project folder.
    pub fn has_open_workspace(&self) -> bool {
        #[cfg(not(target_family = "wasm"))]
        {
            self.files.project_root.is_some()
                || self.loaded_generation.is_some()
                || self.scene_path.is_absolute()
        }
        #[cfg(target_family = "wasm")]
        {
            true
        }
    }

    /// Whether closing a cold modal or cancelling a cold project picker should reopen `StartScreen`.
    pub fn should_return_to_welcome(&self) -> bool {
        self.cold_welcome_active && !self.has_open_workspace()
    }

    #[cfg(not(target_family = "wasm"))]
    fn path_has_storage_root(project_root: Option<&Path>, path: &Path) -> bool {
        project_root.is_some() || path.is_absolute()
    }

    /// Resolves a user-entered `Open Scene` or `Save Scene As` path: absolute paths stay as
    /// written (preserving symlink/`..` tests), while relative paths resolve against
    /// `files.project_root` when open, or against the working folder (`current_dir`), made absolute.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn resolve_user_scene_path(&self, raw: &Path) -> Result<PathBuf, SceneSdkError> {
        let trimmed = Path::new(
            raw.to_str()
                .map_or_else(|| raw.as_os_str(), |s| s.trim().as_ref()),
        );
        if trimmed.as_os_str().is_empty() {
            return Ok(PathBuf::new());
        }
        if trimmed.is_absolute() {
            return Ok(trimmed.to_path_buf());
        }
        let base = match &self.files.project_root {
            Some(root) if root.is_absolute() => root.clone(),
            Some(root) => std::env::current_dir()
                .map_err(|e| SceneSdkError::Io(format!("Cannot resolve working folder: {e}")))?
                .join(root),
            None => std::env::current_dir()
                .map_err(|e| SceneSdkError::Io(format!("Cannot resolve working folder: {e}")))?,
        };
        Ok(lexical_clean_non_symlink_parents(&base.join(trimmed)))
    }

    /// Resolves a Recent Projects path: already-absolute paths stay as written (preserving
    /// symlink tests), while relative paths always resolve against `std::env::current_dir()`,
    /// never `self.files.project_root`.
    #[cfg(not(target_family = "wasm"))]
    fn resolve_cwd_path(raw: &Path) -> Result<PathBuf, SceneSdkError> {
        let trimmed = Path::new(
            raw.to_str()
                .map_or_else(|| raw.as_os_str(), |s| s.trim().as_ref()),
        );
        if trimmed.as_os_str().is_empty() {
            return Ok(PathBuf::new());
        }
        if trimmed.is_absolute() {
            return Ok(trimmed.to_path_buf());
        }
        let cwd = std::env::current_dir()
            .map_err(|e| SceneSdkError::Io(format!("Cannot resolve working folder: {e}")))?;
        Ok(lexical_clean_non_symlink_parents(&cwd.join(trimmed)))
    }

    #[cfg(not(target_family = "wasm"))]
    fn resolve_unrooted_input_path(&self, raw: String) -> Result<String, SceneSdkError> {
        if !self.has_open_workspace() && !raw.trim().is_empty() {
            Ok(self
                .resolve_user_scene_path(Path::new(&raw))?
                .display()
                .to_string())
        } else {
            Ok(raw)
        }
    }

    /// The companion starter scripts a built-in `Sample` map references, matching MCP's
    /// cold `project_create` (`sample`) and `project_file_edit` (`MapCreation::Sample`).
    pub fn sample_project_scripts(
        sample: engine_scene::starter::maps::Sample,
    ) -> Vec<(&'static str, &'static str)> {
        engine_script::drafts::sample_companion_scripts(sample)
    }

    /// Re-evaluates `BuiltInSceneValidator` + all registered `SceneValidator`s against `self.doc`,
    /// plus desktop external sprite/prop asset resolution checks so missing assets never fail silently.
    pub fn refresh_validation(&mut self) {
        self.follow_game_projection();
        let refs: Vec<&dyn SceneValidator> = self.validators.iter().map(AsRef::as_ref).collect();
        // A script Studio holds is judged as its Play judges it: by the copy's first error, and
        // its parameters against the artifact Play registers.
        let documents = &self.scripts.drafts.documents;
        let held = |rel: &str| documents.get(rel).map(|doc| &doc.compile);
        #[cfg(target_family = "wasm")]
        {
            let mut problems =
                engine_scene::validate_scene(&self.doc, &self.registry, &self.prefabs, &refs);
            // The browser has no project files: a script Studio does not hold is missing.
            let mut check = |used: &std::collections::BTreeSet<String>| {
                used.iter()
                    .map(|rel| {
                        (
                            rel.clone(),
                            held(rel).map_or(
                                engine_scene::preview::ScriptCheck::Missing,
                                engine_script::scene_play::held_check,
                            ),
                        )
                    })
                    .collect()
            };
            engine_scene::preview::script_problems(
                &self.doc,
                &self.registry,
                &self.prefabs,
                &mut check,
                &mut problems,
            );
            let behavior = |rel: &str| held(rel).and_then(|copy| copy.artifact.as_ref());
            engine_script::scene_play::param_validation(
                &self.doc,
                &self.registry,
                &self.prefabs,
                &behavior,
                &mut problems,
            );
            engine_script::camera::shake_validation(
                &self.doc,
                &self.registry,
                &self.prefabs,
                &behavior,
                &mut problems,
            );
            self.problems = problems;
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let root = self.validation_root();
            let folder = self.scene_folder();
            self.problems = engine_sprite::project_checks::scene_problems(
                engine_sprite::project_checks::ScenePlace {
                    root: root.as_deref(),
                    folder: folder.as_deref(),
                },
                &self.doc,
                &self.registry,
                &self.prefabs,
                &refs,
                &held,
                &mut self.import_checks,
            );
        }
    }

    /// Loads an unheld script from this project. Refuses opening `rel` when it cannot load the
    /// file (not UTF-8 text, unreadable, over the size cap, a link) or the file is a link out of
    /// the project: the banner and an error log line give the reason
    /// ([`engine_sprite::project_checks::open_script`], which MCP's `script_read` is, built on
    /// validation's [`engine_sprite::project_checks::project_script`]), and no draft is made up
    /// in its place, so Play never runs one and Save never writes one over the file. A copy
    /// Studio holds, and a script with no file (which opening creates), may be used
    /// only in the same project generation.
    /// The Files panel (open, "Open beside Map" and "Make an editable copy in Scripts"), the
    /// Inspector's Edit script and its starter templates, and switching to a Script tab all go
    /// through this. Retain the guard through the caller's template or tab change.
    #[cfg(not(target_family = "wasm"))]
    pub(super) fn load_unheld_script_quiet(
        &mut self,
        rel: &str,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, String> {
        let generation = self.project_generation_guard().map_err(|e| e.to_string())?;
        if self.scripts.drafts.documents.contains_key(rel) {
            return Ok(generation);
        }
        let root = self
            .files
            .project_root
            .clone()
            .unwrap_or_else(|| ScriptWorkspaceState::project_root_for_scene(&self.scene_path));
        // A file can arrive after the Files scan. Keep the checked text and
        // recovery copy together instead of probing and then reading again.
        match engine_sprite::project_checks::open_script(&root, rel) {
            Ok(script) => {
                self.scripts
                    .drafts
                    .hold_loaded(&script.path, &script.text, script.recovered);
                self.scripts.drafts.loaded_from(&root);
                self.refresh_validation();
            }
            Err(refusal) if refusal.code == engine_sprite::project_checks::SCRIPT_FILE_MISSING => {
                // Establish the recovery root for the new draft the caller creates.
                self.scripts.drafts.loaded_from(&root);
            }
            Err(refusal) => return Err(refusal.message),
        }
        Ok(generation)
    }

    #[cfg(not(target_family = "wasm"))]
    fn load_unheld_script(
        &mut self,
        rel: &str,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, String> {
        let _ = self.active_project_read().map_err(|e| e.to_string())?;
        self.load_unheld_script_quiet(rel).inspect_err(|msg| {
            self.last_error_banner = Some(msg.clone());
            self.log(LogLevel::Error, msg.clone());
        })
    }

    /// The project validation reads files from, and Play reads a script Studio does not hold.
    #[cfg(not(target_family = "wasm"))]
    fn validation_root(&self) -> Option<std::path::PathBuf> {
        self.files.project_root.clone().or_else(|| {
            self.scene_path
                .exists()
                .then(|| ScriptWorkspaceState::project_root_for_scene(&self.scene_path))
        })
    }

    /// The custom title bar, the desktop window and shared viewport describe
    /// the same project and scene, including unsaved edits on other tabs.
    pub(crate) fn title_caption(&self) -> (String, bool) {
        if matches!(self.modal, Some(StudioModal::StartScreen)) {
            return ("Projects".into(), false);
        }
        let project = self.files.project_name.trim();
        let scene = self.doc.name.trim();
        let name = if scene == project || project.is_empty() {
            scene.to_owned()
        } else {
            format!("{project}  /  {scene}")
        };
        (name, self.has_any_unsaved_changes())
    }

    /// Native title with the Studio brand and Play state.
    pub fn window_title(&self) -> String {
        let (caption, dirty) = self.title_caption();
        let marker = if dirty { " •" } else { "" };
        let mode = if self.pie.is_some() { " [PLAYING]" } else { "" };
        format!("Patina Studio — {caption}{marker}{mode}")
    }

    /// Opens a modal dialog (can be cancelled safely via `cancel_modal`).
    pub fn open_modal(&mut self, modal: StudioModal) {
        if matches!(modal, StudioModal::StartScreen) {
            if !self.has_open_workspace() && !self.entered_unrooted_workspace {
                self.cold_welcome_active = true;
            }
            self.start_screen_just_opened = true;
            self.locating_recent_index = None;
        }
        self.modal = Some(modal);
    }

    /// Clears `self.modal` when handing focus directly into `new_project::Panel`.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn dismiss_modal_for_picker(&mut self) {
        self.modal = None;
    }

    /// Cancels any open modal dialog without modifying `doc`, `undo`, `selected_entity`, or `scene_path`.
    pub fn cancel_modal(&mut self) {
        if let Some(prev) = self.modal.take() {
            if matches!(prev, StudioModal::ControlsHelp | StudioModal::StartScreen) {
                self.restore_focus_after_modal = true;
            }
            self.log(
                LogLevel::Info,
                "Dialog cancelled — authoring scene preserved.",
            );
            if self.should_return_to_welcome() {
                self.open_modal(StudioModal::StartScreen);
            }
        }
    }

    /// Records or promotes `path` in `recent_projects` (`studio-workspace.md` §1).
    pub fn record_recent_project(&mut self, name: impl Into<String>, path: impl Into<String>) {
        let name = name.into();
        let raw_path = path.into();
        #[cfg(not(target_family = "wasm"))]
        let path = Self::resolve_cwd_path(Path::new(&raw_path))
            .ok()
            .filter(|p| !p.as_os_str().is_empty())
            .map_or(raw_path, |p| p.display().to_string())
            .replace('\\', "/");
        #[cfg(target_family = "wasm")]
        let path = raw_path.replace('\\', "/");
        self.recent_projects
            .retain(|r| r.path.replace('\\', "/") != path);
        self.recent_projects.insert(
            0,
            RecentProjectEntry {
                name,
                path,
                opened_label: "Opened just now".to_owned(),
                is_missing: false,
            },
        );
        if self.recent_projects.len() > 8 {
            self.recent_projects.truncate(8);
        }
    }

    /// Removes `recent_projects[index]` (`Remove from recent` action).
    pub fn remove_recent_project(&mut self, index: usize) {
        if index < self.recent_projects.len() {
            self.recent_projects.remove(index);
            if self
                .locating_recent_index
                .as_ref()
                .is_some_and(|(i, _)| *i == index)
            {
                self.locating_recent_index = None;
            }
        }
    }

    /// Relocates a moved `RecentProjectEntry` to `new_path` and opens it if readable (`Locate…`).
    #[cfg(not(target_family = "wasm"))]
    pub fn locate_recent_project(
        &mut self,
        index: usize,
        new_path: impl Into<String>,
    ) -> Result<(), SceneSdkError> {
        let new_path_str = new_path.into().trim().to_owned();
        let resolved = Self::resolve_cwd_path(Path::new(&new_path_str))
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        if resolved.as_os_str().is_empty() || !resolved.exists() {
            let msg = format!("Cannot locate `{new_path_str}`: file or folder does not exist.");
            self.last_error_banner = Some(msg.clone());
            return Err(SceneSdkError::Io(msg));
        }
        let stored = if Path::new(&new_path_str).is_absolute() {
            new_path_str.replace('\\', "/")
        } else {
            resolved.display().to_string().replace('\\', "/")
        };
        if let Some(entry) = self.recent_projects.get_mut(index) {
            entry.path.clone_from(&stored);
            entry.opened_label = "Relocated".to_owned();
            entry.is_missing = false;
        }
        self.locating_recent_index = None;
        if resolved.is_dir() {
            if !self.has_open_workspace() && self.has_any_unsaved_changes() {
                self.modal = Some(StudioModal::UnsavedChangesPrompt {
                    pending: PendingDestructiveAction::OpenProject { path: Some(stored) },
                });
                Ok(())
            } else {
                self.open_project_directory(&resolved)
            }
        } else {
            self.request_open_scene(stored)
        }
    }

    /// Opens a Recent Projects entry, as its Open button does. A project folder (the entry's
    /// path as Studio recorded it) opens as the Start screen's "Open project" dialog opens it:
    /// the Start screen closes as that dialog's button closes it, and the banner ends as that
    /// path leaves it, except that a failure the dialog shows beside its box shows in the banner
    /// instead (a refusal's own words are already there). A scene file follows Open Scene.
    /// A missing path with no held map marks the first matching entry before any prompt.
    #[cfg(not(target_family = "wasm"))]
    pub fn open_recent_project(&mut self, path: String) -> Result<(), SceneSdkError> {
        let row = self.recent_projects.iter().position(|r| r.path == path);
        self.open_recent_project_entry(path, row)
    }

    /// Locate can leave two entries with the same path. Keep the clicked row from the Start screen.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn open_recent_project_entry(
        &mut self,
        path: String,
        row: Option<usize>,
    ) -> Result<(), SceneSdkError> {
        use std::io::ErrorKind;

        let resolved = Self::resolve_cwd_path(Path::new(&path))
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        let recorded = resolved.as_path();
        let scene_arg = if Path::new(path.trim()).is_absolute() {
            path.clone()
        } else {
            resolved.display().to_string().replace('\\', "/")
        };
        match recorded.metadata() {
            Err(e) if matches!(e.kind(), ErrorKind::NotFound | ErrorKind::NotADirectory) => {
                // Open Scene can activate a parked map or prompt to save a new import
                // before its first write. Use the same map identity it will use.
                let key = self.written_map_key(&self.in_project_spelling(recorded));
                if key == self.current_map_path() || self.parked_maps.contains_key(&key) {
                    return self.request_open_scene(scene_arg);
                }
                if let Some(entry) = row.and_then(|i| self.recent_projects.get_mut(i))
                    && entry.path == path
                {
                    entry.is_missing = true;
                }
                let msg = format!("Cannot open `{path}`: file or folder no longer exists.");
                self.last_error_banner = Some(msg.clone());
                return Err(SceneSdkError::Io(msg));
            }
            Ok(metadata) if metadata.is_dir() => {}
            // Other metadata errors don't establish that the entry is missing.
            _ => return self.request_open_scene(scene_arg),
        }
        if !self.has_open_workspace() && self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenProject {
                    path: Some(scene_arg),
                },
            });
            return Ok(());
        }
        let return_to_welcome = self.should_return_to_welcome();
        if return_to_welcome {
            self.dismiss_modal_for_picker();
        } else {
            self.cancel_modal();
        }
        // Marks the banner so that what the open writes there is told from what was showing: a
        // refusal writes its own words (the dialog's path leaves them), a fresh open clears it,
        // and a reopen or a failure leaves it as it was. (Nothing in the open reads the banner.)
        const UNTOUCHED: &str = "\0";
        let showing = self.last_error_banner.replace(UNTOUCHED.to_owned());
        let opened = self.open_project_directory(recorded);
        if self.last_error_banner.as_deref() == Some(UNTOUCHED) {
            self.last_error_banner = match &opened {
                // What the dialog shows beside its box.
                Err(err) => Some(err.to_string()),
                Ok(()) => showing,
            };
        }
        if opened.is_ok() && return_to_welcome {
            self.restore_focus_after_modal = true;
        }
        if opened.is_err() && return_to_welcome && !self.upgrade_prompt {
            self.open_modal(StudioModal::StartScreen);
        }
        opened
    }

    /// Requests importing an LDtk level (`*.ldtk`), prompting `Save / Discard / Cancel` if dirty.
    #[cfg(not(target_family = "wasm"))]
    pub fn request_import_ldtk(
        &mut self,
        path: impl Into<String>,
        level: Option<String>,
    ) -> Result<(), SceneSdkError> {
        let path_str = path.into();
        let clean_level = level.map(|s| s.trim().to_owned()).filter(|s| !s.is_empty());
        if self.has_any_unsaved_changes() {
            let resolved_path = self
                .resolve_unrooted_input_path(path_str)
                .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::ImportLdtk {
                    path: resolved_path,
                    level: clean_level,
                },
            });
            Ok(())
        } else {
            let resolved = self
                .resolve_user_scene_path(Path::new(path_str.trim()))
                .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
            self.import_ldtk_from(&resolved, clean_level.as_deref())
        }
    }

    /// Imports an LDtk level JSON string directly into `self.doc` (`wasm32` & headless tests).
    pub fn import_ldtk_json(
        &mut self,
        ldtk_json: &str,
        level_identifier: Option<&str>,
    ) -> Result<(), SceneSdkError> {
        let imported = SceneDocument::from_ldtk_json(ldtk_json, level_identifier)?;
        #[cfg(not(target_family = "wasm"))]
        self.check_active_lease(None, true)?;
        if self.pie.is_some() {
            self.stop_play();
        }
        let title = imported.name.clone();
        self.doc = imported;
        self.active_layer = self
            .doc
            .tile_layers
            .first()
            .map_or_else(|| "Ground".to_owned(), |l| l.name.clone());
        self.play_pair = Default::default();
        self.reset_map_history(false); // Imported scene starts unsaved until written to `*.scene.json`.
        self.secondary_selection.clear();
        self.selected_entity = self.doc.entities.keys().next().copied();
        self.pending_fit_to_map = true;
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("Imported LDtk level '{title}' into SceneDocument (v1)."),
        );
        Ok(())
    }

    /// Imports an LDtk (`*.ldtk`) file from disk into `self.doc` without overwriting disk until `Save`.
    #[cfg(not(target_family = "wasm"))]
    pub fn import_ldtk_from(
        &mut self,
        ldtk_path: &Path,
        level_identifier: Option<&str>,
    ) -> Result<(), SceneSdkError> {
        let imported = match SceneDocument::import_ldtk_from_path(ldtk_path, level_identifier) {
            Ok(d) => d,
            Err(err) => {
                let msg = format!("Failed to import LDtk `{}`: {err}", ldtk_path.display());
                self.last_error_banner = Some(msg.clone());
                self.log(LogLevel::Error, msg);
                return Err(err);
            }
        };
        let rel = format!("scenes/{}.scene.json", map_slug(&imported.name));
        let old_path = self.current_map_path();
        self.set_replacement_map_target(&rel, Space::TwoD)?;
        if self.pie.is_some() {
            self.stop_play();
        }
        let title = imported.name.clone();
        self.doc = imported;
        self.active_layer = self
            .doc
            .tile_layers
            .first()
            .map_or_else(|| "Ground".to_owned(), |l| l.name.clone());
        self.play_pair = Default::default();
        self.reset_map_history(false);
        self.secondary_selection.clear();
        self.selected_entity = self.doc.entities.keys().next().copied();
        self.pending_fit_to_map = true;
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        if Self::path_has_storage_root(self.files.project_root.as_deref(), &self.scene_path) {
            self.record_recent_project(title.clone(), self.scene_path.display().to_string());
        }
        self.log(
            LogLevel::Info,
            format!(
                "Imported LDtk level '{title}' from `{}` (press Ctrl+S to save `*.scene.json`).",
                ldtk_path.display()
            ),
        );
        Ok(())
    }

    /// Requests opening the `"Meadowbrook Sample"` scene, prompting `Save / Discard / Cancel` if dirty (`#166`).
    pub fn request_open_sample(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenSample)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenSample,
            });
        } else {
            self.open_sample_scene();
        }
    }

    /// Requests opening the `"Trial Courtyard"` gated 3v3 trial creator template, prompting `Save / Discard / Cancel` if dirty.
    pub fn request_open_trial_template(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenTrialTemplate)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenTrialTemplate,
            });
        } else {
            self.open_trial_template_scene();
        }
    }

    /// Requests opening the `"Approach Road"` tease-and-return creator template, prompting `Save / Discard / Cancel` if dirty.
    pub fn request_open_approach_template(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenApproachTemplate)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenApproachTemplate,
            });
        } else {
            self.open_approach_template_scene();
        }
    }

    /// Requests opening the `"Supply Waystation"` creator template, prompting `Save / Discard / Cancel` if dirty.
    pub fn request_open_supply_template(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenSupplyTemplate)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenSupplyTemplate,
            });
        } else {
            self.open_supply_template_scene();
        }
    }

    /// Requests opening the `"Roster Gate"` creator template, prompting `Save / Discard / Cancel` if dirty.
    pub fn request_open_roster_template(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenRosterTemplate)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenRosterTemplate,
            });
        } else {
            self.open_roster_template_scene();
        }
    }

    /// Requests opening the `"Reconnect Digest"` creator template, prompting `Save / Discard / Cancel` if dirty.
    pub fn request_open_digest_template(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenDigestTemplate)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenDigestTemplate,
            });
        } else {
            self.open_digest_template_scene();
        }
    }

    /// Requests opening the `"Errand / Notice Board"` recipe template, prompting `Save / Discard / Cancel` if dirty.
    pub fn request_open_errand_template(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenErrandTemplate)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenErrandTemplate,
            });
        } else {
            self.open_errand_notice_board_scene();
        }
    }

    /// Requests opening the `"Practice Trial"` tactical recipe template, prompting `Save / Discard / Cancel` if dirty.
    pub fn request_open_practice_trial_template(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::OpenPracticeTrialTemplate)
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenPracticeTrialTemplate,
            });
        } else {
            self.open_practice_trial_scene();
        }
    }

    /// Requests creating a new template scene, prompting `Save / Discard / Cancel` if dirty (`#166`).
    pub fn request_new_scene(&mut self, name: impl Into<String>, tile_size: u32) {
        self.request_new_scene_in(Space::TwoD, name, tile_size);
    }

    /// [`Self::request_new_scene`] in `space`. A 3D map has no tiles, so no use for `tile_size`.
    pub fn request_new_scene_in(&mut self, space: Space, name: impl Into<String>, tile_size: u32) {
        let name = name.into();
        #[cfg(not(target_family = "wasm"))]
        if self
            .refuse_taken_replacement(&PendingDestructiveAction::NewScene {
                space,
                name: name.clone(),
                tile_size,
            })
            .is_err()
        {
            return;
        }
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::NewScene {
                    space,
                    name,
                    tile_size,
                },
            });
        } else {
            self.new_scene(space, name, tile_size);
        }
    }

    /// Requests opening an existing `*.scene.json`, prompting `Save / Discard / Cancel` if dirty (`#166`).
    #[cfg(not(target_family = "wasm"))]
    pub fn request_open_scene(&mut self, path: impl Into<String>) -> Result<(), SceneSdkError> {
        let path_str = path.into();
        if self.has_any_unsaved_changes() {
            let resolved_path = self
                .resolve_unrooted_input_path(path_str)
                .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::OpenScene {
                    path: resolved_path,
                },
            });
            Ok(())
        } else {
            self.open_scene_from(Path::new(path_str.trim()))
        }
    }

    /// Requests recovering `.autosave.json`, prompting `Save / Discard / Cancel` if newer unsaved edits exist (`#195`).
    #[cfg(not(target_family = "wasm"))]
    pub fn request_recover_autosave(&mut self) -> Result<(), SceneSdkError> {
        if self.active_map_dirty() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::RecoverAutosave,
            });
            Ok(())
        } else {
            self.recover_autosave()
        }
    }

    /// Guards window close (`WindowEvent::CloseRequested`): returns `true` immediately when clean,
    /// or opens `Save / Discard / Cancel` and returns `false` when unsaved edits exist.
    pub fn request_close_window(&mut self) -> bool {
        if self.has_any_unsaved_changes() {
            self.modal = Some(StudioModal::UnsavedChangesPrompt {
                pending: PendingDestructiveAction::CloseWindow,
            });
            false
        } else {
            self.should_exit_app = true;
            true
        }
    }

    /// Executes `Save` inside `UnsavedChangesPrompt`.
    /// If saving fails, keeps the current document, selection, camera, and undo history intact (`#166`)!
    #[cfg(not(target_family = "wasm"))]
    pub fn confirm_save_and_continue(&mut self) -> Result<(), SceneSdkError> {
        let Some(StudioModal::UnsavedChangesPrompt { pending }) = self.modal.clone() else {
            return Ok(());
        };
        // Before saving: a map created over a taken target is refused anyway.
        self.refuse_taken_replacement(&pending)?;
        if pending == PendingDestructiveAction::RecoverAutosave {
            self.check_active_lease(None, false)?;
            let _generation = self.active_project_read()?;
            let recovered = self.read_recovery()?;
            self.apply_map_animators()?;
            // Both revisions must survive a crash between saving this work and adopting recovery.
            if let Err(err) = self.known_maps.write(&self.doc, &self.scene_path) {
                let msg = format!("Failed to save `{}`: {err}", self.scene_path.display());
                self.last_error_banner = Some(msg.clone());
                self.log(LogLevel::Error, msg);
                return Err(err);
            }
            // The working map is what is on disk now, so undoing the recovery leaves it clean.
            self.undo.mark_saved();
            return self.install_recovery(recovered);
        }
        if !self.has_open_workspace() && pending != PendingDestructiveAction::RecoverAutosave {
            let normalized = match pending {
                PendingDestructiveAction::OpenScene { path } => {
                    PendingDestructiveAction::OpenScene {
                        path: self
                            .resolve_unrooted_input_path(path)
                            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?,
                    }
                }
                PendingDestructiveAction::ImportLdtk { path, level } => {
                    PendingDestructiveAction::ImportLdtk {
                        path: self
                            .resolve_unrooted_input_path(path)
                            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?,
                        level,
                    }
                }
                other => other,
            };
            self.modal = None;
            self.pending_unrooted_save = Some(UnrootedSaveFollowUp::ContinuePending(normalized));
            return Ok(());
        }
        if pending != PendingDestructiveAction::CloseWindow {
            self.check_shared_lease(true)?;
        }
        if let Err(err) = self.save_all_documents() {
            let msg = format!(
                "Save failed (`{}`): {err} — current scene and undo history preserved.",
                self.scene_path.display()
            );
            self.last_error_banner = Some(msg.clone());
            self.log(LogLevel::Error, msg);
            // Keep UnsavedChangesPrompt or close modal? Keep document & undo intact so user can Save As or retry!
            self.modal = Some(StudioModal::UnsavedChangesPrompt { pending });
            return Err(err);
        }
        self.execute_pending_destructive_action(pending)
    }

    /// Executes `Discard` inside `UnsavedChangesPrompt`, replacing/closing without saving.
    pub fn confirm_discard_and_continue(&mut self) -> Result<(), SceneSdkError> {
        let Some(StudioModal::UnsavedChangesPrompt { pending }) = self.modal.clone() else {
            return Ok(());
        };
        // Before any draft is discarded: a map created over a taken target is refused anyway.
        #[cfg(not(target_family = "wasm"))]
        self.refuse_taken_replacement(&pending)?;
        // Replacing a scene discards held drafts and can remove recovery
        // files. Never remove a newer generation's recovery copies.
        #[cfg(not(target_family = "wasm"))]
        let _generation = if matches!(
            pending,
            PendingDestructiveAction::CloseWindow | PendingDestructiveAction::RecoverAutosave
        ) || (!self.has_open_workspace()
            && matches!(
                pending,
                PendingDestructiveAction::OpenProject { .. }
                    | PendingDestructiveAction::NewProject { .. }
            )) {
            None
        } else {
            self.check_shared_lease(true)?;
            self.active_project_read()?
        };
        #[cfg(not(target_family = "wasm"))]
        if let PendingDestructiveAction::OpenScene { path } = &pending {
            // Validate the replacement before discarding the project drafts named in this prompt.
            self.open_scene_with_decision(Path::new(path.trim()), true)?;
            self.modal = None;
            return Ok(());
        }
        #[cfg(not(target_family = "wasm"))]
        if let PendingDestructiveAction::ImportLdtk { path, level } = &pending {
            let resolved = self
                .resolve_user_scene_path(Path::new(path.trim()))
                .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
            self.import_ldtk_from(&resolved, level.as_deref())?;
            self.scripts.discard_dirty_drafts();
            #[cfg(not(target_family = "wasm"))]
            for d in self.loop_drafts.values_mut() {
                d.discard();
            }
            self.prefab_drafts.discard_all();
            self.modal = None;
            return Ok(());
        }
        #[cfg(not(target_family = "wasm"))]
        let leaving_project = matches!(
            pending,
            PendingDestructiveAction::OpenProject { .. }
                | PendingDestructiveAction::NewProject { .. }
        );
        #[cfg(target_family = "wasm")]
        let leaving_project = false;
        let replacing = leaving_project
            || matches!(
                pending,
                PendingDestructiveAction::NewScene { .. }
                    | PendingDestructiveAction::OpenSample
                    | PendingDestructiveAction::OpenTrialTemplate
                    | PendingDestructiveAction::OpenApproachTemplate
                    | PendingDestructiveAction::OpenSupplyTemplate
                    | PendingDestructiveAction::OpenRosterTemplate
                    | PendingDestructiveAction::OpenDigestTemplate
                    | PendingDestructiveAction::OpenErrandTemplate
                    | PendingDestructiveAction::OpenPracticeTrialTemplate
                    | PendingDestructiveAction::ImportLdtk { .. }
            );
        if replacing {
            self.scripts.discard_dirty_drafts();
            #[cfg(not(target_family = "wasm"))]
            for d in self.loop_drafts.values_mut() {
                d.discard();
            }
            self.prefab_drafts.discard_all();
            #[cfg(not(target_family = "wasm"))]
            self.discard_unsaved_drafts();
            if leaving_project {
                self.parked_maps.clear();
                self.reset_document_history(true);
            }
        }
        self.execute_pending_destructive_action(pending)?;
        self.modal = None;
        Ok(())
    }

    fn execute_pending_destructive_action(
        &mut self,
        pending: PendingDestructiveAction,
    ) -> Result<(), SceneSdkError> {
        match pending {
            PendingDestructiveAction::OpenSample => {
                self.open_sample_scene();
                Ok(())
            }
            PendingDestructiveAction::OpenTrialTemplate => {
                self.open_trial_template_scene();
                Ok(())
            }
            PendingDestructiveAction::OpenApproachTemplate => {
                self.open_approach_template_scene();
                Ok(())
            }
            PendingDestructiveAction::OpenSupplyTemplate => {
                self.open_supply_template_scene();
                Ok(())
            }
            PendingDestructiveAction::OpenRosterTemplate => {
                self.open_roster_template_scene();
                Ok(())
            }
            PendingDestructiveAction::OpenDigestTemplate => {
                self.open_digest_template_scene();
                Ok(())
            }
            PendingDestructiveAction::OpenErrandTemplate => {
                self.open_errand_notice_board_scene();
                Ok(())
            }
            PendingDestructiveAction::OpenPracticeTrialTemplate => {
                self.open_practice_trial_scene();
                Ok(())
            }
            PendingDestructiveAction::NewScene {
                space,
                name,
                tile_size,
            } => {
                self.new_scene(space, name, tile_size);
                Ok(())
            }
            PendingDestructiveAction::OpenScene { path } => {
                #[cfg(not(target_family = "wasm"))]
                {
                    self.open_scene_from(Path::new(path.trim()))
                }
                #[cfg(target_family = "wasm")]
                {
                    let _ = path;
                    Ok(())
                }
            }
            PendingDestructiveAction::ImportLdtk { path, level } => {
                #[cfg(not(target_family = "wasm"))]
                {
                    let resolved = self
                        .resolve_user_scene_path(Path::new(path.trim()))
                        .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
                    self.import_ldtk_from(&resolved, level.as_deref())
                }
                #[cfg(target_family = "wasm")]
                {
                    let _ = (path, level);
                    Ok(())
                }
            }
            PendingDestructiveAction::RecoverAutosave => {
                #[cfg(not(target_family = "wasm"))]
                {
                    self.recover_autosave()
                }
                #[cfg(target_family = "wasm")]
                {
                    Ok(())
                }
            }
            #[cfg(not(target_family = "wasm"))]
            PendingDestructiveAction::OpenProject { path } => {
                if let Some(dir) = path {
                    self.open_project_directory(Path::new(dir.trim()))
                } else {
                    self.pending_project_picker = Some(QueuedProjectPicker::Open);
                    Ok(())
                }
            }
            #[cfg(not(target_family = "wasm"))]
            PendingDestructiveAction::NewProject { template, sample } => {
                self.pending_project_picker =
                    Some(QueuedProjectPicker::Create { template, sample });
                Ok(())
            }
            PendingDestructiveAction::CloseWindow => {
                self.modal = None;
                self.should_exit_app = true;
                Ok(())
            }
        }
    }

    /// Moves the keyboard map cell cursor by `delta` tiles, panning smoothly only when approaching view edges.
    pub fn move_cursor_tile(&mut self, delta: IVec2) {
        let Some(cell) = self.cursor_tile.checked_add(delta) else {
            self.last_error_banner =
                Some("The cursor has reached the signed tile boundary.".into());
            return;
        };
        self.cursor_tile = cell;
        let grid = self.grid_for(&self.active_layer);
        let ts = grid.size();
        let logical = grid.min(self.cursor_tile);
        let view_pos = self.view.camera.logical_to_view(logical, ts);
        let diff = view_pos - self.view.camera.center_world;
        if diff.x.abs() > ts * 8.0 || diff.y.abs() > ts * 4.5 {
            self.focus_camera(logical);
        }
    }

    /// Applies the active map tool (`Brush`, `Eraser`, `Fill`, or `Place` prefab) at `self.cursor_tile` via keyboard.
    pub fn apply_keyboard_map_action(&mut self) -> Result<(), SceneSdkError> {
        if self.view_3d_active() {
            self.last_error_banner =
                Some("2D tile cursor actions are unavailable in 3D view.".to_owned());
            return Ok(());
        }
        let world_pos = self.grid_for(&self.active_layer).min(self.cursor_tile);
        match self.active_tool {
            StudioTool::Brush => self.paint_tile_at(self.cursor_tile, None),
            StudioTool::Eraser => self.erase_tile_at(self.cursor_tile, None),
            StudioTool::Fill => self.flood_fill_at(self.cursor_tile).map(|_| ()),
            StudioTool::Select | StudioTool::Move | StudioTool::Rotate | StudioTool::Scale => {
                if let Some(hit) = self.pick_entity_at(self.cursor_cell_center()) {
                    self.secondary_selection.clear();
                    self.selected_entity = Some(hit);
                    Ok(())
                } else {
                    let pid = self.selected_prefab_id.clone();
                    self.place_prefab_at(&pid, world_pos).map(|_| ())
                }
            }
        }
    }

    /// Resets `doc` to the `"Meadowbrook Sample"` starter scene (use `request_open_sample` from UI to guard dirty edits).
    pub fn open_sample_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        if self
            .set_replacement_map_target(&Sample::MeadowbrookSample.target(), Space::TwoD)
            .is_err()
        {
            return;
        }
        if self.pie.is_some() {
            self.stop_play();
        }
        self.doc = build_meadowbrook_sample_scene(&self.registry, &self.prefabs);
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = self.doc.entities.keys().nth(1).copied();
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(LogLevel::Info, "Loaded 'Meadowbrook Sample' starter scene.");
    }

    /// Loads the `"Trial Courtyard"` creator template scene (`StewardTrial` + `MilestoneLedger`, `0` diagnostics).
    pub fn open_trial_template_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.set_script_template_target(&Sample::TrialCourtyard.target())
        else {
            return;
        };
        if self.pie.is_some() {
            self.stop_play();
        }
        let (doc, steward_id, _ledger_id) =
            crate::sample::build_trial_courtyard_template_scene(&self.registry, &self.prefabs);
        self.doc = doc;
        let steward_script = BehaviorTemplateKind::StewardTrial
            .default_asset_path()
            .to_owned();
        let ledger_script = BehaviorTemplateKind::MilestoneLedger
            .default_asset_path()
            .to_owned();
        for (path, tpl) in [
            (&steward_script, BehaviorTemplateKind::StewardTrial),
            (&ledger_script, BehaviorTemplateKind::MilestoneLedger),
        ] {
            let sdoc = ScriptDocument::new(
                path.clone(),
                tpl.template_source(),
                true,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(path.clone(), sdoc);
            #[cfg(not(target_family = "wasm"))]
            self.expect_script_file(path);
        }
        self.scripts.recompile_all_package();
        self.files.register_script_entry(&steward_script, false);
        self.files.register_script_entry(&ledger_script, false);
        self.scripts.owner_entity = Some(steward_id);
        self.scripts.active_script = Some(steward_script);
        self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = Some(steward_id);
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            "Loaded 'Trial Courtyard' gated 3v3 trial creator template.",
        );
    }

    /// Opens the `"Trial Courtyard"` template directly into `StewardTrial` Cards view (`--trial-cards` showcase).
    pub fn apply_trial_template_cards_showcase(&mut self) {
        self.open_trial_template_scene();
        if let Some(steward_id) = self.selected_entity {
            self.open_script_for_entity(steward_id, "behaviors/steward_trial.pscript");
            self.scripts.view_mode = ScriptViewMode::Cards;
            self.scripts.selected_manual_symbol = "Recipe: Gated 3v3 Trial".to_owned();
            let _ = self.scripts.run_selected_manual_example();
        }
    }

    /// Loads the `"Approach Road"` creator template scene (`ApproachAnchor` + `ApproachSignpost`, `0` diagnostics).
    pub fn open_approach_template_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.set_script_template_target(&Sample::ApproachRoad.target())
        else {
            return;
        };
        if self.pie.is_some() {
            self.stop_play();
        }
        let (doc, anchor_id, _sign_id) =
            crate::sample::build_approach_road_template_scene(&self.registry, &self.prefabs);
        self.doc = doc;
        let anchor_script = BehaviorTemplateKind::ApproachAnchor
            .default_asset_path()
            .to_owned();
        let sign_script = BehaviorTemplateKind::ApproachSignpost
            .default_asset_path()
            .to_owned();
        for (path, tpl) in [
            (&anchor_script, BehaviorTemplateKind::ApproachAnchor),
            (&sign_script, BehaviorTemplateKind::ApproachSignpost),
        ] {
            let sdoc = ScriptDocument::new(
                path.clone(),
                tpl.template_source(),
                true,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(path.clone(), sdoc);
            #[cfg(not(target_family = "wasm"))]
            self.expect_script_file(path);
        }
        self.scripts.recompile_all_package();
        self.files.register_script_entry(&anchor_script, false);
        self.files.register_script_entry(&sign_script, false);
        self.scripts.owner_entity = Some(anchor_id);
        self.scripts.active_script = Some(anchor_script);
        self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = Some(anchor_id);
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            "Loaded 'Approach Road' tease-and-return creator template.",
        );
    }

    /// Opens the `"Approach Road"` template directly into `ApproachAnchor` Cards view + `F1` recipe (`--approach-cards`).
    pub fn apply_approach_template_cards_showcase(&mut self) {
        self.open_approach_template_scene();
        if let Some(anchor_id) = self.selected_entity {
            self.open_script_for_entity(anchor_id, "behaviors/approach_anchor.pscript");
            self.scripts.view_mode = ScriptViewMode::Cards;
            self.scripts.selected_manual_symbol = "Recipe: Approach Road Tease".to_owned();
            let _ = self.scripts.run_selected_manual_example();
        }
    }

    /// Loads the `"Supply Waystation"` creator template scene (`SupplyCounter` + `RestWaystation`, `0` diagnostics).
    pub fn open_supply_template_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.set_script_template_target(&Sample::SupplyWaystation.target())
        else {
            return;
        };
        if self.pie.is_some() {
            self.stop_play();
        }
        let (doc, clerk_id, _keeper_id) =
            crate::sample::build_supply_waystation_template_scene(&self.registry, &self.prefabs);
        self.doc = doc;
        let clerk_script = BehaviorTemplateKind::SupplyCounter
            .default_asset_path()
            .to_owned();
        let keeper_script = BehaviorTemplateKind::RestWaystation
            .default_asset_path()
            .to_owned();
        for (path, tpl) in [
            (&clerk_script, BehaviorTemplateKind::SupplyCounter),
            (&keeper_script, BehaviorTemplateKind::RestWaystation),
        ] {
            let sdoc = ScriptDocument::new(
                path.clone(),
                tpl.template_source(),
                true,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(path.clone(), sdoc);
            #[cfg(not(target_family = "wasm"))]
            self.expect_script_file(path);
        }
        self.scripts.recompile_all_package();
        self.files.register_script_entry(&clerk_script, false);
        self.files.register_script_entry(&keeper_script, false);
        self.scripts.owner_entity = Some(clerk_id);
        self.scripts.active_script = Some(clerk_script);
        self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = Some(clerk_id);
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            "Loaded 'Supply Waystation' coin-checked counter & rest creator template.",
        );
    }

    /// Opens `"Supply Waystation"` directly into `SupplyCounter` Cards view + `F1` recipe (`--supply-cards`).
    pub fn apply_supply_template_cards_showcase(&mut self) {
        self.open_supply_template_scene();
        if let Some(clerk_id) = self.selected_entity {
            self.open_script_for_entity(clerk_id, "behaviors/supply_counter.pscript");
            self.scripts.view_mode = ScriptViewMode::Cards;
            self.scripts.selected_manual_symbol =
                "Recipe: Supply Counter (Coin-Checked)".to_owned();
            let _ = self.scripts.run_selected_manual_example();
        }
    }

    /// Loads the `"Roster Gate"` creator template scene (`RosterGate` + `RestWaystation`, `0` diagnostics).
    pub fn open_roster_template_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.set_script_template_target(&Sample::RosterGate.target()) else {
            return;
        };
        if self.pie.is_some() {
            self.stop_play();
        }
        let (doc, gate_id, _host_id) =
            crate::sample::build_roster_gate_template_scene(&self.registry, &self.prefabs);
        self.doc = doc;
        let gate_script = BehaviorTemplateKind::RosterGate
            .default_asset_path()
            .to_owned();
        let host_script = BehaviorTemplateKind::RestWaystation
            .default_asset_path()
            .to_owned();
        for (path, tpl) in [
            (&gate_script, BehaviorTemplateKind::RosterGate),
            (&host_script, BehaviorTemplateKind::RestWaystation),
        ] {
            let sdoc = ScriptDocument::new(
                path.clone(),
                tpl.template_source(),
                true,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(path.clone(), sdoc);
            #[cfg(not(target_family = "wasm"))]
            self.expect_script_file(path);
        }
        self.scripts.recompile_all_package();
        self.files.register_script_entry(&gate_script, false);
        self.files.register_script_entry(&host_script, false);
        self.scripts.owner_entity = Some(gate_id);
        self.scripts.active_script = Some(gate_script);
        self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = Some(gate_id);
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            "Loaded 'Roster Gate' safe-hub party & reserve pages creator template.",
        );
    }

    /// Opens `"Roster Gate"` directly into `RosterGate` Cards view + `F1` recipe (`--roster-cards`).
    pub fn apply_roster_template_cards_showcase(&mut self) {
        self.open_roster_template_scene();
        if let Some(gate_id) = self.selected_entity {
            self.open_script_for_entity(gate_id, "behaviors/roster_gate.pscript");
            self.scripts.view_mode = ScriptViewMode::Cards;
            self.scripts.selected_manual_symbol = "Recipe: Party / Roster Gate".to_owned();
            let _ = self.scripts.run_selected_manual_example();
        }
    }

    /// Loads the `"Reconnect Digest"` creator template scene (`ReconnectDigest` + `Guide`, `0` diagnostics).
    pub fn open_digest_template_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.set_script_template_target(&Sample::ReconnectDigest.target())
        else {
            return;
        };
        if self.pie.is_some() {
            self.stop_play();
        }
        let (doc, board_id, _steward_id) =
            crate::sample::build_reconnect_digest_template_scene(&self.registry, &self.prefabs);
        self.doc = doc;
        let digest_script = BehaviorTemplateKind::ReconnectDigest
            .default_asset_path()
            .to_owned();
        let guide_script = BehaviorTemplateKind::TalkingCharacter
            .default_asset_path()
            .to_owned();
        for (path, tpl) in [
            (&digest_script, BehaviorTemplateKind::ReconnectDigest),
            (&guide_script, BehaviorTemplateKind::TalkingCharacter),
        ] {
            let sdoc = ScriptDocument::new(
                path.clone(),
                tpl.template_source(),
                true,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(path.clone(), sdoc);
            #[cfg(not(target_family = "wasm"))]
            self.expect_script_file(path);
        }
        self.scripts.recompile_all_package();
        self.files.register_script_entry(&digest_script, false);
        self.files.register_script_entry(&guide_script, false);
        self.scripts.owner_entity = Some(board_id);
        self.scripts.active_script = Some(digest_script);
        self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = Some(board_id);
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            "Loaded 'Reconnect Digest' While You Were Away creator template.",
        );
    }

    /// Opens `"Reconnect Digest"` directly into `ReconnectDigest` Cards view + `F1` recipe (`--digest-cards`).
    pub fn apply_digest_template_cards_showcase(&mut self) {
        self.open_digest_template_scene();
        if let Some(board_id) = self.selected_entity {
            self.open_script_for_entity(board_id, "behaviors/reconnect_digest.pscript");
            self.scripts.view_mode = ScriptViewMode::Cards;
            self.scripts.selected_manual_symbol = "Recipe: Reconnect Digest".to_owned();
            let _ = self.scripts.run_selected_manual_example();
        }
    }

    /// Opens `"Reconnect Digest"` in standalone `640x360` `1x` / HD banner-fit preview mode (`--digest-banner`).
    pub fn apply_digest_banner_preview_showcase(&mut self) {
        self.open_digest_template_scene();
        self.secondary_selection.clear();
        self.selected_entity = None;
        self.view.camera.show_grid = false;
        self.digest_banner_preview = true;
    }

    /// Loads the game-agnostic `"Errand / Notice Board"` in-builder recipe scene (`0` diagnostics).
    pub fn open_errand_notice_board_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.set_script_template_target(&Sample::ErrandNoticeBoard.target())
        else {
            return;
        };
        if self.pie.is_some() {
            self.stop_play();
        }
        let (doc, board_id, _carpenter_id) =
            crate::sample::build_errand_notice_board_template_scene(&self.registry, &self.prefabs);
        self.doc = doc;
        let errand_script = BehaviorTemplateKind::ErrandNoticeBoard
            .default_asset_path()
            .to_owned();
        let guide_script = BehaviorTemplateKind::TalkingCharacter
            .default_asset_path()
            .to_owned();
        for (path, tpl) in [
            (&errand_script, BehaviorTemplateKind::ErrandNoticeBoard),
            (&guide_script, BehaviorTemplateKind::TalkingCharacter),
        ] {
            let sdoc = ScriptDocument::new(
                path.clone(),
                tpl.template_source(),
                true,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(path.clone(), sdoc);
            #[cfg(not(target_family = "wasm"))]
            self.expect_script_file(path);
        }
        self.scripts.recompile_all_package();
        self.files.register_script_entry(&errand_script, false);
        self.files.register_script_entry(&guide_script, false);
        self.scripts.owner_entity = Some(board_id);
        self.scripts.active_script = Some(errand_script);
        self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = Some(board_id);
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            "Loaded 'Errand / Notice Board' starter recipe scene.",
        );
    }

    /// Opens `"Errand / Notice Board"` directly into `ErrandNoticeBoard` Cards view + `F1` recipe (`--errand-cards`).
    pub fn apply_errand_recipe_cards_showcase(&mut self) {
        self.open_errand_notice_board_scene();
        if let Some(board_id) = self.selected_entity {
            self.open_script_for_entity(board_id, "behaviors/errand_notice_board.pscript");
            self.scripts.view_mode = ScriptViewMode::Cards;
            self.scripts.selected_manual_symbol = "Recipe: Errand / Notice Board".to_owned();
            let _ = self.scripts.run_selected_manual_example();
        }
    }

    /// Loads the game-agnostic `"Practice Trial / Tactical Challenge"` in-builder recipe scene (`0` diagnostics).
    pub fn open_practice_trial_scene(&mut self) {
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.set_script_template_target(&Sample::PracticeTrial.target())
        else {
            return;
        };
        if self.pie.is_some() {
            self.stop_play();
        }
        let (doc, ring_id, _coach_id) =
            crate::sample::build_practice_trial_template_scene(&self.registry, &self.prefabs);
        self.doc = doc;
        let trial_script = BehaviorTemplateKind::PracticeTrial
            .default_asset_path()
            .to_owned();
        let guide_script = BehaviorTemplateKind::TalkingCharacter
            .default_asset_path()
            .to_owned();
        for (path, tpl) in [
            (&trial_script, BehaviorTemplateKind::PracticeTrial),
            (&guide_script, BehaviorTemplateKind::TalkingCharacter),
        ] {
            let sdoc = ScriptDocument::new(
                path.clone(),
                tpl.template_source(),
                true,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(path.clone(), sdoc);
            #[cfg(not(target_family = "wasm"))]
            self.expect_script_file(path);
        }
        self.scripts.recompile_all_package();
        self.files.register_script_entry(&trial_script, false);
        self.files.register_script_entry(&guide_script, false);
        self.scripts.owner_entity = Some(ring_id);
        self.scripts.active_script = Some(trial_script);
        self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = Some(ring_id);
        self.pending_fit_to_map = true;
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            "Loaded 'Practice Trial / Tactical Challenge' starter recipe scene.",
        );
    }

    /// Opens `"Practice Trial / Tactical Challenge"` directly into `PracticeTrial` Cards view + `F1` recipe (`--practice-trial-cards`).
    pub fn apply_practice_trial_cards_showcase(&mut self) {
        self.open_practice_trial_scene();
        if let Some(ring_id) = self.selected_entity {
            self.open_script_for_entity(ring_id, "behaviors/practice_trial.pscript");
            self.scripts.view_mode = ScriptViewMode::Cards;
            self.scripts.selected_manual_symbol = "Recipe: Practice Trial".to_owned();
            let _ = self.scripts.run_selected_manual_example();
        }
    }

    /// Replaces `doc` with a clean blank template scene.
    pub fn new_blank_scene(&mut self, name: impl Into<String>, tile_size: u32) {
        self.new_scene(Space::TwoD, name, tile_size);
    }

    /// Replaces `doc` with a new map in `space`, the one MCP's `new_scene` writes: 2D ground of
    /// `tile_size` cells, or a 3D camera, light and box.
    pub fn new_scene(&mut self, space: Space, name: impl Into<String>, tile_size: u32) {
        let name = name.into();
        let doc = match space {
            Space::TwoD => None,
            Space::ThreeD => {
                let made = maps::blank_3d(&name, &self.registry)
                    .and_then(|doc| engine_scene::document::check_map_opens(&doc).map(|()| doc));
                match made {
                    Ok(doc) => Some(doc),
                    Err(err) => {
                        // The dialog stays open with the name as typed, saying why.
                        self.modal = Some(StudioModal::NewScene {
                            space,
                            name,
                            tile_size,
                            refused: Some(err.to_string()),
                        });
                        return;
                    }
                }
            }
        };
        #[cfg(not(target_family = "wasm"))]
        let old_path = self.current_map_path();
        #[cfg(not(target_family = "wasm"))]
        if let Err(err) = self.set_replacement_map_target(&new_scene_target(&name), space) {
            // The dialog stays open with the name as typed, saying why.
            if matches!(
                err,
                SceneSdkError::MapTargetExists { .. } | SceneSdkError::MapFile(_)
            ) {
                self.modal = Some(StudioModal::NewScene {
                    space,
                    name,
                    tile_size,
                    refused: Some(err.to_string()),
                });
            }
            return;
        }
        if self.pie.is_some() {
            self.stop_play();
        }
        self.doc =
            doc.unwrap_or_else(|| maps::blank(&name, tile_size, &self.registry, &self.prefabs));
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = self.doc.entities.keys().next().copied();
        #[cfg(not(target_family = "wasm"))]
        self.retarget_map_tab(&old_path);
        self.modal = None;
        self.last_error_banner = None;
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            match space {
                Space::TwoD => format!(
                    "Created new template scene '{}' ({}px grid).",
                    self.doc.name, self.doc.tile_size
                ),
                Space::ThreeD => format!("Created new 3D scene '{}'.", self.doc.name),
            },
        );
    }

    /// Templates replace scripts and read their on-disk versions through
    /// `expect_script_file`. Pin that generation before replacing any draft.
    #[cfg(not(target_family = "wasm"))]
    fn set_script_template_target(
        &mut self,
        rel: &str,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, SceneSdkError> {
        let generation = self.active_project_read()?;
        self.set_replacement_map_target(rel, Space::TwoD)?;
        Ok(generation)
    }

    /// Installs the new/sample target only after checking for a conflicting unsaved document,
    /// and that nothing is at the target yet ([`Self::ensure_new_map_target_free`]).
    #[cfg(not(target_family = "wasm"))]
    fn set_replacement_map_target(&mut self, rel: &str, space: Space) -> Result<(), SceneSdkError> {
        let target = self.project_target(rel);
        self.check_active_lease(Some(&target), true)?;
        if let Err(err) = self.ensure_map_target_available(&target) {
            self.last_error_banner = Some(err.to_string());
            return Err(err);
        }
        self.ensure_new_map_target_free(rel, space)?;
        // Choosing a sample template explicitly makes its authoring prefabs available.
        self.place_offers_starter = true;
        if self.prefabs.get("player.spawn").is_none() {
            crate::sample::register_studio_sample_pack(&mut self.registry, &mut self.prefabs);
        }
        // A map another host makes there before this one is saved is not overwritten.
        #[cfg(not(target_family = "wasm"))]
        self.known_maps.expect(&target);
        self.scene_path = target;
        Ok(())
    }

    /// `rel` in the open project (as written without one).
    #[cfg(not(target_family = "wasm"))]
    fn project_target(&self, rel: &str) -> PathBuf {
        self.files
            .project_root
            .as_ref()
            .map_or_else(|| PathBuf::from(rel), |root| root.join(rel))
    }

    /// Refuses a new, sample or imported map's target when anything is there already (a map,
    /// opened or not, any other file, a folder or a link, even a broken one), so creating the
    /// map can never replace a file: [`SceneSdkError::MapTargetExists`], also shown as the
    /// banner. So is a crash-recovery copy the map in `space` could not recover
    /// ([`engine_scene::file_ops::maps::ensure_recovery_fits`]). Nothing is written either way.
    #[cfg(not(target_family = "wasm"))]
    fn ensure_new_map_target_free(&mut self, rel: &str, space: Space) -> Result<(), SceneSdkError> {
        let target = self.project_target(rel);
        if !Self::path_has_storage_root(self.files.project_root.as_deref(), &target) {
            return Ok(());
        }
        let free = maps::ensure_new_map_target_free(&target, rel)
            .and_then(|()| engine_scene::file_ops::maps::ensure_recovery_fits(&target, rel, space));
        free.inspect_err(|err| {
            self.last_error_banner = Some(err.to_string());
            self.log(LogLevel::Error, err.to_string());
        })
    }

    /// Refuses `pending` before anything else happens (an unsaved-changes prompt, a save, or
    /// discarding drafts) when it creates a map whose target is taken
    /// ([`Self::ensure_new_map_target_free`]). A refused New Scene reopens its dialog with the
    /// name as typed; any other refusal closes the prompt, keeping every document as it was.
    #[cfg(not(target_family = "wasm"))]
    fn refuse_taken_replacement(
        &mut self,
        pending: &PendingDestructiveAction,
    ) -> Result<(), SceneSdkError> {
        let rel = match pending {
            PendingDestructiveAction::NewScene { name, .. } => new_scene_target(name),
            PendingDestructiveAction::OpenSample => Sample::MeadowbrookSample.target(),
            PendingDestructiveAction::OpenTrialTemplate => Sample::TrialCourtyard.target(),
            PendingDestructiveAction::OpenApproachTemplate => Sample::ApproachRoad.target(),
            PendingDestructiveAction::OpenSupplyTemplate => Sample::SupplyWaystation.target(),
            PendingDestructiveAction::OpenRosterTemplate => Sample::RosterGate.target(),
            PendingDestructiveAction::OpenDigestTemplate => Sample::ReconnectDigest.target(),
            PendingDestructiveAction::OpenErrandTemplate => Sample::ErrandNoticeBoard.target(),
            PendingDestructiveAction::OpenPracticeTrialTemplate => Sample::PracticeTrial.target(),
            _ => return Ok(()),
        };
        let space = match pending {
            PendingDestructiveAction::NewScene { space, .. } => *space,
            _ => Space::TwoD,
        };
        let Err(err) = self.ensure_new_map_target_free(&rel, space) else {
            return Ok(());
        };
        self.modal = match pending {
            PendingDestructiveAction::NewScene {
                space,
                name,
                tile_size,
            } => Some(StudioModal::NewScene {
                space: *space,
                name: name.clone(),
                tile_size: *tile_size,
                refused: Some(err.to_string()),
            }),
            _ => None,
        };
        Err(err)
    }

    /// Keeps the open map's eyes, locks and view history when its layer list is the one they
    /// index, and restarts them, saying so, when a whole replaced map brought another list.
    pub(crate) fn sync_layers(&mut self) {
        if self.view.sync_layers(&self.doc) {
            self.log(LogLevel::Info, LAYERS_RESTARTED);
        }
    }

    /// [`Self::sync_layers`] for the parked map whose history has `origin`, before it is lent:
    /// its eyes and locks index its own layer list.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn sync_parked_layers(&mut self, origin: u64) {
        if self
            .parked_maps
            .values_mut()
            .find(|tab| tab.undo.origin() == origin)
            .is_some_and(|tab| tab.view.sync_layers(&tab.doc))
        {
            self.log(LogLevel::Info, LAYERS_RESTARTED);
        }
    }

    /// The open map's locked tile layers, which refuse tile edits from every door.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn locked_layers(&self) -> engine_scene::viewport::LayerSet {
        self.view.layers.locked
    }

    /// Computes painted map bounds `(min_cell, max_cell_inclusive)` across all layers (falls back to `20×12` around origin).
    /// Uses the map's own bounds, so a chunk no tile coordinate reaches adds nothing here either.
    pub fn painted_map_tile_bounds(&self) -> (IVec2, IVec2) {
        self.doc
            .tile_layers
            .iter()
            .filter_map(engine_scene::TileLayerDoc::painted_tile_bounds)
            .reduce(|(a0, a1), (b0, b1)| (a0.min(b0), a1.max(b1)))
            .unwrap_or((IVec2::new(-10, -6), IVec2::new(9, 5)))
    }

    /// The painted map's world-pixel corners. The far edge of a tile at `i32::MAX` is one past
    /// the `i32` range, so it is widened before the add.
    fn painted_map_world_corners(&self) -> (Vec2, Vec2) {
        let ts = self.doc.tile_size.max(1) as f32;
        let (min_c, max_c) = self.painted_map_tile_bounds();
        (
            min_c.as_vec2() * ts,
            (max_c.as_i64vec2() + glam::I64Vec2::ONE).as_vec2() * ts,
        )
    }

    /// Clamps a logical world camera target to the painted map bounds for the exported game's
    /// [`GAME_VIEW_PX`] camera view.
    pub fn clamp_camera_to_map_bounds(&self, target_logical: Vec2) -> Vec2 {
        let projection = self.game_projection();
        if projection == GridProjection::Isometric2to1 {
            return game_projection::camera_target(
                projection,
                target_logical,
                engine_scene::starter::game_bounds_px(&self.doc, projection),
            );
        }
        engine_scene::starter::clamp_camera(
            target_logical,
            self.map_bounds_px(),
            GAME_VIEW_PX.as_vec2() * 0.5,
        )
    }

    /// Painted map extent in world pixels, or Studio's default 20 × 12 tile area when empty.
    fn map_bounds_px(&self) -> (Vec2, Vec2) {
        let ts = self.doc.tile_size.max(1) as f32;
        engine_scene::starter::painted_bounds_px(&self.doc)
            .unwrap_or((Vec2::new(-10.0, -6.0) * ts, Vec2::new(10.0, 6.0) * ts))
    }

    /// Computes the [`GAME_VIEW_PX`] game camera preview center in logical world pixels:
    /// centered on `PlayerSpawn` (if present in `self.doc`), clamped to painted map bounds.
    pub fn clamped_game_camera_center(&self) -> Vec2 {
        if self.game_projection() == GridProjection::Isometric2to1 {
            return self.diamond_camera_center();
        }
        let ts = self.doc.tile_size.max(1) as f32;
        let (min_w, max_w) = self.painted_map_world_corners();
        let fallback_center = (min_w + max_w) * 0.5;

        let mut spawn_foot: Option<Vec2> = None;
        for rec in self.doc.entities.values() {
            let Ok(resolved) = rec.resolve_components(&self.registry, &self.prefabs) else {
                continue;
            };
            let pos = extract_xy(&resolved);
            if resolved
                .get("engine.ldtk_entity")
                .and_then(|v| v.get("identifier"))
                .and_then(Value::as_str)
                .is_some_and(|ident| ident == "PlayerSpawn" || ident == "Hero")
            {
                spawn_foot = Some(pos);
                break;
            }
            if resolved.contains_key("sample.player_spawn")
                || rec.prefab.as_deref() == Some("player.spawn")
            {
                spawn_foot = Some(pos + Vec2::new(ts * 0.5, ts));
                break;
            }
        }
        self.clamp_camera_to_map_bounds(spawn_foot.unwrap_or(fallback_center))
    }

    /// Fits the complete map at the largest supported zoom, including 50% for compact windows,
    /// centering on map bounds when the full map fits or on the clamped `PlayerSpawn` game frame when larger.
    pub fn fit_camera_to_map(&mut self, viewport_logical_size: Vec2) {
        let ts = self.doc.tile_size.max(1) as f32;
        let (min_w, max_w) = self.painted_map_world_corners();
        let (min_w, max_w) = if self.game_projection() == GridProjection::Isometric2to1 {
            let Some(bounds) =
                engine_scene::starter::game_bounds_px(&self.doc, self.game_projection())
            else {
                self.view.camera.zoom_index = 1;
                self.focus_camera(self.clamped_game_camera_center());
                return;
            };
            bounds
        } else {
            (min_w, max_w)
        };
        let map_center = (min_w + max_w) * 0.5;

        let map_size = (max_w - min_w).max(Vec2::splat(ts * 4.0));
        let projected_size = match self.view.camera.projection {
            GridProjection::Orthogonal => map_size,
            GridProjection::Isometric2to1 => Vec2::new(
                (map_size.x + map_size.y) * 0.5,
                (map_size.x + map_size.y) * 0.28,
            ),
        };
        let usable = viewport_logical_size;
        let mut best_fit_idx: Option<usize> = None;
        for (idx, &scale) in ZOOM_SCALES.iter().enumerate() {
            if projected_size.x * scale <= usable.x && projected_size.y * scale <= usable.y {
                best_fit_idx = Some(idx);
            }
        }
        if let Some(idx) = best_fit_idx {
            self.view.camera.zoom_index = idx;
            self.focus_camera(map_center);
        } else {
            self.view.camera.zoom_index = 1; // Crisp 100% 1:1 pixel zoom centered on clamped PlayerSpawn!
            let spawn_cam = self.clamped_game_camera_center();
            self.focus_camera(spawn_cam);
        }
        self.pending_fit_to_map = false;
    }

    /// Refuses `edits` when one writes a layer locked in this map's view, a terrain paint's
    /// display layer included. The check is the shared one
    /// ([`engine_scene::viewport::layers::refuse_locked`]) that agents' tile edits are to get
    /// too. Undo and redo never come here.
    pub(crate) fn guard_layers_writable(
        &mut self,
        edits: &[SceneEdit],
    ) -> Result<(), SceneSdkError> {
        if let Err(locked) =
            engine_scene::viewport::layers::refuse_locked(&self.doc, self.view.layers.locked, edits)
        {
            let error = SceneSdkError::from(locked);
            let msg = error.to_string();
            self.last_error_banner = Some(msg.clone());
            self.log(LogLevel::Warn, msg);
            return Err(error);
        }
        Ok(())
    }

    pub(crate) fn guard_not_playing(&mut self, action_desc: &str) -> Result<(), SceneSdkError> {
        if let Some(pie) = &mut self.pie {
            let msg = format!(
                "Play Mode Active — '{action_desc}' ignored so authoring scene stays untouched (press Esc or Stop to edit)."
            );
            pie.discarded_edit_notice = Some(msg.clone());
            self.log(LogLevel::Warn, msg.clone());
            return Err(SceneSdkError::Io(msg));
        }
        Ok(())
    }

    /// Check before staging an edit (including creating a script for a new behavior).
    /// A rejected drag or keyboard action also needs a visible reason.
    pub(crate) fn guard_map_edit(&mut self, action: &str) -> Result<(), SceneSdkError> {
        if self.should_return_to_welcome() {
            let msg = format!("Open or create a project before '{action}'.");
            self.last_error_banner = Some(msg.clone());
            return Err(SceneSdkError::Io(msg));
        }
        self.guard_not_playing(action)?;
        #[cfg(not(target_family = "wasm"))]
        self.check_active_lease(None, false)?;
        Ok(())
    }

    /// Converts world-space coordinates to tile grid coordinates `(tx, ty)`, or `None` for a
    /// point with no cell: non-finite, or past the `i32` cell range.
    pub fn world_to_tile(&self, world_pos: Vec2) -> Option<IVec2> {
        self.grid_for(&self.active_layer).cell(world_pos)
    }

    /// Snaps `world_pos` to the center/top-left grid alignment when `self.snap_to_grid` is enabled.
    pub fn snap_world_pos(&self, world_pos: Vec2) -> Vec2 {
        if !self.snap_to_grid {
            return Vec2::new(world_pos.x.round(), world_pos.y.round());
        }
        let grid = self.grid_for(&self.active_layer);
        let origin = grid.origin.as_vec2();
        origin + ((world_pos - origin) / grid.size()).floor() * grid.size()
    }

    /// The project-relative folder of the open map's file (`""` at the project root), which its
    /// layers' tileset paths are relative to; `None` without a project or for a map outside it.
    #[cfg(not(target_family = "wasm"))]
    pub fn scene_folder(&self) -> Option<String> {
        let root = self.files.project_root.as_ref()?;
        let rel = self.scene_path.parent()?.strip_prefix(root).ok()?;
        Some(rel.to_string_lossy().replace('\\', "/"))
    }

    /// Bind the active visual layer to an atlas relative to the saved scene.
    pub fn set_layer_tileset(&mut self, path: &str) -> Result<(), SceneSdkError> {
        self.guard_map_edit("Set tileset")?;
        let name = self.active_layer.clone();
        // What a person types is tidied first; the spelling itself is the shared check MCP's
        // `layer.tileset.set` makes too.
        let path = path.trim().replace('\\', "/");
        self.guard_layers_writable(&[SceneEdit::SetTileset {
            layer: name.clone(),
            path: (!path.is_empty()).then(|| path.clone()),
        }])?;
        if !path.is_empty()
            && let Err(reason) = engine_scene::check_tileset_path(&path)
        {
            return Err(SceneSdkError::ValidationFailed {
                component: name,
                field: "tileset_rel_path".into(),
                reason,
            });
        }
        // Relative to the scene's folder; it may climb to the project folder, not past it.
        #[cfg(not(target_family = "wasm"))]
        if !path.is_empty()
            && let Some(base) = self.scene_folder()
            && let Err(reason) = engine_scene::project_path::resolve_rel(&base, &path)
        {
            return Err(SceneSdkError::ValidationFailed {
                component: name,
                field: "tileset_rel_path".into(),
                reason,
            });
        }
        let path = (!path.is_empty()).then_some(path);
        if self
            .doc
            .layer(&name)
            .is_some_and(|l| l.tileset_rel_path == path)
        {
            return Ok(());
        }
        // The serializable edit MCP's `transaction_apply` runs as `layer.tileset.set`.
        SceneEdit::SetTileset { layer: name, path }.execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )?;
        self.last_error_banner = None;
        self.refresh_validation();
        Ok(())
    }

    /// Paints `self.selected_tile_id` at `coord` (using `self.brush_footprint`) on `self.active_layer` through `UndoStack`.
    pub fn paint_tile_at(
        &mut self,
        coord: IVec2,
        stroke_group: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        let layer_name = self.active_layer.clone();
        if self.stamp_enabled {
            return self.paste_tile_stamp(coord, stroke_group);
        }
        let fp = i32::from(self.brush_footprint.clamp(1, 3));
        if fp == 1 {
            return self.paint_specific_tile_at(
                &layer_name,
                coord,
                self.selected_tile_id,
                stroke_group,
            );
        }
        self.guard_map_edit("Paint Tile")?;
        // Every cell of the footprint is a `tile.paint` on this layer, as at its anchor.
        self.guard_layers_writable(&[SceneEdit::Paint {
            layer: layer_name.clone(),
            cell: coord.into(),
            tile: self.selected_tile_id,
        }])?;
        let Some(layer) = self.doc.layer(&layer_name) else {
            return Err(SceneSdkError::UnknownLayer(layer_name));
        };
        let half = fp / 2;
        let mut edits = Vec::new();
        for dy in 0..fp {
            for dx in 0..fp {
                let c = coord.checked_add(IVec2::new(dx - half, dy - half)).ok_or_else(|| {
                    SceneSdkError::ValidationFailed {
                        component: layer_name.clone(),
                        field: "cell".into(),
                        reason: format!("The {fp} × {fp} brush at {coord} exceeds the signed tile range. Move inward or use a smaller brush."),
                    }
                })?;
                if layer.get_tile(c) != self.selected_tile_id {
                    edits.push((c, self.selected_tile_id));
                }
            }
        }
        if edits.is_empty() {
            return Ok(());
        }
        // The `tile.paint` edits MCP's `transaction_apply` runs, as one stroke entry.
        let label = format!("Paint Tiles ({layer_name})");
        let edits: Vec<_> = edits
            .into_iter()
            .map(|(c, tile)| SceneEdit::Paint {
                layer: layer_name.clone(),
                cell: c.into(),
                tile,
            })
            .collect();
        SceneEdit::execute_all(
            &edits,
            &label,
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            stroke_group,
        )?;
        self.last_error_banner = None;
        self.refresh_validation();
        Ok(())
    }

    /// Paints `tile_id` on `layer_name` at `coord` through `UndoStack`.
    pub fn paint_specific_tile_at(
        &mut self,
        layer_name: &str,
        coord: IVec2,
        tile_id: i32,
        stroke_group: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        self.guard_map_edit("Paint Tile")?;
        let edit = if engine_scene::terrain::is_source(&self.doc, layer_name) {
            SceneEdit::Terrain {
                layer: layer_name.to_owned(),
                cell: coord.to_array(),
                terrain: u16::try_from(tile_id)
                    .map_err(|_| SceneSdkError::Io("expected a terrain ID in 0..=65535".into()))?,
            }
        } else {
            SceneEdit::Paint {
                layer: layer_name.to_owned(),
                cell: coord.to_array(),
                tile: tile_id,
            }
        };
        // A terrain paint writes its display layer too, so a lock there refuses it.
        self.guard_layers_writable(std::slice::from_ref(&edit))?;
        let existing = self
            .doc
            .layer(layer_name)
            .map(|l| l.get_tile(coord))
            .unwrap_or(0);
        if existing == tile_id {
            return Ok(());
        }
        edit.execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            stroke_group,
        )?;
        self.last_error_banner = None;
        self.refresh_validation();
        Ok(())
    }

    /// Erases the tile (`0`) at `coord` on `self.active_layer` through `UndoStack`.
    pub fn erase_tile_at(
        &mut self,
        coord: IVec2,
        stroke_group: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        self.paint_specific_tile_at(&self.active_layer.clone(), coord, 0, stroke_group)
    }

    /// Flood-fills from `start_coord` on the active layer with the selected tile, as the shared
    /// `tile.fill` edit ([`engine_scene::flood_fill_cells`]: 4-connected, within a 32 × 32 window).
    pub fn flood_fill_at(&mut self, start_coord: IVec2) -> Result<usize, SceneSdkError> {
        self.guard_map_edit("Flood Fill")?;
        let layer_name = self.active_layer.clone();
        // The serializable edit MCP's `transaction_apply` runs as `tile.fill`.
        let fill = SceneEdit::Fill {
            layer: layer_name.clone(),
            cell: start_coord.into(),
            tile: self.selected_tile_id,
        };
        self.guard_layers_writable(std::slice::from_ref(&fill))?;
        let Some(layer) = self.doc.layer(&layer_name) else {
            return Err(SceneSdkError::UnknownLayer(layer_name));
        };
        // A fill whose start already holds the tile records nothing, as a transaction skips it.
        let count = engine_scene::flood_fill_cells(layer, start_coord, self.selected_tile_id).len();
        if count == 0 {
            return Ok(0);
        }
        fill.execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )?;
        self.last_error_banner = None;
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("Flood-filled {count} tiles on '{layer_name}'."),
        );
        Ok(count)
    }

    /// The prefabs the Place browser lists, as `(id, name, category)`: every registered prefab,
    /// or those in `place_category_filter` when it is not `"All"`.
    pub fn place_listed_prefabs(&self) -> Vec<(String, String, String)> {
        self.prefabs
            .iter()
            .filter(|pr| {
                self.place_category_filter == "All" || pr.category == self.place_category_filter
            })
            .filter(|pr| self.place_offers_starter || !engine_scene::starter::is_starter_prefab(pr))
            .filter(|pr| pr.require_space(document_space(&self.doc)).is_ok())
            .map(|pr| {
                (
                    pr.prefab_id.clone(),
                    pr.display_name.clone(),
                    pr.category.clone(),
                )
            })
            .collect()
    }

    /// Places `prefab_id` where the view looks: at the cell cursor of a 2D map, or on the ground
    /// under the 3D view's focus.
    pub fn place_prefab_in_view(
        &mut self,
        prefab_id: &str,
    ) -> Result<SceneEntityId, SceneSdkError> {
        if document_space(&self.doc) == Space::ThreeD {
            return self.place_prefab_on_ground(prefab_id, self.ground_in_view());
        }
        self.place_prefab_at(prefab_id, self.cursor_cell_center())
    }

    /// The point of the ground (`y` 0) under the 3D view's focus, as X and Z.
    pub(crate) fn ground_in_view(&self) -> [f64; 2] {
        let [x, _, z] = self.rig_3d().focus_m;
        [x, z]
    }

    /// Places `prefab_id` in a 3D map at X and Z on the ground (to the gizmo's step if
    /// `snap_to_grid`) and selects it.
    pub fn place_prefab_on_ground(
        &mut self,
        prefab_id: &str,
        ground: [f64; 2],
    ) -> Result<SceneEntityId, SceneSdkError> {
        self.spawn_3d(
            "Place Prefab",
            [ground[0], 0.0, ground[1]],
            None,
            Some(prefab_id.to_owned()),
            BTreeMap::new(),
        )
    }

    /// Adds an object holding `component` and its defaults, called `name`, to a 3D map `height`
    /// metres above the ground under the view's focus, and selects it. MCP's `entity.spawn` adds the same.
    pub fn add_object_3d(
        &mut self,
        name: &str,
        component: Option<&str>,
        height: f64,
    ) -> Result<SceneEntityId, SceneSdkError> {
        let components = component
            .map(|id| (id.to_owned(), json!({})))
            .into_iter()
            .collect();
        let [x, z] = self.ground_in_view();
        self.spawn_3d(
            "Add object",
            [x, height, z],
            Some(name.to_owned()),
            None,
            components,
        )
    }

    fn spawn_3d(
        &mut self,
        action: &str,
        [x, y, z]: [f64; 3],
        name: Option<String>,
        prefab: Option<String>,
        components: BTreeMap<String, Value>,
    ) -> Result<SceneEntityId, SceneSdkError> {
        self.guard_map_edit(action)?;
        let step = SNAP_TRANSLATE_3D_M;
        let [x, z] = [x, z].map(|v| {
            if self.snap_to_grid {
                (v / step).round() * step
            } else {
                v
            }
        });
        // Rounding to f32, which a transform stores; the edit refuses one out of range.
        #[allow(clippy::cast_possible_truncation)]
        let position = [x as f32, y as f32, z as f32];
        let id = self.doc.next_placement_id()?;
        SceneEdit::SpawnEntity {
            position: position.into(),
            name,
            prefab,
            components,
        }
        .execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )?;
        self.secondary_selection.clear();
        self.selected_entity = Some(id);
        self.last_error_banner = None;
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("{action}: entity #{} at ({x:.2}, {y:.2}, {z:.2}) m.", id.0),
        );
        Ok(id)
    }

    /// Gives `entity`'s mesh the model file `path`: the file and the shape that uses it, as one
    /// undoable step.
    pub fn use_model(&mut self, entity: SceneEntityId, path: &str) -> Result<(), SceneSdkError> {
        self.guard_map_edit("Choose model")?;
        let set = |field: &str, value: &str| SceneEdit::Set {
            entity,
            component: engine_scene::scene3d::MESH.into(),
            field: field.into(),
            value: json!(value),
        };
        engine_scene::command_bus::SceneTransaction {
            expected_revision: self.undo.revision(),
            label: "Choose model",
            edits: &[set("glb", path), set("source", "glb")],
        }
        .run(
            &mut self.doc,
            &mut self.undo,
            &self.registry,
            &self.prefabs,
            false,
        )
        .map_err(|error| SceneSdkError::Io(error.to_string()))?;
        self.last_error_banner = None;
        self.refresh_validation();
        Ok(())
    }

    /// The project's `.glb` models, in path order.
    pub fn project_models(&self) -> Vec<String> {
        self.files
            .entries
            .iter()
            .filter(|(_, entry)| {
                !entry.is_missing
                    && entry.kind == engine_scene::project_files::ProjectItemKind::Model3d
            })
            .map(|(path, _)| path.clone())
            .collect()
    }

    /// Places an instance of `prefab_id` at `world_pos` of a 2D map (grid-snapped if
    /// `snap_to_grid`), selects it, and records the reversible `PlaceEntityCommand` on `UndoStack`.
    pub fn place_prefab_at(
        &mut self,
        prefab_id: &str,
        world_pos: Vec2,
    ) -> Result<SceneEntityId, SceneSdkError> {
        self.guard_map_edit("Place Prefab")?;
        let snapped = self.snap_world_pos(world_pos);
        // The ID the placement takes, read from the map without changing it.
        let id = self.doc.next_placement_id()?;
        // The serializable edit MCP's `transaction_apply` runs as `entity.spawn`.
        SceneEdit::SpawnEntity {
            position: [snapped.x, snapped.y].into(),
            name: None,
            prefab: Some(prefab_id.to_owned()),
            components: BTreeMap::new(),
        }
        .execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )?;

        self.secondary_selection.clear();

        self.selected_entity = Some(id);
        self.last_error_banner = None;
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!(
                "Placed prefab `{prefab_id}` as entity #{} at ({:.0}, {:.0}).",
                id.0, snapped.x, snapped.y
            ),
        );
        Ok(id)
    }

    /// Moves `entity_id` to `world_pos` (grid-snapped if `snap_to_grid`), coalescing drag frames via `drag_group`.
    pub fn move_entity_to(
        &mut self,
        entity_id: SceneEntityId,
        world_pos: Vec2,
        drag_group: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        self.guard_map_edit("Move Entity")?;
        let snapped = self.snap_world_pos(world_pos);
        if !self.secondary_selection.is_empty() && self.selected_entities().contains(&entity_id) {
            let current = extract_xy(&self.resolve_effective_components(entity_id)?);
            return self.edit_selection(Some(snapped - current), drag_group);
        }
        // The serializable edit MCP's `transaction_apply` runs as `component.set`.
        SceneEdit::Set {
            entity: entity_id,
            component: "engine.transform".into(),
            field: "xy".into(),
            value: json!([snapped.x, snapped.y]),
        }
        .execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            drag_group,
        )?;
        self.last_error_banner = None;
        self.refresh_validation();
        Ok(())
    }

    /// Resolves effective components for `entity_id`, overlaying temporary Play-mode Inspector tweaks
    /// when `self.pie` is active (without ever mutating `self.doc`).
    pub fn resolve_effective_components(
        &self,
        entity_id: SceneEntityId,
    ) -> Result<BTreeMap<String, Value>, SceneSdkError> {
        let rec = self
            .doc
            .entity(entity_id)
            .ok_or(SceneSdkError::UnknownEntity(entity_id.0))?;
        let space = document_space(&self.doc);
        let mut resolved = rec.resolve_components_in(space, &self.registry, &self.prefabs)?;
        if let Some(pie) = &self.pie
            && let Some(ent_map) = pie.temp_overrides.get(&entity_id)
        {
            for (comp_id, patch) in ent_map {
                let dst = resolved
                    .entry(comp_id.clone())
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if let (Some(d_obj), Some(p_obj)) = (dst.as_object_mut(), patch.as_object()) {
                    for (k, v) in p_obj {
                        d_obj.insert(k.clone(), v.clone());
                    }
                }
            }
        }
        Ok(resolved)
    }

    /// Edits `(component_id, field_name)` on `entity_id` via `SetPropertyCommand` (`UndoStack` + validation).
    ///
    /// When Play-In-Editor (`self.pie`) is active, validated Inspector tweaks are applied **temporarily**
    /// to the isolated preview `World` (`editor-sdk-v1` §3), showing a `'Play Mode (Temporary)'` notice
    /// and discarding cleanly on `stop_play()` so `self.doc` and `self.undo` remain 100% untouched!
    pub fn set_entity_property(
        &mut self,
        entity_id: SceneEntityId,
        component_id: &str,
        field_name: &str,
        new_value: Value,
        drag_group: Option<u64>,
    ) -> Result<(), SceneSdkError> {
        if self.pie.is_some() {
            let space = document_space(&self.doc);
            // A creation-only field is as fixed in Play as on the map.
            let policy = self.registry.get(component_id).map_or(Ok(()), |desc| {
                let stored = self
                    .doc
                    .entity(entity_id)
                    .and_then(|rec| rec.components.get(component_id));
                desc.check_set(space, field_name, stored, &new_value)
            });
            if let Err(err) = policy.and_then(|()| {
                self.registry
                    .validate_property_in(space, component_id, field_name, &new_value)
            }) {
                let msg = err.to_string();
                self.last_error_banner = Some(msg.clone());
                self.log(LogLevel::Error, format!("Rejected invalid edit: {msg}"));
                return Err(err);
            }
            let rec = self
                .doc
                .entity(entity_id)
                .ok_or(SceneSdkError::UnknownEntity(entity_id.0))?;
            let mut merged_comps =
                rec.resolve_components_in(space, &self.registry, &self.prefabs)?;
            let Some(desc) = self.registry.get(component_id).copied() else {
                return Err(SceneSdkError::UnknownComponent(component_id.to_owned()));
            };

            #[cfg(not(target_family = "wasm"))]
            if space == Space::TwoD
                && component_id == engine_scene::sprite_source::COMPONENT
                && self.game_projection() == GridProjection::Isometric2to1
            {
                diamond_sprites::change_source(self, entity_id, field_name, &new_value)?;
            }
            #[cfg(not(target_family = "wasm"))]
            if space == Space::TwoD
                && component_id == engine_scene::particles::COMPONENT
                && field_name == "image"
                && self.game_projection() == GridProjection::Isometric2to1
                && let Some(file) = new_value.as_str()
            {
                let root = self.validation_root();
                if let Some(pie) = &mut self.pie {
                    particles::register_image(
                        &mut pie.session.app.resources,
                        root.as_deref(),
                        entity_id,
                        file,
                    )?;
                }
            }
            let mut merged_preview = merged_comps.clone();
            if let Some(pie) = &self.pie {
                if let Some(existing) = pie.temp_overrides.get(&entity_id) {
                    for (cid, patch) in existing {
                        let dst = merged_preview.entry(cid.clone()).or_insert_with(|| {
                            self.registry
                                .get(cid)
                                .map_or_else(|| json!({}), |other| other.default_for(space))
                        });
                        if let (Some(d), Some(p)) = (dst.as_object_mut(), patch.as_object()) {
                            for (k, v) in p {
                                d.insert(k.clone(), v.clone());
                            }
                        }
                    }
                }
            }
            {
                let dst = merged_preview
                    .entry(component_id.to_owned())
                    .or_insert_with(|| desc.default_for(space));
                if let Some(d) = dst.as_object_mut() {
                    d.insert(field_name.to_owned(), new_value.clone());
                }
            }
            if let Some(comp_json) = merged_preview.get(component_id)
                && let Err(err) = desc.validate_resolved_object_in(space, comp_json)
            {
                let msg = err.to_string();
                self.last_error_banner = Some(msg.clone());
                self.log(LogLevel::Error, format!("Rejected invalid edit: {msg}"));
                return Err(err);
            }
            if let Some(pie) = &mut self.pie {
                let ent_overrides = pie.temp_overrides.entry(entity_id).or_default();
                let comp_patch = ent_overrides
                    .entry(component_id.to_owned())
                    .or_insert_with(|| Value::Object(serde_json::Map::new()));
                if let Some(obj) = comp_patch.as_object_mut() {
                    obj.insert(field_name.to_owned(), new_value.clone());
                }
                for (cid, patch) in ent_overrides.iter() {
                    let dst = merged_comps.entry(cid.clone()).or_insert_with(|| {
                        // Each under its own defaults, not the edited component's.
                        self.registry
                            .get(cid)
                            .map_or_else(|| json!({}), |other| other.default_for(space))
                    });
                    if let (Some(d), Some(p)) = (dst.as_object_mut(), patch.as_object()) {
                        for (k, v) in p {
                            d.insert(k.clone(), v.clone());
                        }
                    }
                }
                if let Some(&live_ecs) = pie.session.map.scene_to_ecs.get(&entity_id)
                    && let Some(comp_json) = merged_comps.get(component_id)
                {
                    let applied =
                        (desc.apply_to_entity)(pie.session.world_mut(), live_ecs, comp_json);
                    #[cfg(not(target_family = "wasm"))]
                    if space == Space::TwoD && applied.is_ok() && component_id == "engine.transform"
                    {
                        diamond_sprites::apply_density(pie.session.world(), live_ecs);
                    }
                    if space == Space::ThreeD && applied.is_ok() {
                        if matches!(component_id, "engine.transform" | "engine.linear_motion3d") {
                            let _ = pie
                                .session
                                .world_mut()
                                .remove_one::<engine_scene::LinearMotion3d>(live_ecs);
                            let _ = engine_scene::bind_authored_motions_3d(pie.session.world_mut());
                        }
                        let _ = engine_ecs::propagate_hierarchy_3d(
                            pie.session.world_mut(),
                            engine_mesh::MAX_HIERARCHY_DEPTH_3D,
                        );
                    }
                    #[cfg(target_family = "wasm")]
                    let _ = applied;
                }
                pie.temp_tweak_count += 1;
                pie.discarded_edit_notice = Some(
                    "Play Mode (Temporary) — Inspector tweaks apply to live preview only and are discarded on Stop."
                        .to_owned(),
                );
            }
            self.last_error_banner = None;
            return Ok(());
        }

        #[cfg(not(target_family = "wasm"))]
        self.check_active_lease(None, false)?;
        let edit = SceneEdit::Set {
            entity: entity_id,
            component: component_id.to_owned(),
            field: field_name.to_owned(),
            value: new_value,
        };
        match edit.execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            drag_group,
        ) {
            Ok(()) => {
                self.last_error_banner = None;
                self.refresh_validation();
                Ok(())
            }
            // Not invalid: another actor changed it during the edit; the frame says so once.
            Err(err @ SceneSdkError::ChangedDuringGesture { .. }) => Err(err),
            Err(err) => {
                let msg = err.to_string();
                self.last_error_banner = Some(msg.clone());
                self.log(LogLevel::Error, format!("Rejected invalid edit: {msg}"));
                Err(err)
            }
        }
    }

    /// Whether "Use / in asset paths" would rewrite anything in the open map.
    #[must_use]
    pub fn can_use_slash_in_asset_paths(&self) -> bool {
        !engine_scene::asset_paths::plan(&self.doc, &self.registry, &self.prefabs)
            .fixes
            .is_empty()
    }

    /// "Use / in asset paths": the shared `asset_paths.use_slash` command on the open map as one
    /// undoable entry, as MCP's `transaction_apply` runs it. Returns how many paths it rewrote;
    /// paths it cannot change stay in the Problems list.
    pub fn use_slash_in_asset_paths(&mut self) -> Result<usize, String> {
        self.guard_map_edit(engine_scene::asset_paths::LABEL)
            .map_err(|e| e.to_string())?;
        let edits = [SceneEdit::UseSlashInAssetPaths {}];
        let transaction = engine_scene::command_bus::SceneTransaction {
            expected_revision: self.undo.revision(),
            label: engine_scene::asset_paths::LABEL,
            edits: &edits,
        };
        let changes = transaction
            .run(
                &mut self.doc,
                &mut self.undo,
                &self.registry,
                &self.prefabs,
                false,
            )
            .map_err(|e| match e {
                engine_scene::command_bus::TransactionError::InvalidEdit { source, .. } => {
                    source.to_string()
                }
                other => other.to_string(),
            })?;
        let fixed = changes
            .first()
            .and_then(|c| c.before.as_ref())
            .and_then(|plan| plan["fixes"].as_array())
            .map_or(0, Vec::len);
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("Use / in asset paths: rewrote {fixed} path(s)."),
        );
        Ok(fixed)
    }

    /// Edits optional document metadata through the same command bus as MCP.
    pub fn set_scene_property(
        &mut self,
        field: &str,
        value: Option<Value>,
    ) -> Result<(), SceneSdkError> {
        self.guard_map_edit("Edit scene property")?;
        let edit = match value {
            Some(value) => SceneEdit::SetSceneProperty {
                field: field.to_owned(),
                value,
            },
            None => SceneEdit::RemoveSceneProperty {
                field: field.to_owned(),
            },
        };
        edit.execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )?;
        self.refresh_validation();
        Ok(())
    }

    /// Resets `(component_id, field_name)` on `entity_id` to its prefab default (or `FieldSpec::default_value`).
    pub fn reset_property_to_default(
        &mut self,
        entity_id: SceneEntityId,
        component_id: &str,
        field_name: &str,
    ) -> Result<(), SceneSdkError> {
        let prefab_default = self
            .doc
            .entity(entity_id)
            .and_then(|r| r.prefab.as_deref())
            .and_then(|pid| self.prefabs.get(pid))
            .and_then(|p| p.components.get(component_id))
            .and_then(|c| c.get(field_name))
            .cloned();

        let fallback = self
            .registry
            .get(component_id)
            .and_then(|d| d.field(field_name))
            .map(|f| (f.default_value)())
            .ok_or_else(|| SceneSdkError::UnknownField {
                component: component_id.to_owned(),
                field: field_name.to_owned(),
            })?;

        let target_val = prefab_default.unwrap_or(fallback);
        self.set_entity_property(entity_id, component_id, field_name, target_val, None)
    }

    /// Deletes the currently selected entity through `DeleteEntityCommand`.
    pub fn delete_selected_entity(&mut self) -> Result<Option<SceneEntityId>, SceneSdkError> {
        self.guard_map_edit("Delete Entity")?;
        let Some(id) = self.selected_entity else {
            return Ok(None);
        };
        if !self.secondary_selection.is_empty() {
            self.edit_selection(None, None)?;
            self.select_entity(None, false);
            return Ok(Some(id));
        }
        // The serializable edit MCP's `transaction_apply` runs as `entity.delete`.
        SceneEdit::DeleteEntity { entity: id }.execute(
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )?;
        self.secondary_selection.clear();
        self.selected_entity = None;
        self.refresh_validation();
        self.log(LogLevel::Info, format!("Deleted entity #{}.", id.0));
        Ok(Some(id))
    }

    /// The browser-only headless state does not have access to imported art.
    #[cfg(target_family = "wasm")]
    pub fn pick_entity_at(&self, world_pos: Vec2) -> Option<SceneEntityId> {
        let ts = self.doc.tile_size.max(1) as f32;
        let mut best: Option<(SceneEntityId, f32)> = None;
        for (&id, rec) in &self.doc.entities {
            let Ok(resolved) = rec.resolve_components(&self.registry, &self.prefabs) else {
                continue;
            };
            let pos = extract_xy(&resolved);
            let center = pos + Vec2::splat(ts * 0.5);
            let dist = center.distance(world_pos);
            if dist <= ts * 0.72 && best.is_none_or(|(_, b)| dist < b) {
                best = Some((id, dist));
            }
        }
        best.map(|(id, _)| id)
    }

    // A wide split renders the map as the main surface even when the selected
    // document (and therefore Save's target) is the script beside it.
    fn script_history_active(&self) -> bool {
        self.scripts.surface == WorkspaceSurface::Script
            || (self.pie.is_none()
                && self.files.split_script_beside_map
                && matches!(
                    self.files.open_tabs.get(self.files.active_tab),
                    Some(OpenTabKind::Script { .. })
                ))
    }

    fn history_script(&self) -> Option<&ScriptDocument> {
        let doc = self.scripts.active_doc()?;
        if let Some(OpenTabKind::Script { rel_path }) =
            self.files.open_tabs.get(self.files.active_tab)
            && rel_path != &doc.asset_path
        {
            return None;
        }
        Some(doc)
    }

    /// The first-five-minutes checklist, after counting what each open map's history recorded
    /// since it was last read: a person's edits in Studio and an agent's over MCP are entries
    /// in the same histories, so both count the same way ([`engine_scene::first_steps`]).
    pub fn first_steps(&mut self) -> &FirstSteps {
        self.first_steps.observe(&self.undo, &self.doc);
        for map in self.parked_maps.values() {
            self.first_steps.observe(&map.undo, &map.doc);
        }
        &self.first_steps
    }

    /// Whether the active document is the map, whose history the Undo History panel lists
    /// entry by entry.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn map_history_active(&self) -> bool {
        !self.script_history_active()
            && !matches!(
                self.files.open_tabs.get(self.files.active_tab),
                Some(OpenTabKind::AssetPreview { .. })
            )
    }
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn document_history_counts(&self) -> (usize, usize) {
        if self.script_history_active() {
            return self
                .history_script()
                .map_or((0, 0), |doc| (doc.undo_len(), doc.redo_len()));
        }
        if let Some(OpenTabKind::AssetPreview { rel_path, .. }) =
            self.files.open_tabs.get(self.files.active_tab)
        {
            if let Some(d) = self.prefab_drafts.get(rel_path) {
                return d.history();
            }
            return self
                .loop_drafts
                .get(rel_path)
                .map_or((0, 0), |d| d.history());
        }
        (self.undo.undo_len(), self.undo.redo_len())
    }
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn document_history_labels(&self) -> Vec<&str> {
        if self.script_history_active() {
            return vec!["Edit script"; self.document_history_counts().0];
        }
        if let Some(OpenTabKind::AssetPreview { rel_path, .. }) =
            self.files.open_tabs.get(self.files.active_tab)
        {
            let label = if self.prefab_drafts.contains(rel_path) {
                "Edit prefab"
            } else {
                "Edit loop points"
            };
            return vec![label; self.document_history_counts().0];
        }
        self.undo.history_labels()
    }
    /// Undoes Studio's own newest map entry (`Ctrl+Z`), not an agent's that came later
    /// (ADR-0014 (g)). When a later entry builds on it, nothing changes yet: the step is held
    /// as [`Self::history_prompt`] for the user to confirm with what goes with it.
    pub fn undo(&mut self) -> Result<Option<String>, SceneSdkError> {
        self.guard_not_playing("Undo")?;
        if let Some(step) = self.prefab_history_step(engine_scene::drafts::PrefabOp::Undo) {
            return Ok(step);
        }
        if let Some(OpenTabKind::AssetPreview { rel_path, .. }) =
            self.files.open_tabs.get(self.files.active_tab)
        {
            #[cfg(not(target_family = "wasm"))]
            return Ok(self.loop_drafts.get_mut(rel_path).and_then(|d| d.undo()));
            #[cfg(target_family = "wasm")]
            {
                let _ = rel_path;
                return Ok(None);
            }
        }
        let Some(id) = self.undo.newest_undo_by(engine_scene::actor::STUDIO) else {
            self.nothing_of_yours(self.undo.undo_len(), "undo");
            return Ok(None);
        };
        self.own_history_step(id, true)
    }

    /// Ctrl+Z or Ctrl+Y on Studio's own map entry `id`: done at once when nothing else must go
    /// with it, otherwise held as [`Self::history_prompt`].
    fn own_history_step(&mut self, id: u64, undo: bool) -> Result<Option<String>, SceneSdkError> {
        let result = if undo {
            self.undo_map_entry(id, false)
        } else {
            self.redo_map_entry(id, false)
        };
        match result {
            Ok(labels) => {
                self.history_prompt = None;
                Ok(labels.into_iter().next())
            }
            Err(engine_scene::HistoryRefusal::Dependents { id, dependents }) => {
                self.history_prompt = Some(HistoryPrompt {
                    undo,
                    entry: id,
                    with: dependents,
                });
                Ok(None)
            }
            Err(engine_scene::HistoryRefusal::Failed(e)) => Err(e),
            Err(e @ engine_scene::HistoryRefusal::NotFound { .. }) => {
                Err(SceneSdkError::Io(e.to_string()))
            }
        }
    }

    /// Says why Ctrl+Z or Ctrl+Y did nothing while the map's history holds `others` entries,
    /// none of them Studio's.
    fn nothing_of_yours(&mut self, others: usize, verb: &str) {
        if others > 0 {
            let words = format!(
                "Nothing of yours to {verb}. The Undo History panel lists every entry, an agent's too."
            );
            self.log(LogLevel::Info, words.clone());
            self.last_error_banner = Some(words);
        }
    }

    /// Undoes map history entry `id` from the Undo History panel (ADR-0014 (g)): any entry, not
    /// only the newest, unless later entries build on it; with `cascade` those are undone too,
    /// newest first, as one change. The same `UndoStack::undo_entry` MCP's `undo` runs.
    ///
    /// # Errors
    /// Refused during Play, or as [`engine_scene::HistoryRefusal`] says; nothing changes.
    pub fn undo_map_entry(
        &mut self,
        id: u64,
        cascade: bool,
    ) -> Result<Vec<String>, engine_scene::HistoryRefusal> {
        self.guard_map_edit("Undo")
            .map_err(engine_scene::HistoryRefusal::Failed)?;
        let labels =
            self.undo
                .undo_entry(id, cascade, &mut self.doc, &self.registry, &self.prefabs)?;
        self.after_map_history_step(&labels, "Undo");
        Ok(labels)
    }

    /// Redoes map history entry `id` from the Undo History panel, with what it builds on when
    /// `cascade`; the same `UndoStack::redo_entry` MCP's `redo` runs.
    ///
    /// # Errors
    /// Refused during Play, or as [`engine_scene::HistoryRefusal`] says; nothing changes.
    pub fn redo_map_entry(
        &mut self,
        id: u64,
        cascade: bool,
    ) -> Result<Vec<String>, engine_scene::HistoryRefusal> {
        self.guard_map_edit("Redo")
            .map_err(engine_scene::HistoryRefusal::Failed)?;
        let labels =
            self.undo
                .redo_entry(id, cascade, &mut self.doc, &self.registry, &self.prefabs)?;
        self.after_map_history_step(&labels, "Redo");
        Ok(labels)
    }

    /// The Undo History panel's Undo or Redo on map entry `id`: done at once when nothing else
    /// must go with it, otherwise held as [`Self::history_prompt`] for the user to confirm.
    /// Other refusals are shown in the error banner.
    pub fn request_map_history_step(&mut self, id: u64, undo: bool) {
        let result = if undo {
            self.undo_map_entry(id, false)
        } else {
            self.redo_map_entry(id, false)
        };
        match result {
            Ok(_) => self.history_prompt = None,
            Err(engine_scene::HistoryRefusal::Dependents { id, dependents }) => {
                self.history_prompt = Some(HistoryPrompt {
                    undo,
                    entry: id,
                    with: dependents,
                });
            }
            Err(e) => {
                self.history_prompt = None;
                self.last_error_banner = Some(e.to_string());
                self.log(LogLevel::Warn, e.to_string());
            }
        }
    }

    /// Confirms [`Self::history_prompt`]: the step and the entries it needs, as one change.
    /// Only the entries shown go: if the history changed since the prompt and the step now
    /// needs others, it asks again with those instead; if it needs none, the step goes alone.
    pub fn confirm_history_prompt(&mut self) {
        let Some(prompt) = self.history_prompt.take() else {
            return;
        };
        self.request_map_history_step(prompt.entry, prompt.undo);
        if let Some(again) = &self.history_prompt
            && again.with == prompt.with
        {
            self.history_prompt = None;
            let result = if prompt.undo {
                self.undo_map_entry(prompt.entry, true)
            } else {
                self.redo_map_entry(prompt.entry, true)
            };
            if let Err(e) = result {
                self.last_error_banner = Some(e.to_string());
                self.log(LogLevel::Warn, e.to_string());
            }
        }
    }

    /// Drops [`Self::history_prompt`] once the history it describes has changed: its entry or
    /// one it named is no longer where it was (undone, redone, or another map opened).
    pub fn drop_stale_history_prompt(&mut self) {
        let Some(prompt) = &self.history_prompt else {
            return;
        };
        let list = if prompt.undo {
            self.undo.summaries()
        } else {
            self.undo.redo_summaries()
        };
        let here = |id: u64| list.iter().any(|e| e.id == id);
        if !here(prompt.entry) || !prompt.with.iter().all(|e| here(e.id)) {
            self.history_prompt = None;
        }
    }

    /// The map's live and undone history entries for the Undo History panel, newest first:
    /// ID, actor and label.
    pub fn map_history_rows(&self) -> (Vec<engine_scene::EntryRef>, Vec<engine_scene::EntryRef>) {
        let mut live = self.undo.summaries();
        live.reverse();
        let mut undone = self.undo.redo_summaries();
        undone.reverse();
        (live, undone)
    }

    /// What follows any undo or redo on the map: a recovered map is adopted again, a selection
    /// that no longer exists is cleared, and validation and the log catch up.
    fn after_map_history_step(&mut self, labels: &[String], verb: &str) {
        #[cfg(not(target_family = "wasm"))]
        if labels
            .iter()
            .any(|l| l == engine_scene::RecoverMapCommand::LABEL)
        {
            self.adopt_replaced_map();
        }
        if let Some(sel) = self.selected_entity
            && !self.doc.entities.contains_key(&sel)
        {
            self.secondary_selection.clear();
            self.selected_entity = None;
        }
        self.last_error_banner = None;
        self.refresh_validation();
        for label in labels {
            self.log(LogLevel::Info, format!("{verb}: {label}"));
        }
    }

    /// Redoes Studio's own most recently undone map entry (`Ctrl+Y`, `Ctrl+Shift+Z`), as
    /// [`Self::undo`] does.
    pub fn redo(&mut self) -> Result<Option<String>, SceneSdkError> {
        self.guard_not_playing("Redo")?;
        if let Some(step) = self.prefab_history_step(engine_scene::drafts::PrefabOp::Redo) {
            return Ok(step);
        }
        if let Some(OpenTabKind::AssetPreview { rel_path, .. }) =
            self.files.open_tabs.get(self.files.active_tab)
        {
            #[cfg(not(target_family = "wasm"))]
            return Ok(self.loop_drafts.get_mut(rel_path).and_then(|d| d.redo()));
            #[cfg(target_family = "wasm")]
            {
                let _ = rel_path;
                return Ok(None);
            }
        }
        let Some(id) = self.undo.newest_redo_by(engine_scene::actor::STUDIO) else {
            self.nothing_of_yours(self.undo.redo_len(), "redo");
            return Ok(None);
        };
        self.own_history_step(id, false)
    }

    /// Saves `self.doc` to `self.scene_path` (`Ctrl+S`), marking `UndoStack` clean.
    #[cfg(not(target_family = "wasm"))]
    pub fn save_scene(&mut self) -> Result<PathBuf, SceneSdkError> {
        if !Self::path_has_storage_root(self.files.project_root.as_deref(), &self.scene_path) {
            let err = SceneSdkError::Io(
                "Create or open a project folder before saving this map.".to_owned(),
            );
            self.last_error_banner = Some(err.to_string());
            return Err(err);
        }
        let path = self.scene_path.clone();
        self.save_scene_to(&path)?;
        Ok(self.scene_path.clone())
    }

    /// Saves `self.doc` to `path` (`*.scene.json`), clearing `.autosave.json` and marking `UndoStack` clean.
    /// On failure, surfaces `last_error_banner` and keeps any open `SaveSceneAs` modal open (`#195`)!
    #[cfg(not(target_family = "wasm"))]
    pub fn save_scene_to(&mut self, path: &Path) -> Result<(), SceneSdkError> {
        let resolved = self
            .resolve_user_scene_path(path)
            .inspect_err(|err| self.last_error_banner = Some(err.to_string()))?;
        let path = resolved.as_path();
        if !Self::path_has_storage_root(self.files.project_root.as_deref(), path) {
            let err = SceneSdkError::Io(
                "Create or open a project folder before saving this map.".to_owned(),
            );
            self.last_error_banner = Some(err.to_string());
            return Err(err);
        }
        // Spelled before the write, with the folders it makes judged as they will resolve.
        let spelled = self.save_as_spelling(path);
        self.check_active_lease(Some(&spelled), false)?;
        let target = self.scene_read_root(&spelled);
        let read = self.checked_project_read(&target)?;
        if let Err(err) = self.ensure_map_target_available(&spelled) {
            self.last_error_banner = Some(err.to_string());
            return Err(err);
        }
        self.apply_map_animators()
            .inspect_err(|err| self.last_error_banner = Some(err.to_string()))?;
        let old_path = self.current_map_path();
        // The project the held scripts belong to, as Save on a script's tab finds it; the map's
        // scripts are its own when they go to the same folder, however the path spells it.
        let held_root = self
            .files
            .project_root
            .clone()
            .unwrap_or_else(|| ScriptWorkspaceState::project_root_for_scene(&self.scene_path));
        if let Err((err, recovery_digest)) =
            self.known_maps.save_reporting_recovery(&self.doc, path)
        {
            if (path == self.scene_path || spelled == self.scene_path)
                && let Some(digest) = recovery_digest
            {
                self.autosave_owned = Some(digest);
                self.accepted_recovery = None;
            }
            let msg = format!("Failed to save `{}`: {err}", path.display());
            self.last_error_banner = Some(msg.clone());
            self.log(LogLevel::Error, msg);
            return Err(err);
        }
        // The map writer can create a fresh Save As folder. Pin it now, before
        // saving scripts and retaining it as the target of future autosaves.
        let read = match read {
            None => {
                Some(engine_upgrade::fs::project_read(&target).map_err(|error| {
                    let msg = format!(
                        "Wrote `{}`, but could not open its folder. The original drafts remain open. {error}",
                        path.display()
                    );
                    self.last_error_banner = Some(msg.clone());
                    self.log(LogLevel::Error, msg.clone());
                    SceneSdkError::Io(msg)
                })?)
            }
            read => read,
        };
        let referenced_scripts = self.referenced_scripts(&self.doc);
        let project_root = self
            .files
            .project_root
            .as_ref()
            .filter(|root| path.starts_with(root))
            .cloned()
            .unwrap_or_else(|| ScriptWorkspaceState::project_root_for_scene(path));
        // With no project open, the scripts follow the map to the folder it is saved in.
        let scripts = self.scripts.save_all_drafts_under(
            &project_root,
            &referenced_scripts,
            same_folder(&project_root, &held_root),
            self.files.project_root.is_none(),
        );
        // The map is on disk whatever its scripts' saves did.
        if self.files.project_root.is_none() {
            self.remember_generation(&target, read.as_ref());
        }
        self.cold_welcome_active = false;
        self.scene_path = spelled;
        let new_path = self.current_map_path();
        let had_old_tab = old_path != new_path
            && self.files.open_tabs.iter().any(
                |tab| matches!(tab, OpenTabKind::MapScene { rel_path } if rel_path == &old_path),
            );
        self.retarget_map_tab(&old_path);
        if had_old_tab {
            self.rename_open_map_tab_returns(&old_path, &new_path);
        }
        self.undo.mark_saved();
        self.autosave_timer_secs = 0.0;
        self.autosave_owned = None;
        self.accepted_recovery = None;
        self.unrooted_autosave_timer_secs = 0.0;
        self.logged_unrooted_autosave_skip = false;
        if let Err(script_err) = scripts {
            self.log(
                LogLevel::Info,
                format!("Saved scene to `{}`.", path.display()),
            );
            self.last_error_banner = Some(script_err.clone());
            self.log(LogLevel::Error, script_err.clone());
            return Err(SceneSdkError::Io(script_err));
        }
        self.modal = None;
        self.last_error_banner = None;
        self.log(
            LogLevel::Info,
            format!("Saved scene to `{}`.", path.display()),
        );
        Ok(())
    }

    /// Loads a `SceneDocument` from `path`, replacing the active scene only if parsing succeeds!
    /// On failure, preserves the existing authoring `SceneDocument` untouched.
    #[cfg(not(target_family = "wasm"))]
    pub fn open_scene_from(&mut self, path: &Path) -> Result<(), SceneSdkError> {
        self.open_scene_with_decision(path, false)
    }

    #[cfg(not(target_family = "wasm"))]
    fn open_scene_with_decision(
        &mut self,
        path: &Path,
        discard_edits: bool,
    ) -> Result<(), SceneSdkError> {
        let resolved = self
            .resolve_user_scene_path(path)
            .inspect_err(|err| self.last_error_banner = Some(err.to_string()))?;
        let path = resolved.as_path();
        let root = self.scene_read_root(path);
        let read = self.checked_project_read(&root)?;
        engine_scene::project::refuse_newer_project(&root)
            .inspect_err(|err| self.last_error_banner = Some(err.to_string()))?;
        self.load_scene(path, discard_edits)?;
        self.remember_generation(&root, read.as_ref());
        self.dismiss_upgrade_recovery();
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn remember_generation(&mut self, root: &Path, read: Option<&engine_upgrade::fs::ProjectRead>) {
        self.loaded_generation = read.map(|r| (root.to_owned(), r.generation().to_owned()));
    }

    #[cfg(not(target_family = "wasm"))]
    fn generation_changed(
        &self,
        root: &Path,
        read: Option<&engine_upgrade::fs::ProjectRead>,
    ) -> Result<bool, SceneSdkError> {
        let Some((loaded, generation)) = &self.loaded_generation else {
            return Ok(false);
        };
        if read.is_some_and(|r| r.generation() == generation) || !same_folder(loaded, root) {
            return Ok(false);
        }
        // A new Save As destination can be absent. A folder we already loaded
        // must come back before we can judge its generation or write into it.
        if read.is_none() {
            return Err(SceneSdkError::Io(crate::project_upgrade::missing_project(
                root,
            )));
        }
        Ok(true)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn loaded_generation_id(&self) -> Option<&str> {
        self.loaded_generation.as_ref().map(|(_, id)| id.as_str())
    }

    #[cfg(not(target_family = "wasm"))]
    fn changed_project_error(&self) -> engine_upgrade::fs::UpgradeError {
        let mut error = engine_upgrade::fs::UpgradeError::generation_changed();
        if self.has_any_unsaved_changes() {
            error.hint = "Use Save Scene As in a new folder outside the project to copy the \
                          current map and all edited scripts, even if you can't switch to their \
                          tabs. Undo only applies to the active document. Reopen the project \
                          when clean. To abandon remaining edits, quit Studio and choose Discard."
                .to_owned();
        }
        error
    }

    /// Pin the retained folder without changing the UI. Keep the returned
    /// guard alive through the entire operation, including any writes.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn project_generation_guard_typed(
        &self,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, engine_upgrade::fs::UpgradeError> {
        let Some((root, generation)) = &self.loaded_generation else {
            return Ok(None);
        };
        let root = if root.as_os_str().is_empty() {
            Path::new(".")
        } else {
            root.as_path()
        };
        let read = engine_upgrade::fs::project_read(root)?;
        if generation.as_str() != read.generation() {
            let mut error = self.changed_project_error();
            error.comparison = Some(Box::new(engine_upgrade::Comparison {
                expected: generation.clone(),
                got: read.generation().to_owned(),
            }));
            return Err(error);
        }
        Ok(Some(read))
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn project_generation_guard(
        &self,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, SceneSdkError> {
        self.project_generation_guard_typed().map_err(|error| {
            let root = self
                .loaded_generation
                .as_ref()
                .map_or(Path::new("."), |(path, _)| path.as_path());
            SceneSdkError::Io(format!(
                "{}: {}",
                root.display(),
                crate::project_upgrade::message(error)
            ))
        })
    }

    #[cfg(not(target_family = "wasm"))]
    pub(super) fn quiet_project_read(
        &self,
        root: &Path,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, SceneSdkError> {
        let check_root = if root.as_os_str().is_empty() {
            Path::new(".")
        } else {
            root
        };
        let read = engine_upgrade::fs::project_read_if_present(check_root).map_err(|e| {
            SceneSdkError::Io(format!(
                "{}: {}",
                check_root.display(),
                crate::project_upgrade::message(e)
            ))
        })?;
        if self.generation_changed(root, read.as_ref())? {
            return Err(SceneSdkError::Io(format!(
                "{}: {}",
                root.display(),
                self.changed_project_error()
            )));
        }
        Ok(read)
    }

    #[cfg(not(target_family = "wasm"))]
    fn checked_project_read(
        &mut self,
        root: &Path,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, SceneSdkError> {
        let read = self.project_read(root)?;
        if self
            .generation_changed(root, read.as_ref())
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?
        {
            return Err(self.map_change_error(format!(
                "{}: {}",
                root.display(),
                self.changed_project_error()
            )));
        }
        Ok(read)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn active_project_read(
        &mut self,
    ) -> Result<Option<engine_upgrade::fs::ProjectRead>, SceneSdkError> {
        let Some(root) = self
            .loaded_generation
            .as_ref()
            .map(|(root, _)| root.clone())
        else {
            return Ok(None);
        };
        self.checked_project_read(&root)
    }

    #[cfg(not(target_family = "wasm"))]
    fn scene_read_root(&self, path: &Path) -> PathBuf {
        if let Some(root) = &self.files.project_root
            && path.starts_with(root)
        {
            return root.clone();
        }
        // A crash can leave the manifest absent. Look as far up as the ordinary loose
        // scene resolver, stopping at the first project, including one in recovery.
        let max_ancestors = usize::try_from(crate::MAX_PROJECT_SCAN_DEPTH)
            .unwrap_or(32)
            .saturating_add(2);
        for dir in path.ancestors().skip(1).take(max_ancestors) {
            if dir.join(engine_upgrade::fs::UPGRADE_DIR).is_dir()
                || dir.join(engine_scene::project::MANIFEST).exists()
            {
                return if dir.as_os_str().is_empty() {
                    PathBuf::from(".")
                } else {
                    dir.to_owned()
                };
            }
        }
        ScriptWorkspaceState::project_root_for_scene(path)
    }

    #[cfg(not(target_family = "wasm"))]
    fn load_scene(&mut self, path: &Path, discard_edits: bool) -> Result<(), SceneSdkError> {
        let old_path = self.current_map_path();
        // A map of the current project is held under the project's spelling of its path (one
        // key however its folder is spelled); any other path is held as written.
        let spelled = self.in_project_spelling(path);
        let key = self.written_map_key(&spelled);
        if !discard_edits && self.parked_maps.contains_key(&key) {
            self.activate_map_document(&key)?;
            self.files
                .open_or_focus_tab(OpenTabKind::MapScene { rel_path: key });
            self.scripts.surface = WorkspaceSurface::Map;
            // The open is done, so the dialog or prompt that asked for it closes, as loading a
            // map closes it (`install_loaded_scene`).
            self.modal = None;
            return Ok(());
        }
        if discard_edits
            || self
                .files
                .project_root
                .as_ref()
                .is_some_and(|root| !path.starts_with(root))
        {
            self.check_shared_lease(true)?;
        } else {
            self.check_active_lease(Some(&spelled), true)?;
        }
        let loaded = match self.known_maps.load(path) {
            Ok(d) => d,
            Err(err) => {
                let msg = format!("Failed to open `{}`: {err}", path.display());
                self.last_error_banner = Some(msg.clone());
                self.log(LogLevel::Error, msg);
                return Err(err);
            }
        };
        if discard_edits {
            // The confirmed whole-project discard differs from switching editor tabs.
            self.scripts.discard_dirty_drafts();
            #[cfg(not(target_family = "wasm"))]
            for d in self.loop_drafts.values_mut() {
                d.discard();
            }
            self.prefab_drafts.discard_all();
            self.parked_maps
                .retain(|name, map| name != &key && !map.dirty());
        }
        // A loose scene opened by desktop --scene has no explicit Files project. Its script
        // paths belong to the scene's inferred root, just like an explicitly opened project's.
        let in_current_project = match &self.files.project_root {
            Some(root) => path.starts_with(root),
            None => {
                ScriptWorkspaceState::project_root_for_scene(&self.scene_path)
                    == ScriptWorkspaceState::project_root_for_scene(path)
            }
        };
        if !in_current_project {
            if self.scripts.has_dirty_scripts()
                || self.has_dirty_loops()
                || self.prefab_drafts.any_dirty()
                || self.parked_maps.values().any(MapTabState::dirty)
            {
                return Err(self.map_change_error(
                    "Save or discard edits in the other open documents before changing projects.",
                ));
            }
            self.clear_project_documents();
            // The other project's prefabs start from the built-in pack alone, and Place from its
            // first selection and category, as a fresh session's do; none of this project's
            // stay registered, selected or filtered by.
            // Built as the MCP host builds them (`engine_script::register_authoring`).
            let mut prefabs = PrefabRegistry::new();
            engine_script::register_authoring(&mut self.registry, &mut prefabs);
            self.prefabs = prefabs;
            self.place_offers_starter = engine_scene::project::include_sample_assets(
                &ScriptWorkspaceState::project_root_for_scene(path),
            );
            FRESH_PLACE_PREFAB.clone_into(&mut self.selected_prefab_id);
            FRESH_PLACE_CATEGORY.clone_into(&mut self.place_category_filter);
            self.files = ProjectExplorerState::new_with_sample();
            self.files.open_tabs.clear();
            self.files.entries.retain(|_, entry| {
                !matches!(
                    entry.kind,
                    ProjectItemKind::MapScene | ProjectItemKind::Script
                )
            });
        }
        self.install_loaded_scene(path, loaded);
        self.scene_path = spelled;
        self.retarget_map_tab(&old_path);
        self.files
            .open_or_focus_tab(OpenTabKind::MapScene { rel_path: key });
        self.scripts.surface = WorkspaceSurface::Map;
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn referenced_scripts(&self, doc: &SceneDocument) -> Vec<String> {
        let space = document_space(doc);
        doc.entities
            .values()
            .filter_map(|record| {
                let components = record
                    .resolve_components_in(space, &self.registry, &self.prefabs)
                    .ok()?;
                Some(
                    components
                        .get("patina.behavior")?
                        .get("asset")?
                        .as_str()?
                        .replace('\\', "/"),
                )
            })
            // Only files inside the project are loaded or listed; validation reports the rest.
            .filter(|asset| engine_scene::project_path::validate_rel(asset).is_ok())
            .collect()
    }

    #[cfg(not(target_family = "wasm"))]
    fn load_project_prefabs_under(&mut self, root: &Path) {
        for error in self.prefabs.load_project_prefabs(root) {
            self.log(LogLevel::Warn, error);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn install_loaded_scene(&mut self, path: &Path, loaded: SceneDocument) {
        self.cold_welcome_active = false;
        if self.pie.is_some() {
            self.stop_play();
        }
        let root = self
            .files
            .project_root
            .clone()
            .unwrap_or_else(|| ScriptWorkspaceState::project_root_for_scene(path));
        if let Some(manifest) = self.scripts.load_project_manifest_from(&root)
            && !manifest.name.is_empty()
        {
            self.files.project_name = manifest.name;
        }
        self.load_project_prefabs_under(&root);
        self.doc = loaded;
        let referenced_scripts = self.referenced_scripts(&self.doc);
        self.scripts
            .load_missing_drafts_from(&root, &referenced_scripts);
        for asset in &referenced_scripts {
            // Missing only when Studio holds no copy and the project has no such file, as
            // validation judges it: a file Studio could not load (not UTF-8 text, unreadable)
            // is present, as MCP's `project_files` lists it.
            let held = self.scripts.drafts.documents.contains_key(asset);
            let present = engine_sprite::project_checks::script_present(Some(&root), asset);
            self.files.register_script_entry(asset, !held && !present);
        }
        self.scripts.active_script = referenced_scripts.first().cloned();
        self.scripts.owner_entity = None;
        self.scene_path = path.to_path_buf();
        if Self::path_has_storage_root(self.files.project_root.as_deref(), path) {
            self.unrooted_autosave_timer_secs = 0.0;
            self.logged_unrooted_autosave_skip = false;
        }
        self.play_pair = Default::default();
        self.reset_map_history(true);
        self.secondary_selection.clear();
        self.selected_entity = self.doc.entities.keys().next().copied();
        self.pending_fit_to_map = true;
        self.modal = None;
        self.last_error_banner = None;
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("Opened scene `{}`.", path.display()),
        );
        self.first_steps.note_opened();
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn install_staged_journey_scene(
        &mut self,
        path: &Path,
        staged: SceneDocument,
    ) -> Result<(), SceneSdkError> {
        engine_scene::document::check_map_opens(&staged)?;
        let old_path = self.current_map_path();
        let spelled = self.in_project_spelling(path);
        let key = self.written_map_key(&spelled);
        self.install_loaded_scene(path, staged);
        self.scene_path = spelled;
        self.retarget_map_tab(&old_path);
        self.files
            .open_or_focus_tab(OpenTabKind::MapScene { rel_path: key });
        self.scripts.surface = WorkspaceSurface::Map;
        Ok(())
    }

    /// Whether the open map's crash-recovery `.autosave.json` is offered: there is one, and
    /// recovering it would be accepted ([`StudioState::autosave_recovery`]).
    #[cfg(not(target_family = "wasm"))]
    pub fn has_autosave_recovery(&self) -> bool {
        matches!(self.autosave_recovery(), Some(Ok(())))
    }

    /// The open map's crash-recovery `.autosave.json`: `None` when there is none, `Ok` when
    /// recovering it would be accepted, or else the refusal recovering it gives ("Failed to
    /// recover `…`: …"). It is judged with the read recovery uses
    /// ([`engine_scene::document::map_recovery_offer`]), again whenever the copy on disk changes
    /// (its type, length, time or file), so a copy recovery would refuse is not offered and its
    /// reason stays shown. The copy is never written or removed.
    #[cfg(not(target_family = "wasm"))]
    pub fn autosave_recovery(&self) -> Option<Result<(), String>> {
        if !Self::path_has_storage_root(self.files.project_root.as_deref(), &self.scene_path) {
            return None;
        }
        let copy = engine_scene::document::autosave_path_for(&self.scene_path);
        let space = match self.doc.space() {
            Ok(space) => space,
            Err(err) => return Some(Err(self.recovery_refusal(&err))),
        };
        let stamp = match std::fs::symlink_metadata(&copy) {
            Ok(meta) => Some(RecoveryStamp::of(copy, space, &meta)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return None,
            // Not cached: the read refuses this at once, before opening anything.
            Err(_) => None,
        };
        if let Some((seen, judged)) = self.recovery_offer.borrow().as_ref()
            && stamp.as_ref() == Some(seen)
        {
            return Some(judged.clone());
        }
        let judged = engine_scene::document::map_recovery_offer(&self.scene_path, space)?
            .map_err(|err| self.recovery_refusal(&err));
        if let Some(stamp) = stamp {
            *self.recovery_offer.borrow_mut() = Some((stamp, judged.clone()));
        }
        Some(judged)
    }

    /// What Studio says when the open map's recovery copy cannot be recovered.
    #[cfg(not(target_family = "wasm"))]
    fn recovery_refusal(&self, err: &SceneSdkError) -> String {
        let autosave = engine_scene::document::autosave_path_for(&self.scene_path);
        format!("Failed to recover `{}`: {err}", autosave.display())
    }

    /// Recovers the `<scene>.autosave.json` sidecar into `self.doc` as dirty unsaved state: one
    /// undoable entry ([`engine_scene::RecoverMapCommand`]), so undo brings back the map as it
    /// was.
    #[cfg(not(target_family = "wasm"))]
    pub fn recover_autosave(&mut self) -> Result<(), SceneSdkError> {
        self.check_active_lease(None, false)?;
        let _generation = self.active_project_read()?;
        let recovered = self.read_recovery()?;
        self.install_recovery(recovered)
    }

    #[cfg(not(target_family = "wasm"))]
    fn read_recovery(&mut self) -> Result<(SceneDocument, String), SceneSdkError> {
        // Bounded, and only a regular file: never a folder, a symlink or a FIFO.
        self.doc
            .space()
            .and_then(|space| {
                engine_scene::document::recover_map_with_digest(&self.scene_path, space)
            })
            .inspect_err(|err| {
                let message = self.recovery_refusal(err);
                self.last_error_banner = Some(message.clone());
                self.log(LogLevel::Error, message);
            })
    }

    #[cfg(not(target_family = "wasm"))]
    fn install_recovery(
        &mut self,
        (recovered, sha256): (SceneDocument, String),
    ) -> Result<(), SceneSdkError> {
        if self.pie.is_some() {
            self.stop_play();
        }
        // One entry on the ordinary history: the revision advances, and the map as it was (with
        // its own history) comes back on undo.
        if let Err(err) = self.undo.execute(
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            engine_scene::RecoverMapCommand::new(recovered),
        ) {
            let message = self.recovery_refusal(&err);
            self.last_error_banner = Some(message.clone());
            self.log(LogLevel::Error, message);
            return Err(err);
        }
        self.autosave_owned = None;
        self.accepted_recovery = self
            .undo
            .next_undo_id()
            .map(|entry_id| (self.undo.save_count(), entry_id, sha256));
        self.animator_drafts = Default::default();
        self.adopt_replaced_map();
        self.autosave_timer_secs = 0.0;
        self.last_error_banner = None;
        self.modal = None;
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!(
                "Recovered unsaved changes for `{}`.",
                self.scene_path.display()
            ),
        );
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    /// Fits Studio's view state to a map replaced whole (recovered, or its recovery undone or
    /// redone): eyes, locks and view history kept for the same layer list and restarted for
    /// another ([`Self::sync_layers`]), and a selection that exists.
    pub(crate) fn adopt_replaced_map(&mut self) {
        self.sync_layers();
        self.reconcile_tool_for_active_view();
        self.secondary_selection.clear();
        self.selected_entity = self
            .selected_entity
            .filter(|id| self.doc.entities.contains_key(id))
            .or_else(|| self.doc.entities.keys().next().copied());
    }

    /// Write a crash-recovery file for every unsaved script, prefab and loop draft in the
    /// project at `root`, logging any that could not be written.
    #[cfg(not(target_family = "wasm"))]
    fn write_draft_recovery(&mut self, root: &std::path::Path) {
        let mut failures = self.scripts.write_recovery_under(root);
        failures.extend(self.prefab_drafts.write_recovery_under(root));
        for (rel, draft) in self.loop_drafts.iter_mut().filter(|(_, d)| d.dirty()) {
            if let Err(e) = draft.write_recovery() {
                failures.push(format!("Autosave of loop points for `{rel}` skipped: {e}"));
            }
        }
        for failure in failures {
            self.log(LogLevel::Warn, failure);
        }
    }

    /// Holds the project's unsaved-work lock while this window has unsaved work in it, and
    /// lets it go once everything is saved or discarded. Called every frame; a lock it cannot
    /// take now (an upgrade holds it, or the folder is read-only) is tried again next frame.
    #[cfg(not(target_family = "wasm"))]
    pub fn sync_unsaved_lock(&mut self) {
        let root = self.files.project_root.clone();
        let wanted = root.filter(|_| self.has_any_unsaved_changes());
        if self.unsaved_lock.as_ref().map(|(r, _)| r) == wanted.as_ref() {
            return;
        }
        self.unsaved_lock = wanted.and_then(|root| {
            engine_scene::project::hold_unsaved_lock(&root)
                .ok()
                .map(|lock| (root, lock))
        });
    }

    /// Advances the autosave clocks by the wall time since the previous call, however few
    /// frames came between: Studio draws nothing while idle, so a map left with unsaved edits
    /// is still written about a minute later. The first call, and the first after
    /// `Self::rest_autosave_clock`, only starts the clock.
    #[cfg(not(target_family = "wasm"))]
    pub fn tick_autosave_at(&mut self, now: web_time::Instant) {
        let dt = self.autosave_clock.replace(now).map_or(0.0, |last| {
            now.saturating_duration_since(last).as_secs_f32()
        });
        self.tick_autosave(dt);
    }

    /// Moves the autosave clock's last tick `by` earlier, as if that much wall time had passed.
    #[cfg(all(test, not(target_family = "wasm")))]
    pub(crate) fn backdate_autosave_clock(&mut self, by: std::time::Duration) {
        self.autosave_clock = self.autosave_clock.map(|at| at - by);
    }

    /// Stops the wall clock, as Play does from start to Stop: autosave waits, and resumes
    /// where it was.
    #[cfg(not(target_family = "wasm"))]
    fn rest_autosave_clock(&mut self) {
        self.autosave_clock = None;
    }

    #[cfg(not(target_family = "wasm"))]
    fn has_unrooted_dirty_work(&self) -> bool {
        let root = self.files.project_root.as_deref();
        (!Self::path_has_storage_root(root, &self.scene_path) && self.active_map_dirty())
            || (root.is_none() && self.has_dirty_drafts())
            || self
                .parked_maps
                .values()
                .any(|m| !Self::path_has_storage_root(root, &m.scene_path) && m.dirty())
    }

    /// When an autosave next falls due on the wall clock, for the window to wake then; `None`
    /// when nothing unsaved is waiting, autosave is paused, or the clock has not started.
    #[cfg(not(target_family = "wasm"))]
    pub fn next_autosave_at(&self) -> Option<web_time::Instant> {
        let last = self.autosave_clock?;
        if self.autosave_paused() {
            return None;
        }
        let root = self.files.project_root.as_deref();
        let drafts = root.is_some() && self.has_dirty_drafts();
        let active = Self::path_has_storage_root(root, &self.scene_path) && self.undo.is_dirty();
        let unrooted = !self.logged_unrooted_autosave_skip && self.has_unrooted_dirty_work();
        let longest = [
            (active, self.autosave_timer_secs),
            (drafts, self.draft_autosave_timer_secs),
            (unrooted, self.unrooted_autosave_timer_secs),
        ]
        .into_iter()
        .chain(self.parked_maps.values().map(|map| {
            (
                Self::path_has_storage_root(root, &map.scene_path) && map.undo.is_dirty(),
                map.autosave_timer_secs,
            )
        }))
        .filter(|(dirty, _)| *dirty)
        .map(|(_, secs)| secs.max(0.0))
        .reduce(f32::max)?;
        // A millisecond late, so the wake's tick reaches the minute despite rounding.
        let wait = (AUTOSAVE_SECS - longest).max(0.0) + 0.001;
        Some(last + std::time::Duration::from_secs_f32(wait))
    }

    #[cfg(not(target_family = "wasm"))]
    fn autosave_paused(&self) -> bool {
        self.pie.is_some()
            || matches!(
                self.modal,
                Some(StudioModal::UnsavedChangesPrompt {
                    pending: PendingDestructiveAction::RecoverAutosave
                })
            )
    }

    #[cfg(not(target_family = "wasm"))]
    fn has_dirty_drafts(&self) -> bool {
        self.scripts.has_dirty_scripts() || self.prefab_drafts.any_dirty() || self.has_dirty_loops()
    }

    /// Advances the 60-second background autosave timer while unsaved edits exist.
    #[cfg(not(target_family = "wasm"))]
    pub fn tick_autosave(&mut self, dt_secs: f32) {
        for rel in self.scripts.take_kept_newer() {
            self.log(
                LogLevel::Warn,
                format!(
                    "Script `{rel}` was not saved: another program or an agent changed it on \
                     disk since Studio read it, and Studio's copy had no unsaved edits, so the \
                     newer file is kept. To load it, close the script's tab (open it from Files \
                     first if it has no tab) and open it again."
                ),
            );
        }
        for rel in std::mem::take(&mut self.scripts.drafts.recovered_drafts) {
            self.log(
                LogLevel::Warn,
                format!(
                    "Recovered unsaved edits to script `{rel}` from its autosave. Save to keep \
                     them, or discard to return to the file on disk."
                ),
            );
        }
        let paused = self.autosave_paused();
        // Keep the active map, each parked map, and the draft batch on independent
        // clocks. Check the folder once when a write is due, never on every frame.
        let due = |timer: &mut f32, dirty: bool| {
            if paused {
                *timer = 0.0;
                return false;
            }
            if !dirty {
                *timer = CLEAN_AT_LAST_TICK;
                return false;
            }
            // Edited since a tick that found it clean: the minute starts now, not counting
            // the clean time before it however long that was.
            if *timer == CLEAN_AT_LAST_TICK {
                *timer = 0.0;
                return false;
            }
            *timer += dt_secs.max(0.0);
            if *timer < AUTOSAVE_SECS {
                return false;
            }
            *timer = 0.0;
            true
        };
        let unrooted_dirty = self.has_unrooted_dirty_work();
        let unrooted_notice_due = !self.logged_unrooted_autosave_skip
            && due(&mut self.unrooted_autosave_timer_secs, unrooted_dirty);
        if unrooted_notice_due {
            self.logged_unrooted_autosave_skip = true;
            let msg = "Autosave skipped: create or open a project folder (Ctrl+S) to enable crash-recovery autosaves.";
            log::info!("{msg}");
            self.log(LogLevel::Info, msg);
        }
        let root = self.files.project_root.as_deref();
        let mut parked = Vec::new();
        for (key, map) in &mut self.parked_maps {
            let can_save = Self::path_has_storage_root(root, &map.scene_path);
            if due(
                &mut map.autosave_timer_secs,
                can_save && map.undo.is_dirty(),
            ) {
                parked.push(key.clone());
            }
        }
        let dirty_drafts = self.has_dirty_drafts();
        let drafts = due(
            &mut self.draft_autosave_timer_secs,
            root.is_some() && dirty_drafts,
        );
        let can_save_active = Self::path_has_storage_root(root, &self.scene_path);
        let active = due(
            &mut self.autosave_timer_secs,
            can_save_active && self.undo.is_dirty(),
        );
        if !active && !drafts && parked.is_empty() {
            return;
        }
        let _generation = match self.project_generation_guard() {
            Ok(read) => read,
            Err(e) => {
                let reason = format!("Autosave skipped: {e}");
                self.last_error_banner = Some(reason.clone());
                self.log(LogLevel::Warn, reason);
                return;
            }
        };
        for key in parked {
            let Some(map) = self.parked_maps.get_mut(&key) else {
                continue;
            };
            let (level, note) = match map.doc.write_autosave_with_digest(&map.scene_path) {
                Ok((p, digest)) => {
                    map.autosave_owned = Some(digest);
                    map.accepted_recovery = None;
                    (
                        LogLevel::Info,
                        format!("Autosaved recovery snapshot to `{}`.", p.display()),
                    )
                }
                Err(e) => (
                    LogLevel::Warn,
                    format!("Autosave of `{}` skipped: {e}", map.scene_path.display()),
                ),
            };
            self.log(level, note);
        }
        if drafts && let Some(root) = self.files.project_root.clone() {
            self.write_draft_recovery(&root);
        }
        if active {
            match self.doc.write_autosave_with_digest(&self.scene_path) {
                Ok((p, digest)) => {
                    self.autosave_owned = Some(digest);
                    self.accepted_recovery = None;
                    self.log(
                        LogLevel::Info,
                        format!("Autosaved recovery snapshot to `{}`.", p.display()),
                    );
                }
                Err(e) => self.log(LogLevel::Warn, format!("Autosave skipped: {e}")),
            }
        }
    }

    /// Selects and centers the viewport camera on the entity referenced by `problems[index]`.
    pub fn focus_problem(&mut self, index: usize) {
        let Some(problem) = self.problems.get(index).cloned() else {
            return;
        };
        if let Some(id) = problem.entity
            && let Some(rec) = self.doc.entity(id)
        {
            self.secondary_selection.clear();
            self.selected_entity = Some(id);
            if document_space(&self.doc) == Space::ThreeD {
                self.frame_selection_3d();
            } else if let Ok(resolved) = rec.resolve_components(&self.registry, &self.prefabs) {
                self.focus_camera(extract_xy(&resolved));
            }
            self.simple_tab = SimpleTab::Inspector;
        }
    }

    // ---------------- Play-In-Editor (F5 / Stop Esc) ----------------

    // A loose map can Play from held documents after its temporary folder
    // disappears. Opening a project and saving a map retain stricter checks.
    #[cfg(not(target_family = "wasm"))]
    fn play_from_held_documents(&self) -> bool {
        self.files.project_root.is_none()
            && self.loaded_generation.as_ref().is_some_and(|(root, _)| {
                std::fs::symlink_metadata(root)
                    .is_err_and(|e| e.kind() == std::io::ErrorKind::NotFound)
            })
    }

    fn checked_play_projection(&self) -> Result<GridProjection, SceneSdkError> {
        // Before anything is switched, compiled or logged for Play.
        self.doc.require_2d()?;
        let projection = self.doc.game_projection()?;
        #[cfg(not(target_family = "wasm"))]
        if projection == GridProjection::Isometric2to1 {
            engine_sprite::project::export::check_projection(
                &self.doc,
                &self.registry,
                &self.prefabs,
            )
            .map_err(|issue| SceneSdkError::ValidationFailed {
                component: issue.component.unwrap_or_else(|| "scene.properties".into()),
                field: issue.path,
                reason: format!("{} — {} {}", issue.code, issue.message, issue.hint),
            })?;
        }
        Ok(projection)
    }

    /// The refusal of 2D-only operations (Export, Live Debug Pins) when the open map is 3D.
    pub(crate) fn no_game(&self) -> Option<Box<engine_scene::document::SpaceRefusal>> {
        match self.doc.require_2d() {
            Err(SceneSdkError::Space(refused)) => Some(refused),
            _ => None,
        }
    }

    /// Why the open map cannot be exported or pinned yet, if so: it is 3D. Export and Live Pins
    /// show it; it is the hint MCP gives in `session_info.unavailable.hint`.
    pub fn no_game_reason(&self) -> Option<String> {
        self.doc.require_2d().err().map(|error| match error {
            SceneSdkError::Space(refused) => refused.hint.to_owned(),
            other => other.to_string(),
        })
    }

    fn prepare_play_3d(
        &self,
        feedback: &mut Option<PlayFeedback>,
    ) -> Result<(PreviewSession, [u8; 32], Vec<engine_scene::Play3dWarning>), SceneSdkError> {
        #[cfg(not(target_family = "wasm"))]
        let prepared = engine_scene::prepare_play_scene_3d(
            &self.doc,
            &self.registry,
            &self.prefabs,
            self.validation_root().as_deref(),
        );
        #[cfg(target_family = "wasm")]
        let prepared = engine_scene::prepare_play_scene_3d_with(
            &self.doc,
            &self.registry,
            &self.prefabs,
            |entity, rel_path| {
                Err(engine_scene::Play3dRefusal {
                    code: "glb_not_found",
                    path: format!("scene/entities/{}/components/engine.mesh3d/glb", entity.0),
                    entity: Some(entity),
                    asset: Some(rel_path.to_owned()),
                    expected: "in-memory .glb asset in browser host".to_owned(),
                    got: "unavailable on browser Studio without project filesystem".to_owned(),
                    message: format!(
                        "Cannot read `{rel_path}` in browser Studio without filesystem."
                    ),
                    hint: "Use built-in 3D shapes or desktop Patina Studio for .glb Play."
                        .to_owned(),
                })
            },
        );
        match prepared {
            Ok(res) => {
                *feedback = Some(PlayFeedback::Ready);
                Ok((res.preview, res.content_identity, res.warnings))
            }
            Err(err) => {
                let sdk_err = err.into_scene_sdk_error();
                *feedback = Some(PlayFeedback::Blocked(format!(
                    "Play didn't start: {sdk_err}"
                )));
                Err(sdk_err)
            }
        }
    }

    /// Computes the `"world3d/1"` 64-hex state digest when 3D Play is running.
    pub(crate) fn play_state_digest_3d(&self) -> Result<String, String> {
        let pie = self
            .pie
            .as_ref()
            .ok_or_else(|| "Studio play session is not running".to_owned())?;
        engine_scene::world_digest_3d_hex(
            pie.content_identity_3d,
            &pie.clock_3d,
            pie.session.world(),
        )
        .map_err(|e| e.to_string())
    }

    /// Advances 3D Play by `dt` seconds through the shared 60 Hz integer-nanosecond pacer.
    pub(crate) fn step_play_3d_dt(&mut self, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let clamped = dt.clamp(0.0, 0.25);
        let Some(pie) = self.pie.as_mut() else {
            return;
        };
        if pie.map.space != Space::ThreeD {
            return;
        }
        let dur = std::time::Duration::from_secs_f32(clamped);
        let res = pie.pacer_3d.present(
            &mut pie.session.app.world,
            &mut pie.session.app.resources,
            &mut pie.clock_3d,
            dur,
            true,
        );
        match res {
            Ok(report) => {
                pie.world_tick = pie.clock_3d.completed_ticks();
                pie.elapsed_secs += clamped;
                if report.steps > 0 {
                    engine_scene::freeze_scene_3d(&mut pie.session.app.world);
                }
            }
            Err(err) => {
                self.last_error_banner = Some(format!("3D Play stopped stepping: {err}"));
            }
        }
    }

    fn preview_start_play(&self) -> Result<(), SceneSdkError> {
        #[cfg(not(target_family = "wasm"))]
        let _generation = if self.play_from_held_documents() {
            None
        } else {
            self.project_generation_guard()?
        };
        if self.doc.space()? == Space::ThreeD {
            return self.prepare_play_3d(&mut None).map(drop);
        }
        let projection = self.checked_play_projection()?;
        let package = self.scripts.drafts.compiled_package();
        self.prepare_play(projection, |path| package.get(path), &mut None)
            .map(drop)
    }

    fn prepare_play<'a>(
        &self,
        projection: GridProjection,
        compiled: impl Fn(&str) -> Option<&'a CompileResult>,
        feedback: &mut Option<PlayFeedback>,
    ) -> Result<PreparedPlay, SceneSdkError> {
        let mut attached_behaviors = Vec::new();

        let mut spawns = engine_scene::starter::platformer::PlayerSpawns::default();
        for (&eid, rec) in &self.doc.entities {
            let resolved = rec.resolve_components(&self.registry, &self.prefabs)?;
            if let Some(reason) =
                spawns.check(&resolved, projection == GridProjection::Isometric2to1)
            {
                return Err(SceneSdkError::ValidationFailed {
                    component: engine_scene::starter::platformer::COMPONENT.into(),
                    field: format!("scene/entities/{}/components/sample.platformer", eid.0),
                    reason: reason.into(),
                });
            }
            let Some(beh_val) = resolved.get("patina.behavior") else {
                continue;
            };
            let asset_path = beh_val
                .get("asset")
                .and_then(Value::as_str)
                .unwrap_or("behaviors/guide.pscript")
                .to_owned();

            // An asset that is not a project path (backslashes, absolute, a `..`, `.` or empty
            // segment, a colon, a control character, over-long) is refused in the component's own
            // validation, before any lookup, as Problems and export refuse it: never called
            // missing, and no file it names, inside the project or out, is read or run. An empty
            // asset, which that validation accepts, stays missing below.
            if let Err(refusal) = self.registry.validate_property(
                "patina.behavior",
                "asset",
                &Value::String(asset_path.clone()),
            ) {
                *feedback = Some(PlayFeedback::Blocked(format!(
                    "Play didn't start: {refusal}"
                )));
                return Err(refusal);
            }

            let Some(script) = compiled(&asset_path) else {
                // A file Studio could not load is judged as validation judges it, refused with
                // export's reason (unreadable, over the size cap, not UTF-8 text), never "missing".
                #[cfg(not(target_family = "wasm"))]
                if let Err(reason) = engine_sprite::project_checks::project_script(
                    self.validation_root().as_deref(),
                    &asset_path,
                ) {
                    *feedback = Some(PlayFeedback::Blocked(format!(
                        "Play didn't start: {reason}"
                    )));
                    return Err(SceneSdkError::ValidationFailed {
                        component: "patina.behavior".to_owned(),
                        field: "asset".to_owned(),
                        reason,
                    });
                }
                let msg = format!(
                    "Play didn't start because `{asset_path}` (attached to #{}) is missing.",
                    eid.0
                );
                *feedback = Some(PlayFeedback::Missing(msg.clone()));
                return Err(SceneSdkError::ValidationFailed {
                    component: "patina.behavior".to_owned(),
                    field: "asset".to_owned(),
                    reason: msg,
                });
            };

            if let Some(first_err) = script
                .diagnostics
                .iter()
                .find(|d| d.severity == DiagnosticSeverity::Error)
            {
                let short_file = asset_path.rsplit('/').next().unwrap_or(&asset_path);
                let banner = format!(
                    "Play didn't start because {short_file} line {} has an error ({}). Your draft is safe.",
                    first_err.span.line, first_err.code
                );
                *feedback = Some(PlayFeedback::Diagnostic {
                    banner: banner.clone(),
                    asset: asset_path,
                    owner: eid,
                    span: first_err.span,
                });
                return Err(SceneSdkError::ValidationFailed {
                    component: "patina.behavior".to_owned(),
                    field: "asset".to_owned(),
                    reason: banner,
                });
            }

            let mut overrides = BTreeMap::new();
            if let Some(obj) = beh_val.get("params").and_then(Value::as_object) {
                // Judged as export judges them, against the artifact Play registers below.
                let refused = script.artifact.as_ref().and_then(|art| {
                    engine_script::scene_play::param_problems(art, obj)
                        .into_iter()
                        .next()
                });
                if let Some(problem) = refused {
                    let reason = problem.refusal(eid.0, &asset_path);
                    *feedback = Some(PlayFeedback::Blocked(format!(
                        "Play didn't start: {reason}"
                    )));
                    return Err(SceneSdkError::ValidationFailed {
                        component: "patina.behavior".to_owned(),
                        field: "params".to_owned(),
                        reason,
                    });
                }
                for (k, v) in obj {
                    if let Some(sv) = json_to_script_value(v) {
                        overrides.insert(k.clone(), sv);
                    }
                }
            }
            attached_behaviors.push((eid, asset_path, overrides));
        }

        *feedback = Some(PlayFeedback::Ready);
        // Only the desktop installs particles and diamond sprites into it.
        #[cfg_attr(target_family = "wasm", allow(unused_mut))]
        let mut session = PreviewSession::start(&self.doc, &self.registry, &self.prefabs)?;
        let fixed_controller =
            SceneDocument::uses_fixed_play_controller_for(projection, session.world());
        #[cfg(not(target_family = "wasm"))]
        if projection == GridProjection::Isometric2to1 {
            particles::install(self, &mut session)?;
        }
        #[cfg(not(target_family = "wasm"))]
        if fixed_controller {
            diamond_sprites::install(self, &mut session)?;
        }
        Ok(PreparedPlay {
            session,
            fixed_controller,
            attached_behaviors,
        })
    }

    fn publish_play_feedback(&mut self, feedback: PlayFeedback) {
        let (banner, log) = match feedback {
            PlayFeedback::Ready => {
                self.scripts.blocked_play_banner = None;
                return;
            }
            PlayFeedback::Missing(banner) => (banner, false),
            PlayFeedback::Blocked(banner) => (banner, true),
            PlayFeedback::Diagnostic {
                banner,
                asset,
                owner,
                span,
            } => {
                self.scripts.open_script(&asset, Some(owner));
                self.scripts.selected_diagnostic = Some(0);
                self.scripts.selected_span = Some(span);
                (banner, true)
            }
        };
        self.scripts.blocked_play_banner = Some(banner.clone());
        self.last_error_banner = Some(banner.clone());
        if log {
            self.log(LogLevel::Error, banner);
        }
    }

    /// Forks an isolated `PreviewSession` from the current unsaved `self.doc` (`F5` / `▶ Play`)
    /// and validates + starts all attached `.pscript` behaviors on the deterministic fixed-tick `ScriptRuntime`.
    pub fn start_play(&mut self) -> Result<u64, SceneSdkError> {
        if let Some(existing) = &self.pie {
            return Ok(existing.session.fork_duration_us);
        }

        #[cfg(not(target_family = "wasm"))]
        let _generation = if self.play_from_held_documents() {
            None
        } else {
            self.active_project_read()?
        };
        if self.doc.space()? == Space::ThreeD {
            let mut feedback = None;
            let prepared_3d = self.prepare_play_3d(&mut feedback);
            if let Some(notice) = feedback {
                self.publish_play_feedback(notice);
            }
            let (session, content_identity_3d, warnings_3d) = prepared_3d?;
            for warn in &warnings_3d {
                self.log(
                    LogLevel::Warn,
                    format!("{}: {} {}", warn.code, warn.message, warn.hint),
                );
            }
            let fork_us = session.fork_duration_us;
            let cam_entity = engine_scene::select_active_camera_3d(session.world())
                .expect("prepare_play_3d verified active visible Camera3d")
                .entity;
            let saved_camera_center = self.view.camera.center_world;
            let saved_logical_center = self.camera_center();
            let saved_selection = self.selected_entity;
            let saved_tool = self.active_tool;
            let saved_simple_tab = self.simple_tab;
            let saved_surface = self.scripts.surface;
            self.scripts.surface = WorkspaceSurface::Map;
            let (client_transport, server_transport) = LoopbackTransport::pair(256);
            let _ = client_transport.poll_events();
            let _ = server_transport.poll_events();
            self.clear_file_focus_request();
            #[cfg(not(target_family = "wasm"))]
            self.rest_autosave_clock();
            self.pie = Some(LivePieRuntime {
                comment_paused: false,
                session,
                player_entity: cam_entity,
                npc_patrols: HashMap::new(),
                saved_camera_center,
                saved_logical_center,
                saved_selection,
                saved_tool,
                saved_simple_tab,
                saved_surface,
                elapsed_secs: 0.0,
                active_interaction: None,
                script_runtime: ScriptRuntime::new(),
                scene_tweens: Default::default(),
                scene_camera: engine_script::camera::SceneCamera::new(&self.doc, 0)
                    .with_reduced_motion(self.play_reduced_motion),
                camera_shake: Vec2::ZERO,
                #[cfg(not(target_family = "wasm"))]
                game_menu: None,
                #[cfg(not(target_family = "wasm"))]
                menu_audio: PlayMenuAudio {
                    sounds: engine_audio::MenuSounds::new(Ok(BTreeMap::new())),
                    project: self.validation_root(),
                    reader: Default::default(),
                },
                running_script_revs: BTreeMap::new(),
                play_revision: self.undo.revision(),
                world_tick: 0,
                script_tick: 1,
                sensor_reader: Default::default(),
                fixed_tick_accum: 0.0,
                dynamics_accum: 0.0,
                dynamics_tick: 0,
                rig_accum: 0.0,
                next_intent_seq: 1,
                scripted_dialogue: None,
                discarded_edit_notice: None,
                client_transport,
                server_transport,
                loopback_frames_exchanged: 0,
                temp_overrides: BTreeMap::new(),
                temp_tweak_count: 0,
                clock_3d: engine_scene::SceneClock::default(),
                pacer_3d: engine_scene::ScenePacer3d::default(),
                content_identity_3d,
                #[cfg(not(target_family = "wasm"))]
                recorder: None,
                map: PlayMap {
                    space: Space::ThreeD,
                    projection: GridProjection::Orthogonal,
                    fixed_controller: false,
                    follow_offset: None,
                    tile_size: 32.0,
                    bounds: None,
                    collision: None,
                },
                #[cfg(not(target_family = "wasm"))]
                pending_hits: Vec::new(),
                #[cfg(not(target_family = "wasm"))]
                script_damage: VecDeque::new(),
                script_not_played: VecDeque::new(),
            });
            self.log(
                LogLevel::Info,
                format!(
                    "3D Play-In-Editor started in {fork_us} µs (60 Hz, F9 to pause, Esc to Stop)."
                ),
            );
            return Ok(fork_us);
        }
        let projection = self.checked_play_projection()?;
        self.follow_game_projection();
        self.scripts.recompile_all_package();
        let mut feedback = None;
        let prepared = self.prepare_play(
            projection,
            |path| {
                self.scripts
                    .drafts
                    .documents
                    .get(path)
                    .map(|doc| &doc.compile)
            },
            &mut feedback,
        );
        if let Some(notice) = feedback {
            self.publish_play_feedback(notice);
        }
        let PreparedPlay {
            mut session,
            fixed_controller,
            attached_behaviors,
        } = prepared?;
        let fork_us = session.fork_duration_us;

        let saved_camera_center = self.view.camera.center_world;
        let saved_logical_center = self.camera_center();
        let saved_selection = self.selected_entity;
        let saved_tool = self.active_tool;
        let saved_simple_tab = self.simple_tab;
        let saved_surface = self.scripts.surface;
        self.scripts.surface = WorkspaceSurface::Map;

        // Locate controlled Play actor in ascending SceneEntityId order through the single
        // `SceneDocument` / `PreviewSession` resolver shared with MCP `IsolatedSim`, or spawn a
        // temporary preview actor at (0, 0).
        let ts = self.doc.tile_size.max(1) as f32;
        let diamond = projection == GridProjection::Isometric2to1;
        let found_player = session.default_play_actor(&self.doc, fixed_controller);
        #[cfg(not(target_family = "wasm"))]
        if fixed_controller {
            self.install_starter_collision(&mut session);
        }
        let mut follow_offset = Some(engine_scene::starter::game_foot_offset(projection, ts));
        let player_entity = match found_player {
            Some(actor) => {
                let is_ldtk_actor = session.world().get::<&LdtkEntityMeta>(actor.entity).is_ok();
                if actor.needs_player_spawn {
                    let _ = session
                        .world_mut()
                        .insert_one(actor.entity, PlayerSpawn::default());
                }
                if is_ldtk_actor || (diamond && actor.needs_player_spawn) {
                    follow_offset = Some(Vec2::ZERO);
                }
                let foot = actor.position + follow_offset.unwrap_or_default();
                let clamped = self.clamp_camera_to_map_bounds(foot);
                self.focus_camera(clamped);
                actor.entity
            }
            None => {
                let e = session.world_mut().spawn((
                    Name("Preview Explorer".to_owned()),
                    Transform::from_xy(0.0, 0.0),
                    PlayerSpawn::default(),
                ));
                let clamped = if diamond {
                    // Keep an internal input target for the preview session, but do
                    // not show an extra actor or follow it in a scenery-only game.
                    follow_offset = None;
                    self.diamond_camera_center()
                } else {
                    self.clamp_camera_to_map_bounds(Vec2::ZERO)
                };
                self.focus_camera(clamped);
                e
            }
        };

        if !fixed_controller {
            crate::triggers::install(&mut session, player_entity, ts);
        }
        let player_scene_u64 = session
            .map
            .ecs_to_scene
            .get(&player_entity)
            .map_or(999_999, |sid| sid.0);

        let mut script_runtime = ScriptRuntime::new();
        script_runtime.register_session("local", player_scene_u64);
        let mut running_script_revs = BTreeMap::new();

        for (asset_path, sdoc) in &self.scripts.drafts.documents {
            if let Some(ref art) = sdoc.compile.artifact {
                script_runtime.register_behavior(art.clone());
                running_script_revs.insert(asset_path.clone(), sdoc.draft_rev);
            }
        }
        for (eid, asset_path, overrides) in attached_behaviors {
            // Parameters were judged before Play started; any other refusal is said, not
            // dropped.
            if let Err(e) = script_runtime.spawn_instance(eid.0, &asset_path, overrides) {
                self.log(LogLevel::Error, format!("Entity {}: {e}", eid.0));
            }
        }

        let mut npc_patrols = HashMap::new();
        for (e, tf, _npc) in session
            .world()
            .query::<(Entity, &Transform, &SampleNpc)>()
            .iter()
        {
            npc_patrols.insert(
                e,
                NpcPatrolState {
                    origin: tf.position.truncate(),
                    direction: 1.0,
                },
            );
        }

        #[cfg(not(target_family = "wasm"))]
        {
            let has_dynamics = session
                .world()
                .query::<&engine_physics_rapier2d::RigidBody2d>()
                .iter()
                .next()
                .is_some()
                || session
                    .world()
                    .query::<&engine_physics_rapier2d::Joint2d>()
                    .iter()
                    .next()
                    .is_some();
            let has_destructibles = session
                .world()
                .query::<&engine_scene::destruction::Destructible>()
                .iter()
                .next()
                .is_some();
            if (has_dynamics || has_destructibles)
                && let Ok(mut sim) = engine_physics_rapier2d::DynamicsWorld::new(
                    engine_physics_rapier2d::Settings::default(),
                )
            {
                if has_destructibles {
                    // The same runtime MCP's debug_session runs: hits and falls match.
                    let ids: BTreeMap<u64, engine_core::Entity> = session
                        .map
                        .scene_to_ecs
                        .iter()
                        .map(|(id, e)| (id.0, *e))
                        .collect();
                    let destruction = engine_destruction_2d::runtime::Destruction2d::build(
                        session.world(),
                        &ids,
                        &mut sim,
                        self.files.project_root.as_deref(),
                    );
                    for k in destruction.skipped() {
                        self.log(
                            LogLevel::Warn,
                            format!(
                                "Destructible {} does not stand in Play: {} at {} ({}). {}",
                                k.entity, k.code, k.path, k.message, k.hint
                            ),
                        );
                    }
                    // Each destructible's own art: Play draws it piece by piece, as MCP's
                    // capture does.
                    let art = engine_destruction_2d::runtime::DestructionArt::load(
                        session.world(),
                        &ids,
                        &destruction,
                        self.files.project_root.as_deref(),
                    );
                    for i in art.issues() {
                        self.log(
                            LogLevel::Warn,
                            format!(
                                "Destructible art at {} draws as boxes: {} (expected {}, got {}). {}",
                                i.path, i.code, i.expected, i.got, i.hint
                            ),
                        );
                    }
                    session.app.resources.insert(art);
                    session.app.resources.insert(destruction);
                }
                session.app.resources.insert(engine_core::Time::new(60.0));
                session.app.resources.insert(sim);
                // The walker below collides with standing pieces and rubble.
                if let Err(i) =
                    engine_destruction_2d::runtime::publish_collision(&mut session.app.resources)
                {
                    self.log(
                        LogLevel::Warn,
                        format!("Destruction collision: {} ({})", i.code, i.hint),
                    );
                }
            }
        }

        #[cfg(not(target_family = "wasm"))]
        let game_menu = match self.doc.properties.get("accessible_menu").map(|v| {
            serde_json::from_value(v.clone())
                .map_err(|e| e.to_string())
                .and_then(engine_ui::accessibility::pause::DetachedMenu::new)
        }) {
            Some(Ok(menu)) => Some(menu),
            Some(Err(e)) => {
                self.log(
                    LogLevel::Warn,
                    format!("The scene's game menu is left out of Play: {e}"),
                );
                None
            }
            None => None,
        };
        let (client_transport, server_transport) = LoopbackTransport::pair(256);
        let _ = client_transport.poll_events();
        let _ = server_transport.poll_events();

        self.clear_file_focus_request();
        // Play's time is not unsaved time: the autosave clock rests until Stop.
        #[cfg(not(target_family = "wasm"))]
        self.rest_autosave_clock();
        self.pie = Some(LivePieRuntime {
            comment_paused: false,
            session,
            player_entity,
            npc_patrols,
            saved_camera_center,
            saved_logical_center,
            saved_selection,
            saved_tool,
            saved_simple_tab,
            saved_surface,
            elapsed_secs: 0.0,
            active_interaction: None,
            script_runtime,
            scene_tweens: Default::default(),
            scene_camera: engine_script::camera::SceneCamera::new(&self.doc, player_scene_u64)
                .with_reduced_motion(self.play_reduced_motion),
            camera_shake: Vec2::ZERO,
            #[cfg(not(target_family = "wasm"))]
            game_menu,
            #[cfg(not(target_family = "wasm"))]
            menu_audio: PlayMenuAudio {
                sounds: engine_audio::MenuSounds::new(engine_scene::menu_cue_sounds::sounds(
                    &self.doc,
                )),
                project: self.validation_root(),
                reader: Default::default(),
            },
            running_script_revs,
            play_revision: self.undo.revision(),
            world_tick: 0,
            script_tick: 1,
            sensor_reader: Default::default(),
            fixed_tick_accum: 0.0,
            dynamics_accum: 0.0,
            dynamics_tick: 0,
            rig_accum: 0.0,
            next_intent_seq: 1,
            scripted_dialogue: None,
            discarded_edit_notice: None,
            client_transport,
            server_transport,
            loopback_frames_exchanged: 0,
            temp_overrides: BTreeMap::new(),
            temp_tweak_count: 0,
            clock_3d: engine_scene::SceneClock::default(),
            pacer_3d: engine_scene::ScenePacer3d::default(),
            content_identity_3d: [0; 32],
            #[cfg(not(target_family = "wasm"))]
            recorder: None,
            map: PlayMap {
                space: Space::TwoD,
                projection,
                fixed_controller,
                follow_offset,
                tile_size: ts,
                bounds: if diamond {
                    engine_scene::starter::game_bounds_px(&self.doc, projection)
                } else {
                    Some(self.map_bounds_px())
                },
                collision: self
                    .doc
                    .layer("Collision")
                    .map(|l| std::sync::Arc::new(l.clone())),
            },
            #[cfg(not(target_family = "wasm"))]
            pending_hits: Vec::new(),
            #[cfg(not(target_family = "wasm"))]
            script_damage: VecDeque::new(),
            script_not_played: VecDeque::new(),
        });
        self.log(
            LogLevel::Info,
            format!(
                "Play-In-Editor started in {fork_us} µs (WASD / Arrows to walk, E / Space to interact, Esc to Stop)."
            ),
        );
        Ok(fork_us)
    }

    #[cfg(not(target_family = "wasm"))]
    /// Whether Play is paused under the scene's game menu: no fixed or script tick runs.
    pub fn game_menu_open(&self) -> bool {
        self.pie
            .as_ref()
            .and_then(|p| p.game_menu.as_ref())
            .is_some_and(|m| m.menu().is_open())
    }

    #[cfg(not(target_family = "wasm"))]
    /// F1 in Play: opens the scene's game menu over the paused game, or is Back in it (closing
    /// it on its starting page), as Esc or Start is in the exported game. `None` when Play is
    /// not running or the scene has no game menu.
    pub fn game_menu_key(&mut self) -> Option<engine_ui::accessibility::pause::MenuChange> {
        let change = self.pie.as_mut()?.game_menu.as_mut()?.pause_key();
        self.report_game_menu(change);
        change
    }

    #[cfg(not(target_family = "wasm"))]
    /// Back in the open game menu (its Back button in Studio).
    pub fn game_menu_back(&mut self) -> Option<engine_ui::accessibility::pause::MenuChange> {
        let change = self.pie.as_mut()?.game_menu.as_mut()?.back();
        self.report_game_menu(change);
        change
    }

    #[cfg(not(target_family = "wasm"))]
    /// Performs `input` on item `key` of the game menu's page shown (a button pressed, a value
    /// typed), as the exported game's menu takes it.
    ///
    /// # Errors
    /// Play is not running, the scene has no game menu, or as
    /// [`engine_ui::accessibility::pause::PauseMenu::act`].
    pub fn game_menu_act(
        &mut self,
        key: &str,
        input: engine_ui::accessibility::Input,
    ) -> Result<Option<engine_ui::accessibility::pause::MenuChange>, String> {
        let menu = self
            .pie
            .as_mut()
            .and_then(|p| p.game_menu.as_mut())
            .ok_or_else(|| "Play is not running a scene with a game menu".to_owned())?;
        let change = menu.act(key, input)?;
        self.report_game_menu(change);
        Ok(change)
    }

    #[cfg(not(target_family = "wasm"))]
    /// Queues the captions' sounds when a page is shown. Shares kept answers on close.
    fn report_game_menu(&mut self, change: Option<engine_ui::accessibility::pause::MenuChange>) {
        let (Some(change), Some(pie)) = (change, self.pie.as_mut()) else {
            return;
        };
        let Some(detached) = pie.game_menu.as_ref() else {
            return;
        };
        let menu = detached.menu();
        if change == engine_ui::accessibility::pause::MenuChange::Closed {
            pie.script_runtime
                .set_menu_answers(menu.session().answers().clone());
        }
        let page = menu.page().to_owned();
        let res = &mut pie.session.app.resources;
        let audio = &mut pie.menu_audio;
        let mut warnings = Vec::new();
        for cue in menu.cues() {
            if audio.sounds.is_mapped(cue) {
                res.get_or_insert_default::<engine_assets::AssetServer>();
                res.get_or_insert_with(|| engine_audio::Audio::new(Default::default()));
            }
            let result = audio.sounds.play(res, &page, cue, |assets, path| {
                let root = audio.project.as_deref().ok_or("no project is open")?;
                engine_sprite::project_checks::menu_sound(root, path)
                    .map(|asset| assets.insert(asset))
            });
            if let Err(reason) = result {
                warnings.push(menu_cue_warning(&page, cue, &reason));
            }
        }
        self.log(
            LogLevel::Info,
            format!("Game menu {}: page {page}", change.as_str()),
        );
        for warning in warnings {
            self.log(LogLevel::Warn, warning);
        }
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn pump_menu_audio(&mut self) {
        let Some(pie) = &mut self.pie else {
            return;
        };
        let res = &mut pie.session.app.resources;
        let Some(mut audio) = res.remove::<engine_audio::Audio>() else {
            return;
        };
        audio.update(res, &mut pie.menu_audio.reader);
        res.insert(audio);
        let mut warnings = Vec::new();
        pie.menu_audio.sounds.check(res, |page, cue, reason| {
            warnings.push(menu_cue_warning(page, cue, reason));
        });
        for warning in warnings {
            self.log(LogLevel::Warn, warning);
        }
    }

    /// Steps the isolated Play-In-Editor world by `dt_secs` with normalized/raw `move_input` (`WASD`/Arrows).
    /// Never mutates `self.doc`!
    pub fn step_play(&mut self, dt_secs: f32, move_input: Vec2) {
        let Some(pie) = &mut self.pie else {
            return;
        };
        if pie.comment_paused {
            return;
        }
        // The map as Play started on it, not as edited since.
        let ts = pie.map.tile_size;
        let projection = pie.map.projection;
        let diamond = projection == GridProjection::Isometric2to1;
        let collision = pie.map.collision.clone();
        let collision_layer = collision.as_deref();
        let clamp_dt = if dt_secs.is_finite() {
            dt_secs.clamp(0.0, 0.1)
        } else {
            0.0
        };
        if let Ok(req_bytes) = serde_json::to_vec(&PieClientPacket::Step {
            move_xy: [move_input.x, move_input.y],
            dt: clamp_dt,
        }) {
            let _ = pie.client_transport.send(req_bytes);
        }
        let mut decoded_move = move_input;
        let mut dt = clamp_dt;
        for ev in pie.server_transport.poll_events() {
            if let NetEvent::Binary(bytes) = ev
                && let Ok(PieClientPacket::Step {
                    move_xy,
                    dt: pkt_dt,
                }) = serde_json::from_slice(&bytes)
            {
                decoded_move = Vec2::new(move_xy[0], move_xy[1]);
                dt = pkt_dt;
                pie.loopback_frames_exchanged = pie.loopback_frames_exchanged.saturating_add(1);
            }
        }
        pie.elapsed_secs += dt;

        // Gather solid prop positions inside the preview world.
        let mut solid_props = Vec::new();
        let mut sign_captions: Vec<(Vec2, String, String)> = Vec::new();
        for (e, tf, prop) in pie
            .session
            .world()
            .query::<(Entity, &Transform, &SampleProp)>()
            .iter()
        {
            let pos = tf.position.truncate();
            if prop.solid {
                solid_props.push(pos);
            }
            if !prop.caption.is_empty() {
                let label = pie
                    .session
                    .world()
                    .get::<&Name>(e)
                    .map(|n| n.0.clone())
                    .unwrap_or_else(|_| "Sign".to_owned());
                sign_captions.push((pos, label, prop.caption.clone()));
            }
        }

        // 1. Step NPC patrols in preview World.
        let mut npc_updates: Vec<(Entity, Vec2, String, String)> = Vec::new();
        for (e, tf, npc) in pie
            .session
            .world()
            .query::<(Entity, &Transform, &SampleNpc)>()
            .iter()
        {
            let mut pos = tf.position.truncate();
            if let Some(st) = pie.npc_patrols.get_mut(&e) {
                let span_px = (npc.patrol_span_tiles.max(1) as f32) * ts;
                let speed_px = npc.walk_speed.max(0.0) * ts;
                match npc.patrol_mode.as_str() {
                    "ping_pong" if speed_px > 0.0 => {
                        pos.x += st.direction * speed_px * dt;
                        if pos.x > st.origin.x + span_px {
                            pos.x = st.origin.x + span_px;
                            st.direction = -1.0;
                        } else if pos.x < st.origin.x - span_px {
                            pos.x = st.origin.x - span_px;
                            st.direction = 1.0;
                        }
                    }
                    "loop" if speed_px > 0.0 => {
                        pos.x += speed_px * dt;
                        if pos.x > st.origin.x + span_px {
                            pos.x = st.origin.x - span_px;
                        }
                    }
                    _ => {}
                }
            }
            npc_updates.push((e, pos, npc.display_name.clone(), npc.greeting.clone()));
        }
        for (e, new_pos, _, _) in &npc_updates {
            if let Ok(mut tf) = pie.session.world().get::<&mut Transform>(*e) {
                tf.position.x = new_pos.x;
                tf.position.y = new_pos.y;
            }
        }

        // 2. Step Player movement with tile & prop collision resolution.
        let player_speed_tiles = pie
            .session
            .world()
            .get::<&PlayerSpawn>(pie.player_entity)
            .map(|p| p.move_speed)
            .unwrap_or(4.5);
        let dir = if diamond {
            projection.logical_direction(decoded_move)
        } else if decoded_move.length_squared() > 1.0 {
            decoded_move.normalize()
        } else {
            decoded_move
        };

        let is_ldtk_actor = pie
            .session
            .world()
            .get::<&LdtkEntityMeta>(pie.player_entity)
            .is_ok();
        let mut player_pos = pie
            .session
            .world()
            .get::<&Transform>(pie.player_entity)
            .map(|t| t.position.truncate())
            .unwrap_or(Vec2::ZERO);

        // Standing destructible pieces and their rubble, as MCP's debug_session sees them.
        #[cfg(not(target_family = "wasm"))]
        let rubble: Vec<engine_ecs::physics2d::Aabb2d> = pie
            .session
            .app
            .resources
            .get::<engine_ecs::physics2d::CollisionWorld2d>()
            .map(|space| {
                space
                    .statics(engine_destruction_2d::runtime::COLLISION_LAYER)
                    .iter()
                    .map(|c| c.bounds)
                    .collect()
            })
            .unwrap_or_default();
        #[cfg(target_family = "wasm")]
        let rubble: Vec<engine_ecs::physics2d::Aabb2d> = Vec::new();
        let is_blocked = |candidate: Vec2| -> bool {
            let center = if is_ldtk_actor {
                candidate
            } else {
                candidate + Vec2::splat(ts * 0.5)
            };
            if let Some(col) = collision_layer {
                let tc = IVec2::new(
                    (center.x / ts).floor() as i32,
                    (center.y / ts).floor() as i32,
                );
                let cell_val = col.get_tile(tc);
                if cell_val != 0 {
                    if col.kind == SceneLayerKind::IntGrid {
                        let is_walkable_grass =
                            col.int_grid_legend.get(&cell_val).is_some_and(|lbl| {
                                let lo = lbl.to_ascii_lowercase();
                                lo.contains("grass") || lo.contains("floor")
                            }) || (col.int_grid_legend.is_empty() && cell_val == 2);
                        if !is_walkable_grass {
                            return true;
                        }
                    } else {
                        return true;
                    }
                }
            }
            let c = center.as_dvec2();
            if rubble
                .iter()
                .any(|b| b.min().cmple(c).all() && c.cmplt(b.max()).all())
            {
                return true;
            }
            solid_props
                .iter()
                .any(|&p| (p + Vec2::splat(ts * 0.5)).distance(center) < ts * 0.62)
        };

        let from = player_pos;
        if pie.map.fixed_controller && cfg!(not(target_family = "wasm")) {
            // An imported actor's active frame can supply its first solid
            // hitbox at any fixed tick, including midway through this frame.
            #[cfg(not(target_family = "wasm"))]
            {
                let speed = match pie.map.follow_offset {
                    None => 0.,
                    Some(offset) if offset == Vec2::ZERO => 96.,
                    Some(_) => player_speed_tiles.max(0.0) * ts,
                };
                player_pos = diamond_sprites::drive(pie, dir * speed, from, dt);
            }
        } else {
            if dir.length_squared() > 0.0001 {
                let step = dir * (player_speed_tiles * ts * dt);
                let try_x = Vec2::new(player_pos.x + step.x, player_pos.y);
                if !is_blocked(try_x) {
                    player_pos.x = try_x.x;
                }
                let try_y = Vec2::new(player_pos.x, player_pos.y + step.y);
                if !is_blocked(try_y) {
                    player_pos.y = try_y.y;
                }
            }
            player_pos = crate::triggers::move_player(pie, from, player_pos, dt);
        }

        #[cfg(not(target_family = "wasm"))]
        if pie
            .session
            .app
            .resources
            .contains::<engine_physics_rapier2d::DynamicsWorld>()
        {
            const DYNAMICS_STEP: f32 = 1.0 / 60.0;
            pie.dynamics_accum += dt;
            while pie.dynamics_accum + 1e-6 >= DYNAMICS_STEP {
                pie.dynamics_accum = (pie.dynamics_accum - DYNAMICS_STEP).max(0.0);
                engine_physics_rapier2d::step_dynamics(
                    &mut pie.session.app.world,
                    &mut pie.session.app.resources,
                );
                engine_destruction_2d::runtime::step_destruction(
                    &mut pie.session.app.world,
                    &mut pie.session.app.resources,
                );
                pie.dynamics_tick = pie.dynamics_tick.saturating_add(1);
            }
        }

        // Advance any 2D skeletal rigs at 60 Hz inside the isolated PIE fork.
        {
            const RIG_STEP: f32 = 1.0 / 60.0;
            pie.rig_accum += dt;
            while pie.rig_accum + 1e-6 >= RIG_STEP {
                pie.rig_accum = (pie.rig_accum - RIG_STEP).max(0.0);
                for rig in pie
                    .session
                    .world_mut()
                    .query_mut::<&mut engine_core::Rig2dConfig>()
                    .into_iter()
                {
                    rig.advance_tick();
                }
            }
        }

        // Emit authoritative preview state over `LoopbackTransport` and drain on client half (`editor-sdk-v1` §3).
        if let Ok(resp_bytes) = serde_json::to_vec(&PieServerPacket::PlayerState {
            xy: [player_pos.x, player_pos.y],
        }) {
            let _ = pie.server_transport.send(resp_bytes);
        }
        for ev in pie.client_transport.poll_events() {
            if matches!(ev, NetEvent::Binary(_)) {
                pie.loopback_frames_exchanged = pie.loopback_frames_exchanged.saturating_add(1);
            }
        }

        // Smooth camera follow during Play, clamped to map bounds for the game's view.
        let clamped = pie.map.follow_offset.map_or(self.view.logical, |offset| {
            game_projection::camera_target(projection, player_pos + offset, pie.map.bounds)
        });
        let follow_alpha = (dt * 8.0).clamp(0.0, 1.0);
        // Follow the unshaken logical point, regardless of the current projection.
        let follow = GridProjection::follow_center(self.view.logical, clamped, follow_alpha);

        // 3. Advance deterministic 20 Hz (`0.05 s`) fixed ticks on `script_runtime` so `after N ticks emit` timers fire!
        pie.fixed_tick_accum += dt;
        while pie.fixed_tick_accum >= 0.05 {
            pie.fixed_tick_accum -= 0.05;
            let (Some(world_tick), Some(next_script_tick)) = (
                pie.world_tick.checked_add(1),
                pie.script_tick.checked_add(1),
            ) else {
                self.last_error_banner = Some("Play tick limit reached. Restart Play.".into());
                return;
            };
            pie.world_tick = world_tick;
            let tick = pie.script_tick;
            pie.script_tick = next_script_tick;
            pie.sample_script_player();
            let pool_opt = pie
                .session
                .app
                .resources
                .get::<engine_core::jobs::JobPool>();
            let tick_out = pie.script_runtime.step_tick(tick, &[], pool_opt);
            pie.apply_script_tick(&self.registry, &tick_out);
            for cue in tick_out.dialogue {
                let speaker = speaker_name_for_scene_id(&pie.session, SceneEntityId(cue.from));
                pie.scripted_dialogue = Some((speaker, cue.text));
            }
        }
        // The shake after the last script tick, as the exported game shows it.
        pie.camera_shake = pie.scene_camera.shown();
        if let Err(error) = self.view.focus(follow, pie.camera_shake) {
            self.last_error_banner = Some(error.to_string());
        }

        // 4. Check proximity to scripted objects, NPCs, and Signposts for live speech bubble!
        if let Some(ref dlg) = pie.scripted_dialogue {
            pie.active_interaction = Some(dlg.clone());
        } else if let Some(target) = pie.interactable(player_pos) {
            pie.active_interaction = Some((
                speaker_name_for_scene_id(&pie.session, target),
                "Press E or Space to interact (runs `.pscript` on authority tick)".to_owned(),
            ));
        } else {
            let mut nearest_msg: Option<(f32, String, String)> = None;
            for (_, npc_pos, name, greeting) in &npc_updates {
                let d = npc_pos.distance(player_pos);
                if d <= ts * 1.65 && nearest_msg.as_ref().is_none_or(|(best, _, _)| d < *best) {
                    nearest_msg = Some((d, name.clone(), greeting.clone()));
                }
            }
            for (sign_pos, label, caption) in &sign_captions {
                let d = sign_pos.distance(player_pos);
                if d <= ts * 1.45 && nearest_msg.as_ref().is_none_or(|(best, _, _)| d < *best) {
                    nearest_msg = Some((d, label.clone(), caption.clone()));
                }
            }
            pie.active_interaction = nearest_msg.map(|(_, who, text)| (who, text));
        }
    }

    /// Sends a validated `patina.interact` intent targeting `target_id` into the active Play-In-Editor
    /// fixed-tick `ScriptRuntime` and returns the emitted `(speaker, dialogue_line)`, if any!
    pub fn interact_with_entity_in_play(
        &mut self,
        target_id: SceneEntityId,
    ) -> Option<(String, String)> {
        let pie = self.pie.as_mut()?;
        if let Ok(req_bytes) = serde_json::to_vec(&PieClientPacket::Interact {
            target: target_id.0,
        }) {
            let _ = pie.client_transport.send(req_bytes);
        }
        let mut target_u64 = target_id.0;
        for ev in pie.server_transport.poll_events() {
            if let NetEvent::Binary(bytes) = ev
                && let Ok(PieClientPacket::Interact { target }) = serde_json::from_slice(&bytes)
            {
                target_u64 = target;
            }
        }
        let seq = pie.next_intent_seq;
        pie.next_intent_seq = pie.next_intent_seq.saturating_add(1);
        let tick = pie.script_tick;
        pie.script_tick = pie.script_tick.saturating_add(1);

        pie.sample_script_player();
        let pool_opt = pie
            .session
            .app
            .resources
            .get::<engine_core::jobs::JobPool>();
        let out = pie.script_runtime.step_tick(
            tick,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: seq,
                target: target_u64,
            }],
            pool_opt,
        );
        pie.apply_script_tick(&self.registry, &out);
        let mut latest = None;
        for cue in out.dialogue {
            let speaker = speaker_name_for_scene_id(&pie.session, SceneEntityId(cue.from));
            latest = Some((speaker, cue.text));
        }
        if let Some(ref pair) = latest {
            if let Ok(resp_bytes) = serde_json::to_vec(&PieServerPacket::Dialogue {
                speaker: pair.0.clone(),
                text: pair.1.clone(),
            }) {
                let _ = pie.server_transport.send(resp_bytes);
            }
            for ev in pie.client_transport.poll_events() {
                if matches!(ev, NetEvent::Binary(_)) {
                    pie.loopback_frames_exchanged = pie.loopback_frames_exchanged.saturating_add(1);
                }
            }
            pie.scripted_dialogue = Some(pair.clone());
            pie.active_interaction = Some(pair.clone());
        }
        latest
    }

    /// Sends a validated `patina.interact` intent targeting `target_id` in Play-In-Editor and returns
    /// **all** emitted `(speaker, dialogue_line)` cues in authoritative emission order.
    pub fn interact_with_entity_in_play_all_lines(
        &mut self,
        target_id: SceneEntityId,
    ) -> Vec<(String, String)> {
        let Some(pie) = self.pie.as_mut() else {
            return Vec::new();
        };
        if let Ok(req_bytes) = serde_json::to_vec(&PieClientPacket::Interact {
            target: target_id.0,
        }) {
            let _ = pie.client_transport.send(req_bytes);
        }
        let mut target_u64 = target_id.0;
        for ev in pie.server_transport.poll_events() {
            if let NetEvent::Binary(bytes) = ev
                && let Ok(PieClientPacket::Interact { target }) = serde_json::from_slice(&bytes)
            {
                target_u64 = target;
            }
        }
        let seq = pie.next_intent_seq;
        pie.next_intent_seq = pie.next_intent_seq.saturating_add(1);
        let tick = pie.script_tick;
        pie.script_tick = pie.script_tick.saturating_add(1);
        pie.sample_script_player();
        let pool_opt = pie
            .session
            .app
            .resources
            .get::<engine_core::jobs::JobPool>();
        let out = pie.script_runtime.step_tick(
            tick,
            &[InteractionIntent {
                session: "local".to_owned(),
                sequence: seq,
                target: target_u64,
            }],
            pool_opt,
        );
        pie.apply_script_tick(&self.registry, &out);
        let mut lines = Vec::with_capacity(out.dialogue.len());
        for cue in out.dialogue {
            let speaker = speaker_name_for_scene_id(&pie.session, SceneEntityId(cue.from));
            lines.push((speaker, cue.text));
        }
        if let Some(last) = lines.last().cloned() {
            pie.scripted_dialogue = Some(last.clone());
            pie.active_interaction = Some(last);
        }
        lines
    }

    /// Dispatches a `patina.ui_action(player, verb, arg)` intent over `LoopbackTransport` targeting
    /// `target_id` inside the active Play-In-Editor session and returns all emitted dialogue cues.
    pub fn send_ui_action_in_play(
        &mut self,
        target_id: SceneEntityId,
        verb: &str,
        arg: &str,
    ) -> Vec<(String, String)> {
        let Some(pie) = self.pie.as_mut() else {
            return Vec::new();
        };
        if let Ok(req_bytes) = serde_json::to_vec(&PieClientPacket::UiAction {
            target: target_id.0,
            verb: verb.to_owned(),
            arg: arg.to_owned(),
        }) {
            let _ = pie.client_transport.send(req_bytes);
        }
        let mut target_u64 = target_id.0;
        let mut decoded_verb = verb.to_owned();
        let mut decoded_arg = arg.to_owned();
        for ev in pie.server_transport.poll_events() {
            if let NetEvent::Binary(bytes) = ev
                && let Ok(PieClientPacket::UiAction {
                    target,
                    verb: v,
                    arg: a,
                }) = serde_json::from_slice(&bytes)
            {
                target_u64 = target;
                decoded_verb = v;
                decoded_arg = a;
            }
        }
        let seq = pie.next_intent_seq;
        pie.next_intent_seq = pie.next_intent_seq.saturating_add(1);
        let tick = pie.script_tick;
        pie.script_tick = pie.script_tick.saturating_add(1);
        pie.sample_script_player();
        let pool_opt = pie
            .session
            .app
            .resources
            .get::<engine_core::jobs::JobPool>();
        let out = pie.script_runtime.step_tick_with_ui_actions(
            tick,
            &[],
            &[engine_script::UiActionIntent {
                session: "local".to_owned(),
                sequence: seq,
                target: target_u64,
                verb: decoded_verb,
                arg: decoded_arg,
            }],
            pool_opt,
        );
        pie.apply_script_tick(&self.registry, &out);
        let mut lines = Vec::with_capacity(out.dialogue.len());
        for cue in out.dialogue {
            let speaker = speaker_name_for_scene_id(&pie.session, SceneEntityId(cue.from));
            lines.push((speaker, cue.text));
        }
        if let Some(last) = lines.last().cloned() {
            pie.scripted_dialogue = Some(last.clone());
            pie.active_interaction = Some(last);
        }
        lines
    }

    /// Exports the active Play-In-Editor `RuntimeCheckpoint` as deterministic JSON (`SCRIPTING_DESIGN.md` §Saves).
    pub fn export_play_checkpoint_json(&self) -> Result<String, String> {
        let pie = self
            .pie
            .as_ref()
            .ok_or_else(|| "Play-In-Editor is not active.".to_owned())?;
        serde_json::to_string_pretty(&pie.script_runtime.checkpoint())
            .map_err(|e| format!("Failed to serialize Play checkpoint: {e}"))
    }

    /// Starts Play-In-Editor on the current scene and restores a saved `RuntimeCheckpoint` JSON,
    /// preserving partially-drained per-instance `state` and session deduplication cursors across a full restart!
    pub fn start_play_from_checkpoint_json(
        &mut self,
        checkpoint_json: &str,
    ) -> Result<u64, String> {
        let ckpt: engine_script::RuntimeCheckpoint = serde_json::from_str(checkpoint_json)
            .map_err(|e| format!("Invalid Play checkpoint JSON: {e}"))?;
        let fork_us = self.start_play().map_err(|e| e.to_string())?;
        let pie = self
            .pie
            .as_mut()
            .ok_or_else(|| "Play-In-Editor failed to initialize.".to_owned())?;
        pie.script_runtime.restore(ckpt.clone())?;
        pie.script_tick = ckpt.completed_tick.saturating_add(1);
        pie.next_intent_seq = ckpt
            .accepted_session_seq
            .get("local")
            .copied()
            .unwrap_or(0)
            .saturating_add(1);
        Ok(fork_us)
    }

    /// Interacts with the closest scripted entity in Play-In-Editor (`E` / `Space` / `Interact` button).
    pub fn interact_with_nearest_in_play(&mut self) -> Option<(String, String)> {
        self.interact_with_entity_in_play(self.nearest_play_target()?)
    }

    pub(crate) fn nearest_play_target(&self) -> Option<SceneEntityId> {
        let pie = self.pie.as_ref()?;
        let player_pos = pie
            .session
            .world()
            .get::<&Transform>(pie.player_entity)
            .ok()?
            .position
            .truncate();
        pie.interactable(player_pos)
    }

    // ---------------- Patina Script Authoring API (`T-21` S1) ----------------

    /// Files' "Make an editable copy in Scripts" for the installed dialogue kit: opens the
    /// project's editable copy at [`EDITABLE_LIBRARY_COPY`], made from the starter template only
    /// when there is no script there. A copy Studio holds opens as held; a file it can read but
    /// holds no copy of is loaded with its own text, as a Files open loads it; one it cannot load
    /// is refused in validation's words, covering nothing, as opening it from Files is.
    pub fn make_editable_library_copy(&mut self) {
        let rel = EDITABLE_LIBRARY_COPY;
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.load_unheld_script(rel) else {
            return;
        };
        // Browser Studio keeps making the copy over whatever it holds there, as before.
        let make = cfg!(target_family = "wasm") || !self.scripts.drafts.documents.contains_key(rel);
        if make {
            let doc = ScriptDocument::new(
                rel.to_owned(),
                BehaviorTemplateKind::TalkingCharacter.template_source(),
                false,
                &self.scripts.drafts.behavior_registry,
            );
            self.scripts.drafts.documents.insert(rel.to_owned(), doc);
            self.scripts.recompile_all_package();
        }
        #[cfg(not(target_family = "wasm"))]
        self.expect_script_file(rel);
        self.files.register_script_entry(rel, false);
        self.open_project_file(rel);
    }

    /// Records what is at script `rel`'s path now for a draft Studio made there without reading
    /// it ([`ScriptDocument::expect_file_under`]).
    #[cfg(not(target_family = "wasm"))]
    fn expect_script_file(&mut self, rel: &str) {
        if !Self::path_has_storage_root(self.files.project_root.as_deref(), &self.scene_path) {
            return;
        }
        let root = self
            .files
            .project_root
            .clone()
            .unwrap_or_else(|| ScriptWorkspaceState::project_root_for_scene(&self.scene_path));
        if let Some(doc) = self.scripts.drafts.documents.get_mut(rel) {
            doc.expect_file_under(&root);
        }
    }

    /// Attaches a starter `.pscript` template (`Talking character`, `Toggle a marker`, or `Empty script`)
    /// to `entity_id` as an undoable scene command and returns the attached `asset_path`.
    pub fn attach_behavior_template(
        &mut self,
        entity_id: SceneEntityId,
        template: BehaviorTemplateKind,
        reuse_default_path: bool,
    ) -> Result<String, SceneSdkError> {
        self.guard_map_edit("Attach Behavior")?;
        let slug_opt = if reuse_default_path {
            None
        } else {
            Some(format!("entity_{}", entity_id.0))
        };
        // A file already at the template's path that Studio could not load is refused, attaching
        // nothing, rather than held as the template, which Play would run and Save would write.
        // One it can read but holds no copy of (fixed outside Studio since the project opened)
        // is loaded as opening it from Files loads it, so its own text is attached.
        #[cfg(not(target_family = "wasm"))]
        let _generation = {
            let template_path = self
                .scripts
                .template_script_path(template, slug_opt.as_deref());
            self.load_unheld_script(&template_path).map_err(|reason| {
                SceneSdkError::ValidationFailed {
                    component: "patina.behavior".to_owned(),
                    field: "asset".to_owned(),
                    reason,
                }
            })?
        };
        let path = self
            .scripts
            .ensure_template_script(template, slug_opt.as_deref());
        #[cfg(not(target_family = "wasm"))]
        self.expect_script_file(&path);
        self.set_behavior(entity_id, Some(&path))?;
        self.scripts.owner_entity = Some(entity_id);
        self.scripts.active_script = Some(path.clone());
        self.files.register_script_entry(&path, false);
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!(
                "Attached `{path}` ({}) to entity #{}.",
                template.label(),
                entity_id.0
            ),
        );
        Ok(path)
    }

    /// Attaches an existing project `.pscript` asset to `entity_id` while preserving its source.
    pub fn attach_existing_behavior(
        &mut self,
        entity_id: SceneEntityId,
        asset_path: &str,
    ) -> Result<(), SceneSdkError> {
        self.guard_map_edit("Attach Existing Behavior")?;
        self.set_behavior(entity_id, Some(asset_path))?;
        self.scripts.owner_entity = Some(entity_id);
        self.scripts.active_script = Some(asset_path.to_owned());
        self.refresh_validation();
        Ok(())
    }

    /// Removes `"patina.behavior"` from `entity_id` undoably.
    pub fn detach_behavior_from_entity(
        &mut self,
        entity_id: SceneEntityId,
    ) -> Result<(), SceneSdkError> {
        self.guard_map_edit("Remove Behavior")?;
        self.set_behavior(entity_id, None)?;
        self.refresh_validation();
        Ok(())
    }

    /// Attaches script `asset` to `entity_id` as its whole `patina.behavior` (dropping the old
    /// behaviour's params), or removes it, as one undo entry of the shared edits MCP sends:
    /// `component.remove` of `patina.behavior` when the entity has one, then `component.set` of
    /// its `asset`. Removing a behaviour the entity does not have records nothing.
    fn set_behavior(
        &mut self,
        entity_id: SceneEntityId,
        asset: Option<&str>,
    ) -> Result<(), SceneSdkError> {
        const BEHAVIOR: &str = "patina.behavior";
        let record = self
            .doc
            .entity(entity_id)
            .ok_or(SceneSdkError::UnknownEntity(entity_id.0))?;
        let mut edits = Vec::new();
        if record.components.contains_key(BEHAVIOR) {
            edits.push(SceneEdit::RemoveComponent {
                entity: entity_id,
                component: BEHAVIOR.into(),
            });
        }
        let label = match asset {
            Some(asset) => {
                edits.push(SceneEdit::Set {
                    entity: entity_id,
                    component: BEHAVIOR.into(),
                    field: "asset".into(),
                    value: json!(asset),
                });
                format!("Attach behavior `{asset}` to #{}", entity_id.0)
            }
            None => format!("Remove behavior from #{}", entity_id.0),
        };
        if edits.is_empty() {
            return Ok(());
        }
        SceneEdit::execute_all(
            &edits,
            &label,
            &mut self.undo,
            &mut self.doc,
            &self.registry,
            &self.prefabs,
            None,
        )
    }

    /// Opens `asset_path` in the Script Workspace for `entity_id` (and registers/focuses its persistent Document Tab!).
    pub fn open_script_for_entity(&mut self, entity_id: SceneEntityId, asset_path: &str) {
        // One identity for every step: an asset separated by backslashes (which validation
        // reports) opens the script its `/` path names, as the checks, the Files entry and the
        // tab already did.
        let rel = asset_path.replace('\\', "/");
        if self.check_project_rel(&rel).is_err() {
            return;
        }
        // A script Studio could not load is refused; one it can read but holds no copy of (fixed
        // outside Studio since the project opened) is loaded as a Files open loads it.
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.load_unheld_script(&rel) else {
            return;
        };
        self.secondary_selection.clear();
        self.selected_entity = Some(entity_id);
        self.files.register_script_entry(&rel, false);
        self.files.open_or_focus_tab(OpenTabKind::Script {
            rel_path: rel.clone(),
        });
        self.scripts.open_script(&rel, Some(entity_id));
    }

    /// Applies `op` to the active script through the edit path MCP's `script_edit` shares
    /// ([`engine_script::drafts::ScriptDrafts::apply`]): it re-links the package, clears any
    /// resolved cold-Play banner, and hot-reloads into `LivePieRuntime` if a preview is running
    /// and the new draft builds compatibly (otherwise keeping the last-known-good revision
    /// running). A refused edit changes nothing and says why in the error banner. Returns
    /// whether the script changed.
    fn edit_active_script(&mut self, op: engine_script::drafts::ScriptOp) -> bool {
        match self.try_edit_active_script(op) {
            Ok(changed) => changed,
            Err(refused) => {
                log::warn!("{refused}");
                self.last_error_banner = Some(refused.message);
                false
            }
        }
    }

    /// [`Self::edit_active_script`], handing a refusal back instead of showing it. `Ok(false)`
    /// when no script is open or nothing changed.
    pub(crate) fn try_edit_active_script(
        &mut self,
        op: engine_script::drafts::ScriptOp,
    ) -> Result<bool, engine_script::drafts::ScriptDraftError> {
        let Some(active_path) = self.scripts.active_script.clone() else {
            return Ok(false);
        };
        if !self.scripts.drafts.documents.contains_key(&active_path) {
            return Ok(false);
        }
        let applied = self.scripts.drafts.apply(&active_path, None, op, false)?;
        if applied.changed {
            self.sync_active_script_after_edit(&active_path);
        }
        Ok(applied.changed)
    }

    /// Replaces the active `.pscript` source with `new_source` (`Self::edit_active_script`).
    pub fn update_active_script_source(&mut self, new_source: String) {
        self.edit_active_script(engine_script::drafts::ScriptOp::Text {
            span: None,
            text: new_source,
        });
    }

    /// Edits a `Say` card's dialogue literal in the active `.pscript` losslessly.
    pub fn edit_active_script_card_say(&mut self, literal_span: Span, new_text: &str) {
        self.edit_active_script(engine_script::drafts::ScriptOp::CardSay {
            span: literal_span,
            text: new_text.to_owned(),
        });
    }

    /// Toggles a boolean `set <state> = true|false` card literal in the active `.pscript`.
    pub fn toggle_active_script_card_bool(&mut self, value_span: Span, new_val: bool) {
        self.edit_active_script(engine_script::drafts::ScriptOp::CardBool {
            span: value_span,
            value: new_val,
        });
    }

    /// Appends a new `Say` card to the end of `handler_span` in the active `.pscript`.
    pub fn append_active_script_card_say(&mut self, handler_span: Span, line_text: &str) {
        self.edit_active_script(engine_script::drafts::ScriptOp::CardAppend {
            handler: handler_span,
            text: line_text.to_owned(),
        });
    }

    /// Inserts a starter snippet into the first handler (or before final `end`) of the active `.pscript`.
    pub fn insert_snippet_into_active_script(&mut self, snippet: engine_script::drafts::Snippet) {
        self.edit_active_script(engine_script::drafts::ScriptOp::Snippet(snippet));
    }

    /// Applies the `QuickFix` on the currently selected (or first) script diagnostic!
    pub fn apply_selected_script_quick_fix(&mut self) -> bool {
        let span = self.scripts.active_doc().and_then(|d| {
            let idx = self.scripts.selected_diagnostic.unwrap_or(0);
            d.compile
                .diagnostics
                .get(idx)
                .or_else(|| d.compile.diagnostics.first())
                .filter(|diag| diag.quick_fix.is_some())
                .map(|diag| diag.span)
        });
        let Some(span) = span else {
            return false;
        };
        self.edit_active_script(engine_script::drafts::ScriptOp::QuickFix { span });
        true
    }

    /// Undoes the latest `.pscript` buffer edit on the active script.
    pub fn undo_script(&mut self) -> bool {
        if self.scripts.active_doc().is_none_or(|d| d.undo_len() == 0) {
            return false;
        }
        self.edit_active_script(engine_script::drafts::ScriptOp::Undo)
    }

    /// Redoes the latest undone `.pscript` buffer edit on the active script.
    pub fn redo_script(&mut self) -> bool {
        if self.scripts.active_doc().is_none_or(|d| d.redo_len() == 0) {
            return false;
        }
        self.edit_active_script(engine_script::drafts::ScriptOp::Redo)
    }

    pub(crate) fn sync_active_script_after_edit(&mut self, active_path: &str) {
        let Some(doc) = self.scripts.drafts.documents.get(active_path) else {
            return;
        };
        if doc.error_count() == 0 {
            self.scripts.blocked_play_banner = None;
            self.scripts.selected_diagnostic = None;
            self.hot_reload_script(active_path);
        } else {
            self.scripts.selected_diagnostic = Some(0);
        }
    }

    /// Hot-reloads held script `path` into a running Play at its next tick boundary when its
    /// draft compiles and stays compatible; otherwise Play keeps the last good revision.
    pub(crate) fn hot_reload_script(&mut self, path: &str) {
        let Some(doc) = self.scripts.drafts.documents.get(path) else {
            return;
        };
        if doc.error_count() == 0
            && let (Some(pie), Some(art)) = (&mut self.pie, doc.compile.artifact.clone())
            && pie.script_runtime.hot_reload_behavior(art).is_ok()
        {
            pie.running_script_revs
                .insert(path.to_owned(), doc.draft_rev);
        }
    }

    /// Each held script's revision and saved revision, to tell what a pump changed.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn script_revisions(&self) -> BTreeMap<String, (u64, Option<u64>)> {
        self.scripts
            .drafts
            .documents
            .iter()
            .map(|(rel, d)| (rel.clone(), (d.draft_rev, d.saved_rev)))
            .collect()
    }

    /// Prepares the Studio Script Workspace showcase (`--script-cards` / `--script-text`):
    /// attaches `Talking character` to Rowan, customizes the first `Say` card, opens `view_mode`,
    /// and runs the offline `F1` manual `say` example preview!
    pub fn apply_script_showcase(&mut self, view_mode: ScriptViewMode) {
        if let Some(rowan_id) = self.selected_entity {
            if let Ok(path) = self.attach_behavior_template(
                rowan_id,
                BehaviorTemplateKind::TalkingCharacter,
                true,
            ) {
                self.open_script_for_entity(rowan_id, &path);
            }
            if let Some(span) = self.scripts.active_doc().and_then(|d| {
                d.cards.first().and_then(|g| {
                    g.cards.iter().find_map(|c| match &c.kind {
                        ScriptCardKind::If { then_cards, .. } => {
                            then_cards.iter().find_map(|tc| match &tc.kind {
                                ScriptCardKind::Say { literal_span, .. } => *literal_span,
                                _ => None,
                            })
                        }
                        _ => None,
                    })
                })
            }) {
                self.edit_active_script_card_say(
                    span,
                    "Welcome to Meadowbrook! The old stone bridge is east of here.",
                );
            }
        }
        self.scripts.view_mode = view_mode;
        self.scripts.help_open = true;
        self.scripts.selected_manual_symbol = "say".to_owned();
        let _ = self.scripts.run_selected_manual_example();
    }

    /// Prepares the Broken Cold-Play showcase (`--script-broken-play`):
    /// attaches `guide.pscript` to Rowan with `say "..." to playr` (`PS0102`), opens `Text` view,
    /// runs the offline `F1` manual preview, and triggers `start_play()` so the blocked-Play banner
    /// and 1-click `Change to player` QuickFix card are displayed!
    pub fn apply_script_broken_play_showcase(&mut self) {
        self.apply_script_showcase(ScriptViewMode::Text);
        let broken_src = r#"# Rowan, the guide in Meadowbrook.
# Greets every visitor once, then shares directions to the eastern bridge.
object Guide
  param greeting: Text = "Welcome to Meadowbrook!"
  state greeted: Bool = false

  on interact(player)
    if not greeted
      say greeting to player
      set greeted = true
    else
      call farewell(player: player)
    end
  end

  proc farewell(player: Entity)
    say "The old bridge is east, past the tall grass." to playr
  end
end
"#;
        self.update_active_script_source(broken_src.to_owned());
        let _ = self.start_play();
    }

    /// Stops Play-In-Editor (`Esc` / `Stop`), discarding all temporary runtime state and
    /// restoring `self.doc`, the saved logical camera center, `self.selected_entity`, `self.active_tool`,
    /// `self.simple_tab`, and keyboard focus intact (`T-28`).
    pub fn stop_play(&mut self) {
        if let Some(pie) = self.pie.take() {
            #[cfg(not(target_family = "wasm"))]
            {
                self.autosave_clock = Some(web_time::Instant::now());
            }
            pie.server_transport.close("stop_play");
            pie.client_transport.close("stop_play");
            if pie.map.space == Space::TwoD {
                self.follow_game_projection();
                self.focus_camera(pie.saved_logical_center);
            }
            self.secondary_selection.clear();
            // An agent sharing the map may have deleted it during Play.
            self.selected_entity = pie
                .saved_selection
                .filter(|id| self.doc.entities.contains_key(id));
            self.active_tool = pie.saved_tool;
            self.simple_tab = pie.saved_simple_tab;
            self.scripts.surface = pie.saved_surface;
            self.restore_focus_after_stop = true;
            pie.session.stop();
            self.first_steps.note_played();
            self.log(
                LogLevel::Info,
                "Stopped Play-In-Editor — authoring scene, tool, camera, selection, and focus restored.",
            );
        }
    }

    /// Executes a `CommandAction` selected from the `Ctrl+P` Command Palette or menu bar.
    pub fn execute_command_action(&mut self, action: CommandAction) {
        use engine_scene::viewport::studio::{Drawer, FileFocus, StudioPatch, Theme};
        use engine_scene::viewport::{Camera3dPatch, ViewportOp};
        if action.needs_2d_map() && document_space(&self.doc) == Space::ThreeD {
            self.last_error_banner = Some("This needs a 2D map, and the open map is 3D.".into());
            return;
        }
        match action {
            CommandAction::OpenStartScreen => self.open_modal(StudioModal::StartScreen),
            CommandAction::LoadSampleScene => self.request_open_sample(),
            CommandAction::NewBlankScene => self.open_modal(StudioModal::NewScene {
                space: Space::TwoD,
                refused: None,
                name: "New Meadow".to_owned(),
                tile_size: 32,
            }),
            CommandAction::OpenSceneModal => {
                #[cfg(not(target_family = "wasm"))]
                let default_path = self.scene_path.display().to_string();
                #[cfg(target_family = "wasm")]
                let default_path = "scenes/meadowbrook_sample.scene.json".to_owned();
                self.open_modal(StudioModal::OpenScene {
                    input_path: default_path,
                });
            }
            CommandAction::ImportLdtkModal => {
                self.open_modal(StudioModal::ImportLdtk {
                    input_path: "crates/engine/examples/overworld.ldtk".to_owned(),
                    level_name: String::new(),
                });
            }
            CommandAction::SaveScene =>
            {
                #[cfg(not(target_family = "wasm"))]
                if !self.has_open_workspace() {
                    self.pending_unrooted_save = Some(UnrootedSaveFollowUp::StayOpen);
                } else if let Some(tab) = self.files.open_tabs.get(self.files.active_tab).cloned() {
                    self.last_error_banner = self.save_document(&tab).err().map(|e| e.to_string());
                }
            }
            CommandAction::SaveAll =>
            {
                #[cfg(not(target_family = "wasm"))]
                if !self.has_open_workspace() {
                    self.pending_unrooted_save = Some(UnrootedSaveFollowUp::StayOpen);
                } else if let Err(e) = self.save_all_documents() {
                    self.last_error_banner = Some(e.to_string());
                }
            }
            CommandAction::SaveSceneAsModal => {
                #[cfg(not(target_family = "wasm"))]
                if !self.has_open_workspace() {
                    self.pending_unrooted_save = Some(UnrootedSaveFollowUp::StayOpen);
                    return;
                }
                #[cfg(not(target_family = "wasm"))]
                let default_path = self.scene_path.display().to_string();
                #[cfg(target_family = "wasm")]
                let default_path = "scenes/meadowbrook_sample.scene.json".to_owned();
                self.open_modal(StudioModal::SaveSceneAs {
                    input_path: default_path,
                });
            }
            CommandAction::Undo | CommandAction::Redo if self.script_history_active() => {
                if self.history_script().is_none() {
                    self.last_error_banner = Some(
                        "Select the script tab again before undoing or redoing its edits.".into(),
                    );
                } else if action == CommandAction::Undo {
                    self.undo_script();
                } else {
                    self.redo_script();
                }
            }
            CommandAction::Undo => {
                let _ = self.undo();
            }
            CommandAction::Redo => {
                let _ = self.redo();
            }
            CommandAction::SelectTool(t) => self.set_workspace(StudioPatch {
                tool: Some(t.into()),
                ..Default::default()
            }),
            CommandAction::SelectLayerGround => self.active_layer = "Ground".to_owned(),
            CommandAction::SelectLayerDecor => self.active_layer = "Decor".to_owned(),
            CommandAction::SelectLayerCollision => self.active_layer = "Collision".to_owned(),
            CommandAction::TogglePlayStop => self.set_workspace(StudioPatch {
                playing: Some(self.pie.is_none()),
                ..Default::default()
            }),
            CommandAction::ToggleUiMode => self.set_workspace(StudioPatch {
                drawer: Some(if self.ui_mode == UiMode::Simple {
                    self.shown_drawer().into()
                } else {
                    Drawer::Closed
                }),
                ..Default::default()
            }),
            CommandAction::ToggleFocusView => self.set_workspace(StudioPatch {
                focus: Some(!self.focus_map_view),
                ..Default::default()
            }),
            CommandAction::ToggleProjection => {
                let target = match self.camera().projection {
                    GridProjection::Orthogonal => GridProjection::Isometric2to1,
                    GridProjection::Isometric2to1 => GridProjection::Orthogonal,
                };
                if let Err(error) = self.set_projection(target) {
                    self.last_error_banner = Some(error.to_string());
                }
            }
            CommandAction::ToggleTheme => self.set_workspace(StudioPatch {
                theme: Some(if self.theme == StudioTheme::PatinaDark {
                    Theme::Light
                } else {
                    Theme::Dark
                }),
                ..Default::default()
            }),
            CommandAction::ToggleGrid => self.set_workspace(StudioPatch {
                grid: Some(!self.view.camera.show_grid),
                ..Default::default()
            }),
            CommandAction::ToggleCollisionOverlay => self.set_workspace(StudioPatch {
                collision: Some(!self.view.camera.show_collision),
                ..Default::default()
            }),
            CommandAction::ToggleBounds => self.set_workspace(StudioPatch {
                bounds: Some(!self.view.camera.show_bounds),
                ..Default::default()
            }),
            CommandAction::ToggleCameraFrame => self.set_workspace(StudioPatch {
                camera_frame: Some(!self.view.camera.show_camera_frame),
                ..Default::default()
            }),
            CommandAction::ToggleSnapToGrid => self.set_workspace(StudioPatch {
                snap: Some(!self.snap_to_grid),
                ..Default::default()
            }),
            CommandAction::ToggleView3d => {
                self.set_workspace(StudioPatch {
                    view_3d: Some(!self.view_3d_active()),
                    ..Default::default()
                });
            }
            CommandAction::ToggleGizmoSpace => {
                use engine_scene::viewport::studio::GizmoSpace;
                let next_space = match self.gizmo_space {
                    GizmoSpace::Local => GizmoSpace::World,
                    GizmoSpace::World => GizmoSpace::Local,
                };
                self.set_workspace(StudioPatch {
                    gizmo_space: Some(next_space),
                    ..Default::default()
                });
            }
            CommandAction::ToggleRenderer3dResolution => {
                use engine_scene::viewport::{Renderer3dPatch, Renderer3dResolution};
                let next_res = match self.renderer_3d().resolution {
                    Renderer3dResolution::PixelArt => Renderer3dResolution::Native,
                    Renderer3dResolution::Native => Renderer3dResolution::PixelArt,
                };
                self.apply_workspace(&[ViewportOp::SetRenderer3d {
                    renderer: Renderer3dPatch {
                        resolution: Some(next_res),
                        ..Default::default()
                    },
                }]);
            }
            CommandAction::ResetRenderer3d => {
                use engine_scene::viewport::Renderer3dPatch;
                self.apply_workspace(&[ViewportOp::SetRenderer3d {
                    renderer: Renderer3dPatch {
                        reset_defaults: Some(true),
                        ..Default::default()
                    },
                }]);
            }
            CommandAction::ResetCameraView => {
                if self.view_3d_active() {
                    self.apply_workspace(&[ViewportOp::SetCamera3d {
                        camera: Camera3dPatch {
                            frame_selection: Some(true),
                            ..Default::default()
                        },
                    }]);
                } else {
                    self.focus_camera(Vec2::ZERO);
                    self.pending_fit_to_map = true;
                }
            }
            CommandAction::ShowControlsHelp => self.open_modal(StudioModal::ControlsHelp),
            CommandAction::FindProjectFile | CommandAction::ToggleProjectFiles => {
                self.set_workspace(StudioPatch {
                    focus: Some(false),
                    project: Some(true),
                    hierarchy: Some(false),
                    files_focus: Some(if matches!(action, CommandAction::FindProjectFile) {
                        FileFocus::Search
                    } else {
                        FileFocus::Tree
                    }),
                    ..Default::default()
                });
            }
            CommandAction::DeleteSelectedEntity => {
                let _ = self.delete_selected_entity();
            }
            CommandAction::ToggleSharingWithAgents => {
                #[cfg(not(target_family = "wasm"))]
                self.toggle_sharing();
                #[cfg(target_family = "wasm")]
                {
                    self.last_error_banner = Some(
                        "Sharing a map with agents needs desktop Studio; the browser cannot host it."
                            .to_owned(),
                    );
                }
            }
        }
    }

    // ---------------- Project Files & Persistent Document Tabs (`T-35`) ----------------

    /// `path`'s key as written: relative to the project folder when it starts with it, else the
    /// whole path.
    #[cfg(not(target_family = "wasm"))]
    fn written_map_key(&self, path: &Path) -> String {
        self.files
            .project_root
            .as_ref()
            .and_then(|root| path.strip_prefix(root).ok())
            .unwrap_or(path)
            .to_string_lossy()
            .replace('\\', "/")
    }

    /// The spelling a map of the current project is held under, so that one map has one tab
    /// key, held copy and save target however its folder is spelled (through `..` or a link),
    /// as reopening a project compares folders. Studio works it out once for each path it is
    /// given to open or save, before anything is written. It applies to a path written inside
    /// the project folder, as Open Scene counts a path as the project's, whose folder resolves
    /// inside the resolved project folder:
    /// - a path whose key as written already names the map shown, a map held in another tab or
    ///   a map tab (one whose held copy was dropped is loaded again when shown), or that is
    ///   spelled as Files spells it (`<project folder>/<folder>/<file>`, the folder
    ///   as resolved; its scan skips links), keeps its spelling, as before;
    /// - otherwise, when `path` names the file of the map shown or of a map held in another tab
    ///   under a spelling inside the project folder (the same file name in the same folder,
    ///   compared as resolved): that map's spelling;
    /// - otherwise, a path written with an empty, `.` or `..` segment: Files' spelling.
    ///
    /// Any other path is kept as written: one not written inside the project folder, one whose
    /// folder does not resolve (missing, or unreadable) or resolves elsewhere (a `..` that
    /// climbs out of the project, or a link that leads out), and a plain path to a map no tab
    /// holds (through a link inside the project, it keeps the link's spelling, as before). A
    /// map file that is itself a link is never resolved, so it keeps its own name; its recovery
    /// copy sits beside it.
    ///
    /// Open Scene takes this spelling: a path through a folder that does not exist names no
    /// file. Save Scene As takes [`Self::save_as_spelling`].
    #[cfg(not(target_family = "wasm"))]
    fn in_project_spelling(&self, path: &Path) -> PathBuf {
        self.map_spelling(path, false)
    }

    /// The spelling a Save Scene As to `path` holds the map under, and checks for unsaved edits
    /// in another tab, before anything is written: [`Self::in_project_spelling`]'s, with a
    /// folder the save makes (`newdir/../scenes/…`, `newdir/sub/..`) judged as it resolves once
    /// made ([`folder_once_created`]), so the path is spelled as its twin through an existing
    /// folder is (that map's spelling, or Files').
    ///
    /// Only where a `..` after a link is taken from where the link leads (Unix). Elsewhere
    /// (Windows) a `..` is taken by its spelling before any link: such a folder resolves before
    /// the write when the folder it climbs back to exists, and is otherwise kept as written.
    #[cfg(not(target_family = "wasm"))]
    fn save_as_spelling(&self, path: &Path) -> PathBuf {
        self.map_spelling(path, cfg!(unix))
    }

    /// [`Self::in_project_spelling`], judging a folder that does not resolve as it resolves once
    /// a save has made it when `folders_made`.
    #[cfg(not(target_family = "wasm"))]
    fn map_spelling(&self, path: &Path, folders_made: bool) -> PathBuf {
        let written = || path.to_path_buf();
        let Some(root) = &self.files.project_root else {
            return written();
        };
        let (Some(folder), Some(name), Ok(rel)) =
            (path.parent(), path.file_name(), path.strip_prefix(root))
        else {
            return written();
        };
        let key = rel.to_string_lossy().replace('\\', "/");
        let tab = |tab: &OpenTabKind| matches!(tab, OpenTabKind::MapScene { rel_path } if *rel_path == key);
        if key == self.current_map_path()
            || self.parked_maps.contains_key(&key)
            || self.files.open_tabs.iter().any(tab)
        {
            return written();
        }
        let resolve = |p: &Path| {
            if p.as_os_str().is_empty() {
                Path::new(".")
            } else {
                p
            }
            .canonicalize()
        };
        let real_folder = match resolve(folder) {
            Ok(real) => Some(real),
            Err(_) if folders_made => folder_once_created(folder),
            Err(_) => None,
        };
        let (Some(real_folder), Ok(real_root)) = (real_folder, resolve(root)) else {
            return written();
        };
        let Ok(real_rel) = real_folder.strip_prefix(&real_root) else {
            return written();
        };
        let files_spelling = root.join(real_rel).join(name);
        if self.written_map_key(&files_spelling) == key {
            return written();
        }
        let held = |spelled: &Path| {
            spelled.starts_with(root)
                && spelled.file_name() == Some(name)
                && spelled
                    .parent()
                    .and_then(|f| resolve(f).ok())
                    .is_some_and(|f| f == real_folder)
        };
        if let Some(spelled) = std::iter::once(&self.scene_path)
            .chain(self.parked_maps.values().map(|map| &map.scene_path))
            .find(|spelled| held(spelled))
        {
            return spelled.clone();
        }
        if key.split('/').any(|seg| matches!(seg, "" | "." | "..")) {
            files_spelling
        } else {
            written()
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn map_change_error(&mut self, message: impl Into<String>) -> SceneSdkError {
        let message = message.into();
        self.last_error_banner = Some(message.clone());
        SceneSdkError::Io(message)
    }

    /// Refuses a map target that a map with unsaved edits in another tab is held under: Save
    /// Scene As's, spelled as [`StudioState::save_as_spelling`] gives it, or a new or sample
    /// map's, as written. A target spelled differently (through a file link, or from outside
    /// the project folder) that resolves to the same file as such a map is refused too, so
    /// the write cannot replace that map's file under its unsaved edits.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn ensure_map_target_available(
        &mut self,
        spelled: &Path,
    ) -> Result<(), SceneSdkError> {
        let key = self.written_map_key(spelled);
        if self.parked_maps.get(&key).is_some_and(MapTabState::dirty) {
            return Err(
                self.map_change_error(format!("Map {key} has unsaved edits in another tab."))
            );
        }
        // The file the write will reach, its folders judged as they resolve once the save makes
        // them (Unix; elsewhere only a target that resolves already). A missing file cannot
        // replace a held map's file, so it never matches one.
        let real = if cfg!(unix) {
            spelled
                .parent()
                .zip(spelled.file_name())
                .and_then(|(folder, name)| Some(folder_once_created(folder)?.join(name)))
                .map(|file| std::fs::canonicalize(&file).unwrap_or(file))
        } else {
            std::fs::canonicalize(spelled).ok()
        };
        if let Some(real) = real {
            let held = self.parked_maps.iter().find(|(_, map)| {
                map.dirty()
                    && std::fs::canonicalize(&map.scene_path).is_ok_and(|other| other == real)
            });
            if let Some((held, _)) = held {
                let held = held.clone();
                return Err(
                    self.map_change_error(format!("Map {held} has unsaved edits in another tab."))
                );
            }
        }
        Ok(())
    }

    /// Reconciles the map tab after successfully replacing a document or saving it under a new name.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn retarget_map_tab(&mut self, old_path: &str) {
        let next = self.current_map_path();
        if next == old_path {
            return;
        }
        self.files.register_map_entry(&next);
        self.first_steps();
        self.parked_maps.remove(&next);
        let old_index = self.files.open_tabs.iter().position(
            |tab| matches!(tab, OpenTabKind::MapScene {rel_path} if rel_path == old_path),
        );
        let target_exists = self
            .files
            .open_tabs
            .iter()
            .any(|tab| tab.canonical_path() == next);
        if let Some(index) = old_index {
            if target_exists {
                self.files.open_tabs.remove(index);
                self.keep_close_prompt_after_removing(index);
            } else {
                self.files.open_tabs[index] = OpenTabKind::MapScene {
                    rel_path: next.clone(),
                };
                // The tab now holds another map, not the one the close prompt was raised for.
                if self.files.pending_close_dirty_tab == Some(index) {
                    self.files.pending_close_dirty_tab = None;
                }
            }
        }
        self.files
            .open_or_focus_tab(OpenTabKind::MapScene { rel_path: next });
        self.scripts.surface = WorkspaceSurface::Map;
    }

    /// A map's project-relative identity also stays valid while a script or preview is selected.
    /// Open Scene and Save Scene As store `scene_path` as [`StudioState::in_project_spelling`]
    /// and [`StudioState::save_as_spelling`] give it, and the other ways a map is shown store it
    /// as its tab names it, so its key as written is the map's key.
    pub(crate) fn current_map_path(&self) -> String {
        #[cfg(not(target_family = "wasm"))]
        {
            self.written_map_key(&self.scene_path)
        }
        #[cfg(target_family = "wasm")]
        {
            "scenes/meadowbrook_sample.scene.json".to_owned()
        }
    }

    /// Each map held in another tab: its key, the path it saves to, whether it has unsaved
    /// edits, its undo history's length and its entity count, which tell held copies apart.
    #[cfg(test)]
    #[cfg(unix)]
    pub(crate) fn parked_map_states(&self) -> Vec<(String, PathBuf, bool, usize, usize)> {
        self.parked_maps
            .iter()
            .map(|(key, map)| {
                (
                    key.clone(),
                    map.scene_path.clone(),
                    map.dirty(),
                    map.undo.undo_len(),
                    map.doc.entities.len(),
                )
            })
            .collect()
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn dirty_map_paths(&self) -> Vec<String> {
        let mut paths: Vec<_> = self
            .parked_maps
            .iter()
            .filter(|(_, map)| map.dirty())
            .map(|(path, _)| path.clone())
            .collect();
        if self.active_map_dirty() {
            paths.push(self.current_map_path());
        }
        paths
    }

    /// Switches the viewport document without changing the selected tab or writing any files.
    pub(crate) fn activate_map_document(&mut self, rel: &str) -> Result<(), SceneSdkError> {
        self.activate_map_document_inner(rel, false)
    }

    pub(super) fn activate_map_document_quiet(&mut self, rel: &str) -> Result<(), SceneSdkError> {
        self.activate_map_document_inner(rel, true)
    }

    fn activate_map_document_inner(&mut self, rel: &str, quiet: bool) -> Result<(), SceneSdkError> {
        let current = self.current_map_path();
        if current == rel {
            self.first_steps.note_opened();
            return Ok(());
        }
        #[cfg(not(target_family = "wasm"))]
        let _generation = {
            let root = self
                .files
                .project_root
                .clone()
                .unwrap_or_else(|| self.scene_read_root(Path::new(rel)));
            if quiet {
                self.quiet_project_read(&root)?
            } else {
                self.checked_project_read(&root)?
            }
        };
        #[cfg(target_family = "wasm")]
        let _ = quiet;
        // The outgoing map is dropped below unless a tab still holds it: count it first.
        self.first_steps();
        let mut next = if let Some(map) = self.parked_maps.remove(rel) {
            map
        } else {
            #[cfg(target_family = "wasm")]
            return Err(SceneSdkError::Io(format!("Map {rel} is unavailable")));
            #[cfg(not(target_family = "wasm"))]
            {
                let path = self
                    .files
                    .project_root
                    .as_ref()
                    .map_or_else(|| PathBuf::from(rel), |root| root.join(rel));
                let doc = self.known_maps.load(&path)?;
                MapTabState::new(doc, path)
            }
        };
        // An agent can open a new map in a background tab before Studio has
        // loaded its scripts. Fill only gaps and keep all existing drafts.
        #[cfg(not(target_family = "wasm"))]
        {
            let referenced = self.referenced_scripts(&next.doc);
            let root =
                self.files.project_root.clone().unwrap_or_else(|| {
                    ScriptWorkspaceState::project_root_for_scene(&next.scene_path)
                });
            self.scripts.load_missing_drafts_from(&root, &referenced);
        }
        if self.pie.is_some() {
            self.stop_play();
        }
        // A freshly created or Save-As map can still be the viewport document before Files has
        // registered it. Give unsaved edits an addressable tab before parking them.
        if self.active_map_dirty()
            && !self
                .files
                .open_tabs
                .iter()
                .any(|tab| tab.canonical_path() == current)
        {
            self.files.register_map_entry(&current);
            self.files.open_tabs.push(OpenTabKind::MapScene {
                rel_path: current.clone(),
            });
        }
        // A queued keyboard handoff belongs to the frame of the map that requested it.
        self.clear_file_focus_request();
        next.swap_with_active(self);
        // A backstop: no edit changes a layer list, but a parked map's eyes and locks must
        // never index another list's layers.
        self.sync_layers();
        self.reconcile_tool_for_active_view();
        // An agent sharing the map may have changed it while it waited in its tab: nothing it
        // deleted stays selected or owns the script pane.
        let exists = |id: &SceneEntityId| self.doc.entities.contains_key(id);
        self.selected_entity = self.selected_entity.filter(exists);
        self.secondary_selection.retain(exists);
        if self.scripts.owner_entity.is_some_and(|id| !exists(&id)) {
            self.scripts.owner_entity = None;
        }
        if self
            .files
            .open_tabs
            .iter()
            .any(|tab| matches!(tab, OpenTabKind::MapScene { rel_path } if *rel_path == current))
        {
            self.parked_maps.insert(current, next);
        }
        self.refresh_validation();
        self.last_error_banner = None;
        self.first_steps.note_opened();
        Ok(())
    }

    /// True if any open map or script has unsaved edits.
    pub fn has_any_unsaved_changes(&self) -> bool {
        self.undo.is_dirty()
            || self.has_dirty_loops()
            || self.prefab_drafts.any_dirty()
            || self.parked_maps.values().any(MapTabState::dirty)
            || self.scripts.has_dirty_scripts()
            || self.has_unsaved_editor_drafts()
    }

    #[cfg(not(target_family = "wasm"))]
    fn has_unsaved_editor_drafts(&self) -> bool {
        !self.material_drafts.unsaved().is_empty()
            || !self.sprite_drafts.unsaved().is_empty()
            || self.animator_drafts.is_dirty()
    }

    #[cfg(target_family = "wasm")]
    fn has_unsaved_editor_drafts(&self) -> bool {
        false
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn unsaved_animators(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        let current = self.current_map_path();
        let mut maps: Vec<_> = self
            .parked_maps
            .iter()
            .map(|(key, map)| (key.as_str(), &map.animator_drafts))
            .collect();
        maps.push((&current, &self.animator_drafts));
        maps.sort_unstable_by_key(|(key, _)| *key);
        maps.into_iter()
            .flat_map(|(key, drafts)| drafts.read_unsaved(key))
            .collect()
    }

    // Save during Play must never route a draft into temporary property overrides.
    // Check before switching tabs too, as switching the displayed map stops Play.
    #[cfg(not(target_family = "wasm"))]
    fn guard_animator_saves(&mut self) -> Result<(), SceneSdkError> {
        if self.pie.is_some()
            && (self.animator_drafts.is_dirty()
                || self
                    .parked_maps
                    .values()
                    .any(|tab| tab.animator_drafts.is_dirty()))
        {
            self.guard_not_playing("Save animator drafts")?;
        }
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn apply_map_animators(&mut self) -> Result<(), SceneSdkError> {
        if self.animator_drafts.is_dirty() {
            self.guard_not_playing("Save animator drafts")?;
            crate::animator_drafts::save_unsaved(self).map_err(SceneSdkError::Io)?;
        }
        Ok(())
    }

    /// Every unsaved editor draft Studio holds, with the content Studio shows for it.
    #[cfg(not(target_family = "wasm"))]
    #[must_use]
    pub fn unsaved_drafts(&self) -> Vec<engine_scene::drafts::UnsavedDraft> {
        let mut drafts = self.material_drafts.read_unsaved();
        drafts.extend(self.sprite_drafts.read_unsaved());
        drafts.extend(self.unsaved_animators());
        drafts.extend(self.scripts.drafts.read_unsaved());
        drafts.extend(self.prefab_drafts.read_unsaved());
        drafts.extend(engine_sprite::project::sound_loop::unsaved(
            &self.loop_drafts,
        ));
        drafts
    }

    /// Save every unsaved editor draft, as the unsaved-changes prompt's Save does; stops at the
    /// first that fails, leaving the rest unsaved.
    #[cfg(not(target_family = "wasm"))]
    pub fn save_unsaved_drafts(&mut self) -> Result<(), String> {
        let _generation = self.active_project_read().map_err(|e| e.to_string())?;
        self.guard_animator_saves().map_err(|e| e.to_string())?;
        // Save & Continue saves these drafts before it calls confirm_save_and_continue.
        // Check the pending action before writing even an unrelated panel's first draft.
        if let Some(StudioModal::UnsavedChangesPrompt { pending }) = &self.modal {
            match pending {
                PendingDestructiveAction::CloseWindow => {
                    for path in self.dirty_map_paths() {
                        self.check_tab_lease(&path, false)
                            .map_err(|e| e.to_string())?;
                    }
                }
                PendingDestructiveAction::RecoverAutosave => {
                    self.check_active_lease(None, false)
                        .map_err(|e| e.to_string())?;
                }
                _ => self.check_shared_lease(true).map_err(|e| e.to_string())?,
            }
        }
        let paths: Vec<_> = self
            .parked_maps
            .iter()
            .filter(|(_, tab)| tab.animator_drafts.is_dirty())
            .map(|(path, _)| path.clone())
            .collect();
        if self.animator_drafts.is_dirty() {
            self.check_active_lease(None, false)
                .map_err(|e| e.to_string())?;
        }
        for path in &paths {
            self.check_tab_lease(path, false)
                .map_err(|e| e.to_string())?;
        }
        self.material_drafts.save_unsaved()?;
        self.sprite_drafts.save_unsaved()?;
        for path in paths {
            self.with_map_document(&path, Self::apply_map_animators)
                .map_err(|e| format!("{path}: {e}"))?;
        }
        self.apply_map_animators().map_err(|e| e.to_string())
    }

    /// Drop every unsaved editor draft, as the unsaved-changes prompt's Discard does.
    #[cfg(not(target_family = "wasm"))]
    pub fn discard_unsaved_drafts(&mut self) {
        self.material_drafts.discard_unsaved();
        self.sprite_drafts.discard_unsaved();
        self.animator_drafts.discard_unsaved();
        for tab in self.parked_maps.values_mut() {
            tab.animator_drafts.discard_unsaved();
        }
    }

    /// What the Inspector's behavior card shows for `behavior` (an entity's resolved
    /// `patina.behavior`): its asset as written, and the error count and exposed `param`s of
    /// Studio's copy of that script, held under the `/` path the Inspector opens it by
    /// ([`Self::open_script_for_entity`]), so an asset separated by backslashes is judged as the
    /// script it opens. Looks up only; loads and writes nothing.
    pub fn behavior_card(&self, behavior: &Value) -> BehaviorCard {
        let asset = behavior
            .get("asset")
            .and_then(Value::as_str)
            .unwrap_or("behaviors/guide.pscript")
            .to_owned();
        let doc = self.scripts.drafts.documents.get(&asset.replace('\\', "/"));
        let errors = doc.map_or(0, |d| d.error_count());
        let params = doc
            .and_then(|d| d.compile.artifact.as_ref())
            .map(|art| {
                art.params
                    .values()
                    .map(|pf| {
                        let (id, name) = (pf.stable_id.clone(), pf.authored_name.clone());
                        (id, name, pf.default_value.clone())
                    })
                    .collect()
            })
            .unwrap_or_default();
        BehaviorCard {
            asset,
            errors,
            params,
        }
    }

    fn has_dirty_loops(&self) -> bool {
        #[cfg(not(target_family = "wasm"))]
        {
            self.loop_drafts.values().any(|d| d.dirty())
        }
        #[cfg(target_family = "wasm")]
        {
            false
        }
    }

    /// Checks whether a specific project-relative path has unsaved edits.
    pub fn is_project_path_dirty(&self, rel_path: &str) -> bool {
        let norm = rel_path.replace('\\', "/");
        if engine_scene::project_path::has_scene_json_suffix(&norm) {
            if norm == self.current_map_path() {
                return self.active_map_dirty();
            }
            return self.parked_maps.get(&norm).is_some_and(MapTabState::dirty);
        }
        #[cfg(not(target_family = "wasm"))]
        if let Some(draft) = self.loop_drafts.get(&norm) {
            return draft.dirty();
        }
        if let Some(draft) = self.prefab_drafts.get(&norm) {
            return draft.dirty();
        }
        if let Some(doc) = self.scripts.drafts.documents.get(&norm) {
            return doc.is_dirty();
        }
        false
    }

    /// Returns `(error_count, warning_count)` for `rel_path`.
    pub fn diagnostics_for_project_path(&self, rel_path: &str) -> (usize, usize) {
        let norm = rel_path.replace('\\', "/");
        if engine_scene::project_path::has_scene_json_suffix(&norm) {
            let problems = if norm == self.current_map_path() {
                &self.problems
            } else if let Some(map) = self.parked_maps.get(&norm) {
                &map.problems
            } else {
                return (0, 0);
            };
            let errs = problems
                .iter()
                .filter(|p| p.severity == ProblemSeverity::Error)
                .count();
            let warns = problems
                .iter()
                .filter(|p| p.severity == ProblemSeverity::Warning)
                .count();
            return (errs, warns);
        }
        if let Some(doc) = self.scripts.drafts.documents.get(&norm) {
            let errors = doc.error_count();
            return (errors, doc.compile.diagnostics.len() - errors);
        }
        (0, 0)
    }

    /// Builds the flattened visible `Files` tree rows with live dirty & diagnostic markers.
    pub fn build_project_tree_rows(&self) -> Vec<VisibleTreeRow> {
        self.files.build_visible_rows(
            |path| self.is_project_path_dirty(path),
            |path| self.diagnostics_for_project_path(path),
        )
    }

    /// Files' "Open beside Map": opens `rel_path` with the Map and Script side by side. A script
    /// Studio could not load is refused first, as opening it is, so a refusal leaves the layout
    /// as it was (no split turned on with no script in it). A file that is not there (a Missing
    /// row) opens its Missing preview as [`Self::open_project_file`] opens it, with the split
    /// left as it was: there is no script to put beside the map. Otherwise the split is turned
    /// on and the file opened as [`Self::open_project_file`] opens it.
    pub fn open_project_file_beside_map(&mut self, rel_path: &str) {
        self.open_project_file_with_layout(rel_path, true);
    }

    /// Opens or focuses `rel_path` in the persistent Document Tab Bar without discarding any draft or undo!
    pub fn open_project_file(&mut self, rel_path: &str) {
        self.open_project_file_with_layout(rel_path, false);
    }

    fn open_project_file_with_layout(&mut self, rel_path: &str, beside_map: bool) {
        let norm = rel_path.replace('\\', "/");
        let entry = self.files.entries.get(&norm).cloned();
        let unlisted_script = entry.is_none() && norm.ends_with(".pscript");
        if unlisted_script && self.check_project_rel(&norm).is_err() {
            return;
        }
        // Check both listed scripts and template fallbacks before changing
        // the layout or focus. Missing rows only open a preview.
        #[cfg(not(target_family = "wasm"))]
        let _generation = if unlisted_script
            || entry
                .as_ref()
                .is_some_and(|entry| entry.kind == ProjectItemKind::Script && !entry.is_missing)
        {
            let Ok(generation) = self.load_unheld_script(&norm) else {
                return;
            };
            generation
        } else {
            None
        };
        if beside_map && !entry.as_ref().is_some_and(|entry| entry.is_missing) {
            self.files.split_script_beside_map = true;
        }
        if let Some(entry) = entry {
            if entry.is_missing {
                let (_, _) = self.files.open_or_focus_tab(OpenTabKind::AssetPreview {
                    rel_path: norm.clone(),
                    kind: entry.kind,
                    is_missing: true,
                });
                self.scripts.surface = WorkspaceSurface::Map;
                return;
            }
            if entry.kind == ProjectItemKind::Prefab
                && let Err(e) = self.open_prefab_draft(&norm)
            {
                self.last_error_banner = Some(e.to_string());
                return;
            }
            match entry.kind {
                ProjectItemKind::MapScene => {
                    if let Err(err) = self.activate_map_document(&norm) {
                        self.last_error_banner = Some(format!("Failed to open {norm}: {err}"));
                        return;
                    }
                    self.files
                        .open_or_focus_tab(OpenTabKind::MapScene { rel_path: norm });
                    self.scripts.surface = WorkspaceSurface::Map;
                    self.restore_focus_after_stop = false;
                }
                ProjectItemKind::Script => {
                    self.files.open_or_focus_tab(OpenTabKind::Script {
                        rel_path: norm.clone(),
                    });
                    if self.files.split_script_beside_map {
                        self.scripts.open_script(&norm, self.selected_entity);
                        self.scripts.surface = WorkspaceSurface::Map;
                    } else {
                        self.scripts.open_script(&norm, self.selected_entity);
                    }
                }
                other => {
                    self.files.open_or_focus_tab(OpenTabKind::AssetPreview {
                        rel_path: norm,
                        kind: other,
                        is_missing: false,
                    });
                    self.scripts.surface = WorkspaceSurface::Map;
                }
            }
        } else if unlisted_script {
            // The guarded open above has already loaded any file that arrived
            // after the scan. Only a genuinely missing script needs a template.
            self.files.register_script_entry(&norm, false);
            self.files.open_or_focus_tab(OpenTabKind::Script {
                rel_path: norm.clone(),
            });
            self.scripts.open_script(&norm, self.selected_entity);
        } else if norm.to_ascii_lowercase().ends_with(".glb")
            && self.check_project_rel(&norm).is_ok()
        {
            self.files.open_or_focus_tab(OpenTabKind::AssetPreview {
                rel_path: norm,
                kind: ProjectItemKind::Model3d,
                is_missing: false,
            });
            self.scripts.surface = WorkspaceSurface::Map;
        }
    }

    /// Switches to `open_tabs[tab_index]`, restoring either the Map surface (preserving `cursor_tile`,
    /// camera, selection, and `UndoStack`) or the `.pscript` workspace (preserving draft & script undo)!
    pub fn activate_open_tab(&mut self, tab_index: usize) {
        let Some(tab) = self.files.open_tabs.get(tab_index).cloned() else {
            return;
        };
        match tab {
            OpenTabKind::MapScene { rel_path } => {
                if let Err(err) = self.activate_map_document(&rel_path) {
                    self.last_error_banner = Some(format!("Failed to open {rel_path}: {err}"));
                    return;
                }
                self.scripts.surface = WorkspaceSurface::Map;
            }
            OpenTabKind::Script { rel_path } => {
                // A tab whose script Studio no longer holds (a never-saved draft dropped by a
                // whole-project discard) and whose file it cannot load is refused, as opening
                // it is: the tab stays open and Studio stays where it was. One whose file it can
                // read (fixed outside Studio since) is loaded as opening it from Files loads it,
                // so the tab shows the file's own text.
                #[cfg(not(target_family = "wasm"))]
                let Ok(_generation) = self.load_unheld_script(&rel_path) else {
                    if self.files.active_tab == tab_index {
                        self.show_instead_of_refused_tab(tab_index);
                    }
                    return;
                };
                if self.files.split_script_beside_map {
                    self.scripts.open_script(&rel_path, self.selected_entity);
                    self.scripts.surface = WorkspaceSurface::Map;
                } else {
                    self.scripts.open_script(&rel_path, self.selected_entity);
                }
            }
            OpenTabKind::AssetPreview { .. } => {
                self.scripts.surface = WorkspaceSurface::Map;
            }
        }
        self.files.active_tab = tab_index;
    }

    /// Fallible, banner-free tab switch used by viewport tab-focus undo so a refused target never
    /// consumes a view revision or mutates Studio's error banner or console log.
    pub(super) fn try_activate_open_tab(
        &mut self,
        tab_index: usize,
    ) -> Result<(), engine_scene::viewport::ViewError> {
        let tab = self
            .files
            .open_tabs
            .get(tab_index)
            .cloned()
            .ok_or_else(|| engine_scene::viewport::ViewError {
                code: "studio_tab_switch_failed",
                path: "ops",
                expected: "an open Studio tab".into(),
                got: tab_index.to_string(),
                hint: "Read viewport again.",
            })?;
        match tab {
            OpenTabKind::MapScene { rel_path } => {
                self.activate_map_document_quiet(&rel_path).map_err(|err| {
                    engine_scene::viewport::ViewError {
                        code: "studio_tab_switch_failed",
                        path: "ops",
                        expected: "an openable project map tab".into(),
                        got: err.to_string(),
                        hint: "Reopen or upgrade the project in Studio and retry, or close that tab to undo without switching.",
                    }
                })?;
                self.scripts.surface = WorkspaceSurface::Map;
            }
            OpenTabKind::Script { rel_path } => {
                #[cfg(not(target_family = "wasm"))]
                let _generation = self.load_unheld_script_quiet(&rel_path).map_err(|err| {
                    engine_scene::viewport::ViewError {
                        code: "studio_tab_switch_failed",
                        path: "ops",
                        expected: "a readable project script tab".into(),
                        got: err,
                        hint: "Restore or fix the script file in Studio before returning to its tab, or close that tab to undo without switching.",
                    }
                })?;
                if self.files.split_script_beside_map {
                    self.scripts.open_script(&rel_path, self.selected_entity);
                    self.scripts.surface = WorkspaceSurface::Map;
                } else {
                    self.scripts.open_script(&rel_path, self.selected_entity);
                }
            }
            OpenTabKind::AssetPreview { .. } => {
                self.scripts.surface = WorkspaceSurface::Map;
            }
        }
        self.files.active_tab = tab_index;
        Ok(())
    }

    /// Shows another document when a caller made refused Script tab `refused` active (closing the
    /// active tab beside it makes it next). It tries the current map's tab, then the other map
    /// tabs, then the other tabs that open without a refusal (not a Script tab Studio holds no
    /// copy of), moving on when one fails to open; with none, the map surface with no script, so
    /// no closed tab's script is left on screen under the refused tab.
    #[cfg(not(target_family = "wasm"))]
    fn show_instead_of_refused_tab(&mut self, refused: usize) {
        let candidates: Vec<usize> = {
            let tabs = &self.files.open_tabs;
            let current = self.current_map_path();
            let map = |index: usize| match &tabs[index] {
                OpenTabKind::MapScene { rel_path } => Some(*rel_path == current),
                _ => None,
            };
            let held = |index: usize| match &tabs[index] {
                OpenTabKind::Script { rel_path } => {
                    self.scripts.drafts.documents.contains_key(rel_path)
                }
                _ => true,
            };
            let others = (0..tabs.len()).filter(|&index| index != refused);
            let current_map = others.clone().filter(|&index| map(index) == Some(true));
            let other_maps = others.clone().filter(|&index| map(index) == Some(false));
            let rest = others.filter(|&index| map(index).is_none() && held(index));
            current_map.chain(other_maps).chain(rest).collect()
        };
        for index in candidates {
            self.activate_open_tab(index);
            if self.files.active_tab != refused {
                return;
            }
        }
        self.scripts.active_script = None;
        self.scripts.surface = WorkspaceSurface::Map;
    }

    /// Requests closing `open_tabs[tab_index]`. Prompts `Save / Discard / Cancel` if the document is dirty!
    pub fn request_close_tab(&mut self, tab_index: usize) {
        if self.files.open_tabs.len() <= 1 || tab_index >= self.files.open_tabs.len() {
            return;
        }
        let rel = self.files.open_tabs[tab_index].canonical_path().to_owned();
        #[cfg(not(target_family = "wasm"))]
        if self.check_tab_lease(&rel, true).is_err() {
            return;
        }
        if self.is_project_path_dirty(&rel) {
            self.last_error_banner = None;
            self.files.pending_close_dirty_tab = Some(tab_index);
        } else {
            // A script copy with no unsaved edits whose file another host changed since Studio
            // read it is older than the file: closing its tab lets it go, so opening the script
            // again loads the file, as Discard does for a copy with edits.
            if matches!(self.files.open_tabs[tab_index], OpenTabKind::Script { .. }) {
                #[cfg(not(target_family = "wasm"))]
                let Ok(_generation) = self.active_project_read() else {
                    return;
                };
                if self.script_changed_on_disk(&rel) {
                    self.scripts.drafts.documents.remove(&rel);
                    self.scripts.recompile_all_package();
                }
            }
            self.remove_tab_unchecked(tab_index);
        }
    }

    /// Whether another program or an agent changed held script `rel`'s file since Studio read
    /// or wrote it ([`ScriptDocument::changed_on_disk`]); `false` when it cannot tell.
    fn script_changed_on_disk(&self, rel: &str) -> bool {
        #[cfg(not(target_family = "wasm"))]
        {
            let root =
                self.files.project_root.clone().unwrap_or_else(|| {
                    ScriptWorkspaceState::project_root_for_scene(&self.scene_path)
                });
            self.scripts.drafts.documents.get(rel).is_some_and(|doc| {
                engine_scene::project_path::confined_join(&root, rel)
                    .is_ok_and(|path| doc.changed_on_disk(&path) == Ok(true))
            })
        }
        #[cfg(target_family = "wasm")]
        {
            let _ = rel;
            false
        }
    }

    /// Runs a file operation against its named map and restores the prior map view.
    #[cfg(not(target_family = "wasm"))]
    fn with_map_document(
        &mut self,
        path: &str,
        operation: impl FnOnce(&mut Self) -> Result<(), SceneSdkError>,
    ) -> Result<(), SceneSdkError> {
        let previous = self.current_map_path();
        if previous == path {
            return operation(self);
        }
        self.activate_map_document(path)?;
        let result = operation(self);
        let restore = self.activate_map_document(&previous);
        result.and(restore)
    }

    #[cfg(not(target_family = "wasm"))]
    fn save_map_document(&mut self) -> Result<(), SceneSdkError> {
        if !Self::path_has_storage_root(self.files.project_root.as_deref(), &self.scene_path) {
            return Err(SceneSdkError::Io(
                "Create or open a project folder before saving this map.".to_owned(),
            ));
        }
        self.apply_map_animators()?;
        if let Err((err, recovery_digest)) = self
            .known_maps
            .save_reporting_recovery(&self.doc, &self.scene_path)
        {
            if let Some(digest) = recovery_digest {
                self.autosave_owned = Some(digest);
                self.accepted_recovery = None;
            }
            return Err(SceneSdkError::Io(format!(
                "Failed saving map `{}`: {err}",
                self.scene_path.display()
            )));
        }
        self.undo.mark_saved();
        self.autosave_timer_secs = 0.0;
        self.autosave_owned = None;
        self.accepted_recovery = None;
        self.unrooted_autosave_timer_secs = 0.0;
        self.logged_unrooted_autosave_skip = false;
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn discard_map_document(&mut self) -> Result<(), SceneSdkError> {
        // Reopen only scene data. Loading the whole project would replace sibling script drafts.
        let root = self.scene_read_root(&self.scene_path);
        let _generation = self.checked_project_read(&root)?;
        let saved = self.known_maps.load(&self.scene_path).map_err(|err| {
            SceneSdkError::Io(format!(
                "Failed restoring map `{}`: {err}",
                self.scene_path.display()
            ))
        })?;
        let recovery = engine_scene::document::autosave_path_for(&self.scene_path);
        match std::fs::remove_file(&recovery) {
            Ok(()) => {}
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(err) => {
                return Err(SceneSdkError::Io(format!(
                    "Failed clearing recovery `{}`: {err}",
                    recovery.display()
                )));
            }
        }
        self.doc = saved;
        self.play_pair = Default::default();
        // Discard restores this same map. Its independent view history survives.
        self.reset_document_history(true);
        self.secondary_selection.clear();
        self.selected_entity = self
            .selected_entity
            .filter(|id| self.doc.entities.contains_key(id));
        self.sync_layers();
        self.reconcile_tool_for_active_view();
        self.refresh_validation();
        self.autosave_timer_secs = 0.0;
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    fn save_document(&mut self, tab: &OpenTabKind) -> Result<(), SceneSdkError> {
        let _generation = self.active_project_read()?;
        match tab {
            OpenTabKind::MapScene { rel_path } => {
                self.check_tab_lease(rel_path, false)?;
                if self
                    .parked_maps
                    .get(rel_path)
                    .is_some_and(|tab| tab.animator_drafts.is_dirty())
                {
                    self.guard_not_playing("Save animator drafts")?;
                }
                self.with_map_document(rel_path, Self::save_map_document)
            }
            OpenTabKind::Script { rel_path } => {
                if !Self::path_has_storage_root(
                    self.files.project_root.as_deref(),
                    &self.scene_path,
                ) {
                    return Err(SceneSdkError::Io(
                        "Create or open a project folder before saving scripts.".to_owned(),
                    ));
                }
                let root = self.files.project_root.clone().unwrap_or_else(|| {
                    ScriptWorkspaceState::project_root_for_scene(&self.scene_path)
                });
                self.scripts
                    .save_draft_under(&root, rel_path)
                    .map_err(SceneSdkError::Io)
            }
            OpenTabKind::AssetPreview {
                rel_path,
                kind: ProjectItemKind::Prefab,
                is_missing: false,
            } => self.save_prefab_draft(rel_path),
            OpenTabKind::AssetPreview {
                rel_path,
                kind: ProjectItemKind::Sound,
                is_missing: false,
            } => {
                if let Some(draft) = self.loop_drafts.get_mut(rel_path)
                    && draft.dirty()
                {
                    draft.save().map_err(SceneSdkError::Io)?;
                }
                Ok(())
            }
            OpenTabKind::AssetPreview { .. } => Ok(()),
        }
    }

    #[cfg(not(target_family = "wasm"))]
    fn save_all_documents(&mut self) -> Result<(), SceneSdkError> {
        if !Self::path_has_storage_root(self.files.project_root.as_deref(), &self.scene_path) {
            return Err(SceneSdkError::Io(
                "Create or open a project folder before saving.".to_owned(),
            ));
        }
        let _generation = self.active_project_read()?;
        self.guard_animator_saves()?;
        let active = self.current_map_path();
        let mut dirty_maps = self.dirty_map_paths();
        if !self.scene_path.try_exists().map_err(|e| {
            SceneSdkError::Io(format!(
                "Cannot inspect map `{}`: {e}",
                self.scene_path.display()
            ))
        })? && !dirty_maps.contains(&active)
        {
            dirty_maps.push(active);
        }
        for path in &dirty_maps {
            self.check_tab_lease(path, false)?;
        }
        for draft in self.loop_drafts.values_mut().filter(|d| d.dirty()) {
            draft.save().map_err(SceneSdkError::Io)?;
        }
        for path in self.prefab_drafts.unsaved() {
            self.save_prefab_draft(&path)?;
        }
        let mut required = self.referenced_scripts(&self.doc);
        for path in dirty_maps {
            self.with_map_document(&path, |studio| {
                required.extend(studio.referenced_scripts(&studio.doc));
                studio.save_map_document()
            })?;
        }
        let root = self
            .files
            .project_root
            .clone()
            .unwrap_or_else(|| ScriptWorkspaceState::project_root_for_scene(&self.scene_path));
        self.scripts
            .save_dirty_drafts_under(&root, &required)
            .map_err(SceneSdkError::Io)
    }

    /// Saves the dirty document at `tab_index` and closes its tab if saving succeeds.
    pub fn confirm_save_and_close_tab(&mut self, tab_index: usize) -> Result<(), SceneSdkError> {
        let Some(tab) = self.files.open_tabs.get(tab_index).cloned() else {
            return Ok(());
        };
        #[cfg(not(target_family = "wasm"))]
        if !self.has_open_workspace() {
            self.files.pending_close_dirty_tab = None;
            self.pending_unrooted_save = Some(UnrootedSaveFollowUp::CloseTab(tab_index));
            return Ok(());
        }
        #[cfg(not(target_family = "wasm"))]
        self.check_tab_lease(tab.canonical_path(), true)?;
        #[cfg(not(target_family = "wasm"))]
        let result = self.save_document(&tab);
        #[cfg(target_family = "wasm")]
        let result: Result<(), SceneSdkError> = Err(SceneSdkError::Io(format!(
            "Storage is unavailable for `{}`.",
            tab.canonical_path()
        )));
        if let Err(err) = result {
            self.last_error_banner = Some(err.to_string());
            return Err(err);
        }
        self.last_error_banner = None;
        self.files.pending_close_dirty_tab = None;
        self.remove_tab_unchecked(tab_index);
        Ok(())
    }

    /// Explicitly discards unsaved edits on `open_tabs[tab_index]` and closes the tab.
    pub fn force_discard_and_close_tab(&mut self, tab_index: usize) {
        #[cfg(not(target_family = "wasm"))]
        let Ok(_generation) = self.active_project_read() else {
            return;
        };
        match self.files.open_tabs.get(tab_index).cloned() {
            Some(OpenTabKind::Script { rel_path }) => {
                self.scripts.forget_recovery(&rel_path);
                // Discard returns to the file on disk: a copy whose file another host changed
                // since Studio read it is let go, so opening the script again loads that file
                // rather than Studio's older copy.
                let newer_on_disk = self.script_changed_on_disk(&rel_path);
                if let Some(doc) = self.scripts.drafts.documents.get_mut(&rel_path) {
                    if doc.saved_rev.is_some() && !newer_on_disk {
                        doc.discard_changes();
                    } else {
                        self.scripts.drafts.documents.remove(&rel_path);
                    }
                    self.scripts.recompile_all_package();
                }
            }
            #[cfg(not(target_family = "wasm"))]
            Some(OpenTabKind::MapScene { rel_path }) => {
                if self.check_tab_lease(&rel_path, true).is_err() {
                    return;
                }
                if let Err(err) = self.with_map_document(&rel_path, Self::discard_map_document) {
                    self.last_error_banner = Some(err.to_string());
                    return;
                }
            }
            #[cfg(target_family = "wasm")]
            Some(OpenTabKind::MapScene { .. }) => {
                self.last_error_banner = Some("No stored map is available to restore.".to_owned());
                return;
            }
            // Discarded edits are not offered back from the recovery copy next time.
            Some(OpenTabKind::AssetPreview {
                rel_path,
                kind: ProjectItemKind::Prefab,
                ..
            }) => self.prefab_drafts.discard(&rel_path),
            #[cfg(not(target_family = "wasm"))]
            Some(OpenTabKind::AssetPreview {
                rel_path,
                kind: ProjectItemKind::Sound,
                ..
            }) => {
                if self.loop_drafts.contains_key(&rel_path)
                    && let Err(error) = self.loop_drafts.discard(&rel_path, false)
                {
                    self.last_error_banner = Some(error.to_string());
                    return;
                }
            }
            _ => {}
        }
        self.last_error_banner = None;
        self.files.pending_close_dirty_tab = None;
        self.remove_tab_unchecked(tab_index);
    }

    /// Keeps a pending close prompt on the tab it was raised for once the tab at `removed` is
    /// gone: a later tab moves down one, as the active tab does, and the prompt's own tab going
    /// clears it, as its window drops a prompt whose tab is gone.
    fn keep_close_prompt_after_removing(&mut self, removed: usize) {
        self.files.pending_close_dirty_tab = match self.files.pending_close_dirty_tab {
            Some(index) if index == removed => None,
            Some(index) if index > removed => Some(index - 1),
            kept => kept,
        };
    }

    fn remove_tab_unchecked(&mut self, tab_index: usize) {
        if self.files.open_tabs.len() <= 1 || tab_index >= self.files.open_tabs.len() {
            return;
        }
        let removed = self.files.open_tabs.remove(tab_index);
        self.keep_close_prompt_after_removing(tab_index);
        self.prefab_drafts.close(removed.canonical_path());
        #[cfg(not(target_family = "wasm"))]
        self.loop_drafts.remove(removed.canonical_path());
        if let OpenTabKind::MapScene { rel_path } = removed {
            // A save made from the close prompt is in the history about to be dropped.
            self.first_steps();
            self.parked_maps.remove(&rel_path);
            // With a script selected, its beside-map viewport must still point to an open map.
            if rel_path == self.current_map_path()
                && let Some(other) = self.files.open_tabs.iter().find_map(|tab| match tab {
                    OpenTabKind::MapScene { rel_path } => Some(rel_path.clone()),
                    _ => None,
                })
                && let Err(err) = self.activate_map_document(&other)
            {
                self.last_error_banner = Some(err.to_string());
            }
        }
        let next = if tab_index < self.files.active_tab {
            self.files.active_tab - 1
        } else {
            self.files.active_tab.min(self.files.open_tabs.len() - 1)
        };
        self.files.active_tab = next;
        self.activate_open_tab(next);
    }

    /// Copies the bundled `Template::Meadowbrook` project (`patina.project.json`,
    /// `scenes/meadowbrook.scene.json`, and `behaviors/guide.pscript`)
    /// into a new or empty `project_dir` via `ProjectDraft::copy_template` and opens it.
    #[cfg(not(target_family = "wasm"))]
    pub fn bootstrap_and_open_sample_project(
        &mut self,
        project_dir: &Path,
    ) -> Result<(), SceneSdkError> {
        let clean_root = clean_absolute_project_root(project_dir)
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        let _generation = self.checked_project_read(&clean_root)?;
        self.check_shared_lease(true)?;
        engine_scene::project::check_destination(project_dir)
            .map_err(|e| SceneSdkError::Io(e.to_string()))
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        let mut draft = engine_scene::project::ProjectDraft::default();
        draft
            .copy_template(
                0,
                engine_scene::project::Template::Meadowbrook,
                false,
                engine_scene::actor::STUDIO,
            )
            .map_err(SceneSdkError::Io)
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        draft
            .persist(1, &clean_root)
            .map_err(SceneSdkError::Io)
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        self.open_project_directory(&clean_root)?;
        let scene = self.current_map_path();
        self.record_carried_project_audit(&clean_root, &draft, &scene);
        Ok(())
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn record_carried_project_audit(
        &mut self,
        root: &Path,
        draft: &engine_scene::project::ProjectDraft,
        scene: &str,
    ) {
        let canon = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
        self.carried_session_audit = Some((
            canon,
            engine_mcp::embed::project_creation_audit(
                draft,
                engine_scene::actor::STUDIO,
                scene,
                self.undo.revision(),
            ),
        ));
    }

    #[cfg(not(target_family = "wasm"))]
    fn clear_project_documents(&mut self) {
        // File undo records name paths in the old project; never replay them in a new one.
        self.files.file_undo_stack.clear();
        self.prefab_drafts.clear();
        #[cfg(not(target_family = "wasm"))]
        self.loop_drafts.clear();
        // Pin steps name the old project's pins; never undo them in a new one.
        #[cfg(not(target_family = "wasm"))]
        self.pin_history.forget();
        #[cfg(not(target_family = "wasm"))]
        {
            self.carried_session_audit = None;
        }
        self.parked_maps.clear();
        self.scripts.drafts.documents.clear();
        self.scripts.active_script = None;
        self.scripts.owner_entity = None;
        self.scripts.surface = WorkspaceSurface::Map;
    }

    /// Opens an existing project directory on disk (`Maps/*.scene.json` / `scenes/*.scene.json`,
    /// `Behaviors/*.pscript` / `behaviors/*.pscript`, `Prefabs/*.prefab.json`, and optional `patina.project.json`).
    #[cfg(not(target_family = "wasm"))]
    pub fn open_project_directory(&mut self, project_dir: &Path) -> Result<(), SceneSdkError> {
        self.open_project_directory_with_scene(project_dir, None)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn open_project_directory_with_scene(
        &mut self,
        project_dir: &Path,
        explicit_scene: Option<&Path>,
    ) -> Result<(), SceneSdkError> {
        let display_proj = project_dir;
        let project_dir_buf = clean_absolute_project_root(project_dir)
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        let project_dir = project_dir_buf.as_path();
        let read = self.project_read(project_dir)?;
        let changed = self
            .generation_changed(project_dir, read.as_ref())
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        // A newer Patina's project is refused plainly, before anything is read or opened.
        engine_scene::project::refuse_newer_project(project_dir)
            .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?;
        let manifest = crate::project_files::read_project_manifest(project_dir).and_then(|txt| {
            serde_json::from_str::<engine_script::ScriptProjectManifest>(&txt).ok()
        });

        let default_scene = project_dir.join("scenes").join("meadowbrook.scene.json");
        // The manifest's default scene is picked only by plain names, inside the project and as
        // a file, as MCP confines one; otherwise the fallback below opens, as for one the project lacks. (The
        // fallback's own lookup is not confined.)
        let manifest_scene = manifest
            .as_ref()
            .and_then(|m| m.default_scene.as_deref())
            .and_then(|rel| engine_scene::project::default_scene_in(project_dir, rel));

        let scene_to_open = if let Some(req) = explicit_scene {
            resolve_scene_inside_project(project_dir, req, req, display_proj)
                .inspect_err(|e| self.last_error_banner = Some(e.to_string()))?
        } else if let Some(ms) = manifest_scene {
            ms
        } else if default_scene.exists() {
            default_scene
        } else if let Some(found) = discover_any_project_scene(project_dir) {
            found
        } else if manifest
            .as_ref()
            .and_then(|m| m.default_scene.as_deref())
            .is_none()
            && engine_sprite::upgrade::offers_upgrade(project_dir)
        {
            self.upgrade_recovery_root = Some(project_dir.to_owned());
            self.refresh_project_upgrade_offer();
            self.upgrade_prompt = true;
            let msg = format!(
                "{}: this older Patina project has files to upgrade and no scene file to open yet.",
                project_dir.display()
            );
            self.last_error_banner = Some(msg.clone());
            return Err(SceneSdkError::Io(msg));
        } else {
            default_scene
        };

        let rel_scene = scene_to_open
            .strip_prefix(project_dir)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| "scenes/meadowbrook.scene.json".to_owned());
        // The current project's folder reached through any spelling (as written, or another
        // that resolves to it: a `..` segment, a symlink, a relative path) reopens it.
        if !changed
            && self
                .files
                .project_root
                .as_deref()
                .is_some_and(|root| same_folder(root, project_dir))
        {
            self.activate_map_document(&rel_scene)?;
            self.files.open_or_focus_tab(OpenTabKind::MapScene {
                rel_path: rel_scene,
            });
            self.scripts.surface = WorkspaceSurface::Map;
            self.dismiss_upgrade_recovery();
            self.cold_welcome_active = false;
            if matches!(self.modal, Some(StudioModal::StartScreen)) {
                self.modal = None;
            }
            return Ok(());
        }
        if self.has_any_unsaved_changes() {
            if changed {
                return Err(self.map_change_error(format!(
                    "{}: {}",
                    project_dir.display(),
                    self.changed_project_error()
                )));
            }
            return Err(self.map_change_error(
                "Save or discard the current project's edits before opening another project.",
            ));
        }
        self.check_shared_lease(true)?;
        let loaded = self.known_maps.load(&scene_to_open)?;
        if changed {
            self.material_drafts.close_saved(project_dir);
        }
        self.clear_project_documents();
        // A new project starts with its own asset catalog. Legacy sample projects list the
        // built-in library and prefabs. Files start from the built-in folders, and a sample
        // project's from the built-in entries, and its prefabs from the built-in pack, as a fresh
        // session's do: no entry, folder, filter, request to focus the filter box or the tree,
        // pending Rename/Move/Trash dialog, prefab, Place selection, Place category or split
        // beside the map of the project opened before is kept.
        let built_in = ProjectExplorerState::new_with_sample();
        self.files.folders = built_in.folders;
        self.files.expanded_folders = built_in.expanded_folders;
        self.files.split_script_beside_map = built_in.split_script_beside_map;
        self.files.reset_filter();
        self.queue_file_focus(engine_scene::viewport::studio::FileFocus::None);
        self.files.pending_file_dialog = None;
        FRESH_PLACE_PREFAB.clone_into(&mut self.selected_prefab_id);
        FRESH_PLACE_CATEGORY.clone_into(&mut self.place_category_filter);
        if engine_scene::project::include_sample_assets(project_dir) {
            self.files.entries = built_in.entries;
        } else {
            self.files.entries = built_in.entries;
            self.files.drop_sample_entries();
        }
        // Built as the MCP host builds them (ADR-0014 Phase 2): the starter prefabs resolve in
        // every project, and Place offers them only where the project includes the samples.
        let mut prefabs = PrefabRegistry::new();
        engine_script::register_authoring(&mut self.registry, &mut prefabs);
        self.prefabs = prefabs;
        self.place_offers_starter = engine_scene::project::include_sample_assets(project_dir);
        self.files.scan_project_directory(project_dir, &rel_scene);
        for note in self.files.scan_notes.clone() {
            self.log(
                LogLevel::Warn,
                format!("{} `{}`: {}", note.code, note.rel_path, note.detail),
            );
        }
        if let Some(ref m) = manifest
            && !m.name.is_empty()
        {
            self.files.project_name = m.name.clone();
        }
        let _ = self.scripts.load_project_manifest_from(project_dir);
        self.load_project_prefabs_under(project_dir);

        // Preload all discovered project `.pscript` files so clicking any file in `Files` opens its real source!
        let discovered_scripts: Vec<String> = self
            .files
            .entries
            .values()
            .filter(|e| e.kind == ProjectItemKind::Script && !e.is_missing)
            .map(|e| e.rel_path.clone())
            .collect();
        self.scripts
            .load_missing_drafts_from(project_dir, &discovered_scripts);

        self.remember_generation(project_dir, read.as_ref());
        self.install_loaded_scene(&scene_to_open, loaded);

        // List as Missing every `patina.behavior` asset the map names that the project lacks, as
        // validation judges it ([`engine_sprite::project_checks::script_present`]): a path
        // validation refuses is never present, whatever is outside the project, and nothing
        // outside it is looked up. A script Studio holds is present, and a file the project's
        // scan listed stays as listed (a real script whose own name validation refuses, such as
        // one with a colon, as MCP's `project_files` lists it). An empty asset names no file, so
        // it has no entry.
        let space = document_space(&self.doc);
        for rec in self.doc.entities.values() {
            if let Ok(res) = rec.resolve_components_in(space, &self.registry, &self.prefabs)
                && let Some(asset_rel) = res
                    .get("patina.behavior")
                    .and_then(|v| v.get("asset"))
                    .and_then(Value::as_str)
            {
                let norm = asset_rel.replace('\\', "/");
                let held = self.scripts.drafts.documents.contains_key(&norm);
                // Listed by this project's scan, with a regular file at that path in this
                // project. Only a key some entry has is looked up, and those are plain paths.
                let listed = self.files.entries.get(&norm).is_some_and(|e| !e.is_missing)
                    && std::fs::symlink_metadata(project_dir.join(&norm))
                        .is_ok_and(|meta| meta.is_file());
                if !norm.is_empty()
                    && !held
                    && !listed
                    && !engine_sprite::project_checks::script_present(Some(project_dir), &norm)
                {
                    self.files.register_script_entry(&norm, true);
                }
            }
        }

        self.files.rail_mode = LeftRailMode::Files;
        self.files.selected_row_key = Some(format!("file:{rel_scene}"));
        self.record_recent_project(
            self.files.project_name.clone(),
            project_dir.display().to_string(),
        );
        self.upgrade_recovery_root = None;
        self.cold_welcome_active = false;
        if matches!(self.modal, Some(StudioModal::StartScreen)) {
            self.modal = None;
        }
        self.unrooted_autosave_timer_secs = 0.0;
        self.logged_unrooted_autosave_skip = false;
        self.refresh_project_upgrade_offer();
        self.first_steps.note_opened();
        Ok(())
    }

    /// Saves the current unrooted session (`doc`, `undo`, `parked_maps`, `prefab_drafts`,
    /// `loop_drafts`, and held scripts) into a newly staged project folder `root`, adopting
    /// `root` as `files.project_root` without discarding in-memory edits or undo history.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn save_current_session_into_staged_project(
        &mut self,
        root: &Path,
        draft: &engine_scene::project::ProjectDraft,
    ) -> Result<(), String> {
        use std::io::Write as _;

        engine_scene::project::check_destination(root).map_err(|e| e.to_string())?;
        let root_buf = clean_absolute_project_root(root).map_err(|e| e.to_string())?;
        let root = root_buf.as_path();

        let project_name = draft
            .project(false)
            .map(|p| p.name.clone())
            .filter(|n| !n.trim().is_empty())
            .unwrap_or_else(|| {
                let n = self.doc.name.trim();
                if n.is_empty() {
                    "Untitled Project".to_owned()
                } else {
                    n.to_owned()
                }
            });
        let old_path = self.current_map_path();
        let active_rel = if engine_scene::project_path::validate_rel(&old_path).is_ok()
            && engine_scene::project_path::has_scene_json_suffix(&old_path)
        {
            old_path.clone()
        } else {
            engine_scene::project::FIRST_SCENE.to_owned()
        };

        self.guard_animator_saves().map_err(|e| e.to_string())?;
        let unsaved_prefabs = self.prefab_drafts.unsaved();
        for rel in &unsaved_prefabs {
            self.prefab_drafts
                .save(root, rel, None, &self.registry, true)
                .map_err(|e| e.message)?;
        }
        let manifest_json = serde_json::to_string_pretty(&serde_json::json!({
            "name": project_name,
            "format_version": engine_scene::upgrade::MANIFEST_FORMAT_VERSION,
            "default_scene": active_rel,
            "include_sample_assets": self.place_offers_starter,
        }))
        .map_err(|e| e.to_string())?;

        let dirty_animator_tabs: Vec<String> = self
            .parked_maps
            .iter()
            .filter(|(_, tab)| tab.animator_drafts.is_dirty())
            .map(|(k, _)| k.clone())
            .collect();
        for key in dirty_animator_tabs {
            self.with_map_document(&key, Self::apply_map_animators)
                .map_err(|e| format!("{key}: {e}"))?;
        }
        self.apply_map_animators().map_err(|e| e.to_string())?;

        draft.persist(draft.revision(), root)?;

        let active_target = root.join(&active_rel);
        self.known_maps
            .save(&self.doc, &active_target)
            .map_err(|e| e.to_string())?;

        let mut required_scripts = self.referenced_scripts(&self.doc);
        let parked_keys: Vec<String> = self.parked_maps.keys().cloned().collect();
        let mut saved_parked: Vec<(String, PathBuf)> = Vec::new();
        for key in parked_keys {
            if engine_scene::project_path::validate_rel(&key).is_ok()
                && engine_scene::project_path::has_scene_json_suffix(&key)
            {
                let parked_doc = self.parked_maps[&key].doc.clone();
                required_scripts.extend(self.referenced_scripts(&parked_doc));
                let target = root.join(&key);
                self.known_maps
                    .save(&parked_doc, &target)
                    .map_err(|e| e.to_string())?;
                saved_parked.push((key, target));
            }
        }
        for rel in &unsaved_prefabs {
            if let Some(pd) = self.prefab_drafts.get(rel)
                && let Some(asset) = pd
                    .value()
                    .components
                    .get("patina.behavior")
                    .and_then(|v| v.get("asset"))
                    .and_then(Value::as_str)
            {
                let norm = asset.replace('\\', "/");
                if engine_scene::project_path::validate_rel(&norm).is_ok() {
                    required_scripts.push(norm);
                }
            }
        }
        for tab in &self.files.open_tabs {
            if let OpenTabKind::Script { rel_path } = tab
                && engine_scene::project_path::validate_rel(rel_path).is_ok()
            {
                required_scripts.push(rel_path.clone());
            }
        }

        let prefab_snapshot = self.prefab_drafts.clone();
        let script_snapshot = self.scripts.drafts.documents.clone();
        let loop_snapshot = self.loop_drafts.clone();
        let write_rest: Result<Option<engine_upgrade::fs::ProjectRead>, String> = (|| {
            for rel in &unsaved_prefabs {
                self.prefab_drafts
                    .save(root, rel, None, &self.registry, false)
                    .map_err(|e| e.message)?;
            }
            self.scripts
                .save_all_drafts_under(root, &required_scripts, true, true)?;
            for draft in self.loop_drafts.values_mut().filter(|d| d.dirty()) {
                draft.save().map_err(|e| e.to_string())?;
            }
            if active_rel != engine_scene::project::FIRST_SCENE
                && !self
                    .parked_maps
                    .contains_key(engine_scene::project::FIRST_SCENE)
            {
                match std::fs::remove_file(root.join(engine_scene::project::FIRST_SCENE)) {
                    Ok(()) => {}
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                    Err(e) => {
                        return Err(format!(
                            "Failed removing unused `{}`: {e}",
                            engine_scene::project::FIRST_SCENE
                        ));
                    }
                }
            }
            engine_scene::document::write_replacement(
                &root.join(engine_scene::project::MANIFEST),
                |file| file.write_all(manifest_json.as_bytes()),
            )
            .map_err(|e| format!("Failed writing project manifest: {e}"))?;
            engine_upgrade::fs::project_read_if_present(root)
                .map_err(|e| format!("{}: {}", root.display(), crate::project_upgrade::message(e)))
        })();
        let read = match write_rest {
            Ok(read) => read,
            Err(err) => {
                self.prefab_drafts = prefab_snapshot;
                self.scripts.drafts.documents = script_snapshot;
                self.loop_drafts = loop_snapshot;
                return Err(err);
            }
        };

        for (key, target) in saved_parked {
            if let Some(tab) = self.parked_maps.get_mut(&key) {
                tab.scene_path = target;
                tab.undo.mark_saved();
                tab.autosave_timer_secs = 0.0;
                tab.autosave_owned = None;
                tab.accepted_recovery = None;
            }
        }
        let prior_tabs = self.files.open_tabs.clone();
        let prior_active = self.files.active_tab;
        self.files.scan_project_directory(root, &active_rel);
        if self.place_offers_starter {
            for (k, v) in ProjectExplorerState::new_with_sample().entries {
                if !matches!(v.kind, ProjectItemKind::MapScene | ProjectItemKind::Script) {
                    self.files.entries.entry(k).or_insert(v);
                }
            }
        }
        self.files.project_name = project_name;
        if !prior_tabs.is_empty() {
            self.files.open_tabs = prior_tabs;
            self.files.active_tab = prior_active.min(self.files.open_tabs.len() - 1);
            if old_path != active_rel {
                let had_old_tab = self.files.open_tabs.iter().any(
                    |tab| matches!(tab, OpenTabKind::MapScene { rel_path } if rel_path == &old_path),
                );
                self.files.rename_open_tabs(&old_path, &active_rel);
                if had_old_tab {
                    self.rename_open_map_tab_returns(&old_path, &active_rel);
                }
            }
        }
        let _ = self.scripts.load_project_manifest_from(root);
        self.load_project_prefabs_under(root);
        for rel in &unsaved_prefabs {
            if let Some(pd) = self.prefab_drafts.get(rel) {
                self.prefabs.register_project_draft(rel, pd.saved().clone());
            }
        }
        self.remember_generation(root, read.as_ref());
        self.scene_path = active_target;
        self.retarget_map_tab(&old_path);
        self.undo.mark_saved();
        self.autosave_timer_secs = 0.0;
        self.autosave_owned = None;
        self.accepted_recovery = None;
        self.unrooted_autosave_timer_secs = 0.0;
        self.logged_unrooted_autosave_skip = false;
        self.pending_unrooted_save = None;
        self.cold_welcome_active = false;
        self.modal = None;
        self.last_error_banner = None;
        self.upgrade_recovery_root = None;
        self.record_recent_project(self.files.project_name.clone(), root.display().to_string());
        self.refresh_project_upgrade_offer();
        self.record_carried_project_audit(root, draft, &active_rel);
        self.first_steps.note_opened();
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("Saved session into project `{}`.", root.display()),
        );
        Ok(())
    }

    /// Runs the follow-up action after `save_current_session_into_staged_project` has already
    /// succeeded and `new_project::Panel` has closed, surfacing any follow-up error onto
    /// `last_error_banner` without trapping the user inside the project creation modal.
    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn finish_unrooted_save_follow_up(&mut self, follow_up: UnrootedSaveFollowUp) {
        match follow_up {
            UnrootedSaveFollowUp::StayOpen => {}
            UnrootedSaveFollowUp::ContinuePending(pending) => {
                if let Err(err) = self.execute_pending_destructive_action(pending) {
                    let msg = err.to_string();
                    if self.last_error_banner.is_none() {
                        self.last_error_banner = Some(msg.clone());
                    }
                    self.log(LogLevel::Error, msg);
                }
            }
            UnrootedSaveFollowUp::CloseTab(tab_index) => {
                self.files.pending_close_dirty_tab = None;
                self.remove_tab_unchecked(tab_index);
            }
            UnrootedSaveFollowUp::Share => {
                if self.sharing.is_none() {
                    self.toggle_sharing();
                }
                // Connecting an agent is the next step, and the menu has its setup.
                self.show_mcp_menu();
            }
        }
    }

    // ---------------- Undoable Project File Explorer Actions (`studio-project-files.md` §3) ----------------

    /// Returns human-readable descriptions of entities in `self.doc` referencing `rel_path`.
    pub fn dependents_of_project_file(&self, rel_path: &str) -> Vec<String> {
        engine_scene::file_ops::script_dependents(
            &self.doc,
            &self.registry,
            &self.prefabs,
            rel_path,
        )
    }

    /// Check that `rel` names a file inside the project, as [`Self::project_file_path`] does
    /// without a folder on disk.
    fn check_project_rel(&mut self, rel: &str) -> Result<(), SceneSdkError> {
        engine_scene::project_path::validate_rel(rel)
            .map_err(|reason| self.project_path_error(reason))
    }

    fn project_path_error(&mut self, reason: String) -> SceneSdkError {
        self.last_error_banner = Some(format!("Project files stay inside the project: {reason}."));
        SceneSdkError::ValidationFailed {
            component: "project".to_owned(),
            field: "rel_path".to_owned(),
            reason,
        }
    }

    /// Creates a new `.pscript` file inside the project (`behaviors/...`), writing to `project_root`
    /// when open on disk and recording a reversible `FileUndoRecord::Created` action. The same
    /// operation as MCP's `project_file_edit` `create` ([`engine_scene::file_ops`]).
    pub fn create_project_script(&mut self, rel_path: &str) -> Result<String, SceneSdkError> {
        self.create_project_script_from(rel_path, BehaviorTemplateKind::TalkingCharacter)
    }

    /// [`Self::create_project_script`] starting from `template`: Files' **+ New** behavior, and
    /// MCP's `project_file_edit` `create` with `template`.
    pub fn create_project_script_from(
        &mut self,
        rel_path: &str,
        template: BehaviorTemplateKind,
    ) -> Result<String, SceneSdkError> {
        #[cfg(not(target_family = "wasm"))]
        let _generation = self.active_project_read()?;
        let src = template.template_source();
        let norm = engine_scene::file_ops::create_script(self, rel_path, src)?;
        self.last_error_banner = None;
        self.log(LogLevel::Info, format!("Created script `{norm}`."));
        Ok(norm)
    }

    /// Where Files' **+ New** puts a prefab called `name`.
    pub fn new_prefab_path(&self, name: &str) -> Result<String, SceneSdkError> {
        #[cfg(not(target_family = "wasm"))]
        return engine_scene::file_ops::prefabs::named(self, name);
        #[cfg(target_family = "wasm")]
        Err(SceneSdkError::Io(format!(
            "`{name}` needs a project folder, which only the desktop Studio opens."
        )))
    }

    /// Creates a prefab for maps in `space` and opens it: Files' **+ New** prefab, and the same
    /// operation as MCP's `project_file_edit` `create` with a `.prefab.json` path
    /// ([`engine_scene::file_ops::prefabs`]). Undo File Action takes it back.
    #[cfg(not(target_family = "wasm"))]
    pub fn create_project_prefab(
        &mut self,
        rel_path: &str,
        space: Space,
    ) -> Result<String, SceneSdkError> {
        let _generation = self.active_project_read()?;
        let made = engine_scene::file_ops::prefabs::create(self, rel_path, space, false)?;
        self.last_error_banner = None;
        self.log(LogLevel::Info, format!("Created prefab `{}`.", made.path));
        self.open_project_file(&made.path);
        Ok(made.path)
    }

    /// The browser Studio has no project folder to write a prefab in.
    #[cfg(target_family = "wasm")]
    pub fn create_project_prefab(
        &mut self,
        rel_path: &str,
        _space: Space,
    ) -> Result<String, SceneSdkError> {
        self.new_prefab_path(rel_path)
    }

    /// The built-in library's **Copy to project**: a new script from `template` in
    /// `behaviors/`, under the template's own name or the first free one after it, opened.
    pub fn copy_built_in_behavior(
        &mut self,
        template: BehaviorTemplateKind,
    ) -> Result<String, SceneSdkError> {
        let stem = template
            .default_asset_path()
            .trim_end_matches(".pscript")
            .to_owned();
        let free = |studio: &Self, path: &str| {
            let listed = studio.files.entries.contains_key(path)
                || studio.scripts.drafts.documents.contains_key(path);
            #[cfg(not(target_family = "wasm"))]
            let listed = listed
                || studio
                    .files
                    .project_root
                    .as_ref()
                    .is_some_and(|root| root.join(path).exists());
            !listed
        };
        let path = (1u32..=999)
            .map(|n| {
                if n == 1 {
                    format!("{stem}.pscript")
                } else {
                    format!("{stem}_{n}.pscript")
                }
            })
            .find(|path| free(self, path))
            .ok_or_else(|| {
                let words = format!(
                    "Every name from `{stem}.pscript` to `{stem}_999.pscript` is taken. Rename a copy and try again."
                );
                self.last_error_banner = Some(words.clone());
                SceneSdkError::Io(words)
            })?;
        self.create_project_script_from(&path, template)
    }

    /// Renames `old_rel` to `new_basename` within its parent directory, updating open tabs,
    /// `patina.behavior` entity references, and disk files atomically!
    pub fn rename_project_file(
        &mut self,
        old_rel: &str,
        new_basename: &str,
    ) -> Result<String, SceneSdkError> {
        let new_rel = engine_scene::file_ops::rename_target(old_rel, new_basename)?;
        self.rename_or_move_project_file(old_rel, &new_rel)
    }

    /// Moves `old_rel` into `target_dir` (`"behaviors/north"`, `"Scripts/quests"`, etc.),
    /// preserving its basename, updating references & tabs, and recording undo!
    pub fn move_project_file(
        &mut self,
        old_rel: &str,
        target_dir: &str,
    ) -> Result<String, SceneSdkError> {
        let new_rel = engine_scene::file_ops::move_target(old_rel, target_dir)?;
        self.rename_or_move_project_file(old_rel, &new_rel)
    }

    /// Preflights and executes a rename or move from `old_rel` -> `new_rel` with reference updates & undo.
    pub fn rename_or_move_project_file(
        &mut self,
        old_rel: &str,
        new_rel: &str,
    ) -> Result<String, SceneSdkError> {
        let old_norm = old_rel.trim().replace('\\', "/");
        let new_norm = new_rel.trim().replace('\\', "/");
        if old_norm == new_norm {
            return Ok(new_norm);
        }
        #[cfg(not(target_family = "wasm"))]
        self.check_file_lease(Some(&old_norm), Some(&new_norm))?;
        #[cfg(not(target_family = "wasm"))]
        let _generation = self.active_project_read()?;
        engine_scene::file_ops::rename_or_move(self, &old_norm, &new_norm)?;
        self.last_error_banner = None;
        self.log(
            LogLevel::Info,
            format!("Moved/renamed `{old_norm}` -> `{new_norm}`."),
        );
        if let Some(engine_scene::project_files::FileUndoRecord::RenamedOrMoved {
            references,
            prefabs,
            recovery,
            ..
        }) = self.files.file_undo_stack.last()
            && !(references.is_empty() && prefabs.is_empty() && recovery.is_empty())
        {
            let how = |disk: bool| if disk { "rewritten on disk" } else { "unsaved" };
            let maps: Vec<String> = references
                .iter()
                .map(|m| {
                    format!(
                        "`{}` ({} entities, {})",
                        m.map,
                        m.entities.len(),
                        how(m.disk.is_some())
                    )
                })
                .chain(
                    prefabs
                        .iter()
                        .map(|p| format!("prefab `{}` ({})", p.prefab, how(p.disk.is_some()))),
                )
                .chain(
                    recovery
                        .iter()
                        .map(|r| format!("recovery copy `{}` (rewritten on disk)", r.recovery)),
                )
                .collect();
            self.log(
                LogLevel::Info,
                format!("Re-pointed `{old_norm}` in {}.", maps.join(", ")),
            );
        }
        Ok(new_norm)
    }

    /// Moves `rel_path` to recoverable Trash (`studio-project-files.md` §3), preserving undo state!
    pub fn trash_project_file(&mut self, rel_path: &str) -> Result<(), SceneSdkError> {
        let norm = rel_path.trim().replace('\\', "/");
        #[cfg(not(target_family = "wasm"))]
        if let Some(shared) = self.sharing_status()
            && engine_mcp::embed::lease_file_impact(self, &shared.map, Some(&norm), None).is_some()
        {
            return Err(self.map_change_error(format!(
                "Cannot trash the shared map `{}`. Stop sharing it first.",
                shared.map
            )));
        }
        #[cfg(not(target_family = "wasm"))]
        let _generation = self.active_project_read()?;
        engine_scene::file_ops::trash(self, rel_path)?;
        self.last_error_banner = None;
        self.refresh_validation();
        self.log(
            LogLevel::Info,
            format!("Moved `{norm}` to the project's Trash (Undo File Action restores it)."),
        );
        Ok(())
    }

    /// Undoes the most recent File Explorer operation (`Created`, `RenamedOrMoved`, or `Trashed`).
    pub fn undo_file_operation(&mut self) -> Result<Option<String>, SceneSdkError> {
        #[cfg(not(target_family = "wasm"))]
        self.check_file_lease(None, None)?;
        #[cfg(not(target_family = "wasm"))]
        let _generation = self.active_project_read()?;
        let summary = engine_scene::file_ops::undo(self)?;
        if let Some(summary) = &summary {
            self.log(LogLevel::Info, summary);
        }
        Ok(summary)
    }

    /// Configures the `Files` + side-by-side `Map + Script` showcase (`--files-demo` / `--files-split-demo`).
    pub fn apply_files_showcase(&mut self, side_by_side_split: bool) {
        if let Some(rowan_id) = self.selected_entity
            && let Ok(path) = self.attach_behavior_template(
                rowan_id,
                BehaviorTemplateKind::TalkingCharacter,
                true,
            )
        {
            self.files.rail_mode = LeftRailMode::Files;
            self.files.split_script_beside_map = side_by_side_split;
            self.open_project_file(&path);
            if !side_by_side_split {
                // Keep Map active with both tabs visible so screenshot shows Map + Files tree + tabs!
                self.activate_open_tab(0);
            }
        }
    }

    /// Populates an E1 showcase state on top of the sample scene (paints a 5-tile dirt spur,
    /// places a Town Villager NPC, customizes name `"Bram"` and `walk_speed = 3.5` in the Inspector,
    /// exercises Undo + Redo, and selects `"Rowan"` / `"Bram"`).
    pub fn apply_e1_demo_showcase(&mut self) {
        let stroke = self.allocate_interaction_group();
        for y in 0..=2 {
            let _ = self.paint_specific_tile_at("Ground", IVec2::new(-1, y), 3, Some(stroke));
        }
        for x in -1..=0 {
            let _ = self.paint_specific_tile_at("Ground", IVec2::new(x, 0), 3, Some(stroke));
        }
        if let Ok(npc_id) = self.place_prefab_at("npc.villager", Vec2::new(0.0, 32.0)) {
            let _ = self.set_entity_property(
                npc_id,
                "engine.name",
                "value",
                json!("Villager Bram"),
                None,
            );
            let _ =
                self.set_entity_property(npc_id, "sample.npc", "display_name", json!("Bram"), None);
            let _ = self.set_entity_property(npc_id, "sample.npc", "walk_speed", json!(3.5), None);
            let _ = self.undo();
            let _ = self.redo();
            self.secondary_selection.clear();
            self.selected_entity = Some(npc_id);
        }
    }
}

/// Extracts `[x, y]` world position from a resolved component map.
pub fn extract_xy(resolved: &BTreeMap<String, Value>) -> Vec2 {
    resolved
        .get("engine.transform")
        .and_then(|v| v.get("xy"))
        .and_then(Value::as_array)
        .map(|a| {
            Vec2::new(
                a.first().and_then(Value::as_f64).unwrap_or(0.0) as f32,
                a.get(1).and_then(Value::as_f64).unwrap_or(0.0) as f32,
            )
        })
        .unwrap_or(Vec2::ZERO)
}

/// Why a map point has no cell to edit. Shown by the desktop map viewport.
#[cfg(not(target_family = "wasm"))]
pub(crate) const BEYOND_CELLS: &str = "This point is beyond the map's cells: they end at 2,147,483,647 cells from the origin each way. Pan or fit the view back to the map to edit it.";

/// Whether folders `a` and `b` are the same folder, however each is spelled (relative, through
/// `..` or through a symlink): compared as resolved when both resolve, and as written when
/// either does not (it does not exist, or cannot be read). An empty path is the working folder.
/// Two mounts of one folder (a bind mount) resolve apart, so they count as different.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn same_folder(a: &Path, b: &Path) -> bool {
    let resolve = |p: &Path| {
        let p = if p.as_os_str().is_empty() {
            Path::new(".")
        } else {
            p
        };
        p.canonicalize()
    };
    match (resolve(a), resolve(b)) {
        (Ok(a), Ok(b)) => a == b,
        _ => a == b,
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn lexical_clean_non_symlink_parents(path: &Path) -> PathBuf {
    use std::path::Component;
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => match out.components().next_back() {
                Some(Component::RootDir) => {}
                Some(Component::Normal(_))
                    if std::fs::symlink_metadata(&out).is_ok_and(|m| m.file_type().is_dir()) =>
                {
                    out.pop();
                }
                _ => out.push(comp.as_os_str()),
            },
            other => out.push(other.as_os_str()),
        }
    }
    if out.as_os_str().is_empty() && !path.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        out
    }
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn clean_absolute_project_root(raw: &Path) -> Result<PathBuf, SceneSdkError> {
    let trimmed = Path::new(
        raw.to_str()
            .map_or_else(|| raw.as_os_str(), |s| s.trim().as_ref()),
    );
    if trimmed.as_os_str().is_empty() {
        return Err(SceneSdkError::Io(
            "Choose a named project directory.".to_owned(),
        ));
    }
    if trimmed.is_absolute() {
        return Ok(trimmed.to_path_buf());
    }
    let cwd = std::env::current_dir()
        .map_err(|e| SceneSdkError::Io(format!("Cannot resolve working folder: {e}")))?;
    Ok(lexical_clean_non_symlink_parents(&cwd.join(trimmed)))
}

#[cfg(not(target_family = "wasm"))]
pub(crate) fn resolve_scene_inside_project(
    project_dir: &Path,
    requested_scene: &Path,
    display_scene: &Path,
    display_proj: &Path,
) -> Result<PathBuf, SceneSdkError> {
    use std::path::Component;
    debug_assert!(project_dir.is_absolute());
    let real_proj = project_dir
        .canonicalize()
        .map_err(|e| SceneSdkError::Io(format!("{}: {e}", display_proj.display())))?;
    let candidate = if requested_scene.is_relative() {
        lexical_clean_non_symlink_parents(&project_dir.join(requested_scene))
    } else {
        lexical_clean_non_symlink_parents(requested_scene)
    };
    let outside_err = || {
        SceneSdkError::Io(format!(
            "Scene `{}` is outside project `{}`.",
            display_scene.display(),
            display_proj.display()
        ))
    };
    let real_parent = candidate
        .parent()
        .and_then(|p| p.canonicalize().ok().or_else(|| folder_once_created(p)));
    if let Some(ref rp) = real_parent {
        if !rp.starts_with(&real_proj) {
            return Err(outside_err());
        }
    } else if candidate
        .components()
        .any(|c| matches!(c, Component::ParentDir))
        || (!candidate.starts_with(project_dir) && !candidate.starts_with(&real_proj))
    {
        return Err(outside_err());
    }
    if let Ok(real_file) = candidate.canonicalize()
        && !real_file.starts_with(&real_proj)
    {
        return Err(outside_err());
    }
    if !candidate
        .components()
        .any(|c| matches!(c, Component::ParentDir))
        && candidate.starts_with(project_dir)
    {
        Ok(candidate)
    } else if let (Some(rp), Some(name)) = (real_parent, candidate.file_name())
        && let Ok(rel_dir) = rp.strip_prefix(&real_proj)
    {
        let base = if rel_dir.as_os_str().is_empty() {
            project_dir.to_path_buf()
        } else {
            project_dir.join(rel_dir)
        };
        Ok(base.join(name))
    } else {
        Err(outside_err())
    }
}

/// Named policy cap on directory entries inspected during fallback project scene discovery.
#[cfg(not(target_family = "wasm"))]
pub(crate) const MAX_SCENE_DISCOVERY_ENTRIES: u64 = 16_384;

#[cfg(not(target_family = "wasm"))]
pub(crate) fn discover_any_project_scene(project_dir: &Path) -> Option<PathBuf> {
    use std::collections::VecDeque;

    fn read_sorted_dir_entries(
        dir: &Path,
        remaining: &mut u64,
    ) -> Option<Vec<(PathBuf, std::fs::FileType, String)>> {
        let rd = std::fs::read_dir(dir).ok()?;
        let mut out = Vec::new();
        for entry in rd.flatten() {
            if *remaining == 0 {
                break;
            }
            *remaining -= 1;
            let Ok(ft) = entry.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let name = entry.file_name();
            let Some(name_str) = name.to_str() else {
                continue;
            };
            if name_str.starts_with('.') {
                continue;
            }
            out.push((entry.path(), ft, name_str.to_owned()));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Some(out)
    }

    let mut remaining = MAX_SCENE_DISCOVERY_ENTRIES;
    let top_entries = read_sorted_dir_entries(project_dir, &mut remaining)?;
    let mut preferred_queue: VecDeque<(PathBuf, u32)> = VecDeque::new();
    let mut other_queue: VecDeque<(PathBuf, u32)> = VecDeque::new();
    let mut root_scenes: Vec<PathBuf> = Vec::new();

    for (path, ft, name_str) in top_entries {
        if ft.is_dir() {
            if name_str.eq_ignore_ascii_case("target") || name_str.eq_ignore_ascii_case("exports") {
                continue;
            }
            if name_str.eq_ignore_ascii_case("maps") || name_str.eq_ignore_ascii_case("scenes") {
                preferred_queue.push_back((path, 1));
            } else {
                other_queue.push_back((path, 1));
            }
        } else if ft.is_file() && engine_scene::project_path::has_scene_json_ext(&path) {
            root_scenes.push(path);
        }
    }

    while let Some((dir, depth)) = preferred_queue.pop_front() {
        if depth > crate::MAX_PROJECT_SCAN_DEPTH || remaining == 0 {
            continue;
        }
        let Some(entries) = read_sorted_dir_entries(&dir, &mut remaining) else {
            continue;
        };
        for (path, ft, _) in &entries {
            if ft.is_file() && engine_scene::project_path::has_scene_json_ext(path) {
                return Some(path.clone());
            }
        }
        if depth < crate::MAX_PROJECT_SCAN_DEPTH {
            for (path, ft, _) in entries {
                if ft.is_dir() {
                    preferred_queue.push_back((path, depth.saturating_add(1)));
                }
            }
        }
    }

    if let Some(first_root_scene) = root_scenes.into_iter().next() {
        return Some(first_root_scene);
    }

    while let Some((dir, depth)) = other_queue.pop_front() {
        if depth > crate::MAX_PROJECT_SCAN_DEPTH || remaining == 0 {
            continue;
        }
        let Some(entries) = read_sorted_dir_entries(&dir, &mut remaining) else {
            continue;
        };
        for (path, ft, _) in &entries {
            if ft.is_file() && engine_scene::project_path::has_scene_json_ext(path) {
                return Some(path.clone());
            }
        }
        if depth < crate::MAX_PROJECT_SCAN_DEPTH {
            for (path, ft, _) in entries {
                if ft.is_dir() {
                    other_queue.push_back((path, depth.saturating_add(1)));
                }
            }
        }
    }
    None
}

#[cfg(all(test, not(target_family = "wasm")))]
mod same_folder_tests {
    use super::same_folder;
    use std::path::Path;

    #[test]
    fn disconnected_project_preserves_held_documents_and_explains_the_missing_folder() {
        use super::{PendingDestructiveAction, StudioModal, StudioState};
        use std::fs;
        let project = tempfile::tempdir().unwrap();
        let root = project.path().to_owned();
        fs::create_dir(root.join("scenes")).unwrap();
        let scene = engine_scene::SceneDocument::new_template("Dock", 16);
        fs::write(
            root.join("scenes/main.scene.json"),
            scene.to_json_pretty().unwrap(),
        )
        .unwrap();
        fs::write(root.join("patina.project.json"),
            r#"{"format_version":1,"default_scene":"scenes/main.scene.json","include_sample_assets":false}"#).unwrap();
        let mut studio = StudioState::new_with_sample();
        studio.open_project_directory(&root).unwrap();
        let before = studio.doc.clone();
        project.close().unwrap();

        let mut reports = vec![
            ("Save", studio.save_scene().unwrap_err().to_string()),
            (
                "Save All",
                studio.save_all_documents().unwrap_err().to_string(),
            ),
            (
                "Discard",
                studio.discard_map_document().unwrap_err().to_string(),
            ),
            ("Play", studio.start_play().unwrap_err().to_string()),
        ];
        studio.last_error_banner = None;
        let missing = "behaviors/missing.pscript";
        studio.open_project_file(missing);
        assert!(!studio.scripts.drafts.documents.contains_key(missing));
        reports.push(("Load script", studio.last_error_banner.clone().unwrap()));
        studio.modal = Some(StudioModal::UnsavedChangesPrompt {
            pending: PendingDestructiveAction::RecoverAutosave,
        });
        reports.push((
            "Save before recovery",
            studio.confirm_save_and_continue().unwrap_err().to_string(),
        ));
        studio.modal = None;
        reports.push((
            "Recovery",
            studio.recover_autosave().unwrap_err().to_string(),
        ));
        let share_dir = tempfile::tempdir().unwrap();
        reports.push((
            "Share",
            studio
                .start_sharing(Some(share_dir.path()), std::sync::Arc::new(|| {}))
                .unwrap_err(),
        ));
        reports.push((
            "Apply",
            studio.apply_project_upgrade(&"0".repeat(64)).unwrap_err(),
        ));
        reports.push(("Restore", studio.restore_project_upgrade(1).unwrap_err()));
        assert_eq!(studio.doc, before);
        assert!(studio.sharing_status().is_none());
        assert!(!root.exists());
        for (operation, report) in &reports {
            assert!(
                report.contains("upgrade.project_missing")
                    && report.contains("Reconnect")
                    && !report.contains("upgrade.generation_changed"),
                "{operation} returned {report}. Diagnostics: {reports:?}"
            );
        }
    }

    #[test]
    fn a_folder_is_itself_however_it_is_spelled() {
        let cwd = std::env::current_dir().unwrap();
        assert!(
            same_folder(Path::new(""), &cwd),
            "the empty path is the working folder"
        );
        assert!(same_folder(Path::new("."), Path::new("")));
        assert!(same_folder(&cwd.join("src/.."), &cwd));
        assert!(!same_folder(&cwd.join("src"), &cwd));
        // A folder that does not resolve is compared as written.
        let gone = cwd.join("no-such-folder");
        assert!(same_folder(&gone, &gone));
        assert!(!same_folder(&gone.join("../no-such-folder"), &gone));
        assert!(!same_folder(&gone, &cwd));
    }
}

/// The folder `path` names once a save has created the folders it lacks, as
/// `std::fs::create_dir_all` makes them on Unix: `None` when that cannot be told. Each step
/// that exists is resolved by the file system, so a link is followed before a `..` after it is
/// taken. A step that does not exist (nothing at all is there, not even a broken link) is a
/// real folder the save creates, so a `..` after it returns to the folder it is made in. A `..`
/// is never taken across a step that exists by its spelling alone. A step that exists but is
/// not a folder that resolves (a broken link, a file, an unreadable folder) gives `None`: the
/// save fails there, unless an earlier step of the same path makes a broken link's target
/// (`newdir/../lv` with `lv` leading to `newdir`), which is judged as written (item 166).
#[cfg(not(target_family = "wasm"))]
fn folder_once_created(path: &Path) -> Option<PathBuf> {
    use std::path::Component;
    let mut folder = PathBuf::new();
    // How many of the last steps of `folder` the save creates.
    let mut created = 0_usize;
    for component in path.components() {
        match component {
            Component::Prefix(_) | Component::RootDir => folder.push(component.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir if created > 0 => {
                folder.pop();
                created -= 1;
            }
            Component::ParentDir => folder = folder.join("..").canonicalize().ok()?,
            Component::Normal(name) if created > 0 => {
                folder.push(name);
                created += 1;
            }
            Component::Normal(name) => {
                let next = folder.join(name);
                match next.canonicalize() {
                    Ok(real) if real.is_dir() => folder = real,
                    Ok(_) => return None,
                    Err(_)
                        if std::fs::symlink_metadata(&next)
                            .is_err_and(|err| err.kind() == std::io::ErrorKind::NotFound) =>
                    {
                        folder = next;
                        created = 1;
                    }
                    Err(_) => return None,
                }
            }
        }
    }
    if folder.as_os_str().is_empty() {
        folder = Path::new(".").canonicalize().ok()?;
    }
    Some(folder)
}

#[cfg(test)]
#[cfg(unix)]
mod folder_once_created_tests {
    use super::folder_once_created;

    #[test]
    fn a_folder_is_judged_as_it_resolves_once_its_missing_folders_exist() {
        let top = tempfile::tempdir().unwrap();
        let root = top.path().canonicalize().unwrap();
        std::fs::create_dir_all(root.join("scenes")).unwrap();
        std::fs::create_dir_all(root.join("other/deeper")).unwrap();
        std::fs::write(root.join("file"), "").unwrap();
        std::os::unix::fs::symlink(root.join("scenes"), root.join("levels")).unwrap();
        std::os::unix::fs::symlink(root.join("other/deeper"), root.join("alt")).unwrap();
        std::os::unix::fs::symlink(root.join("gone"), root.join("broken")).unwrap();
        let judged = |spelled: &str| folder_once_created(&root.join(spelled));
        for (spelled, folder) in [
            ("scenes", "scenes"),
            ("scenes/../scenes", "scenes"),
            ("newdir/../scenes", "scenes"),
            ("newdir/a/../../scenes", "scenes"),
            ("scenes/newdir/..", "scenes"),
            ("./newdir/./..//scenes", "scenes"),
            ("newdir", "newdir"),
            ("newdir/sub/..", "newdir"),
            ("newdir/../newdir2", "newdir2"),
            // Through a link, a `..` is taken from where the link leads, never from its name.
            ("levels", "scenes"),
            ("levels/newdir/..", "scenes"),
            ("newdir/../levels", "scenes"),
            ("alt/newdir/../..", "other"),
            ("alt/newdir/../../scenes", "other/scenes"),
        ] {
            assert_eq!(judged(spelled), Some(root.join(folder)), "{spelled}");
        }
        assert_eq!(
            judged("newdir/../../outside"),
            Some(root.parent().unwrap().join("outside"))
        );
        // A broken link, a file, or a step through a file, is not a folder the save creates.
        for spelled in [
            "broken/..",
            "broken/x/..",
            "file/x/..",
            "newdir/../file",
            "newdir/../scenes/../file",
        ] {
            assert_eq!(judged(spelled), None, "{spelled}");
        }
    }
}

fn json_to_script_value(val: &Value) -> Option<ScriptValue> {
    engine_script::scene_play::json_to_script_value(val).ok()
}

fn speaker_name_for_scene_id(session: &PreviewSession, sid: SceneEntityId) -> String {
    let Some(&ecs_e) = session.map.scene_to_ecs.get(&sid) else {
        return format!("Entity #{}", sid.0);
    };
    // The same rule as exported games (`engine_sprite::starter_play::speaker_name`), written
    // here because Studio's web build does not link `engine_sprite`.
    let world = session.world();
    if let Ok(npc) = world.get::<&engine_scene::starter::SampleNpc>(ecs_e) {
        return npc.display_name.clone();
    }
    if let Ok(name) = world.get::<&Name>(ecs_e) {
        return name.0.clone();
    }
    format!("Entity #{}", sid.0)
}

/// Studio's side of the Files-panel operations in [`engine_scene::file_ops`]: script drafts,
/// editor tabs, drafts of prefabs and loop points, the open map and its references.
impl engine_scene::file_ops::ProjectFileHost for StudioState {
    fn files(&self) -> &ProjectExplorerState {
        &self.files
    }

    fn files_mut(&mut self) -> &mut ProjectExplorerState {
        &mut self.files
    }

    fn active_map(&self) -> String {
        self.current_map_path()
    }

    fn trash_would_lose_edits(&self, rel: &str) -> bool {
        #[cfg(not(target_family = "wasm"))]
        if self.loop_drafts.get(rel).is_some_and(|draft| draft.dirty()) {
            return true;
        }
        self.parked_maps.get(rel).is_some_and(MapTabState::dirty)
    }

    fn script_source(&self, rel: &str) -> Option<String> {
        self.scripts
            .drafts
            .documents
            .get(rel)
            .map(|d| d.source.clone())
    }

    fn has_dependents(&self, rel: &str) -> bool {
        !self.dependents_of_project_file(rel).is_empty()
    }

    fn held_maps(&self, script: &str) -> Vec<engine_scene::project_files::MapReferences> {
        let held = |map: String, doc: &SceneDocument| engine_scene::project_files::MapReferences {
            map,
            entities: engine_scene::file_ops::script_reference_targets(doc, script),
            disk: None,
        };
        std::iter::once(held(self.current_map_path(), &self.doc))
            .chain(
                self.parked_maps
                    .iter()
                    .map(|(path, map)| held(path.clone(), &map.doc)),
            )
            .collect()
    }

    fn script_drafts(&mut self) -> Option<&mut dyn engine_scene::drafts::ScriptTrash> {
        Some(&mut self.scripts.drafts)
    }

    fn prefab_drafts(&mut self) -> Option<&mut engine_scene::drafts::PrefabDrafts> {
        Some(&mut self.prefab_drafts)
    }

    fn held_prefabs(&self, script: &str) -> Vec<(String, bool)> {
        self.prefab_drafts.uses_script(script)
    }

    fn relocated_prefabs(
        &mut self,
        old: &str,
        new: &str,
        restrict: Option<&[engine_scene::project_files::PrefabReferences]>,
    ) -> Vec<String> {
        // A prefab tab's draft gets the new path as an edit on the draft: Undo in that tab
        // takes it back, and the prefab stays unsaved until the user (or an agent) saves it.
        let only: Option<Vec<&str>> =
            restrict.map(|only| only.iter().map(|p| p.prefab.as_str()).collect());
        self.prefab_drafts.point_script(old, new, only.as_deref())
    }

    fn prefab_registry(&mut self) -> Option<&mut PrefabRegistry> {
        Some(&mut self.prefabs)
    }

    #[cfg(not(target_family = "wasm"))]
    fn held_prefab_users(&self, id: &str) -> Vec<String> {
        std::iter::once((self.current_map_path(), &self.doc))
            .chain(
                self.parked_maps
                    .iter()
                    .map(|(path, map)| (path.clone(), &map.doc)),
            )
            .filter(|(_, doc)| engine_scene::file_ops::prefabs::uses_prefab(doc, id))
            .map(|(path, _)| path)
            .collect()
    }

    #[cfg(target_family = "wasm")]
    fn held_prefab_users(&self, _id: &str) -> Vec<String> {
        Vec::new()
    }

    fn reload_prefabs(&mut self) {
        // The files' problems were logged when the project opened.
        #[cfg(not(target_family = "wasm"))]
        if let Some(root) = self.files.project_root.clone() {
            let _ = self.prefabs.load_project_prefabs(&root);
        }
        self.refresh_validation();
    }

    fn refused(&mut self, banner: String) {
        self.last_error_banner = Some(banner);
    }

    fn created_script(&mut self, rel: &str, source: &str, wrote_disk: bool) {
        self.scripts.drafts.created(rel, source, wrote_disk);
        self.open_project_file(rel);
    }

    fn relocated(
        &mut self,
        old_norm: &str,
        new_norm: &str,
        kind: ProjectItemKind,
        restrict: Option<&[engine_scene::project_files::MapReferences]>,
    ) -> Vec<engine_scene::project_files::MapReferences> {
        // The script's draft goes with it; the next autosave writes its recovery file under
        // its new name.
        if self.scripts.drafts.relocated(old_norm, new_norm)
            && self.scripts.active_script.as_deref() == Some(old_norm)
        {
            self.scripts.active_script = Some(new_norm.to_owned());
        }
        self.prefab_drafts.relocated(old_norm, new_norm);
        self.rename_all_tab_returns(old_norm, new_norm);
        #[cfg(not(target_family = "wasm"))]
        self.prefabs.relocate_project_prefab(old_norm, new_norm);
        #[cfg(not(target_family = "wasm"))]
        self.loop_drafts.relocate_discard(old_norm, new_norm);
        #[cfg(not(target_family = "wasm"))]
        if let Some(mut draft) = self.loop_drafts.remove(old_norm) {
            if let Some(root) = &self.files.project_root {
                draft.relocate(root, new_norm);
            }
            self.loop_drafts.insert(new_norm.to_owned(), draft);
        }
        // Update active map path or parked map if a scene was renamed
        #[cfg(not(target_family = "wasm"))]
        if kind == ProjectItemKind::MapScene {
            // What Studio knows of the map's file moves with it, so its next save is checked
            // at the new path, and a later file at the old one is not judged by it.
            let full = |rel: &str| {
                self.files
                    .project_root
                    .as_ref()
                    .map_or_else(|| PathBuf::from(rel), |root| root.join(rel))
            };
            let (from, to) = (full(old_norm), full(new_norm));
            self.known_maps.moved(&from, &to);
            // While Studio shares this map, the session follows it. (An agent's own file action
            // runs while the sharing is lent out, and the pump follows it.)
            self.shared_map_relocated(old_norm, new_norm);
            if self.current_map_path() == old_norm {
                if let Some(ref root) = self.files.project_root {
                    self.scene_path = root.join(new_norm);
                } else {
                    self.scene_path = PathBuf::from(new_norm);
                }
            } else if let Some(mut parked) = self.parked_maps.remove(old_norm) {
                if let Some(ref root) = self.files.project_root {
                    parked.scene_path = root.join(new_norm);
                } else {
                    parked.scene_path = PathBuf::from(new_norm);
                }
                self.parked_maps.insert(new_norm.to_owned(), parked);
            }
        }
        #[cfg(target_family = "wasm")]
        let _ = kind;
        // Point `patina.behavior.asset` references in the open map and in every map open in
        // another tab at the new path. These are scene edits like any other: one undoable step
        // on each map's own undo stack, which leaves the map unsaved until the user (or an
        // agent) saves it. Nothing is written behind the undo stacks' back; maps that are not
        // open are rewritten on disk by `file_ops`.
        let mut maps = Vec::new();
        let mut failures = Vec::new();
        let active = self.current_map_path();
        if let Some(only) = engine_scene::file_ops::restriction(restrict, &active) {
            let group = self.allocate_interaction_group();
            let (updated, failed) = engine_scene::file_ops::point_script_references(
                &mut self.doc,
                &mut self.undo,
                &self.registry,
                &self.prefabs,
                old_norm,
                new_norm,
                only,
                group,
            );
            maps.push((active, updated));
            failures.extend(failed.into_iter().map(|f| (self.current_map_path(), f)));
        }
        let parked: Vec<String> = self.parked_maps.keys().cloned().collect();
        for path in parked {
            let Some(only) = engine_scene::file_ops::restriction(restrict, &path) else {
                continue;
            };
            let group = self.allocate_interaction_group();
            let Some(map) = self.parked_maps.get_mut(&path) else {
                continue;
            };
            let (updated, failed) = engine_scene::file_ops::point_script_references(
                &mut map.doc,
                &mut map.undo,
                &self.registry,
                &self.prefabs,
                old_norm,
                new_norm,
                only,
                group,
            );
            failures.extend(failed.into_iter().map(|f| (path.clone(), f)));
            maps.push((path, updated));
        }
        for (map, (eid, error)) in failures {
            self.log(
                LogLevel::Warn,
                format!(
                    "Entity {eid} in `{map}` still points at `{old_norm}`: {error}. Set its script by hand."
                ),
            );
        }
        self.refresh_validation();
        maps.into_iter()
            .map(
                |(map, entities)| engine_scene::project_files::MapReferences {
                    map,
                    entities,
                    disk: None,
                },
            )
            .collect()
    }

    fn removed(&mut self, rel: &str) {
        #[cfg(not(target_family = "wasm"))]
        self.loop_drafts.forget_discard(rel);
        self.scripts.drafts.removed(rel);
        if self.scripts.active_script.as_deref() == Some(rel) {
            self.scripts.active_script = self.scripts.drafts.documents.keys().next().cloned();
            self.scripts.surface = WorkspaceSurface::Map;
        }
        if let Some(tab_idx) = self
            .files
            .open_tabs
            .iter()
            .position(|t| t.canonical_path() == rel)
            && self.files.open_tabs.len() > 1
        {
            self.remove_tab_unchecked(tab_idx);
        }
    }

    fn restored(&mut self, rel: &str, script_source: Option<String>) {
        if let Some(src) = script_source {
            self.scripts.drafts.restored(rel, src);
        }
        self.refresh_validation();
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
fn split_history_follows_the_same_document_as_save() {
    let project = tempfile::tempdir().unwrap();
    let mut s = StudioState::new_with_sample();
    s.bootstrap_and_open_sample_project(project.path()).unwrap();
    let map = s.current_map_path();
    let script = s.create_project_script("behaviors/split").unwrap();
    s.open_project_file(&map);
    let before = s.doc.clone();
    let cell = IVec2::new(-2, 1);
    let old = before.layer("Ground").unwrap().get_tile(cell);
    s.paint_specific_tile_at("Ground", cell, if old == 3 { 1 } else { 3 }, None)
        .unwrap();
    let revision = s.undo.revision();
    s.open_project_file_beside_map(&script);
    assert_eq!(s.scripts.surface, WorkspaceSurface::Map);
    assert!(!s.map_history_active());
    assert_eq!(s.document_history_counts(), (0, 0));
    let original = s.scripts.active_doc().unwrap().source.clone();
    let edited = format!("{original}\n# split draft\n");
    s.update_active_script_source(edited.clone());
    s.execute_command_action(CommandAction::SaveScene);
    assert_eq!(
        std::fs::read_to_string(project.path().join(&script)).unwrap(),
        edited
    );
    assert!(s.active_map_dirty());
    assert_eq!(s.document_history_labels(), ["Edit script"]);
    s.execute_command_action(CommandAction::Undo);
    assert_eq!(s.scripts.active_doc().unwrap().source, original);
    assert_eq!(s.document_history_counts(), (0, 1));
    s.execute_command_action(CommandAction::Undo);
    s.execute_command_action(CommandAction::Redo);
    assert_eq!(s.scripts.active_doc().unwrap().source, edited);
    assert_eq!(s.undo.revision(), revision);

    s.open_project_file(&map);
    assert!(s.files.split_script_beside_map && s.map_history_active());
    s.execute_command_action(CommandAction::Undo);
    assert_eq!(s.doc, before);
    assert_eq!(s.scripts.active_doc().unwrap().source, edited);
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
fn split_history_refuses_a_different_held_script() {
    let mut s = StudioState::new_with_sample();
    let entity = s.selected_entity.unwrap();
    let tab = s.create_project_script("behaviors/selected").unwrap();
    let other = s.create_project_script("behaviors/other").unwrap();
    s.update_active_script_source("# held draft".into());
    s.open_project_file_beside_map(&tab);
    s.attach_existing_behavior(entity, &other).unwrap();
    assert_eq!(s.files.open_tabs[s.files.active_tab].canonical_path(), tab);
    assert_eq!(s.scripts.active_doc().unwrap().asset_path, other);
    assert_eq!(s.document_history_counts(), (0, 0));
    let revision = s.undo.revision();
    s.execute_command_action(CommandAction::Undo);
    assert!(
        s.last_error_banner
            .as_deref()
            .unwrap()
            .contains("script tab")
    );
    assert_eq!(s.scripts.active_doc().unwrap().source, "# held draft");
    assert_eq!(s.undo.revision(), revision);
}

#[test]
fn undo_trash_restores_both_sides_of_a_clean_script_history() {
    let mut studio = StudioState::new_with_sample();
    let rel = studio.create_project_script("behaviors/lantern").unwrap();
    let original = studio.scripts.drafts.documents[&rel].source.clone();
    studio.update_active_script_source("# later edit".into());
    assert!(studio.undo_script());
    assert!(!studio.is_project_path_dirty(&rel));
    let before = studio.scripts.drafts.documents[&rel].draft_rev;

    studio.trash_project_file(&rel).unwrap();
    studio.undo_file_operation().unwrap();
    studio.open_project_file(&rel);
    assert_ne!(studio.scripts.drafts.documents[&rel].draft_rev, before);
    assert!(!studio.is_project_path_dirty(&rel));
    assert!(studio.redo_script());
    assert_eq!(studio.scripts.drafts.documents[&rel].source, "# later edit");
    assert!(studio.undo_script());
    assert_eq!(studio.scripts.drafts.documents[&rel].source, original);
}

#[cfg(test)]
mod particle_authoring_tests {
    use super::*;
    use engine_core::{ParticleBlendMode, ParticleEmitterConfig2d};

    #[test]
    fn studio_authors_undoes_and_instantiates_particle_emitters_in_play() {
        let mut studio = StudioState::new_with_sample();
        let entity = studio.selected_entity.expect("selected sample entity");
        studio
            .set_entity_property(
                entity,
                engine_scene::particles::COMPONENT,
                "blend",
                json!("additive"),
                None,
            )
            .unwrap();
        studio
            .set_entity_property(
                entity,
                engine_scene::particles::COMPONENT,
                "height_velocity",
                json!(36.0),
                None,
            )
            .unwrap();

        let resolved = studio.resolve_effective_components(entity).unwrap();
        let cfg: ParticleEmitterConfig2d =
            serde_json::from_value(resolved[engine_scene::particles::COMPONENT].clone()).unwrap();
        assert_eq!(cfg.blend, ParticleBlendMode::Additive);
        assert_eq!(cfg.height_velocity, 36.0);
        assert!(
            !cfg.sample_preview_particles(Vec2::splat(64.0), 1.5, 32)
                .is_empty()
        );

        // Enter Play and confirm the isolated PreviewSession carries the live ParticleEmitterConfig2d.
        studio.start_play().unwrap();
        let pie = studio.pie.as_ref().unwrap();
        let ecs = pie.session.map.scene_to_ecs[&entity];
        let live = pie
            .session
            .world()
            .get::<&ParticleEmitterConfig2d>(ecs)
            .unwrap();
        assert_eq!(live.blend, ParticleBlendMode::Additive);
        assert_eq!(live.height_velocity, 36.0);
        drop(live);
        studio.stop_play();

        // Undo reverts height_velocity cleanly.
        studio.undo().unwrap();
        let after_undo = studio.resolve_effective_components(entity).unwrap();
        let reverted: ParticleEmitterConfig2d =
            serde_json::from_value(after_undo[engine_scene::particles::COMPONENT].clone()).unwrap();
        assert_eq!(reverted.height_velocity, 24.0);
    }

    #[test]
    fn studio_authors_undoes_and_instantiates_audio_emitters_in_play() {
        use engine_core::{AudioBusKind, AudioEmitterConfig2d};

        let mut studio = StudioState::new_with_sample();
        let entity = studio.selected_entity.expect("selected sample entity");
        studio
            .set_entity_property(
                entity,
                engine_scene::audio_emitter::COMPONENT,
                "sound",
                json!("audio/fire.wav"),
                None,
            )
            .unwrap();
        studio
            .set_entity_property(
                entity,
                engine_scene::audio_emitter::COMPONENT,
                "bus",
                json!("music"),
                None,
            )
            .unwrap();
        studio
            .set_entity_property(
                entity,
                engine_scene::audio_emitter::COMPONENT,
                "far_px",
                json!(320.0),
                None,
            )
            .unwrap();

        studio.start_play().unwrap();
        let pie = studio.pie.as_ref().unwrap();
        let ecs = pie.session.map.scene_to_ecs[&entity];
        let live = pie
            .session
            .world()
            .get::<&AudioEmitterConfig2d>(ecs)
            .unwrap();
        assert_eq!(live.sound, "audio/fire.wav");
        assert_eq!(live.bus, AudioBusKind::Music);
        assert_eq!(live.far_px, 320.0);
        drop(live);
        studio.stop_play();

        studio.undo().unwrap();
        let after_undo = studio.resolve_effective_components(entity).unwrap();
        let reverted: AudioEmitterConfig2d =
            serde_json::from_value(after_undo[engine_scene::audio_emitter::COMPONENT].clone())
                .unwrap();
        assert_eq!(reverted.far_px, 240.0);
    }
}

#[cfg(test)]
pub(crate) mod studio_history_tests {
    use super::*;

    /// Moves the first entity that has a transform, so the history records one entry.
    fn edit(studio: &mut StudioState) {
        let id = *studio
            .doc
            .entities
            .iter()
            .find(|(_, e)| e.components.contains_key("engine.transform"))
            .expect("a placed entity")
            .0;
        studio
            .set_entity_property(id, "engine.transform", "xy", json!([3.0, 4.0]), None)
            .unwrap();
    }

    #[cfg(not(target_family = "wasm"))]
    fn disconnected_loose_save_as() -> (tempfile::TempDir, PathBuf, StudioState) {
        let parent = tempfile::tempdir().unwrap();
        let folder = parent.path().join("new");
        let path = folder.join("map.scene.json");
        let mut studio = StudioState::new_with_sample();
        assert!(!folder.exists());
        studio.save_scene_to(&path).unwrap();
        assert!(path.is_file() && studio.files.project_root.is_none());
        std::fs::rename(&folder, parent.path().join("offline")).unwrap();
        edit(&mut studio);
        assert!(studio.undo.is_dirty());
        (parent, folder, studio)
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn disconnected_project_after_loose_save_as_allows_play_but_skips_autosave() {
        let (_parent, folder, mut studio) = disconnected_loose_save_as();
        let held = studio.doc.clone();
        studio.start_play().unwrap();
        studio.stop_play();
        studio.tick_autosave(60.0);
        assert!(!folder.exists(), "autosave recreated the loose map folder");
        let reason = studio.last_error_banner.as_deref().unwrap();
        assert!(reason.contains("upgrade.project_missing"), "{reason}");
        assert_eq!(studio.doc, held);
        assert!(studio.undo.is_dirty());
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn disconnected_project_after_loose_save_as_refuses_save_until_reconnected() {
        let (parent, folder, mut studio) = disconnected_loose_save_as();
        let held = studio.doc.clone();
        let saved = studio.save_scene();
        assert!(
            !folder.exists(),
            "Save recreated the loose map folder: {saved:?}"
        );
        let error = saved.unwrap_err();
        assert!(
            error.to_string().contains("upgrade.project_missing"),
            "{error}"
        );
        assert_eq!(studio.doc, held);
        assert!(studio.undo.is_dirty());
        std::fs::rename(parent.path().join("offline"), &folder).unwrap();
        assert_eq!(studio.save_scene().unwrap(), folder.join("map.scene.json"));
        assert!(!studio.undo.is_dirty());
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn disconnected_project_files_create_does_not_recreate_the_folder() {
        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("game");
        let mut studio = StudioState::new_with_sample();
        studio.bootstrap_and_open_sample_project(&root).unwrap();
        std::fs::rename(&root, parent.path().join("offline")).unwrap();
        let path = "behaviors/disconnected.pscript";
        let created = studio.create_project_script(path);
        assert!(!root.exists(), "Files recreated the project: {created:?}");
        let error = created.unwrap_err();
        assert!(
            error.to_string().contains("upgrade.project_missing"),
            "{error}"
        );
        assert!(!studio.scripts.drafts.documents.contains_key(path));
        assert!(!studio.files.entries.contains_key(path));
        assert!(studio.files.file_undo_stack.is_empty());
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn preview_before_upgrade() -> (tempfile::TempDir, StudioState) {
        let project = tempfile::tempdir().unwrap();
        let root = project.path();
        let preview = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../testdata/upgrade/preview1/meadowbrook");
        for rel in ["scenes/meadowbrook.scene.json", "behaviors/guide.pscript"] {
            let path = root.join(rel);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::copy(preview.join(rel), path).unwrap();
        }
        let mut held = StudioState::new_with_sample();
        held.open_project_directory(root).unwrap();
        (project, held)
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn upgrade_in_another_window(root: &Path) {
        let mut writer = StudioState::new_with_sample();
        writer.open_project_directory(root).unwrap();
        let plan = writer.project_upgrade_offer().unwrap().plan.plan_id.clone();
        writer.apply_project_upgrade(&plan).unwrap();
    }

    #[cfg(not(target_family = "wasm"))]
    fn project_upgraded_by_another_window() -> (tempfile::TempDir, StudioState) {
        let (project, mut held) = preview_before_upgrade();
        held.create_project_script("lantern").unwrap();
        held.open_project_file("behaviors/guide.pscript");
        assert!(!held.has_any_unsaved_changes());
        upgrade_in_another_window(project.path());
        (project, held)
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn stale_project_direct_prefab_save_preserves_file_recovery_and_undo() {
        assert_stale_prefab_action(StudioState::save_prefab_draft);
    }

    #[cfg(not(target_family = "wasm"))]
    pub(crate) fn assert_stale_prefab_action(
        action: impl FnOnce(&mut StudioState, &str) -> Result<(), SceneSdkError>,
    ) {
        use engine_scene::drafts::PrefabOp;
        use std::fs;

        let (project, mut held) = preview_before_upgrade();
        let root = project.path();
        let path = "prefabs/villager.prefab.json";
        let file = root.join(path);
        fs::create_dir(root.join("prefabs")).unwrap();
        let original = held.prefabs.get("npc.villager").unwrap().clone();
        original.save_to_path(&file).unwrap();
        let saved = fs::read(&file).unwrap();
        held.files
            .register_prefab_entry(path, Some(original.prefab_id.clone()));
        held.open_project_file(path);
        assert_eq!(held.active_prefab_path().as_deref(), Some(path));
        upgrade_in_another_window(root);
        // The prefab itself did not change, so its individual hash still matches.
        assert_eq!(fs::read(&file).unwrap(), saved);

        let rename = |studio: &mut StudioState, name: &str| {
            assert!(
                studio
                    .edit_prefab(
                        path,
                        PrefabOp::Field {
                            component: "sample.npc".into(),
                            field: "display_name".into(),
                            value: json!(name),
                        },
                        None
                    )
                    .unwrap()
            );
        };
        let mut current = StudioState::new_with_sample();
        current.open_project_directory(root).unwrap();
        current.open_project_file(path);
        rename(&mut current, "New window");
        current.tick_autosave(60.0);
        let sidecar = engine_scene::document::autosave_path_for(&file);
        let recovered = fs::read(&sidecar).unwrap();

        rename(&mut held, "Stale window");
        let draft = held.prefab_drafts.get(path).unwrap();
        let edited = draft.value().clone();
        let revision = draft.revision();
        let refusal = action(&mut held, path).unwrap_err();
        assert!(
            refusal.to_string().contains("upgrade.generation_changed"),
            "{refusal}"
        );
        assert_eq!(fs::read(&file).unwrap(), saved);
        assert_eq!(fs::read(&sidecar).unwrap(), recovered);
        let draft = held.prefab_drafts.get(path).unwrap();
        assert!(draft.dirty());
        assert_eq!(draft.value(), &edited);
        assert_eq!(draft.revision(), revision);
        assert_eq!(draft.history(), (1, 0));
        held.undo().unwrap().unwrap();
        assert_eq!(held.prefab_drafts.get(path).unwrap().value(), &original);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn stale_project_files_actions_preserve_the_current_generation_and_undo() {
        let (project, mut held) = project_upgraded_by_another_window();
        let root = project.path();
        let script = "behaviors/lantern.pscript";
        let saved = std::fs::read(root.join(script)).unwrap();
        assert_eq!(held.files.file_undo_stack.len(), 1);
        for refused in [
            held.create_project_script("wick").unwrap_err(),
            held.rename_project_file(script, "torch").unwrap_err(),
            held.move_project_file(script, "behaviors/new").unwrap_err(),
            held.trash_project_file(script).unwrap_err(),
            held.undo_file_operation().unwrap_err(),
        ] {
            assert!(
                refused.to_string().contains("upgrade.generation_changed"),
                "{refused}"
            );
        }
        assert_eq!(held.files.file_undo_stack.len(), 1);
        assert!(held.files.entries.contains_key(script));
        assert_eq!(std::fs::read(root.join(script)).unwrap(), saved);
        for rel in [
            "behaviors/wick.pscript",
            "behaviors/torch.pscript",
            "behaviors/new",
        ] {
            assert!(!root.join(rel).exists(), "{rel}");
            assert!(!held.files.entries.contains_key(rel));
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn unlisted_script_arriving_after_scan_preserves_its_source_through_save_all() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let rel = "behaviors/arrival.pscript";
        let path = project.path().join(rel);
        let source = "object Arrival\r\n  # authored after the Files scan\r\nend\r\n";
        assert!(!studio.files.entries.contains_key(rel));
        std::fs::write(&path, source).unwrap();
        studio.open_project_file(rel);
        assert_eq!(studio.scripts.active_script.as_deref(), Some(rel));
        let draft = studio.scripts.active_doc().unwrap();
        assert_eq!(draft.source, source);
        assert!(!draft.is_dirty());
        studio.execute_command_action(CommandAction::SaveAll);
        assert!(studio.last_error_banner.is_none());
        assert_eq!(std::fs::read(&path).unwrap(), source.as_bytes());

        let edits = "object Arrival\n  # held edits\nend\n";
        studio.update_active_script_source(edits.into());
        studio.open_project_file_beside_map(rel);
        assert_eq!(studio.scripts.active_doc().unwrap().source, edits);
        assert!(studio.undo_script());
        assert_eq!(studio.scripts.active_doc().unwrap().source, source);
        assert_eq!(std::fs::read(path).unwrap(), source.as_bytes());
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn unlisted_script_refuses_unreadable_files_and_only_creates_missing_templates() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let path = project.path().join(EDITABLE_LIBRARY_COPY);
        assert!(!studio.files.entries.contains_key(EDITABLE_LIBRARY_COPY));
        std::fs::write(&path, [0xff]).unwrap();
        let refusal =
            engine_sprite::project_checks::open_script(project.path(), EDITABLE_LIBRARY_COPY)
                .unwrap_err();
        let tab = studio.files.active_tab;
        studio.open_project_file(EDITABLE_LIBRARY_COPY);
        assert_eq!(
            studio.last_error_banner.take().as_ref(),
            Some(&refusal.message)
        );
        studio.make_editable_library_copy();
        assert_eq!(
            studio.last_error_banner.take().as_ref(),
            Some(&refusal.message)
        );
        assert_eq!(studio.files.active_tab, tab);
        assert!(
            !studio
                .scripts
                .drafts
                .documents
                .contains_key(EDITABLE_LIBRARY_COPY)
        );
        assert!(!studio.files.entries.contains_key(EDITABLE_LIBRARY_COPY));

        let missing = "behaviors/newcomer.pscript";
        let template = BehaviorTemplateKind::TalkingCharacter.template_source();
        studio.open_project_file(missing);
        assert_eq!(studio.scripts.active_script.as_deref(), Some(missing));
        assert_eq!(studio.scripts.active_doc().unwrap().source, template);
        assert!(!project.path().join(missing).exists());
        studio.execute_command_action(CommandAction::SaveAll);
        assert!(studio.last_error_banner.is_none());
        assert_eq!(
            std::fs::read_to_string(project.path().join(missing)).unwrap(),
            template
        );
        assert_eq!(std::fs::read(path).unwrap(), [0xff]);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn stale_project_script_templates_preserve_existing_and_unheld_drafts() {
        let (project, mut held) = project_upgraded_by_another_window();
        let guide = "behaviors/guide.pscript";
        let guide_on_disk = std::fs::read(project.path().join(guide)).unwrap();
        let text = "# held after another window upgraded";
        held.update_active_script_source(text.into());
        assert!(held.scripts.has_dirty_scripts());
        let entity = *held.doc.entities.keys().next().unwrap();
        let map = held.doc.clone();
        let tab = held.files.active_tab;
        let refused = |studio: &mut StudioState| {
            let reason = studio.last_error_banner.take().unwrap();
            assert!(reason.contains("upgrade.generation_changed"), "{reason}");
        };
        for reuse in [true, false] {
            held.attach_behavior_template(entity, BehaviorTemplateKind::TalkingCharacter, reuse)
                .unwrap_err();
            refused(&mut held);
        }
        held.open_script_for_entity(entity, guide);
        refused(&mut held);
        held.open_project_file_beside_map("behaviors/not_yet_created.pscript");
        refused(&mut held);
        held.open_project_file_beside_map(guide);
        refused(&mut held);
        held.make_editable_library_copy();
        refused(&mut held);
        held.open_digest_template_scene();
        refused(&mut held);
        assert!(!held.files.split_script_beside_map);
        assert_eq!(held.files.active_tab, tab);
        assert_eq!(held.doc, map);
        assert_eq!(held.scripts.drafts.documents[guide].source, text);
        assert_eq!(
            std::fs::read(project.path().join(guide)).unwrap(),
            guide_on_disk
        );
        for path in [EDITABLE_LIBRARY_COPY, "behaviors/not_yet_created.pscript"] {
            assert!(!held.scripts.drafts.documents.contains_key(path));
            assert!(!held.files.entries.contains_key(path));
        }
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn stale_project_discard_cannot_remove_another_windows_recovery() {
        let (project, mut held) = project_upgraded_by_another_window();
        let guide = "behaviors/guide.pscript";
        let mut current = StudioState::new_with_sample();
        current.open_project_directory(project.path()).unwrap();
        current.open_project_file(guide);
        let newer = "# the new generation's draft";
        current.update_active_script_source(newer.into());
        current.tick_autosave(60.0);
        let recovery = || engine_scene::document::read_script_recovery(project.path(), guide, None);
        assert_eq!(recovery().as_deref(), Some(newer));

        let old = "# held in the first window";
        held.update_active_script_source(old.into());
        let tab = held.files.active_tab;
        held.request_close_tab(tab);
        held.force_discard_and_close_tab(tab);
        let reason = held.last_error_banner.as_deref().unwrap();
        assert!(reason.contains("upgrade.generation_changed"), "{reason}");
        assert_eq!(held.files.pending_close_dirty_tab, Some(tab));
        assert_eq!(held.scripts.drafts.documents[guide].source, old);
        assert_eq!(recovery().as_deref(), Some(newer));
        assert!(!held.request_close_window());
        held.confirm_discard_and_continue().unwrap();
        assert!(held.should_exit_app);
        assert_eq!(recovery().as_deref(), Some(newer));
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn stale_project_can_reopen_after_undo_or_save_scene_as_outside_the_project() {
        for save_as in [false, true] {
            let (project, mut held) = project_upgraded_by_another_window();
            let scene = held.scene_path.clone();
            let guide = "behaviors/guide.pscript";
            let saved_map = std::fs::read(&scene).unwrap();
            let saved_guide = std::fs::read(project.path().join(guide)).unwrap();
            edit(&mut held);
            let map = held.doc.clone();
            let text = "# unsaved script";
            held.update_active_script_source(text.into());
            let reason = held
                .open_project_directory(project.path())
                .unwrap_err()
                .to_string();
            for help in [
                "upgrade.generation_changed",
                "Undo",
                "Save Scene As",
                "quit Studio",
            ] {
                assert!(reason.contains(help), "{reason}");
            }
            assert_eq!(held.doc, map);
            assert_eq!(held.scripts.drafts.documents[guide].source, text);
            let outside = tempfile::tempdir().unwrap();
            if save_as {
                // The held script cannot be focused to undo it. The active map's
                // Save Scene As must still copy that tab's pending script edits.
                let script_tab = held.files.active_tab;
                let map_tab = held
                    .files
                    .open_tabs
                    .iter()
                    .position(|tab| matches!(tab, OpenTabKind::MapScene { .. }))
                    .unwrap();
                held.activate_open_tab(map_tab);
                held.last_error_banner = None;
                held.activate_open_tab(script_tab);
                assert_eq!(held.files.active_tab, map_tab);
                let reason = held.last_error_banner.as_deref().unwrap();
                for help in [
                    "upgrade.generation_changed",
                    "Undo only applies to the active document",
                    "Save Scene As",
                    "all edited scripts",
                ] {
                    assert!(reason.contains(help), "{reason}");
                }
                let copy = outside.path().join("map.scene.json");
                held.save_scene_to(&copy).unwrap();
                assert_eq!(SceneDocument::load_from_path(&copy).unwrap(), map);
                assert_eq!(
                    std::fs::read_to_string(outside.path().join(guide)).unwrap(),
                    text
                );
            } else {
                assert!(held.undo_script());
                assert!(held.undo().unwrap().is_some());
            }
            assert!(!held.has_any_unsaved_changes());
            held.open_project_directory(project.path()).unwrap();
            assert_eq!(held.scene_path, scene);
            assert_eq!(std::fs::read(scene).unwrap(), saved_map);
            assert_eq!(
                std::fs::read(project.path().join(guide)).unwrap(),
                saved_guide
            );
            assert!(held.project_upgrade_offer().is_none());
            assert!(held.project_generation_guard().unwrap().is_some());
        }
    }

    /// Autosave runs on the wall clock: ticks a minute apart write the recovery copy however
    /// few frames came between, and `next_autosave_at` names that minute for the window to
    /// wake at. Play rests the clock instead of counting its time.
    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn autosave_falls_due_on_the_wall_clock_however_few_frames_are_drawn() {
        use std::time::Duration;
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let copy = engine_scene::document::autosave_path_for(&studio.scene_path);
        let minute = Duration::from_secs(60);
        let close = |at: web_time::Instant, want: web_time::Instant| {
            at >= want && at <= want + Duration::from_millis(5)
        };
        let t0 = web_time::Instant::now();
        assert_eq!(studio.next_autosave_at(), None, "the clock has not started");
        studio.tick_autosave_at(t0);
        assert_eq!(studio.next_autosave_at(), None, "nothing unsaved");
        edit(&mut studio);
        // The frame after the edit finds it and starts its minute.
        let t1 = t0 + Duration::from_secs(1);
        studio.tick_autosave_at(t1);
        assert!(close(studio.next_autosave_at().unwrap(), t1 + minute));
        studio.tick_autosave_at(t1 + Duration::from_secs(30));
        assert!(!copy.exists());
        let due = studio.next_autosave_at().unwrap();
        assert!(close(due, t1 + minute));
        studio.tick_autosave_at(due);
        assert_eq!(
            engine_scene::document::recover_map(&studio.scene_path).unwrap(),
            studio.doc
        );
        assert!(close(studio.next_autosave_at().unwrap(), due + minute));

        std::fs::remove_file(&copy).unwrap();
        studio.start_play().unwrap();
        assert_eq!(studio.next_autosave_at(), None, "Play pauses autosave");
        studio.stop_play();
        let stopped = web_time::Instant::now();
        studio.tick_autosave_at(stopped + Duration::from_secs(1));
        assert!(!copy.exists(), "Play's time is not counted");
        let due = studio.next_autosave_at().unwrap();
        assert!(due >= stopped + Duration::from_secs(59));
        assert!(due <= stopped + minute + Duration::from_millis(5));

        // Clean time before an edit is not unsaved time: an edit after ten clean minutes is
        // copied a minute after the tick that first finds it, not at once.
        studio.save_scene().unwrap();
        let clean = due + minute;
        studio.tick_autosave_at(clean);
        assert_eq!(studio.next_autosave_at(), None);
        edit(&mut studio);
        let found = clean + Duration::from_secs(600);
        assert!(close(studio.next_autosave_at().unwrap(), clean + minute));
        studio.tick_autosave_at(found);
        assert!(!copy.exists(), "the ten clean minutes are not counted");
        assert!(close(studio.next_autosave_at().unwrap(), found + minute));
        studio.tick_autosave_at(found + minute);
        assert!(copy.exists());
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn busy_project_autosave_names_the_fresh_lock_and_retries() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        edit(&mut studio);
        let copy = engine_scene::document::autosave_path_for(&studio.scene_path);
        let marker = project.path().join(".patina-upgrade/lock");
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        // A writer can be between creating the marker and writing its timestamp.
        std::fs::write(&marker, b"").unwrap();
        studio.tick_autosave(60.0);
        let reason = studio.last_error_banner.as_deref().unwrap();
        for help in ["Autosave skipped", "upgrade.busy", "Wait for the writer"] {
            assert!(reason.contains(help), "{reason}");
        }
        assert_eq!(reason.matches(".patina-upgrade/lock").count(), 1);
        assert_eq!(studio.console.last().unwrap().text, reason);
        assert!(studio.undo.is_dirty());
        assert!(!copy.exists());

        std::fs::remove_file(marker).unwrap();
        studio.tick_autosave(60.0);
        assert_eq!(
            engine_scene::document::recover_map(&studio.scene_path).unwrap(),
            studio.doc
        );
        assert!(studio.undo.is_dirty());
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn disconnected_project_autosave_preserves_dirty_maps_and_scripts_until_reconnected() {
        use engine_scene::document::{read_script_recovery, recover_map};
        use std::fs;

        let parent = tempfile::tempdir().unwrap();
        let root = parent.path().join("game");
        let offline = parent.path().join("disconnected");
        let mut studio = StudioState::new_with_sample();
        studio.bootstrap_and_open_sample_project(&root).unwrap();
        let first = studio.current_map_path();
        let other = "scenes/other.scene.json";
        let script = "behaviors/guide.pscript";
        fs::copy(root.join(&first), root.join(other)).unwrap();
        studio.files.register_map_entry(other);
        edit(&mut studio);
        let held = studio.doc.clone();
        studio.open_project_file(other);
        assert_eq!(studio.current_map_path(), other);
        edit(&mut studio);
        let active = studio.doc.clone();
        studio.open_project_file(script);
        let source = "# unsaved while disconnected";
        studio.update_active_script_source(source.into());
        assert!(studio.scripts.has_dirty_scripts());
        assert_eq!(studio.dirty_map_paths(), [first.clone(), other.to_owned()]);

        fs::rename(&root, &offline).unwrap();
        studio.last_error_banner = None;
        studio.tick_autosave(59.0);
        assert!(studio.last_error_banner.is_none());
        studio.tick_autosave(1.0);
        assert!(
            !root.exists(),
            "autosave must not recreate the missing folder"
        );
        let failure = studio.last_error_banner.as_deref().unwrap();
        assert!(
            failure.contains("upgrade.project_missing") && failure.contains("Reconnect"),
            "{failure}"
        );
        assert_eq!(studio.doc, active);
        assert_eq!(studio.parked_maps[&first].doc, held);
        assert_eq!(studio.scripts.drafts.documents[script].source, source);
        assert_eq!(studio.dirty_map_paths(), [first.clone(), other.to_owned()]);

        fs::rename(&offline, &root).unwrap();
        studio.tick_autosave(60.0);
        assert_eq!(recover_map(&root.join(first)).unwrap(), held);
        assert_eq!(recover_map(&root.join(other)).unwrap(), active);
        assert_eq!(
            read_script_recovery(&root, script, None).as_deref(),
            Some(source)
        );
        assert!(studio.has_any_unsaved_changes());
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn discard_parked_map_keeps_both_views_until_the_tab_is_closed() {
        let project = tempfile::tempdir().unwrap();
        let mut studio = StudioState::new_with_sample();
        studio
            .bootstrap_and_open_sample_project(project.path())
            .unwrap();
        let first = studio.current_map_path();
        let saved = studio.doc.clone();
        let other = "scenes/other.scene.json";
        SceneDocument::new_template("Other", 32)
            .save_to_path(&project.path().join(other))
            .unwrap();
        studio.files.register_map_entry(other);
        studio
            .set_projection(GridProjection::Isometric2to1)
            .unwrap();
        studio.pan_camera(Vec2::new(32., -16.));
        let view = studio.view_status().unwrap();
        let center = studio.camera_center();
        edit(&mut studio);
        assert!(studio.undo.is_dirty());
        studio.open_project_file(other);
        assert_eq!(studio.current_map_path(), other);
        studio.set_camera_center(Vec2::new(-120., 80.)).unwrap();
        let foreground = studio.view_status().unwrap();

        // This is the Discard step of force_discard_and_close_tab, before
        // closing the tab intentionally drops its in-memory view.
        studio
            .with_map_document(&first, StudioState::discard_map_document)
            .unwrap();
        assert_eq!(studio.current_map_path(), other);
        assert_eq!(studio.view_status().unwrap(), foreground);
        studio.activate_map_document(&first).unwrap();
        assert!(!studio.active_map_tab_focused());
        studio.open_project_file(&first);
        assert_eq!(studio.doc, saved);
        assert!(!studio.undo.is_dirty());
        assert_eq!(studio.view_status().unwrap(), view);
        assert_eq!(studio.camera_center(), center);
        assert!(!studio.pending_fit_to_map);
    }

    /// Every way Studio starts a map's history afresh records Studio's entries as `studio`,
    /// and continues above every revision before it: an agent's `expected_revision` from the
    /// map it replaced can never match the new one.
    #[test]
    fn every_fresh_map_history_is_studios_and_continues_above_the_last() {
        let mut studio = StudioState::new_with_sample();
        type Open = fn(&mut StudioState);
        let opens: [(&str, Open); 10] = [
            ("sample", StudioState::open_sample_scene),
            ("trial", StudioState::open_trial_template_scene),
            ("approach", StudioState::open_approach_template_scene),
            ("supply", StudioState::open_supply_template_scene),
            ("roster", StudioState::open_roster_template_scene),
            ("digest", StudioState::open_digest_template_scene),
            ("errand", StudioState::open_errand_notice_board_scene),
            ("practice", StudioState::open_practice_trial_scene),
            ("blank", |s| s.new_blank_scene("Blank", 16)),
            ("sample again", StudioState::open_sample_scene),
        ];
        edit(&mut studio);
        let mut highest = studio.undo.revision();
        assert_eq!(
            studio.undo.summaries()[0].actor.as_deref(),
            Some(engine_scene::actor::STUDIO)
        );
        for (what, open) in opens {
            open(&mut studio);
            assert!(
                studio.undo.revision() > highest,
                "{what}: the fresh history starts above {highest}, at {}",
                studio.undo.revision()
            );
            edit(&mut studio);
            let entries = studio.undo.summaries();
            assert_eq!(
                entries.last().unwrap().actor.as_deref(),
                Some(engine_scene::actor::STUDIO),
                "{what}"
            );
            highest = studio.undo.revision();
        }
    }
}

#[cfg(test)]
mod play_snapshot_tests {
    use super::*;

    #[cfg(not(target_family = "wasm"))]
    #[test]
    fn journey_patrols_validate_the_whole_set_before_restoring_phase() {
        let mut studio = StudioState::new_with_sample();
        studio.start_play().unwrap();
        let pie = studio.pie.as_mut().unwrap();
        let original = pie.patrol_checkpoint();
        assert!(!original.is_empty());
        let mut updated = original.clone();
        for bits in updated.values_mut() {
            bits[2] = (-1.0_f32).to_bits();
        }
        for field in 0..3 {
            let mut invalid = updated.clone();
            let (_, bits) = invalid.iter_mut().next_back().unwrap();
            bits[field] ^= 1;
            assert!(pie.restore_journey_patrols(&invalid).is_err());
            assert_eq!(pie.patrol_checkpoint(), original);
        }
        assert!(pie.restore_journey_patrols(&BTreeMap::new()).is_err());
        pie.restore_journey_patrols(&updated).unwrap();
        assert_eq!(pie.patrol_checkpoint(), updated);
    }

    #[test]
    fn play_observation_clock_counts_steps_separately_from_interactions() {
        let mut studio = StudioState::new_with_sample();
        let revision = studio.undo.revision();
        studio.start_play().unwrap();
        let pie = studio.pie.as_ref().unwrap();
        assert_eq!((pie.play_revision, pie.world_tick), (revision, 0));
        let target = *pie.session.map.scene_to_ecs.keys().min().unwrap();
        studio.step_play(0.1, Vec2::ZERO);
        studio.interact_with_entity_in_play(target);
        let pie = studio.pie.as_ref().unwrap();
        assert_eq!((pie.world_tick, pie.script_tick), (2, 4));
        studio.stop_play();
        studio.start_play().unwrap();
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, 0);
    }

    /// The player's position after each Play step of a walk right, down, left and up, with
    /// `during` run on the map after the first step.
    fn walk(during: impl FnOnce(&mut StudioState)) -> Vec<Vec2> {
        let mut studio = StudioState::new_with_sample();
        studio.start_play().unwrap();
        let moves = [Vec2::X, Vec2::Y, Vec2::NEG_X, Vec2::NEG_Y];
        let mut during = Some(during);
        let mut path = Vec::new();
        for i in 0..240_usize {
            studio.step_play(0.05, moves[(i / 60) % moves.len()]);
            if let Some(f) = during.take() {
                f(&mut studio);
            }
            let pie = studio.pie.as_ref().unwrap();
            let at = pie
                .session
                .world()
                .get::<&Transform>(pie.player_entity)
                .unwrap()
                .position
                .truncate();
            path.push(at);
        }
        path
    }

    /// 3D Play runs at 60 Hz on a valid 3D map without mutating the authoring document or 3D
    /// editor orbit camera, and refuses cleanly without mutating state when no active visible
    /// `engine.camera3d` exists.
    #[test]
    fn play_starts_steps_and_restores_a_3d_map_and_refuses_without_camera() {
        let mut studio = StudioState::new_with_sample();
        studio.doc = engine_scene::starter::maps::blank_3d("Yard", &studio.registry).unwrap();
        studio.view.camera.projection = GridProjection::Isometric2to1;
        let saved_doc = studio.doc.clone();
        let saved_rig = *studio.rig_3d();
        let saved_rev = studio.undo.revision();

        studio.preview_start_play().unwrap();
        assert!(studio.pie.is_none());
        studio.start_play().unwrap();
        assert!(studio.pie.is_some());
        let d0 = studio.play_state_digest_3d().unwrap();
        assert_eq!(d0.len(), 64);
        studio.advance_play(0.05, Vec2::ZERO, false);
        assert_eq!(studio.pie.as_ref().unwrap().world_tick, 3);
        let d3 = studio.play_state_digest_3d().unwrap();
        assert_ne!(d0, d3);
        studio.stop_play();
        assert!(studio.pie.is_none());
        assert_eq!(studio.doc, saved_doc);
        assert_eq!(*studio.rig_3d(), saved_rig);
        assert_eq!(studio.undo.revision(), saved_rev);
        assert_eq!(studio.view.camera.projection, GridProjection::Isometric2to1);

        // Camera-less 3D map refuses both preview_start_play and start_play cleanly:
        studio.doc = SceneDocument::new_3d("NoCamera");
        assert!(studio.preview_start_play().is_err());
        assert!(studio.start_play().is_err());
        assert!(studio.pie.is_none());
    }

    /// An agent's edits during Play change the map, not the game being played (ADR-0014 (i)):
    /// walls painted all around the player, a tile far out that widens the map's bounds, and a
    /// new tile size leave every step of the walk where it was on the map Play started on.
    #[test]
    fn play_keeps_the_map_it_started_on() {
        let unchanged = walk(|_| {});
        let edited = walk(|studio| {
            let pie = studio.pie.as_ref().unwrap();
            let at = pie
                .session
                .world()
                .get::<&Transform>(pie.player_entity)
                .unwrap()
                .position
                .truncate();
            let ts = studio.doc.tile_size.max(1) as f32;
            let tile = IVec2::new((at.x / ts).floor() as i32, (at.y / ts).floor() as i32);
            studio.undo.set_actor("stdio:agent-a");
            for dx in -20..=20 {
                for dy in -20..=20 {
                    if (dx, dy) != (0, 0) {
                        let cell = tile + IVec2::new(dx, dy);
                        let paint =
                            engine_scene::PaintTileCommand::single("Collision", cell, 1, Some(41));
                        studio
                            .undo
                            .execute(&mut studio.doc, &studio.registry, &studio.prefabs, paint)
                            .unwrap();
                    }
                }
            }
            let far =
                engine_scene::PaintTileCommand::single("Ground", IVec2::new(500, 500), 3, None);
            studio
                .undo
                .execute(&mut studio.doc, &studio.registry, &studio.prefabs, far)
                .unwrap();
            // As a recovered map can.
            studio.doc.tile_size *= 2;
            studio.undo.set_actor(engine_scene::actor::STUDIO);
        });
        assert_eq!(edited.len(), unchanged.len());
        for (step, (e, u)) in edited.iter().zip(&unchanged).enumerate() {
            assert_eq!(e, u, "step {step}");
        }
        assert_ne!(unchanged.first(), unchanged.last(), "the walk moves");
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
fn menu_answer_pair_in_studio_play() {
    use engine_ui::accessibility::{Input, pause::MenuChange};
    let mut studio = StudioState::new_with_sample();
    studio.doc.properties.insert(
        "accessible_menu".into(),
        serde_json::from_str(include_str!("../../../testdata/accessibility/menu.json")).unwrap(),
    );
    studio.start_play().unwrap();
    let runtime = &mut studio.pie.as_mut().unwrap().script_runtime;
    let source = include_str!("../../../testdata/accessibility/menu_answers.pscript");
    let compiled = engine_script::compile_pscript(
        "reader.pscript",
        source,
        &engine_script::scene_play::script_registry(),
    );
    let reader = SceneEntityId(98765);
    runtime.register_behavior(compiled.artifact.expect("compiled reader"));
    runtime
        .spawn_instance(reader.0, "reader.pscript", Default::default())
        .unwrap();
    let read = |studio: &mut StudioState| studio.interact_with_entity_in_play(reader).unwrap().1;
    assert_eq!(read(&mut studio), "absent");
    for (input, expected, via_page) in [
        (None, "Ari", true),
        (Some(" Zoë "), " Zoë ", false),
        (Some(""), "cleared", true),
    ] {
        assert_eq!(studio.game_menu_key(), Some(MenuChange::Opened));
        if let Some(text) = input {
            studio
                .game_menu_act("name", Input::SetValue { value: text.into() })
                .unwrap();
        }
        if via_page {
            assert_eq!(
                studio.game_menu_act("speak", Input::Activate).unwrap(),
                Some(MenuChange::Page)
            );
            assert_eq!(studio.game_menu_back(), Some(MenuChange::Page));
            assert_eq!(studio.game_menu_back(), Some(MenuChange::Closed));
        } else {
            assert_eq!(studio.game_menu_key(), Some(MenuChange::Closed));
        }
        assert!(!studio.game_menu_open());
        assert_eq!(read(&mut studio), expected);
    }
}

#[cfg(all(test, not(target_family = "wasm")))]
#[test]
fn lexical_clean_non_symlink_parents_absorbs_root_parents_and_preserves_non_dirs() {
    let holder_dir = tempfile::tempdir().unwrap();
    // The temporary folder can sit under a symlink (macOS `/var` -> `private/var`), which the
    // cleaner rightly keeps `..` after, so climb from its real path. Windows keeps the path as
    // given: `canonicalize` there returns a verbatim `\\?\` path, where `/` is no separator.
    #[cfg(unix)]
    let holder = holder_dir.path().canonicalize().unwrap();
    #[cfg(not(unix))]
    let holder = holder_dir.path().to_path_buf();
    let real_sub = holder.join("sub");
    std::fs::create_dir_all(&real_sub).unwrap();
    let reg_file = holder.join("map.scene.json");
    std::fs::write(&reg_file, b"{}").unwrap();

    // Popping a real existing directory cleans lexically; non-dirs (regular files and missing
    // folders) keep `..` so OS ENOTDIR / ENOENT and `folder_once_created` behave identically.
    assert_eq!(
        lexical_clean_non_symlink_parents(&real_sub.join("../scenes/copy.scene.json")),
        holder.join("scenes/copy.scene.json")
    );
    assert_eq!(
        lexical_clean_non_symlink_parents(&reg_file.join("../other.scene.json")),
        reg_file.join("../other.scene.json")
    );
    let missing_sub = holder.join("missing_dir");
    assert_eq!(
        lexical_clean_non_symlink_parents(&missing_sub.join("../other.scene.json")),
        missing_sub.join("../other.scene.json")
    );
    assert_eq!(
        lexical_clean_non_symlink_parents(Path::new(".")),
        PathBuf::from(".")
    );
    assert_eq!(
        lexical_clean_non_symlink_parents(Path::new("../../foo")),
        PathBuf::from("../../foo")
    );

    #[cfg(unix)]
    {
        assert_eq!(
            lexical_clean_non_symlink_parents(Path::new("/..")),
            PathBuf::from("/")
        );
        assert_eq!(
            lexical_clean_non_symlink_parents(Path::new("/../../../tmp/copy.scene.json")),
            PathBuf::from("/tmp/copy.scene.json")
        );
        // Two more `..` than the real folder is deep, so the last two are dropped at the root.
        let climb = "../".repeat(real_sub.components().count() + 2);
        assert_eq!(
            lexical_clean_non_symlink_parents(
                &real_sub.join(format!("{climb}tmp/copy.scene.json"))
            ),
            PathBuf::from("/tmp/copy.scene.json")
        );
        let link = holder.join("alias");
        std::os::unix::fs::symlink(&real_sub, &link).unwrap();
        assert_eq!(
            lexical_clean_non_symlink_parents(&link.join("../other.scene.json")),
            link.join("../other.scene.json")
        );
    }

    #[cfg(windows)]
    {
        assert_eq!(
            lexical_clean_non_symlink_parents(Path::new(r"C:\..")),
            PathBuf::from(r"C:\")
        );
        assert_eq!(
            lexical_clean_non_symlink_parents(Path::new(r"C:\..\..\..\foo")),
            PathBuf::from(r"C:\foo")
        );
        assert_eq!(
            lexical_clean_non_symlink_parents(Path::new(r"\\server\share\..")),
            PathBuf::from(r"\\server\share\")
        );
        assert_eq!(
            lexical_clean_non_symlink_parents(Path::new("C:..")),
            PathBuf::from("C:..")
        );
    }
}
