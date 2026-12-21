//! Transient projection and diagnostics of one map. Hosts keep one [`Viewport`] with the held
//! map (including while parked) and lend it to every client. The caller owns
//! the logical camera center. A pan survives undo and a rounded screen
//! coordinate never feeds back on a projection switch.
//! Neither the viewport nor its history is part of a saved scene.

// Derived structs and internally tagged enums also accept positional arrays.
// Keep the field declaration and Serde validation shared, but enter through a
// map visitor so even a history command must name its operation.
macro_rules! named_object {
    ($(#[$attr:meta])* pub $kind:ident $name:ident $body:tt) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
        $(#[$attr])*
        pub $kind $name $body

        impl<'de> serde::Deserialize<'de> for $name {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                type Target = $name;
                #[derive(serde::Deserialize)]
                #[serde(remote = "Target")]
                $(#[$attr])*
                $kind Fields $body

                struct Object;
                impl<'de> serde::de::Visitor<'de> for Object {
                    type Value = $name;

                    fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                        f.write_str(concat!("a named ", stringify!($name), " object"))
                    }

                    fn visit_map<M: serde::de::MapAccess<'de>>(self, map: M) -> Result<Self::Value, M::Error> {
                        Fields::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    }
                }
                d.deserialize_map(Object)
            }
        }
    };
}

pub mod geometry3d;
pub mod gizmo3d;
pub mod layers;
pub mod studio;
pub use layers::{LayerSet, MAX_VIEW_LAYERS};
use studio::{StudioControls, StudioPatch};

use crate::{
    Change, ChangeKind, ComponentRegistry, EditorCommand, PrefabRegistry, SceneSdkError, UndoStack,
    tier::Tier,
};
use glam::Vec2;
use serde::{Deserialize, Serialize};
use std::any::Any;

/// Live view changes kept for undo; older ones become permanent.
const HISTORY_LIMIT: usize = 4096;
/// Maximum operations in a viewport edit, also published by the registry.
pub const MAX_OPS: u32 = 16;
const MAX_ACTOR_BYTES: usize = 256;

pub use engine_core::{GridProjection, projection::ViewError};

/// How much diagnostic information is visible for the active map.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", try_from = "String")]
pub enum DiagnosticsMode {
    #[default]
    Off,
    Summary,
    Panel,
}

// Accept only the published strings. Derived unit variants also admit {"off":null}.
impl TryFrom<String> for DiagnosticsMode {
    type Error = &'static str;

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "off" => Ok(Self::Off),
            "summary" => Ok(Self::Summary),
            "panel" => Ok(Self::Panel),
            _ => Err("expected off, summary or panel"),
        }
    }
}

named_object! {
    /// Explicit targets make retries unambiguous. Empty struct variants
    /// reject stray fields on history commands too.
    #[serde(tag = "op", deny_unknown_fields)]
    pub enum ViewportOp {
        #[serde(rename = "viewport.set_projection")]
        SetProjection { projection: GridProjection },
        #[serde(rename = "viewport.set_diagnostics")]
        SetDiagnostics { mode: DiagnosticsMode },
        #[serde(rename = "viewport.studio")]
        Studio { controls: StudioPatch },
        #[serde(rename = "viewport.undo")]
        Undo {},
        #[serde(rename = "viewport.redo")]
        Redo {},
    }
}

impl ViewportOp {
    #[must_use]
    pub const fn tier(self) -> Tier {
        match self {
            Self::Studio { controls } if controls.needs_execution() => Tier::Execute,
            _ => Tier::Write,
        }
    }
}

/// The host supplies the current center and session context.
/// Only the typed operations are command data.
#[derive(Clone, Copy)]
pub struct ViewRequest<'a> {
    pub ops: &'a [ViewportOp],
    pub logical_center: Vec2,
    pub expected_revision: u64,
    pub actor: &'a str,
    pub dry_run: bool,
}

/// A preview describes the proposed view at the unchanged revision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewStatus {
    pub projection: GridProjection,
    pub diagnostics_mode: DiagnosticsMode,
    /// Actual settings on a read and target settings in a Studio preview.
    /// Absent when the map is parked or standalone.
    pub studio_controls: Option<StudioControls>,
    /// Projected view-world pixels.
    pub center_world: Vec2,
    pub revision: u64,
    pub can_undo: bool,
    pub can_redo: bool,
}

fn history_error(error: SceneSdkError) -> ViewError {
    ViewError {
        code: "view_history_error",
        path: "revision",
        expected: "available view history".into(),
        got: error.to_string(),
        hint: "Read the current view before retrying.",
    }
}

#[derive(Clone, Copy, Default)]
struct Settings {
    projection: GridProjection,
    diagnostics_mode: DiagnosticsMode,
    projection_pinned: bool,
    studio: StudioControls,
}

/// Only swap fields changed by this batch. An authored projection can change
/// while a diagnostics edit is on either side of the undo stack.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ViewEdit {
    projection: Option<GridProjection>,
    diagnostics_mode: Option<DiagnosticsMode>,
    studio: StudioPatch,
}

impl ViewEdit {
    fn swap(&mut self, view: &mut Settings) {
        self.studio.swap(&mut view.studio);
        // A map switch stops Play outside viewport history. A stored pause
        // can still restore its drawer and focus on return, but can never
        // pause a missing session or start Play implicitly.
        if !view.studio.playing {
            view.studio.comment_paused = false;
        }
        if let Some(projection) = &mut self.projection {
            std::mem::swap(&mut view.projection, projection);
            // Once a projection was chosen, undo and redo keep their own view.
            view.projection_pinned = true;
        }
        if let Some(mode) = &mut self.diagnostics_mode {
            std::mem::swap(&mut view.diagnostics_mode, mode);
        }
    }
}

impl EditorCommand<Settings> for ViewEdit {
    fn label(&self) -> &str {
        if self.studio.playing.is_some() {
            return "Change Studio Play state";
        }
        if self.studio.comment_paused.is_some() {
            return "Change Studio comment pause";
        }
        if self.studio.active_tab.is_some() {
            return "Focus Studio map tab";
        }
        if self.studio.layers_only() {
            return "Change Studio layers";
        }
        if !self.studio.is_empty() {
            return "Change Studio workspace";
        }
        match (self.projection, self.diagnostics_mode) {
            (Some(_), None) => "Set viewport projection",
            (None, Some(_)) => "Set viewport diagnostics",
            _ => "Set viewport projection and diagnostics",
        }
    }

    fn apply(
        &mut self,
        view: &mut Settings,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        self.swap(view);
        Ok(())
    }

    fn undo(
        &mut self,
        view: &mut Settings,
        _: &ComponentRegistry,
        _: &PrefabRegistry,
    ) -> Result<(), SceneSdkError> {
        self.swap(view);
        Ok(())
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// One map's transient history. A new view starts on its authored projection.
pub struct Viewport {
    settings: Settings,
    history: UndoStack<Settings>,
    last_tier: Tier,
}

impl Default for Viewport {
    fn default() -> Self {
        Self::new(GridProjection::default())
    }
}

impl Viewport {
    #[must_use]
    pub fn new(projection: GridProjection) -> Self {
        Self {
            settings: Settings {
                projection,
                ..Settings::default()
            },
            history: UndoStack::local(),
            last_tier: Tier::Read,
        }
    }

    /// Only a committed change of projection breaks the link with the map.
    #[must_use]
    pub fn follows_game_projection(&self) -> bool {
        !self.settings.projection_pinned
    }

    /// Follow authored scene changes, including undo, independently of diagnostics.
    pub fn follow_game_projection(&mut self, projection: GridProjection) {
        if self.follows_game_projection() {
            self.settings.projection = projection;
        }
    }

    #[must_use]
    pub fn revision(&self) -> u64 {
        self.history.revision()
    }

    /// Bounded log of committed edits and history operations with their actors.
    /// Entry numbers are local to this view, independent of document entry IDs.
    pub fn audit(&self) -> impl ExactSizeIterator<Item = &Change> {
        self.history.log()
    }

    /// The label of the change Undo would revert next, for menus and history reads.
    pub fn undo_label(&self) -> Option<&str> {
        self.history.entries().next_back().map(|entry| entry.label)
    }

    /// The ID of the entry Undo (`true`) or Redo (`false`) would move next.
    #[must_use]
    pub fn next_entry_id(&self, undo: bool) -> Option<u64> {
        if undo {
            self.history.next_undo_id()
        } else {
            self.history.next_redo_id()
        }
    }

    /// Whether `ops` is an `active_tab: true` edit or a Redo of one, so a host holding this map
    /// in another tab can preflight and focus its tab.
    #[must_use]
    pub fn activates_tab(&mut self, ops: &[ViewportOp]) -> bool {
        match ops {
            [ViewportOp::Studio { controls }] => {
                controls.tab_only() && controls.active_tab == Some(true)
            }
            [ViewportOp::Redo {}] => self
                .history
                .next_command_copy::<ViewEdit>(false)
                .is_some_and(|edit| edit.studio.tab_only() && edit.studio.active_tab == Some(true)),
            _ => false,
        }
    }

    /// Whether `ops` is an Undo of an `active_tab: true` edit.
    #[must_use]
    pub fn deactivates_tab(&mut self, ops: &[ViewportOp]) -> bool {
        matches!(ops, [ViewportOp::Undo {}])
            && self
                .history
                .next_command_copy::<ViewEdit>(true)
                .is_some_and(|edit| edit.studio.tab_only() && edit.studio.active_tab == Some(false))
    }

    /// Starts an empty history over the current settings, for when the map's layer list
    /// changed under stored layer inverses. Projection, its pin and diagnostics are kept. The
    /// revision moves past every one the old history issued, so a read of the old history can
    /// never commit against the new one and no entry ID is reused. The audit restarts empty.
    pub fn restart_history(&mut self) {
        self.history = UndoStack::local_after(self.revision());
    }

    /// Tier of the last committed action, including history navigation.
    pub fn last_tier(&self) -> Tier {
        self.last_tier
    }

    pub fn status(&self, logical_center: Vec2) -> Result<ViewStatus, ViewError> {
        Ok(ViewStatus {
            projection: self.settings.projection,
            diagnostics_mode: self.settings.diagnostics_mode,
            studio_controls: None,
            center_world: self.settings.projection.project(logical_center)?,
            revision: self.revision(),
            can_undo: self.history.undo_len() > 0,
            can_redo: self.history.redo_len() > 0,
        })
    }

    /// A batch of explicit sets is a single atomic edit. Undo and redo must
    /// each stand alone. Neither a preview nor a no-op consumes a revision.
    pub fn execute(
        &mut self,
        request: ViewRequest<'_>,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
    ) -> Result<ViewStatus, ViewError> {
        self.run(request, registry, prefabs, None, false)
    }

    /// Execute against an active Studio desktop. The owner supplies its state
    /// on every call, even on undo, so changes in other fields survive.
    pub fn execute_hosted(
        &mut self,
        request: ViewRequest<'_>,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        current: StudioControls,
        allow_execution: bool,
    ) -> Result<ViewStatus, ViewError> {
        self.run(request, registry, prefabs, Some(current), allow_execution)
    }

    fn run(
        &mut self,
        request: ViewRequest<'_>,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        current: Option<StudioControls>,
        allow_execution: bool,
    ) -> Result<ViewStatus, ViewError> {
        let ViewRequest {
            ops,
            logical_center,
            expected_revision,
            actor,
            dry_run,
        } = request;
        if expected_revision != self.revision() {
            return Err(ViewError {
                code: "view_revision_conflict",
                path: "expected_revision",
                expected: self.revision().to_string(),
                got: expected_revision.to_string(),
                hint: "Read the view and retry with its revision.",
            });
        }
        if actor.len() > MAX_ACTOR_BYTES
            || actor.trim().is_empty()
            || actor.chars().any(char::is_control)
        {
            return Err(ViewError {
                code: "invalid_view_actor",
                path: "actor",
                expected: "nonblank name of at most 256 bytes without controls".into(),
                got: if actor.len() > MAX_ACTOR_BYTES {
                    "too long"
                } else {
                    "blank or contains control characters"
                }
                .into(),
                hint: "Supply a bounded actor name.",
            });
        }
        let mut result = self.status(logical_center)?;
        result.studio_controls = current;
        let unavailable = || ViewError {
            code: "studio_unavailable",
            path: "ops",
            expected: "active shared Studio workspace".into(),
            got: "standalone or parked map".into(),
            hint: "Switch to the shared tab in Studio and read viewport again.",
        };
        let within_limit = u32::try_from(ops.len()).is_ok_and(|n| n <= MAX_OPS);
        let invalid_batch = |reason: &str| ViewError {
            code: "invalid_view_batch",
            path: "ops",
            expected: format!("1 to {MAX_OPS} sets or one undo or redo"),
            got: reason.into(),
            hint: "Send history, playing or comment_paused changes individually.",
        };
        let (kind, mut edit) = match ops {
            [] => return Err(invalid_batch("empty batch")),
            _ if !within_limit => return Err(invalid_batch("too many operations")),
            [op @ (ViewportOp::Undo {} | ViewportOp::Redo {})] => {
                let undo = matches!(op, ViewportOp::Undo {});
                let edit = self
                    .history
                    .next_command_copy::<ViewEdit>(undo)
                    .ok_or_else(|| ViewError {
                        code: "view_history_empty",
                        path: "ops[0].op",
                        expected: if undo {
                            "undo available"
                        } else {
                            "redo available"
                        }
                        .into(),
                        got: "empty history".into(),
                        hint: "Read can_undo and can_redo first.",
                    })?;
                result.can_undo = !undo || self.history.undo_len() > 1;
                result.can_redo = undo || self.history.redo_len() > 1;
                (
                    if undo {
                        ChangeKind::Undo
                    } else {
                        ChangeKind::Redo
                    },
                    edit,
                )
            }
            _ => {
                let mut edit = ViewEdit::default();
                for &op in ops {
                    match op {
                        ViewportOp::SetProjection { projection } => {
                            edit.projection =
                                (projection != self.settings.projection).then_some(projection);
                        }
                        ViewportOp::SetDiagnostics { mode } => {
                            edit.diagnostics_mode =
                                (mode != self.settings.diagnostics_mode).then_some(mode);
                        }
                        ViewportOp::Studio { controls } => {
                            if controls.is_empty() {
                                return Err(invalid_batch("empty Studio change"));
                            }
                            if controls.playing.is_some()
                                && (ops.len() != 1 || !controls.play_only())
                            {
                                return Err(invalid_batch("send a Play change by itself"));
                            }
                            if controls.comment_paused.is_some()
                                && (ops.len() != 1 || !controls.pause_only())
                            {
                                return Err(invalid_batch("send a comment pause change by itself"));
                            }
                            if controls.active_tab.is_some()
                                && (ops.len() != 1 || !controls.tab_only())
                            {
                                return Err(invalid_batch("send an active_tab change by itself"));
                            }
                            if controls.active_tab == Some(false) {
                                return Err(ViewError {
                                    code: "invalid_view_batch",
                                    path: "ops[0].controls.active_tab",
                                    expected: "true".into(),
                                    got: "false".into(),
                                    hint: "Set active_tab to true to focus this map's tab, or use viewport.undo to return.",
                                });
                            }
                            if current.is_none() {
                                return Err(unavailable());
                            }
                            edit.studio.overlay(controls);
                        }
                        ViewportOp::Undo {} | ViewportOp::Redo {} => {
                            return Err(invalid_batch("mixed history operations"));
                        }
                    }
                }
                (ChangeKind::Edit, edit)
            }
        };
        if !edit.studio.is_empty() && current.is_none() {
            return Err(unavailable());
        }
        // Check the *stored* inverse too. Undo and redo cannot be used to
        // start a simulation through a connection without execute permission.
        let tier = if edit.studio.needs_execution() {
            if !dry_run && !allow_execution {
                return Err(ViewError {
                    code: "permission_denied",
                    path: "ops",
                    expected: "writer with execute permission".into(),
                    got: "no execute grant".into(),
                    hint: "Preview the change or connect with --write --execute.",
                });
            }
            Tier::Execute
        } else {
            Tier::Write
        };
        if matches!(kind, ChangeKind::Edit)
            && edit.studio.comment_paused.is_some()
            && !current.is_some_and(|state| state.playing)
        {
            return Err(ViewError {
                code: "studio_not_playing",
                path: "ops[0].controls.comment_paused",
                expected: "an active Play session".into(),
                got: "Edit mode".into(),
                hint: "Start Play before pausing or resuming it.",
            });
        }
        if matches!(kind, ChangeKind::Edit) {
            if let Some(state) = current {
                // Pause reveals the dock in the same command. Store just the
                // changed fields so undo restores the exact drawer and focus.
                // Resume leaves them alone. Never re-expand a stored inverse.
                if edit.studio.comment_paused == Some(true) && !state.comment_paused {
                    edit.studio.drawer = Some(studio::Drawer::Comments);
                    edit.studio.focus = Some(false);
                }
                // Undo Stop starts a fresh session in its former pause mode.
                if edit.studio.playing == Some(false) && state.comment_paused {
                    edit.studio.comment_paused = Some(false);
                }
                edit.studio.remove_unchanged(&state);
            }
            if edit == ViewEdit::default() {
                return Ok(result);
            }
            result.can_undo = true;
            result.can_redo = false;
        }
        self.history.next_revision().map_err(history_error)?;
        let mut target = self.settings;
        target.studio = current.unwrap_or_default();
        let mut preview = edit;
        preview.swap(&mut target);
        result.studio_controls = current.map(|_| target.studio);
        result.projection = target.projection;
        result.diagnostics_mode = target.diagnostics_mode;
        result.center_world = target.projection.project(logical_center)?;
        if dry_run {
            return Ok(result);
        }
        self.settings.studio = current.unwrap_or_default();
        self.history.set_actor(actor);
        match kind {
            ChangeKind::Edit => self
                .history
                .execute(&mut self.settings, registry, prefabs, edit),
            ChangeKind::Undo => self
                .history
                .undo(&mut self.settings, registry, prefabs)
                .map(|_| ()),
            ChangeKind::Redo => self
                .history
                .redo(&mut self.settings, registry, prefabs)
                .map(|_| ()),
        }
        .map_err(history_error)?;
        // Zoom, tools, panels and Play all land here in a long session. Past the limit the
        // oldest change becomes permanent instead of refusing the next one (#4819).
        while self.history.undo_len() > HISTORY_LIMIT {
            self.history.forget_oldest();
        }
        self.last_tier = tier;
        let mut status = self.status(logical_center)?;
        status.studio_controls = current.map(|_| self.settings.studio);
        Ok(status)
    }
}
