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
pub mod renderer3d;
pub mod studio;
pub use layers::{LayerSet, MAX_VIEW_LAYERS};
use renderer3d::Renderer3dDelta;
pub use renderer3d::{
    RENDERER_3D_MAX_EXPOSURE, RENDERER_3D_MAX_SCALE_FACTOR, RENDERER_3D_MAX_SHADOW_DISTANCE_M,
    RENDERER_3D_MAX_SHADOW_RESOLUTION, RENDERER_3D_MIN_EXPOSURE, RENDERER_3D_MIN_SCALE_FACTOR,
    RENDERER_3D_MIN_SHADOW_DISTANCE_M, RENDERER_3D_MIN_SHADOW_RESOLUTION, RENDERER_3D_MSAA_SAMPLES,
    RENDERER_3D_SHADOW_CASCADES, Renderer3dPatch, Renderer3dQuality, Renderer3dResolution,
    Renderer3dRuntimeStatus, Renderer3dShading, Renderer3dState, Renderer3dTonemap,
};
use studio::{StudioControls, StudioPatch, present};

use crate::{
    Change, ChangeKind, ComponentRegistry, EditorCommand, PrefabRegistry, SceneSdkError, UndoStack,
    document::Space, tier::Tier,
};
use glam::{DQuat, DVec3, Vec2};
use serde::{Deserialize, Serialize};
use std::any::Any;

/// Live view changes kept for undo; older ones become permanent.
const HISTORY_LIMIT: usize = 4096;
/// Maximum operations in a viewport edit, also published by the registry.
pub const MAX_OPS: u32 = 16;
const MAX_ACTOR_BYTES: usize = 256;

/// Symmetric 3D editor camera focus coordinate bound in metres (`[-9_000, 9_000]`).
pub const CAMERA_3D_FOCUS_LIMIT_M: f64 = 9_000.0;
/// Symmetric 3D editor camera pitch bound in radians (`[-1.48, 1.48]`).
pub const CAMERA_3D_PITCH_LIMIT_RAD: f64 = 1.48;
/// Minimum 3D editor camera orbit distance in metres.
pub const CAMERA_3D_MIN_DISTANCE_M: f64 = 0.35;
/// Maximum 3D editor camera orbit distance in metres.
pub const CAMERA_3D_MAX_DISTANCE_M: f64 = 800.0;
/// Default vertical field of view in radians for Studio's 3D editor camera (`60°`).
pub const CAMERA_3D_DEFAULT_FOV_Y_RAD: f64 = std::f64::consts::FRAC_PI_3;

const fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

const fn clean_neg_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

/// Shared per-map transient 3D editor camera state (orbit focus, yaw, pitch, and distance).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Camera3dState {
    pub focus_m: [f64; 3],
    pub yaw_rad: f64,
    pub pitch_rad: f64,
    pub distance_m: f64,
}

impl Default for Camera3dState {
    fn default() -> Self {
        Self {
            focus_m: [0.0, 0.0, 0.0],
            yaw_rad: 0.65,
            pitch_rad: -0.52,
            distance_m: 12.0,
        }
    }
}

impl PartialEq for Camera3dState {
    fn eq(&self, other: &Self) -> bool {
        canonical_f64_bits(self.focus_m[0]) == canonical_f64_bits(other.focus_m[0])
            && canonical_f64_bits(self.focus_m[1]) == canonical_f64_bits(other.focus_m[1])
            && canonical_f64_bits(self.focus_m[2]) == canonical_f64_bits(other.focus_m[2])
            && canonical_f64_bits(self.yaw_rad) == canonical_f64_bits(other.yaw_rad)
            && canonical_f64_bits(self.pitch_rad) == canonical_f64_bits(other.pitch_rad)
            && canonical_f64_bits(self.distance_m) == canonical_f64_bits(other.distance_m)
    }
}

impl Eq for Camera3dState {}

impl Camera3dState {
    /// Computes the deterministic `EditorPose3d` using `libm` trig so native and Wasm produce
    /// identical camera poses.
    #[must_use]
    pub fn pose(&self) -> geometry3d::EditorPose3d {
        let hy = 0.5 * self.yaw_rad;
        let hp = 0.5 * self.pitch_rad;
        let q_yaw = DQuat::from_xyzw(0.0, libm::sin(hy), 0.0, libm::cos(hy));
        let q_pitch = DQuat::from_xyzw(libm::sin(hp), 0.0, 0.0, libm::cos(hp));
        let rot = (q_yaw * q_pitch).normalize();
        let forward = -(rot * DVec3::Z);
        let focus = DVec3::from_array(self.focus_m);
        let dist = self.distance_m.clamp(0.25, 1_000.0);
        let eye = focus - forward * dist;
        geometry3d::EditorPose3d {
            position_m: eye.to_array(),
            rotation_xyzw: rot.to_array(),
        }
    }

    /// Returns a copy of `self` framed around bounding sphere `(center_m, radius_m)` while
    /// preserving `yaw_rad` and `pitch_rad`.
    #[must_use]
    pub fn framed_sphere(mut self, center_m: [f64; 3], radius_m: f64) -> Self {
        if center_m.iter().all(|v| v.is_finite()) {
            self.focus_m = [
                clean_neg_zero(
                    center_m[0].clamp(-CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M),
                ),
                clean_neg_zero(
                    center_m[1].clamp(-CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M),
                ),
                clean_neg_zero(
                    center_m[2].clamp(-CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M),
                ),
            ];
        }
        let half_fov = (0.5 * CAMERA_3D_DEFAULT_FOV_Y_RAD).clamp(0.1, 1.3);
        let sin_half = libm::sin(half_fov).max(0.15);
        let r = if radius_m.is_finite() && radius_m > 0.05 {
            radius_m
        } else {
            2.5
        };
        self.distance_m =
            clean_neg_zero(((r * 1.45) / sin_half).clamp(1.2, CAMERA_3D_MAX_DISTANCE_M));
        self
    }
}

/// Partial update for [`ViewportOp::SetCamera3d`].
#[derive(Clone, Copy, Debug, Default, Serialize)]
pub struct Camera3dPatch {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub focus_m: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yaw_rad: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pitch_rad: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub distance_m: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame_selection: Option<bool>,
}

impl PartialEq for Camera3dPatch {
    fn eq(&self, other: &Self) -> bool {
        let opt_f64 = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(x), Some(y)) => canonical_f64_bits(x) == canonical_f64_bits(y),
            (None, None) => true,
            _ => false,
        };
        let opt_vec3 = |a: Option<[f64; 3]>, b: Option<[f64; 3]>| match (a, b) {
            (Some(x), Some(y)) => {
                canonical_f64_bits(x[0]) == canonical_f64_bits(y[0])
                    && canonical_f64_bits(x[1]) == canonical_f64_bits(y[1])
                    && canonical_f64_bits(x[2]) == canonical_f64_bits(y[2])
            }
            (None, None) => true,
            _ => false,
        };
        opt_vec3(self.focus_m, other.focus_m)
            && opt_f64(self.yaw_rad, other.yaw_rad)
            && opt_f64(self.pitch_rad, other.pitch_rad)
            && opt_f64(self.distance_m, other.distance_m)
            && self.frame_selection == other.frame_selection
    }
}

impl Eq for Camera3dPatch {}

impl<'de> Deserialize<'de> for Camera3dPatch {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fields {
            #[serde(default, deserialize_with = "present")]
            focus_m: Option<[f64; 3]>,
            #[serde(default, deserialize_with = "present")]
            yaw_rad: Option<f64>,
            #[serde(default, deserialize_with = "present")]
            pitch_rad: Option<f64>,
            #[serde(default, deserialize_with = "present")]
            distance_m: Option<f64>,
            #[serde(default, deserialize_with = "present")]
            frame_selection: Option<bool>,
        }

        struct Object;
        impl<'de> serde::de::Visitor<'de> for Object {
            type Value = Camera3dPatch;

            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a named Camera3dPatch object")
            }

            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                map: M,
            ) -> Result<Self::Value, M::Error> {
                let fields =
                    Fields::deserialize(serde::de::value::MapAccessDeserializer::new(map))?;
                Ok(Camera3dPatch {
                    focus_m: fields.focus_m,
                    yaw_rad: fields.yaw_rad,
                    pitch_rad: fields.pitch_rad,
                    distance_m: fields.distance_m,
                    frame_selection: fields.frame_selection,
                })
            }
        }
        d.deserialize_map(Object)
    }
}

/// Target computed by the host when [`Camera3dPatch::frame_selection`] is `Some(true)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Camera3dFrameTarget {
    /// Frame the given bounding sphere `(center_m, radius_m)` while preserving the running yaw
    /// and pitch.
    Sphere { center_m: [f64; 3], radius_m: f64 },
    /// Empty scene with no 3D-resolvable entities: reset to [`Camera3dState::default()`].
    DefaultPose,
}

impl Camera3dPatch {
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.focus_m.is_none()
            && self.yaw_rad.is_none()
            && self.pitch_rad.is_none()
            && self.distance_m.is_none()
            && self.frame_selection.is_none()
    }

    fn apply_to(
        &self,
        current: Camera3dState,
        frame_target: Option<Camera3dFrameTarget>,
    ) -> Result<Camera3dState, ViewError> {
        let mut next = current;
        if let Some(frame) = self.frame_selection {
            if !frame {
                return Err(ViewError {
                    code: "invalid_camera_3d",
                    path: "ops[0].camera.frame_selection",
                    expected: "true".into(),
                    got: "false".into(),
                    hint: "Set frame_selection to true to frame the selection (or scene), or omit it.",
                });
            }
            next = match frame_target.unwrap_or(Camera3dFrameTarget::DefaultPose) {
                Camera3dFrameTarget::Sphere { center_m, radius_m } => {
                    next.framed_sphere(center_m, radius_m)
                }
                Camera3dFrameTarget::DefaultPose => Camera3dState::default(),
            };
        }
        if let Some(focus) = self.focus_m {
            if !focus.iter().all(|v| {
                v.is_finite() && (-CAMERA_3D_FOCUS_LIMIT_M..=CAMERA_3D_FOCUS_LIMIT_M).contains(v)
            }) {
                return Err(ViewError {
                    code: "invalid_camera_3d",
                    path: "ops[0].camera.focus_m",
                    expected: format!(
                        "3 finite coordinates in [{}, {}]",
                        -CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M
                    ),
                    got: format!("{focus:?}"),
                    hint: "Keep 3D camera focus within [-9000, 9000] m on every axis.",
                });
            }
            next.focus_m = focus.map(clean_neg_zero);
        }
        if let Some(yaw) = self.yaw_rad {
            if !yaw.is_finite() {
                return Err(ViewError {
                    code: "invalid_camera_3d",
                    path: "ops[0].camera.yaw_rad",
                    expected: "a finite yaw angle in radians".into(),
                    got: yaw.to_string(),
                    hint: "Pass a finite yaw angle in radians.",
                });
            }
            let wrapped = yaw.rem_euclid(std::f64::consts::TAU);
            next.yaw_rad = if wrapped >= std::f64::consts::TAU {
                0.0
            } else {
                clean_neg_zero(wrapped)
            };
        }
        if let Some(pitch) = self.pitch_rad {
            if !pitch.is_finite()
                || !(-CAMERA_3D_PITCH_LIMIT_RAD..=CAMERA_3D_PITCH_LIMIT_RAD).contains(&pitch)
            {
                return Err(ViewError {
                    code: "invalid_camera_3d",
                    path: "ops[0].camera.pitch_rad",
                    expected: format!(
                        "finite pitch radians in [{}, {}]",
                        -CAMERA_3D_PITCH_LIMIT_RAD, CAMERA_3D_PITCH_LIMIT_RAD
                    ),
                    got: pitch.to_string(),
                    hint: "Keep 3D camera pitch within [-1.48, 1.48] radians.",
                });
            }
            next.pitch_rad = clean_neg_zero(pitch);
        }
        if let Some(dist) = self.distance_m {
            if !dist.is_finite()
                || !(CAMERA_3D_MIN_DISTANCE_M..=CAMERA_3D_MAX_DISTANCE_M).contains(&dist)
            {
                return Err(ViewError {
                    code: "invalid_camera_3d",
                    path: "ops[0].camera.distance_m",
                    expected: format!(
                        "finite distance metres in [{CAMERA_3D_MIN_DISTANCE_M}, {CAMERA_3D_MAX_DISTANCE_M}]"
                    ),
                    got: dist.to_string(),
                    hint: "Keep 3D camera distance within [0.35, 800] m.",
                });
            }
            next.distance_m = clean_neg_zero(dist);
        }
        Ok(next)
    }
}

/// Optional host-computed 3D camera context for framing and continuous Studio pointer drags.
#[derive(Clone, Copy, Debug, Default)]
pub struct Camera3dHostContext {
    /// Target framing sphere computed by the host when an op sets `frame_selection: true`.
    pub frame_target: Option<Camera3dFrameTarget>,
    /// Optional local Studio pointer-drag gesture token so continuous orbit/pan frames coalesce
    /// into one undoable view entry.
    pub gesture: Option<u64>,
}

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
        #[serde(rename = "viewport.set_camera_3d")]
        SetCamera3d { camera: Camera3dPatch },
        #[serde(rename = "viewport.set_renderer_3d")]
        SetRenderer3d { renderer: Renderer3dPatch },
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

/// Refuses `viewport.set_projection` on a 3D map, which has no tile grid to project: Studio and
/// a standalone session answer with this one refusal, naming the operation at fault.
///
/// # Errors
/// `space_unsupported` when `space` is 3D and `ops` sets a projection.
pub fn check_projection_space(ops: &[ViewportOp], space: Space) -> Result<(), ViewError> {
    // One path for each operation of a full batch: a view error's path is static.
    const PATHS: [&str; 16] = [
        "ops[0].projection",
        "ops[1].projection",
        "ops[2].projection",
        "ops[3].projection",
        "ops[4].projection",
        "ops[5].projection",
        "ops[6].projection",
        "ops[7].projection",
        "ops[8].projection",
        "ops[9].projection",
        "ops[10].projection",
        "ops[11].projection",
        "ops[12].projection",
        "ops[13].projection",
        "ops[14].projection",
        "ops[15].projection",
    ];
    let set = ops
        .iter()
        .position(|op| matches!(op, ViewportOp::SetProjection { .. }));
    match set {
        Some(at) if space == Space::ThreeD => Err(ViewError {
            code: "space_unsupported",
            path: PATHS.get(at).copied().unwrap_or("ops"),
            expected: "a 2D scene".into(),
            got: "a 3D scene".into(),
            hint: "Turn a 3D scene's view with viewport.set_camera_3d.",
        }),
        _ => Ok(()),
    }
}

/// A preview describes the proposed view at the unchanged revision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ViewStatus {
    pub projection: GridProjection,
    pub diagnostics_mode: DiagnosticsMode,
    pub camera_3d: Camera3dState,
    pub renderer_3d: Renderer3dState,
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
    camera_3d: Camera3dState,
    renderer_3d: Renderer3dState,
    studio: StudioControls,
}

/// Only swap fields changed by this batch. An authored projection can change
/// while a diagnostics edit is on either side of the undo stack.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct ViewEdit {
    projection: Option<GridProjection>,
    diagnostics_mode: Option<DiagnosticsMode>,
    camera_3d: Option<Camera3dState>,
    renderer_3d: Renderer3dDelta,
    studio: StudioPatch,
    gesture: Option<u64>,
}

impl ViewEdit {
    fn is_noop(&self) -> bool {
        self.projection.is_none()
            && self.diagnostics_mode.is_none()
            && self.camera_3d.is_none()
            && self.renderer_3d.is_empty()
            && self.studio.is_empty()
    }

    fn camera_3d_only(&self) -> bool {
        self.camera_3d.is_some()
            && self.projection.is_none()
            && self.diagnostics_mode.is_none()
            && self.renderer_3d.is_empty()
            && self.studio.is_empty()
    }

    fn renderer_3d_only(&self) -> bool {
        !self.renderer_3d.is_empty()
            && self.projection.is_none()
            && self.diagnostics_mode.is_none()
            && self.camera_3d.is_none()
            && self.studio.is_empty()
    }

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
        if let Some(camera_3d) = &mut self.camera_3d {
            std::mem::swap(&mut view.camera_3d, camera_3d);
        }
        self.renderer_3d.swap(&mut view.renderer_3d);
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
        if self.camera_3d_only() {
            return "Set 3D viewport camera";
        }
        if self.renderer_3d_only() {
            return "Set 3D renderer settings";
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

    fn merge_with(&mut self, newer: &mut dyn Any) -> bool {
        let Some(newer) = newer.downcast_mut::<Self>() else {
            return false;
        };
        if self.gesture.is_none() || self.gesture != newer.gesture {
            return false;
        }
        if self.camera_3d_only() && newer.camera_3d_only() {
            return true;
        }
        if self.renderer_3d_only() && newer.renderer_3d_only() {
            self.renderer_3d.adopt_missing_inverses(&newer.renderer_3d);
            return true;
        }
        false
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

    /// Current transient 3D editor camera state for this map.
    #[must_use]
    pub const fn camera_3d(&self) -> Camera3dState {
        self.settings.camera_3d
    }

    /// Current transient M7 3D renderer state for this map.
    #[must_use]
    pub const fn renderer_3d(&self) -> Renderer3dState {
        self.settings.renderer_3d
    }

    pub fn status(&self, logical_center: Vec2) -> Result<ViewStatus, ViewError> {
        Ok(ViewStatus {
            projection: self.settings.projection,
            diagnostics_mode: self.settings.diagnostics_mode,
            camera_3d: self.settings.camera_3d,
            renderer_3d: self.settings.renderer_3d,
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
        self.run(
            request,
            registry,
            prefabs,
            None,
            false,
            Camera3dHostContext::default(),
        )
    }

    /// Execute with an optional host-computed 3D camera framing target.
    pub fn execute_with_camera(
        &mut self,
        request: ViewRequest<'_>,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        camera_ctx: Camera3dHostContext,
    ) -> Result<ViewStatus, ViewError> {
        self.run(request, registry, prefabs, None, false, camera_ctx)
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
        self.run(
            request,
            registry,
            prefabs,
            Some(current),
            allow_execution,
            Camera3dHostContext::default(),
        )
    }

    /// Execute against an active Studio desktop with optional 3D camera framing/gesture context.
    pub fn execute_hosted_with_camera(
        &mut self,
        request: ViewRequest<'_>,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        current: StudioControls,
        allow_execution: bool,
        camera_ctx: Camera3dHostContext,
    ) -> Result<ViewStatus, ViewError> {
        self.run(
            request,
            registry,
            prefabs,
            Some(current),
            allow_execution,
            camera_ctx,
        )
    }

    fn run(
        &mut self,
        request: ViewRequest<'_>,
        registry: &ComponentRegistry,
        prefabs: &PrefabRegistry,
        current: Option<StudioControls>,
        allow_execution: bool,
        camera_ctx: Camera3dHostContext,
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
                let mut working_cam = self.settings.camera_3d;
                let mut saw_cam = false;
                let mut working_ren = self.settings.renderer_3d;
                let mut saw_ren = false;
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
                        ViewportOp::SetCamera3d { camera } => {
                            if camera.is_empty() {
                                return Err(invalid_batch("empty 3D camera change"));
                            }
                            working_cam = camera.apply_to(working_cam, camera_ctx.frame_target)?;
                            saw_cam = true;
                        }
                        ViewportOp::SetRenderer3d { renderer } => {
                            if renderer.is_empty() {
                                return Err(invalid_batch("empty 3D renderer change"));
                            }
                            working_ren = renderer.apply_to(working_ren)?;
                            saw_ren = true;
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
                if saw_cam {
                    edit.camera_3d =
                        (working_cam != self.settings.camera_3d).then_some(working_cam);
                }
                if saw_ren {
                    edit.renderer_3d =
                        Renderer3dDelta::from_states(&self.settings.renderer_3d, &working_ren);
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
            if edit.studio.view_3d == Some(false)
                && matches!(
                    edit.studio.tool,
                    Some(studio::Tool::Rotate | studio::Tool::Scale)
                )
            {
                return Err(ViewError {
                    code: "invalid_view_batch",
                    path: "ops[0].controls.view_3d",
                    expected: "true when tool is rotate or scale".into(),
                    got: "false".into(),
                    hint: "Choose select, move, brush, eraser or fill with view_3d false, or omit view_3d.",
                });
            }
            if edit.studio.view_3d == Some(true)
                && matches!(
                    edit.studio.tool,
                    Some(studio::Tool::Brush | studio::Tool::Eraser | studio::Tool::Fill)
                )
            {
                let got = match edit.studio.tool {
                    Some(studio::Tool::Brush) => "brush",
                    Some(studio::Tool::Eraser) => "eraser",
                    Some(studio::Tool::Fill) => "fill",
                    _ => "2d_tool",
                };
                return Err(ViewError {
                    code: "invalid_view_batch",
                    path: "ops[0].controls.tool",
                    expected: "select, move, rotate or scale when view_3d is true".into(),
                    got: got.into(),
                    hint: "Choose a 3D-compatible tool or set view_3d to false.",
                });
            }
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
                // Couple 3D-only gizmo tools (`rotate` / `scale`) and 2D tile tools (`brush` /
                // `eraser` / `fill`) with `view_3d` across both Studio and MCP (`#5470` Item 2).
                if matches!(
                    edit.studio.tool,
                    Some(studio::Tool::Rotate | studio::Tool::Scale)
                ) && edit.studio.view_3d.is_none()
                    && !state.view_3d
                {
                    edit.studio.view_3d = Some(true);
                }
                if edit.studio.view_3d == Some(false)
                    && edit.studio.tool.is_none()
                    && matches!(state.tool, studio::Tool::Rotate | studio::Tool::Scale)
                {
                    edit.studio.tool = Some(studio::Tool::Select);
                }
                if edit.studio.view_3d == Some(true)
                    && edit.studio.tool.is_none()
                    && matches!(
                        state.tool,
                        studio::Tool::Brush | studio::Tool::Eraser | studio::Tool::Fill
                    )
                {
                    edit.studio.tool = Some(studio::Tool::Select);
                }
                if matches!(
                    edit.studio.tool,
                    Some(studio::Tool::Brush | studio::Tool::Eraser | studio::Tool::Fill)
                ) && edit.studio.view_3d.is_none()
                    && state.view_3d
                {
                    edit.studio.view_3d = Some(false);
                }
                edit.studio.remove_unchanged(&state);
            }
            if edit.is_noop() {
                return Ok(result);
            }
            if edit.camera_3d_only() || edit.renderer_3d_only() {
                edit.gesture = camera_ctx.gesture;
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
        result.camera_3d = target.camera_3d;
        result.renderer_3d = target.renderer_3d;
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
