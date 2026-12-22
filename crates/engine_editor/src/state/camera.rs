//! One viewport history and one unshaken logical center travel with each map.
//! A snapshot is refreshed on a successful change. It never feeds the next projection.
use super::{GridProjection, LogLevel, StudioState, ViewportCamera};
use engine_scene::SceneDocument;
use engine_scene::viewport::geometry3d::{Aperture3d, EditorPose3d, Lens3d, View3d};
use engine_scene::viewport::gizmo3d::{
    document_space, frame_camera_3d_target, metres_per_point_at,
};
use engine_scene::viewport::{
    CAMERA_3D_DEFAULT_FOV_Y_RAD, CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_MAX_DISTANCE_M,
    CAMERA_3D_MIN_DISTANCE_M, CAMERA_3D_PITCH_LIMIT_RAD, Camera3dHostContext, Camera3dState,
    DiagnosticsMode, LayerSet, ViewError, ViewRequest, ViewStatus, Viewport, ViewportOp,
    layers::layer_names,
};
use glam::{DQuat, DVec2, DVec3, Vec2};

/// What one wheel or toolbar step multiplies the 3D camera's distance by.
#[cfg(not(target_family = "wasm"))]
pub(crate) const CAMERA_3D_CLOSER: f64 = 0.88;
#[cfg(not(target_family = "wasm"))]
pub(crate) const CAMERA_3D_FARTHER: f64 = 1.14;
/// How far apart, in metres, Snap places and moves 3D objects.
pub(crate) const SNAP_TRANSLATE_3D_M: f64 = 0.25;

/// Per-map orbit/pan/dolly 3D editor camera rig backed by `engine_scene::viewport::geometry3d`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraRig3d {
    /// World-space orbit focus point in metres.
    pub focus_m: [f64; 3],
    /// Orbit yaw around world `+Y` in radians (`0` looks down `-Z`).
    pub yaw_rad: f64,
    /// Orbit pitch around camera `+X` in radians (`< 0` looks downward).
    pub pitch_rad: f64,
    /// Distance from `focus_m` to the camera eye in metres.
    pub distance_m: f64,
    /// Vertical field of view in radians.
    pub fov_y_rad: f64,
    /// Near clip distance in metres.
    pub near_m: f64,
    /// Far clip distance in metres.
    pub far_m: f64,
}

impl Default for CameraRig3d {
    fn default() -> Self {
        let base = Camera3dState::default();
        Self {
            focus_m: base.focus_m,
            yaw_rad: base.yaw_rad,
            pitch_rad: base.pitch_rad,
            distance_m: base.distance_m,
            fov_y_rad: CAMERA_3D_DEFAULT_FOV_Y_RAD,
            near_m: 0.05,
            far_m: 2_000.0,
        }
    }
}

impl CameraRig3d {
    /// Extracts the shared undoable [`Camera3dState`] slice of this rig.
    #[inline]
    pub const fn state(&self) -> Camera3dState {
        Camera3dState {
            focus_m: self.focus_m,
            yaw_rad: self.yaw_rad,
            pitch_rad: self.pitch_rad,
            distance_m: self.distance_m,
        }
    }

    /// Synchronizes this rig's orbit state from a committed [`Camera3dState`].
    #[inline]
    pub fn apply_state(&mut self, state: Camera3dState) {
        self.focus_m = state.focus_m;
        self.yaw_rad = state.yaw_rad;
        self.pitch_rad = state.pitch_rad;
        self.distance_m = state.distance_m;
    }

    /// Computes the deterministic `EditorPose3d` using `libm` trig so native and Wasm produce
    /// identical camera poses.
    #[inline]
    pub fn pose(&self) -> EditorPose3d {
        self.state().pose()
    }

    /// Builds a `View3d` for a viewport rectangle `(left_pts, top_pts, width_pts, height_pts)`.
    pub fn view3d_bounds(
        &self,
        left_pts: f64,
        top_pts: f64,
        width_pts: f64,
        height_pts: f64,
    ) -> View3d {
        let w = if width_pts.is_finite() {
            width_pts.clamp(1.0, 65_535.0)
        } else {
            1.0
        };
        let h = if height_pts.is_finite() {
            height_pts.clamp(1.0, 65_535.0)
        } else {
            1.0
        };
        // Only its ratio is used, so 1/256 points keep the panel's own. `w` and `h` are finite and in
        // `[1.0, 65_535.0]`, so this fits `u32`, and `f32` holds it exactly.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let raster = [w, h].map(|side| libm::round(side * 256.0) as u32);
        View3d {
            pose: self.pose(),
            lens: Lens3d::Perspective {
                fov_y_radians: self.fov_y_rad,
            },
            near: self.near_m,
            far: self.far_m,
            aperture: Aperture3d {
                origin: DVec2::new(left_pts, top_pts),
                size: DVec2::new(w, h),
                raster,
            },
        }
    }

    /// Orbits the camera by `(delta_yaw_rad, delta_pitch_rad)`.
    pub fn orbit(&mut self, delta_yaw_rad: f64, delta_pitch_rad: f64) {
        let wrapped = (self.yaw_rad + delta_yaw_rad).rem_euclid(std::f64::consts::TAU);
        self.yaw_rad = if wrapped >= std::f64::consts::TAU {
            0.0
        } else {
            wrapped
        };
        self.pitch_rad = (self.pitch_rad + delta_pitch_rad)
            .clamp(-CAMERA_3D_PITCH_LIMIT_RAD, CAMERA_3D_PITCH_LIMIT_RAD);
    }

    /// Pans `focus_m` in the camera's local XY plane by `(delta_right_pts, delta_down_pts)`.
    pub fn pan_bounds(
        &mut self,
        viewport: (f64, f64, f64, f64),
        delta_right_pts: f64,
        delta_down_pts: f64,
    ) {
        let view = self.view3d_bounds(viewport.0, viewport.1, viewport.2, viewport.3);
        let focus = DVec3::from_array(self.focus_m);
        let mpp = metres_per_point_at(&view, focus)
            .ok()
            .flatten()
            .unwrap_or(0.02);
        let pose = self.pose();
        let rot = DQuat::from_array(pose.rotation_xyzw).normalize();
        let right = rot * DVec3::X;
        let up = rot * DVec3::Y;
        let next = focus - right * (delta_right_pts * mpp) + up * (delta_down_pts * mpp);
        if next.is_finite() {
            self.focus_m = [
                next.x
                    .clamp(-CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M),
                next.y
                    .clamp(-CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M),
                next.z
                    .clamp(-CAMERA_3D_FOCUS_LIMIT_M, CAMERA_3D_FOCUS_LIMIT_M),
            ];
        }
    }

    /// Dollies `distance_m` by `factor` (`< 1.0` zooms in, `> 1.0` zooms out).
    pub fn dolly(&mut self, factor: f64) {
        if factor.is_finite() && factor > 0.0 {
            self.distance_m = (self.distance_m * factor)
                .clamp(CAMERA_3D_MIN_DISTANCE_M, CAMERA_3D_MAX_DISTANCE_M);
        }
    }

    /// Frames a bounding sphere `(center_m, radius_m)` inside the 3D view.
    #[inline]
    pub fn frame_sphere(&mut self, center_m: [f64; 3], radius_m: f64) {
        self.apply_state(self.state().framed_sphere(center_m, radius_m));
    }
}

fn ops_need_frame_selection(ops: &[ViewportOp]) -> bool {
    ops.iter().any(|op| {
        matches!(
            op,
            ViewportOp::SetCamera3d { camera } if camera.frame_selection == Some(true)
        )
    })
}

/// A map's layer eyes and locks, by tile-layer index in scene order. The Collision layer's
/// eye is `camera.show_collision`, never a bit of `hidden`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LayerFlags {
    pub(crate) hidden: LayerSet,
    pub(crate) locked: LayerSet,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LocalTabReturn {
    Restored,
    Closed,
    Missing,
}

#[cfg(not(target_family = "wasm"))]
impl From<LocalTabReturn> for engine_mcp::embed::TabReturn {
    fn from(value: LocalTabReturn) -> Self {
        match value {
            LocalTabReturn::Restored => Self::Restored,
            LocalTabReturn::Closed => Self::Closed,
            LocalTabReturn::Missing => Self::Missing,
        }
    }
}

const MAX_TAB_RETURNS: usize = 4096;

#[derive(Default)]
pub(super) struct MapView {
    pub(super) camera: ViewportCamera,
    pub(super) logical: Vec2,
    history: Viewport,
    /// Eyes and locks, next to the history whose inverses refer to them. INVARIANT: they
    /// change only through that history (`apply_controls`) or with a restart of it
    /// ([`Self::reset`], [`Self::sync_layers`]), never by an outside reset, so swapping a
    /// whole set back on undo is exact.
    pub(super) layers: LayerFlags,
    /// The layer names, in scene order, that `layers` indexes.
    basis: Vec<Box<str>>,
    /// Return tab keyed by this view history's own entry ID, so document `Discard` resetting
    /// `undo.origin()` preserves tab returns and maps never collide.
    tab_returns: std::collections::BTreeMap<u64, crate::project_files::OpenTabKind>,
    /// Whether this map tab's 3D perspective gizmo viewport mode is explicitly enabled.
    pub(crate) view_3d: bool,
    /// Per-map transient 3D orbit/pan/dolly camera rig.
    pub(crate) rig_3d: CameraRig3d,
}

impl MapView {
    /// A fresh view of `doc`, whose layer list is the one its eyes and locks index.
    pub(super) fn of(doc: &SceneDocument) -> Self {
        Self {
            basis: layer_names(doc).map(Box::from).collect(),
            view_3d: document_space(doc) == engine_scene::document::Space::ThreeD,
            ..Self::default()
        }
    }

    pub(super) fn remember_tab_return(
        &mut self,
        entry: u64,
        tab: crate::project_files::OpenTabKind,
    ) {
        if !self.tab_returns.contains_key(&entry)
            && self.tab_returns.len() >= MAX_TAB_RETURNS
            && let Some(&oldest) = self.tab_returns.keys().next()
        {
            self.tab_returns.remove(&oldest);
        }
        self.tab_returns.insert(entry, tab);
    }

    fn rename_returns(&mut self, old: &str, new: &str, maps_only: bool) {
        if old == new {
            return;
        }
        for tab in self.tab_returns.values_mut() {
            let rel_path = match tab {
                crate::project_files::OpenTabKind::MapScene { rel_path } => rel_path,
                crate::project_files::OpenTabKind::Script { rel_path }
                | crate::project_files::OpenTabKind::AssetPreview { rel_path, .. }
                    if !maps_only =>
                {
                    rel_path
                }
                _ => continue,
            };
            if rel_path == old {
                new.clone_into(rel_path);
            }
        }
    }

    pub(super) fn reset(&mut self, projection: GridProjection, doc: &SceneDocument) {
        self.history = Viewport::new(projection);
        self.logical = Vec2::ZERO;
        self.camera.projection = projection;
        self.camera.center_world = Vec2::ZERO;
        self.layers = LayerFlags::default();
        self.basis = layer_names(doc).map(Box::from).collect();
        self.tab_returns.clear();
        self.view_3d = document_space(doc) == engine_scene::document::Space::ThreeD;
        self.rig_3d = CameraRig3d::default();
    }

    /// Keeps eyes, locks and view history when `doc` has the layer list they index. Otherwise
    /// the indices would name other layers: clears both, restarts the view history (its
    /// revision only moves forward) and returns true so the caller can say so.
    pub(super) fn sync_layers(&mut self, doc: &SceneDocument) -> bool {
        if layer_names(doc).eq(self.basis.iter().map(AsRef::as_ref)) {
            return false;
        }
        self.layers = LayerFlags::default();
        self.history.restart_history();
        self.basis = layer_names(doc).map(Box::from).collect();
        self.tab_returns.clear();
        true
    }

    /// An explicit projection change pins this tab's view. Until then it tracks
    /// scene edits, including undo and edits from another writer.
    pub(super) fn follow(
        &mut self,
        projection: GridProjection,
        shake: Vec2,
    ) -> Result<(), ViewError> {
        if self.history.follows_game_projection() && self.camera.projection != projection {
            self.history.follow_game_projection(projection);
            self.focus(self.logical, shake)?;
        }
        Ok(())
    }

    pub(super) fn focus(&mut self, logical: Vec2, shake: Vec2) -> Result<(), ViewError> {
        let status = self.history.status(logical)?;
        self.logical = logical;
        self.display(status, shake);
        Ok(())
    }

    // Only the desktop's view commands (line ~248) apply a request.
    #[cfg(not(target_family = "wasm"))]
    fn apply(
        &mut self,
        request: ViewRequest<'_>,
        registry: &engine_scene::ComponentRegistry,
        prefabs: &engine_scene::PrefabRegistry,
        shake: Vec2,
        camera_ctx: Camera3dHostContext,
    ) -> Result<ViewStatus, ViewError> {
        let preview = request.dry_run;
        let status = self
            .history
            .execute_with_camera(request, registry, prefabs, camera_ctx)?;
        if !preview {
            self.display(status, shake);
        }
        Ok(status)
    }

    /// Eyes and locks as an agent reads them, the Collision eye included, for this map whether
    /// it is the active tab or parked.
    #[cfg(not(target_family = "wasm"))]
    fn lent_layers(&self) -> engine_mcp::embed::LentLayers {
        engine_mcp::embed::LentLayers {
            hidden: self.layers.hidden,
            locked: self.layers.locked,
            collision: self.camera.show_collision,
        }
    }

    #[cfg(test)]
    pub(super) fn history(&self) -> &Viewport {
        &self.history
    }

    fn display(&mut self, status: ViewStatus, shake: Vec2) {
        self.camera.projection = status.projection;
        self.camera.center_world = status.center_world + shake;
        self.rig_3d.apply_state(status.camera_3d);
    }
}

impl StudioState {
    #[doc = include_str!("../camera_access.md")]
    pub fn camera(&self) -> &ViewportCamera {
        &self.view.camera
    }

    /// Logical world pixels before projection and Play shake.
    pub fn camera_center(&self) -> Vec2 {
        self.view.logical
    }

    /// Whether this map tab's explicit `view_3d` control flag is set.
    pub fn view_3d(&self) -> bool {
        self.view.view_3d
    }

    /// Whether the 3D perspective gizmo viewport is active for the current map
    /// (explicit `view_3d`, a `Space::ThreeD` scene, or an active 3D-only gizmo tool).
    pub fn view_3d_active(&self) -> bool {
        document_space(&self.doc) == engine_scene::document::Space::ThreeD
            || self.view.view_3d
            || matches!(
                self.active_tool,
                super::StudioTool::Rotate | super::StudioTool::Scale
            )
    }

    /// Read-only access to this map tab's 3D camera rig (mutated exclusively via
    /// [`ViewportOp::SetCamera3d`] on the shared viewport bus).
    pub fn rig_3d(&self) -> &CameraRig3d {
        &self.view.rig_3d
    }

    /// Read-only access to this map tab's shared M7 3D renderer controls (mutated exclusively via
    /// [`ViewportOp::SetRenderer3d`] on the shared viewport bus).
    pub fn renderer_3d(&self) -> engine_scene::viewport::Renderer3dState {
        self.view.history.renderer_3d()
    }

    /// Latest live GPU runtime status reported by Studio's embedded M7 3D preview renderer, if any.
    #[cfg(not(target_family = "wasm"))]
    pub fn renderer_3d_status(&self) -> Option<&engine_scene::viewport::Renderer3dRuntimeStatus> {
        self.renderer_3d_runtime_status.as_ref()
    }

    /// Reconciles workspace-wide `active_tool` with the newly activated or reset map's
    /// `view_3d` / `Space` state so a 2D tile tool never persists onto a 3D map and a 3D-only
    /// gizmo tool (`Rotate` / `Scale`) never forces 3D view onto a 2D map tab.
    pub(super) fn reconcile_tool_for_active_view(&mut self) {
        if document_space(&self.doc) == engine_scene::document::Space::ThreeD {
            self.view.view_3d = true;
        }
        if self.view.view_3d {
            if matches!(
                self.active_tool,
                super::StudioTool::Brush | super::StudioTool::Eraser | super::StudioTool::Fill
            ) {
                self.active_tool = super::StudioTool::Select;
            }
        } else if matches!(
            self.active_tool,
            super::StudioTool::Rotate | super::StudioTool::Scale
        ) {
            self.active_tool = super::StudioTool::Select;
        }
    }

    fn camera_shake(&self) -> Vec2 {
        self.pie.as_ref().map_or(Vec2::ZERO, |pie| pie.camera_shake)
    }

    /// Game frames and simulation always use the scene projection at Play
    /// start. A later edit by another writer takes effect on the next Play.
    pub(crate) fn game_projection(&self) -> GridProjection {
        self.pie.as_ref().map_or_else(
            || self.doc.game_projection().unwrap_or_default(),
            |pie| pie.map.projection,
        )
    }

    pub(super) fn follow_game_projection(&mut self) {
        if let Err(error) = self
            .view
            .follow(self.game_projection(), self.camera_shake())
        {
            self.last_error_banner = Some(error.to_string());
        }
    }

    /// Recenter in logical pixels without changing the map or projection history.
    pub fn set_camera_center(&mut self, logical: Vec2) -> Result<(), ViewError> {
        self.view.focus(logical, self.camera_shake())?;
        // Opening a map schedules a fit on the next layout. A more recent
        // target (including a Play spawn or a pin jump) takes precedence.
        self.pending_fit_to_map = false;
        Ok(())
    }

    pub(crate) fn focus_camera(&mut self, logical: Vec2) {
        if let Err(error) = self.set_camera_center(logical) {
            self.last_error_banner = Some(error.to_string());
        }
    }

    /// Revision of this map's transient viewport history.
    pub fn view_revision(&self) -> u64 {
        self.view.history.revision()
    }

    /// Current projection, diagnostics and independent view undo/redo availability.
    pub fn view_status(&self) -> Result<ViewStatus, ViewError> {
        let mut status = self.view.history.status(self.view.logical)?;
        status.studio_controls = Some(self.controls());
        Ok(status)
    }

    /// Preview or commit the person's own batch against the active view revision.
    ///
    /// An agent's lease reserves the map document, never the person's view: zoom,
    /// tool, theme, panels, Play and Stop always work at Studio (#4819). Agents
    /// are still refused while the person holds the lease (`session/viewport.rs`),
    /// and a stale `expected_view_revision` still tells them the view moved.
    pub fn apply_viewport(
        &mut self,
        ops: &[ViewportOp],
        expected_revision: u64,
        dry_run: bool,
    ) -> Result<ViewStatus, ViewError> {
        self.apply_viewport_with_gesture(ops, expected_revision, dry_run, None)
    }

    /// Preview or commit a Studio viewport batch with an optional continuous pointer-drag
    /// `gesture` token so 3D camera orbit/pan frames coalesce into one `viewport.undo` entry.
    pub fn apply_viewport_with_gesture(
        &mut self,
        ops: &[ViewportOp],
        expected_revision: u64,
        dry_run: bool,
        gesture: Option<u64>,
    ) -> Result<ViewStatus, ViewError> {
        if !dry_run && self.undo.has_live_gesture() {
            return Err(ViewError {
                code: "view_gesture_active",
                path: "gesture",
                expected: "no live map gesture".into(),
                got: "active gesture".into(),
                hint: "Finish or cancel the gesture before changing the view.",
            });
        }
        let (status, tab_return) = self.apply_desktop(
            ViewRequest {
                ops,
                expected_revision,
                logical_center: self.view.logical,
                actor: engine_scene::actor::STUDIO,
                dry_run,
            },
            true,
            gesture,
        )?;
        if !dry_run {
            match tab_return {
                Some(LocalTabReturn::Closed) => self.log(
                    LogLevel::Info,
                    "Previous Studio tab was closed; view change undone without switching tabs.",
                ),
                Some(LocalTabReturn::Missing) => self.log(
                    LogLevel::Info,
                    "No previous Studio tab was recorded; view change undone without switching tabs.",
                ),
                Some(LocalTabReturn::Restored) | None => {}
            }
        }
        Ok(status)
    }

    fn apply_desktop(
        &mut self,
        request: ViewRequest<'_>,
        allow_execution: bool,
        gesture: Option<u64>,
    ) -> Result<(ViewStatus, Option<LocalTabReturn>), ViewError> {
        let raw_current = self.controls();
        let deactivating_tab = self.view.history.deactivates_tab(request.ops);
        let activating_tab = self.view.history.activates_tab(request.ops)
            && (!self.active_map_tab_focused() || matches!(request.ops, [ViewportOp::Redo {}]));
        let current = if deactivating_tab {
            engine_scene::viewport::studio::StudioControls {
                active_tab: true,
                ..raw_current
            }
        } else if activating_tab {
            engine_scene::viewport::studio::StudioControls {
                active_tab: false,
                ..raw_current
            }
        } else {
            raw_current
        };
        let camera_ctx = Camera3dHostContext {
            frame_target: ops_need_frame_selection(request.ops).then(|| {
                let selected: Vec<_> = self.selected_entities().into_iter().collect();
                frame_camera_3d_target(&self.doc, &self.registry, &self.prefabs, &selected)
            }),
            gesture,
        };
        let three_d = document_space(&self.doc) == engine_scene::document::Space::ThreeD;
        // Preflight the complete batch, including the next inverse. A rejected
        // Play request must not consume a revision or change the live session.
        let proposed = self
            .view
            .history
            .execute_hosted_with_camera(
                ViewRequest {
                    dry_run: true,
                    ..request
                },
                &self.registry,
                &self.prefabs,
                current,
                allow_execution,
                camera_ctx,
            )
            .map_err(|refused| {
                if three_d {
                    contradiction_in_3d(refused)
                } else {
                    refused
                }
            })?;
        let next = proposed.studio_controls.unwrap_or(current);
        if three_d {
            if matches!(
                next.tool,
                engine_scene::viewport::studio::Tool::Brush
                    | engine_scene::viewport::studio::Tool::Eraser
                    | engine_scene::viewport::studio::Tool::Fill
            ) {
                let got = match next.tool {
                    engine_scene::viewport::studio::Tool::Brush => "brush",
                    engine_scene::viewport::studio::Tool::Eraser => "eraser",
                    engine_scene::viewport::studio::Tool::Fill => "fill",
                    _ => "2d_tool",
                };
                return Err(tile_tool_in_3d(got.into()));
            }
            use engine_scene::viewport::studio::{Context, Drawer};
            for (path, chosen, got, expected) in [
                (
                    "ops[0].controls.context",
                    next.context == Context::Tiles,
                    "tiles",
                    "place or inspector in a 3D scene",
                ),
                (
                    "ops[0].controls.drawer",
                    next.drawer == Drawer::TilePalette,
                    "tile_palette",
                    "problems, console, history, comments or closed in a 3D scene",
                ),
            ] {
                if chosen {
                    return Err(ViewError {
                        code: "space_unsupported",
                        path,
                        expected: expected.into(),
                        got: got.into(),
                        hint: "A 3D scene has no tiles.",
                    });
                }
            }
            engine_scene::viewport::check_projection_space(
                request.ops,
                engine_scene::document::Space::ThreeD,
            )?;
            if !next.view_3d {
                return Err(flat_view_in_3d());
            }
        }
        // Eyes and locks index this map's tile layers, for every door and stored inverse.
        engine_scene::viewport::layers::check_controls(&self.doc, &current, &next)?;
        if deactivating_tab {
            if self.studio_busy_for_tab_switch() {
                return Err(tab_switch_busy_error());
            }
            let entry_id = self.view.history.next_entry_id(true);
            let return_tab = entry_id.and_then(|id| self.view.tab_returns.get(&id).cloned());
            let self_map = self.current_map_path();
            if let Some(prev_tab) = return_tab.as_ref()
                && !matches!(
                    prev_tab,
                    crate::project_files::OpenTabKind::MapScene { rel_path }
                        if *rel_path == self_map
                )
                && let Some(tab_index) = self
                    .files
                    .open_tabs
                    .iter()
                    .position(|t| t.canonical_path() == prev_tab.canonical_path())
            {
                let live_tab = self.files.open_tabs[tab_index].clone();
                self.preflight_tab_target(&live_tab, true)?;
                let parks_current = matches!(
                    &live_tab,
                    crate::project_files::OpenTabKind::MapScene { rel_path }
                        if *rel_path != self.current_map_path()
                );
                if request.dry_run {
                    let mut preview = proposed;
                    if parks_current {
                        preview.studio_controls = None;
                    }
                    return Ok((preview, Some(LocalTabReturn::Restored)));
                }
                let outgoing_map = self.current_map_path();
                self.try_activate_open_tab(tab_index)?;
                if parks_current {
                    let parked =
                        self.parked_maps
                            .get_mut(&outgoing_map)
                            .ok_or_else(|| ViewError {
                                code: "studio_tab_switch_failed",
                                path: "ops",
                                expected: "the parked map view history".into(),
                                got: outgoing_map.clone(),
                                hint: "Read viewport again.",
                            })?;
                    let mut status = parked.view.history.execute_hosted(
                        ViewRequest {
                            logical_center: parked.view.logical,
                            ..request
                        },
                        &self.registry,
                        &self.prefabs,
                        current,
                        allow_execution,
                    )?;
                    parked.view.display(status, Vec2::ZERO);
                    status.studio_controls = None;
                    return Ok((status, Some(LocalTabReturn::Restored)));
                }
                let mut status = self.view.history.execute_hosted(
                    ViewRequest {
                        logical_center: self.view.logical,
                        ..request
                    },
                    &self.registry,
                    &self.prefabs,
                    current,
                    allow_execution,
                )?;
                self.view.display(status, self.camera_shake());
                status.studio_controls = Some(self.controls());
                return Ok((status, Some(LocalTabReturn::Restored)));
            }
            let outcome = if return_tab.is_some() {
                LocalTabReturn::Closed
            } else {
                LocalTabReturn::Missing
            };
            if request.dry_run {
                let mut preview = proposed;
                preview.studio_controls = Some(self.controls());
                return Ok((preview, Some(outcome)));
            }
            let mut status = self.view.history.execute_hosted(
                ViewRequest {
                    logical_center: self.view.logical,
                    ..request
                },
                &self.registry,
                &self.prefabs,
                current,
                allow_execution,
            )?;
            self.view.display(status, self.camera_shake());
            status.studio_controls = Some(self.controls());
            return Ok((status, Some(outcome)));
        }
        if !current.active_tab && next.active_tab {
            if self.studio_busy_for_tab_switch() {
                return Err(tab_switch_busy_error());
            }
            let previous_tab = self.files.open_tabs.get(self.files.active_tab).cloned();
            if request.dry_run {
                return Ok((proposed, None));
            }
            let redo_id = matches!(request.ops, [ViewportOp::Redo {}])
                .then(|| self.view.history.next_entry_id(false))
                .flatten();
            let mut status = self.view.history.execute_hosted(
                ViewRequest {
                    logical_center: self.view.logical,
                    ..request
                },
                &self.registry,
                &self.prefabs,
                current,
                allow_execution,
            )?;
            let entry_id = redo_id.or_else(|| self.view.history.next_entry_id(true));
            let map_rel = self.current_map_path();
            if !self.files.entries.contains_key(&map_rel) {
                self.files.register_map_entry(&map_rel);
            }
            let self_tab = crate::project_files::OpenTabKind::MapScene { rel_path: map_rel };
            self.files.open_or_focus_tab(self_tab.clone());
            self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
            self.restore_focus_after_stop = false;
            if let Some(id) = entry_id {
                match previous_tab {
                    Some(prev) if prev != self_tab => self.view.remember_tab_return(id, prev),
                    _ => {
                        self.view.tab_returns.remove(&id);
                    }
                }
            }
            status.studio_controls = Some(self.controls());
            self.view.display(status, self.camera_shake());
            return Ok((status, None));
        }
        let focus_files = current.files_focus != next.files_focus
            || request.ops.iter().any(|op| matches!(op, ViewportOp::Studio { controls } if controls.files_focus.is_some()));
        if focus_files && current.playing {
            return Err(ViewError {
                code: "studio_files_during_play",
                path: "ops[].controls.files_focus",
                expected: "an active editing workspace".into(),
                got: "Play".into(),
                hint: "Stop Play before browsing project files.",
            });
        }
        if current.playing != next.playing {
            if !request.dry_run && !allow_execution {
                return Err(ViewError {
                    code: "permission_denied",
                    path: "ops",
                    expected: "writer with execute permission".into(),
                    got: "no execute grant".into(),
                    hint: "Preview the change or connect with --write --execute.",
                });
            }
            self.apply_play_target(next.playing, request.dry_run)?;
        }
        if request.dry_run {
            return Ok((proposed, None));
        }
        let mut status = self.view.history.execute_hosted_with_camera(
            ViewRequest {
                logical_center: self.view.logical,
                ..request
            },
            &self.registry,
            &self.prefabs,
            current,
            allow_execution,
            camera_ctx,
        )?;
        self.apply_controls(current, next);
        if focus_files {
            self.queue_file_focus(next.files_focus);
        }
        status.studio_controls = Some(self.controls());
        self.view.display(status, self.camera_shake());
        Ok((status, None))
    }

    /// Select diagnostics through the active map's guarded view history.
    pub fn set_diagnostics(&mut self, mode: DiagnosticsMode) -> Result<ViewStatus, ViewError> {
        self.apply_viewport(
            &[ViewportOp::SetDiagnostics { mode }],
            self.view_revision(),
            false,
        )
    }

    /// Select a projection through the active map's guarded view history.
    pub fn set_projection(&mut self, projection: GridProjection) -> Result<ViewStatus, ViewError> {
        self.apply_viewport(
            &[ViewportOp::SetProjection { projection }],
            self.view_revision(),
            false,
        )
    }

    /// Side-effect-free preflight for tab switches: validates generation, map readability, or
    /// unheld script readability without loading drafts, running validation, or mutating
    /// `last_error_banner` / `console_logs`.
    fn preflight_tab_target(
        &self,
        target: &crate::project_files::OpenTabKind,
        for_undo: bool,
    ) -> Result<(), ViewError> {
        let map_hint = if for_undo {
            "Reopen or upgrade the project in Studio and retry, or close that tab to undo without switching."
        } else {
            "Reopen or upgrade the project in Studio and retry."
        };
        let script_hint = if for_undo {
            "Restore or fix the script file in Studio before returning to its tab, or close that tab to undo without switching."
        } else {
            "Restore or fix the script file in Studio before returning to its tab."
        };
        match target {
            crate::project_files::OpenTabKind::MapScene { rel_path } => {
                if *rel_path != self.current_map_path() {
                    #[cfg(target_family = "wasm")]
                    if !self.parked_maps.contains_key(rel_path) {
                        return Err(ViewError {
                            code: "studio_tab_switch_failed",
                            path: "ops",
                            expected: "an openable project map tab".into(),
                            got: format!("Map {rel_path} is unavailable"),
                            hint: map_hint,
                        });
                    }
                    #[cfg(not(target_family = "wasm"))]
                    {
                        let root = self.files.project_root.clone().unwrap_or_else(|| {
                            self.scene_read_root(std::path::Path::new(rel_path))
                        });
                        let _generation =
                            self.quiet_project_read(&root).map_err(|err| ViewError {
                                code: "studio_tab_switch_failed",
                                path: "ops",
                                expected: "an openable project map tab".into(),
                                got: err.to_string(),
                                hint: map_hint,
                            })?;
                        if !self.parked_maps.contains_key(rel_path) {
                            let path = self.files.project_root.as_ref().map_or_else(
                                || std::path::PathBuf::from(rel_path),
                                |r| r.join(rel_path),
                            );
                            engine_scene::document::load_map(&path).map_err(|err| ViewError {
                                code: "studio_tab_switch_failed",
                                path: "ops",
                                expected: "an openable project map tab".into(),
                                got: err.to_string(),
                                hint: map_hint,
                            })?;
                        }
                    }
                }
                Ok(())
            }
            crate::project_files::OpenTabKind::Script { rel_path } => {
                #[cfg(not(target_family = "wasm"))]
                {
                    let _generation = self.project_generation_guard().map_err(|err| ViewError {
                        code: "studio_tab_switch_failed",
                        path: "ops",
                        expected: "a readable project script tab".into(),
                        got: err.to_string(),
                        hint: script_hint,
                    })?;
                    if !self.scripts.drafts.documents.contains_key(rel_path) {
                        let root = self.files.project_root.clone().unwrap_or_else(|| {
                            crate::ScriptWorkspaceState::project_root_for_scene(&self.scene_path)
                        });
                        if let Err(refusal) =
                            engine_sprite::project_checks::open_script(&root, rel_path)
                            && refusal.code != engine_sprite::project_checks::SCRIPT_FILE_MISSING
                        {
                            return Err(ViewError {
                                code: "studio_tab_switch_failed",
                                path: "ops",
                                expected: "a readable project script tab".into(),
                                got: refusal.message,
                                hint: script_hint,
                            });
                        }
                    }
                }
                #[cfg(target_family = "wasm")]
                let _ = (rel_path, script_hint);
                Ok(())
            }
            crate::project_files::OpenTabKind::AssetPreview { .. } => Ok(()),
        }
    }
}

/// A 2D tile tool, `got`, asked for on a 3D map.
fn tile_tool_in_3d(got: String) -> ViewError {
    ViewError {
        code: "space_unsupported",
        path: "ops[0].controls.tool",
        expected: "select, move, rotate or scale in a 3D scene".into(),
        got,
        hint: "2D tile tools are unavailable in a 3D scene.",
    }
}

/// `view_3d` false asked for on a 3D map.
fn flat_view_in_3d() -> ViewError {
    ViewError {
        code: "space_unsupported",
        path: "ops[0].controls.view_3d",
        expected: "true for a 3D scene".into(),
        got: "false".into(),
        hint: "3D scenes always edit in the 3D viewport.",
    }
}

/// The view history refuses a tool and a `view_3d` that contradict each other without knowing
/// the map's space, and suggests the 2D way out. A 3D map refuses the 2D half of the pair, as it
/// does when that is sent alone.
fn contradiction_in_3d(refused: ViewError) -> ViewError {
    match (refused.code, refused.path) {
        ("invalid_view_batch", "ops[0].controls.tool") => tile_tool_in_3d(refused.got),
        ("invalid_view_batch", "ops[0].controls.view_3d") => flat_view_in_3d(),
        _ => refused,
    }
}

fn tab_switch_busy_error() -> ViewError {
    ViewError {
        code: "document_busy",
        path: "ops",
        expected: "an idle Studio editing workspace".into(),
        got: "Studio is playing or editing a map".into(),
        hint: "Stop Play and finish the current gesture before switching tabs.",
    }
}

#[cfg(not(target_family = "wasm"))]
impl StudioState {
    /// The session already checked the connection's lease, scene revision and
    /// gesture against this origin. Do not change focus or use Studio's actor.
    pub(crate) fn lend_view(
        &mut self,
        origin: u64,
        edit: Option<engine_mcp::embed::ViewEdit<'_>>,
    ) -> Result<engine_mcp::embed::LentView<'_>, ViewError> {
        let missing_origin = || ViewError {
            code: "viewport_unavailable",
            path: "origin",
            expected: "the shared map still open".into(),
            got: origin.to_string(),
            hint: "Reconnect to the map Studio is sharing.",
        };
        if self.undo.origin() == origin {
            // A backstop, as on tab activation: eyes and locks index this list's layers.
            self.sync_layers();
            self.follow_game_projection();
            let (status, tab_return) = if let Some(edit) = edit {
                let allow_execution = edit.allow_execution;
                let (s, tr) =
                    self.apply_desktop(edit.request(self.view.logical), allow_execution, None)?;
                (s, tr.map(Into::into))
            } else {
                (self.view_status()?, None)
            };
            if self.undo.origin() == origin {
                return Ok(engine_mcp::embed::LentView {
                    document: &self.doc,
                    game_projection: self.game_projection(),
                    history: &self.view.history,
                    status,
                    logical_center: self.view.logical,
                    display_center: self.view.camera.center_world,
                    shake: self.camera_shake(),
                    zoom: self.view.camera.scale(),
                    scale: self.view.camera.effective_px_scale(),
                    playing: self.pie.is_some(),
                    layers: Some(self.view.lent_layers()),
                    tab_return,
                });
            }
            let tab = self
                .parked_maps
                .values()
                .find(|tab| tab.undo.origin() == origin)
                .ok_or_else(missing_origin)?;
            return Ok(engine_mcp::embed::LentView {
                document: &tab.doc,
                game_projection: tab.doc.game_projection().unwrap_or_default(),
                history: &tab.view.history,
                status,
                logical_center: tab.view.logical,
                display_center: tab.view.camera.center_world,
                shake: Vec2::ZERO,
                zoom: tab.view.camera.scale(),
                scale: tab.view.camera.effective_px_scale(),
                playing: false,
                layers: Some(tab.view.lent_layers()),
                tab_return,
            });
        }
        // Eyes and locks of a parked map index its own layer list too.
        self.sync_parked_layers(origin);
        let activates_parked = if let Some(edit) = &edit {
            let tab = self
                .parked_maps
                .values_mut()
                .find(|tab| tab.undo.origin() == origin)
                .ok_or_else(missing_origin)?;
            tab.view.history.activates_tab(edit.ops)
        } else {
            false
        };
        if activates_parked && let Some(edit) = edit {
            if self.studio_busy_for_tab_switch() {
                return Err(tab_switch_busy_error());
            }
            // Read before the tab is borrowed: panels show what the target map's space has.
            let space = self
                .parked_maps
                .values()
                .find(|tab| tab.undo.origin() == origin)
                .map(|tab| document_space(&tab.doc))
                .ok_or_else(missing_origin)?;
            let mut base_controls = self.controls_in(space);
            let (target_rel, current, projection, proposed) = {
                let (rel_key, tab) = self
                    .parked_maps
                    .iter_mut()
                    .find(|(_, tab)| tab.undo.origin() == origin)
                    .ok_or_else(missing_origin)?;
                let projection = tab.doc.game_projection().unwrap_or_default();
                tab.view.follow(projection, Vec2::ZERO)?;
                base_controls.active_tab = false;
                base_controls.grid = tab.view.camera.show_grid;
                base_controls.collision = tab.view.camera.show_collision;
                base_controls.bounds = tab.view.camera.show_bounds;
                base_controls.camera_frame = tab.view.camera.show_camera_frame;
                base_controls.zoom = super::workspace::zoom_at(tab.view.camera.zoom_index);
                base_controls.hidden_layers = tab.view.layers.hidden;
                base_controls.locked_layers = tab.view.layers.locked;
                base_controls.view_3d = tab.view.view_3d
                    || document_space(&tab.doc) == engine_scene::document::Space::ThreeD;
                if base_controls.view_3d {
                    if matches!(
                        base_controls.tool,
                        engine_scene::viewport::studio::Tool::Brush
                            | engine_scene::viewport::studio::Tool::Eraser
                            | engine_scene::viewport::studio::Tool::Fill
                    ) {
                        base_controls.tool = engine_scene::viewport::studio::Tool::Select;
                    }
                } else if matches!(
                    base_controls.tool,
                    engine_scene::viewport::studio::Tool::Rotate
                        | engine_scene::viewport::studio::Tool::Scale
                ) {
                    base_controls.tool = engine_scene::viewport::studio::Tool::Select;
                }
                let proposed = tab.view.history.execute_hosted(
                    ViewRequest {
                        dry_run: true,
                        ..edit.request(tab.view.logical)
                    },
                    &self.registry,
                    &self.prefabs,
                    base_controls,
                    edit.allow_execution,
                )?;
                (rel_key.clone(), base_controls, projection, proposed)
            };
            self.preflight_tab_target(
                &crate::project_files::OpenTabKind::MapScene {
                    rel_path: target_rel.clone(),
                },
                false,
            )?;
            if edit.dry_run {
                let tab = self
                    .parked_maps
                    .get(&target_rel)
                    .ok_or_else(missing_origin)?;
                return Ok(engine_mcp::embed::LentView {
                    document: &tab.doc,
                    game_projection: projection,
                    history: &tab.view.history,
                    status: proposed,
                    logical_center: tab.view.logical,
                    display_center: tab.view.camera.center_world,
                    shake: Vec2::ZERO,
                    zoom: tab.view.camera.scale(),
                    scale: tab.view.camera.effective_px_scale(),
                    playing: false,
                    layers: Some(tab.view.lent_layers()),
                    tab_return: None,
                });
            }
            let outgoing_map = self.current_map_path();
            if !self.files.open_tabs.iter().any(|t| {
                matches!(
                    t,
                    crate::project_files::OpenTabKind::MapScene { rel_path }
                        if *rel_path == outgoing_map
                )
            }) {
                if !self.files.entries.contains_key(&outgoing_map) {
                    self.files.register_map_entry(&outgoing_map);
                }
                self.files
                    .open_tabs
                    .push(crate::project_files::OpenTabKind::MapScene {
                        rel_path: outgoing_map.clone(),
                    });
            }
            let previous_tab = self
                .files
                .open_tabs
                .get(self.files.active_tab)
                .cloned()
                .unwrap_or(crate::project_files::OpenTabKind::MapScene {
                    rel_path: outgoing_map,
                });
            self.activate_map_document_quiet(&target_rel)
                .map_err(|err| ViewError {
                    code: "studio_tab_switch_failed",
                    path: "ops",
                    expected: "an openable project map tab".into(),
                    got: err.to_string(),
                    hint: "Reopen or upgrade the project in Studio and retry.",
                })?;
            if !self.files.entries.contains_key(&target_rel) {
                self.files.register_map_entry(&target_rel);
            }
            let self_tab = crate::project_files::OpenTabKind::MapScene {
                rel_path: target_rel,
            };
            self.files.open_or_focus_tab(self_tab.clone());
            self.scripts.surface = crate::script_workspace::WorkspaceSurface::Map;
            self.restore_focus_after_stop = false;
            self.follow_game_projection();
            let redo_id = matches!(edit.ops, [ViewportOp::Redo {}])
                .then(|| self.view.history.next_entry_id(false))
                .flatten();
            let mut status = self.view.history.execute_hosted(
                edit.request(self.view.logical),
                &self.registry,
                &self.prefabs,
                current,
                edit.allow_execution,
            )?;
            if let Some(id) = redo_id.or_else(|| self.view.history.next_entry_id(true)) {
                if previous_tab != self_tab {
                    self.view.remember_tab_return(id, previous_tab);
                } else {
                    self.view.tab_returns.remove(&id);
                }
            }
            status.studio_controls = Some(self.controls());
            self.view.display(status, self.camera_shake());
            return Ok(engine_mcp::embed::LentView {
                document: &self.doc,
                game_projection: self.game_projection(),
                history: &self.view.history,
                status,
                logical_center: self.view.logical,
                display_center: self.view.camera.center_world,
                shake: self.camera_shake(),
                zoom: self.view.camera.scale(),
                scale: self.view.camera.effective_px_scale(),
                playing: self.pie.is_some(),
                layers: Some(self.view.lent_layers()),
                tab_return: None,
            });
        }
        let (view, document, parked_sel, game_projection, playing, shake) = {
            let tab = self
                .parked_maps
                .values_mut()
                .find(|tab| tab.undo.origin() == origin)
                .ok_or_else(missing_origin)?;
            let projection = tab.doc.game_projection().unwrap_or_default();
            tab.view.follow(projection, Vec2::ZERO)?;
            let mut sel: Vec<engine_scene::SceneEntityId> =
                tab.secondary_selection.iter().copied().collect();
            if let Some(primary) = tab.selected_entity
                && !sel.contains(&primary)
            {
                sel.push(primary);
            }
            (&mut tab.view, &tab.doc, sel, projection, false, Vec2::ZERO)
        };
        let status = match edit {
            Some(edit) => {
                engine_scene::viewport::check_projection_space(edit.ops, document_space(document))?;
                let camera_ctx = Camera3dHostContext {
                    frame_target: ops_need_frame_selection(edit.ops).then(|| {
                        frame_camera_3d_target(document, &self.registry, &self.prefabs, &parked_sel)
                    }),
                    gesture: None,
                };
                view.apply(
                    edit.request(view.logical),
                    &self.registry,
                    &self.prefabs,
                    shake,
                    camera_ctx,
                )?
            }
            None => view.history.status(view.logical)?,
        };
        Ok(engine_mcp::embed::LentView {
            document,
            game_projection,
            history: &view.history,
            status,
            logical_center: view.logical,
            display_center: view.camera.center_world,
            shake,
            zoom: view.camera.scale(),
            scale: view.camera.effective_px_scale(),
            playing,
            layers: Some(view.lent_layers()),
            tab_return: None,
        })
    }

    pub(crate) fn pan_camera(&mut self, projected_delta: Vec2) {
        match self.camera().projection.logical_center(projected_delta) {
            Ok(delta) => self.focus_camera(self.camera_center() + delta),
            Err(error) => self.last_error_banner = Some(error.to_string()),
        }
    }

    /// One step of the toolbar's zoom: closer or farther in 3D, the next pixel scale in 2D.
    pub(crate) fn step_zoom(&mut self, delta: i32) {
        if self.playing_3d() {
            return;
        }
        if self.view_3d_active() {
            let mut rig = *self.rig_3d();
            rig.dolly(if delta > 0 {
                CAMERA_3D_CLOSER
            } else {
                CAMERA_3D_FARTHER
            });
            self.apply_workspace(&[ViewportOp::SetCamera3d {
                camera: engine_scene::viewport::Camera3dPatch {
                    distance_m: Some(rig.distance_m),
                    ..Default::default()
                },
            }]);
            return;
        }
        let mut camera = self.view.camera.clone();
        camera.step_zoom(delta);
        self.set_workspace(engine_scene::viewport::studio::StudioPatch {
            zoom: Some(super::workspace::zoom_at(camera.zoom_index)),
            ..Default::default()
        });
    }
    pub(crate) fn set_pixels_per_point(&mut self, scale: f32) {
        self.view.camera.pixels_per_point = scale;
    }

    pub(super) fn rename_open_map_tab_returns(&mut self, old: &str, new: &str) {
        for parked in self.parked_maps.values_mut() {
            parked.view.rename_returns(old, new, true);
        }
    }

    #[cfg(test)]
    pub(crate) fn camera_zoom_index_mut(&mut self) -> &mut usize {
        &mut self.view.camera.zoom_index
    }
    #[cfg(test)]
    pub(crate) fn camera_show_grid_mut(&mut self) -> &mut bool {
        &mut self.view.camera.show_grid
    }
    #[cfg(test)]
    pub(crate) fn camera_show_frame_mut(&mut self) -> &mut bool {
        &mut self.view.camera.show_camera_frame
    }
}

impl StudioState {
    pub(super) fn rename_all_tab_returns(&mut self, old: &str, new: &str) {
        self.view.rename_returns(old, new, false);
        for parked in self.parked_maps.values_mut() {
            parked.view.rename_returns(old, new, false);
        }
    }
}

#[test]
fn diagnostics_follow_scene_edits_and_undo_without_moving_the_camera() {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Diagnostics", 32);
    let center = Vec2::new(96., -32.);
    studio.set_camera_center(center).unwrap();
    let scene_revision = studio.undo.revision();
    studio.set_diagnostics(DiagnosticsMode::Panel).unwrap();
    assert_eq!(studio.undo.revision(), scene_revision);
    assert_eq!(studio.camera().center_world, center);
    studio
        .set_scene_property(
            "game_projection",
            Some(serde_json::json!("isometric_2_to_1")),
        )
        .unwrap();
    let diamond = GridProjection::Isometric2to1;
    assert_eq!(studio.camera().center_world, diamond.to_view(center));
    let authored = studio.undo.revision();
    studio.set_projection(GridProjection::Orthogonal).unwrap();
    for (revision, mode) in [(2, DiagnosticsMode::Panel), (3, DiagnosticsMode::Off)] {
        let status = studio
            .apply_viewport(&[ViewportOp::Undo {}], revision, false)
            .unwrap();
        assert_eq!(status.diagnostics_mode, mode);
        assert_eq!(status.projection, diamond);
        assert_eq!(studio.camera().center_world, diamond.to_view(center));
        assert_eq!(studio.camera_center(), center);
        assert_eq!(studio.undo.revision(), authored);
    }
    // The explicit projection change still pins the view across a scene undo.
    studio.undo().unwrap();
    assert_eq!(studio.game_projection(), GridProjection::Orthogonal);
    assert_eq!(studio.camera().projection, diamond);
}

#[test]
fn a_long_session_keeps_every_view_control_past_the_history_limit() {
    use engine_scene::viewport::studio::StudioPatch;
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Long session", 32);
    let start = studio.view_revision();
    for change in 0..4100_u64 {
        let grid = !studio.camera().show_grid;
        studio.set_workspace(StudioPatch {
            grid: Some(grid),
            ..Default::default()
        });
        assert_eq!(studio.last_error_banner, None, "change {change}");
        assert_eq!(studio.camera().show_grid, grid, "change {change}");
    }
    let zoom = studio.camera().zoom_index;
    studio.set_workspace(StudioPatch {
        zoom: Some(engine_scene::viewport::studio::Zoom::Quad),
        ..Default::default()
    });
    assert_eq!(studio.last_error_banner, None);
    assert_ne!(studio.camera().zoom_index, zoom);
    assert_eq!(studio.view_revision(), start + 4101);
    let undone = studio
        .apply_viewport(&[ViewportOp::Undo {}], studio.view_revision(), false)
        .unwrap();
    assert!(undone.can_undo && undone.can_redo);
    assert_eq!(studio.camera().zoom_index, zoom);
}

#[cfg(not(target_family = "wasm"))]
#[test]
fn play_preview_and_redo_check_the_runtime_world_without_consuming_history() {
    let mut studio = StudioState::new_with_sample();
    studio.new_blank_scene("Particle test", 32);
    let spawn = studio.selected_entity.unwrap();
    studio
        .set_scene_property(
            "game_projection",
            Some(serde_json::json!("isometric_2_to_1")),
        )
        .unwrap();
    let play = ViewportOp::Studio {
        controls: engine_scene::viewport::studio::StudioPatch {
            playing: Some(true),
            ..Default::default()
        },
    };
    studio.apply_viewport(&[play], 0, false).unwrap();
    studio
        .apply_viewport(&[ViewportOp::Undo {}], 1, false)
        .unwrap();

    // A valid authored path with no image fails only when preparing the fork.
    studio
        .set_entity_property(
            spawn,
            engine_scene::particles::COMPONENT,
            "image",
            serde_json::json!("particles/missing.png"),
            None,
        )
        .unwrap();
    let before = studio.view_status().unwrap();
    let revision = studio.undo.revision();
    assert!(before.can_redo);
    for op in [play, ViewportOp::Redo {}] {
        let preview = studio
            .apply_viewport(&[op], before.revision, true)
            .unwrap_err();
        assert_eq!(preview.code, "studio_play_failed");
        assert!(
            preview.got.contains("Cannot use particle image"),
            "{preview}"
        );
        assert_eq!(studio.view_status().unwrap(), before);
        assert!(studio.pie.is_none());
        let error = studio
            .apply_viewport(&[op], before.revision, false)
            .unwrap_err();
        assert_eq!(error.to_string(), preview.to_string());
        assert_eq!(studio.view_status().unwrap(), before);
        assert_eq!(studio.undo.revision(), revision);
        assert!(studio.pie.is_none());
    }
    studio.undo().unwrap();
    studio
        .apply_viewport(&[ViewportOp::Redo {}], before.revision, false)
        .unwrap();
    assert!(studio.pie.is_some());
}
