//! One projection history and one unshaken logical center travel with each map.
//! A snapshot is refreshed on a successful change. It never feeds the next projection.
use super::{GridProjection, StudioState, ViewportCamera};
use engine_scene::viewport::{ViewError, ViewRequest, ViewStatus, Viewport, ViewportOp};
use glam::Vec2;

#[derive(Default)]
pub(super) struct MapView {
    pub(super) camera: ViewportCamera,
    pub(super) logical: Vec2,
    history: Viewport,
}

impl MapView {
    pub(super) fn reset(&mut self) {
        self.history = Viewport::default();
        self.logical = Vec2::ZERO;
        self.camera.projection = GridProjection::default();
        self.camera.center_world = Vec2::ZERO;
    }

    pub(super) fn focus(&mut self, logical: Vec2, shake: Vec2) -> Result<(), ViewError> {
        let status = self.history.status(logical)?;
        self.logical = logical;
        self.display(status, shake);
        Ok(())
    }

    fn apply(
        &mut self,
        request: ViewRequest<'_>,
        registry: &engine_scene::ComponentRegistry,
        prefabs: &engine_scene::PrefabRegistry,
        shake: Vec2,
    ) -> Result<ViewStatus, ViewError> {
        let preview = request.dry_run;
        let status = self.history.execute(request, registry, prefabs)?;
        if !preview {
            self.display(status, shake);
        }
        Ok(status)
    }

    fn display(&mut self, status: ViewStatus, shake: Vec2) {
        self.camera.projection = status.projection;
        self.camera.center_world = status.center_world + shake;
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

    fn camera_shake(&self) -> Vec2 {
        self.pie.as_ref().map_or(Vec2::ZERO, |pie| pie.camera_shake)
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

    /// Revision of this map's transient projection history.
    pub fn view_revision(&self) -> u64 {
        self.view.history.revision()
    }

    /// Current projection and independent view undo/redo availability.
    pub fn view_status(&self) -> Result<ViewStatus, ViewError> {
        self.view.history.status(self.view.logical)
    }

    /// Preview or commit an explicit batch against the active view revision.
    pub fn apply_viewport(
        &mut self,
        ops: &[ViewportOp],
        expected_revision: u64,
        dry_run: bool,
    ) -> Result<ViewStatus, ViewError> {
        if !dry_run {
            #[cfg(not(target_family = "wasm"))]
            self.check_active_lease(None, false)
                .map_err(|error| ViewError {
                    code: "view_lease_required",
                    path: "lease",
                    expected: "Studio write access to this map".into(),
                    got: error.to_string(),
                    hint: "Release the other writer's lease before editing the view.",
                })?;
            if self.undo.has_live_gesture() {
                return Err(ViewError {
                    code: "view_gesture_active",
                    path: "gesture",
                    expected: "no live map gesture".into(),
                    got: "active gesture".into(),
                    hint: "Finish or cancel the gesture before changing projection.",
                });
            }
        }
        self.view.apply(
            ViewRequest {
                ops,
                expected_revision,
                logical_center: self.view.logical,
                actor: engine_scene::actor::STUDIO,
                dry_run,
            },
            &self.registry,
            &self.prefabs,
            self.camera_shake(),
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
}

#[cfg(not(target_family = "wasm"))]
impl StudioState {
    pub(crate) fn pan_camera(&mut self, projected_delta: Vec2) {
        match self.camera().projection.logical_center(projected_delta) {
            Ok(delta) => self.focus_camera(self.camera_center() + delta),
            Err(error) => self.last_error_banner = Some(error.to_string()),
        }
    }

    pub(crate) fn step_zoom(&mut self, delta: i32) {
        self.view.camera.step_zoom(delta);
    }
    pub(crate) fn set_pixels_per_point(&mut self, scale: f32) {
        self.view.camera.pixels_per_point = scale;
    }
    pub(crate) fn camera_zoom_index_mut(&mut self) -> &mut usize {
        &mut self.view.camera.zoom_index
    }
    pub(crate) fn camera_show_grid_mut(&mut self) -> &mut bool {
        &mut self.view.camera.show_grid
    }
    pub(crate) fn camera_show_frame_mut(&mut self) -> &mut bool {
        &mut self.view.camera.show_camera_frame
    }
    pub(crate) fn camera_show_collision_mut(&mut self) -> &mut bool {
        &mut self.view.camera.show_collision
    }
}
