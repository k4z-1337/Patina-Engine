//! Embedded desktop M7 3D GPU preview (`engine_render::Renderer` with `mesh3d`) for Patina Studio's
//! 3D Viewport Stage and `.glb` Model Inspector (`#5507`, `#5528`).
//!
//! Thin `egui_wgpu` wrapper over [`engine_mcp::renderer3d::PreviewRenderer3d`], ensuring 100%
//! single-codepath render and screenshot parity between Patina Studio (`viewport_3d`,
//! `glb_inspector`, and hosted `viewport {"capture_3d": ...}`) and standalone headless
//! `patina-mcp` (`viewport {"capture_3d": ...}`).
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::path::PathBuf;

use engine_mcp::renderer3d::{
    Capture3dFailure, Capture3dRaw, DARK_CLEAR_RGBA8, LIGHT_CLEAR_RGBA8, PreviewLens3d,
    PreviewRenderer3d, PreviewSceneInputs3d, PreviewTarget3d,
};
use engine_render::{ExternalTarget, Renderer};
use engine_scene::SceneEntityId;
use engine_scene::viewport::Renderer3dRuntimeStatus;

use crate::state::{CameraRig3d, StudioState, StudioTheme};

/// Embedded M7 `engine_render::Renderer` preview instance shared by Studio's 3D Viewport Stage,
/// `.glb` Model Inspector, and Studio-hosted MCP `viewport` `capture_3d`.
pub struct StudioRenderer3d {
    inner: PreviewRenderer3d,
    egui_tex_id: Option<egui::TextureId>,
}

impl StudioRenderer3d {
    /// Format rendered by `ExternalTarget` and sampled directly as gamma-space RGBA8 by `egui_wgpu`.
    pub const TARGET_FORMAT: wgpu::TextureFormat = PreviewRenderer3d::TARGET_FORMAT;

    /// Initializes the embedded M7 3D preview renderer on Studio's existing `wgpu` handles.
    pub fn new(
        instance: wgpu::Instance,
        adapter: wgpu::Adapter,
        device: wgpu::Device,
        queue: wgpu::Queue,
        egui_renderer: Option<&mut egui_wgpu::Renderer>,
        width: u32,
        height: u32,
    ) -> Self {
        let inner = PreviewRenderer3d::new(instance, adapter, device.clone(), queue, width, height);
        let egui_tex_id = egui_renderer.map(|ui| {
            ui.register_native_texture(&device, inner.target_view(), wgpu::FilterMode::Linear)
        });
        Self { inner, egui_tex_id }
    }

    /// Registered `egui::TextureId`, when attached to an `egui_wgpu::Renderer`.
    #[inline]
    #[must_use]
    pub const fn egui_texture_id(&self) -> Option<egui::TextureId> {
        self.egui_tex_id
    }

    /// Active offscreen external target dimensions `[width, height]` in physical pixels.
    #[inline]
    #[must_use]
    pub const fn target_size(&self) -> [u32; 2] {
        self.inner.target_size()
    }

    /// Deterministic inactive status reported when neither `viewport_3d` nor `glb_inspector`
    /// is displayed in the current Studio frame (e.g. 2D canvas, Play mode, or non-3D tab).
    #[inline]
    #[must_use]
    pub fn inactive_status(&self) -> Renderer3dRuntimeStatus {
        self.inner.inactive_status()
    }

    /// Reads back the latest rendered `Rgba8Unorm` frame from the GPU (`width * height * 4` bytes).
    pub fn readback_rgba8(&self) -> Result<Vec<u8>, String> {
        self.inner.readback_rgba8()
    }

    /// Resizes the external target texture when the 3D panel dimensions change.
    pub fn ensure_size(
        &mut self,
        egui_renderer: Option<&mut egui_wgpu::Renderer>,
        width: u32,
        height: u32,
    ) {
        if self.inner.ensure_size(width, height)
            && let (Some(ui), Some(id)) = (egui_renderer, self.egui_tex_id)
        {
            ui.update_egui_texture_from_wgpu_texture(
                &self.inner.inner_renderer().gpu().device,
                self.inner.target_view(),
                wgpu::FilterMode::Linear,
                id,
            );
        }
    }

    /// Renders either the `.glb` Model Inspector preview (`glb_override = Some((rel_path, rig))`)
    /// or Studio's active 3D Viewport Stage (`glb_override = None`) using `studio.renderer_3d()`,
    /// returning the structured [`Renderer3dRuntimeStatus`] for Studio UI and MCP readback.
    pub fn render_studio_3d(
        &mut self,
        egui_renderer: Option<&mut egui_wgpu::Renderer>,
        studio: &StudioState,
        requested_output_px: [impl Into<f64>; 2],
        glb_override: Option<(&str, CameraRig3d)>,
    ) -> Renderer3dRuntimeStatus {
        let project_root = resolve_project_root(studio);
        let out_px = requested_output_px.map(Into::into);
        if glb_override.is_none()
            && engine_scene::viewport::gizmo3d::document_space(&studio.doc)
                == engine_scene::document::Space::ThreeD
            && let Some(pie) = studio.pie.as_ref()
        {
            match self.inner.render_game_world_to_display_target(
                Some(&project_root),
                pie.session.world(),
                out_px,
            ) {
                Ok((status, resized)) => {
                    if resized && let (Some(ui), Some(id)) = (egui_renderer, self.egui_tex_id) {
                        ui.update_egui_texture_from_wgpu_texture(
                            &self.inner.inner_renderer().gpu().device,
                            self.inner.target_view(),
                            wgpu::FilterMode::Linear,
                            id,
                        );
                    }
                    return status;
                }
                Err(err) => {
                    log::error!("3D Play viewport render refused: {err}");
                    return self.inner.inactive_status();
                }
            }
        }
        let settings = studio.renderer_3d();
        let selected = collect_selected(studio);
        let clear_rgba8 = clear_for_theme(studio.theme);
        let (lens, target) = match glb_override {
            Some((rel_path, rig)) => (
                lens_from_rig(rig),
                PreviewTarget3d::GlbInspector { rel_path },
            ),
            None => (
                lens_from_rig(*studio.rig_3d()),
                PreviewTarget3d::ViewportStage {
                    doc: &studio.doc,
                    registry: &studio.registry,
                    prefabs: &studio.prefabs,
                    selected: &selected,
                },
            ),
        };
        let inputs = PreviewSceneInputs3d {
            project_root: &project_root,
            settings: &settings,
            lens,
            clear_rgba8,
            target,
        };
        let (status, resized) = self.inner.render_to_display_target(&inputs, out_px);
        if resized && let (Some(ui), Some(id)) = (egui_renderer, self.egui_tex_id) {
            ui.update_egui_texture_from_wgpu_texture(
                &self.inner.inner_renderer().gpu().device,
                self.inner.target_view(),
                wgpu::FilterMode::Linear,
                id,
            );
        }
        status
    }

    /// Captures a clean `width × height` (`640×360`) RGBA8 3D game frame for `studio` in either
    /// 3D Play mode (`studio.pie`'s live world) or 3D Edit mode (instantiating `studio.doc` into a
    /// temporary world), without disturbing Studio's live `egui` display texture.
    pub fn capture_game_frame_3d(
        &mut self,
        studio: &StudioState,
        width: u32,
        height: u32,
    ) -> Result<engine_debug::RgbaImage, String> {
        let project_root = resolve_project_root(studio);
        if let Some(pie) = studio.pie.as_ref() {
            let (img, _) = self.inner.capture_game_world_rgba8(
                Some(&project_root),
                pie.session.world(),
                [width, height],
                None,
            )?;
            return Ok(img);
        }
        let mut scratch_world = engine_core::World::new();
        studio
            .doc
            .instantiate(&mut scratch_world, &studio.registry, &studio.prefabs)
            .map_err(|e| e.to_string())?;
        let (img, _) = self.inner.capture_game_world_rgba8(
            Some(&project_root),
            &scratch_world,
            [width, height],
            None,
        )?;
        Ok(img)
    }

    /// Captures a PNG screenshot of `studio`'s 3D Viewport Stage or `.glb` Inspector into a
    /// dedicated offscreen capture texture (preserving Studio's live `egui` display texture and
    /// `renderer_3d_runtime_status`).
    pub fn capture_studio_3d_png(
        &mut self,
        studio: &StudioState,
        requested_size_px: [u32; 2],
        crop: Option<[u32; 4]>,
        glb_override: Option<(&str, CameraRig3d)>,
        camera_override: Option<CameraRig3d>,
    ) -> Result<Capture3dRaw, Capture3dFailure> {
        let project_root = resolve_project_root(studio);
        let settings = studio.renderer_3d();
        let selected = collect_selected(studio);
        let clear_rgba8 = clear_for_theme(studio.theme);
        let (lens, target) = match glb_override {
            Some((rel_path, rig)) => (
                lens_from_rig(camera_override.unwrap_or(rig)),
                PreviewTarget3d::GlbInspector { rel_path },
            ),
            None => (
                lens_from_rig(camera_override.unwrap_or(*studio.rig_3d())),
                PreviewTarget3d::ViewportStage {
                    doc: &studio.doc,
                    registry: &studio.registry,
                    prefabs: &studio.prefabs,
                    selected: &selected,
                },
            ),
        };
        let inputs = PreviewSceneInputs3d {
            project_root: &project_root,
            settings: &settings,
            lens,
            clear_rgba8,
            target,
        };
        self.inner
            .capture_scene_png(&inputs, requested_size_px, crop)
    }

    /// Evaluates [`engine_mesh::RenderResolution3d::Native`] directly against an explicit
    /// `ExternalTarget` texture (used by GPU tests to verify oversized `native_target_too_large`
    /// refusal without clamping the external target first).
    pub fn render_studio_3d_into_external(
        &mut self,
        studio: &StudioState,
        external: &ExternalTarget,
    ) -> Renderer3dRuntimeStatus {
        let settings = studio.renderer_3d();
        self.inner.render_minimal_external(&settings, external)
    }

    /// Reference to the underlying [`Renderer`] for tests inspecting `GpuContext` limits/reports.
    #[inline]
    #[must_use]
    pub const fn inner_renderer(&self) -> &Renderer {
        self.inner.inner_renderer()
    }

    /// Reference to the shared [`PreviewRenderer3d`] for cache/eviction tests.
    #[inline]
    #[must_use]
    pub const fn inner_preview(&self) -> &PreviewRenderer3d {
        &self.inner
    }

    /// Mutable reference to the shared [`PreviewRenderer3d`] for fault-injection / panic-recovery tests.
    #[doc(hidden)]
    #[inline]
    pub fn inner_preview_mut(&mut self) -> &mut PreviewRenderer3d {
        &mut self.inner
    }
}

/// Records `status` onto `studio`'s runtime status slot (used by headless/offscreen Studio harnesses).
#[inline]
pub fn record_studio_renderer_3d_status(studio: &mut StudioState, status: Renderer3dRuntimeStatus) {
    studio.renderer_3d_runtime_status = Some(status);
}

fn lens_from_rig(rig: CameraRig3d) -> PreviewLens3d {
    PreviewLens3d {
        camera: rig.state(),
        fov_y_rad: rig.fov_y_rad,
        near_m: rig.near_m,
        far_m: rig.far_m,
    }
}

const fn clear_for_theme(theme: StudioTheme) -> [u8; 4] {
    match theme {
        StudioTheme::PatinaDark => DARK_CLEAR_RGBA8,
        StudioTheme::PatinaLight => LIGHT_CLEAR_RGBA8,
    }
}

fn collect_selected(studio: &StudioState) -> Vec<SceneEntityId> {
    let mut out = Vec::with_capacity(1 + studio.secondary_selection.len());
    if let Some(primary) = studio.selected_entity {
        out.push(primary);
    }
    for &id in &studio.secondary_selection {
        if !out.contains(&id) {
            out.push(id);
        }
    }
    out
}

fn resolve_project_root(studio: &StudioState) -> PathBuf {
    studio
        .files
        .project_root
        .clone()
        .unwrap_or_else(|| crate::ScriptWorkspaceState::project_root_for_scene(&studio.scene_path))
}
