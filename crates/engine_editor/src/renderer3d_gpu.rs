//! Embedded desktop M7 3D GPU preview (`engine_render::Renderer` with `mesh3d`) for Patina Studio's
//! 3D Viewport Stage and `.glb` Model Inspector (`#5507`).
//!
//! Shares Studio's active `wgpu` `(instance, adapter, device, queue)` without creating a second
//! GPU device or touching 2D `WgpuViewportRenderer` / `game_frame`. Every control in
//! [`Renderer3dState`] (resolution `pixel_art` vs `native`, `scale_factor`, `msaa_samples`,
//! `quality`, `gl_quality_cap`, `tonemap`, `shading`, `exposure`, `time_of_day_hours`,
//! `local_lights`, M4 directional shadows, M6 sky dome & analytical height fog, and M7 bloom /
//! 3D-LUT colour grade / vignette) drives the live frame and reports back structured
//! [`Renderer3dRuntimeStatus`] for both Studio UI and MCP `display.studio.viewport.renderer_3d_status`.
#![warn(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss,
    clippy::cast_lossless
)]

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

use engine_assets::{AssetServer, Handle, ImageAsset};
use engine_core::world_space::{self, PixelsPerMeter};
use engine_core::{
    Color, Environment, Resources, ScalingMode, Transform, ViewportConfig, WeatherState, World,
    WorldClock, WorldTime,
};
use engine_mesh::authored_mesh::{AuthoredMesh3d, AuthoredMeshSource3d};
use engine_mesh::gltf_loader::{MAX_GLB_FILE_BYTES, check_glb_file_bytes, load_glb_from_bytes};
use engine_mesh::light3d::{AuthoredLight3d, Light3d, LightKind3d};
use engine_mesh::{
    Camera3d, DirectionalShadowConfig3d, GltfSceneAsset, HeightFogSettings3d, Mesh3d, MeshAsset,
    Projection3d, RenderResolution3d, ShadingModel3d, ShadowCascadeCount3d, SkyDomeSettings3d,
    SkyMode3d, StandardMaterial3d, box_mesh, plane, uv_sphere,
};
use engine_render::mesh3d::{
    DirectionalShadowSettings3d, Tonemap3d, extract_mesh3d, spawn_gltf_scene,
    yup_meters_to_ground_light,
};
use engine_render::{
    BloomSettings, DirectionalLight, ExternalTarget, GRADE_LUT_DEFAULT_SIZE, GpuContext,
    GradeSettings, LightSettings, LookQuality, LookSettings, PointLight2d, Renderer, SkyLight,
    SpotLight, VignetteSettings, extract_lighting, extract_look, extract_sprites,
    extract_view_zoom, grade_lut_from_fn, meadow_day_rgb, read_texture_rgba8,
};
use engine_scene::document::Space;
use engine_scene::project_path::confined_join;
use engine_scene::viewport::gizmo3d::{document_space, resolve_entity_transform_3d};
use engine_scene::viewport::{
    Renderer3dQuality, Renderer3dResolution, Renderer3dRuntimeStatus, Renderer3dShading,
    Renderer3dState, Renderer3dTonemap,
};
use glam::{Quat, UVec2, Vec2, Vec3};

use crate::state::{CameraRig3d, StudioState, StudioTheme};

const INTERNAL_PIXEL_ART_SIZE: UVec2 = UVec2::new(320, 180);

/// Lossy `f64 -> f32` helper for finite numbers already clamped to `[lo, hi]` within `f32` range.
#[inline]
#[allow(clippy::cast_possible_truncation)]
fn bounded_f32(v: f64, lo: f64, hi: f64, fallback: f32) -> f32 {
    if !v.is_finite() {
        return fallback;
    }
    let clamped = v.clamp(lo, hi);
    let out = clamped as f32;
    if out.is_finite() { out } else { fallback }
}

#[derive(Clone, PartialEq, Eq)]
struct GlbStamp {
    full_path: PathBuf,
    len: u64,
    modified: Option<SystemTime>,
}

struct CachedGlbScene {
    stamp: GlbStamp,
    scene: GltfSceneAsset,
    min_y: f32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct MaterialCacheKey {
    rgba8: [u8; 4],
    metallic_pct: u8,
    roughness_pct: u8,
    banded: bool,
    emissive: bool,
}

/// Embedded M7 `engine_render::Renderer` preview instance shared by Studio's 3D Viewport Stage and
/// `.glb` Model Inspector.
pub struct StudioRenderer3d {
    renderer: Renderer,
    backend_name: &'static str,
    max_texture_dimension_2d: u32,
    assets: AssetServer,
    lut_handle: Handle<ImageAsset>,
    box_mesh: Handle<MeshAsset>,
    plane_mesh: Handle<MeshAsset>,
    sphere_mesh: Handle<MeshAsset>,
    material_cache: BTreeMap<MaterialCacheKey, Handle<StandardMaterial3d>>,
    glb_override_cache: BTreeMap<(u64, bool), Handle<StandardMaterial3d>>,
    glb_cache: BTreeMap<String, CachedGlbScene>,
    target_tex: wgpu::Texture,
    target_view: wgpu::TextureView,
    target_size: [u32; 2],
    egui_tex_id: Option<egui::TextureId>,
}

impl StudioRenderer3d {
    /// Format rendered by `ExternalTarget` and sampled directly as gamma-space RGBA8 by `egui_wgpu`.
    pub const TARGET_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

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
        let backend_name = adapter.get_info().backend.to_str();
        let max_texture_dimension_2d = device.limits().max_texture_dimension_2d;
        let clamped_size = clamp_external_size(max_texture_dimension_2d, width, height);
        let target_tex = create_target_texture(&device, clamped_size[0], clamped_size[1]);
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let egui_tex_id = egui_renderer
            .map(|ui| ui.register_native_texture(&device, &target_view, wgpu::FilterMode::Linear));

        let vp = ViewportConfig {
            internal_size: INTERNAL_PIXEL_ART_SIZE,
            scaling_mode: ScalingMode::Letterbox,
            scene_density: 1,
            clear_color: Color::from_rgba8(18, 23, 29, 255),
            ..ViewportConfig::default()
        };
        let gpu = GpuContext {
            instance,
            adapter,
            device,
            queue,
        };
        let renderer = Renderer::new(gpu, None, &vp);

        let mut assets = AssetServer::new("");
        let lut_handle = assets.insert(grade_lut_from_fn(GRADE_LUT_DEFAULT_SIZE, meadow_day_rgb));
        let box_mesh = assets.insert(box_mesh(Vec3::ONE));
        let plane_mesh = assets.insert(plane(Vec2::ONE));
        let sphere_mesh = assets.insert(uv_sphere(0.5, 24, 16));

        Self {
            renderer,
            backend_name,
            max_texture_dimension_2d,
            assets,
            lut_handle,
            box_mesh,
            plane_mesh,
            sphere_mesh,
            material_cache: BTreeMap::new(),
            glb_override_cache: BTreeMap::new(),
            glb_cache: BTreeMap::new(),
            target_tex,
            target_view,
            target_size: clamped_size,
            egui_tex_id,
        }
    }

    /// Registered `egui::TextureId`, when attached to an `egui_wgpu::Renderer`.
    #[inline]
    pub const fn egui_texture_id(&self) -> Option<egui::TextureId> {
        self.egui_tex_id
    }

    /// Active offscreen external target dimensions `[width, height]` in physical pixels.
    #[inline]
    pub const fn target_size(&self) -> [u32; 2] {
        self.target_size
    }

    /// Reads back the latest rendered `Rgba8Unorm` frame from the GPU (`width * height * 4` bytes).
    pub fn readback_rgba8(&self) -> Result<Vec<u8>, String> {
        read_texture_rgba8(self.renderer.gpu(), &self.target_tex).map_err(|e| e.to_string())
    }

    /// Resizes the external target texture when the 3D panel dimensions change.
    pub fn ensure_size(
        &mut self,
        egui_renderer: Option<&mut egui_wgpu::Renderer>,
        width: u32,
        height: u32,
    ) {
        let next = clamp_external_size(self.max_texture_dimension_2d, width, height);
        if next == self.target_size {
            return;
        }
        let device = &self.renderer.gpu().device;
        self.target_tex = create_target_texture(device, next[0], next[1]);
        self.target_view = self
            .target_tex
            .create_view(&wgpu::TextureViewDescriptor::default());
        self.target_size = next;
        if let (Some(ui), Some(id)) = (egui_renderer, self.egui_tex_id) {
            ui.update_egui_texture_from_wgpu_texture(
                device,
                &self.target_view,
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
        requested_output_px: [u32; 2],
        glb_override: Option<(&str, CameraRig3d)>,
    ) -> Renderer3dRuntimeStatus {
        self.ensure_size(
            egui_renderer,
            requested_output_px[0],
            requested_output_px[1],
        );

        let settings = studio.renderer_3d();
        let clear = match studio.theme {
            StudioTheme::PatinaDark => Color::from_rgba8(18, 23, 29, 255),
            StudioTheme::PatinaLight => Color::from_rgba8(226, 224, 216, 255),
        };
        let vp = ViewportConfig {
            internal_size: INTERNAL_PIXEL_ART_SIZE,
            scaling_mode: ScalingMode::Letterbox,
            scene_density: 1,
            clear_color: clear,
            ..ViewportConfig::default()
        };

        let mut world = World::new();

        let (rig, surface_label) = match glb_override {
            Some((_, preview_rig)) => (preview_rig, "glb_inspector"),
            None => (*studio.rig_3d(), "viewport_3d"),
        };

        // 1. Active 3D camera (`PixelArtSceneTarget` vs `Native { scale_factor, msaa_samples }`).
        let scale_f32 = bounded_f32(settings.scale_factor, 0.25, 2.0, 1.0);
        let requested_msaa = if settings.msaa_samples == 4 { 4 } else { 1 };
        let resolution = match settings.resolution {
            Renderer3dResolution::PixelArt => RenderResolution3d::PixelArtSceneTarget,
            Renderer3dResolution::Native => RenderResolution3d::Native {
                scale_factor: scale_f32,
                msaa_samples: requested_msaa,
            },
        };
        let cam_pose = rig.pose();
        let cam_tf = Transform {
            position: Vec3::new(
                bounded_f32(cam_pose.position_m[0], -100_000.0, 100_000.0, 0.0),
                bounded_f32(cam_pose.position_m[1], -100_000.0, 100_000.0, 4.0),
                bounded_f32(cam_pose.position_m[2], -100_000.0, 100_000.0, 10.0),
            ),
            rotation: Quat::from_xyzw(
                bounded_f32(cam_pose.rotation_xyzw[0], -2.0, 2.0, 0.0),
                bounded_f32(cam_pose.rotation_xyzw[1], -2.0, 2.0, 0.0),
                bounded_f32(cam_pose.rotation_xyzw[2], -2.0, 2.0, 0.0),
                bounded_f32(cam_pose.rotation_xyzw[3], -2.0, 2.0, 1.0),
            )
            .normalize(),
            scale: Vec3::ONE,
        };
        let near = bounded_f32(rig.near_m, 0.005, 100.0, 0.05);
        let far = bounded_f32(rig.far_m, f64::from(near) + 1.0, 100_000.0, 2_000.0);
        let cam3d = Camera3d {
            resolution,
            projection: Projection3d::Perspective {
                fov_y_radians: bounded_f32(rig.fov_y_rad, 0.1, 2.8, std::f32::consts::FRAC_PI_4),
                near,
                far,
            },
            sky_mode: SkyMode3d::SolidColor(clear),
            exposure: bounded_f32(settings.exposure, 0.0001, 64.0, 1.0),
            ..Camera3d::default()
        };
        world.spawn((cam3d, cam_tf));

        // 2. Scene / `.glb` geometry & authored lights.
        let mut has_authored_dir_light = false;
        let mut has_authored_local_light = false;
        if let Some((rel_path, _)) = glb_override {
            self.populate_glb_preview_world(&mut world, studio, rel_path, settings.shading);
        } else {
            let (dir_found, local_found) = self.populate_scene_stage_world(
                &mut world,
                studio,
                settings.shading,
                settings.shadows,
                settings.local_lights,
                bounded_f32(settings.local_light_intensity, 0.0, 16.0, 1.0),
            );
            has_authored_dir_light = dir_found;
            has_authored_local_light = local_found;
        }

        // 3. Diurnal sun/moon + SkyLight + optional local fill light when none authored.
        let sky_light = spawn_diurnal_lights(
            &mut world,
            &settings,
            Vec3::new(
                bounded_f32(rig.focus_m[0], -10_000.0, 10_000.0, 0.0),
                bounded_f32(rig.focus_m[1], -10_000.0, 10_000.0, 0.0),
                bounded_f32(rig.focus_m[2], -10_000.0, 10_000.0, 0.0),
            ),
            !has_authored_dir_light,
            !has_authored_local_light,
        );

        // 4. Simulation & M4/M6/M7 resources.
        let mut res = Resources::new();
        res.insert(vp);
        res.insert(map_tonemap(settings.tonemap));
        res.insert(sky_light);

        let clock = WorldClock::new(WorldTime::from_hour(
            0,
            settings.time_of_day_hours.clamp(0.0, 24.0),
        ));
        let mut weather = WeatherState::CLEAR;
        weather.fog_density = bounded_f32(settings.fog_density, 0.0, 1.0, 0.0);
        weather.cloud_cover = bounded_f32(settings.cloud_cover, 0.0, 1.0, 0.0);
        res.insert(Environment::new(clock.snapshot(), weather));

        if settings.shadows {
            let cascades = if settings.shadow_cascades == 1 {
                ShadowCascadeCount3d::One
            } else {
                ShadowCascadeCount3d::Two
            };
            res.insert(DirectionalShadowSettings3d {
                enabled: true,
                config: DirectionalShadowConfig3d {
                    cascades,
                    cascade_resolution: settings.shadow_resolution.clamp(256, 2048),
                    max_distance: bounded_f32(settings.shadow_max_distance_m, 1.0, 10_000.0, 48.0),
                    pcf_3x3: settings.shadow_pcf_3x3,
                    ..DirectionalShadowConfig3d::default()
                },
            });
        } else {
            res.insert(DirectionalShadowSettings3d::disabled());
        }

        if settings.sky_dome {
            res.insert(
                SkyDomeSettings3d::default()
                    .with_sun_disc_intensity(bounded_f32(
                        settings.sky_sun_disc_intensity,
                        0.0,
                        64.0,
                        3.2,
                    ))
                    .with_star_intensity(bounded_f32(settings.sky_star_intensity, 0.0, 16.0, 0.85)),
            );
        }

        if settings.height_fog {
            res.insert(HeightFogSettings3d {
                enabled: true,
                max_extinction: bounded_f32(settings.fog_max_extinction, 0.0, 10.0, 0.045),
                height_falloff_per_m: bounded_f32(
                    settings.fog_height_falloff_per_m,
                    0.0,
                    50.0,
                    0.18,
                ),
                start_distance_m: bounded_f32(settings.fog_start_distance_m, 0.0, 10_000.0, 1.5),
                max_opacity: bounded_f32(settings.fog_max_opacity, 0.0, 1.0, 0.95),
                ..HeightFogSettings3d::default()
            });
        }

        let look = LookSettings {
            quality: map_quality(settings.quality),
            gl_quality_cap: map_quality(settings.gl_quality_cap),
            lights: LightSettings {
                enabled: settings.local_lights,
                intensity: bounded_f32(settings.local_light_intensity, 0.0, 16.0, 1.0),
            },
            bloom: BloomSettings {
                enabled: settings.bloom,
                threshold: bounded_f32(settings.bloom_threshold, 0.0, 4.0, 0.86),
                intensity: bounded_f32(settings.bloom_intensity, 0.0, 8.0, 0.35),
                ..BloomSettings::default()
            },
            grade: GradeSettings {
                enabled: settings.grade,
                lut: Some(self.lut_handle.clone()),
                strength: bounded_f32(settings.grade_strength, 0.0, 1.0, 1.0),
                ..GradeSettings::default()
            },
            vignette: VignetteSettings {
                enabled: settings.vignette,
                edge_opacity: bounded_f32(settings.vignette_opacity, 0.0, 1.0, 0.35),
                ..VignetteSettings::default()
            },
            ..LookSettings::default()
        };
        res.insert(look);

        // Temporarily lend `self.assets` into `Resources` for extraction + render, then reclaim it.
        let assets = std::mem::replace(&mut self.assets, AssetServer::new(""));
        res.insert(assets);

        let mut render_world = Resources::new();
        extract_look(&world, &res, &mut render_world);
        extract_lighting(&world, &res, &mut render_world);
        extract_sprites(&world, &res, &mut render_world);
        extract_view_zoom(&world, &res, &mut render_world);
        extract_mesh3d(&world, &res, &mut render_world);

        let target_size = UVec2::new(self.target_size[0], self.target_size[1]);
        let frame_stats = self.renderer.render_to_external(
            &render_world,
            &res,
            &ExternalTarget {
                view: self.target_view.clone(),
                size: target_size,
                format: Self::TARGET_FORMAT,
            },
        );

        self.assets = res
            .remove::<AssetServer>()
            .unwrap_or_else(|| AssetServer::new(""));

        let mesh_stats = self.renderer.mesh3d_stats();
        let look_stats = self.renderer.look_stats();
        let msaa4 = self.renderer.msaa4_support();
        let is_native = settings.resolution == Renderer3dResolution::Native;
        let effective_msaa = if frame_stats.native_target_error.is_some() {
            0
        } else if is_native {
            mesh_stats.msaa_samples.max(1)
        } else {
            1
        };

        Renderer3dRuntimeStatus {
            active: frame_stats.rendered,
            surface: Some(surface_label),
            backend: Some(self.backend_name),
            output_size_px: [frame_stats.output_size.x, frame_stats.output_size.y],
            logical_size_px: [frame_stats.logical_size.x, frame_stats.logical_size.y],
            native_size_px: [mesh_stats.native_size.x, mesh_stats.native_size.y],
            native_resampled: mesh_stats.native_resampled,
            requested_scale: if is_native { scale_f32 } else { 1.0 },
            requested_msaa_samples: if is_native { requested_msaa } else { 1 },
            effective_msaa_samples: effective_msaa,
            msaa4_color_resolve: msaa4.color_resolve,
            msaa4_depth: msaa4.depth,
            msaa_fallback: mesh_stats.msaa_fallback,
            native_target_error: frame_stats.native_target_error.map(|e| e.code),
            max_texture_dimension_2d: self.max_texture_dimension_2d,
            drawn_submeshes: mesh_stats.drawn_submeshes,
            culled_submeshes: mesh_stats.culled_submeshes,
            draw_calls: frame_stats.draw_calls.saturating_add(mesh_stats.draw_calls),
            shadow_passes: mesh_stats.shadow_passes,
            shadow_atlas_bytes: mesh_stats.shadow_atlas_bytes,
            sky_drawn: mesh_stats.sky_drawn,
            active_fog_density: mesh_stats.active_fog_density,
            bloom_active: look_stats.bloom_levels > 0,
            bloom_levels: look_stats.bloom_levels,
            grade_active: look_stats.graded,
            vignette_active: look_stats.post_target_used
                && settings.vignette
                && settings.vignette_opacity > 0.0,
        }
    }

    /// Evaluates [`RenderResolution3d::Native`] directly against an explicit `ExternalTarget`
    /// texture (used by GPU tests to verify oversized `native_target_too_large` refusal without
    /// clamping the external target first).
    pub fn render_studio_3d_into_external(
        &mut self,
        studio: &StudioState,
        external: &ExternalTarget,
    ) -> Renderer3dRuntimeStatus {
        let settings = studio.renderer_3d();
        let vp = ViewportConfig {
            internal_size: INTERNAL_PIXEL_ART_SIZE,
            scaling_mode: ScalingMode::Letterbox,
            scene_density: 1,
            clear_color: Color::from_rgba8(18, 23, 29, 255),
            ..ViewportConfig::default()
        };
        let scale_f32 = bounded_f32(settings.scale_factor, 0.25, 2.0, 1.0);
        let requested_msaa = if settings.msaa_samples == 4 { 4 } else { 1 };
        let resolution = match settings.resolution {
            Renderer3dResolution::PixelArt => RenderResolution3d::PixelArtSceneTarget,
            Renderer3dResolution::Native => RenderResolution3d::Native {
                scale_factor: scale_f32,
                msaa_samples: requested_msaa,
            },
        };
        let mut world = World::new();
        world.spawn((
            Camera3d {
                resolution,
                ..Camera3d::default()
            },
            Transform::from_xyz(0.0, 2.0, 6.0),
        ));
        let mut res = Resources::new();
        res.insert(vp);
        res.insert(map_tonemap(settings.tonemap));
        let assets = std::mem::replace(&mut self.assets, AssetServer::new(""));
        res.insert(assets);

        let mut render_world = Resources::new();
        extract_look(&world, &res, &mut render_world);
        extract_lighting(&world, &res, &mut render_world);
        extract_sprites(&world, &res, &mut render_world);
        extract_view_zoom(&world, &res, &mut render_world);
        extract_mesh3d(&world, &res, &mut render_world);

        let frame_stats = self
            .renderer
            .render_to_external(&render_world, &res, external);
        self.assets = res
            .remove::<AssetServer>()
            .unwrap_or_else(|| AssetServer::new(""));
        let mesh_stats = self.renderer.mesh3d_stats();
        let msaa4 = self.renderer.msaa4_support();
        let is_native = settings.resolution == Renderer3dResolution::Native;
        Renderer3dRuntimeStatus {
            active: frame_stats.rendered,
            surface: Some("external"),
            backend: Some(self.backend_name),
            output_size_px: [external.size.x, external.size.y],
            logical_size_px: [frame_stats.logical_size.x, frame_stats.logical_size.y],
            native_size_px: [mesh_stats.native_size.x, mesh_stats.native_size.y],
            native_resampled: mesh_stats.native_resampled,
            requested_scale: if is_native { scale_f32 } else { 1.0 },
            requested_msaa_samples: if is_native { requested_msaa } else { 1 },
            effective_msaa_samples: if frame_stats.native_target_error.is_some() {
                0
            } else {
                mesh_stats.msaa_samples
            },
            msaa4_color_resolve: msaa4.color_resolve,
            msaa4_depth: msaa4.depth,
            msaa_fallback: mesh_stats.msaa_fallback,
            native_target_error: frame_stats.native_target_error.map(|e| e.code),
            max_texture_dimension_2d: self.max_texture_dimension_2d,
            drawn_submeshes: mesh_stats.drawn_submeshes,
            culled_submeshes: mesh_stats.culled_submeshes,
            draw_calls: frame_stats.draw_calls.saturating_add(mesh_stats.draw_calls),
            shadow_passes: mesh_stats.shadow_passes,
            shadow_atlas_bytes: mesh_stats.shadow_atlas_bytes,
            sky_drawn: mesh_stats.sky_drawn,
            active_fog_density: mesh_stats.active_fog_density,
            bloom_active: false,
            bloom_levels: 0,
            grade_active: false,
            vignette_active: false,
        }
    }

    /// Reference to the underlying [`Renderer`] for tests inspecting `GpuContext` limits.
    pub fn inner_renderer(&self) -> &Renderer {
        &self.renderer
    }

    fn cached_material(
        &mut self,
        rgba8: [u8; 4],
        metallic_pct: u8,
        roughness_pct: u8,
        shading: Renderer3dShading,
        emissive: bool,
    ) -> Handle<StandardMaterial3d> {
        let banded = shading == Renderer3dShading::StylizedBanded;
        let key = MaterialCacheKey {
            rgba8,
            metallic_pct,
            roughness_pct,
            banded,
            emissive,
        };
        if let Some(existing) = self.material_cache.get(&key) {
            return existing.clone();
        }
        let base_color = Color::from_rgba8(rgba8[0], rgba8[1], rgba8[2], rgba8[3]);
        let mut mat = make_surface_material(
            base_color,
            f32::from(metallic_pct) / 100.0,
            f32::from(roughness_pct) / 100.0,
            shading,
        );
        if emissive {
            mat.emissive = Color::from_rgba8(255, 220, 150, 255);
            mat.emissive_intensity = 2.4;
        }
        let handle = self.assets.insert(mat);
        self.material_cache.insert(key, handle.clone());
        handle
    }

    fn populate_glb_preview_world(
        &mut self,
        world: &mut World,
        studio: &StudioState,
        rel_path: &str,
        shading_override: Renderer3dShading,
    ) {
        let project_root = resolve_project_root(studio);
        let Some((scene, min_y)) = self.load_or_get_cached_glb(&project_root, rel_path) else {
            return;
        };
        let spawned = spawn_gltf_scene(world, &scene, Transform::default());
        apply_shading_override_to_spawned(
            world,
            &mut self.assets,
            &mut self.glb_override_cache,
            &spawned.mesh_entities,
            shading_override,
            Color::WHITE,
            true,
            true,
        );

        // Reference shadow-receiving ground plinth beneath the `.glb` asset's lowest point.
        let floor_mat = self.cached_material([62, 70, 78, 255], 5, 88, shading_override, false);
        let mut floor_mesh = Mesh3d::single(self.plane_mesh.clone(), floor_mat);
        floor_mesh.cast_shadows = false;
        floor_mesh.receive_shadows = true;
        world.spawn((
            Transform {
                position: Vec3::new(0.0, min_y - 0.02, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(24.0, 1.0, 24.0),
            },
            floor_mesh,
        ));
    }

    fn populate_scene_stage_world(
        &mut self,
        world: &mut World,
        studio: &StudioState,
        shading_override: Renderer3dShading,
        shadows_enabled: bool,
        local_lights_enabled: bool,
        local_light_scale: f32,
    ) -> (bool, bool) {
        let space = document_space(&studio.doc);
        let project_root = resolve_project_root(studio);

        // Shadow-receiving ground plane so directional shadows, local lights, and height fog
        // have an immediate, tangible reference surface in Studio's 3D Viewport Stage.
        let ground_mat = self.cached_material([58, 68, 64, 255], 4, 90, shading_override, false);
        let mut ground = Mesh3d::single(self.plane_mesh.clone(), ground_mat);
        ground.cast_shadows = false;
        ground.receive_shadows = true;
        world.spawn((
            Transform {
                position: Vec3::new(0.0, -0.01, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::new(40.0, 1.0, 40.0),
            },
            ground,
        ));

        // Subtle HDR emissive calibration beacon near the origin so M7 bloom has an explicit
        // >1.0 HDR highlight even on matte scenes.
        let beacon_mat = self.cached_material([245, 210, 145, 255], 20, 35, shading_override, true);
        world.spawn((
            Transform {
                position: Vec3::new(0.0, 0.14, 0.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::splat(0.28),
            },
            Mesh3d::single(self.sphere_mesh.clone(), beacon_mat),
        ));

        let mut saw_dir_light = false;
        let mut saw_local_light = false;
        let ppm = PixelsPerMeter::DEFAULT;

        for (&id, rec) in &studio.doc.entities {
            let Some(t) = resolve_entity_transform_3d(
                &studio.doc,
                &studio.registry,
                &studio.prefabs,
                space,
                id,
            ) else {
                continue;
            };
            let pos = Vec3::new(
                bounded_f32(t.position_m.x, -10_000.0, 10_000.0, 0.0),
                bounded_f32(
                    if space == Space::TwoD && t.position_m.y.abs() < 1e-4 {
                        0.5 * t.scale.y.abs().clamp(0.2, 500.0)
                    } else {
                        t.position_m.y
                    },
                    -10_000.0,
                    10_000.0,
                    0.5,
                ),
                bounded_f32(t.position_m.z, -10_000.0, 10_000.0, 0.0),
            );
            let rot = Quat::from_xyzw(
                bounded_f32(t.rotation_xyzw[0], -2.0, 2.0, 0.0),
                bounded_f32(t.rotation_xyzw[1], -2.0, 2.0, 0.0),
                bounded_f32(t.rotation_xyzw[2], -2.0, 2.0, 0.0),
                bounded_f32(t.rotation_xyzw[3], -2.0, 2.0, 1.0),
            )
            .normalize();
            let scale = Vec3::new(
                bounded_f32(t.scale.x.abs(), 0.1, 500.0, 1.0),
                bounded_f32(t.scale.y.abs(), 0.1, 500.0, 1.0),
                bounded_f32(t.scale.z.abs(), 0.1, 500.0, 1.0),
            );

            // Spawn authored `engine.light3d` if present on this entity.
            if let Some(raw_light) = rec.components.get(engine_scene::scene3d::LIGHT)
                && let Ok(authored) = serde_json::from_value::<AuthoredLight3d>(raw_light.clone())
                && let Ok(light3d) = Light3d::from_authored(authored)
            {
                let world_dir = (rot * light3d.local_direction()).normalize_or_zero();
                let lin = light3d.linear_rgb();
                match light3d.kind() {
                    LightKind3d::Directional if world_dir.length_squared() > 0.25 => {
                        world.spawn((DirectionalLight {
                            direction: world_space::yup_to_xyh(world_dir),
                            color: lin,
                            intensity: light3d.intensity(),
                            shadows: shadows_enabled && light3d.casts_shadows(),
                        },));
                        saw_dir_light = true;
                    }
                    LightKind3d::Point if local_lights_enabled && local_light_scale > 0.0 => {
                        let (tf_2d, height) = yup_meters_to_ground_light(pos, ppm);
                        let srgb = Color::rgb(
                            engine_mesh::linear_channel_to_srgb(lin.x),
                            engine_mesh::linear_channel_to_srgb(lin.y),
                            engine_mesh::linear_channel_to_srgb(lin.z),
                        );
                        world.spawn((
                            tf_2d,
                            height,
                            PointLight2d::new(srgb, light3d.radius_m() * ppm.as_f32())
                                .with_intensity(light3d.intensity() * local_light_scale),
                        ));
                        saw_local_light = true;
                    }
                    LightKind3d::Spot
                        if local_lights_enabled
                            && local_light_scale > 0.0
                            && world_dir.length_squared() > 0.25 =>
                    {
                        let (tf_2d, height) = yup_meters_to_ground_light(pos, ppm);
                        let srgb = Color::rgb(
                            engine_mesh::linear_channel_to_srgb(lin.x),
                            engine_mesh::linear_channel_to_srgb(lin.y),
                            engine_mesh::linear_channel_to_srgb(lin.z),
                        );
                        let inner_deg = bounded_f32(light3d.authored().inner_deg, 0.0, 180.0, 15.0);
                        let outer_deg =
                            bounded_f32(light3d.authored().outer_deg, 0.01, 180.0, 30.0);
                        world.spawn((
                            tf_2d,
                            height,
                            SpotLight::new(
                                srgb,
                                light3d.radius_m() * ppm.as_f32(),
                                world_space::yup_to_xyh(world_dir),
                            )
                            .with_intensity(light3d.intensity() * local_light_scale)
                            .with_cone(inner_deg, outer_deg),
                        ));
                        saw_local_light = true;
                    }
                    _ => {}
                }
            }

            // Spawn authored `engine.mesh3d` or a clean 3D proxy mesh for the entity.
            let is_selected =
                studio.selected_entity == Some(id) || studio.secondary_selection.contains(&id);
            let default_rgba8 = if is_selected {
                [102, 198, 184, 255]
            } else {
                entity_palette_rgba8(id.0)
            };

            if let Some(raw_mesh) = rec.components.get(engine_scene::scene3d::MESH)
                && let Ok(authored_mesh) =
                    serde_json::from_value::<AuthoredMesh3d>(raw_mesh.clone())
                && authored_mesh.validate().is_ok()
            {
                let tint = Color::rgba(
                    bounded_f32(authored_mesh.tint[0], 0.0, 1.0, 1.0),
                    bounded_f32(authored_mesh.tint[1], 0.0, 1.0, 1.0),
                    bounded_f32(authored_mesh.tint[2], 0.0, 1.0, 1.0),
                    bounded_f32(authored_mesh.tint[3], 0.0, 1.0, 1.0),
                );
                match authored_mesh.source {
                    AuthoredMeshSource3d::Glb => {
                        if let Some((glb_scene, _)) =
                            self.load_or_get_cached_glb(&project_root, &authored_mesh.glb)
                        {
                            let spawned = spawn_gltf_scene(
                                world,
                                &glb_scene,
                                Transform {
                                    position: pos,
                                    rotation: rot,
                                    scale,
                                },
                            );
                            apply_shading_override_to_spawned(
                                world,
                                &mut self.assets,
                                &mut self.glb_override_cache,
                                &spawned.mesh_entities,
                                shading_override,
                                tint,
                                authored_mesh.cast_shadows,
                                authored_mesh.receive_shadows,
                            );
                            continue;
                        }
                    }
                    source => {
                        let mesh_h = match source {
                            AuthoredMeshSource3d::Box | AuthoredMeshSource3d::Glb => {
                                self.box_mesh.clone()
                            }
                            AuthoredMeshSource3d::Plane => self.plane_mesh.clone(),
                            AuthoredMeshSource3d::Sphere => self.sphere_mesh.clone(),
                        };
                        let mat_h =
                            self.cached_material(default_rgba8, 12, 52, shading_override, false);
                        let mut m = Mesh3d::single(mesh_h, mat_h);
                        m.tint = tint;
                        m.cast_shadows = authored_mesh.cast_shadows;
                        m.receive_shadows = authored_mesh.receive_shadows;
                        world.spawn((
                            Transform {
                                position: pos,
                                rotation: rot,
                                scale,
                            },
                            m,
                        ));
                        continue;
                    }
                }
            }

            let mat_h = self.cached_material(default_rgba8, 15, 48, shading_override, false);
            world.spawn((
                Transform {
                    position: pos,
                    rotation: rot,
                    scale,
                },
                Mesh3d::single(self.box_mesh.clone(), mat_h),
            ));
        }

        // If the scene has zero entities at all, spawn one centered 1 m reference cube so
        // creators adjusting M7 renderer controls on an empty canvas still see live shading/shadows.
        if studio.doc.entities.is_empty() {
            let mat_h = self.cached_material([186, 152, 112, 255], 18, 42, shading_override, false);
            world.spawn((
                Transform::from_xyz(0.0, 0.5, 0.0),
                Mesh3d::single(self.box_mesh.clone(), mat_h),
            ));
        }

        (saw_dir_light, saw_local_light)
    }

    fn load_or_get_cached_glb(
        &mut self,
        project_root: &Path,
        rel_path: &str,
    ) -> Option<(GltfSceneAsset, f32)> {
        let trimmed = rel_path.trim();
        if !trimmed.to_ascii_lowercase().ends_with(".glb") {
            return None;
        }
        let full_path = confined_join(project_root, trimmed).ok()?;
        let meta = fs::symlink_metadata(&full_path).ok()?;
        if meta.file_type().is_symlink() || !meta.file_type().is_file() {
            return None;
        }
        check_glb_file_bytes(meta.len()).ok()?;
        let stamp = GlbStamp {
            full_path: full_path.clone(),
            len: meta.len(),
            modified: meta.modified().ok(),
        };
        if let Some(cached) = self.glb_cache.get(trimmed)
            && cached.stamp == stamp
        {
            return Some((cached.scene.clone(), cached.min_y));
        }

        let file = fs::File::open(&full_path).ok()?;
        let open_meta = file.metadata().ok()?;
        if !open_meta.is_file() || !engine_scene::document::same_file(&meta, &open_meta) {
            return None;
        }
        check_glb_file_bytes(open_meta.len()).ok()?;
        let cap_plus_one = MAX_GLB_FILE_BYTES.saturating_add(1);
        let initial_cap = usize::try_from(open_meta.len().min(MAX_GLB_FILE_BYTES)).unwrap_or(0);
        let mut bytes = Vec::with_capacity(initial_cap);
        file.take(cap_plus_one).read_to_end(&mut bytes).ok()?;
        check_glb_file_bytes(u64::try_from(bytes.len()).unwrap_or(u64::MAX)).ok()?;

        let (_, report) =
            engine_mesh::gltf_loader::inspect_authored_glb_with_document(&bytes).ok()?;
        let min_y = report.scene_bounds.as_ref().map_or(0.0, |b| b.min_m[1]);
        let scene = load_glb_from_bytes(&bytes, &mut self.assets).ok()?;

        if self.glb_cache.len() >= 16 {
            self.glb_cache.clear();
        }
        self.glb_cache.insert(
            trimmed.to_owned(),
            CachedGlbScene {
                stamp,
                scene: scene.clone(),
                min_y,
            },
        );
        Some((scene, min_y))
    }
}

fn resolve_project_root(studio: &StudioState) -> PathBuf {
    studio
        .files
        .project_root
        .clone()
        .unwrap_or_else(|| crate::ScriptWorkspaceState::project_root_for_scene(&studio.scene_path))
}

fn clamp_external_size(max_dim: u32, width: u32, height: u32) -> [u32; 2] {
    let cap = max_dim.clamp(64, 4096);
    [width.clamp(64, cap), height.clamp(64, cap)]
}

fn create_target_texture(device: &wgpu::Device, width: u32, height: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("patina_studio_m7_renderer3d_target"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: StudioRenderer3d::TARGET_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

const fn map_quality(q: Renderer3dQuality) -> LookQuality {
    match q {
        Renderer3dQuality::High => LookQuality::High,
        Renderer3dQuality::Medium => LookQuality::Medium,
        Renderer3dQuality::Low => LookQuality::Low,
        Renderer3dQuality::Off => LookQuality::Off,
    }
}

const fn map_tonemap(t: Renderer3dTonemap) -> Tonemap3d {
    match t {
        Renderer3dTonemap::PbrNeutral => Tonemap3d::PbrNeutral,
        Renderer3dTonemap::AcesFitted => Tonemap3d::AcesFitted,
        Renderer3dTonemap::None => Tonemap3d::None,
    }
}

fn make_surface_material(
    base_color: Color,
    metallic: f32,
    roughness: f32,
    shading: Renderer3dShading,
) -> StandardMaterial3d {
    let shading_model = match shading {
        Renderer3dShading::Authored | Renderer3dShading::Pbr => ShadingModel3d::Pbr,
        Renderer3dShading::StylizedBanded => ShadingModel3d::StylizedBanded {
            bands: 3,
            wrap: 0.25,
            rim_strength: 0.22,
        },
    };
    StandardMaterial3d {
        base_color,
        metallic,
        roughness,
        shading_model,
        ..StandardMaterial3d::default()
    }
}

#[allow(clippy::too_many_arguments)]
fn apply_shading_override_to_spawned(
    world: &mut World,
    assets: &mut AssetServer,
    override_cache: &mut BTreeMap<(u64, bool), Handle<StandardMaterial3d>>,
    mesh_entities: &[engine_ecs::Entity],
    shading_override: Renderer3dShading,
    tint: Color,
    cast_shadows: bool,
    receive_shadows: bool,
) {
    for &entity in mesh_entities {
        let updated = {
            let Ok(mesh_ref) = world.get::<&Mesh3d>(entity) else {
                continue;
            };
            let mut next_mesh = (*mesh_ref).clone();
            next_mesh.tint = tint;
            next_mesh.cast_shadows = cast_shadows;
            next_mesh.receive_shadows = receive_shadows;
            if shading_override != Renderer3dShading::Authored {
                let is_banded = shading_override == Renderer3dShading::StylizedBanded;
                let target_model = if is_banded {
                    ShadingModel3d::StylizedBanded {
                        bands: 3,
                        wrap: 0.25,
                        rim_strength: 0.22,
                    }
                } else {
                    ShadingModel3d::Pbr
                };
                let mut overridden = Vec::with_capacity(next_mesh.materials.len());
                for handle in &next_mesh.materials {
                    let cache_key = (handle.id().raw(), is_banded);
                    if let Some(cached) = override_cache.get(&cache_key) {
                        overridden.push(cached.clone());
                    } else if let Some(existing) = assets.get(handle).cloned() {
                        let mut cloned = existing;
                        cloned.shading_model = target_model;
                        let h = assets.insert(cloned);
                        override_cache.insert(cache_key, h.clone());
                        overridden.push(h);
                    } else {
                        overridden.push(handle.clone());
                    }
                }
                next_mesh.materials = overridden;
            }
            next_mesh
        };
        let _ = world.insert_one(entity, updated);
    }
}

fn entity_palette_rgba8(entity_id: u64) -> [u8; 4] {
    const SWATCHES: [[u8; 3]; 6] = [
        [188, 146, 104],
        [116, 162, 146],
        [142, 152, 184],
        [196, 126, 112],
        [156, 174, 118],
        [168, 140, 176],
    ];
    let idx = usize::try_from(entity_id % 6).unwrap_or(0);
    let [r, g, b] = SWATCHES[idx];
    [r, g, b, 255]
}

fn spawn_diurnal_lights(
    world: &mut World,
    settings: &Renderer3dState,
    focus_yup: Vec3,
    spawn_directional: bool,
    spawn_local: bool,
) -> SkyLight {
    // Smooth diurnal solar arc across `0..=24` hours:
    // 06:00 sunrise East (+X), 12:00 high noon (+Y, slight South +Z), 18:00 sunset West (-X),
    // 00:00 cool moonlight from North-West.
    let hours = settings.time_of_day_hours.clamp(0.0, 24.0);
    let phase = (hours - 6.0) / 24.0 * std::f64::consts::TAU;
    let sin_p = libm::sin(phase);
    let cos_p = libm::cos(phase);

    let (dir_yup, sun_color, sun_intensity, sky_light) = if sin_p >= -0.08 {
        let elev = (sin_p + 0.12).clamp(0.08, 1.0);
        let east_west = cos_p;
        let dir = Vec3::new(
            bounded_f32(east_west * 0.85, -1.0, 1.0, 0.3),
            bounded_f32(elev, 0.08, 1.0, 0.75),
            -0.38,
        )
        .normalize();
        let warmth = bounded_f32((1.0 - elev).clamp(0.0, 1.0), 0.0, 1.0, 0.0);
        let sun_col = Vec3::new(1.0, 0.96 - 0.34 * warmth, 0.90 - 0.56 * warmth);
        let sun_int = 0.65 + 0.95 * bounded_f32(elev, 0.0, 1.0, 0.7);
        let sky = SkyLight {
            sky: Vec3::new(
                0.22 + 0.12 * warmth,
                0.36 + 0.10 * (1.0 - warmth),
                0.68 - 0.14 * warmth,
            ),
            ground_bounce: Vec3::new(0.14, 0.12, 0.10),
            intensity: 0.42 + 0.24 * bounded_f32(elev, 0.0, 1.0, 0.5),
        };
        (dir, sun_col, sun_int, sky)
    } else {
        // Night moonlight rig so stars and local lights read crisply.
        let dir = Vec3::new(-0.35, 0.68, -0.45).normalize();
        let moon_col = Vec3::new(0.52, 0.64, 0.92);
        let sky = SkyLight {
            sky: Vec3::new(0.05, 0.08, 0.16),
            ground_bounce: Vec3::new(0.03, 0.03, 0.05),
            intensity: 0.20,
        };
        (dir, moon_col, 0.32, sky)
    };

    if spawn_directional {
        world.spawn((DirectionalLight {
            direction: world_space::yup_to_xyh(dir_yup),
            color: sun_color,
            intensity: sun_intensity,
            shadows: settings.shadows,
        },));
    }

    if spawn_local && settings.local_lights && settings.local_light_intensity > 0.0 {
        let ppm = PixelsPerMeter::DEFAULT;
        let light_pos = focus_yup + Vec3::new(1.8, 1.6, 1.5);
        let (tf_2d, height) = yup_meters_to_ground_light(light_pos, ppm);
        world.spawn((
            tf_2d,
            height,
            PointLight2d::new(Color::from_rgba8(255, 196, 128, 255), 9.0 * ppm.as_f32())
                .with_intensity(bounded_f32(settings.local_light_intensity, 0.0, 16.0, 1.0) * 1.35),
        ));
    }

    sky_light
}
