//! Unified end-to-end 2.5D frame orchestrator (`LookSettings2d`, `ActiveLook2d`, `RenderPhase2d`,
//! `LookPasses2d`) achieving `origin/main:engine_render::{look, look_passes, phases}` parity on top
//! of [`engine_gpu`] (`#![forbid(unsafe_code)]`, pointer-width clean, zero GPU allocations when
//! disabled, `+100 km` camera-origin invariant across WebGPU, WebGL2, Vulkan, and OpenGL).

use engine_gpu::{
    ClearColor, FrameEncoder, GpuDevice, GpuError, TextureDesc, TextureFormat, TextureHandle,
    TextureUsage,
};
use serde::{Deserialize, Serialize};

use crate::bloom_post2d::{BloomSettings2d, WorldBloom2dPass};
use crate::composite::{CompositeUpscaler2d, ViewportLayout2d, sub_pixel_shift_2d};
use crate::light_proxy2d::{
    LightingSettings2d, LightingTier2d, SHADOW_BIAS_PX_DEFAULT_2D, srgb_encode_2d,
};
use crate::lighting_25d::{IRect2d, LightGlow2d};
use crate::lit_pass2d::{ExtractedLighting2d, Lit2dPass, LitFrame2d, LitSpriteInput2d};
use crate::look2d::{
    FogSettings2d, FogState2d, Grade2dPass, GradeFrame2d, GradeSettings2d, LookQuality2d,
    VignetteSettings2d, vignette_width_for_zoom_2d,
};
use crate::oblique::ObliqueMeshInput2d;
use crate::particles::{GpuParticleBatch2d, Particle2dPass, ParticleFrame2d};
use crate::post_lights_resolve2d::{
    ExtractedPostLight2d, FOG_FLAT_2D, FOG_NOISE_2D, FOG_OFF_2D, LightInstance2d, PostLights2dPass,
    PostResolve2dPass, PostResolveUniform2d, PostViewUniform2d, build_post_light_instances_2d,
};
use crate::proxy_occlusion2d::{
    OcclusionFrame2d, OcclusionMap2dPass, ProxyCasterInput2d, ProxyMask2dPass, ProxyMaskFrame2d,
    ShadowDirections2d,
};
use crate::shadow2d::{
    InPassShadowResolve2d, Shadow2dPass, ShadowCaster2d, ShadowCasterInput2d, ShadowFrame2d,
    ShadowSettings2d,
};
use crate::ui_pass::{ExtractedUi2d, UiLayer2dPass, UiTarget2d};
use crate::world_space::to_plane_2d;

/// Fixed 10-phase 2D/2.5D frame execution contract (`origin/main:engine_render::phases::RenderPhase` parity).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderPhase2d {
    /// `R8Unorm` shadow/proxy mask pass (`Off` 2D shadows or `ProxyMask` analytic 2.5D mask).
    ShadowMask = 0,
    /// `Rgba8Unorm` + `Depth16Unorm` (`CompareOp::Greater`) directional 2.5D height & group maps.
    Occlusion = 1,
    /// Primary 2D/2.5D scene draw (`Lit2dPass` or unlit world + `(Y + H)` oblique meshes).
    World2d = 2,
    /// Pre-composite unlit particles (`fs_particle` / `fs_particle_graded`) + 3D-LUT `Grade2dPass`.
    LightingAndGrade = 3,
    /// Sub-texel integer or 4-tap sharp-bilinear `SceneTarget` upscale (`CompositeUpscaler2d`).
    Composite = 4,
    /// Native-resolution additive banded `PostLights` (`Off`/`ProxyMask` lights or `Lit` `LightGlow2d` halos).
    PostLights = 5,
    /// World-anchored Dual-Filter Kawase `WorldBloom2dPass` pyramid build (`L0`).
    PostBloom = 6,
    /// Fused native-resolution `PostResolve2dPass` (`bloom_glow` + flat/noise fog + zoom-compensated vignette).
    PostFog = 7,
    /// Scene/screen transitions & overlays (`ScreenTransition2d`).
    ScreenOverlay = 8,
    /// Crisp native-resolution HUD / UI pass.
    Ui = 9,
}

/// Master toggle and global intensity for post-composite 2D lights (`Off`/`ProxyMask`) and
/// `LightGlow2d` halos + local-lamp scale (`Lit`) (`origin/main:engine_render::look::LightSettings` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightSettings2d {
    /// Master enable switch (`false` by default).
    pub enabled: bool,
    /// Global local-light intensity scale (`1.0` default).
    pub intensity: f32,
}

impl Default for LightSettings2d {
    fn default() -> Self {
        Self {
            enabled: false,
            intensity: 1.0,
        }
    }
}

/// Global 2D wind settings driving GPU particle drift and foliage sway (`origin/main` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WindSettings2d {
    /// Wind direction vector in world `(X, Y)` (normalized automatically in `f64`).
    pub direction: [f32; 2],
    /// Wind acceleration strength in world pixels per second² (`0.0` default).
    pub strength: f32,
}

impl Default for WindSettings2d {
    fn default() -> Self {
        Self {
            direction: [1.0, 0.0],
            strength: 0.0,
        }
    }
}

impl WindSettings2d {
    /// Computes effective `[ax, ay]` wind acceleration in world pixels/sec², returning `[0.0, 0.0]`
    /// under `reduced_motion` or non-positive/non-finite `strength`.
    #[must_use]
    pub fn accel_px_per_sec2(&self, reduced_motion: bool) -> [f32; 2] {
        if reduced_motion
            || !self.strength.is_finite()
            || self.strength <= 0.0
            || !self.direction[0].is_finite()
            || !self.direction[1].is_finite()
        {
            return [0.0, 0.0];
        }
        let dx = f64::from(self.direction[0]);
        let dy = f64::from(self.direction[1]);
        let len = dx.hypot(dy);
        if !len.is_finite() || len <= 0.0 {
            return [0.0, 0.0];
        }
        let s = f64::from(self.strength.min(1.0e6));
        #[allow(clippy::cast_possible_truncation)]
        [((dx / len) * s) as f32, ((dy / len) * s) as f32]
    }
}

/// Unified 2D/2.5D Look-stack settings (`origin/main:engine_render::look::LookSettings` parity).
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct LookSettings2d {
    /// Active Look quality cap (`Off`, `Low`, `Medium`, `High`).
    pub quality: LookQuality2d,
    /// 2D drop/projected/contact shadow settings (`LightingTier2d::Off` & contact geometry).
    pub shadows: ShadowSettings2d,
    /// Post-composite 2D lights & local-lamp intensity scale.
    pub lights: LightSettings2d,
    /// World-anchored Dual-Filter Kawase bloom (`LookQuality2d::High`).
    pub bloom: BloomSettings2d,
    /// Scene-resolution 3D-LUT color grading (`LookQuality2d::Low`+).
    pub grade: GradeSettings2d,
    /// World-locked flat or tileable drifting noise fog (`LookQuality2d::Medium`+).
    pub fog: FogSettings2d,
    /// Zoom-compensated rectangular edge vignette (`LookQuality2d::Medium`+).
    pub vignette: VignetteSettings2d,
    /// 2.5D forward PBR / proxy-mask lighting settings.
    pub lighting: LightingSettings2d,
    /// Global wind acceleration settings.
    pub wind: WindSettings2d,
    /// WCAG / accessibility reduced-motion toggle (freezes fog drift, wind, and shadow directions).
    pub reduced_motion: bool,
}

/// Per-frame resolved Look-stack activation flags (`origin/main:engine_render::look::ActiveLook` parity).
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ActiveLook2d {
    /// `true` when `lighting_tier == Off`, `quality >= Low`, and `shadows.is_active()`.
    pub shadows: bool,
    /// `true` when `quality >= Medium`, `lights.enabled`, and `lights.intensity > 0.0`.
    pub lights: bool,
    /// `true` when `quality >= High` and `bloom.is_active()`.
    pub bloom: bool,
    /// `true` when `quality >= Low`, `grade.enabled`, `grade.strength > 0.0`, and a LUT is bound.
    pub grade: bool,
    /// `true` when `quality >= Medium` and `fog.is_active()`.
    pub fog: bool,
    /// `true` when `quality >= Medium`, `vignette.is_active()`, and `vignette.width_px > 0.0`.
    pub vignette: bool,
    /// Effective 2.5D lighting tier after `quality` and `mode_cap` gating.
    pub lighting_tier: LightingTier2d,
    /// `lighting_tier == LightingTier2d::ProxyMask`.
    pub proxy_mask: bool,
    /// `lighting_tier == LightingTier2d::Lit`.
    pub lit: bool,
    /// `lit && grade && lighting.light_grade_bypass > 0.0` (activates `@location(1)` `R8Unorm` `lamp_share` MRT).
    pub light_grade_bypass: bool,
}

impl ActiveLook2d {
    /// Resolves active Look passes from `s` using `s.grade.lut_a.is_some()` for LUT presence.
    #[must_use]
    pub fn resolve(s: &LookSettings2d) -> Self {
        Self::resolve_with_lut(s, s.grade.lut_a.is_some())
    }

    /// Resolves active Look passes from `s` with explicit LUT availability (`has_lut_a`).
    #[must_use]
    pub fn resolve_with_lut(s: &LookSettings2d, has_lut_a: bool) -> Self {
        let q = s.quality;
        let lighting_tier = s.lighting.tier(q);
        let shadows = lighting_tier == LightingTier2d::Off
            && q >= LookQuality2d::Low
            && s.shadows.is_active();
        let proxy_mask = lighting_tier == LightingTier2d::ProxyMask;
        let lit = lighting_tier == LightingTier2d::Lit;
        let lights = q >= LookQuality2d::Medium
            && s.lights.enabled
            && s.lights.intensity.is_finite()
            && s.lights.intensity > 0.0;
        let bloom = s.bloom.is_active_for_quality(q);
        let grade = q >= LookQuality2d::Low
            && s.grade.enabled
            && has_lut_a
            && s.grade.strength.is_finite()
            && s.grade.strength > 0.0;
        let fog = q >= LookQuality2d::Medium && s.fog.is_active();
        let vignette = q >= LookQuality2d::Medium
            && s.vignette.is_active()
            && s.vignette.width_px.is_finite()
            && s.vignette.width_px > 0.0;
        let light_grade_bypass = lit
            && grade
            && s.lighting.light_grade_bypass.is_finite()
            && s.lighting.light_grade_bypass > 0.0;

        Self {
            shadows,
            lights,
            bloom,
            grade,
            fog,
            vignette,
            lighting_tier,
            proxy_mask,
            lit,
            light_grade_bypass,
        }
    }

    /// Returns `true` when at least one post-composite pass (`lights`, `bloom`, `fog`, or `vignette`)
    /// requires the intermediate `post_target` attachment before [`PostResolve2dPass`].
    #[must_use]
    pub const fn needs_post_target(&self) -> bool {
        self.lights || self.bloom || self.fog || self.vignette
    }
}

/// `f64` world-space (`+100 km`-safe) post-composite 2D light input for [`LightingTier2d::Off`] and
/// [`LightingTier2d::ProxyMask`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostLightWorld2d {
    /// `f64` world-space light center `[x, y]` in world pixels.
    pub position_world: [f64; 2],
    /// Falloff radius in world pixels (`> 0`).
    pub radius: f32,
    /// Quantized concentric radial band count (`>= 1`).
    pub bands: u32,
    /// Additive RGB tint `[r, g, b]`.
    pub color: [f32; 3],
}

impl From<ExtractedPostLight2d> for PostLightWorld2d {
    fn from(l: ExtractedPostLight2d) -> Self {
        Self {
            position_world: [f64::from(l.position[0]), f64::from(l.position[1])],
            radius: l.radius,
            bands: l.bands,
            color: l.color,
        }
    }
}

/// 2.5D lighting telemetry emitted per frame by [`LookPasses2d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LightingFrameStats2d {
    /// Effective resolved [`LightingTier2d`].
    pub active_tier: LightingTier2d,
    /// Submitted directional lights.
    pub directional_lights: u32,
    /// Selected shadow-casting directional lights (`0..=2`).
    pub shadow_casting_directionals: u32,
    /// Submitted 2.5D point lamps.
    pub point_lights: u32,
    /// Submitted 2.5D spot lamps.
    pub spot_lights: u32,
    /// Proxy casters processed by [`ProxyMask2dPass`] / [`OcclusionMap2dPass`].
    pub proxy_casters: u32,
    /// Oblique 2.5D meshes submitted.
    pub oblique_mesh_casters: u32,
    /// Directional `Rgba8Unorm` height-and-group maps built this frame (`0..=2`).
    pub occlusion_maps_built: u32,
    /// 2D shadow mask quads uploaded in [`LightingTier2d::Off`] (`0` otherwise).
    pub shadow_quads: u32,
    /// Whether `SHADOW_RESOLVE_2D_WGSL` resolved a shadow/proxy mask over ground receivers.
    pub shadow_resolved: bool,
    /// Whether `@location(1)` `R8Unorm` `lamp_share` MRT was active.
    pub lamp_share_active: bool,
}

/// Full per-frame telemetry returned by [`LookPasses2d::encode_frame`] / [`LookPasses2d::render_frame`].
#[derive(Debug, Default, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookFrameStats2d {
    /// Effective active Look flags (with `lights` refined for `Lit`-tier `LightGlow2d` filtering).
    pub active: ActiveLook2d,
    /// Ordered [`RenderPhase2d`] stages that executed GPU work this frame.
    pub executed_phases: Vec<RenderPhase2d>,
    /// 2.5D lighting breakdown.
    pub lighting: LightingFrameStats2d,
    /// GPU particle instances rendered in `LightingAndGrade`.
    pub particle_instances: u32,
    /// Native-resolution `PostLights` instances rendered after `Composite`.
    pub post_light_instances: u32,
    /// Active Dual-Filter Kawase bloom pyramid levels (`0` when bloom is inactive).
    pub bloom_levels: u32,
    /// `true` when an `R8Unorm` `lamp_share` texture is currently allocated.
    pub allocated_lamp_share: bool,
    /// `true` when an `Rgba8Unorm` grade scratch texture is currently allocated.
    pub allocated_graded_scene: bool,
    /// `true` when an `Rgba8Unorm` native-resolution `post_target` texture is currently allocated.
    pub allocated_post_target: bool,
    /// UI quads drawn in `RenderPhase2d::Ui` (`0` when `ui` is `None` or empty).
    #[serde(default)]
    pub ui_quads_drawn: u32,
    /// `true` when the lazy `(ui_w + 2) × (ui_h + 2)` `Rgba8Unorm` UI canvas texture is allocated.
    #[serde(default)]
    pub allocated_ui_canvas: bool,
}

/// Frame inputs supplied to [`LookPasses2d::encode_frame`] and [`LookPasses2d::render_frame`].
#[derive(Debug, Clone, Copy)]
pub struct LookFrame2d<'a> {
    /// Offscreen `Rgba8Unorm` `SceneTarget` (`(W*D + 2) × (H*D + 2)`, `RENDER_ATTACHMENT | SAMPLED | COPY_SRC`).
    pub scene_target: TextureHandle,
    /// Scene target dimensions `[width, height]` in scene texels (`layout.scene_target_size_px()`).
    pub scene_target_size: [u32; 2],
    /// Optional clear color for `scene_target` (`None` preserves pre-rendered `World2d` contents when
    /// `sprites` and `oblique_meshes` are empty).
    pub clear_scene: Option<ClearColor>,
    /// Destination output texture (`output_format`, `layout.surface_size_px`).
    pub output_target: TextureHandle,
    /// Format of `output_target` (`Rgba8Unorm` or `Rgba8UnormSrgb`).
    pub output_format: TextureFormat,
    /// Computed [`ViewportLayout2d`] mapping `scene_target` onto `output_target`.
    pub layout: &'a ViewportLayout2d,
    /// Unzoomed base viewport scale (`0` defaults to `layout.scale`) for [`vignette_width_for_zoom_2d`].
    pub base_viewport_scale: u32,
    /// Top-left `SceneTarget` origin `[x, y]` in `scene_zoom` texels (`i64` for `+100 km` invariance).
    pub target_origin_texels: [i64; 2],
    /// Fractional camera sub-texel remainder `[fx, fy]` in `[0, 1)`.
    pub sub_texel_frac: [f32; 2],
    /// Integer art zoom (`>= 1`, `1` default; `scene_zoom = art_zoom * layout.scene_density`).
    pub art_zoom: u32,
    /// Unified Look-stack settings.
    pub settings: &'a LookSettings2d,
    /// Optional reduced-motion period key for [`ShadowDirections2d`] freezing (`Some(0)` freezes when
    /// `settings.reduced_motion` is true).
    pub reduced_motion_period: Option<i64>,
    /// Primary 3D grade LUT `(texture_handle, cube_size)` when `settings.grade.enabled` is true.
    pub grade_lut_a: Option<(TextureHandle, u32)>,
    /// Optional secondary 3D grade LUT `(texture_handle, cube_size)` for dual-LUT crossfade.
    pub grade_lut_b: Option<(TextureHandle, u32)>,
    /// Optional drifting fog accumulator (`None` uses `[0.0, 0.0]` drift).
    pub fog_state: Option<&'a FogState2d>,
    /// Optional tileable value-noise texture `(texture_handle, [width, height])` for `FOG_NOISE_2D`.
    pub fog_noise_texture: Option<(TextureHandle, [u32; 2])>,
    /// Optional frame globals `[time, dt, frame_idx, 0]` forwarded into [`PostViewUniform2d`].
    pub globals_vec4: [f32; 4],
    /// 2.5D lighting rig (directional, sky, reference, point, and spot lights).
    pub lit_rig: &'a ExtractedLighting2d,
    /// Ordered 2D ground & sprite receivers/casters.
    pub sprites: &'a [LitSpriteInput2d],
    /// Optional explicit 2D shadow casters for [`LightingTier2d::Off`] (when empty and
    /// `active.shadows` is true, [`LookPasses2d`] automatically projects `sprites` with
    /// `layer >= settings.shadows.receivers_below && layer < settings.lighting.unlit_from`).
    pub shadow_casters: &'a [ShadowCasterInput2d],
    /// Optional 2.5D `(X, Y, H)` oblique meshes (`0xffff` shadow casters + `(Y + H)` Z-buffered crossing).
    pub oblique_meshes: &'a [ObliqueMeshInput2d],
    /// Optional GPU unlit particle batches rendered in `RenderPhase2d::LightingAndGrade` before grading.
    pub particle_batches: &'a [GpuParticleBatch2d],
    /// Optional post-composite 2D lights used in `LightingTier2d::{Off, ProxyMask}` (ignored in `Lit`,
    /// where only `LightGlow2d` halos from `lit_rig` are drawn post-grade).
    pub post_lights: &'a [PostLightWorld2d],
    /// Optional retained UI canvas target & extracted quads composited in `RenderPhase2d::Ui`
    /// (`None` or empty incurs zero GPU passes and zero canvas allocation).
    pub ui: Option<(&'a UiTarget2d, &'a ExtractedUi2d)>,
}

/// Lazy, zero-overhead-when-disabled 2.5D Look-stack frame orchestrator
/// (`origin/main:engine_render::look_passes::LookPasses` parity).
#[derive(Default)]
pub struct LookPasses2d {
    shadow_directions: ShadowDirections2d,
    shadow_pass: Option<Shadow2dPass>,
    proxy_mask_pass: Option<ProxyMask2dPass>,
    occlusion_pass: Option<OcclusionMap2dPass>,
    lit_pass: Option<Lit2dPass>,
    particle_pass: Option<Particle2dPass>,
    grade_pass: Option<Grade2dPass>,
    composite: Option<CompositeUpscaler2d>,
    post_lights_pass: Option<PostLights2dPass>,
    world_bloom_pass: Option<WorldBloom2dPass>,
    post_resolve_pass: Option<PostResolve2dPass>,
    ui_pass: Option<UiLayer2dPass>,
    post_target_tex: Option<(TextureHandle, [u32; 2])>,
    scratch_shadow_casters: Vec<ShadowCasterInput2d>,
    scratch_casters: Vec<ProxyCasterInput2d>,
    scratch_post_lights: Vec<ExtractedPostLight2d>,
    scratch_light_instances: Vec<LightInstance2d>,
}

impl LookPasses2d {
    /// Creates an unallocated [`LookPasses2d`] orchestrator (`0` GPU buffers, textures, or pipelines
    /// created until an enabled phase executes).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Active `R8Unorm` [`Shadow2dPass`] output texture when [`LightingTier2d::Off`] shadows have executed.
    #[must_use]
    pub fn shadow_mask_texture(&self) -> Option<TextureHandle> {
        self.shadow_pass.as_ref().map(Shadow2dPass::mask_texture)
    }

    /// Active `R8Unorm` `ProxyMask2dPass` output texture when `ProxyMask` or `Lit` AO has executed.
    #[must_use]
    pub fn proxy_mask_texture(&self) -> Option<TextureHandle> {
        self.proxy_mask_pass
            .as_ref()
            .map(ProxyMask2dPass::mask_texture)
    }

    /// Active `R8Unorm` `lamp_share` MRT texture when `active.light_grade_bypass` is active.
    #[must_use]
    pub fn lamp_share_texture(&self) -> Option<TextureHandle> {
        self.grade_pass
            .as_ref()
            .and_then(Grade2dPass::lamp_share_target)
    }

    fn ensure_post_target(
        &mut self,
        gpu: &mut GpuDevice,
        size: [u32; 2],
    ) -> Result<TextureHandle, GpuError> {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if let Some((tex, sz)) = self.post_target_tex
            && sz == [w, h]
        {
            return Ok(tex);
        }
        let tex = gpu.create_texture(&TextureDesc {
            label: "look_passes_2d_post_target".to_owned(),
            width: w,
            height: h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        if let Some((old_tex, _)) = self.post_target_tex.replace((tex, [w, h])) {
            let _ = gpu.destroy_texture(old_tex);
        }
        Ok(tex)
    }

    fn release_post_target(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some((old_tex, _)) = self.post_target_tex.take() {
            gpu.destroy_texture(old_tex)?;
        }
        Ok(())
    }

    fn encode_optional_ui(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        frame: &LookFrame2d<'_>,
        executed_phases: &mut Vec<RenderPhase2d>,
    ) -> Result<u32, GpuError> {
        let mut ui_quads_drawn = 0_u32;
        if let Some((ui_target, extracted_ui)) = frame.ui {
            if !extracted_ui.is_empty() {
                if self.ui_pass.is_none() {
                    self.ui_pass = Some(UiLayer2dPass::new(gpu)?);
                }
                let up = self.ui_pass.as_mut().expect("ui_pass ensured");
                let ui_stats = up.encode_to_texture(
                    gpu,
                    enc,
                    ui_target,
                    extracted_ui,
                    frame.output_target,
                    frame.output_format,
                )?;
                if ui_stats.executed {
                    ui_quads_drawn = ui_stats.quads_drawn;
                    executed_phases.push(RenderPhase2d::Ui);
                } else {
                    up.release_canvas(gpu)?;
                }
            } else if let Some(up) = &mut self.ui_pass {
                up.release_canvas(gpu)?;
            }
        } else if let Some(up) = &mut self.ui_pass {
            up.release_canvas(gpu)?;
        }
        Ok(ui_quads_drawn)
    }

    /// Encodes the complete 2D/2.5D Look pipeline (`ShadowMask / Occlusion -> World2d ->
    /// LightingAndGrade (Particles + Grade) -> Composite -> PostLights -> PostBloom -> PostFog`)
    /// onto `enc` without mid-frame submissions.
    pub fn encode_frame(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        frame: &LookFrame2d<'_>,
    ) -> Result<LookFrameStats2d, GpuError> {
        let [scene_w, scene_h] = frame.scene_target_size;
        let [out_w, out_h] = frame.layout.surface_size_px;
        if scene_w == 0 || scene_h == 0 || out_w == 0 || out_h == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "LookFrame2d::dimensions",
                detail: format!(
                    "scene ({scene_w}x{scene_h}) and output ({out_w}x{out_h}) dimensions must be non-zero"
                ),
            });
        }

        if let Some(sp) = &mut self.shadow_pass {
            sp.begin_frame(gpu);
        }
        if let Some(gp) = &mut self.grade_pass {
            gp.begin_frame(gpu);
        }
        if let Some(pp) = &mut self.particle_pass {
            pp.begin_frame(gpu);
        }
        if let Some(comp) = &mut self.composite {
            comp.begin_frame(gpu);
        }
        if let Some(pr) = &mut self.post_resolve_pass {
            pr.begin_frame(gpu);
        }
        if let Some(up) = &mut self.ui_pass {
            up.begin_frame(gpu);
        }

        let mut active =
            ActiveLook2d::resolve_with_lut(frame.settings, frame.grade_lut_a.is_some());
        let art_zoom = frame.art_zoom.max(1);
        let density = frame.layout.scene_density.max(1);
        let scene_zoom_u64 = u64::from(art_zoom)
            .saturating_mul(u64::from(density))
            .max(1);
        let scene_zoom_i64 = i64::try_from(scene_zoom_u64).unwrap_or(i64::MAX).max(1);
        let scene_zoom_u32 = u32::try_from(scene_zoom_u64).unwrap_or(u32::MAX).max(1);

        let w0_x = frame.target_origin_texels[0].div_euclid(scene_zoom_i64);
        let w0_y = frame.target_origin_texels[1].div_euclid(scene_zoom_i64);
        let rem_x = frame.target_origin_texels[0].rem_euclid(scene_zoom_i64);
        let rem_y = frame.target_origin_texels[1].rem_euclid(scene_zoom_i64);
        #[allow(clippy::cast_precision_loss)]
        let w0_f64 = [w0_x as f64, w0_y as f64];

        let rm_period = if frame.settings.reduced_motion {
            Some(frame.reduced_motion_period.unwrap_or(0))
        } else {
            frame.reduced_motion_period
        };

        let mut executed_phases = Vec::with_capacity(8);
        let mut lighting_stats = LightingFrameStats2d {
            active_tier: active.lighting_tier,
            directional_lights: u32::try_from(frame.lit_rig.directionals.len()).unwrap_or(u32::MAX),
            shadow_casting_directionals: 0,
            point_lights: u32::try_from(frame.lit_rig.point_lights.len()).unwrap_or(u32::MAX),
            spot_lights: u32::try_from(frame.lit_rig.spot_lights.len()).unwrap_or(u32::MAX),
            proxy_casters: 0,
            oblique_mesh_casters: u32::try_from(frame.oblique_meshes.len()).unwrap_or(u32::MAX),
            occlusion_maps_built: 0,
            shadow_quads: 0,
            shadow_resolved: false,
            lamp_share_active: false,
        };

        // 1. Pre-world lighting/shadow masks & lamp_share MRT management.
        if !active.light_grade_bypass
            && let Some(gp) = &mut self.grade_pass
        {
            gp.release_lamp_share_target(gpu)?;
        }
        if !active.grade
            && let Some(gp) = &mut self.grade_pass
        {
            gp.release_scratch_target(gpu)?;
        }

        let shadow_bias = if frame.settings.lighting.shadow_bias_px.is_finite() {
            frame.settings.lighting.shadow_bias_px.max(0.0)
        } else {
            SHADOW_BIAS_PX_DEFAULT_2D
        };

        let mut in_pass_shadow_resolve: Option<InPassShadowResolve2d> = None;
        let has_oblique_meshes = !frame.oblique_meshes.is_empty();

        if active.shadows {
            let casters_slice: &[ShadowCasterInput2d] = if frame.shadow_casters.is_empty() {
                self.scratch_shadow_casters.clear();
                let want_contact = frame.settings.shadows.contact_height.is_finite()
                    && frame.settings.shadows.contact_height > 0.0;
                let default_sc = ShadowCaster2d {
                    contact: want_contact,
                    ..ShadowCaster2d::default()
                };
                for sp in frame.sprites {
                    if sp.layer >= frame.settings.shadows.receivers_below
                        && sp.layer < frame.settings.lighting.unlit_from
                    {
                        self.scratch_shadow_casters
                            .push(sp.to_shadow_caster(default_sc, None));
                    }
                }
                &self.scratch_shadow_casters
            } else {
                frame.shadow_casters
            };

            if !casters_slice.is_empty() {
                if self.shadow_pass.is_none() {
                    self.shadow_pass = Some(Shadow2dPass::new(gpu, scene_w, scene_h)?);
                }
                let sp_pass = self.shadow_pass.as_mut().expect("shadow_pass ensured");
                #[allow(clippy::cast_precision_loss)]
                let cam_origin_world = [
                    w0_f64[0] + (rem_x as f64) / (scene_zoom_u64 as f64),
                    w0_f64[1] + (rem_y as f64) / (scene_zoom_u64 as f64),
                ];
                let sh_stats = sp_pass.encode_mask(
                    gpu,
                    enc,
                    &ShadowFrame2d {
                        camera_origin_world_px: cam_origin_world,
                        target_size_texels: [scene_w, scene_h],
                        art_zoom,
                        scene_density: density,
                        settings: &frame.settings.shadows,
                        casters: casters_slice,
                    },
                )?;
                lighting_stats.shadow_quads = sh_stats
                    .contact_quad_count
                    .saturating_add(sh_stats.projected_rgba_quad_count)
                    .saturating_add(sh_stats.projected_palette_quad_count);
                if sh_stats.mask_rendered {
                    executed_phases.push(RenderPhase2d::ShadowMask);
                    let mask_tex = sp_pass.mask_texture();
                    in_pass_shadow_resolve = sp_pass.prepare_in_pass_resolve(
                        gpu,
                        mask_tex,
                        frame.settings.shadows.color_rgb,
                        frame.settings.shadows.opacity,
                        frame.settings.shadows.receivers_below,
                        has_oblique_meshes,
                    )?;
                }
            }
        }

        if active.proxy_mask {
            self.scratch_casters.clear();
            let want_contact = frame.settings.shadows.contact_height.is_finite()
                && frame.settings.shadows.contact_height > 0.0;
            for sp in frame.sprites {
                self.scratch_casters.push(sp.to_proxy_caster(want_contact));
            }
            let shadow_lights = self.shadow_directions.select(
                Some(&frame.lit_rig.directionals),
                &frame.settings.lighting,
                rm_period,
            );
            let dir0 = shadow_lights[0].map(|(_, d)| d);
            lighting_stats.shadow_casting_directionals = u32::from(dir0.is_some());
            if self.proxy_mask_pass.is_none() {
                self.proxy_mask_pass = Some(ProxyMask2dPass::new(gpu, scene_w, scene_h)?);
            }
            let pm = self
                .proxy_mask_pass
                .as_mut()
                .expect("proxy_mask_pass ensured");
            let pm_stats = pm.encode(
                gpu,
                enc,
                &ProxyMaskFrame2d {
                    target_size: [scene_w, scene_h],
                    target_origin_texels: frame.target_origin_texels,
                    art_zoom,
                    density,
                    direction: dir0,
                    contact_strength: 1.0,
                    shadow_bias_px: shadow_bias,
                    shadow_settings: &frame.settings.shadows,
                    casters: &self.scratch_casters,
                },
            )?;
            let pm_mask_tex = pm.mask_texture();
            lighting_stats.proxy_casters = pm_stats.casters;
            executed_phases.push(RenderPhase2d::ShadowMask);
            if pm_stats.casters > 0
                && frame.settings.shadows.opacity.is_finite()
                && frame.settings.shadows.opacity > 0.0
            {
                if self.shadow_pass.is_none() {
                    self.shadow_pass = Some(Shadow2dPass::new(gpu, scene_w, scene_h)?);
                }
                let sp_pass = self.shadow_pass.as_mut().expect("shadow_pass ensured");
                in_pass_shadow_resolve = sp_pass.prepare_in_pass_resolve(
                    gpu,
                    pm_mask_tex,
                    frame.settings.shadows.color_rgb,
                    frame.settings.shadows.opacity,
                    frame.settings.lighting.ground_layers_below,
                    has_oblique_meshes,
                )?;
            }
        }

        let mut contacts_tex: Option<TextureHandle> = None;
        let mut built_occlusion = false;

        if active.lit {
            self.scratch_casters.clear();
            let want_ao = frame.settings.lighting.ao.strength.is_finite()
                && frame.settings.lighting.ao.strength > 0.0;
            for sp in frame.sprites {
                self.scratch_casters.push(sp.to_proxy_caster(want_ao));
            }
            let shadow_lights = self.shadow_directions.select(
                Some(&frame.lit_rig.directionals),
                &frame.settings.lighting,
                rm_period,
            );
            let shadow_dir_count =
                u32::try_from(shadow_lights.iter().flatten().count()).unwrap_or(0);
            lighting_stats.shadow_casting_directionals = shadow_dir_count;

            if shadow_dir_count > 0 {
                if self.occlusion_pass.is_none() {
                    self.occlusion_pass = Some(OcclusionMap2dPass::new(gpu)?);
                }
                let vx0 =
                    i32::try_from(w0_x.clamp(i64::from(i32::MIN / 2), i64::from(i32::MAX / 2)))
                        .unwrap_or(0);
                let vy0 =
                    i32::try_from(w0_y.clamp(i64::from(i32::MIN / 2), i64::from(i32::MAX / 2)))
                        .unwrap_or(0);
                let end_tex_x = frame.target_origin_texels[0].saturating_add(i64::from(scene_w));
                let end_tex_y = frame.target_origin_texels[1].saturating_add(i64::from(scene_h));
                let vx1_i64 = end_tex_x
                    .saturating_add(scene_zoom_i64 - 1)
                    .div_euclid(scene_zoom_i64);
                let vy1_i64 = end_tex_y
                    .saturating_add(scene_zoom_i64 - 1)
                    .div_euclid(scene_zoom_i64);
                let vx1 = i32::try_from(vx1_i64.clamp(i64::from(vx0) + 1, i64::from(i32::MAX / 2)))
                    .unwrap_or(vx0.saturating_add(1));
                let vy1 = i32::try_from(vy1_i64.clamp(i64::from(vy0) + 1, i64::from(i32::MAX / 2)))
                    .unwrap_or(vy0.saturating_add(1));

                let mut extra_mesh_h = 0.0_f32;
                for m in frame.oblique_meshes {
                    if let Some((_, hi)) = m.world_bounds_f64()
                        && hi[2].is_finite()
                    {
                        #[allow(clippy::cast_possible_truncation)]
                        let top = hi[2].clamp(0.0, f64::from(f32::MAX)) as f32;
                        extra_mesh_h = extra_mesh_h.max(top);
                    }
                }

                let occ = self
                    .occlusion_pass
                    .as_mut()
                    .expect("occlusion_pass ensured");
                let occ_stats = occ.prepare_and_encode(
                    gpu,
                    enc,
                    &OcclusionFrame2d {
                        view_rect: IRect2d::new(vx0, vy0, vx1, vy1),
                        art_zoom,
                        quality: frame.settings.quality,
                        lights: shadow_lights,
                        extra_receiver_and_caster_height: extra_mesh_h,
                        lighting_settings: &frame.settings.lighting,
                        shadow_settings: &frame.settings.shadows,
                        sprites: &self.scratch_casters,
                        oblique_meshes: frame.oblique_meshes,
                    },
                )?;
                lighting_stats.occlusion_maps_built = occ_stats.active_maps;
                lighting_stats.proxy_casters = occ_stats.part_instances;
                built_occlusion = occ_stats.active_maps > 0;
                if built_occlusion {
                    executed_phases.push(RenderPhase2d::Occlusion);
                }
            }

            if want_ao && !self.scratch_casters.is_empty() {
                if self.proxy_mask_pass.is_none() {
                    self.proxy_mask_pass = Some(ProxyMask2dPass::new(gpu, scene_w, scene_h)?);
                }
                let pm = self
                    .proxy_mask_pass
                    .as_mut()
                    .expect("proxy_mask_pass ensured");
                let _ = pm.encode(
                    gpu,
                    enc,
                    &ProxyMaskFrame2d {
                        target_size: [scene_w, scene_h],
                        target_origin_texels: frame.target_origin_texels,
                        art_zoom,
                        density,
                        direction: None,
                        contact_strength: 1.0,
                        shadow_bias_px: shadow_bias,
                        shadow_settings: &frame.settings.shadows,
                        casters: &self.scratch_casters,
                    },
                )?;
                contacts_tex = Some(pm.mask_texture());
            }
        }

        let lamp_share_target = if active.light_grade_bypass {
            if self.grade_pass.is_none() {
                self.grade_pass = Some(Grade2dPass::new(gpu)?);
            }
            let gp = self.grade_pass.as_mut().expect("grade_pass ensured");
            let t = gp.ensure_lamp_share_target(gpu, scene_w, scene_h)?;
            lighting_stats.lamp_share_active = true;
            Some(t)
        } else {
            None
        };

        // 2. World2d (`Lit2dPass` shaded in `Lit`, or unlit sprite + `(Y + H)` oblique crossing).
        let lamp_scale =
            if frame.settings.lights.enabled && frame.settings.lights.intensity.is_finite() {
                frame.settings.lights.intensity.max(0.0)
            } else if !frame.settings.lights.enabled {
                // In `Lit`, local point/spot lamps are part of the 2.5D rig; scale by `lights.intensity`
                // when finite & non-negative (default `1.0`).
                if frame.settings.lights.intensity.is_finite() {
                    frame.settings.lights.intensity.max(0.0)
                } else {
                    1.0
                }
            } else {
                1.0
            };

        let should_encode_world = active.lit
            || !frame.sprites.is_empty()
            || !frame.oblique_meshes.is_empty()
            || frame.clear_scene.is_some();

        if should_encode_world {
            if self.lit_pass.is_none() {
                self.lit_pass = Some(Lit2dPass::new(gpu)?);
            }
            let lit = self.lit_pass.as_mut().expect("lit_pass ensured");
            let occ_ref = if built_occlusion {
                self.occlusion_pass.as_ref()
            } else {
                None
            };
            let _ = lit.prepare_and_encode_with_shadow_resolve(
                gpu,
                enc,
                &LitFrame2d {
                    color_target: frame.scene_target,
                    clear_color: frame.clear_scene,
                    lamp_share_target,
                    depth_stencil_target: None,
                    target_size: [scene_w, scene_h],
                    target_origin_texels: frame.target_origin_texels,
                    art_zoom,
                    density,
                    lamp_intensity_scale: lamp_scale,
                    lighting_enabled: active.lit,
                    settings: &frame.settings.lighting,
                    rig: frame.lit_rig,
                    occlusion_maps: occ_ref,
                    contacts_texture: contacts_tex,
                    sprites: frame.sprites,
                    oblique_meshes: frame.oblique_meshes,
                },
                in_pass_shadow_resolve,
            )?;
            lighting_stats.shadow_resolved = in_pass_shadow_resolve.is_some();
            executed_phases.push(RenderPhase2d::World2d);
        } else {
            // Caller pre-rendered `scene_target` externally.
            executed_phases.push(RenderPhase2d::World2d);
        }

        // 3. LightingAndGrade: unlit GPU particles (`fs_particle` / `fs_particle_graded` MRT) + `Grade2dPass`.
        let mut particle_instances = 0_u32;
        let has_particles = frame
            .particle_batches
            .iter()
            .any(|b| !b.particles.is_empty());
        if has_particles {
            if self.particle_pass.is_none() {
                self.particle_pass = Some(Particle2dPass::new(gpu)?);
            }
            let pp = self.particle_pass.as_mut().expect("particle_pass ensured");
            let p_stats = pp.encode(
                gpu,
                enc,
                &ParticleFrame2d {
                    color_target: frame.scene_target,
                    lamp_share_target,
                    target_size: [scene_w, scene_h],
                    target_origin_texels: frame.target_origin_texels,
                    art_zoom,
                    density,
                    wind_accel_px_per_sec2: frame
                        .settings
                        .wind
                        .accel_px_per_sec2(frame.settings.reduced_motion),
                    batches: frame.particle_batches,
                },
            )?;
            particle_instances = p_stats.instances;
        }

        let mut grade_executed = false;
        if active.grade
            && let Some((lut_a_tex, lut_a_size)) = frame.grade_lut_a
        {
            if self.grade_pass.is_none() {
                self.grade_pass = Some(Grade2dPass::new(gpu)?);
            }
            let gp = self.grade_pass.as_mut().expect("grade_pass ensured");
            let g_stats = gp.encode(
                gpu,
                enc,
                &GradeFrame2d {
                    scene_target: frame.scene_target,
                    scene_size_texels: [scene_w, scene_h],
                    lut_a_texture: lut_a_tex,
                    lut_a_size,
                    lut_b: frame.grade_lut_b,
                    blend: frame.settings.grade.blend,
                    strength: frame.settings.grade.strength,
                    lamp_share_texture: lamp_share_target,
                    bypass: if active.light_grade_bypass {
                        frame.settings.lighting.light_grade_bypass
                    } else {
                        0.0
                    },
                },
            )?;
            grade_executed = g_stats.executed;
        }

        if active.lit || particle_instances > 0 || grade_executed {
            executed_phases.push(RenderPhase2d::LightingAndGrade);
        }

        // 4. Refine post-composite `PostLights` list (`LightGlow2d`-only in `Lit` vs full `post_lights`
        //    in `Off`/`ProxyMask`), pre-subtracting `w0_f64` for `+100 km` invariance.
        self.scratch_post_lights.clear();
        if active.lights {
            if active.lit {
                let mut push_glow =
                    |center_world: [f64; 3],
                     color_linear: [f32; 3],
                     lamp_intensity: f32,
                     glow_opt: Option<LightGlow2d>| {
                        let Some(glow) = glow_opt else {
                            return;
                        };
                        if !glow.intensity.is_finite()
                            || glow.intensity <= 0.0
                            || !glow.radius.is_finite()
                            || glow.radius <= 0.0
                            || !lamp_intensity.is_finite()
                            || lamp_intensity <= 0.0
                            || !center_world.iter().all(|c| c.is_finite())
                        {
                            return;
                        }
                        // Project `(X, Y, H)` onto 2D plane `(X, Y - H)` in `f64` before subtracting `w0_f64`!
                        let rel_x = center_world[0] - w0_f64[0];
                        let rel_y = (center_world[1] - center_world[2]) - w0_f64[1];
                        if !rel_x.is_finite()
                            || !rel_y.is_finite()
                            || rel_x.abs() > 1.0e9
                            || rel_y.abs() > 1.0e9
                        {
                            return;
                        }
                        let _ = to_plane_2d; // exact `f64` equivalent of `to_plane_2d([X, Y, H]) = [X, Y - H]`
                        let gain = lamp_intensity * glow.intensity;
                        let artist_rgb =
                            color_linear.map(|c| (f32::from(srgb_encode_2d(c)) / 255.0) * gain);
                        #[allow(clippy::cast_possible_truncation)]
                        self.scratch_post_lights.push(ExtractedPostLight2d {
                            position: [rel_x as f32, rel_y as f32],
                            radius: glow.radius,
                            bands: glow.bands.max(1),
                            color: artist_rgb,
                        });
                    };

                for pl in &frame.lit_rig.point_lights {
                    push_glow(pl.center_world, pl.color_linear, pl.intensity, pl.glow);
                }
                for sl in &frame.lit_rig.spot_lights {
                    push_glow(sl.center_world, sl.color_linear, sl.intensity, sl.glow);
                }
            } else {
                for l in frame.post_lights {
                    if !l.position_world[0].is_finite()
                        || !l.position_world[1].is_finite()
                        || !l.radius.is_finite()
                        || l.radius <= 0.0
                    {
                        continue;
                    }
                    let rel_x = l.position_world[0] - w0_f64[0];
                    let rel_y = l.position_world[1] - w0_f64[1];
                    if !rel_x.is_finite()
                        || !rel_y.is_finite()
                        || rel_x.abs() > 1.0e9
                        || rel_y.abs() > 1.0e9
                    {
                        continue;
                    }
                    #[allow(clippy::cast_possible_truncation)]
                    self.scratch_post_lights.push(ExtractedPostLight2d {
                        position: [rel_x as f32, rel_y as f32],
                        radius: l.radius,
                        bands: l.bands.max(1),
                        color: l.color,
                    });
                }
            }
        }
        active.lights = active.lights && !self.scratch_post_lights.is_empty();

        // 5. Composite + optional native-resolution Post chain (`PostLights -> PostBloom -> PostFog`).
        if self.composite.is_none() {
            self.composite = Some(CompositeUpscaler2d::new(gpu)?);
        }

        if !active.needs_post_target() {
            self.release_post_target(gpu)?;
            let comp = self.composite.as_mut().expect("composite ensured");
            comp.encode_to_texture(
                gpu,
                enc,
                frame.scene_target,
                frame.output_target,
                frame.output_format,
                frame.layout,
                frame.sub_texel_frac,
            )?;
            executed_phases.push(RenderPhase2d::Composite);
            let ui_quads_drawn = self.encode_optional_ui(gpu, enc, frame, &mut executed_phases)?;

            let allocated_lamp_share = self
                .grade_pass
                .as_ref()
                .is_some_and(|g| g.lamp_share_target().is_some());
            let allocated_graded_scene = self
                .grade_pass
                .as_ref()
                .is_some_and(Grade2dPass::has_scratch_target);
            let allocated_ui_canvas = self
                .ui_pass
                .as_ref()
                .is_some_and(UiLayer2dPass::canvas_allocated);

            return Ok(LookFrameStats2d {
                active,
                executed_phases,
                lighting: lighting_stats,
                particle_instances,
                post_light_instances: 0,
                bloom_levels: 0,
                allocated_lamp_share,
                allocated_graded_scene,
                allocated_post_target: false,
                ui_quads_drawn,
                allocated_ui_canvas,
            });
        }

        // Intermediate `Rgba8Unorm` `post_target` receives `Composite` (in raw sRGB bytes, so
        // `dst_format = TextureFormat::Rgba8Unorm`), followed by `PostLights`, `WorldBloom`, and
        // final `PostResolve` onto `frame.output_target` (`frame.output_format`).
        let post_target = self.ensure_post_target(gpu, [out_w, out_h])?;
        {
            let comp = self.composite.as_mut().expect("composite ensured");
            comp.encode_to_texture(
                gpu,
                enc,
                frame.scene_target,
                post_target,
                TextureFormat::Rgba8Unorm,
                frame.layout,
                frame.sub_texel_frac,
            )?;
            executed_phases.push(RenderPhase2d::Composite);
        }

        let texel_upscale_i32 = frame
            .layout
            .texel_upscale()
            .and_then(|u| i32::try_from(u).ok())
            .unwrap_or(0);
        let shift = frame
            .layout
            .texel_upscale()
            .map_or([0, 0], |ts| sub_pixel_shift_2d(frame.sub_texel_frac, ts));
        let clean_frac = [
            if frame.sub_texel_frac[0].is_finite() {
                frame.sub_texel_frac[0].clamp(0.0, 1.0)
            } else {
                0.0
            },
            if frame.sub_texel_frac[1].is_finite() {
                frame.sub_texel_frac[1].clamp(0.0, 1.0)
            } else {
                0.0
            },
        ];
        let unmargined_w = scene_w.saturating_sub(2).max(1);
        let unmargined_h = scene_h.saturating_sub(2).max(1);
        #[allow(clippy::cast_precision_loss)]
        let post_view = PostViewUniform2d {
            surface_size: [out_w as f32, out_h as f32],
            px_per_logical: [
                (frame.layout.dst_size_px[0] as f32)
                    / (frame.layout.logical_size_px[0].max(1) as f32),
                (frame.layout.dst_size_px[1] as f32)
                    / (frame.layout.logical_size_px[1].max(1) as f32),
            ],
            dst_origin: frame.layout.dst_origin_px,
            dst_size: [
                i32::try_from(frame.layout.dst_size_px[0]).unwrap_or(i32::MAX),
                i32::try_from(frame.layout.dst_size_px[1]).unwrap_or(i32::MAX),
            ],
            shift,
            texel_upscale: texel_upscale_i32,
            zoom: scene_zoom_u64 as f32,
            scene_origin: [rem_x as f32, rem_y as f32],
            sub_texel_frac: clean_frac,
            scene_size: [unmargined_w as f32, unmargined_h as f32],
            _pad: [0.0, 0.0],
            globals: frame.globals_vec4,
        };

        let mut post_light_instances = 0_u32;
        if active.lights {
            let global_post_intensity = if frame.settings.lights.intensity.is_finite() {
                frame.settings.lights.intensity.max(0.0)
            } else {
                0.0
            };
            build_post_light_instances_2d(
                &self.scratch_post_lights,
                global_post_intensity,
                &post_view,
                &mut self.scratch_light_instances,
            );
            if !self.scratch_light_instances.is_empty() {
                if self.post_lights_pass.is_none() {
                    self.post_lights_pass = Some(PostLights2dPass::new(gpu)?);
                }
                let pl_pass = self
                    .post_lights_pass
                    .as_mut()
                    .expect("post_lights_pass ensured");
                post_light_instances = pl_pass.apply(
                    gpu,
                    enc,
                    post_target,
                    &post_view,
                    &self.scratch_light_instances,
                )?;
                if post_light_instances > 0 {
                    executed_phases.push(RenderPhase2d::PostLights);
                }
            }
        }

        let mut bloom_glow_tex: Option<TextureHandle> = None;
        let mut bloom_l0_vec = [1.0_f32, 1.0, 0.0, 0.0];
        let mut bloom_levels = 0_u32;
        if active.bloom {
            if self.world_bloom_pass.is_none() {
                self.world_bloom_pass = Some(WorldBloom2dPass::new(gpu)?);
            }
            let wb = self
                .world_bloom_pass
                .as_mut()
                .expect("world_bloom_pass ensured");
            if let Some(prepared) = wb.encode_glow(
                gpu,
                enc,
                frame.scene_target,
                [scene_w, scene_h],
                frame.target_origin_texels,
                density,
                frame.settings.quality,
                &frame.settings.bloom,
            )? {
                bloom_glow_tex = Some(prepared.l0_texture);
                #[allow(clippy::cast_precision_loss)]
                {
                    bloom_l0_vec = [
                        prepared.l0_size[0] as f32,
                        prepared.l0_size[1] as f32,
                        prepared.anchor[0] as f32,
                        prepared.anchor[1] as f32,
                    ];
                }
                bloom_levels = prepared.levels;
                executed_phases.push(RenderPhase2d::PostBloom);
            }
        }

        let (fog_mode, fog_tex_opt, eff_drift, eff_nwp) = if active.fog {
            let nwp = if frame.settings.fog.noise_world_px.is_finite() {
                frame.settings.fog.noise_world_px.max(1e-4)
            } else {
                8.0
            };
            let snapped = frame
                .fog_state
                .map_or([0.0, 0.0], |st| st.snapped_offset(scene_zoom_u32));
            if let Some((ntex, nsz)) = frame.fog_noise_texture {
                let period_x = (f64::from(nsz[0].max(1)) * f64::from(nwp)).max(1e-4);
                let period_y = (f64::from(nsz[1].max(1)) * f64::from(nwp)).max(1e-4);
                #[allow(clippy::cast_possible_truncation)]
                let dx = (f64::from(snapped[0]) - w0_f64[0]).rem_euclid(period_x) as f32;
                #[allow(clippy::cast_possible_truncation)]
                let dy = (f64::from(snapped[1]) - w0_f64[1]).rem_euclid(period_y) as f32;
                (FOG_NOISE_2D, Some(ntex), [dx, dy], nwp)
            } else {
                (FOG_FLAT_2D, None, [0.0, 0.0], nwp)
            }
        } else {
            (FOG_OFF_2D, None, [0.0, 0.0], 8.0)
        };

        let base_scale = if frame.base_viewport_scale > 0 {
            frame.base_viewport_scale
        } else {
            frame.layout.scale
        };
        let vig_w = vignette_width_for_zoom_2d(
            frame.settings.vignette.width_px,
            base_scale,
            frame.layout.scale,
        );
        let bloom_cfg = frame.settings.bloom.sanitized();
        #[allow(clippy::cast_precision_loss)]
        let resolve_u = PostResolveUniform2d {
            flags: [
                u32::from(frame.output_format.is_srgb()),
                u32::from(bloom_glow_tex.is_some()),
                fog_mode,
                u32::from(active.vignette),
            ],
            bloom_l0: bloom_l0_vec,
            bloom_params: [density as f32, bloom_cfg.intensity, 0.0, 0.0],
            fog_color_opacity: [
                frame.settings.fog.color_rgb[0],
                frame.settings.fog.color_rgb[1],
                frame.settings.fog.color_rgb[2],
                frame.settings.fog.opacity,
            ],
            fog_params: [eff_drift[0], eff_drift[1], eff_nwp, 0.0],
            vignette_color_opacity: [
                frame.settings.vignette.color_rgb[0],
                frame.settings.vignette.color_rgb[1],
                frame.settings.vignette.color_rgb[2],
                frame.settings.vignette.edge_opacity,
            ],
            vignette_params: [vig_w, 0.0, 0.0, 0.0],
        };

        if self.post_resolve_pass.is_none() {
            self.post_resolve_pass = Some(PostResolve2dPass::new(gpu)?);
        }
        let pr = self
            .post_resolve_pass
            .as_mut()
            .expect("post_resolve_pass ensured");
        pr.encode(
            gpu,
            enc,
            post_target,
            frame.output_target,
            frame.output_format,
            &post_view,
            &resolve_u,
            bloom_glow_tex,
            fog_tex_opt,
        )?;
        executed_phases.push(RenderPhase2d::PostFog);
        let ui_quads_drawn = self.encode_optional_ui(gpu, enc, frame, &mut executed_phases)?;

        let allocated_lamp_share = self
            .grade_pass
            .as_ref()
            .is_some_and(|g| g.lamp_share_target().is_some());
        let allocated_graded_scene = self
            .grade_pass
            .as_ref()
            .is_some_and(Grade2dPass::has_scratch_target);
        let allocated_ui_canvas = self
            .ui_pass
            .as_ref()
            .is_some_and(UiLayer2dPass::canvas_allocated);

        Ok(LookFrameStats2d {
            active,
            executed_phases,
            lighting: lighting_stats,
            particle_instances,
            post_light_instances,
            bloom_levels,
            allocated_lamp_share,
            allocated_graded_scene,
            allocated_post_target: self.post_target_tex.is_some(),
            ui_quads_drawn,
            allocated_ui_canvas,
        })
    }

    /// Convenience single-submission wrapper around [`Self::encode_frame`] + [`GpuDevice::try_submit`].
    pub fn render_frame(
        &mut self,
        gpu: &mut GpuDevice,
        frame: &LookFrame2d<'_>,
    ) -> Result<LookFrameStats2d, GpuError> {
        let mut enc = gpu.create_encoder("look_passes_2d_frame");
        let stats = self.encode_frame(gpu, &mut enc, frame)?;
        gpu.try_submit(enc)?;
        Ok(stats)
    }

    /// Releases every allocated sub-pass and intermediate texture so [`GpuDevice::resource_stats`]
    /// returns cleanly to baseline.
    pub fn destroy(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        self.release_post_target(gpu)?;
        if let Some(up) = self.ui_pass.take() {
            up.destroy(gpu)?;
        }
        if let Some(pr) = self.post_resolve_pass.take() {
            pr.destroy(gpu)?;
        }
        if let Some(wb) = self.world_bloom_pass.take() {
            wb.destroy(gpu)?;
        }
        if let Some(pl) = self.post_lights_pass.take() {
            pl.destroy(gpu)?;
        }
        if let Some(comp) = self.composite.take() {
            comp.destroy(gpu)?;
        }
        if let Some(gp) = self.grade_pass.take() {
            gp.destroy(gpu)?;
        }
        if let Some(pp) = self.particle_pass.take() {
            pp.destroy(gpu)?;
        }
        if let Some(lit) = self.lit_pass.take() {
            lit.destroy(gpu);
        }
        if let Some(occ) = self.occlusion_pass.take() {
            occ.destroy(gpu);
        }
        if let Some(pm) = self.proxy_mask_pass.take() {
            pm.destroy(gpu);
        }
        if let Some(sp) = self.shadow_pass.take() {
            sp.destroy(gpu)?;
        }
        Ok(())
    }
}
