//! Unified end-to-end 2.5D frame orchestrator (`LookSettings2d`, `ActiveLook2d`, `RenderPhase2d`,
//! `LookPasses2d`) achieving `engine_render::{look, look_passes, phases}` parity on top
//! of [`engine_gpu`] (`#![forbid(unsafe_code)]`, pointer-width clean, zero GPU allocations when
//! disabled, `+100 km` camera-origin invariant across WebGPU, WebGL2, Vulkan, and OpenGL).

use std::collections::BTreeMap;

use engine_gpu::{
    ClearColor, ColorAttachment, DynamicBufferRing, FrameEncoder, GpuDevice, GpuError,
    RenderPassDesc, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
};
use engine_material::Parameter;
use serde::{Deserialize, Serialize};

use crate::bloom_post2d::{
    BloomSettings2d, MAX_POST_CONTACTS_2D, PostContact2d, PostContactWorld2d, PostEffects2d,
    PostScreenEffects2dPass, WorldBloom2dPass,
};
use crate::composite::{
    CompositeUpscaler2d, ViewportLayout2d, composite_clear_color_2d, intersect_scissor_2d,
    sub_pixel_shift_2d,
};
use crate::light_proxy2d::{
    LightingSettings2d, LightingTier2d, SHADOW_BIAS_PX_DEFAULT_2D, srgb_encode_2d,
};
use crate::lighting_25d::{IRect2d, LightGlow2d};
use crate::lit_pass2d::{
    ExtractedLighting2d, Lit2dPass, LitFrame2d, LitSpriteInput2d, LitSpriteMaskInput2d,
    ObliqueSharedDepthContext2d, ObliqueSharedDepthStage2d,
};
use crate::look2d::{
    FogSettings2d, FogState2d, Grade2dPass, GradeFrame2d, GradeSettings2d, LookQuality2d,
    VignetteSettings2d, vignette_width_for_zoom_2d,
};
use crate::material2d::{MaterialLibrary2d, PostMaterialView2d};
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
use crate::surface_cache2d::{SurfaceCache2d, SurfaceCacheReport2d, SurfaceSpan2d};
use crate::transition2d::{Transition2dPass, TransitionRequest2d};
use crate::ui_pass::{ExtractedUi2d, UiLayer2dPass, UiTarget2d};
use crate::world_space::to_plane_2d;

/// Target resolution space of a [`RenderPhase2d`] (`ADR-0010` §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhaseResolution2d {
    /// Internal pixel-art scene target (`(W*D + 2) × (H*D + 2)`).
    Internal,
    /// Native physical output target (`surface_size_px`, scissored to `ZoomFrame2d::base_scissor_px`).
    Native,
    /// Dedicated crisp UI canvas resolution (`ViewportConfig2d::ui_scale`, composited at native output).
    Ui,
}

/// 3D–2D coexistence route for Phase 1 ([`RenderPhase2d::Opaque3d`], `ADR-0010` §4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Opaque3dRoute2d {
    /// Route A1 (`ADR-0010` §4.1.1): 3D renders directly into the full margined internal
    /// `SceneTarget` (`(W*D + 2) × (H*D + 2)`) sharing a single `Depth24PlusStencil8` `(Y + H)`
    /// oblique Z-buffer with [`Lit2dPass`] (`OpaqueAndMask` after 2D ground/masks/shadow-resolve/2D
    /// oblique meshes, `Transparent` after 2D crossing sprite cards), preserving smooth
    /// `sub_texel_frac` camera panning and optional `@location(1)` `R8Unorm` `lamp_share` MRT.
    ObliqueSharedDepth,
    /// Route A2: 3D renders into the internal `SceneTarget` `[1, 1, W*D, H*D]` (`shift = [0, 0]`),
    /// sharing pixel-art upscale, `Grade2dPass`, `Transition`, `PostBloom`, and `Ui` while
    /// suppressing 2D `PostLights`, `PostContactShadows`, `PostDepthOfField`, and 2D `PostFog`.
    PixelArtSceneTarget,
    /// Route B: 3D renders natively into `post_target` inside `base_scissor`; 2D renders onto a
    /// transparent `SceneTarget`, alpha-composites over 3D (`encode_overlay_to_texture`), and
    /// `Grade2dPass` runs once on the combined `post_target`.
    Native,
}

/// Target and sub-viewport/scissor descriptor handed to an [`Opaque3dEncodeFn2d`] callback.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Opaque3dEncodeContext2d {
    /// Active 3D–2D coexistence route.
    pub route: Opaque3dRoute2d,
    /// Destination color target (`scene_target` on Routes A1/A2, `post_target` on Route B).
    pub color_target: TextureHandle,
    /// Texture format of `color_target` (`Rgba8Unorm`).
    pub color_format: TextureFormat,
    /// Optional `@location(1)` `R8Unorm` `lamp_share` MRT target on Routes A1/A2 when `light_grade_bypass` is active.
    pub lamp_share_target: Option<TextureHandle>,
    /// Shared `Depth24PlusStencil8` Z-buffer (`Some` on [`Opaque3dRoute2d::ObliqueSharedDepth`], `None` on A2/B).
    pub depth_stencil_target: Option<TextureHandle>,
    /// Active shared-depth sub-pass (`Some(OpaqueAndMask | Transparent)` on Route A1, `None` on A2/B).
    pub shared_depth_stage: Option<ObliqueSharedDepthStage2d>,
    /// Full physical dimensions `[width, height]` of `color_target`.
    pub target_size: [u32; 2],
    /// Sub-rectangle `[x, y, width, height]` inside `color_target` where 3D renders.
    pub viewport_rect: [u32; 4],
    /// Clipped scissor `[x, y, width, height]` matching `viewport_rect`.
    pub scissor_rect: [u32; 4],
}

/// Encoder callback recording Phase 1 (`RenderPhase2d::Opaque3d`) draws onto the shared [`FrameEncoder`].
pub type Opaque3dEncodeFn2d<'a> = &'a mut dyn FnMut(
    &mut GpuDevice,
    &mut FrameEncoder,
    Opaque3dEncodeContext2d,
) -> Result<(), GpuError>;

/// Optional Phase-12 ([`RenderPhase2d::DebugOverlay`]) pass trait — omitted whenever
/// [`LookFramePhases2d::include_debug_overlay`] is `false` so clean game captures (`ADR-0011` `S1`)
/// never include Studio gizmos, collision wireframes, or profiler HUDs.
pub trait OverlayPass2d {
    /// Encodes debug/editor overlay draws onto `output_target` (`LoadOp::Load`), returning draw count.
    fn encode_overlay(
        &mut self,
        device: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        ring: Option<&mut DynamicBufferRing>,
        output_target: TextureHandle,
        output_format: TextureFormat,
        output_size: [u32; 2],
    ) -> Result<u32, GpuError>;
}

/// Optional `Opaque3d` coexistence and `DebugOverlay` (`S1` clean-capture) phase attachments for
/// [`LookPasses2d::encode_frame_with_phases`] and [`LookPasses2d::render_frame_with_phases`].
#[derive(Default)]
pub struct LookFramePhases2d<'a> {
    /// Optional Phase 1 (`RenderPhase2d::Opaque3d`) coexistence route and encoder callback.
    pub opaque_3d: Option<(Opaque3dRoute2d, Opaque3dEncodeFn2d<'a>)>,
    /// Optional Phase 12 (`RenderPhase2d::DebugOverlay`) debug/gizmo overlay pass.
    pub debug_overlay: Option<&'a mut dyn OverlayPass2d>,
    /// Optional shared [`DynamicBufferRing`] forwarded to `debug_overlay`.
    pub overlay_ring: Option<&'a mut DynamicBufferRing>,
    /// `ADR-0011` `S1` clean-capture gate (`false` omits `DebugOverlay` even when `debug_overlay` is `Some`).
    pub include_debug_overlay: bool,
}

/// Maximum cached internal scene render targets (`slot 0` = pinned unzoomed base, `slots 1..4` = LRU zoomed).
pub const SCENE_SLOTS_2D: usize = 4;

/// Bundled offscreen scene attachments for one `[width, height]` internal scene target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SceneTarget2d {
    /// `Rgba8Unorm` scene color attachment (`(W*D + 2) × (H*D + 2)`).
    pub color: TextureHandle,
    /// Optional `R8Unorm` `lamp_share` MRT attachment for `Grade2dPass` highlight protection.
    pub lamp_share: Option<TextureHandle>,
    /// Optional `Depth24PlusStencil8` attachment for oblique 2.5D Z-buffering & 8-channel sprite masks.
    pub depth_stencil: Option<TextureHandle>,
    /// Physical texel dimensions `[width, height]`.
    pub size: [u32; 2],
}

/// Cumulative fixed-width `u64` telemetry for [`SceneCache2d`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SceneCacheStats2d {
    /// Total GPU scene-target slot allocations performed.
    pub allocations: u64,
    /// Total cache hits reusing an already-allocated slot.
    pub hits: u64,
    /// Total LRU or base-resize slot evictions.
    pub evictions: u64,
}

#[derive(Debug, Clone, Copy)]
struct SceneCacheSlot2d {
    target: SceneTarget2d,
    last_used_tick: u64,
}

/// 4-slot LRU offscreen `SceneTarget` pool (`engine_render::scene_cache::SceneCache` parity).
///
/// Pins `slot 0` for the unzoomed base `[W*D + 2, H*D + 2]` resolution and LRU-caches up to `3`
/// zoomed targets in `slots 1..4` so discrete camera zoom oscillations (`zoom_steps: 0 -> 1 -> 2 -> 3 -> 0`)
/// perform **zero** GPU reallocations after warm-up.
#[derive(Debug, Default)]
pub struct SceneCache2d {
    slots: [Option<SceneCacheSlot2d>; SCENE_SLOTS_2D],
    base_size: [u32; 2],
    clock: u64,
    stats: SceneCacheStats2d,
}

impl SceneCache2d {
    /// Creates an empty [`SceneCache2d`] (`0` GPU textures allocated until [`Self::acquire`]).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Cumulative allocation, hit, and eviction counters.
    #[must_use]
    pub const fn stats(&self) -> SceneCacheStats2d {
        self.stats
    }

    /// Number of currently resident scene-target slots (`0..=SCENE_SLOTS_2D`).
    #[must_use]
    pub fn active_slot_count(&self) -> usize {
        self.slots.iter().flatten().count()
    }

    fn destroy_slot_textures(gpu: &mut GpuDevice, st: SceneTarget2d) -> Result<(), GpuError> {
        let mut first_err = None;
        if let Some(ds) = st.depth_stencil
            && let Err(e) = gpu.destroy_texture(ds)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        if let Some(ls) = st.lamp_share
            && let Err(e) = gpu.destroy_texture(ls)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        if let Err(e) = gpu.destroy_texture(st.color)
            && first_err.is_none()
        {
            first_err = Some(e);
        }
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }

    fn ensure_optional_attachments(
        gpu: &mut GpuDevice,
        st: &mut SceneTarget2d,
        slot_idx: usize,
        need_lamp_share: bool,
        need_depth_stencil: bool,
    ) -> Result<(), GpuError> {
        let [w, h] = st.size;
        if need_lamp_share && st.lamp_share.is_none() {
            st.lamp_share = Some(gpu.create_texture(&TextureDesc {
                label: format!("scene_cache_2d_slot{slot_idx}_lamp_share"),
                width: w,
                height: h,
                format: TextureFormat::R8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?);
        }
        if need_depth_stencil && st.depth_stencil.is_none() {
            st.depth_stencil = Some(gpu.create_texture(&TextureDesc {
                label: format!("scene_cache_2d_slot{slot_idx}_depth_stencil"),
                width: w,
                height: h,
                format: TextureFormat::Depth24PlusStencil8,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            })?);
        }
        Ok(())
    }

    /// Acquires or reuses the [`SceneTarget2d`] for `active_size` given unzoomed `base_size`.
    pub fn acquire(
        &mut self,
        gpu: &mut GpuDevice,
        base_size: [u32; 2],
        active_size: [u32; 2],
        need_lamp_share: bool,
        need_depth_stencil: bool,
    ) -> Result<SceneTarget2d, GpuError> {
        let bw = base_size[0].max(1);
        let bh = base_size[1].max(1);
        let aw = active_size[0].max(1);
        let ah = active_size[1].max(1);
        if bw == 0 || bh == 0 || aw == 0 || ah == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "SceneCache2d::acquire",
                detail: "scene target dimensions must be non-zero".to_owned(),
            });
        }
        self.clock = self.clock.wrapping_add(1);
        let now = self.clock;

        // If the unzoomed base resolution changed, invalidate pinned slot 0 and zoomed slots 1..4.
        if self.base_size != [0, 0] && self.base_size != [bw, bh] {
            for slot_opt in &mut self.slots {
                if let Some(old) = slot_opt.take() {
                    let _ = Self::destroy_slot_textures(gpu, old.target);
                    self.stats.evictions = self.stats.evictions.saturating_add(1);
                }
            }
        }
        self.base_size = [bw, bh];

        if [aw, ah] == [bw, bh] {
            if let Some(slot0) = &mut self.slots[0]
                && slot0.target.size == [bw, bh]
            {
                Self::ensure_optional_attachments(
                    gpu,
                    &mut slot0.target,
                    0,
                    need_lamp_share,
                    need_depth_stencil,
                )?;
                slot0.last_used_tick = now;
                self.stats.hits = self.stats.hits.saturating_add(1);
                return Ok(slot0.target);
            }
            if let Some(old) = self.slots[0].take() {
                let _ = Self::destroy_slot_textures(gpu, old.target);
                self.stats.evictions = self.stats.evictions.saturating_add(1);
            }
            let color = gpu.create_texture(&TextureDesc {
                label: "scene_cache_2d_slot0_color".to_owned(),
                width: bw,
                height: bh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            })?;
            let mut target = SceneTarget2d {
                color,
                lamp_share: None,
                depth_stencil: None,
                size: [bw, bh],
            };
            if let Err(err) = Self::ensure_optional_attachments(
                gpu,
                &mut target,
                0,
                need_lamp_share,
                need_depth_stencil,
            ) {
                let _ = Self::destroy_slot_textures(gpu, target);
                return Err(err);
            }
            self.slots[0] = Some(SceneCacheSlot2d {
                target,
                last_used_tick: now,
            });
            self.stats.allocations = self.stats.allocations.saturating_add(1);
            return Ok(target);
        }

        // Zoomed target (`[aw, ah] != [bw, bh]`): search LRU slots `1..SCENE_SLOTS_2D`.
        for idx in 1..SCENE_SLOTS_2D {
            if let Some(slot) = &mut self.slots[idx]
                && slot.target.size == [aw, ah]
            {
                Self::ensure_optional_attachments(
                    gpu,
                    &mut slot.target,
                    idx,
                    need_lamp_share,
                    need_depth_stencil,
                )?;
                slot.last_used_tick = now;
                self.stats.hits = self.stats.hits.saturating_add(1);
                return Ok(slot.target);
            }
        }

        let target_idx =
            if let Some(empty_idx) = (1..SCENE_SLOTS_2D).find(|&i| self.slots[i].is_none()) {
                empty_idx
            } else {
                let lru_idx = (1..SCENE_SLOTS_2D)
                    .min_by_key(|&i| self.slots[i].map_or(0, |s| s.last_used_tick))
                    .unwrap_or(1);
                if let Some(evicted) = self.slots[lru_idx].take() {
                    let _ = Self::destroy_slot_textures(gpu, evicted.target);
                    self.stats.evictions = self.stats.evictions.saturating_add(1);
                }
                lru_idx
            };

        let color = gpu.create_texture(&TextureDesc {
            label: format!("scene_cache_2d_slot{target_idx}_color"),
            width: aw,
            height: ah,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        let mut target = SceneTarget2d {
            color,
            lamp_share: None,
            depth_stencil: None,
            size: [aw, ah],
        };
        if let Err(err) = Self::ensure_optional_attachments(
            gpu,
            &mut target,
            target_idx,
            need_lamp_share,
            need_depth_stencil,
        ) {
            let _ = Self::destroy_slot_textures(gpu, target);
            return Err(err);
        }
        self.slots[target_idx] = Some(SceneCacheSlot2d {
            target,
            last_used_tick: now,
        });
        self.stats.allocations = self.stats.allocations.saturating_add(1);
        Ok(target)
    }

    /// Releases all GPU textures held across all 4 slots.
    pub fn destroy(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        let mut first_err = None;
        for slot_opt in &mut self.slots {
            if let Some(old) = slot_opt.take()
                && let Err(e) = Self::destroy_slot_textures(gpu, old.target)
                && first_err.is_none()
            {
                first_err = Some(e);
            }
        }
        self.base_size = [0, 0];
        if let Some(err) = first_err {
            return Err(err);
        }
        Ok(())
    }
}

/// Fixed 2D/2.5D/3D-coexistence frame execution contract (`engine_render::phases::RenderPhase` parity).
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderPhase2d {
    /// Phase 1 (`ORDERED[0]`): Optional 3D opaque/forward render (`Route A2` scene target or `Route B` native).
    Opaque3d = 0,
    /// `R8Unorm` shadow/proxy mask pass (`Off` 2D shadows or `ProxyMask` analytic 2.5D mask).
    ShadowMask = 1,
    /// `Rgba8Unorm` + `Depth16Unorm` (`CompareOp::Greater`) directional 2.5D height & group maps.
    Occlusion = 2,
    /// Phase 2 (`ORDERED[1]`): Primary 2D/2.5D scene draw (`Lit2dPass` + 8-channel stencil masks + oblique meshes).
    World2d = 3,
    /// Phase 3 (`ORDERED[2]`): Pre-composite unlit particles + 3D-LUT `Grade2dPass` (deferred post-overlay on Route B).
    LightingAndGrade = 4,
    /// Phase 4 (`ORDERED[3]`): Screen transition (`Fade`, `Wipe`, `Mosaic`, WCAG `Flash`, or custom).
    Transition = 5,
    /// Phase 5 (`ORDERED[4]`): Sub-texel integer or 4-tap sharp-bilinear `SceneTarget` upscale (`CompositeUpscaler2d`).
    Composite = 6,
    /// Phase 6 (`ORDERED[5]`, `POST_STACK[0]`): Native-resolution additive banded `PostLights` + custom materials.
    PostLights = 7,
    /// Phase 7 (`ORDERED[6]`, `POST_STACK[1]`): Native-aperture `PostContact2d` ground ellipses + custom materials.
    PostContactShadows = 8,
    /// Phase 8 (`ORDERED[7]`, `POST_STACK[2]`): World-anchored Dual-Filter Kawase `WorldBloom2dPass` + custom materials.
    PostBloom = 9,
    /// Phase 9 (`ORDERED[8]`, `POST_STACK[3]`): Screen-Y ground-plane `GroundFocus2d` DoF + custom materials.
    PostDepthOfField = 10,
    /// Phase 10 (`ORDERED[9]`, `POST_STACK[4]`): Fused native-resolution `PostResolve2dPass` + custom `PostFog` materials.
    PostFog = 11,
    /// Legacy alias for screen overlays.
    ScreenOverlay = 12,
    /// Phase 11 (`ORDERED[10]`): Crisp native-resolution HUD / UI pass (`UiLayer2dPass`).
    Ui = 13,
    /// Phase 12 (`ORDERED[11]`): Studio/profiler debug overlay pass (`OverlayPass2d`, gated by `include_debug_overlay`).
    DebugOverlay = 14,
}

impl RenderPhase2d {
    /// Alias matching `engine_render::phases::RenderPhase::CompositeUpscale`.
    #[allow(non_upper_case_globals)]
    pub const CompositeUpscale: Self = Self::Composite;

    /// Canonical 12-phase frame execution order (`ADR-0010` §4 & `engine_render::phases::RenderPhase::ORDERED` parity).
    pub const ORDERED: [Self; 12] = [
        Self::Opaque3d,
        Self::World2d,
        Self::LightingAndGrade,
        Self::Transition,
        Self::Composite,
        Self::PostLights,
        Self::PostContactShadows,
        Self::PostBloom,
        Self::PostDepthOfField,
        Self::PostFog,
        Self::Ui,
        Self::DebugOverlay,
    ];

    /// Canonical 5-stage native-resolution post-composite stack (`engine_render::phases::RenderPhase::POST_STACK` parity).
    pub const POST_STACK: [Self; 5] = [
        Self::PostLights,
        Self::PostContactShadows,
        Self::PostBloom,
        Self::PostDepthOfField,
        Self::PostFog,
    ];

    /// Target resolution space of this phase under optional 3D coexistence `route`.
    #[must_use]
    pub const fn resolution(self, route: Option<Opaque3dRoute2d>) -> PhaseResolution2d {
        match self {
            Self::Opaque3d => match route {
                Some(Opaque3dRoute2d::Native) => PhaseResolution2d::Native,
                Some(
                    Opaque3dRoute2d::ObliqueSharedDepth | Opaque3dRoute2d::PixelArtSceneTarget,
                )
                | None => PhaseResolution2d::Internal,
            },
            Self::ShadowMask | Self::Occlusion | Self::World2d => PhaseResolution2d::Internal,
            Self::LightingAndGrade | Self::Transition => match route {
                Some(Opaque3dRoute2d::Native) => PhaseResolution2d::Native,
                Some(
                    Opaque3dRoute2d::ObliqueSharedDepth | Opaque3dRoute2d::PixelArtSceneTarget,
                )
                | None => PhaseResolution2d::Internal,
            },
            Self::Ui => PhaseResolution2d::Ui,
            Self::Composite
            | Self::PostLights
            | Self::PostContactShadows
            | Self::PostBloom
            | Self::PostDepthOfField
            | Self::PostFog
            | Self::ScreenOverlay
            | Self::DebugOverlay => PhaseResolution2d::Native,
        }
    }
}

/// Authored `Stage::Post*` material bound to one stage in [`RenderPhase2d::POST_STACK`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegisteredPostMaterial2d {
    /// Target post-processing phase in [`RenderPhase2d::POST_STACK`].
    pub phase: RenderPhase2d,
    /// Registered material ID in [`MaterialLibrary2d`].
    pub material_id: String,
    /// Optional parameter overrides for this draw.
    #[serde(default)]
    pub overrides: BTreeMap<String, Parameter>,
}

/// Master toggle and global intensity for post-composite 2D lights (`Off`/`ProxyMask`) and
/// `LightGlow2d` halos + local-lamp scale (`Lit`) (`engine_render::look::LightSettings` parity).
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

/// Global 2D wind settings driving GPU particle drift and foliage sway (`engine_render::look::WindSettings` parity).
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

/// Unified 2D/2.5D Look-stack settings (`engine_render::look::LookSettings` parity).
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

/// Per-frame resolved Look-stack activation flags (`engine_render::look::ActiveLook` parity).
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
    /// `Stage::Surface` cache telemetry (`active_pages == 0, total_bytes == 0` when unused).
    #[serde(default)]
    pub surface_cache: SurfaceCacheReport2d,
    /// `true` when `RenderPhase2d::Transition` recorded GPU work on `scene_target`.
    #[serde(default)]
    pub transition_executed: bool,
    /// Contact shadow ellipses rendered in `RenderPhase2d::PostContactShadows`.
    #[serde(default)]
    pub post_contact_ellipses: u32,
    /// `true` when `GroundFocus2d` DoF executed in `RenderPhase2d::PostDepthOfField`.
    #[serde(default)]
    pub post_dof_executed: bool,
    /// Authored `Stage::Post*` material draws encoded across [`RenderPhase2d::POST_STACK`].
    #[serde(default)]
    pub custom_post_draws: u32,
    /// Hardware stencil cutout mask instances uploaded in `RenderPhase2d::World2d`.
    #[serde(default)]
    pub mask_instances: u32,
    /// Hardware stencil cutout mask draw batches executed in `RenderPhase2d::World2d`.
    #[serde(default)]
    pub mask_draws: u32,
    /// Debug/editor overlay draws encoded in `RenderPhase2d::DebugOverlay` (`0` on clean `S1` captures).
    #[serde(default)]
    pub debug_overlay_draws: u32,
}

impl LookFrameStats2d {
    /// Conservative fixed-width `u32` total GPU draw-call count across all executed phases in this
    /// frame (feeding [`engine_gpu::GpuDiagnosticsSnapshot::draw_calls_last_frame`]).
    #[must_use]
    pub fn total_draw_calls_estimate(&self) -> u32 {
        let mut draws = 0_u32;
        draws = draws.saturating_add(self.executed_phases.len().try_into().unwrap_or(u32::MAX));
        draws = draws.saturating_add(self.lighting.occlusion_maps_built);
        draws = draws.saturating_add(u32::from(self.lighting.shadow_resolved));
        draws = draws.saturating_add(self.bloom_levels.saturating_mul(2));
        draws = draws.saturating_add(self.custom_post_draws);
        draws = draws.saturating_add(self.mask_draws);
        draws = draws.saturating_add(self.debug_overlay_draws);
        draws
    }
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

/// Optional authored-material, `SurfaceCache2d`, `Transition2dPass`, and 5-stage `POST_STACK`
/// frame inputs for [`LookPasses2d::encode_frame_with_materials`] and
/// [`LookPasses2d::render_frame_with_materials`].
#[derive(Default)]
pub struct LookFrameMaterials2d<'a> {
    /// Shared ring-backed [`MaterialLibrary2d`] executing `Stage::Surface` and `Stage::Post*` shaders.
    pub library: Option<&'a mut MaterialLibrary2d>,
    /// Optional budgeted [`SurfaceCache2d`] caching shaded sprite frames across frames.
    pub surface_cache: Option<&'a mut SurfaceCache2d>,
    /// Contiguous `[start, end)` sprite spans shaded for `Lit2dPass` while physical shadow/occlusion
    /// casters keep raw unshaded art.
    pub surface_spans: &'a [SurfaceSpan2d],
    /// Optional pre-composite scene-texel [`TransitionRequest2d`] (`Fade`, `Wipe`, `Mosaic`,
    /// WCAG-gated `Flash`, or `CustomMaterial`).
    pub transition: Option<&'a TransitionRequest2d>,
    /// Optional native-aperture `PostContactShadows` (`contacts` + `contact_color`) and
    /// `PostDepthOfField` (`GroundFocus2d`).
    pub post_effects: Option<&'a PostEffects2d>,
    /// Optional `f64` world-space foot contact shadow ellipses (`+100 km`-invariant), projected
    /// automatically into normalized active-aperture [`PostContact2d`] ellipses.
    pub world_contacts: &'a [PostContactWorld2d],
    /// Ordered custom `Stage::Post*` materials bound to stages in [`RenderPhase2d::POST_STACK`],
    /// scissored strictly to `[layout.dst_origin_px, layout.dst_size_px]` so letterbox bars stay `[0, 0, 0, 255]`.
    pub custom_post_materials: &'a [RegisteredPostMaterial2d],
    /// Optional 8-channel hardware stencil cutout writers ([`LitSpriteMaskInput2d`]) drawn before
    /// stencil-tested `VisibleInsideMask` / `VisibleOutsideMask` [`LitSpriteInput2d`] receivers.
    pub sprite_masks: &'a [LitSpriteMaskInput2d],
}

/// Lazy, zero-overhead-when-disabled 2.5D Look-stack frame orchestrator
/// (`engine_render::look_passes::LookPasses` parity).
#[derive(Default)]
pub struct LookPasses2d {
    shadow_directions: ShadowDirections2d,
    shadow_pass: Option<Shadow2dPass>,
    proxy_mask_pass: Option<ProxyMask2dPass>,
    occlusion_pass: Option<OcclusionMap2dPass>,
    lit_pass: Option<Lit2dPass>,
    particle_pass: Option<Particle2dPass>,
    grade_pass: Option<Grade2dPass>,
    transition_pass: Option<Transition2dPass>,
    composite: Option<CompositeUpscaler2d>,
    post_lights_pass: Option<PostLights2dPass>,
    post_screen_effects_pass: Option<PostScreenEffects2dPass>,
    world_bloom_pass: Option<WorldBloom2dPass>,
    post_resolve_pass: Option<PostResolve2dPass>,
    ui_pass: Option<UiLayer2dPass>,
    post_target_tex: Option<(TextureHandle, [u32; 2])>,
    post_fog_scratch_tex: Option<(TextureHandle, [u32; 2])>,
    scratch_shadow_casters: Vec<ShadowCasterInput2d>,
    scratch_casters: Vec<ProxyCasterInput2d>,
    scratch_shaded_sprites: Vec<LitSpriteInput2d>,
    scratch_post_lights: Vec<ExtractedPostLight2d>,
    scratch_light_instances: Vec<LightInstance2d>,
    scratch_post_contacts: Vec<PostContact2d>,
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

    fn ensure_post_fog_scratch(
        &mut self,
        gpu: &mut GpuDevice,
        size: [u32; 2],
    ) -> Result<TextureHandle, GpuError> {
        let w = size[0].max(1);
        let h = size[1].max(1);
        if let Some((tex, sz)) = self.post_fog_scratch_tex
            && sz == [w, h]
        {
            return Ok(tex);
        }
        let tex = gpu.create_texture(&TextureDesc {
            label: "look_passes_2d_post_fog_scratch".to_owned(),
            width: w,
            height: h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        if let Some((old_tex, _)) = self.post_fog_scratch_tex.replace((tex, [w, h])) {
            let _ = gpu.destroy_texture(old_tex);
        }
        Ok(tex)
    }

    fn release_post_fog_scratch(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some((old_tex, _)) = self.post_fog_scratch_tex.take() {
            gpu.destroy_texture(old_tex)?;
        }
        Ok(())
    }

    fn clamped_aperture_rect(layout: &ViewportLayout2d) -> Option<[u32; 4]> {
        let [sw, sh] = layout.surface_size_px;
        if sw == 0 || sh == 0 {
            return None;
        }
        let ox = i64::from(layout.dst_origin_px[0]);
        let oy = i64::from(layout.dst_origin_px[1]);
        let dw = i64::from(layout.dst_size_px[0]);
        let dh = i64::from(layout.dst_size_px[1]);
        let x0 = ox.clamp(0, i64::from(sw));
        let y0 = oy.clamp(0, i64::from(sh));
        let x1 = ox.saturating_add(dw).clamp(0, i64::from(sw));
        let y1 = oy.saturating_add(dh).clamp(0, i64::from(sh));
        let w = u32::try_from(x1.saturating_sub(x0)).unwrap_or(0);
        let h = u32::try_from(y1.saturating_sub(y0)).unwrap_or(0);
        (w > 0 && h > 0).then(|| {
            [
                u32::try_from(x0).unwrap_or(0),
                u32::try_from(y0).unwrap_or(0),
                w,
                h,
            ]
        })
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
    /// LightingAndGrade (Particles + Grade) -> Composite -> PostLights -> PostBloom -> PostFog -> Ui`)
    /// onto `enc` without mid-frame submissions.
    pub fn encode_frame(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        frame: &LookFrame2d<'_>,
    ) -> Result<LookFrameStats2d, GpuError> {
        self.encode_frame_with_materials(gpu, enc, frame, None)
    }

    /// Encodes the complete 2D/2.5D Look pipeline including optional `Stage::Surface` [`SurfaceCache2d`]
    /// (with physical caster separation), [`Transition2dPass`], and the full 5-stage native +
    /// programmable [`RenderPhase2d::POST_STACK`] onto `enc` in a single atomic command buffer
    /// (zero mid-frame `gpu.try_submit`).
    pub fn encode_frame_with_materials(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        frame: &LookFrame2d<'_>,
        materials: Option<&mut LookFrameMaterials2d<'_>>,
    ) -> Result<LookFrameStats2d, GpuError> {
        self.encode_frame_with_phases(gpu, enc, frame, materials, None)
    }

    /// Full 12-phase [`RenderPhase2d::ORDERED`] encoder entry point supporting `Opaque3d`
    /// coexistence ([`Opaque3dRoute2d::PixelArtSceneTarget`] Route A2 and [`Opaque3dRoute2d::Native`]
    /// Route B), 8-channel stencil [`LitSpriteMaskInput2d`] writers,
    /// [`ZoomFrame2d`](crate::composite::ZoomFrame2d) letterbox bar
    /// isolation, and the `ADR-0011` `S1` [`LookFramePhases2d::include_debug_overlay`] gate.
    #[allow(clippy::too_many_lines)]
    pub fn encode_frame_with_phases(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        frame: &LookFrame2d<'_>,
        mut materials: Option<&mut LookFrameMaterials2d<'_>>,
        mut phases: Option<&mut LookFramePhases2d<'_>>,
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
        if let Some(tp) = &mut self.transition_pass {
            tp.begin_frame(gpu);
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
        if let Some(mat_ctx) = materials.as_deref_mut()
            && let Some(lib) = mat_ctx.library.as_deref_mut()
        {
            lib.begin_frame(gpu);
        }

        let mut active =
            ActiveLook2d::resolve_with_lut(frame.settings, frame.grade_lut_a.is_some());
        let opaque_route = phases
            .as_ref()
            .and_then(|p| p.opaque_3d.as_ref().map(|(r, _)| *r));
        if opaque_route.is_some() {
            // `ADR-0010` §4: 3D coexistence suppresses 2D `PostLights` and 2D `PostFog` while
            // keeping `Grade2dPass`, `Transition2dPass`, `WorldBloom2dPass`, `Ui`, and `DebugOverlay`.
            active.lights = false;
            active.fog = false;
            if opaque_route == Some(Opaque3dRoute2d::Native) {
                // On Route B (`Native`), `Grade2dPass` runs once post-overlay on native `post_target`.
                active.light_grade_bypass = false;
            }
        }
        let eff_sub_texel_frac = if opaque_route == Some(Opaque3dRoute2d::PixelArtSceneTarget) {
            // Route A2 pins `shift = [0, 0]` so 3D `[1, 1, W*D, H*D]` aligns texel-for-texel.
            [0.0, 0.0]
        } else {
            frame.sub_texel_frac
        };
        let mut bar_rgba = frame.layout.bar_rgba8;
        bar_rgba[3] = 255;
        let bar_clear_unorm = composite_clear_color_2d(bar_rgba, false);
        let bar_clear_out = composite_clear_color_2d(bar_rgba, frame.output_format.is_srgb());
        let base_scissor = frame
            .layout
            .scissor_rect_px
            .and_then(|sc| intersect_scissor_2d(sc, [0, 0, out_w, out_h], [out_w, out_h]));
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
        let has_oblique_meshes = !frame.oblique_meshes.is_empty()
            || opaque_route == Some(Opaque3dRoute2d::ObliqueSharedDepth);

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
                        enc,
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
                    enc,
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

        // Phase 1 (`ORDERED[0]`): Optional `Opaque3d` coexistence (`Route A2` or `Route B`, `ADR-0010` §4).
        let mut route_b_post_target: Option<TextureHandle> = None;
        if let Some(ph_ctx) = phases.as_deref_mut()
            && let Some((route, encode_3d)) = ph_ctx.opaque_3d.as_mut()
        {
            match *route {
                Opaque3dRoute2d::ObliqueSharedDepth => {
                    // Route A1 (`ADR-0010` §4.1.1): interleaved inside `Lit2dPass` sharing one
                    // `Depth24PlusStencil8` `(Y + H)` Z-buffer across 2D ground, 3D opaque/mask,
                    // 2D crossing cards, and 3D transparent draws.
                    executed_phases.push(RenderPhase2d::Opaque3d);
                }
                Opaque3dRoute2d::PixelArtSceneTarget => {
                    let mut clear_atts = vec![ColorAttachment::clear_texture(
                        frame.scene_target,
                        frame.clear_scene.unwrap_or(ClearColor::BLACK),
                    )];
                    if let Some(share_tex) = lamp_share_target {
                        clear_atts.push(ColorAttachment::clear_texture(
                            share_tex,
                            ClearColor::TRANSPARENT,
                        ));
                    }
                    enc.render_pass(
                        gpu,
                        None,
                        &RenderPassDesc {
                            label: "opaque3d_a2_scene_clear_2d".to_owned(),
                            color_attachments: clear_atts,
                            depth_attachment: None,
                        },
                        |_rp| Ok(()),
                    )?;
                    let inner_rect = if scene_w >= 3 && scene_h >= 3 {
                        [1, 1, scene_w - 2, scene_h - 2]
                    } else {
                        [0, 0, scene_w, scene_h]
                    };
                    encode_3d(
                        gpu,
                        enc,
                        Opaque3dEncodeContext2d {
                            route: Opaque3dRoute2d::PixelArtSceneTarget,
                            color_target: frame.scene_target,
                            color_format: TextureFormat::Rgba8Unorm,
                            lamp_share_target,
                            depth_stencil_target: None,
                            shared_depth_stage: None,
                            target_size: [scene_w, scene_h],
                            viewport_rect: inner_rect,
                            scissor_rect: inner_rect,
                        },
                    )?;
                    executed_phases.push(RenderPhase2d::Opaque3d);
                }
                Opaque3dRoute2d::Native => {
                    let pt = self.ensure_post_target(gpu, [out_w, out_h])?;
                    route_b_post_target = Some(pt);
                    enc.render_pass(
                        gpu,
                        None,
                        &RenderPassDesc {
                            label: "opaque3d_b_post_clear_2d".to_owned(),
                            color_attachments: vec![ColorAttachment::clear_texture(
                                pt,
                                bar_clear_unorm,
                            )],
                            depth_attachment: None,
                        },
                        |_rp| Ok(()),
                    )?;
                    let b_rect = base_scissor
                        .or_else(|| Self::clamped_aperture_rect(frame.layout))
                        .unwrap_or([0, 0, out_w, out_h]);
                    encode_3d(
                        gpu,
                        enc,
                        Opaque3dEncodeContext2d {
                            route: Opaque3dRoute2d::Native,
                            color_target: pt,
                            color_format: TextureFormat::Rgba8Unorm,
                            lamp_share_target: None,
                            depth_stencil_target: None,
                            shared_depth_stage: None,
                            target_size: [out_w, out_h],
                            viewport_rect: b_rect,
                            scissor_rect: b_rect,
                        },
                    )?;
                    executed_phases.push(RenderPhase2d::Opaque3d);
                }
            }
        }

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

        let sprite_masks_slice: &[LitSpriteMaskInput2d] =
            materials.as_ref().map_or(&[], |m| m.sprite_masks);
        let eff_world_clear = match opaque_route {
            Some(Opaque3dRoute2d::PixelArtSceneTarget) => None,
            Some(Opaque3dRoute2d::Native) => Some(ClearColor::TRANSPARENT),
            Some(Opaque3dRoute2d::ObliqueSharedDepth) | None => frame.clear_scene,
        };
        let should_encode_world = active.lit
            || !frame.sprites.is_empty()
            || !sprite_masks_slice.is_empty()
            || !frame.oblique_meshes.is_empty()
            || opaque_route == Some(Opaque3dRoute2d::ObliqueSharedDepth)
            || eff_world_clear.is_some();

        // Physical caster separation (`engine_render::look_passes::LookFrame::caster_sprites()` parity):
        // `Shadow2dPass`, `ProxyMask2dPass`, and `OcclusionMap2dPass` above consumed `frame.sprites`
        // (authored unshaded textures + palettes). Now `SurfaceCache2d` repaints only `Lit2dPass`
        // display albedo when `surface_spans` is non-empty!
        let mut surface_cache_report = SurfaceCacheReport2d::default();
        let mut use_shaded_sprites = false;
        if should_encode_world
            && !frame.sprites.is_empty()
            && let Some(mat_ctx) = materials.as_deref_mut()
            && !mat_ctx.surface_spans.is_empty()
            && let (Some(lib), Some(cache)) = (
                mat_ctx.library.as_deref_mut(),
                mat_ctx.surface_cache.as_deref_mut(),
            )
        {
            surface_cache_report = cache.prepare_lit_sprites(
                gpu,
                enc,
                lib,
                frame.sprites,
                mat_ctx.surface_spans,
                &mut self.scratch_shaded_sprites,
            )?;
            use_shaded_sprites = true;
        }
        let lit_sprites_slice: &[LitSpriteInput2d] = if use_shaded_sprites {
            &self.scratch_shaded_sprites
        } else {
            frame.sprites
        };

        let mut mask_instances = 0_u32;
        let mut mask_draws = 0_u32;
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
            let sprite_masks_for_lit: &[LitSpriteMaskInput2d] =
                materials.as_ref().map_or(&[], |m| m.sprite_masks);
            let lit_frame = LitFrame2d {
                color_target: frame.scene_target,
                clear_color: eff_world_clear,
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
                sprites: lit_sprites_slice,
                oblique_meshes: frame.oblique_meshes,
            };
            let lit_stats = if opaque_route == Some(Opaque3dRoute2d::ObliqueSharedDepth)
                && let Some(ph_ctx) = phases.as_deref_mut()
                && let Some((_, encode_3d)) = ph_ctx.opaque_3d.as_mut()
            {
                let mut shared_cb = |g: &mut GpuDevice,
                                     e: &mut FrameEncoder,
                                     sctx: ObliqueSharedDepthContext2d|
                 -> Result<(), GpuError> {
                    let full_rect = [0, 0, sctx.target_size[0], sctx.target_size[1]];
                    encode_3d(
                        g,
                        e,
                        Opaque3dEncodeContext2d {
                            route: Opaque3dRoute2d::ObliqueSharedDepth,
                            color_target: sctx.color_target,
                            color_format: TextureFormat::Rgba8Unorm,
                            lamp_share_target: sctx.lamp_share_target,
                            depth_stencil_target: Some(sctx.depth_stencil_target),
                            shared_depth_stage: Some(sctx.stage),
                            target_size: sctx.target_size,
                            viewport_rect: full_rect,
                            scissor_rect: full_rect,
                        },
                    )
                };
                lit.prepare_and_encode_with_masks_and_shared_3d(
                    gpu,
                    enc,
                    &lit_frame,
                    sprite_masks_for_lit,
                    in_pass_shadow_resolve,
                    Some(&mut shared_cb),
                )?
            } else {
                lit.prepare_and_encode_with_masks(
                    gpu,
                    enc,
                    &lit_frame,
                    sprite_masks_for_lit,
                    in_pass_shadow_resolve,
                )?
            };
            mask_instances = lit_stats.mask_instances;
            mask_draws = lit_stats.mask_draws;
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

        let defer_grade_and_transition_to_route_b = opaque_route == Some(Opaque3dRoute2d::Native);
        let mut grade_executed = false;
        if !defer_grade_and_transition_to_route_b
            && active.grade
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

        if !defer_grade_and_transition_to_route_b
            && (active.lit || particle_instances > 0 || grade_executed)
        {
            executed_phases.push(RenderPhase2d::LightingAndGrade);
        }

        // Exact `f64` world-space top-left of the active viewport (accounting for the 1-density-texel
        // sub-texel margin + fractional `eff_sub_texel_frac`):
        #[allow(clippy::cast_precision_loss)]
        let scene_origin_world_f64 = [
            w0_f64[0] + (rem_x as f64) / (scene_zoom_u64 as f64),
            w0_f64[1] + (rem_y as f64) / (scene_zoom_u64 as f64),
        ];
        let clean_sub_x = if eff_sub_texel_frac[0].is_finite() {
            f64::from(eff_sub_texel_frac[0].clamp(0.0, 1.0))
        } else {
            0.0
        };
        let clean_sub_y = if eff_sub_texel_frac[1].is_finite() {
            f64::from(eff_sub_texel_frac[1].clamp(0.0, 1.0))
        } else {
            0.0
        };
        let active_view_origin_world_f64 = [
            scene_origin_world_f64[0] + (1.0 + clean_sub_x) / f64::from(art_zoom),
            scene_origin_world_f64[1] + (1.0 + clean_sub_y) / f64::from(art_zoom),
        ];
        let active_view_size_world_f64 = [
            f64::from(frame.layout.logical_size_px[0].max(1)) / f64::from(art_zoom),
            f64::from(frame.layout.logical_size_px[1].max(1)) / f64::from(art_zoom),
        ];
        #[allow(clippy::cast_precision_loss)]
        let post_mat_view = PostMaterialView2d {
            camera_origin_world_px: active_view_origin_world_f64,
            zoom: scene_zoom_u64 as f32,
            time_sec: if frame.globals_vec4[0].is_finite() {
                f64::from(frame.globals_vec4[0])
            } else {
                0.0
            },
            dt_sec: if frame.globals_vec4[1].is_finite() {
                frame.globals_vec4[1].max(0.0)
            } else {
                0.0
            },
            progress: 0.0,
        };

        // 3.5. RenderPhase2d::Transition on `scene_target` (pixel-art texel space, BEFORE `Composite`
        //      and BEFORE `RenderPhase2d::Ui` so Mosaic blocks snap to scene texels, letterbox bars
        //      stay `[0, 0, 0, 255]`, and HUD/UI stays crisp above wipes/fades).
        let mut transition_executed = false;
        let has_transition_req = materials.as_ref().is_some_and(|m| m.transition.is_some());
        if !defer_grade_and_transition_to_route_b && has_transition_req {
            if self.transition_pass.is_none() {
                self.transition_pass = Some(Transition2dPass::new(gpu)?);
            }
            let tp = self
                .transition_pass
                .as_mut()
                .expect("transition_pass ensured");
            let mat_ctx = materials.as_deref_mut().expect("checked above");
            let req = mat_ctx.transition.expect("checked above");
            transition_executed = tp.encode(
                gpu,
                enc,
                frame.scene_target,
                [scene_w, scene_h],
                None,
                frame.settings.reduced_motion,
                req,
                mat_ctx.library.as_deref_mut(),
                post_mat_view,
            )?;
            if transition_executed {
                executed_phases.push(RenderPhase2d::Transition);
            } else {
                tp.release_snapshot(gpu)?;
            }
        } else if !defer_grade_and_transition_to_route_b && let Some(tp) = &mut self.transition_pass
        {
            tp.release_snapshot(gpu)?;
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

        // Assemble `PostContactShadows` (`post_effects.contacts` + `+100 km`-projected `world_contacts`)
        // and `PostDepthOfField` (`GroundFocus2d`), plus custom `Stage::Post*` material checks.
        self.scratch_post_contacts.clear();
        let mut contact_color = [0.0_f32, 0.0, 0.0, 0.35];
        let mut active_focus = None;
        let mut has_custom_post = false;
        let q = frame.settings.quality;
        if q != LookQuality2d::Off
            && opaque_route.is_none()
            && let Some(mat_ctx) = materials.as_ref()
        {
            if let Some(pe) = mat_ctx.post_effects {
                contact_color = pe.contact_color;
                if q >= LookQuality2d::Low {
                    for c in pe.contacts.iter().copied().filter(PostContact2d::is_valid) {
                        if self.scratch_post_contacts.len() < MAX_POST_CONTACTS_2D {
                            self.scratch_post_contacts.push(c);
                        }
                    }
                }
                if q >= LookQuality2d::Medium {
                    active_focus = pe.active_focus();
                }
            }
            if q >= LookQuality2d::Low {
                for wc in mat_ctx.world_contacts {
                    if self.scratch_post_contacts.len() >= MAX_POST_CONTACTS_2D {
                        break;
                    }
                    if let Some(proj) = wc.project_to_aperture(
                        active_view_origin_world_f64,
                        active_view_size_world_f64,
                    ) {
                        self.scratch_post_contacts.push(proj);
                    }
                }
            }
        }
        if q != LookQuality2d::Off
            && let Some(mat_ctx) = materials.as_ref()
            && mat_ctx.library.is_some()
        {
            has_custom_post = mat_ctx.custom_post_materials.iter().any(|m| {
                if opaque_route.is_some() {
                    m.phase == RenderPhase2d::PostBloom
                } else {
                    RenderPhase2d::POST_STACK.contains(&m.phase)
                }
            });
        }
        let has_post_contacts = opaque_route.is_none()
            && contact_color[3].is_finite()
            && contact_color[3] > 0.0
            && !self.scratch_post_contacts.is_empty();
        let needs_post_chain = route_b_post_target.is_some()
            || active.needs_post_target()
            || has_post_contacts
            || active_focus.is_some()
            || has_custom_post;

        // 5. Composite + optional native-resolution 5-stage `POST_STACK`
        //    (`PostLights -> PostContactShadows -> PostBloom -> PostDepthOfField -> PostFog`).
        if self.composite.is_none() {
            self.composite = Some(CompositeUpscaler2d::new(gpu)?);
        }

        if !needs_post_chain {
            self.release_post_target(gpu)?;
            self.release_post_fog_scratch(gpu)?;
            let comp = self.composite.as_mut().expect("composite ensured");
            comp.encode_to_texture(
                gpu,
                enc,
                frame.scene_target,
                frame.output_target,
                frame.output_format,
                frame.layout,
                eff_sub_texel_frac,
            )?;
            executed_phases.push(RenderPhase2d::Composite);
            let ui_quads_drawn = self.encode_optional_ui(gpu, enc, frame, &mut executed_phases)?;
            let mut debug_overlay_draws = 0_u32;
            if let Some(ph_ctx) = phases.as_deref_mut()
                && ph_ctx.include_debug_overlay
                && let Some(ov) = ph_ctx.debug_overlay.as_deref_mut()
            {
                debug_overlay_draws = ov.encode_overlay(
                    gpu,
                    enc,
                    ph_ctx.overlay_ring.as_deref_mut(),
                    frame.output_target,
                    frame.output_format,
                    [out_w, out_h],
                )?;
                executed_phases.push(RenderPhase2d::DebugOverlay);
            }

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
                surface_cache: surface_cache_report,
                transition_executed,
                post_contact_ellipses: 0,
                post_dof_executed: false,
                custom_post_draws: 0,
                mask_instances,
                mask_draws,
                debug_overlay_draws,
            });
        }

        // Intermediate `Rgba8Unorm` `post_target` receives `Composite` (or `OverlayComposite` over
        // Route B native 3D), followed by `POST_STACK` and final `PostResolve` onto `output_target`.
        let post_target = match route_b_post_target {
            Some(pt) => pt,
            None => self.ensure_post_target(gpu, [out_w, out_h])?,
        };
        if defer_grade_and_transition_to_route_b {
            {
                let comp = self.composite.as_mut().expect("composite ensured");
                comp.encode_overlay_to_texture(
                    gpu,
                    enc,
                    frame.scene_target,
                    post_target,
                    TextureFormat::Rgba8Unorm,
                    frame.layout,
                    eff_sub_texel_frac,
                )?;
                executed_phases.push(RenderPhase2d::Composite);
            }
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
                        scene_target: post_target,
                        scene_size_texels: [out_w, out_h],
                        lut_a_texture: lut_a_tex,
                        lut_a_size,
                        lut_b: frame.grade_lut_b,
                        blend: frame.settings.grade.blend,
                        strength: frame.settings.grade.strength,
                        lamp_share_texture: None,
                        bypass: 0.0,
                    },
                )?;
                grade_executed = g_stats.executed;
            }
            if active.lit || particle_instances > 0 || grade_executed {
                executed_phases.push(RenderPhase2d::LightingAndGrade);
            }
            if has_transition_req {
                if self.transition_pass.is_none() {
                    self.transition_pass = Some(Transition2dPass::new(gpu)?);
                }
                let tp = self
                    .transition_pass
                    .as_mut()
                    .expect("transition_pass ensured");
                let mat_ctx = materials.as_deref_mut().expect("checked above");
                let req = mat_ctx.transition.expect("checked above");
                transition_executed = tp.encode(
                    gpu,
                    enc,
                    post_target,
                    [out_w, out_h],
                    base_scissor,
                    frame.settings.reduced_motion,
                    req,
                    mat_ctx.library.as_deref_mut(),
                    post_mat_view,
                )?;
                if transition_executed {
                    executed_phases.push(RenderPhase2d::Transition);
                } else {
                    tp.release_snapshot(gpu)?;
                }
            } else if let Some(tp) = &mut self.transition_pass {
                tp.release_snapshot(gpu)?;
            }
        } else {
            let comp = self.composite.as_mut().expect("composite ensured");
            comp.encode_to_texture(
                gpu,
                enc,
                frame.scene_target,
                post_target,
                TextureFormat::Rgba8Unorm,
                frame.layout,
                eff_sub_texel_frac,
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
            .map_or([0, 0], |ts| sub_pixel_shift_2d(eff_sub_texel_frac, ts));
        let clean_frac = [
            if eff_sub_texel_frac[0].is_finite() {
                eff_sub_texel_frac[0].clamp(0.0, 1.0)
            } else {
                0.0
            },
            if eff_sub_texel_frac[1].is_finite() {
                eff_sub_texel_frac[1].clamp(0.0, 1.0)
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

        let aperture_rect = match (Self::clamped_aperture_rect(frame.layout), base_scissor) {
            (Some(ap), Some(sc)) => intersect_scissor_2d(ap, sc, [out_w, out_h]),
            (ap, _) => ap,
        };
        let mut custom_post_draws = 0_u32;

        // Stage 1 / POST_STACK[0]: PostLights (built-in + custom PostLights materials)
        let mut post_light_instances = 0_u32;
        let mut post_lights_phase_ran = false;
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
                post_light_instances = pl_pass.apply_scissored(
                    gpu,
                    enc,
                    post_target,
                    &post_view,
                    &self.scratch_light_instances,
                    frame.layout.scissor_rect_px,
                )?;
                if post_light_instances > 0 {
                    post_lights_phase_ran = true;
                }
            }
        }
        if opaque_route.is_none()
            && has_custom_post
            && let Some(rect) = aperture_rect
            && let Some(mat_ctx) = materials.as_deref_mut()
            && let Some(lib) = mat_ctx.library.as_deref_mut()
        {
            for cm in mat_ctx
                .custom_post_materials
                .iter()
                .filter(|m| m.phase == RenderPhase2d::PostLights)
            {
                lib.encode_post_material_with_view(
                    gpu,
                    enc,
                    &cm.material_id,
                    &cm.overrides,
                    post_target,
                    Some(rect),
                    post_mat_view,
                )?;
                custom_post_draws = custom_post_draws.saturating_add(1);
                post_lights_phase_ran = true;
            }
        }
        if post_lights_phase_ran {
            executed_phases.push(RenderPhase2d::PostLights);
        }

        // Stage 2 / POST_STACK[1]: PostContactShadows (built-in ellipses + custom PostContactShadows materials)
        let mut post_contact_ellipses = 0_u32;
        let mut post_contacts_phase_ran = false;
        if has_post_contacts && let Some(rect) = aperture_rect {
            if self.post_screen_effects_pass.is_none() {
                self.post_screen_effects_pass = Some(PostScreenEffects2dPass::new(gpu)?);
            }
            let se = self
                .post_screen_effects_pass
                .as_mut()
                .expect("post_screen_effects_pass ensured");
            if se.encode_contacts(
                gpu,
                enc,
                post_target,
                [out_w, out_h],
                rect,
                &self.scratch_post_contacts,
                contact_color,
            )? {
                post_contact_ellipses =
                    u32::try_from(self.scratch_post_contacts.len()).unwrap_or(u32::MAX);
                post_contacts_phase_ran = true;
            }
        }
        if opaque_route.is_none()
            && has_custom_post
            && let Some(rect) = aperture_rect
            && let Some(mat_ctx) = materials.as_deref_mut()
            && let Some(lib) = mat_ctx.library.as_deref_mut()
        {
            for cm in mat_ctx
                .custom_post_materials
                .iter()
                .filter(|m| m.phase == RenderPhase2d::PostContactShadows)
            {
                lib.encode_post_material_with_view(
                    gpu,
                    enc,
                    &cm.material_id,
                    &cm.overrides,
                    post_target,
                    Some(rect),
                    post_mat_view,
                )?;
                custom_post_draws = custom_post_draws.saturating_add(1);
                post_contacts_phase_ran = true;
            }
        }
        if post_contacts_phase_ran {
            executed_phases.push(RenderPhase2d::PostContactShadows);
        }

        // Stage 3 / POST_STACK[2]: PostBloom (world-anchored Kawase pyramid + custom PostBloom materials)
        let mut bloom_glow_tex: Option<TextureHandle> = None;
        let mut bloom_l0_vec = [1.0_f32, 1.0, 0.0, 0.0];
        let mut bloom_levels = 0_u32;
        let mut post_bloom_phase_ran = false;
        let bloom_uses_native_post = opaque_route == Some(Opaque3dRoute2d::Native);
        if active.bloom {
            if self.world_bloom_pass.is_none() {
                self.world_bloom_pass = Some(WorldBloom2dPass::new(gpu)?);
            }
            let wb = self
                .world_bloom_pass
                .as_mut()
                .expect("world_bloom_pass ensured");
            let (bloom_src, bloom_sz, bloom_origin, bloom_dens) = if bloom_uses_native_post {
                (post_target, [out_w, out_h], [0_i64, 0_i64], 1_u32)
            } else {
                (
                    frame.scene_target,
                    [scene_w, scene_h],
                    frame.target_origin_texels,
                    density,
                )
            };
            if let Some(prepared) = wb.encode_glow(
                gpu,
                enc,
                bloom_src,
                bloom_sz,
                bloom_origin,
                bloom_dens,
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
                post_bloom_phase_ran = true;
            }
        }
        if has_custom_post
            && let Some(rect) = aperture_rect
            && let Some(mat_ctx) = materials.as_deref_mut()
            && let Some(lib) = mat_ctx.library.as_deref_mut()
        {
            for cm in mat_ctx
                .custom_post_materials
                .iter()
                .filter(|m| m.phase == RenderPhase2d::PostBloom)
            {
                lib.encode_post_material_with_view(
                    gpu,
                    enc,
                    &cm.material_id,
                    &cm.overrides,
                    post_target,
                    Some(rect),
                    post_mat_view,
                )?;
                custom_post_draws = custom_post_draws.saturating_add(1);
                post_bloom_phase_ran = true;
            }
        }
        if post_bloom_phase_ran {
            executed_phases.push(RenderPhase2d::PostBloom);
        }

        // Stage 4 / POST_STACK[3]: PostDepthOfField (GroundFocus2d + custom PostDepthOfField materials)
        let mut post_dof_executed = false;
        let mut post_dof_phase_ran = false;
        if let (Some(focus), Some(rect)) = (active_focus, aperture_rect) {
            if self.post_screen_effects_pass.is_none() {
                self.post_screen_effects_pass = Some(PostScreenEffects2dPass::new(gpu)?);
            }
            let se = self
                .post_screen_effects_pass
                .as_mut()
                .expect("post_screen_effects_pass ensured");
            if se.encode_ground_focus_dof(gpu, enc, post_target, [out_w, out_h], rect, focus)? {
                post_dof_executed = true;
                post_dof_phase_ran = true;
            }
        }
        if opaque_route.is_none()
            && has_custom_post
            && let Some(rect) = aperture_rect
            && let Some(mat_ctx) = materials.as_deref_mut()
            && let Some(lib) = mat_ctx.library.as_deref_mut()
        {
            for cm in mat_ctx
                .custom_post_materials
                .iter()
                .filter(|m| m.phase == RenderPhase2d::PostDepthOfField)
            {
                lib.encode_post_material_with_view(
                    gpu,
                    enc,
                    &cm.material_id,
                    &cm.overrides,
                    post_target,
                    Some(rect),
                    post_mat_view,
                )?;
                custom_post_draws = custom_post_draws.saturating_add(1);
                post_dof_phase_ran = true;
            }
        }
        if post_dof_phase_ran {
            executed_phases.push(RenderPhase2d::PostDepthOfField);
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
            bloom_params: [
                if bloom_uses_native_post {
                    1.0
                } else {
                    density as f32
                },
                bloom_cfg.intensity,
                if bloom_uses_native_post { 1.0 } else { 0.0 },
                0.0,
            ],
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

        let has_custom_post_fog = opaque_route.is_none()
            && has_custom_post
            && aperture_rect.is_some()
            && materials.as_ref().is_some_and(|m| {
                m.custom_post_materials
                    .iter()
                    .any(|cm| cm.phase == RenderPhase2d::PostFog)
            });

        if self.post_resolve_pass.is_none() {
            self.post_resolve_pass = Some(PostResolve2dPass::new(gpu)?);
        }

        if has_custom_post_fog {
            let fog_scratch = self.ensure_post_fog_scratch(gpu, [out_w, out_h])?;
            let mut resolve_unorm = resolve_u;
            resolve_unorm.flags[0] = 0; // Resolve in raw sRGB bytes before custom PostFog shaders
            {
                let pr = self
                    .post_resolve_pass
                    .as_mut()
                    .expect("post_resolve_pass ensured");
                pr.encode_with_clear_and_scissor(
                    gpu,
                    enc,
                    post_target,
                    fog_scratch,
                    TextureFormat::Rgba8Unorm,
                    &post_view,
                    &resolve_unorm,
                    bloom_glow_tex,
                    fog_tex_opt,
                    bar_clear_unorm,
                    frame.layout.scissor_rect_px,
                )?;
            }
            let rect = aperture_rect.expect("checked above");
            let mat_ctx = materials.expect("checked above");
            let lib = mat_ctx.library.as_deref_mut().expect("checked above");
            for cm in mat_ctx
                .custom_post_materials
                .iter()
                .filter(|m| m.phase == RenderPhase2d::PostFog)
            {
                lib.encode_post_material_with_view(
                    gpu,
                    enc,
                    &cm.material_id,
                    &cm.overrides,
                    fog_scratch,
                    Some(rect),
                    post_mat_view,
                )?;
                custom_post_draws = custom_post_draws.saturating_add(1);
            }
            let identity_resolve = PostResolveUniform2d {
                flags: [u32::from(frame.output_format.is_srgb()), 0, FOG_OFF_2D, 0],
                bloom_l0: [1.0, 1.0, 0.0, 0.0],
                bloom_params: [1.0, 0.0, 0.0, 0.0],
                fog_color_opacity: [0.0; 4],
                fog_params: [0.0, 0.0, 8.0, 0.0],
                vignette_color_opacity: [0.0; 4],
                vignette_params: [1.0, 0.0, 0.0, 0.0],
            };
            let pr = self
                .post_resolve_pass
                .as_mut()
                .expect("post_resolve_pass ensured");
            pr.encode_with_clear_and_scissor(
                gpu,
                enc,
                fog_scratch,
                frame.output_target,
                frame.output_format,
                &post_view,
                &identity_resolve,
                None,
                None,
                bar_clear_out,
                frame.layout.scissor_rect_px,
            )?;
        } else {
            self.release_post_fog_scratch(gpu)?;
            let pr = self
                .post_resolve_pass
                .as_mut()
                .expect("post_resolve_pass ensured");
            pr.encode_with_clear_and_scissor(
                gpu,
                enc,
                post_target,
                frame.output_target,
                frame.output_format,
                &post_view,
                &resolve_u,
                bloom_glow_tex,
                fog_tex_opt,
                bar_clear_out,
                frame.layout.scissor_rect_px,
            )?;
        }
        if opaque_route.is_none() || active.vignette {
            executed_phases.push(RenderPhase2d::PostFog);
        }
        let ui_quads_drawn = self.encode_optional_ui(gpu, enc, frame, &mut executed_phases)?;
        let mut debug_overlay_draws = 0_u32;
        if let Some(ph_ctx) = phases
            && ph_ctx.include_debug_overlay
            && let Some(ov) = ph_ctx.debug_overlay.as_deref_mut()
        {
            debug_overlay_draws = ov.encode_overlay(
                gpu,
                enc,
                ph_ctx.overlay_ring.as_deref_mut(),
                frame.output_target,
                frame.output_format,
                [out_w, out_h],
            )?;
            executed_phases.push(RenderPhase2d::DebugOverlay);
        }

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
            surface_cache: surface_cache_report,
            transition_executed,
            post_contact_ellipses,
            post_dof_executed,
            custom_post_draws,
            mask_instances,
            mask_draws,
            debug_overlay_draws,
        })
    }

    /// Convenience single-submission wrapper around [`Self::encode_frame`] + [`GpuDevice::try_submit`].
    pub fn render_frame(
        &mut self,
        gpu: &mut GpuDevice,
        frame: &LookFrame2d<'_>,
    ) -> Result<LookFrameStats2d, GpuError> {
        self.render_frame_with_materials(gpu, frame, None)
    }

    /// Convenience single-submission wrapper around [`Self::encode_frame_with_materials`] + [`GpuDevice::try_submit`].
    pub fn render_frame_with_materials(
        &mut self,
        gpu: &mut GpuDevice,
        frame: &LookFrame2d<'_>,
        materials: Option<&mut LookFrameMaterials2d<'_>>,
    ) -> Result<LookFrameStats2d, GpuError> {
        self.render_frame_with_phases(gpu, frame, materials, None)
    }

    /// Convenience single-submission wrapper around [`Self::encode_frame_with_phases`] + [`GpuDevice::try_submit`].
    pub fn render_frame_with_phases(
        &mut self,
        gpu: &mut GpuDevice,
        frame: &LookFrame2d<'_>,
        materials: Option<&mut LookFrameMaterials2d<'_>>,
        phases: Option<&mut LookFramePhases2d<'_>>,
    ) -> Result<LookFrameStats2d, GpuError> {
        let mut enc = gpu.create_encoder("look_passes_2d_frame");
        let stats = self.encode_frame_with_phases(gpu, &mut enc, frame, materials, phases)?;
        gpu.try_submit(enc)?;
        Ok(stats)
    }

    /// Releases every allocated sub-pass and intermediate texture so [`GpuDevice::resource_stats`]
    /// returns cleanly to baseline.
    pub fn destroy(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        self.release_post_target(gpu)?;
        self.release_post_fog_scratch(gpu)?;
        if let Some(up) = self.ui_pass.take() {
            up.destroy(gpu)?;
        }
        if let Some(pr) = self.post_resolve_pass.take() {
            pr.destroy(gpu)?;
        }
        if let Some(wb) = self.world_bloom_pass.take() {
            wb.destroy(gpu)?;
        }
        if let Some(se) = self.post_screen_effects_pass.take() {
            se.destroy(gpu)?;
        }
        if let Some(pl) = self.post_lights_pass.take() {
            pl.destroy(gpu)?;
        }
        if let Some(comp) = self.composite.take() {
            comp.destroy(gpu)?;
        }
        if let Some(tp) = self.transition_pass.take() {
            tp.destroy(gpu)?;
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
