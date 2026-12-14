//! GPU 2.5D forward `Lit2dPass` (`ADR-0007` §§2–7 & `engine_render::lighting::lit_pass`
//! parity across WebGPU, WebGL2, Vulkan, and OpenGL; `#![forbid(unsafe_code)]`, pointer-width
//! clean, `+100 km` invariant).
//!
//! - Uploads the `4,304`-byte [`RigUniform2d`] (`<= 16 KiB` WebGL2 UBO cap, including the exact
//!   `f64`-rounded 256-entry sRGB decode + half-step threshold table) and a width-`256..=1024`
//!   unfilterable `TextureFormat::Rgba32Float` `material_table` read purely via `textureLoad`
//!   (core WebGL2 `GL_RGBA32F` legal without `EXT_color_buffer_float` or float linear filtering).
//! - Shares a `64`-byte per-sprite quad stream ([`LitQuadInstance2d`]) + `32`-byte per-sprite
//!   material stream ([`LitMaterialInstance2d`]) across RGBA (`LIT_WORLD_RGBA_2D_WGSL`) and
//!   indexed-palette (`LIT_WORLD_PALETTE_2D_WGSL`) pipelines, reconstructing `Ground`, `Card`,
//!   `Proxy` (with optional `R8Unorm` `receiver_mask` and analytic face normals), `Absolute`, and
//!   `Unlit` receivers in `(X, Y, H)` lighting space.
//! - Samples 0, 1, or 2 [`OcclusionMap2dPass`] `Rgba8Unorm` height-and-group maps with exit-group
//!   self-shadow immunity, [`crate::ProxyMask2dPass`] `R8Unorm` contact sky-AO, structural reference-hour
//!   `0-LSB` art byte passthrough, and optional dual-target MRT (`@location(0)` `Rgba8Unorm` +
//!   `@location(1)` `R8Unorm` `lamp_share` for downstream `GRADE_2D_WGSL` `light_grade_bypass`).

use std::collections::HashMap;
use std::ops::Range;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode,
    BufferDesc, BufferHandle, BufferUsage, ClearColor, ColorAttachment, ColorTargetState,
    ColorWriteMask, CompareOp, CullMode, DepthAttachment, DepthState, EncoderLifecycleToken,
    FilterMode, FrameEncoder, GpuDevice, GpuError, LoadOp, PrimitiveTopology, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineExt, RenderPipelineHandle, SamplerDesc, SamplerHandle,
    ShaderDesc, ShaderHandle, ShaderStages, StencilOps, StencilState, StoreOp, TextureDesc,
    TextureFormat, TextureHandle, TextureUsage, VertexAttribute, VertexBufferLayout, VertexFormat,
    VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::light_proxy2d::{
    LightProxy2d, LightingSettings2d, part_aabb_2d, srgb_decode_2d, srgb_tables_2d, unit_tint_2d,
};
use crate::lighting_25d::{LightGlow2d, LightGroup2d, LitMode2d, LitSurface2d, SpriteEmissive2d};
use crate::oblique::{
    ExpandedObliqueMeshBatch2d, ExpandedObliqueMeshInfo2d, GpuObliqueVertex2d, ObliqueMeshInput2d,
    expand_oblique_mesh_inputs_2d,
};
use crate::proxy_occlusion2d::{
    CasterGroupKey2d, ExtractedDirectionalLight2d, OcclusionMap2dPass, ProxyCasterInput2d,
    ProxyInstance2d, ProxySpriteSource2d,
};
use crate::renderer::{MAX_MASK_CHANNEL, MaskInteraction, SpriteMaskInteraction};
use crate::shadow2d::{InPassShadowResolve2d, OpaqueBounds2d, ShadowCaster2d, ShadowCasterInput2d};
use crate::sort_key::RenderLayer2d;
use crate::world_space::OBLIQUE_HEIGHT_RANGE_2D;

/// Maximum `f32x4` words addressable in `material_table` (`2^24 = 16,777,216` exact integer `f32` addresses).
pub const MAX_LIT_MATERIAL_WORDS_2D: usize = 1 << 24;

/// Maximum lit sprite instances drawn in a single [`Lit2dPass`] invocation (`65,536` sprites).
pub const MAX_LIT_INSTANCES_2D: usize = 65_536;

/// Hemispherical sky + ground-bounce light resource (`engine_render::lighting::SkyLight` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkyLight2d {
    /// Linear RGB irradiance from zenith `+H` (default `[0.0; 3]`).
    pub sky: [f32; 3],
    /// Linear RGB irradiance bounced from nadir `-H` (default `[0.0; 3]`).
    pub ground_bounce: [f32; 3],
    /// Linear intensity multiplier (`1.0` default).
    pub intensity: f32,
}

impl Default for SkyLight2d {
    fn default() -> Self {
        Self {
            sky: [0.0, 0.0, 0.0],
            ground_bounce: [0.0, 0.0, 0.0],
            intensity: 1.0,
        }
    }
}

impl SkyLight2d {
    /// Creates a [`SkyLight2d`] with `intensity = 1.0`.
    #[must_use]
    pub const fn new(sky: [f32; 3], ground_bounce: [f32; 3]) -> Self {
        Self {
            sky,
            ground_bounce,
            intensity: 1.0,
        }
    }

    /// Sets [`Self::intensity`].
    #[must_use]
    pub const fn with_intensity(mut self, intensity: f32) -> Self {
        self.intensity = intensity;
        self
    }
}

/// Reference daylight rig under which painted 2D art reads as authored (`ADR-0007` §2
/// `engine_render::lighting::LightReference` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightReference2d {
    /// Unit vector **toward** the reference sun in `(X, Y, H)` lighting space.
    pub sun_direction: [f32; 3],
    /// Linear RGB reference sun color.
    pub sun_color: [f32; 3],
    /// Linear reference sun intensity.
    pub sun_intensity: f32,
    /// Reference hemispherical sky + ground bounce.
    pub sky: SkyLight2d,
}

impl Default for LightReference2d {
    fn default() -> Self {
        Self {
            sun_direction: [0.0, 0.0, 1.0],
            sun_color: [1.0, 1.0, 1.0],
            sun_intensity: 1.0,
            sky: SkyLight2d::default(),
        }
    }
}

impl LightReference2d {
    /// Builds a [`LightReference2d`] from a directional sun light and sky.
    #[must_use]
    pub fn from_sun_and_sky(sun: &ExtractedDirectionalLight2d, sky: SkyLight2d) -> Self {
        Self {
            sun_direction: normalize_dir_f64_or_z(sun.direction),
            sun_color: sun.color,
            sun_intensity: sun.intensity,
            sky,
        }
    }
}

/// Local 2.5D point light input for [`Lit2dPass`] (`engine_render::lighting::ExtractedLitPointLight` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExtractedLitPointLight2d {
    /// Deterministic entity/light ID (breaks distance ties and orders per-sprite summation).
    pub stable_id: u64,
    /// `f64` world-space `(X, Y, H)` center in world pixels (`+100 km`-safe; snapped to scene grid on upload).
    pub center_world: [f64; 3],
    /// Linear RGB color (use [`Self::from_srgb8`] to decode authored sRGB bytes via [`srgb_decode_2d`]).
    pub color_linear: [f32; 3],
    /// Linear intensity multiplier.
    pub intensity: f32,
    /// Radial falloff radius in world pixels.
    pub radius: f32,
    /// Radial quantization bands (`>= 1`).
    pub bands: u32,
    /// Optional post-grade atmospheric halo emitted into [`crate::PostLights2dPass`] in
    /// [`crate::LightingTier2d::Lit`] (`None` shades surfaces only without double-drawing a post disc).
    pub glow: Option<LightGlow2d>,
}

impl ExtractedLitPointLight2d {
    /// Constructs a [`ExtractedLitPointLight2d`] decoding authored sRGB `rgb8` bytes via the exact
    /// `ADR-0007` [`srgb_decode_2d`] table (`glow` defaults to `None`).
    #[must_use]
    pub fn from_srgb8(
        stable_id: u64,
        center_world: [f64; 3],
        rgb8: [u8; 3],
        intensity: f32,
        radius: f32,
        bands: u32,
    ) -> Self {
        Self {
            stable_id,
            center_world,
            color_linear: rgb8.map(srgb_decode_2d),
            intensity,
            radius,
            bands: bands.max(1),
            glow: None,
        }
    }

    /// Attaches an optional post-grade [`LightGlow2d`] halo for [`crate::LookPasses2d`].
    #[must_use]
    pub const fn with_glow(mut self, glow: Option<LightGlow2d>) -> Self {
        self.glow = glow;
        self
    }
}

/// Local 2.5D spot light input for [`Lit2dPass`] (`engine_render::lighting::ExtractedSpotLight` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExtractedSpotLight2d {
    /// Deterministic entity/light ID (breaks distance ties and orders per-sprite summation).
    pub stable_id: u64,
    /// `f64` world-space `(X, Y, H)` center in world pixels (`+100 km`-safe; snapped to scene grid on upload).
    pub center_world: [f64; 3],
    /// Cone axis vector pointing **away** from the lamp in `(X, Y, H)` (normalized in `f64` on upload).
    pub direction: [f32; 3],
    /// Linear RGB color (use [`Self::from_srgb8`] to decode authored sRGB bytes via [`srgb_decode_2d`]).
    pub color_linear: [f32; 3],
    /// Linear intensity multiplier.
    pub intensity: f32,
    /// Radial falloff radius in world pixels.
    pub radius: f32,
    /// Inner full-strength cone half-angle in degrees (`20.0` default).
    pub inner_deg: f32,
    /// Outer zero-cutoff cone half-angle in degrees (`30.0` default; `<= 0.0` skips the lamp).
    pub outer_deg: f32,
    /// Radial quantization bands (`>= 1`, `4` default).
    pub bands: u32,
    /// Optional post-grade atmospheric halo emitted into [`crate::PostLights2dPass`] in
    /// [`crate::LightingTier2d::Lit`].
    pub glow: Option<LightGlow2d>,
}

impl ExtractedSpotLight2d {
    /// Constructs an [`ExtractedSpotLight2d`] decoding authored sRGB `rgb8` bytes via [`srgb_decode_2d`].
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn from_srgb8(
        stable_id: u64,
        center_world: [f64; 3],
        direction: [f32; 3],
        rgb8: [u8; 3],
        intensity: f32,
        radius: f32,
        cone_deg: [f32; 2],
        bands: u32,
    ) -> Self {
        Self {
            stable_id,
            center_world,
            direction,
            color_linear: rgb8.map(srgb_decode_2d),
            intensity,
            radius,
            inner_deg: cone_deg[0],
            outer_deg: cone_deg[1],
            bands: bands.max(1),
            glow: None,
        }
    }

    /// Attaches an optional post-grade [`LightGlow2d`] halo for [`crate::LookPasses2d`].
    #[must_use]
    pub const fn with_glow(mut self, glow: Option<LightGlow2d>) -> Self {
        self.glow = glow;
        self
    }
}

/// Complete per-frame 2.5D lighting rig supplied to [`Lit2dPass::prepare_and_encode`]
/// (`engine_render::lighting::ExtractedLighting` parity).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExtractedLighting2d {
    /// Visible directional lights (sorted deterministically by `stable_id` on upload).
    pub directionals: Vec<ExtractedDirectionalLight2d>,
    /// Active hemispherical sky + ground-bounce irradiance.
    pub sky: SkyLight2d,
    /// Optional reference daylight rig (`None` defaults to `LightReference2d::default()`).
    pub reference: Option<LightReference2d>,
    /// Optional explicit override for structural reference-hour passthrough (`None` computes bit-for-bit
    /// equality against `reference` + `settings.exposure == 1.0` automatically, matching `extract_lighting`).
    pub rig_is_reference_override: Option<bool>,
    /// Active 2.5D point lamps.
    pub point_lights: Vec<ExtractedLitPointLight2d>,
    /// Active 2.5D spot lamps.
    pub spot_lights: Vec<ExtractedSpotLight2d>,
}

impl ExtractedLighting2d {
    /// Evaluates whether this live rig matches `reference` bit-for-bit at `exposure == 1.0`
    /// (`ADR-0007` §2 structural painted-art byte passthrough rule).
    #[must_use]
    pub fn is_reference_rig(&self, reference: &LightReference2d, exposure: f32) -> bool {
        if let Some(explicit) = self.rig_is_reference_override {
            return explicit;
        }
        if exposure.to_bits() != 1.0_f32.to_bits() || self.directionals.len() != 1 {
            return false;
        }
        let d0 = &self.directionals[0];
        let dir = normalize_dir_f64_or_z(d0.direction);
        let ref_dir = normalize_dir_f64_or_z(reference.sun_direction);
        bits3_eq(dir, ref_dir)
            && bits3_eq(d0.color, reference.sun_color)
            && d0.intensity.to_bits() == reference.sun_intensity.to_bits()
            && bits3_eq(self.sky.sky, reference.sky.sky)
            && bits3_eq(self.sky.ground_bounce, reference.sky.ground_bounce)
            && self.sky.intensity.to_bits() == reference.sky.intensity.to_bits()
    }
}

#[inline]
fn bits3_eq(a: [f32; 3], b: [f32; 3]) -> bool {
    a[0].to_bits() == b[0].to_bits()
        && a[1].to_bits() == b[1].to_bits()
        && a[2].to_bits() == b[2].to_bits()
}

#[inline]
fn normalize_dir_f64_or_z(raw: [f32; 3]) -> [f32; 3] {
    if !raw.iter().all(|c| c.is_finite()) {
        return [0.0, 0.0, 1.0];
    }
    let dx = f64::from(raw[0]);
    let dy = f64::from(raw[1]);
    let dz = f64::from(raw[2]);
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if len.is_finite() && len > 1e-12 {
        #[allow(clippy::cast_possible_truncation)]
        {
            [(dx / len) as f32, (dy / len) as f32, (dz / len) as f32]
        }
    } else {
        [0.0, 0.0, 1.0]
    }
}

#[inline]
fn normalize_dir_f64_checked(raw: [f32; 3]) -> Option<[f32; 3]> {
    if !raw.iter().all(|c| c.is_finite()) {
        return None;
    }
    let dx = f64::from(raw[0]);
    let dy = f64::from(raw[1]);
    let dz = f64::from(raw[2]);
    let len = (dx * dx + dy * dy + dz * dz).sqrt();
    if len.is_finite() && len > 1e-12 {
        #[allow(clippy::cast_possible_truncation)]
        Some([(dx / len) as f32, (dy / len) as f32, (dz / len) as f32])
    } else {
        None
    }
}

/// `4,304`-byte (`(13 + 256) × 16` B, `<= 16 KiB` WebGL2 UBO cap) uniform block bound at
/// `@group(2) @binding(0)` (`engine_render::lighting::lit_pass::Rig` byte-layout parity).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct RigUniform2d {
    /// `[sky.r * intensity, sky.g * intensity, sky.b * intensity, 0.0]`.
    pub sky: [f32; 4],
    /// `[ground_bounce.r * intensity, ground_bounce.g * intensity, ground_bounce.b * intensity, 0.0]`.
    pub bounce: [f32; 4],
    /// Reference zenith sky `[ref_sky.rgb * ref_sky.intensity, 0.0]`.
    pub ref_sky: [f32; 4],
    /// Reference nadir bounce `[ref_bounce.rgb * ref_sky.intensity, 0.0]`.
    pub ref_bounce: [f32; 4],
    /// Reference unit sun direction `[lx, ly, lz, 0.0]`.
    pub ref_sun: [f32; 4],
    /// Reference sun irradiance `[sun_color.rgb * sun_intensity, 0.0]`.
    pub ref_ci: [f32; 4],
    /// `[exposure, max_gain, sun_bands, rig_is_reference_flag]`.
    pub params: [f32; 4],
    /// `[ao.reach.max(1e-4), ao.strength, ao.bands.max(1), emissive_tint_gain]`.
    pub ao: [f32; 4],
    /// `[directional_count, lamp_scale_g, shadow_bias_px, active_occlusion_maps]`.
    pub lights: [f32; 4],
    /// `[origin_rem_texels.x, origin_rem_texels.y, scene_density, art_zoom]`.
    pub grid: [f32; 4],
    /// `[rel_map0_x0, rel_map0_y0, map0_offset_x, map0_offset_y]`.
    pub map0: [f32; 4],
    /// `[rel_map1_x0, rel_map1_y0, map1_offset_x, map1_offset_y]`.
    pub map1: [f32; 4],
    /// `[oblique_vp_yz, oblique_vp_wz, is_lit_tier, oblique_mesh_word_base]`.
    pub oblique: [f32; 4],
    /// `256` entries `[decode[i], threshold[i] (or f32::MAX at 255), 0.0, 0.0]`.
    pub srgb: [[f32; 4]; 256],
}

const _: () = {
    assert!(std::mem::size_of::<RigUniform2d>() == 4304);
};

impl RigUniform2d {
    /// Initializes a zeroed [`RigUniform2d`] populated with the process-wide `f64`-rounded
    /// [`srgb_tables_2d`] decode and half-step encode thresholds.
    #[must_use]
    pub fn with_srgb_tables() -> Self {
        let mut rig = Self::zeroed();
        let tables = srgb_tables_2d();
        for (i, slot) in rig.srgb.iter_mut().enumerate() {
            *slot = [
                tables.decode[i],
                tables.thresholds.get(i).copied().unwrap_or(f32::MAX),
                0.0,
                0.0,
            ];
        }
        rig
    }
}

/// `32`-byte (`2 × vec4<f32>`) view uniform bound at `@group(0) @binding(0)` for [`Lit2dPass`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct LitViewUniform2d {
    /// `[scene_zoom, art_zoom, 2.0 / target_w, 2.0 / target_h]`.
    pub zoom_inv_target: [f32; 4],
    /// `[origin_rem_x, origin_rem_y, 0.0, 0.0]`.
    pub rem_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<LitViewUniform2d>() == 32);
};

/// `64`-byte per-sprite quad vertex-instance stream (`slot 0`, `@location(0..=5)`), matching
/// `engine_render::instance::SpriteInstance` layout.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct LitQuadInstance2d {
    /// Origin-relative top-left quad corner `[x, y]` in world pixels.
    pub origin: [f32; 2],
    /// Quad horizontal span vector `[dx_x, dx_y]` in world pixels.
    pub axis_x: [f32; 2],
    /// Quad vertical span vector `[dy_x, dy_y]` in world pixels (carries sway shear in `axis_y[0]`).
    pub axis_y: [f32; 2],
    /// `[ndc_z, palette_row]`.
    pub depth: [f32; 2],
    /// Normalized texture UV rectangle `[u0, v0, u1, v1]` (incorporating `flip_x` / `flip_y`).
    pub uv_rect: [f32; 4],
    /// Multiplicative RGBA tint `[r, g, b, a]`.
    pub tint: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<LitQuadInstance2d>() == 64);
};

impl LitQuadInstance2d {
    /// Vertex buffer layout (`stride = 64`, `VertexStepMode::Instance`, `@location(0..=5)`).
    #[must_use]
    pub fn vertex_layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 64,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    offset: 8,
                    shader_location: 1,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    offset: 16,
                    shader_location: 2,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    offset: 24,
                    shader_location: 3,
                    format: VertexFormat::Float32x2,
                },
                VertexAttribute {
                    offset: 32,
                    shader_location: 4,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 48,
                    shader_location: 5,
                    format: VertexFormat::Float32x4,
                },
            ],
        }
    }
}

/// `32`-byte per-sprite material stream (`slot 1`, `@location(6..=7)`), matching
/// `engine_render::lighting::lit_pass::Instance` byte layout.
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Pod, Zeroable)]
pub struct LitMaterialInstance2d {
    /// Bit-cast `[rel_foot_x, rel_foot_y, scale_x, scale_y]` (`Float32x4` at `@location(6)`).
    pub foot_scale_bits: [u32; 4],
    /// `[material_word_addr, lit_mode_u32, caster_group_u32, 0]` (`Uint32x4` at `@location(7)`).
    pub metadata: [u32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<LitMaterialInstance2d>() == 32);
};

impl LitMaterialInstance2d {
    /// Packs `foot_scale` (`[f32; 4]`) and `metadata` (`[u32; 4]`).
    #[must_use]
    pub fn new(foot_scale: [f32; 4], metadata: [u32; 4]) -> Self {
        Self {
            foot_scale_bits: foot_scale.map(f32::to_bits),
            metadata,
        }
    }

    /// Vertex buffer layout (`stride = 32`, `VertexStepMode::Instance`, `@location(6)` `Float32x4`,
    /// `@location(7)` `Uint32x4`).
    #[must_use]
    pub fn vertex_layout() -> VertexBufferLayout {
        VertexBufferLayout {
            array_stride: 32,
            step_mode: VertexStepMode::Instance,
            attributes: vec![
                VertexAttribute {
                    offset: 0,
                    shader_location: 6,
                    format: VertexFormat::Float32x4,
                },
                VertexAttribute {
                    offset: 16,
                    shader_location: 7,
                    format: VertexFormat::Uint32x4,
                },
            ],
        }
    }
}

/// Per-sprite / ground-tile receiver descriptor submitted in DrawOrder to [`Lit2dPass::prepare_and_encode`].
#[derive(Debug, Clone)]
pub struct LitSpriteInput2d {
    /// Deterministic entity/sprite ID (resolves standalone caster group ID in `OcclusionMap2dPass`).
    pub stable_id: u64,
    /// Optional shared multi-sprite group key ([`LightGroup2d`]).
    pub group_key: Option<LightGroup2d>,
    /// RGBA or indexed-palette GPU texture source.
    pub source: ProxySpriteSource2d,
    /// Full resident texture dimensions `[width, height]` in texels (`>= 1`).
    pub texture_size: [u32; 2],
    /// Source frame `[x, y, width, height]` in texture texels.
    pub source_rect: [u32; 4],
    /// `f64` world-space pivot/foot translation `[x, y]` in world pixels (`+100 km`-safe).
    pub translation_world: [f64; 2],
    /// Positive texel scale `[xscale, yscale]` (`[1.0, 1.0]` default).
    pub scale_xy: [f32; 2],
    /// Off-diagonal rotation `linear.x_axis.y` (`!= 0.0` disables proxy reconstruction and uses
    /// `axes_override` if set).
    pub rotation_x_y: f32,
    /// Optional explicit quad span vectors `(axis_x, axis_y)` in world pixels (e.g. rotated sprites
    /// or foliage sway shear `[shear_x, rect_h * scale_y]`). When `None`, uses
    /// `([rect_w * scale_x, 0.0], [0.0, rect_h * scale_y])`.
    pub axes_override: Option<([f32; 2], [f32; 2])>,
    /// Unflipped authored pivot `[px, py]` in source-frame texels.
    pub pivot_px: [f32; 2],
    /// Horizontal mirror flag.
    pub flip_x: bool,
    /// Vertical mirror flag (`true` disables 3D proxy reconstruction, falling back to `Card`).
    pub flip_y: bool,
    /// Multiplicative RGBA tint (`[1.0, 1.0, 1.0, 1.0]` default).
    pub tint: [f32; 4],
    /// NDC Z depth (`0.0..=1.0`, `0.0` default for 2D painter's order).
    pub depth_z: f32,
    /// Render layer (controls `LitMode2d::Auto` resolution).
    pub layer: RenderLayer2d,
    /// Receiver surface mode, `base_height`, and `readability_floor`.
    pub surface: LitSurface2d,
    /// Optional validated 3D convex [`LightProxy2d`] (dropped automatically if `validate()` fails).
    pub proxy: Option<LightProxy2d>,
    /// Optional GPU `R8Unorm` receiver-mask texture `(texture_handle, [width, height])` paired with
    /// `proxy.receiver_mask` (must match `texture_size` to activate, matching `lit_pass.rs:290`).
    pub receiver_mask_texture: Option<(TextureHandle, [u32; 2])>,
    /// Optional art-local half-open emissive rectangles and optional sRGB tint.
    pub emissive: Option<SpriteEmissive2d>,
    /// Optional hardware stencil mask test interaction.
    pub stencil_mask: SpriteMaskInteraction,
}

impl LitSpriteInput2d {
    /// Convenience constructor for a `1x`-scale unflipped ground tile/quad on [`RenderLayer2d::GROUND`]
    /// anchored by its top-left corner (`pivot_px = [0.0, 0.0]`).
    #[must_use]
    pub fn ground_rgba(
        stable_id: u64,
        texture: TextureHandle,
        size_px: [u32; 2],
        top_left_world: [f64; 2],
    ) -> Self {
        Self {
            stable_id,
            group_key: None,
            source: ProxySpriteSource2d::Rgba { texture },
            texture_size: size_px,
            source_rect: [0, 0, size_px[0], size_px[1]],
            translation_world: top_left_world,
            scale_xy: [1.0, 1.0],
            rotation_x_y: 0.0,
            axes_override: None,
            pivot_px: [0.0, 0.0],
            flip_x: false,
            flip_y: false,
            tint: [1.0, 1.0, 1.0, 1.0],
            depth_z: 0.0,
            layer: RenderLayer2d::GROUND,
            surface: LitSurface2d::default(),
            proxy: None,
            receiver_mask_texture: None,
            emissive: None,
            stencil_mask: SpriteMaskInteraction::NONE,
        }
    }

    /// Convenience constructor for an actor sprite on [`RenderLayer2d::ACTORS`] anchored at `foot_world`.
    #[must_use]
    pub fn actor_rgba(
        stable_id: u64,
        texture: TextureHandle,
        size_px: [u32; 2],
        pivot_px: [f32; 2],
        foot_world: [f64; 2],
        proxy: Option<LightProxy2d>,
    ) -> Self {
        Self {
            stable_id,
            group_key: None,
            source: ProxySpriteSource2d::Rgba { texture },
            texture_size: size_px,
            source_rect: [0, 0, size_px[0], size_px[1]],
            translation_world: foot_world,
            scale_xy: [1.0, 1.0],
            rotation_x_y: 0.0,
            axes_override: None,
            pivot_px,
            flip_x: false,
            flip_y: false,
            tint: [1.0, 1.0, 1.0, 1.0],
            depth_z: 0.0,
            layer: RenderLayer2d::ACTORS,
            surface: LitSurface2d::default(),
            proxy,
            receiver_mask_texture: None,
            emissive: None,
            stencil_mask: SpriteMaskInteraction::NONE,
        }
    }

    /// Projects this sprite input into a [`ProxyCasterInput2d`] for [`crate::ProxyMask2dPass`] and
    /// [`OcclusionMap2dPass`].
    #[must_use]
    pub fn to_proxy_caster(&self, contact: bool) -> ProxyCasterInput2d {
        ProxyCasterInput2d {
            stable_id: self.stable_id,
            group_key: self.group_key,
            source: self.source,
            source_rect: self.source_rect,
            translation_world: self.translation_world,
            scale_xy: self.scale_xy,
            rotation_x_y: self.rotation_x_y,
            pivot_px: self.pivot_px,
            flip_x: self.flip_x,
            flip_y: self.flip_y,
            tint_alpha: self.tint[3],
            proxy: self.proxy.clone(),
            implicit_caster: None,
            surface: self.surface,
            layer: self.layer,
            contact,
        }
    }

    /// Projects this sprite input into a [`ShadowCasterInput2d`] for standalone [`crate::Shadow2dPass`]
    /// (`LightingTier2d::Off` 2D cast-silhouette & Pillow contact-ellipse shadows).
    #[must_use]
    pub fn to_shadow_caster(
        &self,
        shadow: ShadowCaster2d,
        opaque_bounds: Option<OpaqueBounds2d>,
    ) -> ShadowCasterInput2d {
        #[allow(clippy::cast_precision_loss)]
        let (tw, th) = (
            self.texture_size[0].max(1) as f32,
            self.texture_size[1].max(1) as f32,
        );
        #[allow(clippy::cast_precision_loss)]
        let (rx, ry, rw, rh) = (
            self.source_rect[0] as f32,
            self.source_rect[1] as f32,
            self.source_rect[2] as f32,
            self.source_rect[3] as f32,
        );
        let sx = if self.scale_xy[0].is_finite() && self.scale_xy[0] > 0.0 {
            self.scale_xy[0]
        } else {
            1.0
        };
        let sy = if self.scale_xy[1].is_finite() && self.scale_xy[1] > 0.0 {
            self.scale_xy[1]
        } else {
            1.0
        };
        let eff_px = if self.flip_x {
            rw - self.pivot_px[0]
        } else {
            self.pivot_px[0]
        };
        let eff_py = if self.flip_y {
            rh - self.pivot_px[1]
        } else {
            self.pivot_px[1]
        };
        let pos_world_px = [
            self.translation_world[0] - f64::from(eff_px * sx),
            self.translation_world[1] - f64::from(eff_py * sy),
        ];
        let pivot_uv = [
            if rw > 0.0 {
                (eff_px / rw).clamp(0.0, 1.0)
            } else {
                0.5
            },
            if rh > 0.0 {
                (eff_py / rh).clamp(0.0, 1.0)
            } else {
                1.0
            },
        ];
        let (rgba_texture, indexed_palette) = match self.source {
            ProxySpriteSource2d::Rgba { texture } => (Some(texture), None),
            ProxySpriteSource2d::IndexedPalette {
                index_texture,
                palette_texture,
                palette_row,
            } => (
                None,
                Some((
                    index_texture,
                    palette_texture,
                    u16::try_from(palette_row).unwrap_or(u16::MAX),
                )),
            ),
        };
        ShadowCasterInput2d {
            pos_world_px,
            size_px: [rw * sx, rh * sy],
            uv_rect: [rx / tw, ry / th, (rx + rw) / tw, (ry + rh) / th],
            pivot_uv,
            tint_alpha: self.tint[3],
            rotation_rad: self.rotation_x_y,
            flip_x: self.flip_x,
            flip_y: self.flip_y,
            tex_size_px: self.texture_size,
            opaque_bounds,
            shadow,
            rgba_texture,
            indexed_palette,
            stable_id: self.stable_id,
        }
    }
}

/// One alpha-cutout stencil mask writer quad for [`Lit2dPass`] (`0..=7` bitplane channel).
///
/// Writes `1 << channel` into the `Depth24PlusStencil8` stencil buffer (with
/// [`ColorWriteMask::NONE`] and `depth_write = false`) wherever sampled alpha `> alpha_cutoff`,
/// before stencil-tested [`LitSpriteInput2d`] draws (`VisibleInsideMask` / `VisibleOutsideMask`).
#[derive(Debug, Clone)]
pub struct LitSpriteMaskInput2d {
    /// Deterministic tie-breaker ID (`u64`, never `usize` or pointer-derived).
    pub stable_id: u64,
    /// RGBA or indexed-palette GPU texture source.
    pub source: ProxySpriteSource2d,
    /// Full resident texture dimensions `[width, height]` in texels (`>= 1`).
    pub texture_size: [u32; 2],
    /// Source frame `[x, y, width, height]` in texture texels.
    pub source_rect: [u32; 4],
    /// `f64` world-space pivot/origin `[x, y]` in world pixels (`+100 km`-safe).
    pub translation_world: [f64; 2],
    /// Positive texel scale `[xscale, yscale]` (`[1.0, 1.0]` default).
    pub scale_xy: [f32; 2],
    /// Counter-clockwise rotation in radians around `pivot_px` (`0.0` default).
    pub rotation_rad: f32,
    /// Unflipped authored pivot `[px, py]` in source-frame texels (`[0.0, 0.0]` top-left default).
    pub pivot_px: [f32; 2],
    /// Horizontal mirror flag.
    pub flip_x: bool,
    /// Vertical mirror flag.
    pub flip_y: bool,
    /// Stencil bitplane channel (`0..=MAX_MASK_CHANNEL`, i.e. `0..=7`; `>= 8` is skipped cleanly).
    pub channel: u8,
    /// Alpha discard threshold (`(0.0..=1.0]`; non-finite or `<= 0.0` defaults to `0.5`, matching `ADR-0006`).
    pub alpha_cutoff: f32,
}

impl LitSpriteMaskInput2d {
    /// Convenience constructor for a `1x` top-left anchored RGBA cutout mask on `channel`.
    #[must_use]
    pub fn rect_rgba(
        stable_id: u64,
        texture: TextureHandle,
        size_px: [u32; 2],
        top_left_world: [f64; 2],
        channel: u8,
        alpha_cutoff: f32,
    ) -> Self {
        Self {
            stable_id,
            source: ProxySpriteSource2d::Rgba { texture },
            texture_size: size_px,
            source_rect: [0, 0, size_px[0], size_px[1]],
            translation_world: top_left_world,
            scale_xy: [1.0, 1.0],
            rotation_rad: 0.0,
            pivot_px: [0.0, 0.0],
            flip_x: false,
            flip_y: false,
            channel,
            alpha_cutoff,
        }
    }

    /// Convenience constructor for a `1x` top-left anchored indexed-palette cutout mask on `channel`.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn rect_indexed(
        stable_id: u64,
        index_texture: TextureHandle,
        palette_texture: TextureHandle,
        palette_row: u32,
        size_px: [u32; 2],
        top_left_world: [f64; 2],
        channel: u8,
        alpha_cutoff: f32,
    ) -> Self {
        Self {
            stable_id,
            source: ProxySpriteSource2d::IndexedPalette {
                index_texture,
                palette_texture,
                palette_row,
            },
            texture_size: size_px,
            source_rect: [0, 0, size_px[0], size_px[1]],
            translation_world: top_left_world,
            scale_xy: [1.0, 1.0],
            rotation_rad: 0.0,
            pivot_px: [0.0, 0.0],
            flip_x: false,
            flip_y: false,
            channel,
            alpha_cutoff,
        }
    }
}

/// Telemetry returned by [`Lit2dPass::prepare_and_encode`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LitPassStats2d {
    /// Lit sprite/ground instances emitted.
    pub instances: u32,
    /// `f32x4` words uploaded to `material_table` (before row padding).
    pub material_words: u32,
    /// `Rgba32Float` `material_table` `[width, height]` dimensions.
    pub material_table_size: [u32; 2],
    /// Active point + spot lamps uploaded.
    pub uploaded_lamps: u32,
    /// Proxies dropped due to failing [`LightProxy2d::validate`].
    pub invalid_proxies: u32,
    /// Whether structural reference-hour byte passthrough (`rig.params.w == 1.0`) was active.
    pub rig_is_reference: bool,
    /// Whether dual-target `lamp_share` MRT (`@location(1)` `R8Unorm`) was rendered.
    pub graded_mrt: bool,
    /// Number of 2.5D [`ObliqueMeshInput2d`] meshes rendered in the middle Z-buffered phase.
    pub oblique_meshes_drawn: u32,
    /// Total [`GpuObliqueVertex2d`] vertices rendered across oblique meshes.
    pub oblique_mesh_vertices: u32,
    /// Hardware stencil cutout mask instances uploaded across channels `0..=7`.
    #[serde(default)]
    pub mask_instances: u32,
    /// Hardware stencil cutout mask draw batches executed before world sprites.
    #[serde(default)]
    pub mask_draws: u32,
    /// GPU draw calls issued.
    pub draw_calls: u32,
}

/// Sub-pass stage within [`Lit2dPass`] where shared-depth 3D geometry renders (`ADR-0010` §4.1.1 Route A1).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ObliqueSharedDepthStage2d {
    /// After 2D stencil masks, 2D ground receivers, in-pass shadow resolve, and 2D `ObliqueMesh`es;
    /// before 2D upright crossing sprite cards (`depth_write: true`, `CompareOp::LessEqual`).
    OpaqueAndMask,
    /// After 2D upright crossing sprite cards (`depth_write: false`, `CompareOp::LessEqual`).
    Transparent,
}

/// Shared-depth `SceneTarget` attachment & sub-pass descriptor passed to [`ObliqueSharedDepthEncodeFn2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ObliqueSharedDepthContext2d {
    /// Active shared-depth sub-pass (`OpaqueAndMask` or `Transparent`).
    pub stage: ObliqueSharedDepthStage2d,
    /// `Rgba8Unorm` `SceneTarget` color attachment (`LoadOp::Load`).
    pub color_target: TextureHandle,
    /// Optional `@location(1)` `R8Unorm` `lamp_share` MRT attachment when `light_grade_bypass` is active.
    pub lamp_share_target: Option<TextureHandle>,
    /// Shared `Depth24PlusStencil8` attachment (`LoadOp::Load`, `StoreOp::Store`).
    pub depth_stencil_target: TextureHandle,
    /// Full physical dimensions `[width, height]` of `color_target` and `depth_stencil_target`.
    pub target_size: [u32; 2],
    /// Exact texel-space origin `target_origin_texels` of `color_target`.
    pub target_origin_texels: [i64; 2],
    /// Active integer art zoom (`>= 1`).
    pub art_zoom: u32,
    /// Active integer scene density (`>= 1`).
    pub density: u32,
}

/// Callback invoked by [`Lit2dPass::prepare_and_encode_with_masks_and_shared_3d`] at
/// [`ObliqueSharedDepthStage2d::OpaqueAndMask`] and [`ObliqueSharedDepthStage2d::Transparent`].
pub type ObliqueSharedDepthEncodeFn2d<'a> = &'a mut dyn FnMut(
    &mut GpuDevice,
    &mut FrameEncoder,
    ObliqueSharedDepthContext2d,
) -> Result<(), GpuError>;

/// Frame parameters for [`Lit2dPass::prepare_and_encode`].
#[derive(Debug, Clone, Copy)]
pub struct LitFrame2d<'a> {
    /// Offscreen `Rgba8Unorm` scene color attachment (`TextureUsage::RENDER_ATTACHMENT`).
    pub color_target: TextureHandle,
    /// Optional clear color for `color_target` (`None` preserves existing attachment contents via `LoadOp::Load`).
    pub clear_color: Option<ClearColor>,
    /// Optional `R8Unorm` `lamp_share` second color target (`graded == true` dual-target MRT for
    /// downstream `GRADE_2D_WGSL` `light_grade_bypass`; cleared to `TRANSPARENT` when `clear_color` is `Some`).
    pub lamp_share_target: Option<TextureHandle>,
    /// Optional stencil/depth attachment (when `None` and `!oblique_meshes.is_empty()`, [`Lit2dPass`]
    /// lazily manages an internal `Depth24PlusStencil8` Z-buffer cleared to `1.0`).
    pub depth_stencil_target: Option<DepthAttachment>,
    /// Target attachment dimensions `[width, height]` in pixels (`>= 1`).
    pub target_size: [u32; 2],
    /// Top-left target texel origin `[x, y]` in `scene_zoom` texels (`i64` for `+100 km` invariance).
    pub target_origin_texels: [i64; 2],
    /// Integer art zoom (`>= 1`, `1` default).
    pub art_zoom: u32,
    /// Integer scene density (`>= 1`, `1` default; `scene_zoom = art_zoom * density`).
    pub density: u32,
    /// Global local-lamp & emissive intensity multiplier `g` (`look.lights.intensity.max(0.0)`, `1.0` default).
    pub lamp_intensity_scale: f32,
    /// Whether `LightingTier2d::Lit` shading is active (`true` default; `false` runs unlit oblique
    /// `(Y + H)` depth-crossing mode matching `engine_render::oblique` when `oblique_meshes` are present on an unlit frame).
    pub lighting_enabled: bool,
    /// Active 2.5D lighting settings.
    pub settings: &'a LightingSettings2d,
    /// Active 2.5D directional, sky, reference, point, and spot light rig.
    pub rig: &'a ExtractedLighting2d,
    /// Optional prepared [`OcclusionMap2dPass`] supplying 0..=2 `Rgba8Unorm` directional maps and dense group IDs.
    pub occlusion_maps: Option<&'a OcclusionMap2dPass>,
    /// Optional `R8Unorm` contacts-only mask texture from [`crate::ProxyMask2dPass`].
    pub contacts_texture: Option<TextureHandle>,
    /// Ordered 2D ground & sprite receivers to shade.
    pub sprites: &'a [LitSpriteInput2d],
    /// Optional 2.5D `(X, Y, H)` oblique meshes shaded in `Absolute` mode and Z-buffered (`Y + H`)
    /// between ground (`< RenderLayer2d::ACTORS`) and crossing actor/foreground sprites.
    pub oblique_meshes: &'a [ObliqueMeshInput2d],
}

/// Shared WGSL shader body for RGBA (`fs_lit`, `fs_graded_sprite`) forward 2.5D lighting
/// (`ShaderTier::WebGl2Compat` GLSL ES 3.00 clean).
pub const LIT_WORLD_RGBA_2D_WGSL: &str = r#"
struct LitViewUniform2d {
    zoom_inv_target: vec4<f32>,
    rem_pad: vec4<f32>,
};

struct RigUniform2d {
    sky: vec4<f32>,
    bounce: vec4<f32>,
    ref_sky: vec4<f32>,
    ref_bounce: vec4<f32>,
    ref_sun: vec4<f32>,
    ref_ci: vec4<f32>,
    params: vec4<f32>,
    ao: vec4<f32>,
    lights: vec4<f32>,
    grid: vec4<f32>,
    map0: vec4<f32>,
    map1: vec4<f32>,
    oblique: vec4<f32>,
    srgb: array<vec4<f32>, 256>,
};

@group(0) @binding(0) var<uniform> view: LitViewUniform2d;
@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var sprite_sampler: sampler;
@group(2) @binding(0) var<uniform> rig: RigUniform2d;
@group(2) @binding(1) var material_table: texture_2d<f32>;
@group(2) @binding(2) var occlusion0: texture_2d<f32>;
@group(2) @binding(3) var occlusion1: texture_2d<f32>;
@group(2) @binding(4) var contacts: texture_2d<f32>;
@group(3) @binding(0) var receiver_mask: texture_2d<f32>;

struct SpriteInput {
    @location(0) origin: vec2<f32>,
    @location(1) axis_x: vec2<f32>,
    @location(2) axis_y: vec2<f32>,
    @location(3) depth: vec2<f32>,
    @location(4) uv_rect: vec4<f32>,
    @location(5) tint: vec4<f32>,
    @location(6) foot_scale: vec4<f32>,
    @location(7) metadata: vec4<u32>,
};

struct LitVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) row: f32,
    @location(3) @interpolate(flat) foot_scale: vec4<f32>,
    @location(4) @interpolate(flat) metadata: vec4<u32>,
    @location(5) @interpolate(flat) origin: vec2<f32>,
    @location(6) @interpolate(flat) axes: vec4<f32>,
    @location(7) @interpolate(flat) frame: vec4<f32>,
    @location(8) target_px: vec2<f32>,
};

@vertex
fn vs_lit(@builtin(vertex_index) ix: u32, sprite: SpriteInput) -> LitVertex {
    let corner = vec2<f32>(f32(ix & 1u), f32((ix >> 1u) & 1u));
    let world = sprite.origin + sprite.axis_x * corner.x + sprite.axis_y * corner.y;
    let scene_zoom = max(view.zoom_inv_target.x, 1.0);
    let target_px = world * scene_zoom - view.rem_pad.xy;
    let ndc_x = target_px.x * view.zoom_inv_target.z - 1.0;
    let ndc_y = 1.0 - target_px.y * view.zoom_inv_target.w;

    var out: LitVertex;
    out.pos = vec4<f32>(ndc_x, ndc_y, clamp(sprite.depth.x, 0.0, 1.0), 1.0);
    out.uv = mix(sprite.uv_rect.xy, sprite.uv_rect.zw, corner);
    out.color = sprite.tint;
    out.row = sprite.depth.y;
    out.foot_scale = sprite.foot_scale;
    out.metadata = sprite.metadata;
    out.origin = sprite.origin;
    out.axes = vec4<f32>(sprite.axis_x, sprite.axis_y);
    out.frame = sprite.uv_rect;
    out.target_px = target_px;
    return out;
}

fn word(i: u32) -> vec4<f32> {
    let dims = vec2<u32>(textureDimensions(material_table));
    let w = max(dims.x, 1u);
    let coord = vec2<i32>(i32(i % w), i32(i / w));
    return textureLoad(material_table, coord, 0);
}

fn intersect_iv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(max(a.x, b.x), min(a.y, b.y));
}

fn slab_iv(o: f32, d: f32, lo: f32, hi: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o >= lo && o <= hi) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let entry = (lo - o) / d;
    let exit_t = (hi - o) / d;
    return vec2<f32>(min(entry, exit_t), max(entry, exit_t));
}

fn halfspace_iv(o: f32, d: f32, c: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o <= c) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let t = (c - o) / d;
    if (d > 0.0) {
        return vec2<f32>(-1.0e30, t);
    }
    return vec2<f32>(t, 1.0e30);
}

fn quadratic_iv(a: f32, b: f32, c: f32) -> vec2<f32> {
    let disc = b * b - 4.0 * a * c;
    if (disc < 0.0) {
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s) / (2.0 * a);
}

fn ellipsoid_iv(o: vec3<f32>, d: vec3<f32>, center: vec3<f32>, radii: vec3<f32>) -> vec2<f32> {
    let p = (o - center) / radii;
    let v = d / radii;
    return quadratic_iv(dot(v, v), 2.0 * dot(p, v), dot(p, p) - 1.0);
}

fn cylinder_iv(o: vec3<f32>, d: vec3<f32>, center: vec2<f32>, radii: vec2<f32>, h: vec2<f32>) -> vec2<f32> {
    let p = (o.xy - center) / radii;
    let v = d.xy / radii;
    let a = dot(v, v);
    let c = dot(p, p) - 1.0;
    let caps = slab_iv(o.z, d.z, h.x, h.y);
    if (a <= 1.0e-12) {
        if (c <= 0.0) {
            return caps;
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    return intersect_iv(caps, quadratic_iv(a, 2.0 * dot(p, v), c));
}

fn shape_interval(o: vec3<f32>, d: vec3<f32>, a: vec4<f32>, b: vec4<f32>, roof: vec4<f32>) -> vec2<f32> {
    let tag = i32(floor(a.w + 0.5));
    if (tag == 0 || tag == 1) {
        var t = intersect_iv(slab_iv(o.x, d.x, a.x, b.x), slab_iv(o.y, d.y, a.y, b.y));
        t = intersect_iv(t, slab_iv(o.z, d.z, a.z, b.z));
        if (tag == 1) {
            var axis_o = o.x;
            var axis_d = d.x;
            if (roof.w >= 0.5) {
                axis_o = o.y;
                axis_d = d.y;
            }
            t = intersect_iv(t, halfspace_iv(roof.x * axis_o + o.z, roof.x * axis_d + d.z, roof.y));
            t = intersect_iv(t, halfspace_iv(-roof.x * axis_o + o.z, -roof.x * axis_d + d.z, roof.z));
        }
        return t;
    }
    if (tag == 2) {
        return cylinder_iv(o, d, a.xy, b.xy, vec2<f32>(a.z, b.z));
    }
    if (tag == 3) {
        return ellipsoid_iv(o, d, a.xyz, b.xyz);
    }
    let neck = b.z - b.x;
    let cap = intersect_iv(
        ellipsoid_iv(o, d, vec3<f32>(a.xy, neck), vec3<f32>(b.x)),
        halfspace_iv(-o.z, -d.z, -max(neck, a.z)),
    );
    if (neck <= a.z) {
        return cap;
    }
    let body = cylinder_iv(o, d, a.xy, vec2<f32>(b.x, b.x), vec2<f32>(a.z, neck));
    if (cap.x > cap.y) {
        return body;
    }
    if (body.x > body.y) {
        return cap;
    }
    return vec2<f32>(min(cap.x, body.x), max(cap.y, body.y));
}

struct Part {
    a: vec4<f32>,
    b: vec4<f32>,
    roof: vec4<f32>,
};

fn material_part(mat: u32, i: u32) -> Part {
    let addr = mat + 5u + 3u * i;
    return Part(word(addr), word(addr + 1u), word(addr + 2u));
}

struct Hit {
    h: f32,
    index: i32,
};

fn reconstruct(mat: u32, o: vec3<f32>, count: u32, mask_group: f32, inside: bool) -> Hit {
    var preferred = Hit(-1.0, -1);
    var fallback = Hit(-1.0, -1);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let p = material_part(mat, i);
        let t = shape_interval(o, vec3<f32>(0.0, 1.0, 1.0), p.a, p.b, p.roof);
        if (t.y < max(t.x, 0.0)) {
            continue;
        }
        let matches_group = p.b.w == mask_group;
        if (mask_group < 0.0 || inside || !matches_group) {
            if (t.y > fallback.h) {
                fallback = Hit(t.y, i32(i));
            }
        }
        if (inside && matches_group && t.y > preferred.h) {
            preferred = Hit(t.y, i32(i));
        }
    }
    if (preferred.index >= 0) {
        return preferred;
    }
    return fallback;
}

fn face_normal(p: Part, o: vec3<f32>, t: f32) -> vec3<f32> {
    let dir = vec3<f32>(0.0, 1.0, 1.0);
    let point = o + dir * t;
    let tag = i32(floor(p.a.w + 0.5));
    if (tag == 0 || tag == 1) {
        if (p.b.y - o.y == t) {
            return vec3<f32>(0.0, 1.0, 0.0);
        }
        if (tag == 0) {
            return vec3<f32>(0.0, 0.0, 1.0);
        }
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), p.roof.w >= 0.5);
        let slope = p.roof.x * axis;
        let n1 = slope + vec3<f32>(0.0, 0.0, 1.0);
        let n2 = -slope + vec3<f32>(0.0, 0.0, 1.0);
        let nd1 = dot(n1, dir);
        if (nd1 > 0.0 && (p.roof.y - dot(n1, o)) / nd1 == t) {
            return normalize(n1);
        }
        return normalize(n2);
    }
    if (tag == 3) {
        return normalize((point - p.a.xyz) / (p.b.xyz * p.b.xyz));
    }
    if (tag == 4) {
        let neck = p.b.z - p.b.x;
        if (point.z >= neck) {
            return normalize(point - vec3<f32>(p.a.xy, neck));
        }
        return normalize(vec3<f32>(point.xy - p.a.xy, 0.0));
    }
    let radial = (point.xy - p.a.xy) / (p.b.xy * p.b.xy);
    let rel_xy = (point.xy - p.a.xy) / p.b.xy;
    if (point.z >= p.b.z && dot(rel_xy, rel_xy) < 1.0) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return normalize(vec3<f32>(radial, 0.0));
}

fn visible(p: LitVertex, info: vec4<f32>, map: texture_2d<f32>, pos: vec3<f32>, hit: Hit, count: u32) -> f32 {
    let q = floor(pos.xy + pos.z * info.zw);
    let texel = vec2<i32>(q - info.xy);
    let map_dims = vec2<i32>(textureDimensions(map));
    if (texel.x < 0 || texel.y < 0 || texel.x >= map_dims.x || texel.y >= map_dims.y) {
        return 1.0;
    }
    let bytes = vec4<u32>(round(textureLoad(map, texel, 0) * 255.0));
    let z = f32(bytes.r + 256u * bytes.g) / 16.0;
    if (z <= pos.z + rig.lights.z) {
        return 1.0;
    }
    let id = bytes.b + 256u * bytes.a;
    var threshold = pos.z;
    if (hit.index >= 0) {
        let group = material_part(p.metadata.x, u32(hit.index)).b.w;
        let scale = p.foot_scale.zw;
        let o = vec3<f32>((q + vec2<f32>(0.5, 0.5) - p.foot_scale.xy) / scale, 0.0);
        let d = vec3<f32>(-info.z * scale.y / scale.x, -info.w, 1.0);
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let part = material_part(p.metadata.x, i);
            if (part.b.w != group) {
                continue;
            }
            let t = shape_interval(o, d, part.a, part.b, part.roof);
            if (t.y >= max(t.x, 0.0)) {
                threshold = max(threshold, t.y * scale.y);
            }
        }
    } else if (p.metadata.y != 1u && id == p.metadata.z) {
        return 1.0;
    }
    return select(1.0, 0.0, z > threshold + rig.lights.z);
}

fn band_light(value: f32, bands: f32) -> f32 {
    let count = max(bands, 1.0);
    return ceil(clamp(value, 0.0, 1.0) * count) / count;
}

fn wrapped_band(n: vec3<f32>, l: vec3<f32>, wrap_w: f32) -> f32 {
    let ndl = (n.x * l.x + n.y * l.y) + n.z * l.z;
    return band_light((ndl + wrap_w) / (1.0 + wrap_w), rig.params.z);
}

fn hemisphere(bounce: vec3<f32>, sky: vec3<f32>, height_normal: f32) -> vec3<f32> {
    let weight = 0.5 + 0.5 * height_normal;
    return bounce * (1.0 - weight) + sky * weight;
}

fn encode_byte(value: f32) -> f32 {
    var result: u32 = 0u;
    for (var step: u32 = 128u; step != 0u; step = step >> 1u) {
        let trial = result + step;
        if (!(value < rig.srgb[trial - 1u].y)) {
            result = trial;
        }
    }
    return f32(result) / 255.0;
}

fn luma709(value: vec3<f32>) -> f32 {
    return (value.r * 0.2126 + value.g * 0.7152) + value.b * 0.0722;
}

struct ShadeSurfaceOut {
    rgb: vec3<f32>,
    share: f32,
};

fn shade_surface(
    albedo: vec3<f32>,
    normal: vec3<f32>,
    p: vec3<f32>,
    wrap_w: f32,
    readability: f32,
    visibility: vec2<f32>,
    contact: bool,
    emissive: f32,
    tint: vec3<f32>,
    lamp_list: u32,
    lamp_count: u32,
    relative: bool,
) -> ShadeSurfaceOut {
    var direct = vec3<f32>(0.0);
    var fully_visible = true;
    let dir_count = u32(max(rig.lights.x, 0.0));
    for (var i: u32 = 0u; i < dir_count; i = i + 1u) {
        let light = word(2u * i);
        let ci = word(2u * i + 1u).xyz;
        var dir_vis: f32 = 1.0;
        if (light.w == 0.0) {
            dir_vis = visibility.x;
        }
        if (light.w == 1.0) {
            dir_vis = visibility.y;
        }
        fully_visible = fully_visible && (dir_vis == 1.0);
        direct = direct + ci * (max(dir_vis, readability) * wrapped_band(normal, light.xyz, wrap_w));
    }

    var ao: f32 = 0.0;
    if (contact) {
        ao = rig.ao.y * band_light(1.0 - p.z / max(rig.ao.x, 0.0001), rig.ao.z);
    }
    let env = direct + hemisphere(rig.bounce.xyz, rig.sky.xyz, normal.z) * (1.0 - ao);

    var local = vec3<f32>(0.0);
    var reached = false;
    if (rig.lights.y > 0.0) {
        for (var i: u32 = 0u; i < lamp_count; i = i + 1u) {
            let address = u32(word(lamp_list + i).x);
            let sphere = word(address);
            let delta = sphere.xyz - p;
            let dist = sqrt((delta.x * delta.x + delta.y * delta.y) + delta.z * delta.z);
            let axis = word(address + 2u);
            let lb = band_light(1.0 - dist / max(sphere.w, 0.0001), axis.w);
            if (lb <= 0.0) {
                continue;
            }
            let l = delta / max(dist, 0.000001);
            let spot = word(address + 3u);
            var cone: f32 = 1.0;
            if (spot.z != 0.0) {
                let cosine = dot(-l, axis.xyz);
                if (spot.x <= spot.y + 0.00001) {
                    cone = select(0.0, 1.0, cosine >= spot.y);
                } else {
                    let t = clamp((cosine - spot.y) / (spot.x - spot.y), 0.0, 1.0);
                    cone = t * t * (3.0 - 2.0 * t);
                }
            }
            if (cone > 0.0) {
                let lcol = word(address + 1u);
                local = local + ((rig.lights.y * lcol.xyz) * lcol.w) * ((lb * cone) * wrapped_band(normal, l, wrap_w));
                reached = true;
            }
        }
    }

    let tinted = tint.x >= 0.0;
    let emission_preserves_art = select(emissive <= 1.0, emissive == 0.0, tinted);
    if (relative && rig.params.w != 0.0 && fully_visible && ao == 0.0 && !reached && emission_preserves_art) {
        return ShadeSurfaceOut(albedo, 0.0);
    }

    let ref_n = select(vec3<f32>(0.0, 0.0, 1.0), normal, relative);
    let reference = hemisphere(rig.ref_bounce.xyz, rig.ref_sky.xyz, ref_n.z)
                  + rig.ref_ci.xyz * wrapped_band(ref_n, rig.ref_sun.xyz, wrap_w);
    let denom = max(reference * rig.params.x, vec3<f32>(1.0e-6));
    let ratio = min((env + local) / denom, vec3<f32>(rig.params.y));
    let bytes = vec3<u32>(floor(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5));
    let art = vec3<f32>(rig.srgb[bytes.x].x, rig.srgb[bytes.y].x, rig.srgb[bytes.z].x);
    var linear = art * max(ratio, vec3<f32>(emissive));
    if (tinted) {
        let amount = clamp(emissive, 0.0, 1.0);
        let luma = (art.r * 0.2126 + art.g * 0.7152) + art.b * 0.0722;
        linear = (art * ratio) * (1.0 - amount) + ((rig.ao.w * luma) * tint) * amount;
    }
    let env_ratio = min(env / denom, vec3<f32>(rig.params.y));
    var share = 1.0 - luma709(env_ratio) / max(luma709(max(ratio, vec3<f32>(emissive))), 1.0e-6);
    if (tinted) {
        let mix_amount = clamp(emissive, 0.0, 1.0);
        share = 1.0 - luma709(env_ratio) / max(luma709(ratio), 1.0e-6);
        if (mix_amount > 0.0) {
            share = 1.0 - luma709(art * env_ratio) * (1.0 - mix_amount) / max(luma709(linear), 1.0e-6);
        }
    }
    let q_share = floor(clamp(share, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
    let encoded = vec3<f32>(encode_byte(linear.r), encode_byte(linear.g), encode_byte(linear.b));
    return ShadeSurfaceOut(encoded, q_share);
}

struct ShadeWorldOut {
    color: vec4<f32>,
    share: f32,
};

fn shade_world(p: LitVertex, raw: vec4<f32>) -> ShadeWorldOut {
    let color = raw * p.color;
    if (color.a <= 0.0) {
        discard;
    }
    if (p.metadata.y == 0u) {
        return ShadeWorldOut(color, 0.0);
    }
    let size = vec2<f32>(textureDimensions(sprite_texture));
    let texel = floor(p.uv * size);
    let ground = p.metadata.y == 1u;
    var world = (floor((rig.grid.xy + floor(p.target_px)) / max(rig.grid.z, 1.0)) + vec2<f32>(0.5, 0.5)) / max(rig.grid.w, 1.0);
    if (!ground) {
        let frame = round(p.frame * vec4<f32>(size.x, size.y, size.x, size.y));
        let center = texel + vec2<f32>(0.5, 0.5) - frame.xy;
        let span = frame.zw - frame.xy;
        world = p.origin + (p.axes.xy / span.x) * center.x + (p.axes.zw / span.y) * center.y;
    }
    let local = (world - p.foot_scale.xy) / p.foot_scale.zw;
    let mat = p.metadata.x;
    let surface = word(mat);
    let geom = word(mat + 1u);
    let emission = word(mat + 2u);
    let addresses = word(mat + 3u);
    let emission_frame = word(mat + 4u);
    var hit = Hit(-1.0, -1);
    var normal = select(vec3<f32>(0.0, 0.6, 0.8), vec3<f32>(0.0, 0.0, 1.0), ground);
    let count = u32(max(geom.x, 0.0));
    if (count > 0u && p.metadata.y >= 3u) {
        var inside = false;
        if (geom.y >= 0.0) {
            let sz = vec2<i32>(textureDimensions(receiver_mask));
            let max_c = max(sz - vec2<i32>(1, 1), vec2<i32>(0, 0));
            let tc = clamp(vec2<i32>(floor(p.uv * vec2<f32>(sz))), vec2<i32>(0, 0), max_c);
            inside = textureLoad(receiver_mask, tc, 0).r > (127.0 / 255.0);
        }
        let o = vec3<f32>(local, 0.0);
        hit = reconstruct(mat, o, count, geom.y, inside);
        if (hit.index >= 0 && surface.y > 0.0) {
            let n = face_normal(material_part(mat, u32(hit.index)), o, hit.h);
            let world_n = normalize(n / vec3<f32>(p.foot_scale.z, p.foot_scale.w, p.foot_scale.w));
            normal = normalize(normal * (1.0 - surface.y) + world_n * surface.y);
        }
    }
    var h = select(max(0.0, p.foot_scale.y - world.y), surface.w, ground);
    if (hit.index >= 0) {
        h = hit.h * p.foot_scale.w;
    }
    let pos = vec3<f32>(world.x, world.y + h, h);
    var vis = vec2<f32>(1.0, 1.0);
    if (rig.lights.w >= 1.0) {
        vis.x = visible(p, rig.map0, occlusion0, pos, hit, count);
    }
    if (rig.lights.w >= 2.0) {
        vis.y = visible(p, rig.map1, occlusion1, pos, hit, count);
    }
    let ao_coord = vec2<i32>(floor(pos.xy * rig.grid.z * rig.grid.w) - rig.grid.xy);
    let contact_dims = vec2<i32>(textureDimensions(contacts));
    let ao = ao_coord.x >= 0 && ao_coord.y >= 0 && ao_coord.x < contact_dims.x && ao_coord.y < contact_dims.y
             && textureLoad(contacts, ao_coord, 0).r > 0.5;
    var e: f32 = 0.0;
    let coord = (texel - emission_frame.xy) * emission_frame.z;
    let rect_count = u32(max(geom.z, 0.0));
    for (var i: u32 = 0u; i < rect_count; i = i + 1u) {
        let rect = word(u32(addresses.x) + i);
        if (coord.x >= rect.x && coord.y >= rect.y && coord.x < rect.z && coord.y < rect.w) {
            e = geom.w;
            break;
        }
    }
    let shaded = shade_surface(
        color.rgb,
        normal,
        pos,
        surface.x,
        surface.z,
        vis,
        ao,
        e,
        emission.xyz,
        u32(addresses.y),
        u32(addresses.z),
        p.metadata.y != 4u,
    );
    return ShadeWorldOut(vec4<f32>(shaded.rgb, color.a), shaded.share);
}

@fragment
fn fs_lit(p: LitVertex) -> @location(0) vec4<f32> {
    let raw = textureSample(sprite_texture, sprite_sampler, p.uv);
    return shade_world(p, raw).color;
}

struct GradedSprite {
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
};

@fragment
fn fs_graded_sprite(p: LitVertex) -> GradedSprite {
    let raw = textureSample(sprite_texture, sprite_sampler, p.uv);
    let out = shade_world(p, raw);
    return GradedSprite(out.color, vec4<f32>(out.share, 0.0, 0.0, out.color.a));
}

struct ObliqueSpriteEval {
    color: vec4<f32>,
    share: f32,
    depth: f32,
};

fn evaluate_oblique_sprite(p: LitVertex, raw: vec4<f32>) -> ObliqueSpriteEval {
    var color = raw * p.color;
    if (color.a <= 0.0) {
        discard;
    }
    var share: f32 = 0.0;
    if (rig.oblique.z > 0.5) {
        let lit = shade_world(p, raw);
        color = lit.color;
        share = lit.share;
    }
    var depth: f32 = 0.0;
    if (p.metadata.y != 0u) {
        let zoom_prod = max(rig.grid.z * rig.grid.w, 1.0);
        let plane = (rig.grid.xy + p.pos.xy) / zoom_prod;
        let mat = p.metadata.x;
        let surface = word(mat);
        var h = surface.w;
        if (p.metadata.y == 2u) {
            h = surface.w + max(0.0, p.foot_scale.y - plane.y);
        } else if (p.metadata.y >= 3u) {
            h = surface.w + max(0.0, p.foot_scale.y - plane.y);
            let geom = word(mat + 1u);
            let count = u32(max(geom.x, 0.0));
            if (count > 0u) {
                var inside = false;
                if (geom.y >= 0.0) {
                    let sz = vec2<i32>(textureDimensions(receiver_mask));
                    let max_c = max(sz - vec2<i32>(1, 1), vec2<i32>(0, 0));
                    let tc = clamp(vec2<i32>(floor(p.uv * vec2<f32>(sz))), vec2<i32>(0, 0), max_c);
                    inside = textureLoad(receiver_mask, tc, 0).r > (127.0 / 255.0);
                }
                let local = (plane - p.foot_scale.xy) / p.foot_scale.zw;
                let o = vec3<f32>(local, 0.0);
                let hit = reconstruct(mat, o, count, geom.y, inside);
                if (hit.index >= 0) {
                    h = surface.w + hit.h * p.foot_scale.w;
                }
            }
        }
        depth = clamp((plane.y + 2.0 * h) * rig.oblique.x + rig.oblique.y, 0.0, 1.0);
    }
    return ObliqueSpriteEval(color, share, depth);
}

struct ObliqueCardOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_oblique_card(p: LitVertex) -> ObliqueCardOut {
    let raw = textureSample(sprite_texture, sprite_sampler, p.uv);
    let ev = evaluate_oblique_sprite(p, raw);
    return ObliqueCardOut(ev.color, ev.depth);
}

struct GradedObliqueCardOut {
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_graded_oblique_card(p: LitVertex) -> GradedObliqueCardOut {
    let raw = textureSample(sprite_texture, sprite_sampler, p.uv);
    let ev = evaluate_oblique_sprite(p, raw);
    return GradedObliqueCardOut(ev.color, vec4<f32>(ev.share, 0.0, 0.0, ev.color.a), ev.depth);
}

@fragment
fn fs_mask_write_rgba(p: LitVertex) -> @location(0) vec4<f32> {
    let a = textureSample(sprite_texture, sprite_sampler, p.uv).a;
    if (a <= p.color.a) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@fragment
fn fs_mask_write_rgba_graded(p: LitVertex) -> GradedSprite {
    let a = textureSample(sprite_texture, sprite_sampler, p.uv).a;
    if (a <= p.color.a) {
        discard;
    }
    return GradedSprite(vec4<f32>(0.0), vec4<f32>(0.0));
}
"#;

/// Indexed-palette (`R8Unorm` slot + `Rgba8Unorm` palette strip) forward 2.5D lighting WGSL shader
/// (`fs_lit_palette`, `fs_graded_palette`, `ShaderTier::WebGl2Compat` GLSL ES 3.00 clean).
pub const LIT_WORLD_PALETTE_2D_WGSL: &str = r#"
struct LitViewUniform2d {
    zoom_inv_target: vec4<f32>,
    rem_pad: vec4<f32>,
};

struct RigUniform2d {
    sky: vec4<f32>,
    bounce: vec4<f32>,
    ref_sky: vec4<f32>,
    ref_bounce: vec4<f32>,
    ref_sun: vec4<f32>,
    ref_ci: vec4<f32>,
    params: vec4<f32>,
    ao: vec4<f32>,
    lights: vec4<f32>,
    grid: vec4<f32>,
    map0: vec4<f32>,
    map1: vec4<f32>,
    oblique: vec4<f32>,
    srgb: array<vec4<f32>, 256>,
};

@group(0) @binding(0) var<uniform> view: LitViewUniform2d;
@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var sprite_sampler: sampler;
@group(1) @binding(2) var palette_texture: texture_2d<f32>;
@group(2) @binding(0) var<uniform> rig: RigUniform2d;
@group(2) @binding(1) var material_table: texture_2d<f32>;
@group(2) @binding(2) var occlusion0: texture_2d<f32>;
@group(2) @binding(3) var occlusion1: texture_2d<f32>;
@group(2) @binding(4) var contacts: texture_2d<f32>;
@group(3) @binding(0) var receiver_mask: texture_2d<f32>;

struct SpriteInput {
    @location(0) origin: vec2<f32>,
    @location(1) axis_x: vec2<f32>,
    @location(2) axis_y: vec2<f32>,
    @location(3) depth: vec2<f32>,
    @location(4) uv_rect: vec4<f32>,
    @location(5) tint: vec4<f32>,
    @location(6) foot_scale: vec4<f32>,
    @location(7) metadata: vec4<u32>,
};

struct LitVertex {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) color: vec4<f32>,
    @location(2) @interpolate(flat) row: f32,
    @location(3) @interpolate(flat) foot_scale: vec4<f32>,
    @location(4) @interpolate(flat) metadata: vec4<u32>,
    @location(5) @interpolate(flat) origin: vec2<f32>,
    @location(6) @interpolate(flat) axes: vec4<f32>,
    @location(7) @interpolate(flat) frame: vec4<f32>,
    @location(8) target_px: vec2<f32>,
};

@vertex
fn vs_lit(@builtin(vertex_index) ix: u32, sprite: SpriteInput) -> LitVertex {
    let corner = vec2<f32>(f32(ix & 1u), f32((ix >> 1u) & 1u));
    let world = sprite.origin + sprite.axis_x * corner.x + sprite.axis_y * corner.y;
    let scene_zoom = max(view.zoom_inv_target.x, 1.0);
    let target_px = world * scene_zoom - view.rem_pad.xy;
    let ndc_x = target_px.x * view.zoom_inv_target.z - 1.0;
    let ndc_y = 1.0 - target_px.y * view.zoom_inv_target.w;

    var out: LitVertex;
    out.pos = vec4<f32>(ndc_x, ndc_y, clamp(sprite.depth.x, 0.0, 1.0), 1.0);
    out.uv = mix(sprite.uv_rect.xy, sprite.uv_rect.zw, corner);
    out.color = sprite.tint;
    out.row = sprite.depth.y;
    out.foot_scale = sprite.foot_scale;
    out.metadata = sprite.metadata;
    out.origin = sprite.origin;
    out.axes = vec4<f32>(sprite.axis_x, sprite.axis_y);
    out.frame = sprite.uv_rect;
    out.target_px = target_px;
    return out;
}

fn word(i: u32) -> vec4<f32> {
    let dims = vec2<u32>(textureDimensions(material_table));
    let w = max(dims.x, 1u);
    let coord = vec2<i32>(i32(i % w), i32(i / w));
    return textureLoad(material_table, coord, 0);
}

fn intersect_iv(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(max(a.x, b.x), min(a.y, b.y));
}

fn slab_iv(o: f32, d: f32, lo: f32, hi: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o >= lo && o <= hi) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let entry = (lo - o) / d;
    let exit_t = (hi - o) / d;
    return vec2<f32>(min(entry, exit_t), max(entry, exit_t));
}

fn halfspace_iv(o: f32, d: f32, c: f32) -> vec2<f32> {
    if (d == 0.0) {
        if (o <= c) {
            return vec2<f32>(-1.0e30, 1.0e30);
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let t = (c - o) / d;
    if (d > 0.0) {
        return vec2<f32>(-1.0e30, t);
    }
    return vec2<f32>(t, 1.0e30);
}

fn quadratic_iv(a: f32, b: f32, c: f32) -> vec2<f32> {
    let disc = b * b - 4.0 * a * c;
    if (disc < 0.0) {
        return vec2<f32>(1.0e30, -1.0e30);
    }
    let s = sqrt(disc);
    return vec2<f32>(-b - s, -b + s) / (2.0 * a);
}

fn ellipsoid_iv(o: vec3<f32>, d: vec3<f32>, center: vec3<f32>, radii: vec3<f32>) -> vec2<f32> {
    let p = (o - center) / radii;
    let v = d / radii;
    return quadratic_iv(dot(v, v), 2.0 * dot(p, v), dot(p, p) - 1.0);
}

fn cylinder_iv(o: vec3<f32>, d: vec3<f32>, center: vec2<f32>, radii: vec2<f32>, h: vec2<f32>) -> vec2<f32> {
    let p = (o.xy - center) / radii;
    let v = d.xy / radii;
    let a = dot(v, v);
    let c = dot(p, p) - 1.0;
    let caps = slab_iv(o.z, d.z, h.x, h.y);
    if (a <= 1.0e-12) {
        if (c <= 0.0) {
            return caps;
        }
        return vec2<f32>(1.0e30, -1.0e30);
    }
    return intersect_iv(caps, quadratic_iv(a, 2.0 * dot(p, v), c));
}

fn shape_interval(o: vec3<f32>, d: vec3<f32>, a: vec4<f32>, b: vec4<f32>, roof: vec4<f32>) -> vec2<f32> {
    let tag = i32(floor(a.w + 0.5));
    if (tag == 0 || tag == 1) {
        var t = intersect_iv(slab_iv(o.x, d.x, a.x, b.x), slab_iv(o.y, d.y, a.y, b.y));
        t = intersect_iv(t, slab_iv(o.z, d.z, a.z, b.z));
        if (tag == 1) {
            var axis_o = o.x;
            var axis_d = d.x;
            if (roof.w >= 0.5) {
                axis_o = o.y;
                axis_d = d.y;
            }
            t = intersect_iv(t, halfspace_iv(roof.x * axis_o + o.z, roof.x * axis_d + d.z, roof.y));
            t = intersect_iv(t, halfspace_iv(-roof.x * axis_o + o.z, -roof.x * axis_d + d.z, roof.z));
        }
        return t;
    }
    if (tag == 2) {
        return cylinder_iv(o, d, a.xy, b.xy, vec2<f32>(a.z, b.z));
    }
    if (tag == 3) {
        return ellipsoid_iv(o, d, a.xyz, b.xyz);
    }
    let neck = b.z - b.x;
    let cap = intersect_iv(
        ellipsoid_iv(o, d, vec3<f32>(a.xy, neck), vec3<f32>(b.x)),
        halfspace_iv(-o.z, -d.z, -max(neck, a.z)),
    );
    if (neck <= a.z) {
        return cap;
    }
    let body = cylinder_iv(o, d, a.xy, vec2<f32>(b.x, b.x), vec2<f32>(a.z, neck));
    if (cap.x > cap.y) {
        return body;
    }
    if (body.x > body.y) {
        return cap;
    }
    return vec2<f32>(min(cap.x, body.x), max(cap.y, body.y));
}

struct Part {
    a: vec4<f32>,
    b: vec4<f32>,
    roof: vec4<f32>,
};

fn material_part(mat: u32, i: u32) -> Part {
    let addr = mat + 5u + 3u * i;
    return Part(word(addr), word(addr + 1u), word(addr + 2u));
}

struct Hit {
    h: f32,
    index: i32,
};

fn reconstruct(mat: u32, o: vec3<f32>, count: u32, mask_group: f32, inside: bool) -> Hit {
    var preferred = Hit(-1.0, -1);
    var fallback = Hit(-1.0, -1);
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let p = material_part(mat, i);
        let t = shape_interval(o, vec3<f32>(0.0, 1.0, 1.0), p.a, p.b, p.roof);
        if (t.y < max(t.x, 0.0)) {
            continue;
        }
        let matches_group = p.b.w == mask_group;
        if (mask_group < 0.0 || inside || !matches_group) {
            if (t.y > fallback.h) {
                fallback = Hit(t.y, i32(i));
            }
        }
        if (inside && matches_group && t.y > preferred.h) {
            preferred = Hit(t.y, i32(i));
        }
    }
    if (preferred.index >= 0) {
        return preferred;
    }
    return fallback;
}

fn face_normal(p: Part, o: vec3<f32>, t: f32) -> vec3<f32> {
    let dir = vec3<f32>(0.0, 1.0, 1.0);
    let point = o + dir * t;
    let tag = i32(floor(p.a.w + 0.5));
    if (tag == 0 || tag == 1) {
        if (p.b.y - o.y == t) {
            return vec3<f32>(0.0, 1.0, 0.0);
        }
        if (tag == 0) {
            return vec3<f32>(0.0, 0.0, 1.0);
        }
        let axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), p.roof.w >= 0.5);
        let slope = p.roof.x * axis;
        let n1 = slope + vec3<f32>(0.0, 0.0, 1.0);
        let n2 = -slope + vec3<f32>(0.0, 0.0, 1.0);
        let nd1 = dot(n1, dir);
        if (nd1 > 0.0 && (p.roof.y - dot(n1, o)) / nd1 == t) {
            return normalize(n1);
        }
        return normalize(n2);
    }
    if (tag == 3) {
        return normalize((point - p.a.xyz) / (p.b.xyz * p.b.xyz));
    }
    if (tag == 4) {
        let neck = p.b.z - p.b.x;
        if (point.z >= neck) {
            return normalize(point - vec3<f32>(p.a.xy, neck));
        }
        return normalize(vec3<f32>(point.xy - p.a.xy, 0.0));
    }
    let radial = (point.xy - p.a.xy) / (p.b.xy * p.b.xy);
    let rel_xy = (point.xy - p.a.xy) / p.b.xy;
    if (point.z >= p.b.z && dot(rel_xy, rel_xy) < 1.0) {
        return vec3<f32>(0.0, 0.0, 1.0);
    }
    return normalize(vec3<f32>(radial, 0.0));
}

fn visible(p: LitVertex, info: vec4<f32>, map: texture_2d<f32>, pos: vec3<f32>, hit: Hit, count: u32) -> f32 {
    let q = floor(pos.xy + pos.z * info.zw);
    let texel = vec2<i32>(q - info.xy);
    let map_dims = vec2<i32>(textureDimensions(map));
    if (texel.x < 0 || texel.y < 0 || texel.x >= map_dims.x || texel.y >= map_dims.y) {
        return 1.0;
    }
    let bytes = vec4<u32>(round(textureLoad(map, texel, 0) * 255.0));
    let z = f32(bytes.r + 256u * bytes.g) / 16.0;
    if (z <= pos.z + rig.lights.z) {
        return 1.0;
    }
    let id = bytes.b + 256u * bytes.a;
    var threshold = pos.z;
    if (hit.index >= 0) {
        let group = material_part(p.metadata.x, u32(hit.index)).b.w;
        let scale = p.foot_scale.zw;
        let o = vec3<f32>((q + vec2<f32>(0.5, 0.5) - p.foot_scale.xy) / scale, 0.0);
        let d = vec3<f32>(-info.z * scale.y / scale.x, -info.w, 1.0);
        for (var i: u32 = 0u; i < count; i = i + 1u) {
            let part = material_part(p.metadata.x, i);
            if (part.b.w != group) {
                continue;
            }
            let t = shape_interval(o, d, part.a, part.b, part.roof);
            if (t.y >= max(t.x, 0.0)) {
                threshold = max(threshold, t.y * scale.y);
            }
        }
    } else if (p.metadata.y != 1u && id == p.metadata.z) {
        return 1.0;
    }
    return select(1.0, 0.0, z > threshold + rig.lights.z);
}

fn band_light(value: f32, bands: f32) -> f32 {
    let count = max(bands, 1.0);
    return ceil(clamp(value, 0.0, 1.0) * count) / count;
}

fn wrapped_band(n: vec3<f32>, l: vec3<f32>, wrap_w: f32) -> f32 {
    let ndl = (n.x * l.x + n.y * l.y) + n.z * l.z;
    return band_light((ndl + wrap_w) / (1.0 + wrap_w), rig.params.z);
}

fn hemisphere(bounce: vec3<f32>, sky: vec3<f32>, height_normal: f32) -> vec3<f32> {
    let weight = 0.5 + 0.5 * height_normal;
    return bounce * (1.0 - weight) + sky * weight;
}

fn encode_byte(value: f32) -> f32 {
    var result: u32 = 0u;
    for (var step: u32 = 128u; step != 0u; step = step >> 1u) {
        let trial = result + step;
        if (!(value < rig.srgb[trial - 1u].y)) {
            result = trial;
        }
    }
    return f32(result) / 255.0;
}

fn luma709(value: vec3<f32>) -> f32 {
    return (value.r * 0.2126 + value.g * 0.7152) + value.b * 0.0722;
}

struct ShadeSurfaceOut {
    rgb: vec3<f32>,
    share: f32,
};

fn shade_surface(
    albedo: vec3<f32>,
    normal: vec3<f32>,
    p: vec3<f32>,
    wrap_w: f32,
    readability: f32,
    visibility: vec2<f32>,
    contact: bool,
    emissive: f32,
    tint: vec3<f32>,
    lamp_list: u32,
    lamp_count: u32,
    relative: bool,
) -> ShadeSurfaceOut {
    var direct = vec3<f32>(0.0);
    var fully_visible = true;
    let dir_count = u32(max(rig.lights.x, 0.0));
    for (var i: u32 = 0u; i < dir_count; i = i + 1u) {
        let light = word(2u * i);
        let ci = word(2u * i + 1u).xyz;
        var dir_vis: f32 = 1.0;
        if (light.w == 0.0) {
            dir_vis = visibility.x;
        }
        if (light.w == 1.0) {
            dir_vis = visibility.y;
        }
        fully_visible = fully_visible && (dir_vis == 1.0);
        direct = direct + ci * (max(dir_vis, readability) * wrapped_band(normal, light.xyz, wrap_w));
    }

    var ao: f32 = 0.0;
    if (contact) {
        ao = rig.ao.y * band_light(1.0 - p.z / max(rig.ao.x, 0.0001), rig.ao.z);
    }
    let env = direct + hemisphere(rig.bounce.xyz, rig.sky.xyz, normal.z) * (1.0 - ao);

    var local = vec3<f32>(0.0);
    var reached = false;
    if (rig.lights.y > 0.0) {
        for (var i: u32 = 0u; i < lamp_count; i = i + 1u) {
            let address = u32(word(lamp_list + i).x);
            let sphere = word(address);
            let delta = sphere.xyz - p;
            let dist = sqrt((delta.x * delta.x + delta.y * delta.y) + delta.z * delta.z);
            let axis = word(address + 2u);
            let lb = band_light(1.0 - dist / max(sphere.w, 0.0001), axis.w);
            if (lb <= 0.0) {
                continue;
            }
            let l = delta / max(dist, 0.000001);
            let spot = word(address + 3u);
            var cone: f32 = 1.0;
            if (spot.z != 0.0) {
                let cosine = dot(-l, axis.xyz);
                if (spot.x <= spot.y + 0.00001) {
                    cone = select(0.0, 1.0, cosine >= spot.y);
                } else {
                    let t = clamp((cosine - spot.y) / (spot.x - spot.y), 0.0, 1.0);
                    cone = t * t * (3.0 - 2.0 * t);
                }
            }
            if (cone > 0.0) {
                let lcol = word(address + 1u);
                local = local + ((rig.lights.y * lcol.xyz) * lcol.w) * ((lb * cone) * wrapped_band(normal, l, wrap_w));
                reached = true;
            }
        }
    }

    let tinted = tint.x >= 0.0;
    let emission_preserves_art = select(emissive <= 1.0, emissive == 0.0, tinted);
    if (relative && rig.params.w != 0.0 && fully_visible && ao == 0.0 && !reached && emission_preserves_art) {
        return ShadeSurfaceOut(albedo, 0.0);
    }

    let ref_n = select(vec3<f32>(0.0, 0.0, 1.0), normal, relative);
    let reference = hemisphere(rig.ref_bounce.xyz, rig.ref_sky.xyz, ref_n.z)
                  + rig.ref_ci.xyz * wrapped_band(ref_n, rig.ref_sun.xyz, wrap_w);
    let denom = max(reference * rig.params.x, vec3<f32>(1.0e-6));
    let ratio = min((env + local) / denom, vec3<f32>(rig.params.y));
    let bytes = vec3<u32>(floor(clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5));
    let art = vec3<f32>(rig.srgb[bytes.x].x, rig.srgb[bytes.y].x, rig.srgb[bytes.z].x);
    var linear = art * max(ratio, vec3<f32>(emissive));
    if (tinted) {
        let amount = clamp(emissive, 0.0, 1.0);
        let luma = (art.r * 0.2126 + art.g * 0.7152) + art.b * 0.0722;
        linear = (art * ratio) * (1.0 - amount) + ((rig.ao.w * luma) * tint) * amount;
    }
    let env_ratio = min(env / denom, vec3<f32>(rig.params.y));
    var share = 1.0 - luma709(env_ratio) / max(luma709(max(ratio, vec3<f32>(emissive))), 1.0e-6);
    if (tinted) {
        let mix_amount = clamp(emissive, 0.0, 1.0);
        share = 1.0 - luma709(env_ratio) / max(luma709(ratio), 1.0e-6);
        if (mix_amount > 0.0) {
            share = 1.0 - luma709(art * env_ratio) * (1.0 - mix_amount) / max(luma709(linear), 1.0e-6);
        }
    }
    let q_share = floor(clamp(share, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
    let encoded = vec3<f32>(encode_byte(linear.r), encode_byte(linear.g), encode_byte(linear.b));
    return ShadeSurfaceOut(encoded, q_share);
}

struct ShadeWorldOut {
    color: vec4<f32>,
    share: f32,
};

fn shade_world(p: LitVertex, raw: vec4<f32>) -> ShadeWorldOut {
    let color = raw * p.color;
    if (color.a <= 0.0) {
        discard;
    }
    if (p.metadata.y == 0u) {
        return ShadeWorldOut(color, 0.0);
    }
    let size = vec2<f32>(textureDimensions(sprite_texture));
    let texel = floor(p.uv * size);
    let ground = p.metadata.y == 1u;
    var world = (floor((rig.grid.xy + floor(p.target_px)) / max(rig.grid.z, 1.0)) + vec2<f32>(0.5, 0.5)) / max(rig.grid.w, 1.0);
    if (!ground) {
        let frame = round(p.frame * vec4<f32>(size.x, size.y, size.x, size.y));
        let center = texel + vec2<f32>(0.5, 0.5) - frame.xy;
        let span = frame.zw - frame.xy;
        world = p.origin + (p.axes.xy / span.x) * center.x + (p.axes.zw / span.y) * center.y;
    }
    let local = (world - p.foot_scale.xy) / p.foot_scale.zw;
    let mat = p.metadata.x;
    let surface = word(mat);
    let geom = word(mat + 1u);
    let emission = word(mat + 2u);
    let addresses = word(mat + 3u);
    let emission_frame = word(mat + 4u);
    var hit = Hit(-1.0, -1);
    var normal = select(vec3<f32>(0.0, 0.6, 0.8), vec3<f32>(0.0, 0.0, 1.0), ground);
    let count = u32(max(geom.x, 0.0));
    if (count > 0u && p.metadata.y >= 3u) {
        var inside = false;
        if (geom.y >= 0.0) {
            let sz = vec2<i32>(textureDimensions(receiver_mask));
            let max_c = max(sz - vec2<i32>(1, 1), vec2<i32>(0, 0));
            let tc = clamp(vec2<i32>(floor(p.uv * vec2<f32>(sz))), vec2<i32>(0, 0), max_c);
            inside = textureLoad(receiver_mask, tc, 0).r > (127.0 / 255.0);
        }
        let o = vec3<f32>(local, 0.0);
        hit = reconstruct(mat, o, count, geom.y, inside);
        if (hit.index >= 0 && surface.y > 0.0) {
            let n = face_normal(material_part(mat, u32(hit.index)), o, hit.h);
            let world_n = normalize(n / vec3<f32>(p.foot_scale.z, p.foot_scale.w, p.foot_scale.w));
            normal = normalize(normal * (1.0 - surface.y) + world_n * surface.y);
        }
    }
    var h = select(max(0.0, p.foot_scale.y - world.y), surface.w, ground);
    if (hit.index >= 0) {
        h = hit.h * p.foot_scale.w;
    }
    let pos = vec3<f32>(world.x, world.y + h, h);
    var vis = vec2<f32>(1.0, 1.0);
    if (rig.lights.w >= 1.0) {
        vis.x = visible(p, rig.map0, occlusion0, pos, hit, count);
    }
    if (rig.lights.w >= 2.0) {
        vis.y = visible(p, rig.map1, occlusion1, pos, hit, count);
    }
    let ao_coord = vec2<i32>(floor(pos.xy * rig.grid.z * rig.grid.w) - rig.grid.xy);
    let contact_dims = vec2<i32>(textureDimensions(contacts));
    let ao = ao_coord.x >= 0 && ao_coord.y >= 0 && ao_coord.x < contact_dims.x && ao_coord.y < contact_dims.y
             && textureLoad(contacts, ao_coord, 0).r > 0.5;
    var e: f32 = 0.0;
    let coord = (texel - emission_frame.xy) * emission_frame.z;
    let rect_count = u32(max(geom.z, 0.0));
    for (var i: u32 = 0u; i < rect_count; i = i + 1u) {
        let rect = word(u32(addresses.x) + i);
        if (coord.x >= rect.x && coord.y >= rect.y && coord.x < rect.z && coord.y < rect.w) {
            e = geom.w;
            break;
        }
    }
    let shaded = shade_surface(
        color.rgb,
        normal,
        pos,
        surface.x,
        surface.z,
        vis,
        ao,
        e,
        emission.xyz,
        u32(addresses.y),
        u32(addresses.z),
        p.metadata.y != 4u,
    );
    return ShadeWorldOut(vec4<f32>(shaded.rgb, color.a), shaded.share);
}

fn sample_palette_raw(p: LitVertex) -> vec4<f32> {
    let index = textureSample(sprite_texture, sprite_sampler, p.uv).r;
    let size = vec2<i32>(textureDimensions(palette_texture));
    let max_x = max(size.x - 1, 0);
    let max_y = max(size.y - 1, 0);
    let slot = clamp(i32(round(index * 255.0)), 0, max_x);
    let row = clamp(i32(floor(p.row + 0.5)), 0, max_y);
    return textureLoad(palette_texture, vec2<i32>(slot, row), 0);
}

@fragment
fn fs_lit_palette(p: LitVertex) -> @location(0) vec4<f32> {
    let raw = sample_palette_raw(p);
    return shade_world(p, raw).color;
}

struct GradedSprite {
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
};

@fragment
fn fs_graded_palette(p: LitVertex) -> GradedSprite {
    let raw = sample_palette_raw(p);
    let out = shade_world(p, raw);
    return GradedSprite(out.color, vec4<f32>(out.share, 0.0, 0.0, out.color.a));
}

struct ObliqueSpriteEval {
    color: vec4<f32>,
    share: f32,
    depth: f32,
};

fn evaluate_oblique_sprite(p: LitVertex, raw: vec4<f32>) -> ObliqueSpriteEval {
    var color = raw * p.color;
    if (color.a <= 0.0) {
        discard;
    }
    var share: f32 = 0.0;
    if (rig.oblique.z > 0.5) {
        let lit = shade_world(p, raw);
        color = lit.color;
        share = lit.share;
    }
    var depth: f32 = 0.0;
    if (p.metadata.y != 0u) {
        let zoom_prod = max(rig.grid.z * rig.grid.w, 1.0);
        let plane = (rig.grid.xy + p.pos.xy) / zoom_prod;
        let mat = p.metadata.x;
        let surface = word(mat);
        var h = surface.w;
        if (p.metadata.y == 2u) {
            h = surface.w + max(0.0, p.foot_scale.y - plane.y);
        } else if (p.metadata.y >= 3u) {
            h = surface.w + max(0.0, p.foot_scale.y - plane.y);
            let geom = word(mat + 1u);
            let count = u32(max(geom.x, 0.0));
            if (count > 0u) {
                var inside = false;
                if (geom.y >= 0.0) {
                    let sz = vec2<i32>(textureDimensions(receiver_mask));
                    let max_c = max(sz - vec2<i32>(1, 1), vec2<i32>(0, 0));
                    let tc = clamp(vec2<i32>(floor(p.uv * vec2<f32>(sz))), vec2<i32>(0, 0), max_c);
                    inside = textureLoad(receiver_mask, tc, 0).r > (127.0 / 255.0);
                }
                let local = (plane - p.foot_scale.xy) / p.foot_scale.zw;
                let o = vec3<f32>(local, 0.0);
                let hit = reconstruct(mat, o, count, geom.y, inside);
                if (hit.index >= 0) {
                    h = surface.w + hit.h * p.foot_scale.w;
                }
            }
        }
        depth = clamp((plane.y + 2.0 * h) * rig.oblique.x + rig.oblique.y, 0.0, 1.0);
    }
    return ObliqueSpriteEval(color, share, depth);
}

struct ObliqueCardOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_oblique_palette(p: LitVertex) -> ObliqueCardOut {
    let raw = sample_palette_raw(p);
    let ev = evaluate_oblique_sprite(p, raw);
    return ObliqueCardOut(ev.color, ev.depth);
}

struct GradedObliqueCardOut {
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

@fragment
fn fs_graded_oblique_palette(p: LitVertex) -> GradedObliqueCardOut {
    let raw = sample_palette_raw(p);
    let ev = evaluate_oblique_sprite(p, raw);
    return GradedObliqueCardOut(ev.color, vec4<f32>(ev.share, 0.0, 0.0, ev.color.a), ev.depth);
}

@fragment
fn fs_mask_write_palette(p: LitVertex) -> @location(0) vec4<f32> {
    let a = sample_palette_raw(p).a;
    if (a <= p.color.a) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}

@fragment
fn fs_mask_write_palette_graded(p: LitVertex) -> GradedSprite {
    let a = sample_palette_raw(p).a;
    if (a <= p.color.a) {
        discard;
    }
    return GradedSprite(vec4<f32>(0.0), vec4<f32>(0.0));
}
"#;

/// Forward 2.5D `Absolute`-mode lit oblique mesh WGSL shader (`vs_oblique_mesh`, `fs_lit_mesh`,
/// `fs_graded_mesh`; `ADR-0007` + `ADR-0008` & `crates/engine_render/src/oblique/lit_mesh.wgsl` parity,
/// `ShaderTier::WebGl2Compat` GLSL ES 3.00 clean).
pub const LIT_OBLIQUE_MESH_2D_WGSL: &str = r#"
struct ObliqueMeshCamera2d {
    view_proj_oblique: mat4x4<f32>,
};

struct RigUniform2d {
    sky: vec4<f32>,
    bounce: vec4<f32>,
    ref_sky: vec4<f32>,
    ref_bounce: vec4<f32>,
    ref_sun: vec4<f32>,
    ref_ci: vec4<f32>,
    params: vec4<f32>,
    ao: vec4<f32>,
    lights: vec4<f32>,
    grid: vec4<f32>,
    map0: vec4<f32>,
    map1: vec4<f32>,
    oblique: vec4<f32>,
    srgb: array<vec4<f32>, 256>,
};

@group(0) @binding(0) var<uniform> oblique_cam: ObliqueMeshCamera2d;
@group(1) @binding(0) var sprite_texture: texture_2d<f32>;
@group(1) @binding(1) var sprite_sampler: sampler;
@group(2) @binding(0) var<uniform> rig: RigUniform2d;
@group(2) @binding(1) var material_table: texture_2d<f32>;
@group(2) @binding(2) var occlusion0: texture_2d<f32>;
@group(2) @binding(3) var occlusion1: texture_2d<f32>;
@group(2) @binding(4) var contacts: texture_2d<f32>;

struct ObliqueMeshVsIn {
    @location(0) xyh: vec3<f32>,
    @location(1) uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) cutoff: f32,
    @location(4) normal: vec3<f32>,
    @location(5) mesh_index: u32,
};

struct ObliqueMeshVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
    @location(2) @interpolate(flat) cutoff: f32,
    @location(3) xyh: vec3<f32>,
    @location(4) @interpolate(flat) normal: vec3<f32>,
    @location(5) @interpolate(flat) mesh_index: u32,
};

@vertex
fn vs_oblique_mesh(in: ObliqueMeshVsIn) -> ObliqueMeshVsOut {
    var out: ObliqueMeshVsOut;
    out.clip_pos = oblique_cam.view_proj_oblique * vec4<f32>(in.xyh, 1.0);
    out.uv = in.uv;
    out.tint = in.tint;
    out.cutoff = in.cutoff;
    out.xyh = in.xyh;
    out.normal = in.normal;
    out.mesh_index = in.mesh_index;
    return out;
}

fn word(i: u32) -> vec4<f32> {
    let dims = vec2<u32>(textureDimensions(material_table));
    let w = max(dims.x, 1u);
    let coord = vec2<i32>(i32(i % w), i32(i / w));
    return textureLoad(material_table, coord, 0);
}

fn band_light(value: f32, bands: f32) -> f32 {
    let count = max(bands, 1.0);
    return ceil(clamp(value, 0.0, 1.0) * count) / count;
}

fn wrapped_band(n: vec3<f32>, l: vec3<f32>, wrap_w: f32) -> f32 {
    let ndl = (n.x * l.x + n.y * l.y) + n.z * l.z;
    return band_light((ndl + wrap_w) / (1.0 + wrap_w), rig.params.z);
}

fn hemisphere(bounce: vec3<f32>, sky: vec3<f32>, height_normal: f32) -> vec3<f32> {
    let weight = 0.5 + 0.5 * height_normal;
    return bounce * (1.0 - weight) + sky * weight;
}

fn encode_byte(value: f32) -> f32 {
    var result: u32 = 0u;
    for (var step: u32 = 128u; step != 0u; step = step >> 1u) {
        let trial = result + step;
        if (!(value < rig.srgb[trial - 1u].y)) {
            result = trial;
        }
    }
    return f32(result) / 255.0;
}

fn luma709(value: vec3<f32>) -> f32 {
    return (value.r * 0.2126 + value.g * 0.7152) + value.b * 0.0722;
}

fn mesh_visibility(info: vec4<f32>, map: texture_2d<f32>, p: vec3<f32>) -> f32 {
    let coord = vec2<i32>(floor(p.xy + p.z * info.zw) - info.xy);
    let dims = vec2<i32>(textureDimensions(map));
    if (coord.x < 0 || coord.y < 0 || coord.x >= dims.x || coord.y >= dims.y) {
        return 1.0;
    }
    let texel = textureLoad(map, coord, 0);
    let z_lo = floor(texel.r * 255.0 + 0.5);
    let z_hi = floor(texel.g * 255.0 + 0.5);
    let h = (z_lo + 256.0 * z_hi) / 16.0;
    return select(1.0, 0.0, h > p.z + rig.lights.z);
}

struct ShadeMeshOut {
    color: vec4<f32>,
    share: f32,
};

fn shade_oblique_mesh(v: ObliqueMeshVsOut) -> ShadeMeshOut {
    let rgba = textureSample(sprite_texture, sprite_sampler, v.uv) * v.tint;
    if (rgba.a <= v.cutoff) {
        discard;
    }
    if (rig.oblique.z <= 0.5) {
        return ShadeMeshOut(vec4<f32>(rgba.rgb, 1.0), 0.0);
    }
    let p = v.xyh;
    var vis = vec2<f32>(1.0, 1.0);
    if (rig.lights.w >= 1.0) {
        vis.x = mesh_visibility(rig.map0, occlusion0, p);
    }
    if (rig.lights.w >= 2.0) {
        vis.y = mesh_visibility(rig.map1, occlusion1, p);
    }
    let ao_coord = vec2<i32>(floor(p.xy * rig.grid.z * rig.grid.w) - rig.grid.xy);
    let contact_dims = vec2<i32>(textureDimensions(contacts));
    let contact = ao_coord.x >= 0 && ao_coord.y >= 0 && ao_coord.x < contact_dims.x && ao_coord.y < contact_dims.y
                  && textureLoad(contacts, ao_coord, 0).r > 0.5;
    let mat = word(u32(max(rig.oblique.w, 0.0)) + v.mesh_index);
    let lamp_list = u32(max(mat.x, 0.0));
    let lamp_count = u32(max(mat.y, 0.0));
    let wrap_w = mat.z;
    let normal = normalize(v.normal);

    var direct = vec3<f32>(0.0);
    let dir_count = u32(max(rig.lights.x, 0.0));
    for (var i: u32 = 0u; i < dir_count; i = i + 1u) {
        let light = word(2u * i);
        let ci = word(2u * i + 1u).xyz;
        var dir_vis: f32 = 1.0;
        if (light.w == 0.0) {
            dir_vis = vis.x;
        }
        if (light.w == 1.0) {
            dir_vis = vis.y;
        }
        direct = direct + ci * (dir_vis * wrapped_band(normal, light.xyz, wrap_w));
    }

    var ao: f32 = 0.0;
    if (contact) {
        ao = rig.ao.y * band_light(1.0 - p.z / max(rig.ao.x, 0.0001), rig.ao.z);
    }
    let env = direct + hemisphere(rig.bounce.xyz, rig.sky.xyz, normal.z) * (1.0 - ao);

    var local = vec3<f32>(0.0);
    if (rig.lights.y > 0.0) {
        for (var i: u32 = 0u; i < lamp_count; i = i + 1u) {
            let address = u32(word(lamp_list + i).x);
            let sphere = word(address);
            let delta = sphere.xyz - p;
            let dist = sqrt((delta.x * delta.x + delta.y * delta.y) + delta.z * delta.z);
            let axis = word(address + 2u);
            let lb = band_light(1.0 - dist / max(sphere.w, 0.0001), axis.w);
            if (lb <= 0.0) {
                continue;
            }
            let l = delta / max(dist, 0.000001);
            let spot = word(address + 3u);
            var cone: f32 = 1.0;
            if (spot.z != 0.0) {
                let cosine = dot(-l, axis.xyz);
                if (cosine <= spot.y) {
                    cone = 0.0;
                } else if (cosine < spot.x) {
                    let t = (cosine - spot.y) / max(spot.x - spot.y, 0.000001);
                    cone = t * t * (3.0 - 2.0 * t);
                }
            }
            if (cone > 0.0) {
                let lcol = word(address + 1u);
                local = local + ((rig.lights.y * lcol.xyz) * lcol.w) * ((lb * cone) * wrapped_band(normal, l, wrap_w));
            }
        }
    }

    // Absolute 3D mode (`relative == false`): divides by `E_ref(UP)` so face normals retain full 3D contrast!
    let up_n = vec3<f32>(0.0, 0.0, 1.0);
    let reference = hemisphere(rig.ref_bounce.xyz, rig.ref_sky.xyz, up_n.z)
                  + rig.ref_ci.xyz * wrapped_band(up_n, rig.ref_sun.xyz, wrap_w);
    let denom = max(reference * rig.params.x, vec3<f32>(1.0e-6));
    let ratio = min((env + local) / denom, vec3<f32>(rig.params.y));
    let bytes = vec3<u32>(floor(clamp(rgba.rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * 255.0 + 0.5));
    let art = vec3<f32>(rig.srgb[bytes.x].x, rig.srgb[bytes.y].x, rig.srgb[bytes.z].x);
    let linear = art * ratio;
    let env_ratio = min(env / denom, vec3<f32>(rig.params.y));
    let share = 1.0 - luma709(env_ratio) / max(luma709(ratio), 1.0e-6);
    let q_share = floor(clamp(share, 0.0, 1.0) * 255.0 + 0.5) / 255.0;
    let encoded = vec3<f32>(encode_byte(linear.r), encode_byte(linear.g), encode_byte(linear.b));
    return ShadeMeshOut(vec4<f32>(encoded, 1.0), q_share);
}

@fragment
fn fs_lit_mesh(v: ObliqueMeshVsOut) -> @location(0) vec4<f32> {
    return shade_oblique_mesh(v).color;
}

struct GradedMeshOut {
    @location(0) color: vec4<f32>,
    @location(1) share: vec4<f32>,
};

@fragment
fn fs_graded_mesh(v: ObliqueMeshVsOut) -> GradedMeshOut {
    let out = shade_oblique_mesh(v);
    return GradedMeshOut(out.color, vec4<f32>(out.share, 0.0, 0.0, 1.0));
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct ObliqueMeshCameraUniform2d {
    view_proj_oblique: [[f32; 4]; 4],
}

#[derive(Debug, Clone, Copy)]
struct UploadedLamp2d {
    rel_center: [f32; 3],
    radius: f32,
    word_index: u32,
    stable_id: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LitBatchRun2d {
    source: ProxySpriteSource2d,
    receiver_mask: Option<TextureHandle>,
    stencil_mask: SpriteMaskInteraction,
    above_ground: bool,
    range: Range<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct LitMaskBatchRun2d {
    source: ProxySpriteSource2d,
    channel: u8,
    range: Range<u32>,
}

fn mask_source_sort_key_2d(src: ProxySpriteSource2d) -> (u8, (u32, u32), (u32, u32), u32) {
    match src {
        ProxySpriteSource2d::Rgba { texture } => (0, texture.raw_parts(), (0, 0), 0),
        ProxySpriteSource2d::IndexedPalette {
            index_texture,
            palette_texture,
            palette_row,
        } => (
            1,
            index_texture.raw_parts(),
            palette_texture.raw_parts(),
            palette_row,
        ),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PipelineKey2d {
    is_palette: bool,
    graded: bool,
    oblique: bool,
    depth_write: bool,
    depth_format: Option<TextureFormat>,
    stencil_mode: u8, // 0 = None, 1 = VisibleInside(ch), 2 = VisibleOutside(ch), 3 = MaskWrite(ch)
    stencil_channel: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MeshPipelineKey2d {
    graded: bool,
    depth_format: TextureFormat,
    cull_mode: CullMode,
}

fn stencil_state_for_mask_2d(mask: SpriteMaskInteraction) -> (u8, u8, StencilState) {
    match mask.mode {
        MaskInteraction::None => (0, 0, StencilState::default()),
        MaskInteraction::VisibleInsideMask => {
            let ch = mask.clamped_channel();
            let bit = 1_u32 << u32::from(ch);
            (1, ch, StencilState::test_equal(bit))
        }
        MaskInteraction::VisibleOutsideMask => {
            let ch = mask.clamped_channel();
            let bit = 1_u32 << u32::from(ch);
            // Pass where `(stored & bit) == (0 & bit)` (reference 0):
            (2, ch, StencilState::test_equal(bit))
        }
    }
}

/// The [`Lit2dPass`] resources every encode rewrites (view and rig uniforms, material table,
/// instance and oblique-mesh vertex buffers, mesh camera uniform).
#[derive(Debug)]
struct LitEncodeResources2d {
    view_ubo: BufferHandle,
    view_bg: BindGroupHandle,
    rig_ubo: BufferHandle,
    table_tex: TextureHandle,
    quad_vbo: BufferHandle,
    mat_vbo: BufferHandle,
    mesh_cam_ubo: BufferHandle,
    mesh_cam_bg: BindGroupHandle,
    mesh_vbo: BufferHandle,
}

impl LitEncodeResources2d {
    /// Creates one set at the given material-table size and vertex-buffer capacities.
    fn create(
        gpu: &mut GpuDevice,
        view_bgl: BindGroupLayoutHandle,
        mesh_cam_bgl: BindGroupLayoutHandle,
        table_size: [u32; 2],
        vbo_cap: usize,
        mesh_vbo_cap: usize,
    ) -> Result<Self, GpuError> {
        let uniform = |gpu: &mut GpuDevice, label: &str, size: usize| {
            gpu.create_buffer(&BufferDesc {
                label: label.to_owned(),
                size_bytes: size as u64,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })
        };
        let vertex = |gpu: &mut GpuDevice, label: &str, count: usize, stride: usize| {
            let size_bytes = count
                .checked_mul(stride)
                .and_then(|b| u64::try_from(b).ok())
                .ok_or_else(|| GpuError::SizeOutOfBounds {
                    label: label.to_owned(),
                    // `count × stride` bytes, saturated: it overflowed the address space.
                    requested: u64::try_from(count)
                        .unwrap_or(u64::MAX)
                        .saturating_mul(u64::try_from(stride).unwrap_or(u64::MAX)),
                    limit: u64::try_from(usize::MAX).unwrap_or(u64::MAX),
                })?;
            gpu.create_buffer(&BufferDesc {
                label: label.to_owned(),
                size_bytes,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })
        };
        let uniform_bg = |gpu: &mut GpuDevice, label: &str, layout, buffer| {
            gpu.create_bind_group(&BindGroupDesc {
                label: label.to_owned(),
                layout,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer,
                        offset: 0,
                        size: None,
                    },
                }],
            })
        };
        let view_ubo = uniform(
            gpu,
            "lit_2d_view_ubo",
            std::mem::size_of::<LitViewUniform2d>(),
        )?;
        let view_bg = uniform_bg(gpu, "lit_2d_view_bg", view_bgl, view_ubo)?;
        let rig_ubo = uniform(gpu, "lit_2d_rig_ubo", std::mem::size_of::<RigUniform2d>())?;
        let table_tex = gpu.create_texture(&TextureDesc {
            label: "lit_2d_material_table_rgba32f".to_owned(),
            width: table_size[0],
            height: table_size[1],
            format: TextureFormat::Rgba32Float,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        let quad_vbo = vertex(
            gpu,
            "lit_2d_quad_vbo",
            vbo_cap,
            std::mem::size_of::<LitQuadInstance2d>(),
        )?;
        let mat_vbo = vertex(
            gpu,
            "lit_2d_material_vbo",
            vbo_cap,
            std::mem::size_of::<LitMaterialInstance2d>(),
        )?;
        let mesh_cam_ubo = uniform(
            gpu,
            "lit_2d_oblique_mesh_cam_ubo",
            std::mem::size_of::<ObliqueMeshCameraUniform2d>(),
        )?;
        let mesh_cam_bg = uniform_bg(
            gpu,
            "lit_2d_oblique_mesh_cam_bg",
            mesh_cam_bgl,
            mesh_cam_ubo,
        )?;
        let mesh_vbo = vertex(
            gpu,
            "lit_2d_oblique_mesh_vbo",
            mesh_vbo_cap,
            std::mem::size_of::<GpuObliqueVertex2d>(),
        )?;
        Ok(Self {
            view_ubo,
            view_bg,
            rig_ubo,
            table_tex,
            quad_vbo,
            mat_vbo,
            mesh_cam_ubo,
            mesh_cam_bg,
            mesh_vbo,
        })
    }

    fn destroy(self, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_bind_group(self.view_bg);
        let _ = gpu.destroy_bind_group(self.mesh_cam_bg);
        for buffer in [
            self.view_ubo,
            self.rig_ubo,
            self.quad_vbo,
            self.mat_vbo,
            self.mesh_cam_ubo,
            self.mesh_vbo,
        ] {
            let _ = gpu.destroy_buffer(buffer);
        }
        let _ = gpu.destroy_texture(self.table_tex);
    }
}

/// Per-encode resources an open encoder may still use, kept until every such encoder finishes.
#[derive(Debug)]
struct RetiredLitResources2d {
    users: Vec<EncoderLifecycleToken>,
    resources: LitEncodeResources2d,
    auto_depth: Option<TextureHandle>,
}

impl RetiredLitResources2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        self.resources.destroy(gpu);
        if let Some(depth) = self.auto_depth {
            let _ = gpu.destroy_texture(depth);
        }
    }
}

/// Standalone GPU forward 2.5D `Lit2dPass` (`ADR-0007` §§2–7 & `engine_render::lighting::lit_pass::LitPass` parity).
#[derive(Debug)]
pub struct Lit2dPass {
    view_ubo: BufferHandle,
    view_bgl: BindGroupLayoutHandle,
    view_bg: BindGroupHandle,
    rgba_bgl: BindGroupLayoutHandle,
    palette_bgl: BindGroupLayoutHandle,
    globals_bgl: BindGroupLayoutHandle,
    mask_bgl: BindGroupLayoutHandle,
    nearest_sampler: SamplerHandle,
    rgba_shader: ShaderHandle,
    palette_shader: ShaderHandle,
    rig_ubo: BufferHandle,
    rig_data: RigUniform2d,
    table_tex: TextureHandle,
    table_size: [u32; 2],
    zero_r8_tex: TextureHandle,
    zero_rgba_tex: TextureHandle,
    white_rgba_tex: TextureHandle,
    white_rgba_bg: BindGroupHandle,
    default_mask_bg: BindGroupHandle,
    quad_vbo: BufferHandle,
    mat_vbo: BufferHandle,
    vbo_cap: usize,
    mesh_cam_ubo: BufferHandle,
    mesh_cam_bgl: BindGroupLayoutHandle,
    mesh_cam_bg: BindGroupHandle,
    mesh_shader: ShaderHandle,
    mesh_vbo: BufferHandle,
    mesh_vbo_cap: usize,
    mesh_verts: Vec<GpuObliqueVertex2d>,
    mesh_batches: Vec<ExpandedObliqueMeshBatch2d>,
    mesh_infos: Vec<ExpandedObliqueMeshInfo2d>,
    mesh_pipelines: HashMap<MeshPipelineKey2d, RenderPipelineHandle>,
    auto_depth: Option<(TextureHandle, [u32; 2])>,
    pipelines: HashMap<PipelineKey2d, RenderPipelineHandle>,
    words: Vec<[f32; 4]>,
    lamps: Vec<UploadedLamp2d>,
    candidates: Vec<(f32, u64, u32)>,
    quads: Vec<LitQuadInstance2d>,
    materials: Vec<LitMaterialInstance2d>,
    batches: Vec<LitBatchRun2d>,
    mask_batches: Vec<LitMaskBatchRun2d>,
    /// Encoders still open that recorded with the current per-encode resources.
    encode_users: Vec<EncoderLifecycleToken>,
    /// Superseded per-encode resources waiting for their encoders to finish.
    retired: Vec<RetiredLitResources2d>,
}

impl Lit2dPass {
    /// Creates a [`Lit2dPass`] with pre-compiled single-target and dual-target (`lamp_share`)
    /// RGBA + indexed-palette shaders and `1×1` fallback textures, rolling back all GPU resources
    /// via [`GpuDevice::run_transactional`] on failure.
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        gpu.run_transactional(Self::new_inner)
    }

    fn new_inner(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let view_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "lit_2d_view_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let rgba_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "lit_2d_rgba_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
            ],
        })?;
        let palette_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "lit_2d_palette_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2d,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Sampler,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        })?;
        let globals_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "lit_2d_globals_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        })?;
        let mask_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "lit_2d_receiver_mask_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Texture2dUnfilterable,
                array_count: None,
            }],
        })?;

        let nearest_sampler = gpu.create_sampler(&SamplerDesc {
            label: "lit_2d_nearest_sampler".to_owned(),
            min_filter: FilterMode::Nearest,
            mag_filter: FilterMode::Nearest,
            mipmap_filter: FilterMode::Nearest,
            address_u: AddressMode::ClampToEdge,
            address_v: AddressMode::ClampToEdge,
            address_w: AddressMode::ClampToEdge,
            compare: None,
        })?;

        let rgba_shader = gpu.create_shader(&ShaderDesc {
            label: "lit_world_rgba_2d".to_owned(),
            wgsl: LIT_WORLD_RGBA_2D_WGSL.to_owned(),
        })?;
        let palette_shader = gpu.create_shader(&ShaderDesc {
            label: "lit_world_palette_2d".to_owned(),
            wgsl: LIT_WORLD_PALETTE_2D_WGSL.to_owned(),
        })?;

        let table_w = 256.min(gpu.capabilities().max_texture_dimension_2d.max(1));
        let zero_r8_tex = gpu.create_texture(&TextureDesc {
            label: "lit_2d_zero_r8".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(zero_r8_tex, &[0])?;
        let zero_rgba_tex = gpu.create_texture(&TextureDesc {
            label: "lit_2d_zero_rgba8".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(zero_rgba_tex, &[0, 0, 0, 0])?;
        let white_rgba_tex = gpu.create_texture(&TextureDesc {
            label: "lit_2d_white_rgba8".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        gpu.write_texture_2d(white_rgba_tex, &[255, 255, 255, 255])?;
        let white_rgba_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "lit_2d_white_rgba_bg".to_owned(),
            layout: rgba_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(white_rgba_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(nearest_sampler),
                },
            ],
        })?;

        let default_mask_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "lit_2d_empty_mask_bg".to_owned(),
            layout: mask_bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Texture(zero_r8_tex),
            }],
        })?;

        let init_cap = 32_usize;
        let mesh_cam_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "lit_2d_oblique_mesh_cam_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let mesh_shader = gpu.create_shader(&ShaderDesc {
            label: "lit_oblique_mesh_2d".to_owned(),
            wgsl: LIT_OBLIQUE_MESH_2D_WGSL.to_owned(),
        })?;
        let init_mesh_cap = 32_usize;
        let LitEncodeResources2d {
            view_ubo,
            view_bg,
            rig_ubo,
            table_tex,
            quad_vbo,
            mat_vbo,
            mesh_cam_ubo,
            mesh_cam_bg,
            mesh_vbo,
        } = LitEncodeResources2d::create(
            gpu,
            view_bgl,
            mesh_cam_bgl,
            [table_w, 1],
            init_cap,
            init_mesh_cap,
        )?;

        let mut pass = Self {
            view_ubo,
            view_bgl,
            view_bg,
            rgba_bgl,
            palette_bgl,
            globals_bgl,
            mask_bgl,
            nearest_sampler,
            rgba_shader,
            palette_shader,
            rig_ubo,
            rig_data: RigUniform2d::with_srgb_tables(),
            table_tex,
            table_size: [table_w, 1],
            zero_r8_tex,
            zero_rgba_tex,
            white_rgba_tex,
            white_rgba_bg,
            default_mask_bg,
            quad_vbo,
            mat_vbo,
            vbo_cap: init_cap,
            mesh_cam_ubo,
            mesh_cam_bgl,
            mesh_cam_bg,
            mesh_shader,
            mesh_vbo,
            mesh_vbo_cap: init_mesh_cap,
            mesh_verts: Vec::with_capacity(init_mesh_cap),
            mesh_batches: Vec::new(),
            mesh_infos: Vec::new(),
            mesh_pipelines: HashMap::new(),
            auto_depth: None,
            pipelines: HashMap::new(),
            words: Vec::new(),
            lamps: Vec::new(),
            candidates: Vec::new(),
            quads: Vec::with_capacity(init_cap),
            materials: Vec::with_capacity(init_cap),
            batches: Vec::new(),
            mask_batches: Vec::new(),
            encode_users: Vec::new(),
            retired: Vec::new(),
        };

        // Pre-warm baseline unmasked single-target RGBA & palette pipelines:
        let _ = pass.ensure_pipeline(
            gpu,
            PipelineKey2d {
                is_palette: false,
                graded: false,
                oblique: false,
                depth_write: false,
                depth_format: None,
                stencil_mode: 0,
                stencil_channel: 0,
            },
        )?;
        let _ = pass.ensure_pipeline(
            gpu,
            PipelineKey2d {
                is_palette: true,
                graded: false,
                oblique: false,
                depth_write: false,
                depth_format: None,
                stencil_mode: 0,
                stencil_channel: 0,
            },
        )?;

        Ok(pass)
    }

    fn ensure_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        key: PipelineKey2d,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(&h) = self.pipelines.get(&key) {
            return Ok(h);
        }
        let is_mask_write = key.stencil_mode == 3;
        let (shader, tex_bgl, fs_entry) = if is_mask_write {
            match (key.is_palette, key.graded) {
                (false, false) => (self.rgba_shader, self.rgba_bgl, "fs_mask_write_rgba"),
                (false, true) => (self.rgba_shader, self.rgba_bgl, "fs_mask_write_rgba_graded"),
                (true, false) => (
                    self.palette_shader,
                    self.palette_bgl,
                    "fs_mask_write_palette",
                ),
                (true, true) => (
                    self.palette_shader,
                    self.palette_bgl,
                    "fs_mask_write_palette_graded",
                ),
            }
        } else {
            match (key.is_palette, key.graded, key.oblique) {
                (false, false, false) => (self.rgba_shader, self.rgba_bgl, "fs_lit"),
                (true, false, false) => (self.palette_shader, self.palette_bgl, "fs_lit_palette"),
                (false, true, false) => (self.rgba_shader, self.rgba_bgl, "fs_graded_sprite"),
                (true, true, false) => (self.palette_shader, self.palette_bgl, "fs_graded_palette"),
                (false, false, true) => (self.rgba_shader, self.rgba_bgl, "fs_oblique_card"),
                (true, false, true) => {
                    (self.palette_shader, self.palette_bgl, "fs_oblique_palette")
                }
                (false, true, true) => (self.rgba_shader, self.rgba_bgl, "fs_graded_oblique_card"),
                (true, true, true) => (
                    self.palette_shader,
                    self.palette_bgl,
                    "fs_graded_oblique_palette",
                ),
            }
        };
        let mut color_targets = vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: if is_mask_write {
                BlendMode::Opaque
            } else {
                BlendMode::AlphaBlend
            },
        }];
        if key.graded {
            color_targets.push(ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: if is_mask_write {
                    BlendMode::Opaque
                } else {
                    BlendMode::AlphaBlend
                },
            });
        }
        let depth = key.depth_format.map(|format| DepthState {
            format,
            depth_write: key.depth_write && key.oblique && !is_mask_write,
            depth_compare: if key.oblique && !is_mask_write {
                CompareOp::LessEqual
            } else {
                CompareOp::Always
            },
            bias: Default::default(),
        });
        let ch_bit = 1_u32 << u32::from(key.stencil_channel.min(7));
        let (stencil, color_write_mask) = match key.stencil_mode {
            1 | 2 => (StencilState::test_equal(ch_bit), ColorWriteMask::ALL),
            3 => (StencilState::write_reference(ch_bit), ColorWriteMask::NONE),
            _ => (StencilState::default(), ColorWriteMask::ALL),
        };
        let desc = RenderPipelineDesc {
            label: format!(
                "lit_2d_pipe_pal{}_gr{}_ob{}_dw{}_st{}_{}",
                u8::from(key.is_palette),
                u8::from(key.graded),
                u8::from(key.oblique),
                u8::from(key.depth_write),
                key.stencil_mode,
                key.stencil_channel
            ),
            shader,
            vertex_entry: "vs_lit".to_owned(),
            fragment_entry: Some(fs_entry.to_owned()),
            bind_group_layouts: vec![self.view_bgl, tex_bgl, self.globals_bgl, self.mask_bgl],
            vertex_buffers: vec![
                LitQuadInstance2d::vertex_layout(),
                LitMaterialInstance2d::vertex_layout(),
            ],
            color_targets,
            depth,
            topology: PrimitiveTopology::TriangleStrip,
            cull_mode: CullMode::None,
            sample_count: 1,
        };
        let handle = if stencil.is_enabled() || color_write_mask != ColorWriteMask::ALL {
            gpu.create_render_pipeline_ext(
                &desc,
                &RenderPipelineExt {
                    stencil,
                    color_write_mask,
                    ..RenderPipelineExt::default()
                },
            )?
        } else {
            gpu.create_render_pipeline(&desc)?
        };
        self.pipelines.insert(key, handle);
        Ok(handle)
    }

    fn ensure_mesh_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        key: MeshPipelineKey2d,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(&h) = self.mesh_pipelines.get(&key) {
            return Ok(h);
        }
        let mut color_targets = vec![ColorTargetState {
            format: TextureFormat::Rgba8Unorm,
            blend: BlendMode::Opaque,
        }];
        if key.graded {
            color_targets.push(ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: BlendMode::Opaque,
            });
        }
        let fs_entry = if key.graded {
            "fs_graded_mesh"
        } else {
            "fs_lit_mesh"
        };
        let handle = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: format!("lit_2d_oblique_mesh_pipe_gr{}", u8::from(key.graded)),
            shader: self.mesh_shader,
            vertex_entry: "vs_oblique_mesh".to_owned(),
            fragment_entry: Some(fs_entry.to_owned()),
            bind_group_layouts: vec![self.mesh_cam_bgl, self.rgba_bgl, self.globals_bgl],
            vertex_buffers: vec![GpuObliqueVertex2d::vertex_layout()],
            color_targets,
            depth: Some(DepthState {
                format: key.depth_format,
                depth_write: true,
                depth_compare: CompareOp::LessEqual,
                bias: Default::default(),
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: key.cull_mode,
            sample_count: 1,
        })?;
        self.mesh_pipelines.insert(key, handle);
        Ok(handle)
    }

    #[allow(clippy::too_many_arguments)]
    fn add_lamp(
        &mut self,
        stable_id: u64,
        center_world: [f64; 3],
        world_origin_f64: [f64; 2],
        scene_zoom_f64: f64,
        radius: f32,
        color_linear: [f32; 3],
        intensity: f32,
        axis: [f32; 3],
        bands: u32,
        spot: [f32; 4],
    ) {
        if !center_world.iter().all(|v| v.is_finite())
            || !radius.is_finite()
            || radius <= 0.0
            || !intensity.is_finite()
            || intensity <= 0.0
            || !color_linear.iter().all(|v| v.is_finite())
        {
            return;
        }
        let snapped_x = (center_world[0] * scene_zoom_f64 + 0.5).floor() / scene_zoom_f64;
        let snapped_y = (center_world[1] * scene_zoom_f64 + 0.5).floor() / scene_zoom_f64;
        let snapped_z = (center_world[2] + 0.5).floor();
        #[allow(clippy::cast_possible_truncation)]
        let rel_center = [
            (snapped_x - world_origin_f64[0]) as f32,
            (snapped_y - world_origin_f64[1]) as f32,
            snapped_z as f32,
        ];
        if !rel_center.iter().all(|v| v.is_finite()) {
            return;
        }
        let Ok(word_index) = u32::try_from(self.words.len()) else {
            return;
        };
        #[allow(clippy::cast_precision_loss)]
        let bands_f = bands.max(1) as f32;
        self.words.extend([
            [rel_center[0], rel_center[1], rel_center[2], radius],
            [
                color_linear[0].max(0.0),
                color_linear[1].max(0.0),
                color_linear[2].max(0.0),
                intensity,
            ],
            [axis[0], axis[1], axis[2], bands_f],
            spot,
        ]);
        self.lamps.push(UploadedLamp2d {
            rel_center,
            radius,
            word_index,
            stable_id,
        });
    }

    fn append_culled_lamps(&mut self, aabb_min: [f32; 3], aabb_max: [f32; 3], limit: u32) -> usize {
        self.candidates.clear();
        for lamp in &self.lamps {
            let cx = lamp.rel_center[0].clamp(aabb_min[0], aabb_max[0]);
            let cy = lamp.rel_center[1].clamp(aabb_min[1], aabb_max[1]);
            let cz = lamp.rel_center[2].clamp(aabb_min[2], aabb_max[2]);
            let dx = f64::from(lamp.rel_center[0]) - f64::from(cx);
            let dy = f64::from(lamp.rel_center[1]) - f64::from(cy);
            let dz = f64::from(lamp.rel_center[2]) - f64::from(cz);
            let dist_sq_f64 = dx * dx + dy * dy + dz * dz;
            let r_f64 = f64::from(lamp.radius);
            if dist_sq_f64 < r_f64 * r_f64 {
                #[allow(clippy::cast_possible_truncation)]
                let d_f32 = dist_sq_f64.min(f64::from(f32::MAX)) as f32;
                self.candidates
                    .push((d_f32, lamp.stable_id, lamp.word_index));
            }
        }
        self.candidates
            .sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        self.candidates
            .truncate(usize::try_from(limit).unwrap_or(32));
        self.candidates.sort_unstable_by_key(|c| c.1);
        for &(_, _, word_idx) in &self.candidates {
            #[allow(clippy::cast_precision_loss)]
            self.words.push([word_idx as f32, 0.0, 0.0, 0.0]);
        }
        self.candidates.len()
    }

    /// Prepares [`RigUniform2d`], packs the `Rgba32Float` `material_table` and dual instance
    /// buffers, and encodes the forward 2.5D lit sprite/ground render pass into `encoder`.
    pub fn prepare_and_encode(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        frame: &LitFrame2d<'_>,
    ) -> Result<LitPassStats2d, GpuError> {
        self.prepare_and_encode_with_shadow_resolve(gpu, encoder, frame, None)
    }

    /// Variant of [`Self::prepare_and_encode`] accepting an optional [`InPassShadowResolve2d`]
    /// executed in-pass between ground receivers (`< receivers_below`) and foreground casters /
    /// oblique meshes (`>= receivers_below`) when `LightingTier2d::{Off, ProxyMask}` is active.
    pub fn prepare_and_encode_with_shadow_resolve(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        frame: &LitFrame2d<'_>,
        shadow_resolve: Option<InPassShadowResolve2d>,
    ) -> Result<LitPassStats2d, GpuError> {
        self.prepare_and_encode_with_masks(gpu, encoder, frame, &[], shadow_resolve)
    }

    /// Full encoder entry point accepting 8-channel hardware stencil cutout writers
    /// ([`LitSpriteMaskInput2d`]) and an optional in-pass [`InPassShadowResolve2d`].
    pub fn prepare_and_encode_with_masks(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        frame: &LitFrame2d<'_>,
        sprite_masks: &[LitSpriteMaskInput2d],
        shadow_resolve: Option<InPassShadowResolve2d>,
    ) -> Result<LitPassStats2d, GpuError> {
        self.prepare_and_encode_with_masks_and_shared_3d(
            gpu,
            encoder,
            frame,
            sprite_masks,
            shadow_resolve,
            None,
        )
    }

    /// Route A1 (`ADR-0010` §4.1.1) shared-depth encoder entry point interleaving 2D stencil masks,
    /// 2D ground receivers, in-pass shadow resolve, and 2D `ObliqueMesh`es with 3D
    /// [`ObliqueSharedDepthStage2d::OpaqueAndMask`], 2D upright crossing sprite cards, and 3D
    /// [`ObliqueSharedDepthStage2d::Transparent`] across one shared `Depth24PlusStencil8` `(Y + H)` Z-buffer.
    #[allow(clippy::too_many_lines)]
    pub fn prepare_and_encode_with_masks_and_shared_3d(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &mut FrameEncoder,
        frame: &LitFrame2d<'_>,
        sprite_masks: &[LitSpriteMaskInput2d],
        shadow_resolve: Option<InPassShadowResolve2d>,
        shared_3d: Option<ObliqueSharedDepthEncodeFn2d<'_>>,
    ) -> Result<LitPassStats2d, GpuError> {
        self.claim_encode_resources(gpu, encoder)?;
        let target_w = frame.target_size[0].max(1);
        let target_h = frame.target_size[1].max(1);
        let art_zoom = frame.art_zoom.max(1);
        let density = frame.density.max(1);
        let scene_zoom_u64 = u64::from(art_zoom) * u64::from(density);
        let scene_zoom_i64 = i64::try_from(scene_zoom_u64).unwrap_or(i64::MAX).max(1);
        #[allow(clippy::cast_precision_loss)]
        let scene_zoom_f64 = scene_zoom_u64 as f64;
        #[allow(clippy::cast_precision_loss)]
        let scene_zoom_f32 = scene_zoom_u64 as f32;
        #[allow(clippy::cast_precision_loss)]
        let art_zoom_f32 = art_zoom as f32;
        #[allow(clippy::cast_precision_loss)]
        let density_f32 = density as f32;

        // Exact integer world-pixel shift `W0` (`target_origin_texels = W0 * scene_zoom + rem_texels`):
        let w0_x = frame.target_origin_texels[0].div_euclid(scene_zoom_i64);
        let w0_y = frame.target_origin_texels[1].div_euclid(scene_zoom_i64);
        let rem_x = frame.target_origin_texels[0].rem_euclid(scene_zoom_i64);
        let rem_y = frame.target_origin_texels[1].rem_euclid(scene_zoom_i64);
        #[allow(clippy::cast_precision_loss)]
        let world_origin_f64 = [w0_x as f64, w0_y as f64];
        #[allow(clippy::cast_precision_loss)]
        let rem_f32 = [rem_x as f32, rem_y as f32];

        #[allow(clippy::cast_precision_loss)]
        let view_uniform = LitViewUniform2d {
            zoom_inv_target: [
                scene_zoom_f32,
                art_zoom_f32,
                2.0 / (target_w as f32),
                2.0 / (target_h as f32),
            ],
            rem_pad: [rem_f32[0], rem_f32[1], 0.0, 0.0],
        };
        gpu.write_buffer(self.view_ubo, 0, bytemuck::bytes_of(&view_uniform))?;

        self.words.clear();
        self.lamps.clear();
        self.quads.clear();
        self.materials.clear();
        self.batches.clear();
        self.mask_batches.clear();

        let mut sorted_dirs = frame.rig.directionals.clone();
        sorted_dirs.sort_by_key(|l| l.stable_id);
        let active_occ_count = frame
            .occlusion_maps
            .map_or(0_usize, OcclusionMap2dPass::active_map_count)
            .min(2);

        for d in &sorted_dirs {
            let dir = normalize_dir_f64_or_z(d.direction);
            let slot_f = (0..active_occ_count)
                .find(|&idx| {
                    frame
                        .occlusion_maps
                        .and_then(|m| m.map_entry(idx))
                        .is_some_and(|e| e.light_id == d.stable_id)
                })
                .map_or(-1.0_f32, |idx| if idx == 0 { 0.0 } else { 1.0 });
            let inten = if d.intensity.is_finite() {
                d.intensity.max(0.0)
            } else {
                0.0
            };
            let col = d
                .color
                .map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 });
            self.words.push([dir[0], dir[1], dir[2], slot_f]);
            self.words
                .push([col[0] * inten, col[1] * inten, col[2] * inten, 0.0]);
        }

        let mut sorted_pts = frame.rig.point_lights.clone();
        sorted_pts.sort_by_key(|l| l.stable_id);
        for l in &sorted_pts {
            self.add_lamp(
                l.stable_id,
                l.center_world,
                world_origin_f64,
                scene_zoom_f64,
                l.radius,
                l.color_linear,
                l.intensity,
                [0.0, 0.0, 0.0],
                l.bands,
                [0.0; 4],
            );
        }

        let mut sorted_spots = frame.rig.spot_lights.clone();
        sorted_spots.sort_by_key(|l| l.stable_id);
        for l in &sorted_spots {
            if !l.outer_deg.is_finite() || !l.inner_deg.is_finite() || l.outer_deg <= 0.0 {
                continue;
            }
            let Some(axis) = normalize_dir_f64_checked(l.direction) else {
                continue;
            };
            let outer = l.outer_deg.min(180.0);
            let inner = l.inner_deg.clamp(0.0, outer);
            self.add_lamp(
                l.stable_id,
                l.center_world,
                world_origin_f64,
                scene_zoom_f64,
                l.radius,
                l.color_linear,
                l.intensity,
                axis,
                l.bands,
                [inner.to_radians().cos(), outer.to_radians().cos(), 1.0, 0.0],
            );
        }

        let reference = frame.rig.reference.unwrap_or_default();
        let exposure = if frame.settings.exposure.is_finite() && frame.settings.exposure > 0.0 {
            frame.settings.exposure
        } else {
            1.0
        };
        let max_gain = if frame.settings.max_gain.is_finite() {
            frame.settings.max_gain.max(0.0)
        } else {
            4.0
        };
        let rig_is_ref = frame.rig.is_reference_rig(&reference, exposure);
        let g = if frame.lamp_intensity_scale.is_finite() {
            frame.lamp_intensity_scale.max(0.0)
        } else {
            0.0
        };
        let scale_rgb = |rgb: [f32; 3], i: f32| -> [f32; 4] {
            let si = if i.is_finite() { i.max(0.0) } else { 0.0 };
            let c = rgb.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
            [c[0] * si, c[1] * si, c[2] * si, 0.0]
        };

        self.rig_data.sky = scale_rgb(frame.rig.sky.sky, frame.rig.sky.intensity);
        self.rig_data.bounce = scale_rgb(frame.rig.sky.ground_bounce, frame.rig.sky.intensity);
        self.rig_data.ref_sky = scale_rgb(reference.sky.sky, reference.sky.intensity);
        self.rig_data.ref_bounce = scale_rgb(reference.sky.ground_bounce, reference.sky.intensity);
        let ref_sun_dir = normalize_dir_f64_or_z(reference.sun_direction);
        self.rig_data.ref_sun = [ref_sun_dir[0], ref_sun_dir[1], ref_sun_dir[2], 0.0];
        self.rig_data.ref_ci = scale_rgb(reference.sun_color, reference.sun_intensity);
        #[allow(clippy::cast_precision_loss)]
        {
            self.rig_data.params = [
                exposure,
                max_gain,
                frame.settings.sun_bands.max(1) as f32,
                f32::from(u8::from(rig_is_ref)),
            ];
            self.rig_data.ao = [
                if frame.settings.ao.reach.is_finite() {
                    frame.settings.ao.reach.max(0.0001)
                } else {
                    7.75
                },
                if frame.settings.ao.strength.is_finite() {
                    frame.settings.ao.strength.clamp(0.0, 1.0)
                } else {
                    0.5
                },
                frame.settings.ao.bands.max(1) as f32,
                if frame.settings.emissive_tint_gain.is_finite() {
                    frame.settings.emissive_tint_gain.max(0.0)
                } else {
                    2.5
                },
            ];
            self.rig_data.lights = [
                sorted_dirs.len() as f32,
                g,
                if frame.settings.shadow_bias_px.is_finite() {
                    frame.settings.shadow_bias_px
                } else {
                    15.0 / 32.0
                },
                active_occ_count as f32,
            ];
        }
        self.rig_data.grid = [rem_f32[0], rem_f32[1], density_f32, art_zoom_f32];

        let pack_map_info = |slot: usize| -> [f32; 4] {
            if slot >= active_occ_count {
                return [0.0; 4];
            }
            frame
                .occlusion_maps
                .and_then(|m| m.map_entry(slot))
                .map_or([0.0; 4], |entry| {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                    let rel_x0 = (i64::from(entry.rect.x0) - w0_x) as f32;
                    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
                    let rel_y0 = (i64::from(entry.rect.y0) - w0_y) as f32;
                    [rel_x0, rel_y0, entry.offset[0], entry.offset[1]]
                })
        };
        self.rig_data.map0 = pack_map_info(0);
        self.rig_data.map1 = pack_map_info(1);
        self.rig_data.oblique = [0.0; 4];

        let mut invalid_proxies = 0_u32;
        let mut ordinary_ground: Option<u32> = None;
        let art_zoom_f64 = f64::from(art_zoom);
        let has_shared_3d = shared_3d.is_some();
        let oblique_active = !frame.oblique_meshes.is_empty() || has_shared_3d;

        // Pack optional 8-channel hardware stencil mask writers (`0..mask_instances`) at the front
        // of `self.quads` / `self.materials`, sorted deterministically by `(channel, source, stable_id)`.
        if !sprite_masks.is_empty() {
            let mut valid_masks: Vec<&LitSpriteMaskInput2d> = sprite_masks
                .iter()
                .filter(|m| {
                    m.channel <= MAX_MASK_CHANNEL
                        && m.source_rect[2] > 0
                        && m.source_rect[3] > 0
                        && m.texture_size[0] > 0
                        && m.texture_size[1] > 0
                        && m.translation_world.iter().all(|v| v.is_finite())
                        && m.scale_xy.iter().all(|v| v.is_finite() && *v > 0.0)
                        && m.pivot_px.iter().all(|v| v.is_finite())
                        && m.rotation_rad.is_finite()
                })
                .collect();
            valid_masks.sort_by(|a, b| {
                a.channel
                    .cmp(&b.channel)
                    .then_with(|| {
                        mask_source_sort_key_2d(a.source).cmp(&mask_source_sort_key_2d(b.source))
                    })
                    .then_with(|| a.stable_id.cmp(&b.stable_id))
            });
            for m in valid_masks {
                if self.quads.len() >= MAX_LIT_INSTANCES_2D {
                    break;
                }
                #[allow(clippy::cast_precision_loss)]
                let (tex_w_f, tex_h_f) = (m.texture_size[0] as f32, m.texture_size[1] as f32);
                #[allow(clippy::cast_precision_loss)]
                let (rx_f, ry_f, rw_f, rh_f) = (
                    m.source_rect[0] as f32,
                    m.source_rect[1] as f32,
                    m.source_rect[2] as f32,
                    m.source_rect[3] as f32,
                );
                let (u0, u1) = if m.flip_x {
                    ((rx_f + rw_f) / tex_w_f, rx_f / tex_w_f)
                } else {
                    (rx_f / tex_w_f, (rx_f + rw_f) / tex_w_f)
                };
                let (v0, v1) = if m.flip_y {
                    ((ry_f + rh_f) / tex_h_f, ry_f / tex_h_f)
                } else {
                    (ry_f / tex_h_f, (ry_f + rh_f) / tex_h_f)
                };
                let sx_w = f64::from(rw_f) * f64::from(m.scale_xy[0]);
                let sy_h = f64::from(rh_f) * f64::from(m.scale_xy[1]);
                let (sin_r, cos_r) = f64::from(m.rotation_rad).sin_cos();
                #[allow(clippy::cast_possible_truncation)]
                let axis_x = [(sx_w * cos_r) as f32, (sx_w * sin_r) as f32];
                #[allow(clippy::cast_possible_truncation)]
                let axis_y = [(-sy_h * sin_r) as f32, (sy_h * cos_r) as f32];
                if !axis_x.iter().all(|v| v.is_finite()) || !axis_y.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let eff_pivot_x = if m.flip_x {
                    rw_f - m.pivot_px[0]
                } else {
                    m.pivot_px[0]
                };
                let eff_pivot_y = if m.flip_y {
                    rh_f - m.pivot_px[1]
                } else {
                    m.pivot_px[1]
                };
                let frac_px = f64::from(eff_pivot_x / rw_f);
                let frac_py = f64::from(eff_pivot_y / rh_f);
                let pivot_off_x = f64::from(axis_x[0]) * frac_px + f64::from(axis_y[0]) * frac_py;
                let pivot_off_y = f64::from(axis_x[1]) * frac_px + f64::from(axis_y[1]) * frac_py;
                let snapped_origin_x =
                    ((m.translation_world[0] - pivot_off_x) * art_zoom_f64 + 0.5).floor()
                        / art_zoom_f64;
                let snapped_origin_y =
                    ((m.translation_world[1] - pivot_off_y) * art_zoom_f64 + 0.5).floor()
                        / art_zoom_f64;
                #[allow(clippy::cast_possible_truncation)]
                let rel_origin = [
                    (snapped_origin_x - world_origin_f64[0]) as f32,
                    (snapped_origin_y - world_origin_f64[1]) as f32,
                ];
                if !rel_origin.iter().all(|v| v.is_finite()) {
                    continue;
                }
                let palette_row_f = match m.source {
                    ProxySpriteSource2d::Rgba { .. } => 0.0,
                    ProxySpriteSource2d::IndexedPalette { palette_row, .. } => {
                        #[allow(clippy::cast_precision_loss)]
                        {
                            palette_row as f32
                        }
                    }
                };
                let cutoff = if m.alpha_cutoff.is_finite() && m.alpha_cutoff > 0.0 {
                    m.alpha_cutoff.min(1.0)
                } else {
                    0.5
                };
                let Ok(slot_u32) = u32::try_from(self.quads.len()) else {
                    break;
                };
                self.quads.push(LitQuadInstance2d {
                    origin: rel_origin,
                    axis_x,
                    axis_y,
                    depth: [0.0, palette_row_f],
                    uv_rect: [u0, v0, u1, v1],
                    tint: [1.0, 1.0, 1.0, cutoff],
                });
                self.materials.push(LitMaterialInstance2d::zeroed());
                match self.mask_batches.last_mut() {
                    Some(mb) if mb.channel == m.channel && mb.source == m.source => {
                        mb.range.end = slot_u32 + 1;
                    }
                    _ => self.mask_batches.push(LitMaskBatchRun2d {
                        source: m.source,
                        channel: m.channel,
                        range: slot_u32..slot_u32 + 1,
                    }),
                }
            }
        }
        let mask_instances = u32::try_from(self.quads.len()).unwrap_or(0);

        for sp in frame.sprites {
            if self.quads.len() >= MAX_LIT_INSTANCES_2D {
                break;
            }
            if sp.source_rect[2] == 0
                || sp.source_rect[3] == 0
                || sp.texture_size[0] == 0
                || sp.texture_size[1] == 0
                || !sp.translation_world.iter().all(|v| v.is_finite())
                || !sp.scale_xy.iter().all(|v| v.is_finite() && *v > 0.0)
                || !sp.pivot_px.iter().all(|v| v.is_finite())
                || !sp.tint.iter().all(|v| v.is_finite())
                || sp.tint[3] <= 0.0
            {
                continue;
            }

            let validated_proxy = match &sp.proxy {
                Some(p) => match p.validate() {
                    Ok(()) => Some(p),
                    Err(_) => {
                        invalid_proxies = invalid_proxies.saturating_add(1);
                        None
                    }
                },
                None => None,
            };
            let active_proxy = validated_proxy.filter(|_| !sp.flip_y && sp.rotation_x_y == 0.0);
            let cutoff_layer =
                shadow_resolve.map_or(RenderLayer2d::ACTORS, |sr| sr.receivers_below);
            let above_ground = sp.layer >= cutoff_layer;
            let sprite_oblique = oblique_active && (!has_shared_3d || above_ground);
            let resolved_mode = if frame.lighting_enabled || sprite_oblique {
                sp.surface
                    .mode
                    .resolve(sp.layer, active_proxy.is_some(), frame.settings)
            } else {
                LitMode2d::Unlit
            };
            let mode_u32: u32 = match resolved_mode {
                LitMode2d::Unlit => 0,
                LitMode2d::Ground => 1,
                LitMode2d::Card => 2,
                LitMode2d::Proxy => 3,
                LitMode2d::Absolute => 4,
                LitMode2d::Auto => 2,
            };

            #[allow(clippy::cast_precision_loss)]
            let (tex_w_f, tex_h_f) = (sp.texture_size[0] as f32, sp.texture_size[1] as f32);
            #[allow(clippy::cast_precision_loss)]
            let (rx_f, ry_f, rw_f, rh_f) = (
                sp.source_rect[0] as f32,
                sp.source_rect[1] as f32,
                sp.source_rect[2] as f32,
                sp.source_rect[3] as f32,
            );
            let (u0, u1) = if sp.flip_x {
                ((rx_f + rw_f) / tex_w_f, rx_f / tex_w_f)
            } else {
                (rx_f / tex_w_f, (rx_f + rw_f) / tex_w_f)
            };
            let (v0, v1) = if sp.flip_y {
                ((ry_f + rh_f) / tex_h_f, ry_f / tex_h_f)
            } else {
                (ry_f / tex_h_f, (ry_f + rh_f) / tex_h_f)
            };

            let [xscale, yscale] = sp.scale_xy;
            let (axis_x, axis_y) = sp
                .axes_override
                .unwrap_or(([rw_f * xscale, 0.0], [0.0, rh_f * yscale]));
            if !axis_x.iter().all(|v| v.is_finite()) || !axis_y.iter().all(|v| v.is_finite()) {
                continue;
            }
            let eff_pivot_x = if sp.flip_x {
                rw_f - sp.pivot_px[0]
            } else {
                sp.pivot_px[0]
            };
            let eff_pivot_y = if sp.flip_y {
                rh_f - sp.pivot_px[1]
            } else {
                sp.pivot_px[1]
            };
            let frac_px = f64::from(eff_pivot_x / rw_f);
            let frac_py = f64::from(eff_pivot_y / rh_f);
            let pivot_off_x = f64::from(axis_x[0]) * frac_px + f64::from(axis_y[0]) * frac_py;
            let pivot_off_y = f64::from(axis_x[1]) * frac_px + f64::from(axis_y[1]) * frac_py;
            let snapped_origin_x = ((sp.translation_world[0] - pivot_off_x) * art_zoom_f64 + 0.5)
                .floor()
                / art_zoom_f64;
            let snapped_origin_y = ((sp.translation_world[1] - pivot_off_y) * art_zoom_f64 + 0.5)
                .floor()
                / art_zoom_f64;
            #[allow(clippy::cast_possible_truncation)]
            let rel_origin = [
                (snapped_origin_x - world_origin_f64[0]) as f32,
                (snapped_origin_y - world_origin_f64[1]) as f32,
            ];
            let rel_foot = [
                rel_origin[0]
                    + axis_x[0] * (eff_pivot_x / rw_f)
                    + axis_y[0] * (sp.pivot_px[1] / rh_f),
                rel_origin[1]
                    + axis_x[1] * (eff_pivot_x / rw_f)
                    + axis_y[1] * (sp.pivot_px[1] / rh_f),
            ];
            let texel_scale = active_proxy.map_or(1.0_f32, |p| p.texel_scale);
            let scale_xy_proxy = [
                (if sp.flip_x { -xscale } else { xscale }) / texel_scale,
                yscale / texel_scale,
            ];

            let group_key = sp
                .group_key
                .map_or(CasterGroupKey2d::Entity(sp.stable_id), |gk| {
                    CasterGroupKey2d::Group(gk.0)
                });
            let caster_group = frame
                .occlusion_maps
                .and_then(|m| m.group_id_of(group_key))
                .unwrap_or(0);

            let valid_mask_tex = active_proxy
                .and_then(|p| p.receiver_mask.as_ref())
                .and_then(|rm| {
                    sp.receiver_mask_texture.and_then(|(tex, sz)| {
                        (sz == sp.texture_size).then_some((tex, f32::from(rm.group.0)))
                    })
                });

            let is_common_ground = mode_u32 == 1
                && sp.surface == LitSurface2d::default()
                && active_proxy.is_none()
                && sp.emissive.is_none()
                && self.lamps.is_empty();

            let mat_addr: u32 = if is_common_ground && let Some(existing) = ordinary_ground {
                existing
            } else {
                let Ok(mat_u32) = u32::try_from(self.words.len()) else {
                    break;
                };
                let mat_usize = self.words.len();
                let part_count = active_proxy.map_or(0_usize, |p| p.parts.len());
                let rect_count = sp.emissive.as_ref().map_or(0_usize, |e| e.rects.len());
                let tint = sp
                    .emissive
                    .as_ref()
                    .and_then(|e| e.tint_srgb)
                    .map_or([-1.0_f32; 3], unit_tint_2d);
                let wrap_val = active_proxy.map_or(frame.settings.wrap, |p| p.wrap);
                let norm_str = active_proxy.map_or(0.0_f32, |p| p.normal_strength);
                #[allow(clippy::cast_precision_loss)]
                self.words.extend([
                    [
                        if wrap_val.is_finite() { wrap_val } else { 0.5 },
                        if norm_str.is_finite() {
                            norm_str.clamp(0.0, 1.0)
                        } else {
                            0.0
                        },
                        if sp.surface.readability_floor.is_finite() {
                            sp.surface.readability_floor.clamp(0.0, 1.0)
                        } else {
                            0.0
                        },
                        if sp.surface.base_height.is_finite() {
                            sp.surface.base_height
                        } else {
                            0.0
                        },
                    ],
                    [
                        part_count as f32,
                        valid_mask_tex.map_or(-1.0, |(_, grp_f)| grp_f),
                        rect_count as f32,
                        sp.emissive.as_ref().map_or(0.0, |e| {
                            if e.strength.is_finite() {
                                e.strength.max(0.0) * g
                            } else {
                                0.0
                            }
                        }),
                    ],
                    [tint[0], tint[1], tint[2], 0.0],
                    [0.0; 4],
                    [
                        rx_f + sp.pivot_px[0],
                        ry_f + sp.pivot_px[1],
                        sp.emissive.as_ref().map_or(1.0, |e| {
                            if e.texel_scale.is_finite() && e.texel_scale > 0.0 {
                                e.texel_scale
                            } else {
                                1.0
                            }
                        }),
                        0.0,
                    ],
                ]);

                let mut hmax = (sp.pivot_px[1] * yscale)
                    .max(sp.surface.base_height)
                    .max(0.0);
                if let Some(proxy) = active_proxy {
                    for (i, part) in proxy.parts.iter().enumerate() {
                        let mut shape_words = ProxyInstance2d::shape_words(&part.shape);
                        #[allow(clippy::cast_precision_loss)]
                        let exit_id = part
                            .exit_group
                            .map_or((256 + i) as f32, |eg| f32::from(eg.0));
                        shape_words[1][3] = exit_id;
                        self.words.extend(shape_words);
                        #[allow(clippy::cast_possible_truncation)]
                        let top = part_aabb_2d(&part.shape).1[2] as f32;
                        hmax = hmax.max(top * scale_xy_proxy[1]);
                    }
                }

                let rect_start = self.words.len();
                if let Some(em) = &sp.emissive {
                    for r in em.rects.iter() {
                        #[allow(clippy::cast_precision_loss)]
                        self.words.push([
                            r.min[0] as f32,
                            r.min[1] as f32,
                            r.max[0] as f32,
                            r.max[1] as f32,
                        ]);
                    }
                }

                let list_start = self.words.len();
                let corners = [
                    rel_origin,
                    [rel_origin[0] + axis_x[0], rel_origin[1] + axis_x[1]],
                    [rel_origin[0] + axis_y[0], rel_origin[1] + axis_y[1]],
                    [
                        rel_origin[0] + axis_x[0] + axis_y[0],
                        rel_origin[1] + axis_x[1] + axis_y[1],
                    ],
                ];
                let min_x = corners.iter().map(|c| c[0]).fold(f32::INFINITY, f32::min);
                let max_x = corners
                    .iter()
                    .map(|c| c[0])
                    .fold(f32::NEG_INFINITY, f32::max);
                let min_y = corners.iter().map(|c| c[1]).fold(f32::INFINITY, f32::min);
                let max_y = corners
                    .iter()
                    .map(|c| c[1])
                    .fold(f32::NEG_INFINITY, f32::max);
                let lamp_cnt = self.append_culled_lamps(
                    [min_x, min_y, 0.0],
                    [max_x, max_y + hmax, hmax],
                    frame.settings.max_lights_clamped(),
                );
                #[allow(clippy::cast_precision_loss)]
                {
                    self.words[mat_usize + 3] =
                        [rect_start as f32, list_start as f32, lamp_cnt as f32, 0.0];
                }
                if is_common_ground {
                    ordinary_ground = Some(mat_u32);
                }
                mat_u32
            };

            if self.words.len() > MAX_LIT_MATERIAL_WORDS_2D {
                return Err(GpuError::SizeOutOfBounds {
                    label: "lit_2d_material_words".to_owned(),
                    requested: self.words.len() as u64,
                    limit: MAX_LIT_MATERIAL_WORDS_2D as u64,
                });
            }

            let palette_row_f = match sp.source {
                ProxySpriteSource2d::Rgba { .. } => 0.0,
                ProxySpriteSource2d::IndexedPalette { palette_row, .. } => {
                    #[allow(clippy::cast_precision_loss)]
                    {
                        palette_row as f32
                    }
                }
            };
            let Ok(slot_u32) = u32::try_from(self.quads.len()) else {
                break;
            };
            self.quads.push(LitQuadInstance2d {
                origin: rel_origin,
                axis_x,
                axis_y,
                depth: [
                    if sp.depth_z.is_finite() {
                        sp.depth_z
                    } else {
                        0.0
                    },
                    palette_row_f,
                ],
                uv_rect: [u0, v0, u1, v1],
                tint: sp.tint,
            });
            self.materials.push(LitMaterialInstance2d::new(
                [
                    rel_foot[0],
                    rel_foot[1],
                    scale_xy_proxy[0],
                    scale_xy_proxy[1],
                ],
                [mat_addr, mode_u32, u32::from(caster_group), 0],
            ));

            let mask_handle = valid_mask_tex.map(|(t, _)| t);
            let split_ground = oblique_active || shadow_resolve.is_some();
            let cutoff_layer =
                shadow_resolve.map_or(RenderLayer2d::ACTORS, |sr| sr.receivers_below);
            let above_ground = sp.layer >= cutoff_layer;
            match self.batches.last_mut() {
                Some(b)
                    if b.source == sp.source
                        && b.receiver_mask == mask_handle
                        && b.stencil_mask == sp.stencil_mask
                        && (!split_ground || b.above_ground == above_ground) =>
                {
                    b.range.end = slot_u32 + 1;
                }
                _ => self.batches.push(LitBatchRun2d {
                    source: sp.source,
                    receiver_mask: mask_handle,
                    stencil_mask: sp.stencil_mask,
                    above_ground,
                    range: slot_u32..slot_u32 + 1,
                }),
            }
        }

        // Expand optional 2.5D `(X, Y, H)` oblique meshes and append per-mesh `[lamp_start, lamp_count, wrap, 0]`
        // material rows (`engine_render::lighting::lit_pass` parity):
        self.mesh_verts.clear();
        self.mesh_batches.clear();
        self.mesh_infos.clear();
        let mut drawn_oblique_meshes = 0_u32;
        if oblique_active {
            drawn_oblique_meshes = expand_oblique_mesh_inputs_2d(
                world_origin_f64,
                frame.oblique_meshes,
                false,
                &mut self.mesh_verts,
                &mut self.mesh_batches,
                &mut self.mesh_infos,
            );
        }
        let use_oblique_depth = drawn_oblique_meshes > 0 || has_shared_3d;
        if use_oblique_depth {
            #[allow(clippy::cast_precision_loss)]
            let top_rel = (rem_y as f64) / scene_zoom_f64;
            let view_h_world = f64::from(target_h) / scene_zoom_f64;
            let bottom_rel = top_rel + view_h_world;
            let reach = 2.0 * f64::from(OBLIQUE_HEIGHT_RANGE_2D);
            let near_rel = bottom_rel + reach;
            let span = view_h_world + 2.0 * reach;
            #[allow(clippy::cast_possible_truncation)]
            let dz = (-1.0 / span) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let wz_rel = (near_rel / span) as f32;

            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let sx = (2.0 * scene_zoom_f64 / f64::from(target_w)) as f32;
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let sy = (-2.0 * scene_zoom_f64 / f64::from(target_h)) as f32;
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let tx = (-2.0 * (rem_x as f64) / f64::from(target_w) - 1.0) as f32;
            #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
            let ty = (2.0 * (rem_y as f64) / f64::from(target_h) + 1.0) as f32;
            let mesh_cam = ObliqueMeshCameraUniform2d {
                view_proj_oblique: [
                    [sx, 0.0, 0.0, 0.0],
                    [0.0, sy, dz, 0.0],
                    [0.0, -sy, dz, 0.0],
                    [tx, ty, wz_rel, 1.0],
                ],
            };
            gpu.write_buffer(self.mesh_cam_ubo, 0, bytemuck::bytes_of(&mesh_cam))?;

            let mesh_base_usize = self.words.len();
            let mesh_count_usize = self.mesh_infos.len();
            self.words
                .resize(mesh_base_usize + mesh_count_usize, [0.0; 4]);
            let default_wrap = if frame.settings.wrap.is_finite() {
                frame.settings.wrap
            } else {
                0.5
            };
            let max_lights = frame.settings.max_lights_clamped();
            let mesh_infos_snapshot = self.mesh_infos.clone();
            for (mi, info) in mesh_infos_snapshot.iter().enumerate() {
                let list_start = self.words.len();
                let cnt =
                    self.append_culled_lamps(info.rel_bounds.0, info.rel_bounds.1, max_lights);
                let w_val = info
                    .wrap_override
                    .filter(|w| w.is_finite())
                    .unwrap_or(default_wrap);
                #[allow(clippy::cast_precision_loss)]
                {
                    self.words[mesh_base_usize + mi] = [list_start as f32, cnt as f32, w_val, 0.0];
                }
            }
            if self.words.len() > MAX_LIT_MATERIAL_WORDS_2D {
                return Err(GpuError::SizeOutOfBounds {
                    label: "lit_2d_material_words".to_owned(),
                    requested: self.words.len() as u64,
                    limit: MAX_LIT_MATERIAL_WORDS_2D as u64,
                });
            }
            #[allow(clippy::cast_precision_loss)]
            {
                self.rig_data.oblique = [
                    dz,
                    wz_rel,
                    if frame.lighting_enabled { 1.0 } else { 0.0 },
                    mesh_base_usize as f32,
                ];
            }

            if self.mesh_verts.len() > self.mesh_vbo_cap {
                let new_cap = self.mesh_verts.len().next_power_of_two();
                let new_buf = gpu.create_buffer(&BufferDesc {
                    label: "lit_2d_oblique_mesh_vbo".to_owned(),
                    size_bytes: (new_cap * std::mem::size_of::<GpuObliqueVertex2d>()) as u64,
                    usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
                })?;
                let old = std::mem::replace(&mut self.mesh_vbo, new_buf);
                let _ = gpu.destroy_buffer(old);
                self.mesh_vbo_cap = new_cap;
            }
            if !self.mesh_verts.is_empty() {
                gpu.write_buffer(self.mesh_vbo, 0, bytemuck::cast_slice(&self.mesh_verts))?;
            }
        }

        let unpadded_words = u32::try_from(self.words.len()).unwrap_or(u32::MAX);
        let max_tex_dim = gpu.capabilities().max_texture_dimension_2d.max(1);
        let max_tex_usize = usize::try_from(max_tex_dim).unwrap_or(2048);
        let table_w_u32 = if self.words.len() > 256_usize.saturating_mul(max_tex_usize) {
            max_tex_dim.min(1024)
        } else {
            256.min(max_tex_dim)
        };
        let table_w_usize = usize::try_from(table_w_u32).unwrap_or(256).max(1);
        let rows_usize = self.words.len().div_ceil(table_w_usize).max(1);
        if rows_usize > max_tex_usize {
            return Err(GpuError::SizeOutOfBounds {
                label: "lit_2d_material_table_rows".to_owned(),
                requested: rows_usize as u64,
                limit: u64::from(max_tex_dim),
            });
        }
        let rows_u32 = u32::try_from(rows_usize).unwrap_or(1).max(1);
        if self.table_size[0] != table_w_u32 || self.table_size[1] < rows_u32 {
            let alloc_rows = rows_u32.next_power_of_two().min(max_tex_dim);
            let new_table = gpu.create_texture(&TextureDesc {
                label: "lit_2d_material_table_rgba32f".to_owned(),
                width: table_w_u32,
                height: alloc_rows,
                format: TextureFormat::Rgba32Float,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            let old = std::mem::replace(&mut self.table_tex, new_table);
            let _ = gpu.destroy_texture(old);
            self.table_size = [table_w_u32, alloc_rows];
        }
        let alloc_rows_usize = usize::try_from(self.table_size[1]).unwrap_or(rows_usize);
        self.words
            .resize(alloc_rows_usize * table_w_usize, [0.0; 4]);
        gpu.write_texture_2d(self.table_tex, bytemuck::cast_slice(&self.words))?;
        gpu.write_buffer(self.rig_ubo, 0, bytemuck::bytes_of(&self.rig_data))?;

        if self.quads.len() > self.vbo_cap {
            let new_cap = self.quads.len().next_power_of_two();
            let new_quads = gpu.create_buffer(&BufferDesc {
                label: "lit_2d_quad_vbo".to_owned(),
                size_bytes: (new_cap * std::mem::size_of::<LitQuadInstance2d>()) as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            })?;
            let new_mats = match gpu.create_buffer(&BufferDesc {
                label: "lit_2d_material_vbo".to_owned(),
                size_bytes: (new_cap * std::mem::size_of::<LitMaterialInstance2d>()) as u64,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            }) {
                Ok(b) => b,
                Err(e) => {
                    let _ = gpu.destroy_buffer(new_quads);
                    return Err(e);
                }
            };
            let old_q = std::mem::replace(&mut self.quad_vbo, new_quads);
            let old_m = std::mem::replace(&mut self.mat_vbo, new_mats);
            let _ = gpu.destroy_buffer(old_q);
            let _ = gpu.destroy_buffer(old_m);
            self.vbo_cap = new_cap;
        }
        if !self.quads.is_empty() {
            gpu.write_buffer(self.quad_vbo, 0, bytemuck::cast_slice(&self.quads))?;
            gpu.write_buffer(self.mat_vbo, 0, bytemuck::cast_slice(&self.materials))?;
        }

        let occ0_tex = frame
            .occlusion_maps
            .and_then(|m| m.map_entry(0))
            .map_or(self.zero_rgba_tex, |e| e.texture);
        let occ1_tex = frame
            .occlusion_maps
            .and_then(|m| m.map_entry(1))
            .map_or(self.zero_rgba_tex, |e| e.texture);
        let contacts_tex = frame.contacts_texture.unwrap_or(self.zero_r8_tex);
        let globals_bg = gpu.create_bind_group(&BindGroupDesc {
            label: "lit_2d_globals_bg".to_owned(),
            layout: self.globals_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: self.rig_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(self.table_tex),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(occ0_tex),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Texture(occ1_tex),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Texture(contacts_tex),
                },
            ],
        })?;

        let graded = frame.lamp_share_target.is_some();
        let needs_stencil = !self.mask_batches.is_empty()
            || self
                .batches
                .iter()
                .any(|b| !matches!(b.stencil_mask.mode, MaskInteraction::None));
        let needs_auto_depth_stencil = use_oblique_depth || needs_stencil;
        let effective_depth_attachment = if let Some(mut explicit_depth) =
            frame.depth_stencil_target
        {
            if needs_stencil
                && explicit_depth.stencil.is_none()
                && gpu.texture_format(explicit_depth.texture)
                    == Ok(TextureFormat::Depth24PlusStencil8)
            {
                explicit_depth.stencil = Some(StencilOps {
                    load: LoadOp::Clear(0),
                    store: StoreOp::Discard,
                });
            }
            Some(explicit_depth)
        } else if needs_auto_depth_stencil {
            let need_realloc = self
                .auto_depth
                .is_none_or(|(_, sz)| sz != [target_w, target_h]);
            if need_realloc {
                let new_d = match gpu.create_texture(&TextureDesc {
                    label: "lit_2d_auto_oblique_depth".to_owned(),
                    width: target_w,
                    height: target_h,
                    format: TextureFormat::Depth24PlusStencil8,
                    usage: TextureUsage::RENDER_ATTACHMENT,
                    ..TextureDesc::default()
                }) {
                    Ok(t) => t,
                    Err(err) => {
                        let _ = gpu.destroy_bind_group(globals_bg);
                        return Err(err);
                    }
                };
                if let Some((old_d, _)) = self.auto_depth.replace((new_d, [target_w, target_h])) {
                    let _ = gpu.destroy_texture(old_d);
                }
            }
            self.auto_depth.map(|(tex, _)| DepthAttachment {
                texture: tex,
                load: LoadOp::Clear(1.0),
                store: StoreOp::Discard,
                stencil: needs_stencil.then_some(StencilOps {
                    load: LoadOp::Clear(0),
                    store: StoreOp::Discard,
                }),
            })
        } else {
            None
        };
        let depth_format =
            effective_depth_attachment.and_then(|d| gpu.texture_format(d.texture).ok());
        let has_stencil_attachment = effective_depth_attachment
            .is_some_and(|d| d.stencil.is_some())
            && depth_format == Some(TextureFormat::Depth24PlusStencil8);

        struct PreparedRun2d {
            pipe: RenderPipelineHandle,
            tex_bg: BindGroupHandle,
            mask_bg: BindGroupHandle,
            stencil_ref: Option<u32>,
            above_ground: bool,
            range: Range<u32>,
        }

        struct PreparedMeshRun2d {
            pipe: RenderPipelineHandle,
            tex_bg: BindGroupHandle,
            range: Range<u32>,
        }

        struct PreparedMaskRun2d {
            pipe: RenderPipelineHandle,
            tex_bg: BindGroupHandle,
            range: Range<u32>,
        }

        let mut temp_bgs = vec![globals_bg];
        let mut prepared_masks = Vec::with_capacity(self.mask_batches.len());
        if has_stencil_attachment {
            let mask_snapshot = self.mask_batches.clone();
            for mrun in &mask_snapshot {
                let is_palette = matches!(mrun.source, ProxySpriteSource2d::IndexedPalette { .. });
                let pipe = match self.ensure_pipeline(
                    gpu,
                    PipelineKey2d {
                        is_palette,
                        graded,
                        oblique: false,
                        depth_write: false,
                        depth_format,
                        stencil_mode: 3,
                        stencil_channel: mrun.channel,
                    },
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        for bg in temp_bgs {
                            let _ = gpu.destroy_bind_group(bg);
                        }
                        return Err(err);
                    }
                };
                let tex_bg_res = match mrun.source {
                    ProxySpriteSource2d::Rgba { texture } => {
                        gpu.create_bind_group(&BindGroupDesc {
                            label: "lit_2d_mask_write_rgba_bg".to_owned(),
                            layout: self.rgba_bgl,
                            entries: vec![
                                BindGroupEntry {
                                    binding: 0,
                                    resource: BindingResource::Texture(texture),
                                },
                                BindGroupEntry {
                                    binding: 1,
                                    resource: BindingResource::Sampler(self.nearest_sampler),
                                },
                            ],
                        })
                    }
                    ProxySpriteSource2d::IndexedPalette {
                        index_texture,
                        palette_texture,
                        ..
                    } => gpu.create_bind_group(&BindGroupDesc {
                        label: "lit_2d_mask_write_pal_bg".to_owned(),
                        layout: self.palette_bgl,
                        entries: vec![
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Texture(index_texture),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Sampler(self.nearest_sampler),
                            },
                            BindGroupEntry {
                                binding: 2,
                                resource: BindingResource::Texture(palette_texture),
                            },
                        ],
                    }),
                };
                let tex_bg = match tex_bg_res {
                    Ok(bg) => {
                        temp_bgs.push(bg);
                        bg
                    }
                    Err(err) => {
                        for bg in temp_bgs {
                            let _ = gpu.destroy_bind_group(bg);
                        }
                        return Err(err);
                    }
                };
                prepared_masks.push(PreparedMaskRun2d {
                    pipe,
                    tex_bg,
                    range: mrun.range.clone(),
                });
            }
        }

        let mut prepared = Vec::with_capacity(self.batches.len());
        let batch_snapshot = self.batches.clone();
        for run in &batch_snapshot {
            let (st_mode, st_ch, _) = stencil_state_for_mask_2d(run.stencil_mask);
            if st_mode != 0 && !has_stencil_attachment {
                continue;
            }
            let is_palette = matches!(run.source, ProxySpriteSource2d::IndexedPalette { .. });
            let run_oblique = use_oblique_depth && (!has_shared_3d || run.above_ground);
            let run_depth_write = has_shared_3d && run.above_ground;
            let pipe = match self.ensure_pipeline(
                gpu,
                PipelineKey2d {
                    is_palette,
                    graded,
                    oblique: run_oblique,
                    depth_write: run_depth_write,
                    depth_format,
                    stencil_mode: st_mode,
                    stencil_channel: st_ch,
                },
            ) {
                Ok(p) => p,
                Err(err) => {
                    for bg in temp_bgs {
                        let _ = gpu.destroy_bind_group(bg);
                    }
                    return Err(err);
                }
            };
            let tex_bg_res = match run.source {
                ProxySpriteSource2d::Rgba { texture } => gpu.create_bind_group(&BindGroupDesc {
                    label: "lit_2d_rgba_bg".to_owned(),
                    layout: self.rgba_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(texture),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(self.nearest_sampler),
                        },
                    ],
                }),
                ProxySpriteSource2d::IndexedPalette {
                    index_texture,
                    palette_texture,
                    ..
                } => gpu.create_bind_group(&BindGroupDesc {
                    label: "lit_2d_pal_bg".to_owned(),
                    layout: self.palette_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(index_texture),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(self.nearest_sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Texture(palette_texture),
                        },
                    ],
                }),
            };
            let tex_bg = match tex_bg_res {
                Ok(bg) => {
                    temp_bgs.push(bg);
                    bg
                }
                Err(err) => {
                    for bg in temp_bgs {
                        let _ = gpu.destroy_bind_group(bg);
                    }
                    return Err(err);
                }
            };
            let mask_bg = if let Some(mtex) = run.receiver_mask {
                match gpu.create_bind_group(&BindGroupDesc {
                    label: "lit_2d_mask_bg".to_owned(),
                    layout: self.mask_bgl,
                    entries: vec![BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(mtex),
                    }],
                }) {
                    Ok(bg) => {
                        temp_bgs.push(bg);
                        bg
                    }
                    Err(err) => {
                        for bg in temp_bgs {
                            let _ = gpu.destroy_bind_group(bg);
                        }
                        return Err(err);
                    }
                }
            } else {
                self.default_mask_bg
            };
            let stencil_ref = match st_mode {
                1 => Some(1_u32 << u32::from(st_ch)),
                2 => Some(0_u32),
                _ => None,
            };
            prepared.push(PreparedRun2d {
                pipe,
                tex_bg,
                mask_bg,
                stencil_ref,
                above_ground: run.above_ground,
                range: run.range.clone(),
            });
        }

        let mut prepared_meshes = Vec::with_capacity(self.mesh_batches.len());
        if use_oblique_depth && let Some(dfmt) = depth_format {
            let mesh_batches_snapshot = self.mesh_batches.clone();
            let white_bg = self.white_rgba_bg;
            for mb in &mesh_batches_snapshot {
                let pipe = match self.ensure_mesh_pipeline(
                    gpu,
                    MeshPipelineKey2d {
                        graded,
                        depth_format: dfmt,
                        cull_mode: mb.cull_mode,
                    },
                ) {
                    Ok(p) => p,
                    Err(err) => {
                        for bg in temp_bgs {
                            let _ = gpu.destroy_bind_group(bg);
                        }
                        return Err(err);
                    }
                };
                let tex_bg = if let Some(tex) = mb.texture {
                    match gpu.create_bind_group(&BindGroupDesc {
                        label: "lit_2d_oblique_mesh_tex_bg".to_owned(),
                        layout: self.rgba_bgl,
                        entries: vec![
                            BindGroupEntry {
                                binding: 0,
                                resource: BindingResource::Texture(tex),
                            },
                            BindGroupEntry {
                                binding: 1,
                                resource: BindingResource::Sampler(self.nearest_sampler),
                            },
                        ],
                    }) {
                        Ok(bg) => {
                            temp_bgs.push(bg);
                            bg
                        }
                        Err(err) => {
                            for bg in temp_bgs {
                                let _ = gpu.destroy_bind_group(bg);
                            }
                            return Err(err);
                        }
                    }
                } else {
                    white_bg
                };
                prepared_meshes.push(PreparedMeshRun2d {
                    pipe,
                    tex_bg,
                    range: mb.range.clone(),
                });
            }
        }

        let load_color = frame.clear_color.map_or(LoadOp::Load, LoadOp::Clear);
        let mut color_attachments = vec![ColorAttachment {
            target: engine_gpu::ColorTarget::Texture(frame.color_target),
            resolve_target: None,
            load: load_color,
            store: StoreOp::Store,
        }];
        if let Some(share_tex) = frame.lamp_share_target {
            let share_load = if frame.clear_color.is_some() {
                LoadOp::Clear(ClearColor::TRANSPARENT)
            } else {
                LoadOp::Load
            };
            color_attachments.push(ColorAttachment {
                target: engine_gpu::ColorTarget::Texture(share_tex),
                resolve_target: None,
                load: share_load,
                store: StoreOp::Store,
            });
        }

        let view_bg = self.view_bg;
        let quad_vbo = self.quad_vbo;
        let mat_vbo = self.mat_vbo;
        let default_mask_bg = self.default_mask_bg;
        let mesh_cam_bg = self.mesh_cam_bg;
        let mesh_vbo = self.mesh_vbo;
        let mut mask_draws = 0_u32;
        let mut draw_calls = 0_u32;

        let pass_res: Result<(), GpuError> = if let Some(shared_3d_fn) = shared_3d {
            (|| -> Result<(), GpuError> {
                let depth_att =
                    effective_depth_attachment.expect("shared_3d enables Depth24PlusStencil8");
                let ds_tex = depth_att.texture;
                let sub1_depth = DepthAttachment {
                    texture: ds_tex,
                    load: depth_att.load,
                    store: StoreOp::Store,
                    stencil: has_stencil_attachment.then_some(StencilOps {
                        load: depth_att.stencil.map_or(LoadOp::Clear(0), |s| s.load),
                        store: StoreOp::Store,
                    }),
                };
                encoder.render_pass(
                    gpu,
                    None,
                    &RenderPassDesc {
                        label: "world2d_lit_shared_ground_pass".to_owned(),
                        color_attachments,
                        depth_attachment: Some(sub1_depth),
                    },
                    |rp| {
                        let mut bound_sprite_vbos = false;
                        if !prepared_masks.is_empty() {
                            rp.set_vertex_buffer(0, quad_vbo)?;
                            rp.set_vertex_buffer(1, mat_vbo)?;
                            bound_sprite_vbos = true;
                            rp.set_stencil_reference(0xFF);
                            for mrun in &prepared_masks {
                                rp.set_pipeline(mrun.pipe)?;
                                rp.set_bind_group(0, view_bg)?;
                                rp.set_bind_group(1, mrun.tex_bg)?;
                                rp.set_bind_group(2, globals_bg)?;
                                rp.set_bind_group(3, default_mask_bg)?;
                                rp.draw(0..4, mrun.range.clone());
                                mask_draws = mask_draws.saturating_add(1);
                                draw_calls = draw_calls.saturating_add(1);
                            }
                        }
                        for run in prepared.iter().filter(|r| !r.above_ground) {
                            if !bound_sprite_vbos {
                                rp.set_vertex_buffer(0, quad_vbo)?;
                                rp.set_vertex_buffer(1, mat_vbo)?;
                                bound_sprite_vbos = true;
                            }
                            rp.set_pipeline(run.pipe)?;
                            if let Some(sref) = run.stencil_ref {
                                rp.set_stencil_reference(sref);
                            }
                            rp.set_bind_group(0, view_bg)?;
                            rp.set_bind_group(1, run.tex_bg)?;
                            rp.set_bind_group(2, globals_bg)?;
                            rp.set_bind_group(3, run.mask_bg)?;
                            rp.draw(0..4, run.range.clone());
                            draw_calls = draw_calls.saturating_add(1);
                        }
                        if let Some(sr) = shadow_resolve {
                            let res_pipe = if depth_format.is_some() {
                                sr.pipeline_depth24s8.unwrap_or(sr.pipeline_no_depth)
                            } else {
                                sr.pipeline_no_depth
                            };
                            rp.set_pipeline(res_pipe)?;
                            rp.set_bind_group(0, sr.bind_group)?;
                            rp.draw(0..3, 0..1);
                            draw_calls = draw_calls.saturating_add(1);
                        }
                        if !prepared_meshes.is_empty() {
                            rp.set_vertex_buffer(0, mesh_vbo)?;
                            for mrun in &prepared_meshes {
                                rp.set_pipeline(mrun.pipe)?;
                                rp.set_bind_group(0, mesh_cam_bg)?;
                                rp.set_bind_group(1, mrun.tex_bg)?;
                                rp.set_bind_group(2, globals_bg)?;
                                rp.draw(mrun.range.clone(), 0..1);
                                draw_calls = draw_calls.saturating_add(1);
                            }
                        }
                        Ok(())
                    },
                )?;

                shared_3d_fn(
                    gpu,
                    encoder,
                    ObliqueSharedDepthContext2d {
                        stage: ObliqueSharedDepthStage2d::OpaqueAndMask,
                        color_target: frame.color_target,
                        lamp_share_target: frame.lamp_share_target,
                        depth_stencil_target: ds_tex,
                        target_size: [target_w, target_h],
                        target_origin_texels: frame.target_origin_texels,
                        art_zoom,
                        density,
                    },
                )?;

                if prepared.iter().any(|r| r.above_ground) {
                    let mut sub3_colors = vec![ColorAttachment {
                        target: engine_gpu::ColorTarget::Texture(frame.color_target),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }];
                    if let Some(share_tex) = frame.lamp_share_target {
                        sub3_colors.push(ColorAttachment {
                            target: engine_gpu::ColorTarget::Texture(share_tex),
                            resolve_target: None,
                            load: LoadOp::Load,
                            store: StoreOp::Store,
                        });
                    }
                    let sub3_depth = DepthAttachment {
                        texture: ds_tex,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                        stencil: has_stencil_attachment.then_some(StencilOps {
                            load: LoadOp::Load,
                            store: StoreOp::Discard,
                        }),
                    };
                    encoder.render_pass(
                        gpu,
                        None,
                        &RenderPassDesc {
                            label: "world2d_lit_shared_cards_pass".to_owned(),
                            color_attachments: sub3_colors,
                            depth_attachment: Some(sub3_depth),
                        },
                        |rp| {
                            rp.set_vertex_buffer(0, quad_vbo)?;
                            rp.set_vertex_buffer(1, mat_vbo)?;
                            for run in prepared.iter().filter(|r| r.above_ground) {
                                rp.set_pipeline(run.pipe)?;
                                if let Some(sref) = run.stencil_ref {
                                    rp.set_stencil_reference(sref);
                                }
                                rp.set_bind_group(0, view_bg)?;
                                rp.set_bind_group(1, run.tex_bg)?;
                                rp.set_bind_group(2, globals_bg)?;
                                rp.set_bind_group(3, run.mask_bg)?;
                                rp.draw(0..4, run.range.clone());
                                draw_calls = draw_calls.saturating_add(1);
                            }
                            Ok(())
                        },
                    )?;
                }

                shared_3d_fn(
                    gpu,
                    encoder,
                    ObliqueSharedDepthContext2d {
                        stage: ObliqueSharedDepthStage2d::Transparent,
                        color_target: frame.color_target,
                        lamp_share_target: frame.lamp_share_target,
                        depth_stencil_target: ds_tex,
                        target_size: [target_w, target_h],
                        target_origin_texels: frame.target_origin_texels,
                        art_zoom,
                        density,
                    },
                )?;
                Ok(())
            })()
        } else {
            encoder.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "world2d_lit_pass".to_owned(),
                    color_attachments,
                    depth_attachment: effective_depth_attachment,
                },
                |rp| {
                    let mut bound_sprite_vbos = false;
                    if !prepared_masks.is_empty() {
                        rp.set_vertex_buffer(0, quad_vbo)?;
                        rp.set_vertex_buffer(1, mat_vbo)?;
                        bound_sprite_vbos = true;
                        rp.set_stencil_reference(0xFF);
                        for mrun in &prepared_masks {
                            rp.set_pipeline(mrun.pipe)?;
                            rp.set_bind_group(0, view_bg)?;
                            rp.set_bind_group(1, mrun.tex_bg)?;
                            rp.set_bind_group(2, globals_bg)?;
                            rp.set_bind_group(3, default_mask_bg)?;
                            rp.draw(0..4, mrun.range.clone());
                            mask_draws = mask_draws.saturating_add(1);
                            draw_calls = draw_calls.saturating_add(1);
                        }
                    }

                    let split_ground = use_oblique_depth || shadow_resolve.is_some();
                    if !split_ground {
                        if !prepared.is_empty() && !bound_sprite_vbos {
                            rp.set_vertex_buffer(0, quad_vbo)?;
                            rp.set_vertex_buffer(1, mat_vbo)?;
                        }
                        for run in &prepared {
                            rp.set_pipeline(run.pipe)?;
                            if let Some(sref) = run.stencil_ref {
                                rp.set_stencil_reference(sref);
                            }
                            rp.set_bind_group(0, view_bg)?;
                            rp.set_bind_group(1, run.tex_bg)?;
                            rp.set_bind_group(2, globals_bg)?;
                            rp.set_bind_group(3, run.mask_bg)?;
                            rp.draw(0..4, run.range.clone());
                            draw_calls = draw_calls.saturating_add(1);
                        }
                    } else {
                        // Phase 1: Ground sprites (`layer < cutoff_layer`) drawn before shadow resolve & oblique meshes:
                        for run in prepared.iter().filter(|r| !r.above_ground) {
                            if !bound_sprite_vbos {
                                rp.set_vertex_buffer(0, quad_vbo)?;
                                rp.set_vertex_buffer(1, mat_vbo)?;
                                bound_sprite_vbos = true;
                            }
                            rp.set_pipeline(run.pipe)?;
                            if let Some(sref) = run.stencil_ref {
                                rp.set_stencil_reference(sref);
                            }
                            rp.set_bind_group(0, view_bg)?;
                            rp.set_bind_group(1, run.tex_bg)?;
                            rp.set_bind_group(2, globals_bg)?;
                            rp.set_bind_group(3, run.mask_bg)?;
                            rp.draw(0..4, run.range.clone());
                            draw_calls = draw_calls.saturating_add(1);
                        }
                        // Phase 1.5: Optional in-pass 2D/ProxyMask shadow resolve over ground receivers:
                        if let Some(sr) = shadow_resolve {
                            let res_pipe = if depth_format.is_some() {
                                sr.pipeline_depth24s8.unwrap_or(sr.pipeline_no_depth)
                            } else {
                                sr.pipeline_no_depth
                            };
                            rp.set_pipeline(res_pipe)?;
                            rp.set_bind_group(0, sr.bind_group)?;
                            rp.draw(0..3, 0..1);
                            draw_calls = draw_calls.saturating_add(1);
                            bound_sprite_vbos = false;
                        }
                        // Phase 2: Oblique 2.5D lit meshes (`depth_write: true`, `(Y + H)` Z-buffer):
                        if !prepared_meshes.is_empty() {
                            rp.set_vertex_buffer(0, mesh_vbo)?;
                            for mrun in &prepared_meshes {
                                rp.set_pipeline(mrun.pipe)?;
                                rp.set_bind_group(0, mesh_cam_bg)?;
                                rp.set_bind_group(1, mrun.tex_bg)?;
                                rp.set_bind_group(2, globals_bg)?;
                                rp.draw(mrun.range.clone(), 0..1);
                                draw_calls = draw_calls.saturating_add(1);
                            }
                            bound_sprite_vbos = false;
                        }
                        // Phase 3: Crossing actor/foreground sprites (`layer >= RenderLayer2d::ACTORS`,
                        // testing per-pixel reconstructed `(Y + H)` `@builtin(frag_depth) <= mesh_depth`):
                        for run in prepared.iter().filter(|r| r.above_ground) {
                            if !bound_sprite_vbos {
                                rp.set_vertex_buffer(0, quad_vbo)?;
                                rp.set_vertex_buffer(1, mat_vbo)?;
                                bound_sprite_vbos = true;
                            }
                            rp.set_pipeline(run.pipe)?;
                            if let Some(sref) = run.stencil_ref {
                                rp.set_stencil_reference(sref);
                            }
                            rp.set_bind_group(0, view_bg)?;
                            rp.set_bind_group(1, run.tex_bg)?;
                            rp.set_bind_group(2, globals_bg)?;
                            rp.set_bind_group(3, run.mask_bg)?;
                            rp.draw(0..4, run.range.clone());
                            draw_calls = draw_calls.saturating_add(1);
                        }
                    }
                    Ok(())
                },
            )
        };

        for bg in temp_bgs {
            let _ = gpu.destroy_bind_group(bg);
        }
        pass_res?;

        Ok(LitPassStats2d {
            instances: u32::try_from(self.quads.len())
                .unwrap_or(0)
                .saturating_sub(mask_instances),
            material_words: unpadded_words,
            material_table_size: self.table_size,
            uploaded_lamps: u32::try_from(self.lamps.len()).unwrap_or(0),
            invalid_proxies,
            rig_is_reference: rig_is_ref && frame.lighting_enabled,
            graded_mrt: graded,
            oblique_meshes_drawn: drawn_oblique_meshes,
            oblique_mesh_vertices: u32::try_from(self.mesh_verts.len()).unwrap_or(0),
            mask_instances,
            mask_draws,
            draw_calls,
        })
    }

    /// Gives this encode its own copy of the per-encode resources when an encoder that is still
    /// open already recorded with the current ones. Queue writes land before that encoder submits,
    /// and destroying a buffer it uses fails its submit, so the old copy waits until every such
    /// encoder finishes. One encode per submitted encoder never allocates here.
    fn claim_encode_resources(
        &mut self,
        gpu: &mut GpuDevice,
        encoder: &FrameEncoder,
    ) -> Result<(), GpuError> {
        let mut kept = Vec::with_capacity(self.retired.len());
        for mut retired in std::mem::take(&mut self.retired) {
            retired.users.retain(|t| !t.is_finished());
            if retired.users.is_empty() {
                retired.destroy(gpu);
            } else {
                kept.push(retired);
            }
        }
        self.retired = kept;
        self.encode_users.retain(|t| !t.is_finished());
        if !self.encode_users.is_empty() {
            let (view_bgl, mesh_cam_bgl) = (self.view_bgl, self.mesh_cam_bgl);
            let (table_size, vbo_cap, mesh_vbo_cap) =
                (self.table_size, self.vbo_cap, self.mesh_vbo_cap);
            let fresh = gpu.run_transactional(|gpu| {
                LitEncodeResources2d::create(
                    gpu,
                    view_bgl,
                    mesh_cam_bgl,
                    table_size,
                    vbo_cap,
                    mesh_vbo_cap,
                )
            })?;
            let old = self.swap_encode_resources(fresh);
            self.retired.push(RetiredLitResources2d {
                users: std::mem::take(&mut self.encode_users),
                resources: old,
                auto_depth: self.auto_depth.take().map(|(t, _)| t),
            });
        }
        self.encode_users.push(encoder.lifecycle_token());
        Ok(())
    }

    fn swap_encode_resources(&mut self, fresh: LitEncodeResources2d) -> LitEncodeResources2d {
        use std::mem::replace;
        LitEncodeResources2d {
            view_ubo: replace(&mut self.view_ubo, fresh.view_ubo),
            view_bg: replace(&mut self.view_bg, fresh.view_bg),
            rig_ubo: replace(&mut self.rig_ubo, fresh.rig_ubo),
            table_tex: replace(&mut self.table_tex, fresh.table_tex),
            quad_vbo: replace(&mut self.quad_vbo, fresh.quad_vbo),
            mat_vbo: replace(&mut self.mat_vbo, fresh.mat_vbo),
            mesh_cam_ubo: replace(&mut self.mesh_cam_ubo, fresh.mesh_cam_ubo),
            mesh_cam_bg: replace(&mut self.mesh_cam_bg, fresh.mesh_cam_bg),
            mesh_vbo: replace(&mut self.mesh_vbo, fresh.mesh_vbo),
        }
    }

    /// Destroys all GPU resources owned by this [`Lit2dPass`].
    pub fn destroy(self, gpu: &mut GpuDevice) {
        for retired in self.retired {
            retired.destroy(gpu);
        }
        for (_, pipe) in self.pipelines {
            let _ = gpu.destroy_render_pipeline(pipe);
        }
        for (_, pipe) in self.mesh_pipelines {
            let _ = gpu.destroy_render_pipeline(pipe);
        }
        if let Some((dtex, _)) = self.auto_depth {
            let _ = gpu.destroy_texture(dtex);
        }
        let _ = gpu.destroy_shader(self.rgba_shader);
        let _ = gpu.destroy_shader(self.palette_shader);
        let _ = gpu.destroy_shader(self.mesh_shader);
        let _ = gpu.destroy_bind_group(self.view_bg);
        let _ = gpu.destroy_bind_group(self.white_rgba_bg);
        let _ = gpu.destroy_bind_group(self.default_mask_bg);
        let _ = gpu.destroy_bind_group(self.mesh_cam_bg);
        let _ = gpu.destroy_bind_group_layout(self.view_bgl);
        let _ = gpu.destroy_bind_group_layout(self.rgba_bgl);
        let _ = gpu.destroy_bind_group_layout(self.palette_bgl);
        let _ = gpu.destroy_bind_group_layout(self.globals_bgl);
        let _ = gpu.destroy_bind_group_layout(self.mask_bgl);
        let _ = gpu.destroy_bind_group_layout(self.mesh_cam_bgl);
        let _ = gpu.destroy_sampler(self.nearest_sampler);
        let _ = gpu.destroy_buffer(self.view_ubo);
        let _ = gpu.destroy_buffer(self.rig_ubo);
        let _ = gpu.destroy_buffer(self.quad_vbo);
        let _ = gpu.destroy_buffer(self.mat_vbo);
        let _ = gpu.destroy_buffer(self.mesh_cam_ubo);
        let _ = gpu.destroy_buffer(self.mesh_vbo);
        let _ = gpu.destroy_texture(self.table_tex);
        let _ = gpu.destroy_texture(self.zero_r8_tex);
        let _ = gpu.destroy_texture(self.zero_rgba_tex);
        let _ = gpu.destroy_texture(self.white_rgba_tex);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "naga-validate")]
    #[test]
    fn lit_world_rgba_and_palette_wgsl_validate_for_webgl2_glsl_es300_contract() {
        use engine_gpu::{
            EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract,
        };

        let rgba_contract = ShaderContract {
            name: "lit_world_rgba_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: LIT_WORLD_RGBA_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_lit"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_lit"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_graded_sprite"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_oblique_card"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_graded_oblique_card"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_rgba"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_rgba_graded"),
            ],
            ..ShaderContract::default()
        };
        let rgba_report = validate_contract(&rgba_contract).unwrap();
        assert_eq!(
            rgba_report
                .structs
                .get("RigUniform2d")
                .map(|l| l.size_bytes),
            Some(4304)
        );
        assert_eq!(
            rgba_report
                .structs
                .get("LitViewUniform2d")
                .map(|l| l.size_bytes),
            Some(32)
        );

        let pal_contract = ShaderContract {
            name: "lit_world_palette_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: LIT_WORLD_PALETTE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_lit"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_lit_palette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_graded_palette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_oblique_palette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_graded_oblique_palette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_palette"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask_write_palette_graded"),
            ],
            ..ShaderContract::default()
        };
        validate_contract(&pal_contract).unwrap();

        let mesh_contract = ShaderContract {
            name: "lit_oblique_mesh_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: LIT_OBLIQUE_MESH_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_oblique_mesh"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_lit_mesh"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_graded_mesh"),
            ],
            ..ShaderContract::default()
        };
        validate_contract(&mesh_contract).unwrap();
    }

    #[test]
    fn rig_is_reference_requires_exact_single_sun_sky_and_unit_exposure() {
        let sun = ExtractedDirectionalLight2d {
            stable_id: 1,
            direction: [0.0, -0.6, 0.8],
            color: [1.0, 0.95, 0.9],
            intensity: 1.2,
            shadows: true,
        };
        let sky = SkyLight2d::new([0.2, 0.25, 0.35], [0.1, 0.08, 0.06]).with_intensity(1.0);
        let reference = LightReference2d::from_sun_and_sky(&sun, sky);
        let rig = ExtractedLighting2d {
            directionals: vec![ExtractedDirectionalLight2d {
                direction: reference.sun_direction,
                ..sun
            }],
            sky,
            reference: Some(reference),
            ..ExtractedLighting2d::default()
        };
        assert!(rig.is_reference_rig(&reference, 1.0));
        assert!(!rig.is_reference_rig(&reference, 0.95));

        let mut two_suns = rig.clone();
        two_suns.directionals.push(sun);
        assert!(!two_suns.is_reference_rig(&reference, 1.0));
    }
}
