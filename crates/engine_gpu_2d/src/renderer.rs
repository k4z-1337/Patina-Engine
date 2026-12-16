//! Lean 2D sprite batching and removable dual-tier 2D lighting renderer built purely on
//! `engine_gpu` with zero direct `wgpu` dependency.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode,
    BufferDesc, BufferHandle, BufferRingDesc, BufferUsage, ClearColor, ColorAttachment,
    ColorTarget, ColorTargetState, ColorWriteMask, CompareOp, ComputePipelineDesc,
    ComputePipelineHandle, CullMode, DeclaredPass, DeclaredTarget, DepthAttachment, DepthState,
    DynamicBufferRing, FeatureManifest, FilterMode, FrameEncoder, GpuDevice, GpuError, GpuTier,
    IndexFormat, LoadOp, PassKind, PrimitiveTopology, RenderFeature, RenderFeatureRegistry,
    RenderPassDesc, RenderPipelineDesc, RenderPipelineExt, RenderPipelineHandle, ResourceTableMode,
    SamplerDesc, SamplerHandle, ShaderDesc, ShaderStages, StencilState, StoreOp, SurfaceFrame,
    TextureDesc, TextureFormat, TextureHandle, TextureSlotHandle, TextureTable, TextureTableDesc,
    TextureUsage, VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::camera::{Camera2d, Camera2dRig, Camera2dUniform, CameraPose};
use crate::composite::{CompositeUpscaler2d, ViewportLayout2d};
use crate::distortion::{DISTORTION_2D_WGSL, Distortion2d, GpuDistortion2d, MAX_DISTORTIONS_2D};
use crate::lighting::{
    DynamicLighting2dFeature, GpuLighting2dBlock, Lighting2dSettings,
    pack_raw_lights_with_normal_height, preprocess_lights_cpu,
};
use crate::look2d::{
    FlashLimiter2d, FogSettings2d, FogVignetteUniform2d, GradeLut2d, GradeLutHandle2d,
    GradeLutSlot2d, GradeSettings2d, Look2dGpuResources, ScreenTransition2d, TransitionKind2d,
    TransitionUniformGpu, VignetteSettings2d,
};
use crate::mesh2d::{MAX_MESH_INDICES_2D, MAX_MESH_VERTICES_2D, MESH_2D_WGSL, Mesh2d, Vertex2d};
use crate::oblique::{
    GpuObliqueSpriteInstance2d, GpuObliqueVertex2d, MAX_OBLIQUE_PROXIES_2D, Oblique2dResources,
    ObliqueMesh2d, ObliqueSprite2d, expand_oblique_meshes_2d, pack_proxy_part_vec4s,
};
use crate::postfx::{
    COLOR_LUT_STRIP_HEIGHT_2D, COLOR_LUT_STRIP_WIDTH_2D, ColorLut2d, GpuBloom2dUniform,
    POSTFX_2D_BLUR_WGSL, POSTFX_2D_COMPOSITE_WGSL, POSTFX_2D_EXTRACT_WGSL, PostFx2dSettings,
};
use crate::sdf_font::{
    GpuSdfGlyph2d, MAX_SDF_GLYPHS_2D, SDF_TEXT_2D_WGSL, SDF_TEXT_BLEND, SdfFontHandle2d,
    SdfGlyphQuad2d, pack_gpu_sdf_glyph_rel,
};
use crate::shadow2d::{
    IndexedShadowCaster2d, MAX_SHADOW_QUADS_2D, Shadow2dGpuResources, ShadowGridUniformGpu,
    ShadowQuadGpu, ShadowResolveUniformGpu, ShadowSettings2d, SpriteShadowCaster2d,
    build_caster_shadow_2d, build_indexed_caster_shadow_2d,
};
use crate::shapes::{GpuSdfShape2d, SDF_SHAPE_2D_WGSL, VectorShape2d, pack_gpu_sdf_shape_rel};
use crate::sort_key::{Layer2d, RenderLayer2d, SortKey2d, SortingGroup2d, YSort2d};
use crate::ui::{IndexedImage2d, PaletteStrip2d};
use crate::visibility2d::{
    FOG_OF_WAR_2D_WGSL, FogOfWar2dPass, FogOfWarGrid2d, GpuFogOfWar2dUniform,
    MAX_VISIBILITY_INDICES_2D, MAX_VISIBILITY_VERTICES_2D, VISIBILITY_MASK_2D_WGSL,
    VisibilityVertex2d,
};
use crate::water::{GpuWater2d, MAX_WATER_REGIONS_2D, WATER_2D_WGSL, Water2dRegion};
use crate::weather2d::{GpuWeather2dUniform, WEATHER_2D_WGSL, Weather2dSettings};

/// Maximum texture slots inside the 2D sprite [`TextureTable`] (slot `0` is reserved error checker).
pub const SPRITE_TABLE_SLOTS: u32 = 32;

/// Highest valid 2D hardware stencil mask channel (`0..=7`, 8 independent bitplanes in `Depth24PlusStencil8`).
pub const MAX_MASK_CHANNEL: u8 = 7;

fn default_mask_alpha_cutoff() -> f32 {
    0.5
}

const fn default_mask_enabled() -> bool {
    true
}

/// Hardware stencil writer configuration for a 2D sprite mask (matches `engine_core::SpriteMask`).
///
/// Enabled masks write bit `1 << clamped_channel()` into the 8-bit hardware stencil buffer
/// (`Depth24PlusStencil8`) wherever raw texture alpha strictly exceeds `clamped_alpha_cutoff()`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SpriteMask {
    /// Strict alpha cutoff in `0.0..=1.0` (`texel.a > alpha_cutoff` writes stencil; default `0.5`).
    #[serde(default = "default_mask_alpha_cutoff")]
    pub alpha_cutoff: f32,
    /// Stencil channel index (`0..=7`, clamped via [`Self::clamped_channel`]).
    pub channel: u8,
    /// Whether this mask actively writes into its stencil channel bitplane (default `true`).
    #[serde(default = "default_mask_enabled")]
    pub enabled: bool,
    /// Whether this mask entity also renders normally as a visible color sprite (default `false`).
    pub draw_sprite: bool,
}

impl Default for SpriteMask {
    fn default() -> Self {
        Self {
            alpha_cutoff: 0.5,
            channel: 0,
            enabled: true,
            draw_sprite: false,
        }
    }
}

impl SpriteMask {
    /// Creates an enabled stencil-only mask on `channel` (`0..=7`) with `alpha_cutoff = 0.5`.
    #[must_use]
    pub const fn new(channel: u8) -> Self {
        Self {
            alpha_cutoff: 0.5,
            channel: if channel > MAX_MASK_CHANNEL {
                MAX_MASK_CHANNEL
            } else {
                channel
            },
            enabled: true,
            draw_sprite: false,
        }
    }

    /// Sets the strict alpha threshold (`texel.a > alpha_cutoff`).
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.alpha_cutoff = alpha_cutoff;
        self
    }

    /// Controls whether the mask sprite also draws into the color target.
    #[must_use]
    pub const fn with_draw_sprite(mut self, draw_sprite: bool) -> Self {
        self.draw_sprite = draw_sprite;
        self
    }

    /// Enables or disables stencil writing.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.enabled = enabled;
        self
    }

    /// Clamps `alpha_cutoff` to `0.0..=1.0` (falling back to `0.5` if non-finite).
    #[must_use]
    pub fn clamped_alpha_cutoff(&self) -> f32 {
        if self.alpha_cutoff.is_finite() {
            self.alpha_cutoff.clamp(0.0, 1.0)
        } else {
            0.5
        }
    }

    /// Clamps `channel` to `0..=MAX_MASK_CHANNEL` (`0..=7`).
    #[must_use]
    pub const fn clamped_channel(&self) -> u8 {
        if self.channel > MAX_MASK_CHANNEL {
            MAX_MASK_CHANNEL
        } else {
            self.channel
        }
    }
}

/// How a 2D sprite interacts with a [`SpriteMask`] stencil channel (matches `engine_core::MaskInteraction`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaskInteraction {
    /// Ignore stencil masks completely.
    #[default]
    None,
    /// Draw only where `(stencil & (1 << channel)) != 0`.
    VisibleInsideMask,
    /// Draw only where `(stencil & (1 << channel)) == 0`.
    VisibleOutsideMask,
}

/// Per-sprite stencil mask test mode and channel (`0..=7`, matches `engine_core::SpriteMaskInteraction`).
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(default)]
pub struct SpriteMaskInteraction {
    /// Stencil test behavior.
    pub mode: MaskInteraction,
    /// Stencil channel (`0..=7`).
    pub channel: u8,
}

impl SpriteMaskInteraction {
    /// Unmasked default (`MaskInteraction::None` on channel `0`).
    pub const NONE: Self = Self {
        mode: MaskInteraction::None,
        channel: 0,
    };

    /// Draw only inside masks written to `channel` (`0..=7`).
    #[must_use]
    pub const fn visible_inside(channel: u8) -> Self {
        Self {
            mode: MaskInteraction::VisibleInsideMask,
            channel: if channel > MAX_MASK_CHANNEL {
                MAX_MASK_CHANNEL
            } else {
                channel
            },
        }
    }

    /// Draw only outside masks written to `channel` (`0..=7`).
    #[must_use]
    pub const fn visible_outside(channel: u8) -> Self {
        Self {
            mode: MaskInteraction::VisibleOutsideMask,
            channel: if channel > MAX_MASK_CHANNEL {
                MAX_MASK_CHANNEL
            } else {
                channel
            },
        }
    }

    /// Clamps `channel` to `0..=MAX_MASK_CHANNEL` (`0..=7`).
    #[must_use]
    pub const fn clamped_channel(&self) -> u8 {
        if self.channel > MAX_MASK_CHANNEL {
            MAX_MASK_CHANNEL
        } else {
            self.channel
        }
    }

    /// Returns `true` when `mode` is not [`MaskInteraction::None`].
    #[must_use]
    pub const fn is_masked(&self) -> bool {
        !matches!(self.mode, MaskInteraction::None)
    }
}

/// Per-sprite GPU material effects evaluated inside the shared batched 2D sprite shader
/// (zero extra draw calls across `NativeBindingArray`, `WebGpuBounded`, and `CompatBatched`).
///
/// [`SpriteFx2d::default()`] is an exact mathematical identity (produces bit-identical output
/// to plain sprite rendering).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpriteFx2d {
    /// Linear RGB flash target color (default white `[1.0, 1.0, 1.0]`).
    pub flash_color: [f32; 3],
    /// Hit-flash blend strength (`0.0` = off, `1.0` = solid `flash_color`, preserving silhouette alpha).
    pub flash_amount: f32,
    /// Linear RGBA pixel-art outline color drawn on transparent pixels adjacent to opaque texels.
    pub outline_color: [f32; 4],
    /// Cardinal 4-neighbor pixel-art outline width in drawn sprite pixels (`0.0` = disabled;
    /// neighbor samples are strictly clamped inside the sprite's `uv_rect` to prevent atlas bleed).
    pub outline_width_px: f32,
    /// Procedural value-noise dissolve progress (`0.0` = solid, `1.0` = fully erased).
    pub dissolve_amount: f32,
    /// Width of the glowing burn edge band above `dissolve_amount` (default `0.14`).
    pub dissolve_edge_width: f32,
    /// Linear RGB color of the glowing dissolve burn edge (default fiery ember `[1.0, 0.45, 0.06]`).
    pub dissolve_edge_color: [f32; 3],
    /// Spatial frequency of the deterministic sprite-locked dissolve noise pattern (default `6.0`).
    pub dissolve_scale: f32,
    /// Rec.709 luminance desaturation factor (`0.0` = full color, `1.0` = pure grayscale).
    pub desaturate: f32,
}

impl Default for SpriteFx2d {
    fn default() -> Self {
        Self {
            flash_color: [1.0, 1.0, 1.0],
            flash_amount: 0.0,
            outline_color: [0.0, 0.0, 0.0, 0.0],
            outline_width_px: 0.0,
            dissolve_amount: 0.0,
            dissolve_edge_width: 0.14,
            dissolve_edge_color: [1.0, 0.45, 0.06],
            dissolve_scale: 6.0,
            desaturate: 0.0,
        }
    }
}

impl SpriteFx2d {
    /// Returns a copy with all fields sanitized into finite physical bounds (`NaN`/`Inf` fall back
    /// to neutral [`Self::default`] values).
    #[must_use]
    pub fn sanitized(&self) -> Self {
        let def = Self::default();
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        Self {
            flash_color: [
                clean(self.flash_color[0], 0.0, 16.0, def.flash_color[0]),
                clean(self.flash_color[1], 0.0, 16.0, def.flash_color[1]),
                clean(self.flash_color[2], 0.0, 16.0, def.flash_color[2]),
            ],
            flash_amount: clean(self.flash_amount, 0.0, 1.0, 0.0),
            outline_color: [
                clean(self.outline_color[0], 0.0, 16.0, 0.0),
                clean(self.outline_color[1], 0.0, 16.0, 0.0),
                clean(self.outline_color[2], 0.0, 16.0, 0.0),
                clean(self.outline_color[3], 0.0, 1.0, 0.0),
            ],
            outline_width_px: clean(self.outline_width_px, 0.0, 64.0, 0.0),
            dissolve_amount: clean(self.dissolve_amount, 0.0, 1.0, 0.0),
            dissolve_edge_width: clean(self.dissolve_edge_width, 0.0, 0.5, def.dissolve_edge_width),
            dissolve_edge_color: [
                clean(
                    self.dissolve_edge_color[0],
                    0.0,
                    16.0,
                    def.dissolve_edge_color[0],
                ),
                clean(
                    self.dissolve_edge_color[1],
                    0.0,
                    16.0,
                    def.dissolve_edge_color[1],
                ),
                clean(
                    self.dissolve_edge_color[2],
                    0.0,
                    16.0,
                    def.dissolve_edge_color[2],
                ),
            ],
            dissolve_scale: clean(self.dissolve_scale, 0.5, 256.0, def.dissolve_scale),
            desaturate: clean(self.desaturate, 0.0, 1.0, 0.0),
        }
    }

    /// Convenience builder for a solid hit-flash effect (e.g. damage flash white).
    #[must_use]
    pub fn hit_flash(color: [f32; 3], amount: f32) -> Self {
        Self {
            flash_color: color,
            flash_amount: amount,
            ..Self::default()
        }
        .sanitized()
    }

    /// Convenience builder for an atlas-safe crisp 4-neighbor pixel-art silhouette outline.
    #[must_use]
    pub fn outline(color: [f32; 4], width_px: f32) -> Self {
        Self {
            outline_color: color,
            outline_width_px: width_px,
            ..Self::default()
        }
        .sanitized()
    }

    /// Convenience builder for a procedural value-noise dissolve with glowing burn edge.
    #[must_use]
    pub fn dissolve(amount: f32, edge_width: f32, edge_color: [f32; 3], scale: f32) -> Self {
        Self {
            dissolve_amount: amount,
            dissolve_edge_width: edge_width,
            dissolve_edge_color: edge_color,
            dissolve_scale: scale,
            ..Self::default()
        }
        .sanitized()
    }

    /// Convenience builder for Rec.709 grayscale / frozen / disabled desaturation.
    #[must_use]
    pub fn grayscale(amount: f32) -> Self {
        Self {
            desaturate: amount,
            ..Self::default()
        }
        .sanitized()
    }

    /// Returns `true` when all material effects are inactive (exact identity).
    #[must_use]
    pub fn is_identity(&self) -> bool {
        let s = self.sanitized();
        s.flash_amount <= 0.0
            && (s.outline_width_px <= 0.0 || s.outline_color[3] <= 0.0)
            && s.dissolve_amount <= 0.0
            && s.desaturate <= 0.0
    }

    /// Deterministic pointer-width-independent 64-bit FNV-1a digest of these FX parameters.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, v: f32| {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000_u32
            } else {
                v.to_bits()
            };
            for b in bits.to_le_bytes() {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        for c in self.flash_color {
            mix(&mut h, c);
        }
        mix(&mut h, self.flash_amount);
        for c in self.outline_color {
            mix(&mut h, c);
        }
        mix(&mut h, self.outline_width_px);
        mix(&mut h, self.dissolve_amount);
        mix(&mut h, self.dissolve_edge_width);
        for c in self.dissolve_edge_color {
            mix(&mut h, c);
        }
        mix(&mut h, self.dissolve_scale);
        mix(&mut h, self.desaturate);
        h
    }
}

/// `v - origin` in `f64`, for positions uploaded camera-relative. Shaders then never subtract
/// two large world coordinates: Metal compiles with fast math, which may reassociate
/// `(pos - camera) + offset` into `(pos + offset) - camera` and lose everything below the `f32`
/// spacing (8 px at 100 km). Non-finite input passes through for the caller's own fallback.
fn camera_relative_px(v: f32, origin: f64) -> f32 {
    if !v.is_finite() || !origin.is_finite() {
        return v;
    }
    // Rounds a camera-relative screen-scale distance to the f32 the GPU reads, as
    // `Sprite2d::packed_gpu_pos_rel_px` does; there is no integer or length here.
    #[allow(clippy::cast_possible_truncation)]
    let rel = (f64::from(v) - origin) as f32;
    rel
}

/// One sprite draw command submitted to [`Renderer2d::render`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sprite2d {
    /// Logical texture slot handle registered via [`Renderer2d::register_rgba8_texture`].
    pub texture: TextureSlotHandle,
    /// Optional tangent-space 2D normal-map texture slot (`+X` right, `+Y` down, `+Z` out;
    /// alpha masks sprite silhouette). Automatically transforms through `flip_x`, `flip_y`, and
    /// `rotation_rad` when dynamic 2D lighting is active.
    pub normal_texture: Option<TextureSlotHandle>,
    /// Top-left position in world pixels.
    pub pos_px: [f32; 2],
    /// Drawn width & height in world pixels.
    pub size_px: [f32; 2],
    /// Normalized UV rectangle `[u0, v0, u1, v1]` (default `[0, 0, 1, 1]`).
    pub uv_rect: [f32; 4],
    /// Linear RGBA tint multiplier.
    pub tint: [f32; 4],
    /// Logical render layer.
    pub layer: Layer2d,
    /// Blend pipeline (`Opaque`, `AlphaBlend`, or `Additive`).
    pub blend: BlendMode,
    /// Painter/Y-sort coordinate (larger values draw in front within the same layer/blend).
    pub sort_y: f32,
    /// Clockwise rotation around [`Self::effective_pivot_uv`] in radians (`0.0` = axis-aligned).
    pub rotation_rad: f32,
    /// Horizontal foliage sway shear (`x' = x + sway_shear_x * y` around [`Self::effective_pivot_uv`];
    /// `0.0` = unsheared, `engine_render::sway` parity).
    pub sway_shear_x: f32,
    /// Normalized pivot `[u, v]` in unflipped sprite-frame coordinates (`[0.5, 0.5]` = center,
    /// `[0.5, 1.0]` = bottom-center foot). Automatically mirrors across `1.0 - u` / `1.0 - v`
    /// when `flip_x` / `flip_y` is enabled (`engine_render::Sprite` parity).
    pub pivot_uv: [f32; 2],
    /// Mirror texture UVs horizontally (`u0 <-> u1`).
    pub flip_x: bool,
    /// Mirror texture UVs vertically (`v0 <-> v1`).
    pub flip_y: bool,
    /// Per-sprite GPU material effects (hit-flash, pixel-art outline, burn dissolve, desaturate).
    pub fx: SpriteFx2d,
    /// Optional 8-channel hardware stencil mask test (`VisibleInsideMask` / `VisibleOutsideMask`).
    pub mask_interaction: SpriteMaskInteraction,
    /// Optional render-target pixel scissor rectangle `[x, y, width, height]` (`None` = full viewport).
    pub clip_rect_px: Option<[u32; 4]>,
    /// Optional signed 2D render layer override (`engine_core::RenderLayer` parity; overrides `layer` when `Some`).
    pub render_layer: Option<RenderLayer2d>,
    /// Optional 2.5D depth/elevation & foot-offset sorting (`engine_core::YSort` parity).
    pub ysort: Option<YSort2d>,
    /// Optional atomic multi-sprite sorting group (`engine_core::SortingGroup` parity).
    pub sorting_group: Option<SortingGroup2d>,
    /// Stable deterministic tie-breaker ID.
    pub stable_id: u64,
}

impl Sprite2d {
    /// Creates an opaque white sprite covering its full texture at `(x, y)` with `(w, h)`.
    #[must_use]
    pub fn new(texture: TextureSlotHandle, pos_px: [f32; 2], size_px: [f32; 2]) -> Self {
        Self {
            texture,
            normal_texture: None,
            pos_px,
            size_px,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: [1.0, 1.0, 1.0, 1.0],
            layer: Layer2d::ACTORS,
            blend: BlendMode::AlphaBlend,
            sort_y: pos_px[1] + size_px[1],
            rotation_rad: 0.0,
            sway_shear_x: 0.0,
            pivot_uv: [0.5, 0.5],
            flip_x: false,
            flip_y: false,
            fx: SpriteFx2d::default(),
            mask_interaction: SpriteMaskInteraction::NONE,
            clip_rect_px: None,
            render_layer: None,
            ysort: None,
            sorting_group: None,
            stable_id: 0,
        }
    }

    /// Sets normalized unflipped pivot `[u, v]` (`[0.5, 0.5]` = center, `[0.5, 1.0]` = bottom-center).
    #[must_use]
    pub const fn with_pivot_uv(mut self, pivot_uv: [f32; 2]) -> Self {
        self.pivot_uv = pivot_uv;
        self
    }

    /// Sets `pivot_uv` from a pixel offset `[px, py]` measured from the top-left of the unflipped
    /// sprite (`self.size_px`). `flip_x` / `flip_y` automatically mirror this pivot at draw/pick time.
    #[must_use]
    pub fn with_pivot_px(mut self, pivot_px: [f32; 2]) -> Self {
        let u = if self.size_px[0].is_finite() && self.size_px[0] > 0.0 && pivot_px[0].is_finite() {
            pivot_px[0] / self.size_px[0]
        } else {
            0.5
        };
        let v = if self.size_px[1].is_finite() && self.size_px[1] > 0.0 && pivot_px[1].is_finite() {
            pivot_px[1] / self.size_px[1]
        } else {
            0.5
        };
        self.pivot_uv = [u, v];
        self
    }

    /// Positions `pos_px` so the flip-mirrored pivot lands exactly at `anchor_world_px`
    /// (`engine_render::Sprite` world-anchor placement parity).
    #[must_use]
    pub fn at_pivot_world_px(mut self, anchor_world_px: [f32; 2]) -> Self {
        let [pu, pv] = self.effective_pivot_uv();
        self.pos_px = [
            anchor_world_px[0] - pu * self.size_px[0],
            anchor_world_px[1] - pv * self.size_px[1],
        ];
        self
    }

    /// Effective quad-local pivot `[u, v]` after applying `flip_x` (`1.0 - u`) and `flip_y` (`1.0 - v`).
    #[must_use]
    pub fn effective_pivot_uv(&self) -> [f32; 2] {
        let u = if self.pivot_uv[0].is_finite() {
            self.pivot_uv[0]
        } else {
            0.5
        };
        let v = if self.pivot_uv[1].is_finite() {
            self.pivot_uv[1]
        } else {
            0.5
        };
        [
            if self.flip_x { 1.0 - u } else { u },
            if self.flip_y { 1.0 - v } else { v },
        ]
    }

    /// Sets horizontal foliage sway shear (`x' = x + sway_shear_x * y` around [`Self::effective_pivot_uv`]).
    #[must_use]
    pub const fn with_sway_shear_x(mut self, sway_shear_x: f32) -> Self {
        self.sway_shear_x = sway_shear_x;
        self
    }

    /// Applies deterministic whole-texel foliage sway around [`Self::effective_pivot_uv`], keeping
    /// the pivot row pinned while displacing the top row by `sway_offset_2d(amplitude_px, anchor_x, clock)`
    /// (`engine_render::sway::sway_sprite` parity). Returns `true` when non-zero sway was applied.
    pub fn apply_foliage_sway(&mut self, amplitude_px: f32, clock: SwayClock2d) -> bool {
        if self.rotation_rad != 0.0 || !self.has_valid_draw_transform() {
            return false;
        }
        let [pu, pv] = self.effective_pivot_uv();
        let dx = sway_offset_2d_f64(
            amplitude_px,
            f64::from(self.pos_px[0]) + f64::from(pu) * f64::from(self.size_px[0]),
            clock,
        );
        let pivot_px = [pu * self.size_px[0], pv * self.size_px[1]];
        let linear = [[1.0, 0.0], [self.sway_shear_x, 1.0]];
        let Some(sheared) = apply_sway_shear_2d(linear, pivot_px, self.flip_y, dx) else {
            return false;
        };
        let zt = if clock.texel_zoom.is_finite() {
            f64::from(clock.texel_zoom.max(1.0))
        } else {
            1.0
        };
        let qx = (f64::from(self.pos_px[0]) * zt + 0.5).floor() / zt;
        if qx.is_finite() && qx.abs() <= f64::from(f32::MAX) {
            #[allow(clippy::cast_possible_truncation)]
            {
                self.pos_px[0] = qx as f32;
            }
        }
        self.sway_shear_x = sheared[1][0];
        true
    }

    /// Returns `true` when `size_px > 0.0` and `pos_px`, `size_px`, `rotation_rad`, `sway_shear_x`,
    /// and `pivot_uv` are all finite (matching the CPU rasterizer validity contract).
    #[must_use]
    pub fn has_valid_draw_transform(&self) -> bool {
        self.size_px[0].is_finite()
            && self.size_px[1].is_finite()
            && self.size_px[0] > 0.0
            && self.size_px[1] > 0.0
            && self.pos_px[0].is_finite()
            && self.pos_px[1].is_finite()
            && self.rotation_rad.is_finite()
            && self.sway_shear_x.is_finite()
            && self.pivot_uv[0].is_finite()
            && self.pivot_uv[1].is_finite()
    }

    /// Effective camera-relative `pos_size.xy` uploaded to `SpriteInstanceGpu` (exact `f64`
    /// camera-origin subtraction for `+100 km` precision) so the center-pivot WGSL shader rotates
    /// and shears around `(pos_px - cam_origin) + effective_pivot_uv() * size_px`.
    #[must_use]
    pub fn packed_gpu_pos_rel_px(&self, cam_origin_f64: [f64; 2]) -> [f32; 2] {
        let ox = if cam_origin_f64[0].is_finite() {
            cam_origin_f64[0]
        } else {
            0.0
        };
        let oy = if cam_origin_f64[1].is_finite() {
            cam_origin_f64[1]
        } else {
            0.0
        };
        let [pu, pv] = self.effective_pivot_uv();
        if !self.rotation_rad.is_finite()
            || !self.sway_shear_x.is_finite()
            || (self.rotation_rad == 0.0 && self.sway_shear_x == 0.0)
            || ((pu - 0.5).abs() <= f32::EPSILON && (pv - 0.5).abs() <= f32::EPSILON)
        {
            if ox == 0.0 && oy == 0.0 {
                return self.pos_px;
            }
            #[allow(clippy::cast_possible_truncation)]
            return [
                (f64::from(self.pos_px[0]) - ox) as f32,
                (f64::from(self.pos_px[1]) - oy) as f32,
            ];
        }
        let (s, c) = if self.rotation_rad == 0.0 {
            (0.0_f64, 1.0_f64)
        } else {
            f64::from(self.rotation_rad).sin_cos()
        };
        let (w, h) = (f64::from(self.size_px[0]), f64::from(self.size_px[1]));
        let (puf, pvf) = (f64::from(pu), f64::from(pv));
        let anchor_x = (f64::from(self.pos_px[0]) - ox) + puf * w;
        let anchor_y = (f64::from(self.pos_px[1]) - oy) + pvf * h;
        let off_y = (0.5 - pvf) * h;
        let off_x = (0.5 - puf) * w + f64::from(self.sway_shear_x) * off_y;
        let cx = anchor_x + (off_x * c - off_y * s);
        let cy = anchor_y + (off_x * s + off_y * c);
        #[allow(clippy::cast_possible_truncation)]
        {
            [(cx - 0.5 * w) as f32, (cy - 0.5 * h) as f32]
        }
    }

    /// Effective `pos_size.xy` uploaded to `SpriteInstanceGpu` at world origin `[0.0, 0.0]`.
    #[must_use]
    pub fn packed_gpu_pos_px(&self) -> [f32; 2] {
        self.packed_gpu_pos_rel_px([0.0, 0.0])
    }

    /// Assigns a signed [`RenderLayer2d`] (`engine_core::RenderLayer` parity).
    #[must_use]
    pub const fn with_render_layer(mut self, render_layer: RenderLayer2d) -> Self {
        self.render_layer = Some(render_layer);
        self
    }

    /// Assigns 2.5D [`YSort2d`] elevation, foot offset, and `z_bias` (`engine_core::YSort` parity).
    #[must_use]
    pub const fn with_ysort(mut self, ysort: YSort2d) -> Self {
        self.ysort = Some(ysort);
        self
    }

    /// Assigns an atomic [`SortingGroup2d`] (`engine_core::SortingGroup` parity).
    #[must_use]
    pub const fn with_sorting_group(mut self, group: SortingGroup2d) -> Self {
        self.sorting_group = Some(group);
        self
    }

    /// Resolved inner [`RenderLayer2d`] (`self.render_layer` if set, else `RenderLayer2d::from(self.layer)`).
    #[must_use]
    pub fn effective_inner_layer(&self) -> RenderLayer2d {
        self.render_layer
            .unwrap_or_else(|| RenderLayer2d::from(self.layer))
    }

    /// Attaches a tangent-space 2D normal-map texture slot for dynamic bump lighting.
    #[must_use]
    pub const fn with_normal_texture(mut self, normal_texture: TextureSlotHandle) -> Self {
        self.normal_texture = Some(normal_texture);
        self
    }

    /// Attaches per-sprite GPU material effects (hit-flash, outline, dissolve, desaturation).
    #[must_use]
    pub const fn with_fx(mut self, fx: SpriteFx2d) -> Self {
        self.fx = fx;
        self
    }

    /// Configures 8-channel hardware stencil mask testing (`VisibleInsideMask` / `VisibleOutsideMask`).
    #[must_use]
    pub const fn with_mask_interaction(mut self, mask_interaction: SpriteMaskInteraction) -> Self {
        self.mask_interaction = mask_interaction;
        self
    }

    /// Assigns an optional hardware scissor clip rectangle `[x, y, width, height]` in target pixels.
    #[must_use]
    pub const fn with_clip_rect(mut self, clip_rect_px: Option<[u32; 4]>) -> Self {
        self.clip_rect_px = clip_rect_px;
        self
    }
}

/// Whole-texel foliage sway clock mirroring `engine_render::sway::SwayClock`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SwayClock2d {
    /// Elapsed wind simulation time in seconds.
    pub time_secs: f32,
    /// Temporal oscillation frequency in radians/sec (default `1.3`).
    pub frequency: f32,
    /// World-X phase spatial frequency in radians/px (default `0.05`).
    pub spatial_frequency: f32,
    /// Effective texel zoom (`camera_zoom * scene_density`, clamped `>= 1.0`).
    pub texel_zoom: f32,
}

impl Default for SwayClock2d {
    fn default() -> Self {
        Self {
            time_secs: 0.0,
            frequency: 1.3,
            spatial_frequency: 0.05,
            texel_zoom: 1.0,
        }
    }
}

fn sway_offset_2d_f64(amplitude_px: f32, world_x: f64, clock: SwayClock2d) -> f32 {
    if !amplitude_px.is_finite()
        || !world_x.is_finite()
        || !clock.time_secs.is_finite()
        || !clock.frequency.is_finite()
        || !clock.spatial_frequency.is_finite()
        || !clock.texel_zoom.is_finite()
    {
        return 0.0;
    }
    let zt = f64::from(clock.texel_zoom.max(1.0));
    let t_phase =
        (f64::from(clock.time_secs) * f64::from(clock.frequency)).rem_euclid(std::f64::consts::TAU);
    let x_phase = (world_x * f64::from(clock.spatial_frequency)).rem_euclid(std::f64::consts::TAU);
    let phase = t_phase + x_phase;
    if !phase.is_finite() {
        return 0.0;
    }
    let raw_d = (f64::from(amplitude_px) * phase.sin() * zt).round() / zt;
    #[allow(clippy::cast_possible_truncation)]
    let raw = raw_d as f32;
    if raw == 0.0 || !raw.is_finite() {
        0.0
    } else {
        raw
    }
}

/// Computes the deterministic whole-texel horizontal sway offset in world pixels at `world_x`
/// (`engine_render::sway::sway_offset` parity; `0.0` on non-finite inputs).
#[must_use]
pub fn sway_offset_2d(amplitude_px: f32, world_x: f32, clock: SwayClock2d) -> f32 {
    sway_offset_2d_f64(amplitude_px, f64::from(world_x), clock)
}

/// Shears column-major `2×2` basis `linear = [x_axis, y_axis]` so frame row `0` moves `dx` world
/// pixels relative to the pivot row (`engine_render::sway::apply_sway_shear` parity).
///
/// Returns `None` when `dx == 0.0`, non-finite, `flip_y`, `pivot_px[1] <= 0.0`, or `linear` is
/// rotated, already sheared, vertically mirrored (`y_axis[1] <= 0.0`), or degenerate.
#[must_use]
pub fn apply_sway_shear_2d(
    linear: [[f32; 2]; 2],
    pivot_px: [f32; 2],
    flip_y: bool,
    dx: f32,
) -> Option<[[f32; 2]; 2]> {
    let ([ax_x, ax_y], [ay_x, ay_y]) = (linear[0], linear[1]);
    let upright = ax_y == 0.0
        && ay_x == 0.0
        && ax_x != 0.0
        && ay_y > 0.0
        && ax_x.is_finite()
        && ay_y.is_finite();
    if dx == 0.0
        || !dx.is_finite()
        || flip_y
        || !pivot_px[0].is_finite()
        || !pivot_px[1].is_finite()
        || pivot_px[1] <= 0.0
        || !upright
    {
        return None;
    }
    let new_ay_x_d = -f64::from(dx) / f64::from(pivot_px[1]);
    if !new_ay_x_d.is_finite() || new_ay_x_d.abs() > f64::from(f32::MAX) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let new_ay_x = new_ay_x_d as f32;
    new_ay_x
        .is_finite()
        .then_some([[ax_x, 0.0], [new_ay_x, ay_y]])
}

/// Strips horizontal sway shear from column-major `2×2` basis `linear = [x_axis, y_axis]`
/// (`engine_render::sway::strip_sway_shear` parity; returns `None` when rotated or non-finite).
#[must_use]
pub fn strip_sway_shear_2d(linear: [[f32; 2]; 2]) -> Option<[[f32; 2]; 2]> {
    (linear[0][1] == 0.0
        && linear[0][0] != 0.0
        && linear[1][1] > 0.0
        && linear[0][0].is_finite()
        && linear[1][0].is_finite()
        && linear[1][1].is_finite())
    .then_some([linear[0], [0.0, linear[1][1]]])
}

/// Whole-texel horizontal shift of rasterized frame row `row` relative to its unswayed column for
/// top displacement `dx_texels` and `pivot_rows` rows above the foot
/// (`engine_render::sway::sway_row_shift_texels` parity).
#[must_use]
pub fn sway_row_shift_texels_2d(row: u32, pivot_rows: u32, dx_texels: i32) -> i32 {
    let shift =
        f64::from(dx_texels) * (1.0 - (f64::from(row) + 0.5) / f64::from(pivot_rows.max(1)));
    #[allow(clippy::cast_possible_truncation)]
    {
        (shift - 0.5)
            .ceil()
            .clamp(f64::from(i32::MIN), f64::from(i32::MAX)) as i32
    }
}

pub(crate) fn collect_shared_group_anchors_raw_2d(
    items: impl Iterator<
        Item = (
            usize,
            Option<SortingGroup2d>,
            Option<YSort2d>,
            BlendMode,
            f32,
            u64,
        ),
    >,
) -> BTreeMap<u32, SortKey2d> {
    let mut best: BTreeMap<u32, ((u8, u64, u64), SortKey2d)> = BTreeMap::new();
    for (seq, group_opt, ysort_opt, blend, sort_y, stable_id) in items {
        let Some(group) = group_opt else {
            continue;
        };
        if group.group_id == 0 {
            continue;
        }
        let seq_u64 = u64::try_from(seq).unwrap_or(u64::MAX);
        let rank = if stable_id != 0 {
            (0u8, stable_id, seq_u64)
        } else {
            (1u8, seq_u64, seq_u64)
        };
        let outer = SortKey2d::from_ysort(
            group.layer,
            blend,
            Some(YSort2d {
                foot_offset_y: ysort_opt.map_or(0.0, |y| y.foot_offset_y),
                elevation: ysort_opt.map_or(0.0, |y| y.elevation),
                z_bias: group.order,
            }),
            sort_y,
            0,
            0,
        );
        match best.get_mut(&group.group_id) {
            Some((cur_rank, cur_outer)) if rank < *cur_rank => {
                *cur_rank = rank;
                *cur_outer = outer;
            }
            None => {
                best.insert(group.group_id, (rank, outer));
            }
            _ => {}
        }
    }
    best.into_iter().map(|(id, (_, k))| (id, k)).collect()
}

pub(crate) fn collect_shared_group_anchors_2d<'a>(
    items: impl Iterator<Item = (usize, &'a Sprite2d)>,
) -> BTreeMap<u32, SortKey2d> {
    collect_shared_group_anchors_raw_2d(items.map(|(seq, s)| {
        (
            seq,
            s.sorting_group,
            s.ysort,
            s.blend,
            s.sort_y,
            s.stable_id,
        )
    }))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_item_sort_key_2d(
    layer: Layer2d,
    render_layer: Option<RenderLayer2d>,
    ysort: Option<YSort2d>,
    sorting_group: Option<SortingGroup2d>,
    blend: BlendMode,
    sort_y: f32,
    stable_id: u64,
    tex_bucket: u16,
    seq: usize,
    anchors: &BTreeMap<u32, SortKey2d>,
) -> SortKey2d {
    let seq_u16 = u16::try_from(seq.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
    if sorting_group.is_none() && render_layer.is_none() && ysort.is_none() {
        return SortKey2d::new(layer, blend, sort_y, tex_bucket, seq_u16);
    }
    let inner_layer = render_layer.unwrap_or_else(|| RenderLayer2d::from(layer));
    let inner = SortKey2d::from_ysort(inner_layer, blend, ysort, sort_y, tex_bucket, seq_u16);
    let Some(group) = sorting_group else {
        return inner;
    };
    let seq_u64 = u64::try_from(seq).unwrap_or(u64::MAX);
    let token = if group.group_id != 0 {
        u64::from(group.group_id)
    } else if stable_id != 0 {
        (1u64 << 63) | stable_id
    } else {
        (3u64 << 62) | seq_u64
    };
    let member_outer = SortKey2d::from_ysort(
        group.layer,
        blend,
        Some(YSort2d {
            foot_offset_y: ysort.map_or(0.0, |y| y.foot_offset_y),
            elevation: ysort.map_or(0.0, |y| y.elevation),
            z_bias: group.order,
        }),
        sort_y,
        0,
        0,
    );
    let outer = if group.sort_at_root && group.group_id != 0 {
        anchors
            .get(&group.group_id)
            .copied()
            .unwrap_or(member_outer)
    } else {
        member_outer
    };
    SortKey2d::in_group(outer, token, inner)
}

pub(crate) fn resolve_sprite_sort_key_2d(
    s: &Sprite2d,
    seq: usize,
    anchors: &BTreeMap<u32, SortKey2d>,
) -> SortKey2d {
    let tex_bucket = u16::try_from(s.texture.index().min(u32::from(u16::MAX))).unwrap_or(u16::MAX);
    resolve_item_sort_key_2d(
        s.layer,
        s.render_layer,
        s.ysort,
        s.sorting_group,
        s.blend,
        s.sort_y,
        s.stable_id,
        tex_bucket,
        seq,
        anchors,
    )
}

/// One 2D hardware stencil mask quad submitted to [`Renderer2d::render_with_masks`].
///
/// Mask writers run before color sprites across all layers (`GROUND`, `ACTORS`, `FX`, `UI`),
/// testing raw texture alpha against `mask.clamped_alpha_cutoff()` (ignoring `sprite.tint` and
/// `sprite.mask_interaction`). When `mask.draw_sprite` is `true`, `sprite` is also queued as a
/// normal color sprite with its own `tint`, `layer`, `sort_y`, `fx`, and `mask_interaction`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteMask2d {
    /// Quad geometry, texture, UV rect, flip, rotation, scissor clip, and optional `draw_sprite` properties.
    pub sprite: Sprite2d,
    /// Stencil channel (`0..=7`), strict `alpha_cutoff`, `enabled`, and `draw_sprite` flags.
    pub mask: SpriteMask,
}

impl SpriteMask2d {
    /// Creates an enabled stencil-only mask quad on `channel` (`0..=7`) with `alpha_cutoff = 0.5`.
    #[must_use]
    pub fn new(
        texture: TextureSlotHandle,
        pos_px: [f32; 2],
        size_px: [f32; 2],
        channel: u8,
    ) -> Self {
        Self {
            sprite: Sprite2d::new(texture, pos_px, size_px),
            mask: SpriteMask::new(channel),
        }
    }

    /// Pairs an existing [`Sprite2d`] (preserving UV rect, rotation, flip, scissor, and `draw_sprite` style)
    /// with [`SpriteMask`] settings.
    #[must_use]
    pub const fn from_sprite(sprite: Sprite2d, mask: SpriteMask) -> Self {
        Self { sprite, mask }
    }

    /// Sets the strict alpha threshold (`texel.a > alpha_cutoff`).
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.mask.alpha_cutoff = alpha_cutoff;
        self
    }

    /// Controls whether `self.sprite` is also drawn into the color buffer.
    #[must_use]
    pub const fn with_draw_sprite(mut self, draw_sprite: bool) -> Self {
        self.mask.draw_sprite = draw_sprite;
        self
    }

    /// Enables or disables stencil writing for this mask.
    #[must_use]
    pub const fn with_enabled(mut self, enabled: bool) -> Self {
        self.mask.enabled = enabled;
        self
    }

    /// Assigns an optional target-pixel scissor clip rectangle `[x, y, width, height]`.
    #[must_use]
    pub const fn with_clip_rect(mut self, clip_rect_px: Option<[u32; 4]>) -> Self {
        self.sprite.clip_rect_px = clip_rect_px;
        self
    }
}

/// Generational handle referencing a 1-byte/texel `TextureFormat::R8Unorm` GPU index texture
/// registered in [`Renderer2d::register_index_texture`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndexTextureHandle2d {
    index: u32,
    generation: u32,
}

impl IndexTextureHandle2d {
    /// Sentinel invalid handle (`generation == 0`).
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            index: u32::MAX,
            generation: 0,
        }
    }

    /// Zero-based slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Non-zero slot generation (`0` = invalid).
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Returns `true` when this handle is non-sentinel (`generation != 0`).
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }
}

/// Generational handle referencing a multi-row `TextureFormat::Rgba8Unorm` GPU palette strip
/// registered in [`Renderer2d::register_palette_strip`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PaletteTextureHandle2d {
    index: u32,
    generation: u32,
}

impl PaletteTextureHandle2d {
    /// Sentinel invalid handle (`generation == 0`).
    #[must_use]
    pub const fn invalid() -> Self {
        Self {
            index: u32::MAX,
            generation: 0,
        }
    }

    /// Zero-based slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.index
    }

    /// Non-zero slot generation (`0` = invalid).
    #[must_use]
    pub const fn generation(self) -> u32 {
        self.generation
    }

    /// Returns `true` when this handle is non-sentinel (`generation != 0`).
    #[must_use]
    pub const fn is_valid(self) -> bool {
        self.generation != 0
    }
}

/// GPU-indexed 2D sprite (`TextureFormat::R8Unorm` index texture + multi-row `Rgba8Unorm` palette
/// strip) with per-instance `palette_row` instancing (`engine_render::sprite_pass` parity).
///
/// Multiple [`IndexedSprite2d`] instances sharing `(index_texture, palette)` coalesce into **1**
/// instanced draw call even when every instance selects a different `palette_row`!
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexedSprite2d {
    /// Registered `R8Unorm` index texture handle.
    pub index_texture: IndexTextureHandle2d,
    /// Registered multi-row `Rgba8Unorm` palette strip handle.
    pub palette: PaletteTextureHandle2d,
    /// Active palette row (`0..row_count`, clamped on GPU and CPU).
    pub palette_row: u16,
    /// Top-left world position in pixels.
    pub pos_px: [f32; 2],
    /// Drawn quad size `[width, height]` in world pixels.
    pub size_px: [f32; 2],
    /// Normalized `[u0, v0, u1, v1]` source rectangle inside `index_texture`.
    pub uv_rect: [f32; 4],
    /// Linear RGBA tint multiplier.
    pub tint: [f32; 4],
    /// Legacy `u8` render layer (overridden when `render_layer` or `sorting_group` is set).
    pub layer: Layer2d,
    /// Blend mode (default [`BlendMode::AlphaBlend`]).
    pub blend: BlendMode,
    /// World Y reference for painter/Y-sort ordering.
    pub sort_y: f32,
    /// Clockwise rotation in radians around `pos_px + effective_pivot_uv() * size_px`.
    pub rotation_rad: f32,
    /// Horizontal foliage sway shear (`x' = x + sway_shear_x * y` around [`Self::effective_pivot_uv`];
    /// `0.0` = unsheared, `engine_render::sway` parity).
    pub sway_shear_x: f32,
    /// Normalized quad-local rotation/anchor pivot `[u, v]` (default `[0.5, 0.5]`).
    pub pivot_uv: [f32; 2],
    /// Horizontal UV + pivot mirror.
    pub flip_x: bool,
    /// Vertical UV + pivot mirror.
    pub flip_y: bool,
    /// Per-sprite GPU material FX (hit-flash, outline, dissolve, grayscale).
    pub fx: SpriteFx2d,
    /// Hardware 8-channel stencil mask interaction.
    pub mask_interaction: SpriteMaskInteraction,
    /// Optional target-pixel scissor clip rectangle `[x, y, width, height]`.
    pub clip_rect_px: Option<[u32; 4]>,
    /// Optional signed [`RenderLayer2d`].
    pub render_layer: Option<RenderLayer2d>,
    /// Optional 2.5D [`YSort2d`] elevation, foot offset, and `z_bias`.
    pub ysort: Option<YSort2d>,
    /// Optional atomic [`SortingGroup2d`].
    pub sorting_group: Option<SortingGroup2d>,
    /// Stable tie-breaker ID for deterministic painter ordering.
    pub stable_id: u64,
}

impl IndexedSprite2d {
    /// Creates an [`IndexedSprite2d`] on [`Layer2d::ACTORS`] with [`BlendMode::AlphaBlend`].
    #[must_use]
    pub fn new(
        index_texture: IndexTextureHandle2d,
        palette: PaletteTextureHandle2d,
        palette_row: u16,
        pos_px: [f32; 2],
        size_px: [f32; 2],
    ) -> Self {
        Self {
            index_texture,
            palette,
            palette_row,
            pos_px,
            size_px,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: [1.0, 1.0, 1.0, 1.0],
            layer: Layer2d::ACTORS,
            blend: BlendMode::AlphaBlend,
            sort_y: pos_px[1] + size_px[1],
            rotation_rad: 0.0,
            sway_shear_x: 0.0,
            pivot_uv: [0.5, 0.5],
            flip_x: false,
            flip_y: false,
            fx: SpriteFx2d::default(),
            mask_interaction: SpriteMaskInteraction::NONE,
            clip_rect_px: None,
            render_layer: None,
            ysort: None,
            sorting_group: None,
            stable_id: 0,
        }
    }

    /// Sets the active palette row (`0..row_count`).
    #[must_use]
    pub const fn with_palette_row(mut self, palette_row: u16) -> Self {
        self.palette_row = palette_row;
        self
    }

    /// Sets the normalized quad-local pivot `[u, v]`.
    #[must_use]
    pub const fn with_pivot_uv(mut self, pivot_uv: [f32; 2]) -> Self {
        self.pivot_uv = pivot_uv;
        self
    }

    /// Sets the pivot from local pixel coordinates `[px, py]` relative to `size_px`.
    #[must_use]
    pub fn with_pivot_px(mut self, pivot_px: [f32; 2]) -> Self {
        let u = if self.size_px[0].is_finite() && self.size_px[0] > 0.0 && pivot_px[0].is_finite() {
            pivot_px[0] / self.size_px[0]
        } else {
            0.5
        };
        let v = if self.size_px[1].is_finite() && self.size_px[1] > 0.0 && pivot_px[1].is_finite() {
            pivot_px[1] / self.size_px[1]
        } else {
            0.5
        };
        self.pivot_uv = [u, v];
        self
    }

    /// Positions `pos_px` so the effective (flip-adjusted) pivot lands at `anchor_world_px`.
    #[must_use]
    pub fn at_pivot_world_px(mut self, anchor_world_px: [f32; 2]) -> Self {
        let [pu, pv] = self.effective_pivot_uv();
        self.pos_px = [
            anchor_world_px[0] - pu * self.size_px[0],
            anchor_world_px[1] - pv * self.size_px[1],
        ];
        self
    }

    /// Effective quad-local pivot `[u, v]` after applying `flip_x` and `flip_y`.
    #[must_use]
    pub fn effective_pivot_uv(&self) -> [f32; 2] {
        let u = if self.pivot_uv[0].is_finite() {
            self.pivot_uv[0]
        } else {
            0.5
        };
        let v = if self.pivot_uv[1].is_finite() {
            self.pivot_uv[1]
        } else {
            0.5
        };
        [
            if self.flip_x { 1.0 - u } else { u },
            if self.flip_y { 1.0 - v } else { v },
        ]
    }

    /// Sets horizontal foliage sway shear (`x' = x + sway_shear_x * y` around [`Self::effective_pivot_uv`]).
    #[must_use]
    pub const fn with_sway_shear_x(mut self, sway_shear_x: f32) -> Self {
        self.sway_shear_x = sway_shear_x;
        self
    }

    /// Applies deterministic whole-texel foliage sway around [`Self::effective_pivot_uv`], keeping
    /// the pivot row pinned while displacing the top row by `sway_offset_2d(amplitude_px, anchor_x, clock)`
    /// (`engine_render::sway::sway_sprite` parity). Returns `true` when non-zero sway was applied.
    pub fn apply_foliage_sway(&mut self, amplitude_px: f32, clock: SwayClock2d) -> bool {
        if self.rotation_rad != 0.0 || !self.has_valid_draw_transform() {
            return false;
        }
        let [pu, pv] = self.effective_pivot_uv();
        let dx = sway_offset_2d_f64(
            amplitude_px,
            f64::from(self.pos_px[0]) + f64::from(pu) * f64::from(self.size_px[0]),
            clock,
        );
        let pivot_px = [pu * self.size_px[0], pv * self.size_px[1]];
        let linear = [[1.0, 0.0], [self.sway_shear_x, 1.0]];
        let Some(sheared) = apply_sway_shear_2d(linear, pivot_px, self.flip_y, dx) else {
            return false;
        };
        let zt = if clock.texel_zoom.is_finite() {
            f64::from(clock.texel_zoom.max(1.0))
        } else {
            1.0
        };
        let qx = (f64::from(self.pos_px[0]) * zt + 0.5).floor() / zt;
        if qx.is_finite() && qx.abs() <= f64::from(f32::MAX) {
            #[allow(clippy::cast_possible_truncation)]
            {
                self.pos_px[0] = qx as f32;
            }
        }
        self.sway_shear_x = sheared[1][0];
        true
    }

    /// Returns `true` when `size_px > 0.0` and `pos_px`, `size_px`, `rotation_rad`, `sway_shear_x`,
    /// and `pivot_uv` are all finite (matching the CPU rasterizer validity contract).
    #[must_use]
    pub fn has_valid_draw_transform(&self) -> bool {
        self.size_px[0].is_finite()
            && self.size_px[1].is_finite()
            && self.size_px[0] > 0.0
            && self.size_px[1] > 0.0
            && self.pos_px[0].is_finite()
            && self.pos_px[1].is_finite()
            && self.rotation_rad.is_finite()
            && self.sway_shear_x.is_finite()
            && self.pivot_uv[0].is_finite()
            && self.pivot_uv[1].is_finite()
    }

    /// Effective camera-relative `pos_size.xy` uploaded to `SpriteInstanceGpu` for arbitrary pivot rotation and sway shear.
    #[must_use]
    pub fn packed_gpu_pos_rel_px(&self, cam_origin_f64: [f64; 2]) -> [f32; 2] {
        let ox = if cam_origin_f64[0].is_finite() {
            cam_origin_f64[0]
        } else {
            0.0
        };
        let oy = if cam_origin_f64[1].is_finite() {
            cam_origin_f64[1]
        } else {
            0.0
        };
        let [pu, pv] = self.effective_pivot_uv();
        if !self.rotation_rad.is_finite()
            || !self.sway_shear_x.is_finite()
            || (self.rotation_rad == 0.0 && self.sway_shear_x == 0.0)
            || ((pu - 0.5).abs() <= f32::EPSILON && (pv - 0.5).abs() <= f32::EPSILON)
        {
            if ox == 0.0 && oy == 0.0 {
                return self.pos_px;
            }
            #[allow(clippy::cast_possible_truncation)]
            return [
                (f64::from(self.pos_px[0]) - ox) as f32,
                (f64::from(self.pos_px[1]) - oy) as f32,
            ];
        }
        let (s, c) = if self.rotation_rad == 0.0 {
            (0.0_f64, 1.0_f64)
        } else {
            f64::from(self.rotation_rad).sin_cos()
        };
        let (w, h) = (f64::from(self.size_px[0]), f64::from(self.size_px[1]));
        let (puf, pvf) = (f64::from(pu), f64::from(pv));
        let anchor_x = (f64::from(self.pos_px[0]) - ox) + puf * w;
        let anchor_y = (f64::from(self.pos_px[1]) - oy) + pvf * h;
        let off_y = (0.5 - pvf) * h;
        let off_x = (0.5 - puf) * w + f64::from(self.sway_shear_x) * off_y;
        let cx = anchor_x + (off_x * c - off_y * s);
        let cy = anchor_y + (off_x * s + off_y * c);
        #[allow(clippy::cast_possible_truncation)]
        {
            [(cx - 0.5 * w) as f32, (cy - 0.5 * h) as f32]
        }
    }

    /// Effective `pos_size.xy` uploaded to `SpriteInstanceGpu` at world origin `[0.0, 0.0]`.
    #[must_use]
    pub fn packed_gpu_pos_px(&self) -> [f32; 2] {
        self.packed_gpu_pos_rel_px([0.0, 0.0])
    }

    /// Assigns a signed [`RenderLayer2d`].
    #[must_use]
    pub const fn with_render_layer(mut self, render_layer: RenderLayer2d) -> Self {
        self.render_layer = Some(render_layer);
        self
    }

    /// Assigns 2.5D [`YSort2d`] parameters.
    #[must_use]
    pub const fn with_ysort(mut self, ysort: YSort2d) -> Self {
        self.ysort = Some(ysort);
        self
    }

    /// Assigns an atomic [`SortingGroup2d`].
    #[must_use]
    pub const fn with_sorting_group(mut self, group: SortingGroup2d) -> Self {
        self.sorting_group = Some(group);
        self
    }

    /// Attaches per-sprite GPU material FX.
    #[must_use]
    pub const fn with_fx(mut self, fx: SpriteFx2d) -> Self {
        self.fx = fx;
        self
    }

    /// Configures 8-channel hardware stencil mask testing.
    #[must_use]
    pub const fn with_mask_interaction(mut self, mask_interaction: SpriteMaskInteraction) -> Self {
        self.mask_interaction = mask_interaction;
        self
    }

    /// Assigns an optional target-pixel scissor clip rectangle `[x, y, width, height]`.
    #[must_use]
    pub const fn with_clip_rect(mut self, clip_rect_px: Option<[u32; 4]>) -> Self {
        self.clip_rect_px = clip_rect_px;
        self
    }
}

/// Hardware stencil mask quad backed by an [`IndexedSprite2d`] (evaluates palette slot alpha
/// `lookup_palette_texel(uv, palette_row).a > mask.clamped_alpha_cutoff()`, matching `fs_mask_palette`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexedSpriteMask2d {
    /// Indexed quad geometry, `R8Unorm` texture, `PaletteStrip2d`, `palette_row`, and optional `draw_sprite` style.
    pub sprite: IndexedSprite2d,
    /// Stencil channel (`0..=7`), strict `alpha_cutoff`, `enabled`, and `draw_sprite` flags.
    pub mask: SpriteMask,
}

impl IndexedSpriteMask2d {
    /// Pairs an [`IndexedSprite2d`] with [`SpriteMask`] stencil-writer settings.
    #[must_use]
    pub const fn from_sprite(sprite: IndexedSprite2d, mask: SpriteMask) -> Self {
        Self { sprite, mask }
    }
}

/// GPU per-instance sprite payload (`128` bytes, vertex step mode = `Instance`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct SpriteInstanceGpu {
    pos_size: [f32; 4],
    uv_rect: [f32; 4],
    tint: [f32; 4],
    tex_index: u32,
    rot_cos: f32,
    rot_sin: f32,
    shear_x: f32,
    /// `[flash_r, flash_g, flash_b, flash_amount]`
    fx_flash: [f32; 4],
    /// `[outline_r, outline_g, outline_b, outline_a]`
    fx_outline: [f32; 4],
    /// `[dissolve_burn_r, dissolve_burn_g, dissolve_burn_b, desaturate]`
    fx_dissolve_color_desat: [f32; 4],
    /// `[outline_width_px, dissolve_amount, dissolve_edge_width, dissolve_scale]`
    fx_params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<SpriteInstanceGpu>() == 128);
};

/// Configuration for creating a [`Renderer2d`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Renderer2dConfig {
    /// Logical 2D render target width in pixels.
    pub width: u32,
    /// Logical 2D render target height in pixels.
    pub height: u32,
    /// Clear color for the scene target.
    pub clear_rgba8: [u8; 4],
    /// Optional explicit texture-table lowering override (defaults to `gpu.capabilities().resource_table_mode`).
    pub force_table_mode: Option<ResourceTableMode>,
    /// Whether to register the removable [`DynamicLighting2dFeature`] at startup.
    pub include_lighting_feature: bool,
    /// Maximum sprites per frame buffered in the dynamic instance ring.
    pub max_sprites_per_frame: u32,
}

impl Default for Renderer2dConfig {
    fn default() -> Self {
        Self {
            width: 160,
            height: 90,
            clear_rgba8: [16, 22, 34, 255],
            force_table_mode: None,
            include_lighting_feature: true,
            max_sprites_per_frame: 4096,
        }
    }
}

/// Per-frame telemetry returned by [`Renderer2d::render`] and [`Renderer2d::render_with_shapes`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FrameStats2d {
    /// Total sprites submitted this frame.
    pub sprite_count: u32,
    /// Number of instanced sprite draw calls issued across the 2D passes.
    pub sprite_draw_calls: u32,
    /// Total GPU-indexed (`R8Unorm` + `PaletteStrip2d`) sprites submitted this frame (`0` when unused).
    #[serde(default)]
    pub indexed_sprite_count: u32,
    /// Number of instanced GPU-indexed sprite draw calls issued across the 2D passes (`0` when unused).
    #[serde(default)]
    pub indexed_sprite_draw_calls: u32,
    /// Total 2D SDF vector shapes submitted this frame.
    pub shape_count: u32,
    /// Number of instanced SDF vector shape draw calls issued across the 2D passes.
    pub shape_draw_calls: u32,
    /// Total GPU SDF vector text glyphs submitted this frame.
    pub sdf_glyph_count: u32,
    /// Number of instanced SDF vector text draw calls issued across the 2D passes.
    pub sdf_glyph_draw_calls: u32,
    /// Total reflective 2D water regions rendered this frame.
    pub water_region_count: u32,
    /// Total screen-space 2D refraction / distortion lenses rendered this frame.
    pub distortion_count: u32,
    /// Total 2D triangle meshes (including ribbon trails & lightning arcs) rendered this frame.
    pub mesh_count: u32,
    /// Total 2D mesh triangles submitted this frame.
    pub mesh_triangle_count: u32,
    /// Number of hardware scissor-rectangle transitions issued across world & UI passes (`0` when unclipped).
    pub scissor_changes: u32,
    /// Number of active hardware stencil mask quads written this frame (`0` when unused).
    #[serde(default)]
    pub mask_count: u32,
    /// Number of instanced stencil mask-writer draw calls issued this frame (`0` when unused).
    #[serde(default)]
    pub mask_draw_calls: u32,
    /// Bitmask (`bit ch` for `ch in 0..=7`) of hardware stencil channels populated this frame (`0` = zero-cost bypass).
    #[serde(default)]
    pub active_mask_channels: u8,
    /// Active texture-table physical lowering.
    pub table_mode: ResourceTableMode,
    /// Whether the removable 2D lighting feature executed this frame.
    pub lighting_active: bool,
    /// Whether lighting used the `Tier1+` GPU compute+storage path (`false` = `Tier0` CPU+uniform fallback).
    pub used_compute_lighting: bool,
    /// Whether the 2D post-FX bloom/color-grading pass executed this frame.
    pub postfx_active: bool,
    /// Whether the lazy 2D visibility & Fog-of-War shroud pass executed this frame.
    pub fog_of_war_active: bool,
    /// Whether the lazy GPU 2D weather / mist / volumetric light shaft pass executed this frame.
    pub weather_active: bool,
    /// Whether the lazy `R8Unorm` `Max`-blend 2D cast/contact shadow pass executed this frame.
    #[serde(default)]
    pub shadow_active: bool,
    /// Total 2D shadow mask quads (cast silhouettes + contact-ellipse rows) rendered this frame (`0` when unused).
    #[serde(default)]
    pub shadow_quad_count: u32,
    /// Number of instanced draw calls issued in `"shadow_mask_2d"` (`0` when unused).
    #[serde(default)]
    pub shadow_draw_calls: u32,
    /// Whether the lazy arbitrary-`N` (`2..=45`) dual-LUT color-grading pass executed this frame.
    #[serde(default)]
    pub grade_active: bool,
    /// Whether the lazy 2D world-locked drifting fog pass executed this frame (`false` when unused).
    #[serde(default)]
    pub fog_active: bool,
    /// Whether the lazy 2D rectangular edge vignette pass executed this frame (`false` when unused).
    #[serde(default)]
    pub vignette_active: bool,
    /// Whether the lazy 2D screen transition pass (`Fade`, `Wipe`, `Mosaic`, `Flash`) executed this frame.
    #[serde(default)]
    pub transition_active: bool,
    /// Number of 2.5D `(X, Y, H)` [`ObliqueMesh2d`] instances drawn (`0` when unused).
    #[serde(default)]
    pub oblique_mesh_count: u32,
    /// Total 2.5D `(X, Y, H)` [`ObliqueMesh2d`] triangles drawn (`0` when unused).
    #[serde(default)]
    pub oblique_triangle_count: u32,
}

struct CoreSprites2dFeature;

impl RenderFeature for CoreSprites2dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "core_sprites_2d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: false,
            fallback_description: "core 2D sprite batching runs on every tier".to_owned(),
            declared_targets: vec![DeclaredTarget {
                name: "scene_color".to_owned(),
                format: TextureFormat::Rgba8Unorm,
                external: false,
            }],
            declared_passes: vec![DeclaredPass {
                name: "sprites_2d".to_owned(),
                kind: PassKind::Render,
                required_tier: GpuTier::Tier0WebGl2Compat,
                outputs: vec!["scene_color".to_owned()],
                ..DeclaredPass::default()
            }],
            ..FeatureManifest::default()
        }
    }
}

impl FrameStats2d {
    /// Total GPU draw calls issued across all active 2D passes in this frame.
    #[must_use]
    pub const fn total_draw_calls(&self) -> u32 {
        self.sprite_draw_calls
            .saturating_add(self.indexed_sprite_draw_calls)
            .saturating_add(self.shape_draw_calls)
            .saturating_add(self.sdf_glyph_draw_calls)
            .saturating_add(self.mask_draw_calls)
            .saturating_add(self.shadow_draw_calls)
            .saturating_add(self.water_region_count)
            .saturating_add(self.distortion_count)
            .saturating_add(self.mesh_count)
            .saturating_add(self.oblique_mesh_count)
            .saturating_add(self.lighting_active as u32)
            .saturating_add(self.postfx_active as u32)
            .saturating_add(self.fog_of_war_active as u32)
            .saturating_add(self.weather_active as u32)
            .saturating_add(self.grade_active as u32)
            .saturating_add((self.fog_active || self.vignette_active) as u32)
            .saturating_add(self.transition_active as u32)
    }
}

/// WebGL2 / WebGPU portable sprite shader (`CompatBatched` & `WebGpuBounded`) with per-sprite
/// GPU material FX (hit-flash, atlas-safe 4-neighbor pixel-art outline, burn dissolve, desaturate).
pub const SPRITE_BOUNDED_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var sprite_tex: texture_2d<f32>;
@group(1) @binding(1) var sprite_samp: sampler;

struct InstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) tex_index: u32,
    @location(4) rot_cos_sin_shear: vec3<f32>,
    @location(5) fx_flash: vec4<f32>,
    @location(6) fx_outline: vec4<f32>,
    @location(7) fx_dissolve_color_desat: vec4<f32>,
    @location(8) fx_params: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) uv_bounds: vec4<f32>,
    @location(4) uv_step_outline_desat: vec4<f32>,
    @location(5) fx_flash: vec4<f32>,
    @location(6) fx_outline: vec4<f32>,
    @location(7) fx_dissolve: vec4<f32>,
    @location(8) fx_dissolve_params: vec2<f32>,
};

fn hash21_2d(p_in: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p_in.x, p_in.y, p_in.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21_2d(i);
    let b = hash21_2d(i + vec2<f32>(1.0, 0.0));
    let c = hash21_2d(i + vec2<f32>(0.0, 1.0));
    let d = hash21_2d(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sample_alpha_clamped(uv: vec2<f32>, bounds: vec4<f32>) -> f32 {
    let clamped = clamp(uv, bounds.xy, bounds.zw);
    let a = textureSampleLevel(sprite_tex, sprite_samp, clamped, 0.0).a;
    let inside = uv.x >= bounds.x && uv.x <= bounds.z && uv.y >= bounds.y && uv.y <= bounds.w;
    return select(0.0, a, inside);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let local = (corner - vec2<f32>(0.5, 0.5)) * inst.pos_size.zw;
    let c = inst.rot_cos_sin_shear.x;
    let s = inst.rot_cos_sin_shear.y;
    let lx = local.x + local.y * inst.rot_cos_sin_shear.z;
    let rotated = vec2<f32>(lx * c - local.y * s, lx * s + local.y * c);
    let rel_px = inst.pos_size.xy + inst.pos_size.zw * 0.5 + rotated;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    let uv_min = min(inst.uv_rect.xy, inst.uv_rect.zw);
    let uv_max = max(inst.uv_rect.xy, inst.uv_rect.zw);
    let uv_span = uv_max - uv_min;
    let out_w = max(inst.fx_params.x, 0.0);
    let du = out_w * uv_span.x / max(inst.pos_size.z, 1.0);
    let dv = out_w * uv_span.y / max(inst.pos_size.w, 1.0);

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner);
    out.local_uv = corner;
    out.tint = inst.tint;
    out.uv_bounds = vec4<f32>(uv_min, uv_max);
    out.uv_step_outline_desat = vec4<f32>(du, dv, out_w, inst.fx_dissolve_color_desat.w);
    out.fx_flash = inst.fx_flash;
    out.fx_outline = inst.fx_outline;
    out.fx_dissolve = vec4<f32>(inst.fx_dissolve_color_desat.xyz, inst.fx_params.y);
    out.fx_dissolve_params = inst.fx_params.zw;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = textureSampleLevel(sprite_tex, sprite_samp, in.uv, 0.0);
    let step_uv = in.uv_step_outline_desat.xy;
    let a_l = sample_alpha_clamped(in.uv - vec2<f32>(step_uv.x, 0.0), in.uv_bounds);
    let a_r = sample_alpha_clamped(in.uv + vec2<f32>(step_uv.x, 0.0), in.uv_bounds);
    let a_u = sample_alpha_clamped(in.uv - vec2<f32>(0.0, step_uv.y), in.uv_bounds);
    let a_d = sample_alpha_clamped(in.uv + vec2<f32>(0.0, step_uv.y), in.uv_bounds);

    var col = texel * in.tint;

    let dissolve_amt = clamp(in.fx_dissolve.w, 0.0, 1.0);
    var noise_val: f32 = 1.0;
    if (dissolve_amt > 0.0001) {
        let freq = max(in.fx_dissolve_params.y, 0.5);
        noise_val = value_noise_2d(in.local_uv * freq) * 0.72
            + value_noise_2d(in.local_uv * (freq * 2.13) + vec2<f32>(11.7, 5.3)) * 0.28;
        if (dissolve_amt >= 0.999 || noise_val < dissolve_amt) {
            col.a = 0.0;
        } else if (col.a > 0.01 && noise_val < dissolve_amt + max(in.fx_dissolve_params.x, 0.0)) {
            col = vec4<f32>(in.fx_dissolve.xyz, col.a);
        }
    }

    let outline_w = in.uv_step_outline_desat.z;
    if (outline_w > 0.001 && in.fx_outline.a > 0.001 && col.a <= 0.1 && dissolve_amt < 0.999) {
        let nmax = max(max(a_l, a_r), max(a_u, a_d));
        if (nmax > 0.1 && (dissolve_amt <= 0.0001 || noise_val >= dissolve_amt)) {
            col = vec4<f32>(in.fx_outline.rgb, in.fx_outline.a * in.tint.a);
        }
    }

    let desat = clamp(in.uv_step_outline_desat.w, 0.0, 1.0);
    if (desat > 0.0001) {
        let luma = dot(col.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        col = vec4<f32>(mix(col.rgb, vec3<f32>(luma), desat), col.a);
    }

    let flash_amt = clamp(in.fx_flash.w, 0.0, 1.0);
    if (flash_amt > 0.0001) {
        col = vec4<f32>(mix(col.rgb, in.fx_flash.rgb, flash_amt), col.a);
    }

    return col;
}

@fragment
fn fs_mask(in: VsOut) -> @location(0) vec4<f32> {
    let alpha = textureSampleLevel(sprite_tex, sprite_samp, in.uv, 0.0).a;
    if (alpha <= in.tint.a) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
"#;

/// WebGL2 (`GLSL ES 3.00`) and WebGPU portable GPU-indexed sprite shader (`R8Unorm` index texture +
/// multi-row `Rgba8Unorm` palette strip + per-instance `palette_row` instancing + full `SpriteFx2d`
/// & stencil mask `fs_mask` support).
pub const INDEXED_SPRITE_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var index_tex: texture_2d<f32>;
@group(1) @binding(1) var index_samp: sampler;
@group(1) @binding(2) var palette_tex: texture_2d<f32>;

struct InstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) palette_row: u32,
    @location(4) rot_cos_sin_shear: vec3<f32>,
    @location(5) fx_flash: vec4<f32>,
    @location(6) fx_outline: vec4<f32>,
    @location(7) fx_dissolve_color_desat: vec4<f32>,
    @location(8) fx_params: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) uv_bounds: vec4<f32>,
    @location(4) uv_step_outline_desat: vec4<f32>,
    @location(5) fx_flash: vec4<f32>,
    @location(6) fx_outline: vec4<f32>,
    @location(7) fx_dissolve: vec4<f32>,
    @location(8) fx_dissolve_params: vec2<f32>,
    @location(9) palette_row: f32,
};

fn hash21_2d(p_in: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p_in.x, p_in.y, p_in.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21_2d(i);
    let b = hash21_2d(i + vec2<f32>(1.0, 0.0));
    let c = hash21_2d(i + vec2<f32>(0.0, 1.0));
    let d = hash21_2d(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn lookup_palette_texel(uv: vec2<f32>, row_f: f32) -> vec4<f32> {
    let raw_r = textureSampleLevel(index_tex, index_samp, uv, 0.0).r;
    let pal_size = vec2<i32>(textureDimensions(palette_tex));
    let slot = clamp(i32(round(raw_r * 255.0)), 0, pal_size.x - 1);
    let row = clamp(i32(round(row_f)), 0, pal_size.y - 1);
    return textureLoad(palette_tex, vec2<i32>(slot, row), 0);
}

fn sample_alpha_clamped(uv: vec2<f32>, bounds: vec4<f32>, row_f: f32) -> f32 {
    let clamped = clamp(uv, bounds.xy, bounds.zw);
    let a = lookup_palette_texel(clamped, row_f).a;
    let inside = uv.x >= bounds.x && uv.x <= bounds.z && uv.y >= bounds.y && uv.y <= bounds.w;
    return select(0.0, a, inside);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let local = (corner - vec2<f32>(0.5, 0.5)) * inst.pos_size.zw;
    let c = inst.rot_cos_sin_shear.x;
    let s = inst.rot_cos_sin_shear.y;
    let lx = local.x + local.y * inst.rot_cos_sin_shear.z;
    let rotated = vec2<f32>(lx * c - local.y * s, lx * s + local.y * c);
    let rel_px = inst.pos_size.xy + inst.pos_size.zw * 0.5 + rotated;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    let uv_min = min(inst.uv_rect.xy, inst.uv_rect.zw);
    let uv_max = max(inst.uv_rect.xy, inst.uv_rect.zw);
    let uv_span = uv_max - uv_min;
    let out_w = max(inst.fx_params.x, 0.0);
    let du = out_w * uv_span.x / max(inst.pos_size.z, 1.0);
    let dv = out_w * uv_span.y / max(inst.pos_size.w, 1.0);

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner);
    out.local_uv = corner;
    out.tint = inst.tint;
    out.uv_bounds = vec4<f32>(uv_min, uv_max);
    out.uv_step_outline_desat = vec4<f32>(du, dv, out_w, inst.fx_dissolve_color_desat.w);
    out.fx_flash = inst.fx_flash;
    out.fx_outline = inst.fx_outline;
    out.fx_dissolve = vec4<f32>(inst.fx_dissolve_color_desat.xyz, inst.fx_params.y);
    out.fx_dissolve_params = inst.fx_params.zw;
    out.palette_row = f32(inst.palette_row);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = lookup_palette_texel(in.uv, in.palette_row);
    let step_uv = in.uv_step_outline_desat.xy;
    let a_l = sample_alpha_clamped(in.uv - vec2<f32>(step_uv.x, 0.0), in.uv_bounds, in.palette_row);
    let a_r = sample_alpha_clamped(in.uv + vec2<f32>(step_uv.x, 0.0), in.uv_bounds, in.palette_row);
    let a_u = sample_alpha_clamped(in.uv - vec2<f32>(0.0, step_uv.y), in.uv_bounds, in.palette_row);
    let a_d = sample_alpha_clamped(in.uv + vec2<f32>(0.0, step_uv.y), in.uv_bounds, in.palette_row);

    var col = texel * in.tint;

    let dissolve_amt = clamp(in.fx_dissolve.w, 0.0, 1.0);
    var noise_val: f32 = 1.0;
    if (dissolve_amt > 0.0001) {
        let freq = max(in.fx_dissolve_params.y, 0.5);
        noise_val = value_noise_2d(in.local_uv * freq) * 0.72
            + value_noise_2d(in.local_uv * (freq * 2.13) + vec2<f32>(11.7, 5.3)) * 0.28;
        if (dissolve_amt >= 0.999 || noise_val < dissolve_amt) {
            col.a = 0.0;
        } else if (col.a > 0.01 && noise_val < dissolve_amt + max(in.fx_dissolve_params.x, 0.0)) {
            col = vec4<f32>(in.fx_dissolve.xyz, col.a);
        }
    }

    let outline_w = in.uv_step_outline_desat.z;
    if (outline_w > 0.001 && in.fx_outline.a > 0.001 && col.a <= 0.1 && dissolve_amt < 0.999) {
        let nmax = max(max(a_l, a_r), max(a_u, a_d));
        if (nmax > 0.1 && (dissolve_amt <= 0.0001 || noise_val >= dissolve_amt)) {
            col = vec4<f32>(in.fx_outline.rgb, in.fx_outline.a * in.tint.a);
        }
    }

    let desat = clamp(in.uv_step_outline_desat.w, 0.0, 1.0);
    if (desat > 0.0001) {
        let luma = dot(col.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        col = vec4<f32>(mix(col.rgb, vec3<f32>(luma), desat), col.a);
    }

    let flash_amt = clamp(in.fx_flash.w, 0.0, 1.0);
    if (flash_amt > 0.0001) {
        col = vec4<f32>(mix(col.rgb, in.fx_flash.rgb, flash_amt), col.a);
    }

    if (col.a <= 0.0) {
        discard;
    }
    return col;
}

@fragment
fn fs_mask(in: VsOut) -> @location(0) vec4<f32> {
    let alpha = lookup_palette_texel(in.uv, in.palette_row).a;
    if (alpha <= in.tint.a) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
"#;

/// Native modern sprite shader (`Tier3NativeModern` `NativeBindingArray` single-draw-call batching!)
/// with per-sprite GPU material FX (hit-flash, atlas-safe pixel-art outline, burn dissolve, desaturate).
pub const SPRITE_BINDING_ARRAY_WGSL: &str = r#"
enable wgpu_binding_array;

struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var sprite_textures: binding_array<texture_2d<f32>, 32>;
@group(1) @binding(1) var sprite_samp: sampler;

struct InstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) tex_index: u32,
    @location(4) rot_cos_sin_shear: vec3<f32>,
    @location(5) fx_flash: vec4<f32>,
    @location(6) fx_outline: vec4<f32>,
    @location(7) fx_dissolve_color_desat: vec4<f32>,
    @location(8) fx_params: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) local_uv: vec2<f32>,
    @location(2) tint: vec4<f32>,
    @location(3) uv_bounds: vec4<f32>,
    @location(4) uv_step_outline_desat: vec4<f32>,
    @location(5) fx_flash: vec4<f32>,
    @location(6) fx_outline: vec4<f32>,
    @location(7) fx_dissolve: vec4<f32>,
    @location(8) fx_dissolve_params: vec2<f32>,
    @location(9) @interpolate(flat) tex_index: u32,
};

fn hash21_2d(p_in: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p_in.x, p_in.y, p_in.x) * 0.1031);
    p3 = p3 + vec3<f32>(dot(p3, p3.yzx + vec3<f32>(33.33)));
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise_2d(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (vec2<f32>(3.0) - 2.0 * f);
    let a = hash21_2d(i);
    let b = hash21_2d(i + vec2<f32>(1.0, 0.0));
    let c = hash21_2d(i + vec2<f32>(0.0, 1.0));
    let d = hash21_2d(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn sample_alpha_clamped_idx(tex_idx: u32, uv: vec2<f32>, bounds: vec4<f32>) -> f32 {
    let clamped = clamp(uv, bounds.xy, bounds.zw);
    let a = textureSampleLevel(sprite_textures[tex_idx], sprite_samp, clamped, 0.0).a;
    let inside = uv.x >= bounds.x && uv.x <= bounds.z && uv.y >= bounds.y && uv.y <= bounds.w;
    return select(0.0, a, inside);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let local = (corner - vec2<f32>(0.5, 0.5)) * inst.pos_size.zw;
    let c = inst.rot_cos_sin_shear.x;
    let s = inst.rot_cos_sin_shear.y;
    let lx = local.x + local.y * inst.rot_cos_sin_shear.z;
    let rotated = vec2<f32>(lx * c - local.y * s, lx * s + local.y * c);
    let rel_px = inst.pos_size.xy + inst.pos_size.zw * 0.5 + rotated;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    let uv_min = min(inst.uv_rect.xy, inst.uv_rect.zw);
    let uv_max = max(inst.uv_rect.xy, inst.uv_rect.zw);
    let uv_span = uv_max - uv_min;
    let out_w = max(inst.fx_params.x, 0.0);
    let du = out_w * uv_span.x / max(inst.pos_size.z, 1.0);
    let dv = out_w * uv_span.y / max(inst.pos_size.w, 1.0);

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner);
    out.local_uv = corner;
    out.tint = inst.tint;
    out.uv_bounds = vec4<f32>(uv_min, uv_max);
    out.uv_step_outline_desat = vec4<f32>(du, dv, out_w, inst.fx_dissolve_color_desat.w);
    out.fx_flash = inst.fx_flash;
    out.fx_outline = inst.fx_outline;
    out.fx_dissolve = vec4<f32>(inst.fx_dissolve_color_desat.xyz, inst.fx_params.y);
    out.fx_dissolve_params = inst.fx_params.zw;
    out.tex_index = inst.tex_index;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = textureSampleLevel(sprite_textures[in.tex_index], sprite_samp, in.uv, 0.0);
    let step_uv = in.uv_step_outline_desat.xy;
    let a_l = sample_alpha_clamped_idx(in.tex_index, in.uv - vec2<f32>(step_uv.x, 0.0), in.uv_bounds);
    let a_r = sample_alpha_clamped_idx(in.tex_index, in.uv + vec2<f32>(step_uv.x, 0.0), in.uv_bounds);
    let a_u = sample_alpha_clamped_idx(in.tex_index, in.uv - vec2<f32>(0.0, step_uv.y), in.uv_bounds);
    let a_d = sample_alpha_clamped_idx(in.tex_index, in.uv + vec2<f32>(0.0, step_uv.y), in.uv_bounds);

    var col = texel * in.tint;

    let dissolve_amt = clamp(in.fx_dissolve.w, 0.0, 1.0);
    var noise_val: f32 = 1.0;
    if (dissolve_amt > 0.0001) {
        let freq = max(in.fx_dissolve_params.y, 0.5);
        noise_val = value_noise_2d(in.local_uv * freq) * 0.72
            + value_noise_2d(in.local_uv * (freq * 2.13) + vec2<f32>(11.7, 5.3)) * 0.28;
        if (dissolve_amt >= 0.999 || noise_val < dissolve_amt) {
            col.a = 0.0;
        } else if (col.a > 0.01 && noise_val < dissolve_amt + max(in.fx_dissolve_params.x, 0.0)) {
            col = vec4<f32>(in.fx_dissolve.xyz, col.a);
        }
    }

    let outline_w = in.uv_step_outline_desat.z;
    if (outline_w > 0.001 && in.fx_outline.a > 0.001 && col.a <= 0.1 && dissolve_amt < 0.999) {
        let nmax = max(max(a_l, a_r), max(a_u, a_d));
        if (nmax > 0.1 && (dissolve_amt <= 0.0001 || noise_val >= dissolve_amt)) {
            col = vec4<f32>(in.fx_outline.rgb, in.fx_outline.a * in.tint.a);
        }
    }

    let desat = clamp(in.uv_step_outline_desat.w, 0.0, 1.0);
    if (desat > 0.0001) {
        let luma = dot(col.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        col = vec4<f32>(mix(col.rgb, vec3<f32>(luma), desat), col.a);
    }

    let flash_amt = clamp(in.fx_flash.w, 0.0, 1.0);
    if (flash_amt > 0.0001) {
        col = vec4<f32>(mix(col.rgb, in.fx_flash.rgb, flash_amt), col.a);
    }

    return col;
}

@fragment
fn fs_mask(in: VsOut) -> @location(0) vec4<f32> {
    let alpha = textureSampleLevel(sprite_textures[in.tex_index], sprite_samp, in.uv, 0.0).a;
    if (alpha <= in.tint.a) {
        discard;
    }
    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
"#;

/// WebGL2 / WebGPU portable tangent-space 2D sprite normal-map shader (`CompatBatched` & `WebGpuBounded`).
///
/// Transforms tangent normals through per-sprite horizontal/vertical mirror flips (`in.tint.xy`)
/// and clockwise world rotation (`in.tint.zw = (cos, sin)`).
pub const SPRITE_NORMAL_BOUNDED_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var sprite_tex: texture_2d<f32>;
@group(1) @binding(1) var sprite_samp: sampler;

struct InstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) flip_rot: vec4<f32>,
    @location(3) tex_index: u32,
    @location(4) rot_cos_sin_shear: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) flip_rot: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let local = (corner - vec2<f32>(0.5, 0.5)) * inst.pos_size.zw;
    let c = inst.rot_cos_sin_shear.x;
    let s = inst.rot_cos_sin_shear.y;
    let lx = local.x + local.y * inst.rot_cos_sin_shear.z;
    let rotated = vec2<f32>(lx * c - local.y * s, lx * s + local.y * c);
    let rel_px = inst.pos_size.xy + inst.pos_size.zw * 0.5 + rotated;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner);
    out.flip_rot = inst.flip_rot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = textureSample(sprite_tex, sprite_samp, in.uv);
    if (texel.a <= 0.01) {
        discard;
    }
    var n = texel.xyz * 2.0 - vec3<f32>(1.0);
    n.x = n.x * in.flip_rot.x;
    n.y = n.y * in.flip_rot.y;
    let c = in.flip_rot.z;
    let s = in.flip_rot.w;
    let rot_n = normalize(vec3<f32>(
        n.x * c - n.y * s,
        n.x * s + n.y * c,
        max(n.z, 0.05),
    ));
    return vec4<f32>(rot_n * 0.5 + vec3<f32>(0.5), texel.a);
}
"#;

/// Native modern tangent-space 2D sprite normal-map shader (`Tier3NativeModern` `NativeBindingArray`).
pub const SPRITE_NORMAL_BINDING_ARRAY_WGSL: &str = r#"
enable wgpu_binding_array;

struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var sprite_textures: binding_array<texture_2d<f32>, 32>;
@group(1) @binding(1) var sprite_samp: sampler;

struct InstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) flip_rot: vec4<f32>,
    @location(3) tex_index: u32,
    @location(4) rot_cos_sin_shear: vec3<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) flip_rot: vec4<f32>,
    @location(2) @interpolate(flat) tex_index: u32,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let local = (corner - vec2<f32>(0.5, 0.5)) * inst.pos_size.zw;
    let c = inst.rot_cos_sin_shear.x;
    let s = inst.rot_cos_sin_shear.y;
    let lx = local.x + local.y * inst.rot_cos_sin_shear.z;
    let rotated = vec2<f32>(lx * c - local.y * s, lx * s + local.y * c);
    let rel_px = inst.pos_size.xy + inst.pos_size.zw * 0.5 + rotated;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner);
    out.flip_rot = inst.flip_rot;
    out.tex_index = inst.tex_index;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let texel = textureSample(sprite_textures[in.tex_index], sprite_samp, in.uv);
    if (texel.a <= 0.01) {
        discard;
    }
    var n = texel.xyz * 2.0 - vec3<f32>(1.0);
    n.x = n.x * in.flip_rot.x;
    n.y = n.y * in.flip_rot.y;
    let c = in.flip_rot.z;
    let s = in.flip_rot.w;
    let rot_n = normalize(vec3<f32>(
        n.x * c - n.y * s,
        n.x * s + n.y * c,
        max(n.z, 0.05),
    ));
    return vec4<f32>(rot_n * 0.5 + vec3<f32>(0.5), texel.a);
}
"#;

/// Tier1+ GPU compute pass preprocessing active 2D point/spot lights + shadow occluders into storage.
pub const LIGHTING_COMPUTE_PREP_WGSL: &str = r#"
struct GpuLight2d {
    pos_inv_r2_intensity: vec4<f32>,
    color_source_radius: vec4<f32>,
    spot_dir_cos: vec4<f32>,
};

struct GpuLighting2dBlock {
    ambient_count: vec4<f32>,
    viewport_pad: vec4<f32>,
    lights: array<GpuLight2d, 16>,
    occluders: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var<storage, read> raw_lights: GpuLighting2dBlock;
@group(0) @binding(1) var<storage, read_write> prepared_lights: GpuLighting2dBlock;

@compute @workgroup_size(16)
fn cs_prepare_lights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i == 0u) {
        prepared_lights.ambient_count = raw_lights.ambient_count;
        prepared_lights.viewport_pad = raw_lights.viewport_pad;
    }
    let count = min(u32(max(raw_lights.ambient_count.w, 0.0) + 0.5), 16u);
    if (i < 16u) {
        var light = raw_lights.lights[i];
        if (i < count) {
            let r = max(light.pos_inv_r2_intensity.z, 1.0);
            let intensity = max(light.pos_inv_r2_intensity.w, 0.0);
            light.pos_inv_r2_intensity.z = 1.0 / (r * r);
            light.color_source_radius = vec4<f32>(
                light.color_source_radius.rgb * intensity,
                max(light.color_source_radius.w, 0.0),
            );
        }
        prepared_lights.lights[i] = light;
        prepared_lights.occluders[i] = raw_lights.occluders[i];
        prepared_lights.occluders[i + 16u] = raw_lights.occluders[i + 16u];
    }
}
"#;

/// Tier1+ lit composite reading prepared lights + soft/hard shadow occluders directly from `var<storage, read>`.
pub const LIGHTING_COMPOSITE_STORAGE_WGSL: &str = r#"
struct GpuLight2d {
    pos_inv_r2_intensity: vec4<f32>,
    color_source_radius: vec4<f32>,
    spot_dir_cos: vec4<f32>,
};

struct GpuLighting2dBlock {
    ambient_count: vec4<f32>,
    viewport_pad: vec4<f32>,
    lights: array<GpuLight2d, 16>,
    occluders: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_samp: sampler;
@group(0) @binding(2) var<storage, read> lighting: GpuLighting2dBlock;
@group(0) @binding(3) var normal_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn segment_occludes(light_pos: vec2<f32>, frag_px: vec2<f32>, seg: vec4<f32>) -> bool {
    let d = frag_px - light_pos;
    let e = seg.zw - seg.xy;
    let denom = d.x * e.y - d.y * e.x;
    if (abs(denom) <= 1e-4) {
        return false;
    }
    let q = seg.xy - light_pos;
    let t = (q.x * e.y - q.y * e.x) / denom;
    let u = (q.x * d.y - q.y * d.x) / denom;
    return t > 0.002 && t < 0.998 && u >= 0.0 && u <= 1.0;
}

fn segment_penumbra_occlusion(
    light_pos: vec2<f32>,
    source_radius: f32,
    frag_px: vec2<f32>,
    seg: vec4<f32>,
) -> f32 {
    if (source_radius <= 0.01) {
        return select(0.0, 1.0, segment_occludes(light_pos, frag_px, seg));
    }
    let to_light = light_pos - frag_px;
    let dist = length(to_light);
    if (dist <= source_radius + 0.01) {
        return 0.0;
    }
    let fwd = to_light / dist;
    let perp = vec2<f32>(-fwd.y, fwd.x);
    let ra = seg.xy - frag_px;
    let rb = seg.zw - frag_px;
    var ax = dot(ra, fwd);
    var ay = dot(ra, perp);
    var bx = dot(rb, fwd);
    var by = dot(rb, perp);
    let eps = 0.05;
    let x_max = dist - 0.05;
    if ((ax <= eps && bx <= eps) || (ax >= x_max && bx >= x_max)) {
        return 0.0;
    }
    if (ax < eps) {
        let t = (eps - ax) / max(bx - ax, 1e-5);
        ay = mix(ay, by, t);
        ax = eps;
    } else if (bx < eps) {
        let t = (eps - bx) / max(ax - bx, 1e-5);
        by = mix(by, ay, t);
        bx = eps;
    }
    if (ax > x_max) {
        let t = (x_max - ax) / min(bx - ax, -1e-5);
        ay = mix(ay, by, t);
        ax = x_max;
    } else if (bx > x_max) {
        let t = (x_max - bx) / min(ax - bx, -1e-5);
        by = mix(by, ay, t);
        bx = x_max;
    }
    let y0 = ay * (dist / max(ax, eps));
    let y1 = by * (dist / max(bx, eps));
    let lo = clamp(min(y0, y1), -source_radius, source_radius);
    let hi = clamp(max(y0, y1), -source_radius, source_radius);
    return clamp((hi - lo) / (2.0 * source_radius), 0.0, 1.0);
}

@fragment
fn fs_lit(in: VsOut) -> @location(0) vec4<f32> {
    let albedo = textureSample(scene_tex, scene_samp, in.uv);
    let n_tex = textureSample(normal_tex, scene_samp, in.uv);
    let light_z = lighting.viewport_pad.w;
    let n_raw = n_tex.xyz * 2.0 - vec3<f32>(1.0);
    let normal = normalize(vec3<f32>(n_raw.xy, max(n_raw.z, 0.05)));
    let px = in.uv * lighting.viewport_pad.xy;
    var accum = lighting.ambient_count.rgb;
    let count = u32(lighting.ambient_count.w + 0.5);
    let occ_count = min(u32(lighting.viewport_pad.z + 0.5), 32u);
    for (var i = 0u; i < 16u; i = i + 1u) {
        if (i >= count) {
            break;
        }
        let l = lighting.lights[i];
        let d = px - l.pos_inv_r2_intensity.xy;
        let dist2 = dot(d, d);
        let norm2 = clamp(dist2 * l.pos_inv_r2_intensity.z, 0.0, 1.0);
        if (norm2 < 1.0) {
            let cos_outer = l.spot_dir_cos.z;
            var spot_factor = 1.0;
            if (cos_outer > -1.5 && dist2 > 1e-6) {
                let cos_ang = dot(normalize(d), l.spot_dir_cos.xy);
                let raw_t = clamp((cos_ang - cos_outer) * l.spot_dir_cos.w, 0.0, 1.0);
                spot_factor = raw_t * raw_t * (3.0 - 2.0 * raw_t);
            }
            if (spot_factor > 0.001) {
                let src_r = l.color_source_radius.w;
                var occ_total = 0.0;
                for (var s = 0u; s < 32u; s = s + 1u) {
                    if (s >= occ_count || occ_total >= 0.999) {
                        break;
                    }
                    occ_total = clamp(
                        occ_total + segment_penumbra_occlusion(
                            l.pos_inv_r2_intensity.xy,
                            src_r,
                            px,
                            lighting.occluders[s],
                        ),
                        0.0,
                        1.0,
                    );
                }
                let vis = 1.0 - occ_total;
                if (vis > 0.001) {
                    var ndotl = 1.0;
                    if (light_z > 0.001) {
                        let l_dir = normalize(vec3<f32>(l.pos_inv_r2_intensity.xy - px, light_z));
                        ndotl = max(dot(normal, l_dir), 0.0);
                    }
                    let falloff = (1.0 - norm2) * (1.0 - norm2);
                    accum = accum + l.color_source_radius.rgb * (falloff * spot_factor * vis * ndotl);
                }
            }
        }
    }
    return vec4<f32>(clamp(albedo.rgb * accum, vec3<f32>(0.0), vec3<f32>(1.0)), albedo.a);
}
"#;

/// Tier0WebGl2Compat lit composite reading CPU-prepared lights + soft/hard occluders from `var<uniform>`.
pub const LIGHTING_COMPOSITE_UNIFORM_WGSL: &str = r#"
struct GpuLight2d {
    pos_inv_r2_intensity: vec4<f32>,
    color_source_radius: vec4<f32>,
    spot_dir_cos: vec4<f32>,
};

struct GpuLighting2dBlock {
    ambient_count: vec4<f32>,
    viewport_pad: vec4<f32>,
    lights: array<GpuLight2d, 16>,
    occluders: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var scene_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_samp: sampler;
@group(0) @binding(2) var<uniform> lighting: GpuLighting2dBlock;
@group(0) @binding(3) var normal_tex: texture_2d<f32>;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn segment_occludes(light_pos: vec2<f32>, frag_px: vec2<f32>, seg: vec4<f32>) -> bool {
    let d = frag_px - light_pos;
    let e = seg.zw - seg.xy;
    let denom = d.x * e.y - d.y * e.x;
    if (abs(denom) <= 1e-4) {
        return false;
    }
    let q = seg.xy - light_pos;
    let t = (q.x * e.y - q.y * e.x) / denom;
    let u = (q.x * d.y - q.y * d.x) / denom;
    return t > 0.002 && t < 0.998 && u >= 0.0 && u <= 1.0;
}

fn segment_penumbra_occlusion(
    light_pos: vec2<f32>,
    source_radius: f32,
    frag_px: vec2<f32>,
    seg: vec4<f32>,
) -> f32 {
    if (source_radius <= 0.01) {
        return select(0.0, 1.0, segment_occludes(light_pos, frag_px, seg));
    }
    let to_light = light_pos - frag_px;
    let dist = length(to_light);
    if (dist <= source_radius + 0.01) {
        return 0.0;
    }
    let fwd = to_light / dist;
    let perp = vec2<f32>(-fwd.y, fwd.x);
    let ra = seg.xy - frag_px;
    let rb = seg.zw - frag_px;
    var ax = dot(ra, fwd);
    var ay = dot(ra, perp);
    var bx = dot(rb, fwd);
    var by = dot(rb, perp);
    let eps = 0.05;
    let x_max = dist - 0.05;
    if ((ax <= eps && bx <= eps) || (ax >= x_max && bx >= x_max)) {
        return 0.0;
    }
    if (ax < eps) {
        let t = (eps - ax) / max(bx - ax, 1e-5);
        ay = mix(ay, by, t);
        ax = eps;
    } else if (bx < eps) {
        let t = (eps - bx) / max(ax - bx, 1e-5);
        by = mix(by, ay, t);
        bx = eps;
    }
    if (ax > x_max) {
        let t = (x_max - ax) / min(bx - ax, -1e-5);
        ay = mix(ay, by, t);
        ax = x_max;
    } else if (bx > x_max) {
        let t = (x_max - bx) / min(ax - bx, -1e-5);
        by = mix(by, ay, t);
        bx = x_max;
    }
    let y0 = ay * (dist / max(ax, eps));
    let y1 = by * (dist / max(bx, eps));
    let lo = clamp(min(y0, y1), -source_radius, source_radius);
    let hi = clamp(max(y0, y1), -source_radius, source_radius);
    return clamp((hi - lo) / (2.0 * source_radius), 0.0, 1.0);
}

@fragment
fn fs_lit(in: VsOut) -> @location(0) vec4<f32> {
    let albedo = textureSample(scene_tex, scene_samp, in.uv);
    let n_tex = textureSample(normal_tex, scene_samp, in.uv);
    let light_z = lighting.viewport_pad.w;
    let n_raw = n_tex.xyz * 2.0 - vec3<f32>(1.0);
    let normal = normalize(vec3<f32>(n_raw.xy, max(n_raw.z, 0.05)));
    let px = in.uv * lighting.viewport_pad.xy;
    var accum = lighting.ambient_count.rgb;
    let count = u32(lighting.ambient_count.w + 0.5);
    let occ_count = min(u32(lighting.viewport_pad.z + 0.5), 32u);
    for (var i = 0u; i < 16u; i = i + 1u) {
        if (i >= count) {
            break;
        }
        let l = lighting.lights[i];
        let d = px - l.pos_inv_r2_intensity.xy;
        let dist2 = dot(d, d);
        let norm2 = clamp(dist2 * l.pos_inv_r2_intensity.z, 0.0, 1.0);
        if (norm2 < 1.0) {
            let cos_outer = l.spot_dir_cos.z;
            var spot_factor = 1.0;
            if (cos_outer > -1.5 && dist2 > 1e-6) {
                let cos_ang = dot(normalize(d), l.spot_dir_cos.xy);
                let raw_t = clamp((cos_ang - cos_outer) * l.spot_dir_cos.w, 0.0, 1.0);
                spot_factor = raw_t * raw_t * (3.0 - 2.0 * raw_t);
            }
            if (spot_factor > 0.001) {
                let src_r = l.color_source_radius.w;
                var occ_total = 0.0;
                for (var s = 0u; s < 32u; s = s + 1u) {
                    if (s >= occ_count || occ_total >= 0.999) {
                        break;
                    }
                    occ_total = clamp(
                        occ_total + segment_penumbra_occlusion(
                            l.pos_inv_r2_intensity.xy,
                            src_r,
                            px,
                            lighting.occluders[s],
                        ),
                        0.0,
                        1.0,
                    );
                }
                let vis = 1.0 - occ_total;
                if (vis > 0.001) {
                    var ndotl = 1.0;
                    if (light_z > 0.001) {
                        let l_dir = normalize(vec3<f32>(l.pos_inv_r2_intensity.xy - px, light_z));
                        ndotl = max(dot(normal, l_dir), 0.0);
                    }
                    let falloff = (1.0 - norm2) * (1.0 - norm2);
                    accum = accum + l.color_source_radius.rgb * (falloff * spot_factor * vis * ndotl);
                }
            }
        }
    }
    return vec4<f32>(clamp(albedo.rgb * accum, vec3<f32>(0.0), vec3<f32>(1.0)), albedo.a);
}
"#;

/// Fullscreen nearest-neighbor presentation shader for upscaling the pixel-art frame to a canvas/surface.
pub const PRESENT_NEAREST_WGSL: &str = r#"
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0)
    );
    let p = pos[vid];
    var out: VsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_present(in: VsOut) -> @location(0) vec4<f32> {
    return textureSample(src_tex, src_samp, in.uv);
}
"#;

enum LightingResources {
    ComputeStorage {
        raw_buf: BufferHandle,
        prep_buf: BufferHandle,
        prep_bgl: BindGroupLayoutHandle,
        prep_shader: engine_gpu::ShaderHandle,
        prep_pipe: ComputePipelineHandle,
        prep_bg: BindGroupHandle,
        lit_bgl: BindGroupLayoutHandle,
        lit_shader: engine_gpu::ShaderHandle,
        lit_pipe: RenderPipelineHandle,
        lit_bg: BindGroupHandle,
    },
    UniformFallback {
        ubo_buf: BufferHandle,
        lit_bgl: BindGroupLayoutHandle,
        lit_shader: engine_gpu::ShaderHandle,
        lit_pipe: RenderPipelineHandle,
        lit_bg: BindGroupHandle,
    },
}

impl LightingResources {
    fn rebind_scene_textures(
        &mut self,
        gpu: &mut GpuDevice,
        scene_color: TextureHandle,
        scene_normal: TextureHandle,
        sampler: SamplerHandle,
    ) -> Result<(), GpuError> {
        match self {
            Self::ComputeStorage {
                prep_buf,
                lit_bgl,
                lit_bg,
                ..
            } => {
                let new_bg = gpu.create_bind_group(&BindGroupDesc {
                    label: "lighting2d_storage_bg".to_owned(),
                    layout: *lit_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(scene_color),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: *prep_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Texture(scene_normal),
                        },
                    ],
                })?;
                let old_bg = std::mem::replace(lit_bg, new_bg);
                gpu.destroy_bind_group(old_bg)?;
            }
            Self::UniformFallback {
                ubo_buf,
                lit_bgl,
                lit_bg,
                ..
            } => {
                let new_bg = gpu.create_bind_group(&BindGroupDesc {
                    label: "lighting2d_ubo_bg".to_owned(),
                    layout: *lit_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(scene_color),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: *ubo_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Texture(scene_normal),
                        },
                    ],
                })?;
                let old_bg = std::mem::replace(lit_bg, new_bg);
                gpu.destroy_bind_group(old_bg)?;
            }
        }
        Ok(())
    }

    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        match self {
            Self::ComputeStorage {
                raw_buf,
                prep_buf,
                prep_bgl,
                prep_shader,
                prep_pipe,
                prep_bg,
                lit_bgl,
                lit_shader,
                lit_pipe,
                lit_bg,
            } => {
                gpu.destroy_render_pipeline(lit_pipe)?;
                gpu.destroy_shader(lit_shader)?;
                gpu.destroy_bind_group(lit_bg)?;
                gpu.destroy_bind_group_layout(lit_bgl)?;
                gpu.destroy_compute_pipeline(prep_pipe)?;
                gpu.destroy_shader(prep_shader)?;
                gpu.destroy_bind_group(prep_bg)?;
                gpu.destroy_bind_group_layout(prep_bgl)?;
                gpu.destroy_buffer(prep_buf)?;
                gpu.destroy_buffer(raw_buf)?;
            }
            Self::UniformFallback {
                ubo_buf,
                lit_bgl,
                lit_shader,
                lit_pipe,
                lit_bg,
            } => {
                gpu.destroy_render_pipeline(lit_pipe)?;
                gpu.destroy_shader(lit_shader)?;
                gpu.destroy_bind_group(lit_bg)?;
                gpu.destroy_bind_group_layout(lit_bgl)?;
                gpu.destroy_buffer(ubo_buf)?;
            }
        }
        Ok(())
    }
}

struct PostFx2dResources {
    bloom_ping: TextureHandle,
    bloom_pong: TextureHandle,
    postfx_color: TextureHandle,
    color_lut_tex: TextureHandle,
    linear_sampler: SamplerHandle,
    extract_ubo: BufferHandle,
    blur_h_ubo: BufferHandle,
    blur_v_ubo: BufferHandle,
    comp_ubo: BufferHandle,
    bgl_1tex: BindGroupLayoutHandle,
    bgl_2tex: BindGroupLayoutHandle,
    extract_bg_scene: BindGroupHandle,
    extract_bg_lit: BindGroupHandle,
    blur_h_bg: BindGroupHandle,
    blur_v_bg: BindGroupHandle,
    comp_bg_scene: BindGroupHandle,
    comp_bg_lit: BindGroupHandle,
    extract_shader: engine_gpu::ShaderHandle,
    extract_pipe: RenderPipelineHandle,
    blur_shader: engine_gpu::ShaderHandle,
    blur_pipe: RenderPipelineHandle,
    comp_shader: engine_gpu::ShaderHandle,
    comp_pipe: RenderPipelineHandle,
}

impl PostFx2dResources {
    #[allow(clippy::too_many_arguments)]
    fn create_bind_groups_with_rb(
        gpu: &mut GpuDevice,
        rb: &mut ResourceInitRollback2d,
        bgl_1tex: BindGroupLayoutHandle,
        bgl_2tex: BindGroupLayoutHandle,
        scene_color: TextureHandle,
        lit_color: TextureHandle,
        bloom_ping: TextureHandle,
        bloom_pong: TextureHandle,
        color_lut_tex: TextureHandle,
        linear_sampler: SamplerHandle,
        extract_ubo: BufferHandle,
        blur_h_ubo: BufferHandle,
        blur_v_ubo: BufferHandle,
        comp_ubo: BufferHandle,
    ) -> Result<[BindGroupHandle; 6], GpuError> {
        let mk1 = |gpu: &mut GpuDevice, label: &str, tex: TextureHandle, ubo: BufferHandle| {
            gpu.create_bind_group(&BindGroupDesc {
                label: label.to_owned(),
                layout: bgl_1tex,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Buffer {
                            buffer: ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            })
        };
        let mk2 = |gpu: &mut GpuDevice, label: &str, src: TextureHandle| {
            gpu.create_bind_group(&BindGroupDesc {
                label: label.to_owned(),
                layout: bgl_2tex,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(src),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(bloom_ping),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Buffer {
                            buffer: comp_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::Texture(color_lut_tex),
                    },
                ],
            })
        };
        Ok([
            rb.bg(mk1(
                gpu,
                "postfx2d_extract_scene_bg",
                scene_color,
                extract_ubo,
            ))?,
            rb.bg(mk1(gpu, "postfx2d_extract_lit_bg", lit_color, extract_ubo))?,
            rb.bg(mk1(gpu, "postfx2d_blur_h_bg", bloom_ping, blur_h_ubo))?,
            rb.bg(mk1(gpu, "postfx2d_blur_v_bg", bloom_pong, blur_v_ubo))?,
            rb.bg(mk2(gpu, "postfx2d_comp_scene_bg", scene_color))?,
            rb.bg(mk2(gpu, "postfx2d_comp_lit_bg", lit_color))?,
        ])
    }

    fn new(
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        scene_color: TextureHandle,
        lit_color: TextureHandle,
    ) -> Result<Self, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let bw = (width / 2).max(16);
            let bh = (height / 2).max(16);
            let bloom_ping = rb.tex(gpu.create_texture(&TextureDesc {
                label: "postfx2d_bloom_ping".to_owned(),
                width: bw,
                height: bh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            }))?;
            let bloom_pong = rb.tex(gpu.create_texture(&TextureDesc {
                label: "postfx2d_bloom_pong".to_owned(),
                width: bw,
                height: bh,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            }))?;
            let postfx_color = rb.tex(gpu.create_texture(&TextureDesc {
                label: "postfx2d_output".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            }))?;
            let default_lut = ColorLut2d::identity();
            let color_lut_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "postfx2d_color_lut".to_owned(),
                width: COLOR_LUT_STRIP_WIDTH_2D,
                height: COLOR_LUT_STRIP_HEIGHT_2D,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            }))?;
            gpu.write_texture_2d(color_lut_tex, default_lut.strip_rgba8())?;
            let linear_sampler = rb.sampler(gpu.create_sampler(&SamplerDesc {
                label: "postfx2d_linear".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            }))?;

            #[allow(clippy::cast_precision_loss)]
            let inv_bw = 1.0 / (bw as f32);
            #[allow(clippy::cast_precision_loss)]
            let inv_bh = 1.0 / (bh as f32);
            let extract_ubo = rb.buf(gpu.create_buffer_init(
                "postfx2d_extract_ubo",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&GpuBloom2dUniform {
                    params: [0.78, 0.22, 0.0, 0.0],
                }),
            ))?;
            let blur_h_ubo = rb.buf(gpu.create_buffer_init(
                "postfx2d_blur_h_ubo",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&GpuBloom2dUniform {
                    params: [1.0, 0.0, inv_bw, inv_bh],
                }),
            ))?;
            let blur_v_ubo = rb.buf(gpu.create_buffer_init(
                "postfx2d_blur_v_ubo",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&GpuBloom2dUniform {
                    params: [0.0, 1.0, inv_bw, inv_bh],
                }),
            ))?;
            let comp_ubo = rb.buf(gpu.create_buffer_init(
                "postfx2d_comp_ubo",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&PostFx2dSettings::default().to_uniform()),
            ))?;

            let bgl_1tex = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "postfx2d_1tex_bgl".to_owned(),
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
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            }))?;
            let bgl_2tex = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "postfx2d_2tex_bgl".to_owned(),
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
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                ],
            }))?;

            let [
                extract_bg_scene,
                extract_bg_lit,
                blur_h_bg,
                blur_v_bg,
                comp_bg_scene,
                comp_bg_lit,
            ] = Self::create_bind_groups_with_rb(
                gpu,
                rb,
                bgl_1tex,
                bgl_2tex,
                scene_color,
                lit_color,
                bloom_ping,
                bloom_pong,
                color_lut_tex,
                linear_sampler,
                extract_ubo,
                blur_h_ubo,
                blur_v_ubo,
                comp_ubo,
            )?;

            let extract_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "postfx2d_extract_wgsl".to_owned(),
                wgsl: POSTFX_2D_EXTRACT_WGSL.to_owned(),
            }))?;
            let blur_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "postfx2d_blur_wgsl".to_owned(),
                wgsl: POSTFX_2D_BLUR_WGSL.to_owned(),
            }))?;
            let comp_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "postfx2d_comp_wgsl".to_owned(),
                wgsl: POSTFX_2D_COMPOSITE_WGSL.to_owned(),
            }))?;

            let mk_pipe = |gpu: &mut GpuDevice,
                           label: &str,
                           shader: engine_gpu::ShaderHandle,
                           frag: &str,
                           bgl: BindGroupLayoutHandle| {
                gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: label.to_owned(),
                    shader,
                    vertex_entry: "vs_fullscreen".to_owned(),
                    fragment_entry: Some(frag.to_owned()),
                    bind_group_layouts: vec![bgl],
                    vertex_buffers: Vec::new(),
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })
            };
            let extract_pipe = rb.pipe(mk_pipe(
                gpu,
                "postfx2d_extract_pipe",
                extract_shader,
                "fs_extract",
                bgl_1tex,
            ))?;
            let blur_pipe = rb.pipe(mk_pipe(
                gpu,
                "postfx2d_blur_pipe",
                blur_shader,
                "fs_blur",
                bgl_1tex,
            ))?;
            let comp_pipe = rb.pipe(mk_pipe(
                gpu,
                "postfx2d_comp_pipe",
                comp_shader,
                "fs_composite",
                bgl_2tex,
            ))?;

            Ok(Self {
                bloom_ping,
                bloom_pong,
                postfx_color,
                color_lut_tex,
                linear_sampler,
                extract_ubo,
                blur_h_ubo,
                blur_v_ubo,
                comp_ubo,
                bgl_1tex,
                bgl_2tex,
                extract_bg_scene,
                extract_bg_lit,
                blur_h_bg,
                blur_v_bg,
                comp_bg_scene,
                comp_bg_lit,
                extract_shader,
                extract_pipe,
                blur_shader,
                blur_pipe,
                comp_shader,
                comp_pipe,
            })
        })
    }

    fn resize(
        &mut self,
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        scene_color: TextureHandle,
        lit_color: TextureHandle,
    ) -> Result<(), GpuError> {
        let bw = (width / 2).max(16);
        let bh = (height / 2).max(16);
        let bgl_1tex = self.bgl_1tex;
        let bgl_2tex = self.bgl_2tex;
        let color_lut_tex = self.color_lut_tex;
        let linear_sampler = self.linear_sampler;
        let extract_ubo = self.extract_ubo;
        let blur_h_ubo = self.blur_h_ubo;
        let blur_v_ubo = self.blur_v_ubo;
        let comp_ubo = self.comp_ubo;
        let (new_ping, new_pong, new_out, [bg0, bg1, bg2, bg3, bg4, bg5]) =
            ResourceInitRollback2d::run(gpu, |gpu, rb| {
                let new_ping = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "postfx2d_bloom_ping".to_owned(),
                    width: bw,
                    height: bh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                }))?;
                let new_pong = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "postfx2d_bloom_pong".to_owned(),
                    width: bw,
                    height: bh,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                }))?;
                let new_out = rb.tex(gpu.create_texture(&TextureDesc {
                    label: "postfx2d_output".to_owned(),
                    width,
                    height,
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT
                        | TextureUsage::SAMPLED
                        | TextureUsage::COPY_SRC,
                    ..TextureDesc::default()
                }))?;
                let bgs = Self::create_bind_groups_with_rb(
                    gpu,
                    rb,
                    bgl_1tex,
                    bgl_2tex,
                    scene_color,
                    lit_color,
                    new_ping,
                    new_pong,
                    color_lut_tex,
                    linear_sampler,
                    extract_ubo,
                    blur_h_ubo,
                    blur_v_ubo,
                    comp_ubo,
                )?;
                #[allow(clippy::cast_precision_loss)]
                let inv_bw = 1.0 / (bw as f32);
                #[allow(clippy::cast_precision_loss)]
                let inv_bh = 1.0 / (bh as f32);
                gpu.write_buffer(
                    blur_h_ubo,
                    0,
                    bytemuck::bytes_of(&GpuBloom2dUniform {
                        params: [1.0, 0.0, inv_bw, inv_bh],
                    }),
                )?;
                gpu.write_buffer(
                    blur_v_ubo,
                    0,
                    bytemuck::bytes_of(&GpuBloom2dUniform {
                        params: [0.0, 1.0, inv_bw, inv_bh],
                    }),
                )?;
                Ok((new_ping, new_pong, new_out, bgs))
            })?;
        let old_bgs = [
            std::mem::replace(&mut self.extract_bg_scene, bg0),
            std::mem::replace(&mut self.extract_bg_lit, bg1),
            std::mem::replace(&mut self.blur_h_bg, bg2),
            std::mem::replace(&mut self.blur_v_bg, bg3),
            std::mem::replace(&mut self.comp_bg_scene, bg4),
            std::mem::replace(&mut self.comp_bg_lit, bg5),
        ];
        let old_ping = std::mem::replace(&mut self.bloom_ping, new_ping);
        let old_pong = std::mem::replace(&mut self.bloom_pong, new_pong);
        let old_out = std::mem::replace(&mut self.postfx_color, new_out);
        for bg in old_bgs {
            let _ = gpu.destroy_bind_group(bg);
        }
        let _ = gpu.destroy_texture(old_out);
        let _ = gpu.destroy_texture(old_pong);
        let _ = gpu.destroy_texture(old_ping);
        Ok(())
    }

    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_render_pipeline(self.comp_pipe)?;
        gpu.destroy_render_pipeline(self.blur_pipe)?;
        gpu.destroy_render_pipeline(self.extract_pipe)?;
        gpu.destroy_shader(self.comp_shader)?;
        gpu.destroy_shader(self.blur_shader)?;
        gpu.destroy_shader(self.extract_shader)?;
        gpu.destroy_bind_group(self.comp_bg_lit)?;
        gpu.destroy_bind_group(self.comp_bg_scene)?;
        gpu.destroy_bind_group(self.blur_v_bg)?;
        gpu.destroy_bind_group(self.blur_h_bg)?;
        gpu.destroy_bind_group(self.extract_bg_lit)?;
        gpu.destroy_bind_group(self.extract_bg_scene)?;
        gpu.destroy_bind_group_layout(self.bgl_2tex)?;
        gpu.destroy_bind_group_layout(self.bgl_1tex)?;
        gpu.destroy_buffer(self.comp_ubo)?;
        gpu.destroy_buffer(self.blur_v_ubo)?;
        gpu.destroy_buffer(self.blur_h_ubo)?;
        gpu.destroy_buffer(self.extract_ubo)?;
        gpu.destroy_sampler(self.linear_sampler)?;
        gpu.destroy_texture(self.color_lut_tex)?;
        gpu.destroy_texture(self.postfx_color)?;
        gpu.destroy_texture(self.bloom_pong)?;
        gpu.destroy_texture(self.bloom_ping)?;
        Ok(())
    }
}

struct Water2dResources {
    snapshot_tex: TextureHandle,
    linear_sampler: SamplerHandle,
    inst_buf: BufferHandle,
    bgl: BindGroupLayoutHandle,
    bg: BindGroupHandle,
    shader: engine_gpu::ShaderHandle,
    pipe: RenderPipelineHandle,
}

#[derive(Default)]
struct ResourceInitRollback2d {
    textures: Vec<TextureHandle>,
    samplers: Vec<SamplerHandle>,
    buffers: Vec<BufferHandle>,
    bgls: Vec<BindGroupLayoutHandle>,
    bgs: Vec<BindGroupHandle>,
    shaders: Vec<engine_gpu::ShaderHandle>,
    pipes: Vec<RenderPipelineHandle>,
    cpipes: Vec<ComputePipelineHandle>,
}

impl ResourceInitRollback2d {
    fn run<T>(
        gpu: &mut GpuDevice,
        f: impl FnOnce(&mut GpuDevice, &mut Self) -> Result<T, GpuError>,
    ) -> Result<T, GpuError> {
        let mut rb = Self::default();
        match f(gpu, &mut rb) {
            Ok(val) => Ok(val),
            Err(err) => {
                for h in rb.cpipes.into_iter().rev() {
                    let _ = gpu.destroy_compute_pipeline(h);
                }
                for h in rb.pipes.into_iter().rev() {
                    let _ = gpu.destroy_render_pipeline(h);
                }
                for h in rb.shaders.into_iter().rev() {
                    let _ = gpu.destroy_shader(h);
                }
                for h in rb.bgs.into_iter().rev() {
                    let _ = gpu.destroy_bind_group(h);
                }
                for h in rb.bgls.into_iter().rev() {
                    let _ = gpu.destroy_bind_group_layout(h);
                }
                for h in rb.buffers.into_iter().rev() {
                    let _ = gpu.destroy_buffer(h);
                }
                for h in rb.samplers.into_iter().rev() {
                    let _ = gpu.destroy_sampler(h);
                }
                for h in rb.textures.into_iter().rev() {
                    let _ = gpu.destroy_texture(h);
                }
                Err(err)
            }
        }
    }

    fn tex(&mut self, res: Result<TextureHandle, GpuError>) -> Result<TextureHandle, GpuError> {
        let h = res?;
        self.textures.push(h);
        Ok(h)
    }

    fn sampler(&mut self, res: Result<SamplerHandle, GpuError>) -> Result<SamplerHandle, GpuError> {
        let h = res?;
        self.samplers.push(h);
        Ok(h)
    }

    fn buf(&mut self, res: Result<BufferHandle, GpuError>) -> Result<BufferHandle, GpuError> {
        let h = res?;
        self.buffers.push(h);
        Ok(h)
    }

    fn bgl(
        &mut self,
        res: Result<BindGroupLayoutHandle, GpuError>,
    ) -> Result<BindGroupLayoutHandle, GpuError> {
        let h = res?;
        self.bgls.push(h);
        Ok(h)
    }

    fn bg(&mut self, res: Result<BindGroupHandle, GpuError>) -> Result<BindGroupHandle, GpuError> {
        let h = res?;
        self.bgs.push(h);
        Ok(h)
    }

    fn shader(
        &mut self,
        res: Result<engine_gpu::ShaderHandle, GpuError>,
    ) -> Result<engine_gpu::ShaderHandle, GpuError> {
        let h = res?;
        self.shaders.push(h);
        Ok(h)
    }

    fn pipe(
        &mut self,
        res: Result<RenderPipelineHandle, GpuError>,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let h = res?;
        self.pipes.push(h);
        Ok(h)
    }

    fn cpipe(
        &mut self,
        res: Result<ComputePipelineHandle, GpuError>,
    ) -> Result<ComputePipelineHandle, GpuError> {
        let h = res?;
        self.cpipes.push(h);
        Ok(h)
    }
}

impl Water2dResources {
    fn new(
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        camera_bgl: BindGroupLayoutHandle,
    ) -> Result<Self, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let snapshot_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "water2d_world_snapshot".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            }))?;
            let linear_sampler = rb.sampler(gpu.create_sampler(&SamplerDesc {
                label: "water2d_linear".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            }))?;
            let cap_bytes = u64::from(MAX_WATER_REGIONS_2D)
                * u64::try_from(std::mem::size_of::<GpuWater2d>()).unwrap_or(96);
            let inst_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                label: "water2d_instances".to_owned(),
                size_bytes: cap_bytes,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            }))?;
            let bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "water2d_bgl".to_owned(),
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
            }))?;
            let bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "water2d_bg".to_owned(),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(snapshot_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                ],
            }))?;
            let shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "water2d_wgsl".to_owned(),
                wgsl: WATER_2D_WGSL.to_owned(),
            }))?;
            let inst_layout = VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<GpuWater2d>()).unwrap_or(96),
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 1,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 2,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 3,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 64,
                        shader_location: 4,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 80,
                        shader_location: 5,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "water2d_pipe".to_owned(),
                shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, bgl],
                vertex_buffers: vec![inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            }))?;
            Ok(Self {
                snapshot_tex,
                linear_sampler,
                inst_buf,
                bgl,
                bg,
                shader,
                pipe,
            })
        })
    }

    fn resize(&mut self, gpu: &mut GpuDevice, width: u32, height: u32) -> Result<(), GpuError> {
        let new_snap = gpu.create_texture(&TextureDesc {
            label: "water2d_world_snapshot".to_owned(),
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })?;
        let new_bg = match gpu.create_bind_group(&BindGroupDesc {
            label: "water2d_bg".to_owned(),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(new_snap),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(self.linear_sampler),
                },
            ],
        }) {
            Ok(bg) => bg,
            Err(err) => {
                let _ = gpu.destroy_texture(new_snap);
                return Err(err);
            }
        };
        let old_bg = std::mem::replace(&mut self.bg, new_bg);
        let old_snap = std::mem::replace(&mut self.snapshot_tex, new_snap);
        gpu.destroy_bind_group(old_bg)?;
        gpu.destroy_texture(old_snap)?;
        Ok(())
    }

    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_render_pipeline(self.pipe)?;
        gpu.destroy_shader(self.shader)?;
        gpu.destroy_bind_group(self.bg)?;
        gpu.destroy_bind_group_layout(self.bgl)?;
        gpu.destroy_buffer(self.inst_buf)?;
        gpu.destroy_sampler(self.linear_sampler)?;
        gpu.destroy_texture(self.snapshot_tex)?;
        Ok(())
    }
}

struct Distortion2dResources {
    snapshot_tex: TextureHandle,
    linear_sampler: SamplerHandle,
    inst_buf: BufferHandle,
    bgl: BindGroupLayoutHandle,
    bg: BindGroupHandle,
    shader: engine_gpu::ShaderHandle,
    pipe: RenderPipelineHandle,
}

impl Distortion2dResources {
    fn new(
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        camera_bgl: BindGroupLayoutHandle,
    ) -> Result<Self, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let snapshot_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "distortion2d_world_snapshot".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            }))?;
            let linear_sampler = rb.sampler(gpu.create_sampler(&SamplerDesc {
                label: "distortion2d_linear".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            }))?;
            let cap_bytes = u64::from(MAX_DISTORTIONS_2D)
                * u64::try_from(std::mem::size_of::<GpuDistortion2d>()).unwrap_or(64);
            let inst_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                label: "distortion2d_instances".to_owned(),
                size_bytes: cap_bytes,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            }))?;
            let bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "distortion2d_bgl".to_owned(),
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
            }))?;
            let bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "distortion2d_bg".to_owned(),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(snapshot_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                ],
            }))?;
            let shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "distortion2d_wgsl".to_owned(),
                wgsl: DISTORTION_2D_WGSL.to_owned(),
            }))?;
            let inst_layout = VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<GpuDistortion2d>()).unwrap_or(64),
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 1,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 32,
                        shader_location: 2,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        offset: 48,
                        shader_location: 3,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "distortion2d_pipe".to_owned(),
                shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, bgl],
                vertex_buffers: vec![inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::AlphaBlend,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            }))?;
            Ok(Self {
                snapshot_tex,
                linear_sampler,
                inst_buf,
                bgl,
                bg,
                shader,
                pipe,
            })
        })
    }

    fn resize(&mut self, gpu: &mut GpuDevice, width: u32, height: u32) -> Result<(), GpuError> {
        let new_snap = gpu.create_texture(&TextureDesc {
            label: "distortion2d_world_snapshot".to_owned(),
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })?;
        let new_bg = match gpu.create_bind_group(&BindGroupDesc {
            label: "distortion2d_bg".to_owned(),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(new_snap),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(self.linear_sampler),
                },
            ],
        }) {
            Ok(bg) => bg,
            Err(err) => {
                let _ = gpu.destroy_texture(new_snap);
                return Err(err);
            }
        };
        let old_bg = std::mem::replace(&mut self.bg, new_bg);
        let old_snap = std::mem::replace(&mut self.snapshot_tex, new_snap);
        gpu.destroy_bind_group(old_bg)?;
        gpu.destroy_texture(old_snap)?;
        Ok(())
    }

    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_render_pipeline(self.pipe)?;
        gpu.destroy_shader(self.shader)?;
        gpu.destroy_bind_group(self.bg)?;
        gpu.destroy_bind_group_layout(self.bgl)?;
        gpu.destroy_buffer(self.inst_buf)?;
        gpu.destroy_sampler(self.linear_sampler)?;
        gpu.destroy_texture(self.snapshot_tex)?;
        Ok(())
    }
}

struct Mesh2dResources {
    white_tex: TextureHandle,
    linear_sampler: SamplerHandle,
    vtx_buf: BufferHandle,
    idx_buf: BufferHandle,
    bgl: BindGroupLayoutHandle,
    white_bg: BindGroupHandle,
    slot_bgs: std::collections::BTreeMap<u32, BindGroupHandle>,
    shader: engine_gpu::ShaderHandle,
    pipe_opaque: RenderPipelineHandle,
    pipe_alpha: RenderPipelineHandle,
    pipe_additive: RenderPipelineHandle,
    pipe_premultiplied: RenderPipelineHandle,
}

impl Mesh2dResources {
    fn new(gpu: &mut GpuDevice, camera_bgl: BindGroupLayoutHandle) -> Result<Self, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let white_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "mesh2d_white_fallback".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            }))?;
            gpu.write_texture_2d(white_tex, &[255, 255, 255, 255])?;
            let linear_sampler = rb.sampler(gpu.create_sampler(&SamplerDesc {
                label: "mesh2d_linear".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::Repeat,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            }))?;
            let vtx_bytes = u64::from(MAX_MESH_VERTICES_2D)
                * u64::try_from(std::mem::size_of::<Vertex2d>()).unwrap_or(32);
            let idx_bytes = u64::from(MAX_MESH_INDICES_2D) * 4;
            let vtx_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                label: "mesh2d_vertices".to_owned(),
                size_bytes: vtx_bytes,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            }))?;
            let idx_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                label: "mesh2d_indices".to_owned(),
                size_bytes: idx_bytes,
                usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
            }))?;
            let bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "mesh2d_tex_bgl".to_owned(),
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
            }))?;
            let white_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "mesh2d_white_bg".to_owned(),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(white_tex),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Sampler(linear_sampler),
                    },
                ],
            }))?;
            let shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "mesh2d_wgsl".to_owned(),
                wgsl: MESH_2D_WGSL.to_owned(),
            }))?;
            let vtx_layout = VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<Vertex2d>()).unwrap_or(32),
                step_mode: VertexStepMode::Vertex,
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
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let make_pipe = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
                gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: label.to_owned(),
                    shader,
                    vertex_entry: "vs_main".to_owned(),
                    fragment_entry: Some("fs_main".to_owned()),
                    bind_group_layouts: vec![camera_bgl, bgl],
                    vertex_buffers: vec![vtx_layout.clone()],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })
            };
            let pipe_opaque = rb.pipe(make_pipe(gpu, "mesh2d_opaque_pipe", BlendMode::Opaque))?;
            let pipe_alpha = rb.pipe(make_pipe(gpu, "mesh2d_alpha_pipe", BlendMode::AlphaBlend))?;
            let pipe_additive =
                rb.pipe(make_pipe(gpu, "mesh2d_additive_pipe", BlendMode::Additive))?;
            let pipe_premultiplied = rb.pipe(make_pipe(
                gpu,
                "mesh2d_premul_pipe",
                BlendMode::PremultipliedAlpha,
            ))?;
            Ok(Self {
                white_tex,
                linear_sampler,
                vtx_buf,
                idx_buf,
                bgl,
                white_bg,
                slot_bgs: std::collections::BTreeMap::new(),
                shader,
                pipe_opaque,
                pipe_alpha,
                pipe_additive,
                pipe_premultiplied,
            })
        })
    }

    fn bind_group_for_slot(
        &mut self,
        gpu: &mut GpuDevice,
        slot_index: u32,
        tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        if let Some(&bg) = self.slot_bgs.get(&slot_index) {
            return Ok(bg);
        }
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: format!("mesh2d_slot{slot_index}_bg"),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(self.linear_sampler),
                },
            ],
        })?;
        self.slot_bgs.insert(slot_index, bg);
        Ok(bg)
    }

    fn invalidate_slot(&mut self, gpu: &mut GpuDevice, slot_index: u32) -> Result<(), GpuError> {
        if let Some(old_bg) = self.slot_bgs.remove(&slot_index) {
            gpu.destroy_bind_group(old_bg)?;
        }
        Ok(())
    }

    fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_render_pipeline(self.pipe_premultiplied)?;
        gpu.destroy_render_pipeline(self.pipe_additive)?;
        gpu.destroy_render_pipeline(self.pipe_alpha)?;
        gpu.destroy_render_pipeline(self.pipe_opaque)?;
        gpu.destroy_shader(self.shader)?;
        for (_, bg) in std::mem::take(&mut self.slot_bgs) {
            gpu.destroy_bind_group(bg)?;
        }
        gpu.destroy_bind_group(self.white_bg)?;
        gpu.destroy_bind_group_layout(self.bgl)?;
        gpu.destroy_buffer(self.idx_buf)?;
        gpu.destroy_buffer(self.vtx_buf)?;
        gpu.destroy_sampler(self.linear_sampler)?;
        gpu.destroy_texture(self.white_tex)?;
        Ok(())
    }
}

struct FogOfWar2dResources {
    vis_mask_tex: TextureHandle,
    snapshot_tex: TextureHandle,
    explored_tex: TextureHandle,
    explored_dim: [u32; 2],
    linear_sampler: SamplerHandle,
    vtx_buf: BufferHandle,
    idx_buf: BufferHandle,
    fog_ubo: BufferHandle,
    mask_shader: engine_gpu::ShaderHandle,
    mask_pipe: RenderPipelineHandle,
    comp_bgl: BindGroupLayoutHandle,
    comp_bg: BindGroupHandle,
    comp_shader: engine_gpu::ShaderHandle,
    comp_pipe: RenderPipelineHandle,
}

impl FogOfWar2dResources {
    fn new(
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        camera_bgl: BindGroupLayoutHandle,
    ) -> Result<Self, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let vis_mask_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "fow2d_visibility_mask".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            }))?;
            let snapshot_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "fow2d_world_snapshot".to_owned(),
                width,
                height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            }))?;
            let explored_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "fow2d_explored_grid".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            }))?;
            gpu.write_texture_2d(explored_tex, &[0, 0, 0, 255])?;
            let linear_sampler = rb.sampler(gpu.create_sampler(&SamplerDesc {
                label: "fow2d_linear".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            }))?;
            let vtx_cap = u64::from(MAX_VISIBILITY_VERTICES_2D)
                * u64::try_from(std::mem::size_of::<VisibilityVertex2d>()).unwrap_or(16);
            let vtx_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                label: "fow2d_vis_vbo".to_owned(),
                size_bytes: vtx_cap,
                usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
            }))?;
            let idx_cap = u64::from(MAX_VISIBILITY_INDICES_2D) * 4;
            let idx_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                label: "fow2d_vis_ibo".to_owned(),
                size_bytes: idx_cap,
                usage: BufferUsage::INDEX | BufferUsage::COPY_DST,
            }))?;
            let fog_ubo = rb.buf(gpu.create_buffer_init(
                "fow2d_ubo",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&GpuFogOfWar2dUniform::default()),
            ))?;
            let mask_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "visibility_mask_2d_wgsl".to_owned(),
                wgsl: VISIBILITY_MASK_2D_WGSL.to_owned(),
            }))?;
            let vtx_layout = VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<VisibilityVertex2d>())
                    .unwrap_or(16),
                step_mode: VertexStepMode::Vertex,
                attributes: vec![VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: VertexFormat::Float32x4,
                }],
            };
            let mask_pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "visibility_mask_2d_pipe".to_owned(),
                shader: mask_shader,
                vertex_entry: "vs_visibility_mask".to_owned(),
                fragment_entry: Some("fs_visibility_mask".to_owned()),
                bind_group_layouts: vec![camera_bgl],
                vertex_buffers: vec![vtx_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Additive,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            }))?;
            let comp_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "fow2d_comp_bgl".to_owned(),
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
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                ],
            }))?;
            let comp_bg = rb.bg(Self::build_comp_bg(
                gpu,
                comp_bgl,
                snapshot_tex,
                vis_mask_tex,
                explored_tex,
                linear_sampler,
                fog_ubo,
            ))?;
            let comp_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "fog_of_war_2d_wgsl".to_owned(),
                wgsl: FOG_OF_WAR_2D_WGSL.to_owned(),
            }))?;
            let comp_pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "fog_of_war_2d_pipe".to_owned(),
                shader: comp_shader,
                vertex_entry: "vs_fog_of_war".to_owned(),
                fragment_entry: Some("fs_fog_of_war".to_owned()),
                bind_group_layouts: vec![camera_bgl, comp_bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            }))?;
            Ok(Self {
                vis_mask_tex,
                snapshot_tex,
                explored_tex,
                explored_dim: [1, 1],
                linear_sampler,
                vtx_buf,
                idx_buf,
                fog_ubo,
                mask_shader,
                mask_pipe,
                comp_bgl,
                comp_bg,
                comp_shader,
                comp_pipe,
            })
        })
    }

    fn build_comp_bg(
        gpu: &mut GpuDevice,
        layout: BindGroupLayoutHandle,
        snapshot_tex: TextureHandle,
        vis_mask_tex: TextureHandle,
        explored_tex: TextureHandle,
        linear_sampler: SamplerHandle,
        fog_ubo: BufferHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        gpu.create_bind_group(&BindGroupDesc {
            label: "fow2d_comp_bg".to_owned(),
            layout,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(snapshot_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(vis_mask_tex),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(explored_tex),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Sampler(linear_sampler),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Buffer {
                        buffer: fog_ubo,
                        offset: 0,
                        size: None,
                    },
                },
            ],
        })
    }

    fn sync_explored_grid(
        &mut self,
        gpu: &mut GpuDevice,
        grid: Option<&FogOfWarGrid2d>,
    ) -> Result<(), GpuError> {
        let Some(g) = grid else {
            return Ok(());
        };
        let dim = g.dimensions();
        if dim != self.explored_dim {
            let new_tex = gpu.create_texture(&TextureDesc {
                label: "fow2d_explored_grid".to_owned(),
                width: dim[0],
                height: dim[1],
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
                ..TextureDesc::default()
            })?;
            let new_bg = match Self::build_comp_bg(
                gpu,
                self.comp_bgl,
                self.snapshot_tex,
                self.vis_mask_tex,
                new_tex,
                self.linear_sampler,
                self.fog_ubo,
            ) {
                Ok(bg) => bg,
                Err(err) => {
                    let _ = gpu.destroy_texture(new_tex);
                    return Err(err);
                }
            };
            let old_bg = std::mem::replace(&mut self.comp_bg, new_bg);
            let old_tex = std::mem::replace(&mut self.explored_tex, new_tex);
            self.explored_dim = dim;
            gpu.destroy_bind_group(old_bg)?;
            gpu.destroy_texture(old_tex)?;
        }
        let rgba = g.to_rgba8();
        gpu.write_texture_2d(self.explored_tex, &rgba)
    }

    fn resize(&mut self, gpu: &mut GpuDevice, new_w: u32, new_h: u32) -> Result<(), GpuError> {
        let new_vis = gpu.create_texture(&TextureDesc {
            label: "fow2d_visibility_mask".to_owned(),
            width: new_w,
            height: new_h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        })?;
        let new_snap = match gpu.create_texture(&TextureDesc {
            label: "fow2d_world_snapshot".to_owned(),
            width: new_w,
            height: new_h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::COPY_DST | TextureUsage::SAMPLED,
            ..TextureDesc::default()
        }) {
            Ok(t) => t,
            Err(err) => {
                let _ = gpu.destroy_texture(new_vis);
                return Err(err);
            }
        };
        let new_bg = match Self::build_comp_bg(
            gpu,
            self.comp_bgl,
            new_snap,
            new_vis,
            self.explored_tex,
            self.linear_sampler,
            self.fog_ubo,
        ) {
            Ok(bg) => bg,
            Err(err) => {
                let _ = gpu.destroy_texture(new_snap);
                let _ = gpu.destroy_texture(new_vis);
                return Err(err);
            }
        };
        let old_bg = std::mem::replace(&mut self.comp_bg, new_bg);
        let old_snap = std::mem::replace(&mut self.snapshot_tex, new_snap);
        let old_vis = std::mem::replace(&mut self.vis_mask_tex, new_vis);
        gpu.destroy_bind_group(old_bg)?;
        gpu.destroy_texture(old_snap)?;
        gpu.destroy_texture(old_vis)?;
        Ok(())
    }

    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_render_pipeline(self.comp_pipe)?;
        gpu.destroy_shader(self.comp_shader)?;
        gpu.destroy_bind_group(self.comp_bg)?;
        gpu.destroy_bind_group_layout(self.comp_bgl)?;
        gpu.destroy_render_pipeline(self.mask_pipe)?;
        gpu.destroy_shader(self.mask_shader)?;
        gpu.destroy_buffer(self.fog_ubo)?;
        gpu.destroy_buffer(self.idx_buf)?;
        gpu.destroy_buffer(self.vtx_buf)?;
        gpu.destroy_sampler(self.linear_sampler)?;
        gpu.destroy_texture(self.explored_tex)?;
        gpu.destroy_texture(self.snapshot_tex)?;
        gpu.destroy_texture(self.vis_mask_tex)?;
        Ok(())
    }
}

struct Weather2dResources {
    ubo: BufferHandle,
    bgl: BindGroupLayoutHandle,
    bg: BindGroupHandle,
    shader: engine_gpu::ShaderHandle,
    pipe: RenderPipelineHandle,
}

impl Weather2dResources {
    fn new(gpu: &mut GpuDevice, camera_bgl: BindGroupLayoutHandle) -> Result<Self, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let ubo = rb.buf(gpu.create_buffer_init(
                "weather2d_ubo",
                BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                bytemuck::bytes_of(&GpuWeather2dUniform::default()),
            ))?;
            let bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "weather2d_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            }))?;
            let bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "weather2d_bg".to_owned(),
                layout: bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            }))?;
            let shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "weather2d_wgsl".to_owned(),
                wgsl: WEATHER_2D_WGSL.to_owned(),
            }))?;
            let pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "weather2d_pipe".to_owned(),
                shader,
                vertex_entry: "vs_weather_2d".to_owned(),
                fragment_entry: Some("fs_weather_2d".to_owned()),
                bind_group_layouts: vec![camera_bgl, bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::PremultipliedAlpha,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            }))?;
            Ok(Self {
                ubo,
                bgl,
                bg,
                shader,
                pipe,
            })
        })
    }

    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        gpu.destroy_render_pipeline(self.pipe)?;
        gpu.destroy_shader(self.shader)?;
        gpu.destroy_bind_group(self.bg)?;
        gpu.destroy_bind_group_layout(self.bgl)?;
        gpu.destroy_buffer(self.ubo)?;
        Ok(())
    }
}

fn sprite_instance_layout() -> VertexBufferLayout {
    let inst_stride = u64::try_from(std::mem::size_of::<SpriteInstanceGpu>()).unwrap();
    VertexBufferLayout {
        array_stride: inst_stride,
        step_mode: VertexStepMode::Instance,
        attributes: vec![
            VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 16,
                shader_location: 1,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 32,
                shader_location: 2,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 48,
                shader_location: 3,
                format: VertexFormat::Uint32,
            },
            VertexAttribute {
                offset: 52,
                shader_location: 4,
                format: VertexFormat::Float32x3,
            },
            VertexAttribute {
                offset: 64,
                shader_location: 5,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 80,
                shader_location: 6,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 96,
                shader_location: 7,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 112,
                shader_location: 8,
                format: VertexFormat::Float32x4,
            },
        ],
    }
}

fn sprite_normal_instance_layout() -> VertexBufferLayout {
    let inst_stride = u64::try_from(std::mem::size_of::<SpriteInstanceGpu>()).unwrap();
    VertexBufferLayout {
        array_stride: inst_stride,
        step_mode: VertexStepMode::Instance,
        attributes: vec![
            VertexAttribute {
                offset: 0,
                shader_location: 0,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 16,
                shader_location: 1,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 32,
                shader_location: 2,
                format: VertexFormat::Float32x4,
            },
            VertexAttribute {
                offset: 48,
                shader_location: 3,
                format: VertexFormat::Uint32,
            },
            VertexAttribute {
                offset: 52,
                shader_location: 4,
                format: VertexFormat::Float32x3,
            },
        ],
    }
}

const fn sprite_blend_index(blend: BlendMode) -> usize {
    match blend {
        BlendMode::Opaque => 0,
        BlendMode::Additive => 2,
        BlendMode::PremultipliedAlpha => 3,
        _ => 1,
    }
}

const fn sprite_blend_from_index(idx: usize) -> BlendMode {
    match idx {
        0 => BlendMode::Opaque,
        2 => BlendMode::Additive,
        3 => BlendMode::PremultipliedAlpha,
        _ => BlendMode::AlphaBlend,
    }
}

struct StencilMask2dResources {
    stencil_tex: TextureHandle,
    mask_write_pipes: [Option<RenderPipelineHandle>; 8],
    sprite_passthrough_pipes: [RenderPipelineHandle; 4],
    sprite_test_pipes: [[Option<RenderPipelineHandle>; 8]; 4],
    normal_passthrough_pipe: Option<RenderPipelineHandle>,
    normal_test_pipes: [Option<RenderPipelineHandle>; 8],
    sdf_passthrough_pipes: Option<[RenderPipelineHandle; 2]>,
    sdf_text_passthrough_pipe: Option<RenderPipelineHandle>,
    mesh2d_passthrough_pipes: Option<[RenderPipelineHandle; 4]>,
}

impl StencilMask2dResources {
    fn stencil_depth_state() -> DepthState {
        DepthState {
            format: TextureFormat::Depth24PlusStencil8,
            depth_write: false,
            depth_compare: CompareOp::Always,
            ..DepthState::default()
        }
    }

    fn new(
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        sprite_shader: engine_gpu::ShaderHandle,
        camera_bgl: BindGroupLayoutHandle,
        table_bgl: BindGroupLayoutHandle,
    ) -> Result<Self, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let stencil_tex = rb.tex(gpu.create_texture(&TextureDesc {
                label: "renderer2d_stencil_mask".to_owned(),
                width,
                height,
                format: TextureFormat::Depth24PlusStencil8,
                usage: TextureUsage::RENDER_ATTACHMENT,
                ..TextureDesc::default()
            }))?;
            let inst_layout = sprite_instance_layout();
            let make_passthrough = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
                gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: label.to_owned(),
                    shader: sprite_shader,
                    vertex_entry: "vs_main".to_owned(),
                    fragment_entry: Some("fs_main".to_owned()),
                    bind_group_layouts: vec![camera_bgl, table_bgl],
                    vertex_buffers: vec![inst_layout.clone()],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend,
                    }],
                    depth: Some(Self::stencil_depth_state()),
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })
            };
            let sprite_passthrough_pipes = [
                rb.pipe(make_passthrough(
                    gpu,
                    "renderer2d_stencil_opaque",
                    BlendMode::Opaque,
                ))?,
                rb.pipe(make_passthrough(
                    gpu,
                    "renderer2d_stencil_alpha",
                    BlendMode::AlphaBlend,
                ))?,
                rb.pipe(make_passthrough(
                    gpu,
                    "renderer2d_stencil_additive",
                    BlendMode::Additive,
                ))?,
                rb.pipe(make_passthrough(
                    gpu,
                    "renderer2d_stencil_premul",
                    BlendMode::PremultipliedAlpha,
                ))?,
            ];
            Ok(Self {
                stencil_tex,
                mask_write_pipes: [None; 8],
                sprite_passthrough_pipes,
                sprite_test_pipes: [[None; 8]; 4],
                normal_passthrough_pipe: None,
                normal_test_pipes: [None; 8],
                sdf_passthrough_pipes: None,
                sdf_text_passthrough_pipe: None,
                mesh2d_passthrough_pipes: None,
            })
        })
    }

    fn ensure_mask_writer(
        &mut self,
        gpu: &mut GpuDevice,
        sprite_shader: engine_gpu::ShaderHandle,
        camera_bgl: BindGroupLayoutHandle,
        table_bgl: BindGroupLayoutHandle,
        ch: u8,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let idx = usize::from(ch.min(MAX_MASK_CHANNEL));
        if let Some(p) = self.mask_write_pipes[idx] {
            return Ok(p);
        }
        let bit = 1u32 << idx;
        let p = gpu.create_render_pipeline_ext(
            &RenderPipelineDesc {
                label: format!("renderer2d_mask_write_ch{idx}"),
                shader: sprite_shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_mask".to_owned()),
                bind_group_layouts: vec![camera_bgl, table_bgl],
                vertex_buffers: vec![sprite_instance_layout()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(Self::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            },
            &RenderPipelineExt {
                stencil: StencilState::write_reference(bit),
                color_write_mask: ColorWriteMask::NONE,
                ..RenderPipelineExt::default()
            },
        )?;
        self.mask_write_pipes[idx] = Some(p);
        Ok(p)
    }

    fn ensure_sprite_tester(
        &mut self,
        gpu: &mut GpuDevice,
        sprite_shader: engine_gpu::ShaderHandle,
        camera_bgl: BindGroupLayoutHandle,
        table_bgl: BindGroupLayoutHandle,
        blend_idx: usize,
        ch: u8,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let b_idx = blend_idx.min(3);
        let c_idx = usize::from(ch.min(MAX_MASK_CHANNEL));
        if let Some(p) = self.sprite_test_pipes[b_idx][c_idx] {
            return Ok(p);
        }
        let bit = 1u32 << c_idx;
        let p = gpu.create_render_pipeline_ext(
            &RenderPipelineDesc {
                label: format!("renderer2d_mask_test_b{b_idx}_ch{c_idx}"),
                shader: sprite_shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, table_bgl],
                vertex_buffers: vec![sprite_instance_layout()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: sprite_blend_from_index(b_idx),
                }],
                depth: Some(Self::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            },
            &RenderPipelineExt {
                stencil: StencilState::test_equal(bit),
                color_write_mask: ColorWriteMask::ALL,
                ..RenderPipelineExt::default()
            },
        )?;
        self.sprite_test_pipes[b_idx][c_idx] = Some(p);
        Ok(p)
    }

    fn ensure_normal_passthrough(
        &mut self,
        gpu: &mut GpuDevice,
        normal_shader: engine_gpu::ShaderHandle,
        camera_bgl: BindGroupLayoutHandle,
        table_bgl: BindGroupLayoutHandle,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(p) = self.normal_passthrough_pipe {
            return Ok(p);
        }
        let p = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_normals_stencil_passthrough".to_owned(),
            shader: normal_shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![camera_bgl, table_bgl],
            vertex_buffers: vec![sprite_normal_instance_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(Self::stencil_depth_state()),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.normal_passthrough_pipe = Some(p);
        Ok(p)
    }

    fn ensure_normal_tester(
        &mut self,
        gpu: &mut GpuDevice,
        normal_shader: engine_gpu::ShaderHandle,
        camera_bgl: BindGroupLayoutHandle,
        table_bgl: BindGroupLayoutHandle,
        ch: u8,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let idx = usize::from(ch.min(MAX_MASK_CHANNEL));
        if let Some(p) = self.normal_test_pipes[idx] {
            return Ok(p);
        }
        let bit = 1u32 << idx;
        let p = gpu.create_render_pipeline_ext(
            &RenderPipelineDesc {
                label: format!("renderer2d_normals_mask_test_ch{idx}"),
                shader: normal_shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, table_bgl],
                vertex_buffers: vec![sprite_normal_instance_layout()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::AlphaBlend,
                }],
                depth: Some(Self::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            },
            &RenderPipelineExt {
                stencil: StencilState::test_equal(bit),
                color_write_mask: ColorWriteMask::ALL,
                ..RenderPipelineExt::default()
            },
        )?;
        self.normal_test_pipes[idx] = Some(p);
        Ok(p)
    }

    fn ensure_sdf_passthrough(
        &mut self,
        gpu: &mut GpuDevice,
        sdf_shader: engine_gpu::ShaderHandle,
        camera_bgl: BindGroupLayoutHandle,
    ) -> Result<[RenderPipelineHandle; 2], GpuError> {
        if let Some(p) = self.sdf_passthrough_pipes {
            return Ok(p);
        }
        let sdf_stride = u64::try_from(std::mem::size_of::<GpuSdfShape2d>()).unwrap();
        let sdf_layout = VertexBufferLayout {
            array_stride: sdf_stride,
            step_mode: VertexStepMode::Instance,
            attributes: (0u32..7)
                .map(|loc| VertexAttribute {
                    offset: u64::from(loc) * 16,
                    shader_location: loc,
                    format: VertexFormat::Float32x4,
                })
                .collect(),
        };
        let make = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: label.to_owned(),
                shader: sdf_shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl],
                vertex_buffers: vec![sdf_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend,
                }],
                depth: Some(Self::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })
        };
        let p0 = make(
            gpu,
            "renderer2d_sdf_stencil_alpha",
            BlendMode::PremultipliedAlpha,
        )?;
        let p1 = match make(gpu, "renderer2d_sdf_stencil_additive", BlendMode::Additive) {
            Ok(p) => p,
            Err(err) => {
                let _ = gpu.destroy_render_pipeline(p0);
                return Err(err);
            }
        };
        let pair = [p0, p1];
        self.sdf_passthrough_pipes = Some(pair);
        Ok(pair)
    }

    fn ensure_sdf_text_passthrough(
        &mut self,
        gpu: &mut GpuDevice,
        sdf_text_shader: engine_gpu::ShaderHandle,
        camera_bgl: BindGroupLayoutHandle,
        sdf_text_bgl: BindGroupLayoutHandle,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(p) = self.sdf_text_passthrough_pipe {
            return Ok(p);
        }
        let sdf_glyph_stride = u64::try_from(std::mem::size_of::<GpuSdfGlyph2d>()).unwrap();
        let sdf_text_layout = VertexBufferLayout {
            array_stride: sdf_glyph_stride,
            step_mode: VertexStepMode::Instance,
            attributes: (0u32..6)
                .map(|loc| VertexAttribute {
                    offset: u64::from(loc) * 16,
                    shader_location: loc,
                    format: VertexFormat::Float32x4,
                })
                .collect(),
        };
        let p = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_sdf_text_stencil_pipe".to_owned(),
            shader: sdf_text_shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![camera_bgl, sdf_text_bgl],
            vertex_buffers: vec![sdf_text_layout],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: SDF_TEXT_BLEND,
            }],
            depth: Some(Self::stencil_depth_state()),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.sdf_text_passthrough_pipe = Some(p);
        Ok(p)
    }

    fn ensure_mesh2d_passthrough(
        &mut self,
        gpu: &mut GpuDevice,
        mesh2d: &Mesh2dResources,
        camera_bgl: BindGroupLayoutHandle,
    ) -> Result<[RenderPipelineHandle; 4], GpuError> {
        if let Some(p) = self.mesh2d_passthrough_pipes {
            return Ok(p);
        }
        let vtx_layout = VertexBufferLayout {
            array_stride: u64::try_from(std::mem::size_of::<Vertex2d>()).unwrap_or(32),
            step_mode: VertexStepMode::Vertex,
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
                    format: VertexFormat::Float32x4,
                },
            ],
        };
        let make = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: label.to_owned(),
                shader: mesh2d.shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, mesh2d.bgl],
                vertex_buffers: vec![vtx_layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend,
                }],
                depth: Some(Self::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })
        };
        let p_opaque = make(gpu, "mesh2d_stencil_opaque_pipe", BlendMode::Opaque)?;
        let p_alpha = match make(gpu, "mesh2d_stencil_alpha_pipe", BlendMode::AlphaBlend) {
            Ok(p) => p,
            Err(err) => {
                let _ = gpu.destroy_render_pipeline(p_opaque);
                return Err(err);
            }
        };
        let p_add = match make(gpu, "mesh2d_stencil_additive_pipe", BlendMode::Additive) {
            Ok(p) => p,
            Err(err) => {
                let _ = gpu.destroy_render_pipeline(p_alpha);
                let _ = gpu.destroy_render_pipeline(p_opaque);
                return Err(err);
            }
        };
        let p_premul = match make(
            gpu,
            "mesh2d_stencil_premul_pipe",
            BlendMode::PremultipliedAlpha,
        ) {
            Ok(p) => p,
            Err(err) => {
                let _ = gpu.destroy_render_pipeline(p_add);
                let _ = gpu.destroy_render_pipeline(p_alpha);
                let _ = gpu.destroy_render_pipeline(p_opaque);
                return Err(err);
            }
        };
        let quad = [p_opaque, p_alpha, p_add, p_premul];
        self.mesh2d_passthrough_pipes = Some(quad);
        Ok(quad)
    }

    fn resize(&mut self, gpu: &mut GpuDevice, width: u32, height: u32) -> Result<(), GpuError> {
        let new_tex = gpu.create_texture(&TextureDesc {
            label: "renderer2d_stencil_mask".to_owned(),
            width,
            height,
            format: TextureFormat::Depth24PlusStencil8,
            usage: TextureUsage::RENDER_ATTACHMENT,
            ..TextureDesc::default()
        })?;
        let old = std::mem::replace(&mut self.stencil_tex, new_tex);
        gpu.destroy_texture(old)
    }

    fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for p in self.mask_write_pipes.into_iter().flatten() {
            gpu.destroy_render_pipeline(p)?;
        }
        for p in self.sprite_passthrough_pipes {
            gpu.destroy_render_pipeline(p)?;
        }
        for row in self.sprite_test_pipes {
            for p in row.into_iter().flatten() {
                gpu.destroy_render_pipeline(p)?;
            }
        }
        if let Some(p) = self.normal_passthrough_pipe {
            gpu.destroy_render_pipeline(p)?;
        }
        for p in self.normal_test_pipes.into_iter().flatten() {
            gpu.destroy_render_pipeline(p)?;
        }
        if let Some(pair) = self.sdf_passthrough_pipes {
            for p in pair {
                gpu.destroy_render_pipeline(p)?;
            }
        }
        if let Some(p) = self.sdf_text_passthrough_pipe {
            gpu.destroy_render_pipeline(p)?;
        }
        if let Some(pair) = self.mesh2d_passthrough_pipes {
            for p in pair {
                gpu.destroy_render_pipeline(p)?;
            }
        }
        gpu.destroy_texture(self.stencil_tex)?;
        Ok(())
    }
}

struct IndexTexSlot2d {
    generation: u32,
    live: Option<(TextureHandle, [u32; 2])>,
}

struct PaletteStripSlot2d {
    generation: u32,
    live: Option<(TextureHandle, [u32; 2])>,
}

struct IndexedSpriteGpuResources {
    ring: DynamicBufferRing,
    bgl: BindGroupLayoutHandle,
    shader: engine_gpu::ShaderHandle,
    pipes: [RenderPipelineHandle; 4],
    mask_write_pipes: [Option<RenderPipelineHandle>; 8],
    stencil_passthrough_pipes: Option<[RenderPipelineHandle; 4]>,
    stencil_test_pipes: [[Option<RenderPipelineHandle>; 8]; 4],
    pair_bgs: BTreeMap<(u32, u32), BindGroupHandle>,
}

impl IndexedSpriteGpuResources {
    fn new(
        gpu: &mut GpuDevice,
        camera_bgl: BindGroupLayoutHandle,
        max_sprites_per_frame: u32,
    ) -> Result<Self, GpuError> {
        let inst_stride = u64::try_from(std::mem::size_of::<SpriteInstanceGpu>()).unwrap_or(128);
        let ring_bytes = u64::from(max_sprites_per_frame.max(16)) * inst_stride * 2 + 512;
        let ring = DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "renderer2d_indexed_ring".to_owned(),
                bytes_per_frame: ring_bytes,
                frames_in_flight: 2,
                usage: BufferUsage::VERTEX,
            },
        )?;
        let bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "renderer2d_indexed_bgl".to_owned(),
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
        }) {
            Ok(h) => h,
            Err(e) => {
                let _ = ring.destroy(gpu);
                return Err(e);
            }
        };
        let shader = match gpu.create_shader(&ShaderDesc {
            label: "renderer2d_indexed_sprites_wgsl".to_owned(),
            wgsl: INDEXED_SPRITE_2D_WGSL.to_owned(),
        }) {
            Ok(h) => h,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = ring.destroy(gpu);
                return Err(e);
            }
        };
        let layout = sprite_instance_layout();
        let make = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: label.to_owned(),
                shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, bgl],
                vertex_buffers: vec![layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })
        };
        let p0 = match make(gpu, "renderer2d_indexed_opaque", BlendMode::Opaque) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = ring.destroy(gpu);
                return Err(e);
            }
        };
        let p1 = match make(gpu, "renderer2d_indexed_alpha", BlendMode::AlphaBlend) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(p0);
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = ring.destroy(gpu);
                return Err(e);
            }
        };
        let p2 = match make(gpu, "renderer2d_indexed_additive", BlendMode::Additive) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(p1);
                let _ = gpu.destroy_render_pipeline(p0);
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = ring.destroy(gpu);
                return Err(e);
            }
        };
        let p3 = match make(
            gpu,
            "renderer2d_indexed_premul",
            BlendMode::PremultipliedAlpha,
        ) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(p2);
                let _ = gpu.destroy_render_pipeline(p1);
                let _ = gpu.destroy_render_pipeline(p0);
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = ring.destroy(gpu);
                return Err(e);
            }
        };
        let pipes = [p0, p1, p2, p3];
        Ok(Self {
            ring,
            bgl,
            shader,
            pipes,
            mask_write_pipes: [None; 8],
            stencil_passthrough_pipes: None,
            stencil_test_pipes: [[None; 8]; 4],
            pair_bgs: BTreeMap::new(),
        })
    }

    fn bind_group_for_pair(
        &mut self,
        gpu: &mut GpuDevice,
        idx_slot: u32,
        idx_tex: TextureHandle,
        pal_slot: u32,
        pal_tex: TextureHandle,
        nearest_sampler: SamplerHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        let key = (idx_slot, pal_slot);
        if let Some(&bg) = self.pair_bgs.get(&key) {
            return Ok(bg);
        }
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: format!("renderer2d_indexed_bg_{idx_slot}_{pal_slot}"),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(idx_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(nearest_sampler),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(pal_tex),
                },
            ],
        })?;
        self.pair_bgs.insert(key, bg);
        Ok(bg)
    }

    fn invalidate_index_slot(
        &mut self,
        gpu: &mut GpuDevice,
        idx_slot: u32,
    ) -> Result<(), GpuError> {
        let keys: Vec<(u32, u32)> = self
            .pair_bgs
            .keys()
            .copied()
            .filter(|&(i, _)| i == idx_slot)
            .collect();
        for k in keys {
            if let Some(bg) = self.pair_bgs.remove(&k) {
                gpu.destroy_bind_group(bg)?;
            }
        }
        Ok(())
    }

    fn invalidate_palette_slot(
        &mut self,
        gpu: &mut GpuDevice,
        pal_slot: u32,
    ) -> Result<(), GpuError> {
        let keys: Vec<(u32, u32)> = self
            .pair_bgs
            .keys()
            .copied()
            .filter(|&(_, p)| p == pal_slot)
            .collect();
        for k in keys {
            if let Some(bg) = self.pair_bgs.remove(&k) {
                gpu.destroy_bind_group(bg)?;
            }
        }
        Ok(())
    }

    fn ensure_mask_writer(
        &mut self,
        gpu: &mut GpuDevice,
        camera_bgl: BindGroupLayoutHandle,
        ch: u8,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let idx = usize::from(ch.min(MAX_MASK_CHANNEL));
        if let Some(p) = self.mask_write_pipes[idx] {
            return Ok(p);
        }
        let bit = 1u32 << idx;
        let p = gpu.create_render_pipeline_ext(
            &RenderPipelineDesc {
                label: format!("renderer2d_indexed_mask_write_ch{idx}"),
                shader: self.shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_mask".to_owned()),
                bind_group_layouts: vec![camera_bgl, self.bgl],
                vertex_buffers: vec![sprite_instance_layout()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Opaque,
                }],
                depth: Some(StencilMask2dResources::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            },
            &RenderPipelineExt {
                stencil: StencilState::write_reference(bit),
                color_write_mask: ColorWriteMask::NONE,
                ..RenderPipelineExt::default()
            },
        )?;
        self.mask_write_pipes[idx] = Some(p);
        Ok(p)
    }

    fn ensure_stencil_passthrough(
        &mut self,
        gpu: &mut GpuDevice,
        camera_bgl: BindGroupLayoutHandle,
    ) -> Result<[RenderPipelineHandle; 4], GpuError> {
        if let Some(p) = self.stencil_passthrough_pipes {
            return Ok(p);
        }
        let layout = sprite_instance_layout();
        let make = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: label.to_owned(),
                shader: self.shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, self.bgl],
                vertex_buffers: vec![layout.clone()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend,
                }],
                depth: Some(StencilMask2dResources::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })
        };
        let p0 = make(gpu, "renderer2d_indexed_stencil_opaque", BlendMode::Opaque)?;
        let p1 = match make(
            gpu,
            "renderer2d_indexed_stencil_alpha",
            BlendMode::AlphaBlend,
        ) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(p0);
                return Err(e);
            }
        };
        let p2 = match make(
            gpu,
            "renderer2d_indexed_stencil_additive",
            BlendMode::Additive,
        ) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(p1);
                let _ = gpu.destroy_render_pipeline(p0);
                return Err(e);
            }
        };
        let p3 = match make(
            gpu,
            "renderer2d_indexed_stencil_premul",
            BlendMode::PremultipliedAlpha,
        ) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(p2);
                let _ = gpu.destroy_render_pipeline(p1);
                let _ = gpu.destroy_render_pipeline(p0);
                return Err(e);
            }
        };
        let quad = [p0, p1, p2, p3];
        self.stencil_passthrough_pipes = Some(quad);
        Ok(quad)
    }

    fn ensure_stencil_tester(
        &mut self,
        gpu: &mut GpuDevice,
        camera_bgl: BindGroupLayoutHandle,
        blend_idx: usize,
        ch: u8,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let b_idx = blend_idx.min(3);
        let c_idx = usize::from(ch.min(MAX_MASK_CHANNEL));
        if let Some(p) = self.stencil_test_pipes[b_idx][c_idx] {
            return Ok(p);
        }
        let bit = 1u32 << c_idx;
        let p = gpu.create_render_pipeline_ext(
            &RenderPipelineDesc {
                label: format!("renderer2d_indexed_mask_test_b{b_idx}_ch{c_idx}"),
                shader: self.shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, self.bgl],
                vertex_buffers: vec![sprite_instance_layout()],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: sprite_blend_from_index(b_idx),
                }],
                depth: Some(StencilMask2dResources::stencil_depth_state()),
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            },
            &RenderPipelineExt {
                stencil: StencilState::test_equal(bit),
                color_write_mask: ColorWriteMask::ALL,
                ..RenderPipelineExt::default()
            },
        )?;
        self.stencil_test_pipes[b_idx][c_idx] = Some(p);
        Ok(p)
    }

    fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for (_, bg) in std::mem::take(&mut self.pair_bgs) {
            gpu.destroy_bind_group(bg)?;
        }
        for p in self.mask_write_pipes.into_iter().flatten() {
            gpu.destroy_render_pipeline(p)?;
        }
        if let Some(triple) = self.stencil_passthrough_pipes {
            for p in triple {
                gpu.destroy_render_pipeline(p)?;
            }
        }
        for row in self.stencil_test_pipes {
            for p in row.into_iter().flatten() {
                gpu.destroy_render_pipeline(p)?;
            }
        }
        for p in self.pipes {
            gpu.destroy_render_pipeline(p)?;
        }
        gpu.destroy_shader(self.shader)?;
        gpu.destroy_bind_group_layout(self.bgl)?;
        self.ring.destroy(gpu)?;
        Ok(())
    }
}

/// Complete lean 2D renderer built exclusively on [`engine_gpu`].
pub struct Renderer2d {
    config: Renderer2dConfig,
    features: RenderFeatureRegistry,
    table: TextureTable,
    slot_textures: std::collections::BTreeMap<u32, TextureHandle>,
    slot_texture_dims: std::collections::BTreeMap<u32, [u32; 2]>,
    quad_ib: BufferHandle,
    camera_ubo: BufferHandle,
    camera_bgl: BindGroupLayoutHandle,
    camera_bg: BindGroupHandle,
    instance_ring: DynamicBufferRing,
    sdf_ring: DynamicBufferRing,
    sdf_text_ring: DynamicBufferRing,
    sprite_shader: engine_gpu::ShaderHandle,
    pipe_opaque: RenderPipelineHandle,
    pipe_alpha: RenderPipelineHandle,
    pipe_additive: RenderPipelineHandle,
    pipe_premultiplied: RenderPipelineHandle,
    normal_shader: engine_gpu::ShaderHandle,
    normal_pipe: RenderPipelineHandle,
    sdf_shader: engine_gpu::ShaderHandle,
    sdf_pipe_alpha: RenderPipelineHandle,
    sdf_pipe_additive: RenderPipelineHandle,
    sdf_text_bgl: BindGroupLayoutHandle,
    sdf_text_shader: engine_gpu::ShaderHandle,
    sdf_text_pipe: RenderPipelineHandle,
    sdf_font_atlases: Vec<(TextureHandle, BindGroupHandle)>,
    scene_color: TextureHandle,
    scene_normal: TextureHandle,
    lit_color: TextureHandle,
    normal_light_height_px: f32,
    nearest_sampler: SamplerHandle,
    lighting: Option<LightingResources>,
    retired_lighting: Vec<LightingResources>,
    postfx: PostFx2dResources,
    water: Option<Water2dResources>,
    distortion: Option<Distortion2dResources>,
    mesh2d: Option<Mesh2dResources>,
    fog_of_war: Option<FogOfWar2dResources>,
    weather: Option<Weather2dResources>,
    stencil: Option<StencilMask2dResources>,
    shadow: Option<Shadow2dGpuResources>,
    look: Option<Look2dGpuResources>,
    oblique: Option<Oblique2dResources>,
    grade_luts: Vec<GradeLutSlot2d>,
    flash_limiter: FlashLimiter2d,
    index_textures: Vec<IndexTexSlot2d>,
    palette_strips: Vec<PaletteStripSlot2d>,
    indexed_gpu: Option<IndexedSpriteGpuResources>,
    present_bgl: BindGroupLayoutHandle,
    present_shader: engine_gpu::ShaderHandle,
    present_pipes: Vec<(TextureFormat, RenderPipelineHandle)>,
    composite_upscaler: Option<CompositeUpscaler2d>,
    world_bloom: Option<crate::bloom_post2d::WorldBloom2dPass>,
    post_effects: Option<crate::bloom_post2d::PostScreenEffects2dPass>,
    post_lights: Option<crate::post_lights_resolve2d::PostLights2dPass>,
    post_resolve: Option<crate::post_lights_resolve2d::PostResolve2dPass>,
}

impl Renderer2d {
    /// Initializes the lean 2D renderer on `gpu`.
    pub fn new(gpu: &mut GpuDevice, config: Renderer2dConfig) -> Result<Self, GpuError> {
        if config.width == 0 || config.height == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "Renderer2dConfig.width/height",
                detail: format!(
                    "viewport dimensions must be >= 1, got {}x{}",
                    config.width, config.height
                ),
            });
        }
        let max_dim = gpu.capabilities().max_texture_dimension_2d;
        if config.width > max_dim || config.height > max_dim {
            return Err(GpuError::SizeOutOfBounds {
                label: "renderer2d_scene_color".to_owned(),
                requested: u64::from(config.width.max(config.height)),
                limit: u64::from(max_dim),
            });
        }
        let mut features = RenderFeatureRegistry::new();
        features.register(Box::new(CoreSprites2dFeature))?;
        if config.include_lighting_feature {
            features.register(Box::new(DynamicLighting2dFeature))?;
        }

        let mut table_slot: Option<TextureTable> = None;
        let mut inst_ring_slot: Option<DynamicBufferRing> = None;
        let mut sdf_ring_slot: Option<DynamicBufferRing> = None;
        let mut sdf_text_ring_slot: Option<DynamicBufferRing> = None;
        let mut lighting_slot: Option<LightingResources> = None;
        let mut postfx_slot: Option<PostFx2dResources> = None;

        let init_res = ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let table = TextureTable::new(
                gpu,
                &TextureTableDesc {
                    label: "renderer2d_sprites".to_owned(),
                    max_slots: SPRITE_TABLE_SLOTS,
                    retirement_frames: 2,
                    force_mode: config.force_table_mode,
                    ..TextureTableDesc::default()
                },
            )?;
            let table_mode = table.mode();
            let table_bgl = table.bind_group_layout();
            table_slot = Some(table);

            let quad_indices: [u16; 6] = [0, 1, 2, 0, 2, 3];
            let quad_ib = rb.buf(gpu.create_buffer_init(
                "renderer2d_quad_ib",
                BufferUsage::INDEX,
                bytemuck::cast_slice(&quad_indices),
            ))?;

            let camera_ubo = rb.buf(gpu.create_buffer(&BufferDesc {
                label: "renderer2d_camera_ubo".to_owned(),
                size_bytes: 16,
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            }))?;
            let camera_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "renderer2d_camera_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            }))?;
            let camera_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                label: "renderer2d_camera_bg".to_owned(),
                layout: camera_bgl,
                entries: vec![BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: camera_ubo,
                        offset: 0,
                        size: None,
                    },
                }],
            }))?;

            let inst_stride = u64::try_from(std::mem::size_of::<SpriteInstanceGpu>()).unwrap();
            // Reserve 3x slots per frame so albedo + normal-mapped + stencil-mask sprite passes fit inside one ring.
            let ring_bytes_per_frame = u64::from(config.max_sprites_per_frame.max(16))
                .checked_mul(inst_stride * 3)
                .and_then(|b| b.checked_add(512))
                .ok_or(GpuError::ArithmeticOverflow {
                    context: "renderer2d_instance_ring::bytes_per_frame",
                })?;
            inst_ring_slot = Some(DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "renderer2d_instance_ring".to_owned(),
                    bytes_per_frame: ring_bytes_per_frame,
                    frames_in_flight: 2,
                    usage: BufferUsage::VERTEX,
                },
            )?);

            let sprite_wgsl = match table_mode {
                ResourceTableMode::NativeBindingArray => SPRITE_BINDING_ARRAY_WGSL,
                _ => SPRITE_BOUNDED_WGSL,
            };
            let sprite_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "renderer2d_sprites_wgsl".to_owned(),
                wgsl: sprite_wgsl.to_owned(),
            }))?;

            let normal_inst_layout = sprite_normal_instance_layout();
            let inst_layout = sprite_instance_layout();

            let make_pipe = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
                gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: label.to_owned(),
                    shader: sprite_shader,
                    vertex_entry: "vs_main".to_owned(),
                    fragment_entry: Some("fs_main".to_owned()),
                    bind_group_layouts: vec![camera_bgl, table_bgl],
                    vertex_buffers: vec![inst_layout.clone()],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })
            };
            let pipe_opaque = rb.pipe(make_pipe(gpu, "renderer2d_opaque", BlendMode::Opaque))?;
            let pipe_alpha = rb.pipe(make_pipe(gpu, "renderer2d_alpha", BlendMode::AlphaBlend))?;
            let pipe_additive =
                rb.pipe(make_pipe(gpu, "renderer2d_additive", BlendMode::Additive))?;
            let pipe_premultiplied = rb.pipe(make_pipe(
                gpu,
                "renderer2d_premul",
                BlendMode::PremultipliedAlpha,
            ))?;

            let normal_wgsl = match table_mode {
                ResourceTableMode::NativeBindingArray => SPRITE_NORMAL_BINDING_ARRAY_WGSL,
                _ => SPRITE_NORMAL_BOUNDED_WGSL,
            };
            let normal_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "renderer2d_normals_wgsl".to_owned(),
                wgsl: normal_wgsl.to_owned(),
            }))?;
            let normal_pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "renderer2d_normals_alpha".to_owned(),
                shader: normal_shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, table_bgl],
                vertex_buffers: vec![normal_inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::AlphaBlend,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            }))?;

            let sdf_stride = u64::try_from(std::mem::size_of::<GpuSdfShape2d>()).unwrap();
            let sdf_ring_bytes =
                u64::from(config.max_sprites_per_frame.clamp(256, 4096)) * sdf_stride + 256;
            sdf_ring_slot = Some(DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "renderer2d_sdf_ring".to_owned(),
                    bytes_per_frame: sdf_ring_bytes,
                    frames_in_flight: 2,
                    usage: BufferUsage::VERTEX,
                },
            )?);
            let sdf_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "renderer2d_sdf_wgsl".to_owned(),
                wgsl: SDF_SHAPE_2D_WGSL.to_owned(),
            }))?;
            let sdf_layout = VertexBufferLayout {
                array_stride: sdf_stride,
                step_mode: VertexStepMode::Instance,
                attributes: (0u32..7)
                    .map(|loc| VertexAttribute {
                        offset: u64::from(loc) * 16,
                        shader_location: loc,
                        format: VertexFormat::Float32x4,
                    })
                    .collect(),
            };
            let make_sdf_pipe = |gpu: &mut GpuDevice, label: &str, blend: BlendMode| {
                gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: label.to_owned(),
                    shader: sdf_shader,
                    vertex_entry: "vs_main".to_owned(),
                    fragment_entry: Some("fs_main".to_owned()),
                    bind_group_layouts: vec![camera_bgl],
                    vertex_buffers: vec![sdf_layout.clone()],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })
            };
            let sdf_pipe_alpha = rb.pipe(make_sdf_pipe(
                gpu,
                "renderer2d_sdf_alpha",
                BlendMode::PremultipliedAlpha,
            ))?;
            let sdf_pipe_additive = rb.pipe(make_sdf_pipe(
                gpu,
                "renderer2d_sdf_additive",
                BlendMode::Additive,
            ))?;

            let sdf_glyph_stride = u64::try_from(std::mem::size_of::<GpuSdfGlyph2d>()).unwrap();
            sdf_text_ring_slot = Some(DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "renderer2d_sdf_text_ring".to_owned(),
                    bytes_per_frame: u64::from(MAX_SDF_GLYPHS_2D) * sdf_glyph_stride + 256,
                    frames_in_flight: 2,
                    usage: BufferUsage::VERTEX,
                },
            )?);
            let sdf_text_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "renderer2d_sdf_text_bgl".to_owned(),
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
            }))?;
            let sdf_text_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "renderer2d_sdf_text_wgsl".to_owned(),
                wgsl: SDF_TEXT_2D_WGSL.to_owned(),
            }))?;
            let sdf_text_layout = VertexBufferLayout {
                array_stride: sdf_glyph_stride,
                step_mode: VertexStepMode::Instance,
                attributes: (0u32..6)
                    .map(|loc| VertexAttribute {
                        offset: u64::from(loc) * 16,
                        shader_location: loc,
                        format: VertexFormat::Float32x4,
                    })
                    .collect(),
            };
            let sdf_text_pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "renderer2d_sdf_text_pipe".to_owned(),
                shader: sdf_text_shader,
                vertex_entry: "vs_main".to_owned(),
                fragment_entry: Some("fs_main".to_owned()),
                bind_group_layouts: vec![camera_bgl, sdf_text_bgl],
                vertex_buffers: vec![sdf_text_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: SDF_TEXT_BLEND,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            }))?;

            let scene_color = rb.tex(gpu.create_texture(&TextureDesc {
                label: "renderer2d_scene_color".to_owned(),
                width: config.width,
                height: config.height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            }))?;
            let scene_normal = rb.tex(gpu.create_texture(&TextureDesc {
                label: "renderer2d_scene_normal".to_owned(),
                width: config.width,
                height: config.height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            }))?;
            let lit_color = rb.tex(gpu.create_texture(&TextureDesc {
                label: "renderer2d_lit_color".to_owned(),
                width: config.width,
                height: config.height,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::RENDER_ATTACHMENT
                    | TextureUsage::SAMPLED
                    | TextureUsage::COPY_SRC,
                ..TextureDesc::default()
            }))?;
            let nearest_sampler = rb.sampler(gpu.create_sampler(&SamplerDesc {
                label: "renderer2d_nearest".to_owned(),
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            }))?;

            if config.include_lighting_feature {
                lighting_slot = Some(Self::init_lighting(
                    gpu,
                    scene_color,
                    scene_normal,
                    nearest_sampler,
                )?);
            }
            postfx_slot = Some(PostFx2dResources::new(
                gpu,
                config.width,
                config.height,
                scene_color,
                lit_color,
            )?);

            let present_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "renderer2d_present_bgl".to_owned(),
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
            }))?;
            let present_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                label: "renderer2d_present_wgsl".to_owned(),
                wgsl: PRESENT_NEAREST_WGSL.to_owned(),
            }))?;

            Ok(Self {
                config,
                features,
                table: table_slot.take().expect("table initialized"),
                slot_textures: std::collections::BTreeMap::new(),
                slot_texture_dims: std::collections::BTreeMap::new(),
                quad_ib,
                camera_ubo,
                camera_bgl,
                camera_bg,
                instance_ring: inst_ring_slot.take().expect("instance_ring initialized"),
                sdf_ring: sdf_ring_slot.take().expect("sdf_ring initialized"),
                sdf_text_ring: sdf_text_ring_slot
                    .take()
                    .expect("sdf_text_ring initialized"),
                sprite_shader,
                pipe_opaque,
                pipe_alpha,
                pipe_additive,
                pipe_premultiplied,
                normal_shader,
                normal_pipe,
                sdf_shader,
                sdf_pipe_alpha,
                sdf_pipe_additive,
                sdf_text_bgl,
                sdf_text_shader,
                sdf_text_pipe,
                sdf_font_atlases: Vec::new(),
                scene_color,
                scene_normal,
                lit_color,
                normal_light_height_px: 24.0,
                nearest_sampler,
                lighting: lighting_slot.take(),
                retired_lighting: Vec::new(),
                postfx: postfx_slot.take().expect("postfx initialized"),
                water: None,
                distortion: None,
                mesh2d: None,
                fog_of_war: None,
                weather: None,
                stencil: None,
                shadow: None,
                look: None,
                oblique: None,
                grade_luts: Vec::new(),
                flash_limiter: FlashLimiter2d::new(),
                index_textures: Vec::new(),
                palette_strips: Vec::new(),
                indexed_gpu: None,
                present_bgl,
                present_shader,
                present_pipes: Vec::new(),
                composite_upscaler: None,
                world_bloom: None,
                post_effects: None,
                post_lights: None,
                post_resolve: None,
            })
        });

        if init_res.is_err() {
            if let Some(p) = postfx_slot {
                let _ = p.destroy(gpu);
            }
            if let Some(l) = lighting_slot {
                let _ = l.destroy(gpu);
            }
            if let Some(r) = sdf_text_ring_slot {
                let _ = r.destroy(gpu);
            }
            if let Some(r) = sdf_ring_slot {
                let _ = r.destroy(gpu);
            }
            if let Some(r) = inst_ring_slot {
                let _ = r.destroy(gpu);
            }
            if let Some(t) = table_slot {
                let _ = t.destroy(gpu);
            }
        }
        init_res
    }

    fn init_lighting(
        gpu: &mut GpuDevice,
        scene_color: TextureHandle,
        scene_normal: TextureHandle,
        sampler: SamplerHandle,
    ) -> Result<LightingResources, GpuError> {
        ResourceInitRollback2d::run(gpu, |gpu, rb| {
            let block_size = u64::try_from(std::mem::size_of::<GpuLighting2dBlock>()).unwrap();
            if gpu.capabilities().has_compute && gpu.capabilities().has_storage_buffers {
                let raw_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                    label: "lighting2d_raw_storage".to_owned(),
                    size_bytes: block_size,
                    usage: BufferUsage::STORAGE | BufferUsage::COPY_DST,
                }))?;
                let prep_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                    label: "lighting2d_prepared_storage".to_owned(),
                    size_bytes: block_size,
                    usage: BufferUsage::STORAGE,
                }))?;
                let prep_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                    label: "lighting2d_prep_bgl".to_owned(),
                    entries: vec![
                        BindGroupLayoutEntry {
                            binding: 0,
                            visibility: ShaderStages::COMPUTE,
                            kind: BindingKind::StorageBufferReadOnly,
                            array_count: None,
                        },
                        BindGroupLayoutEntry {
                            binding: 1,
                            visibility: ShaderStages::COMPUTE,
                            kind: BindingKind::StorageBufferReadWrite,
                            array_count: None,
                        },
                    ],
                }))?;
                let prep_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "lighting2d_prep_bg".to_owned(),
                    layout: prep_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: raw_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Buffer {
                                buffer: prep_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                    ],
                }))?;
                let prep_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                    label: "lighting2d_compute_prep".to_owned(),
                    wgsl: LIGHTING_COMPUTE_PREP_WGSL.to_owned(),
                }))?;
                let prep_pipe = rb.cpipe(gpu.create_compute_pipeline(&ComputePipelineDesc {
                    label: "lighting2d_prep_pipe".to_owned(),
                    shader: prep_shader,
                    entry_point: "cs_prepare_lights".to_owned(),
                    bind_group_layouts: vec![prep_bgl],
                }))?;

                let lit_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                    label: "lighting2d_storage_bgl".to_owned(),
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
                            kind: BindingKind::StorageBufferReadOnly,
                            array_count: None,
                        },
                        BindGroupLayoutEntry {
                            binding: 3,
                            visibility: ShaderStages::FRAGMENT,
                            kind: BindingKind::Texture2d,
                            array_count: None,
                        },
                    ],
                }))?;
                let lit_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "lighting2d_storage_bg".to_owned(),
                    layout: lit_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(scene_color),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: prep_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Texture(scene_normal),
                        },
                    ],
                }))?;
                let lit_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                    label: "lighting2d_composite_storage".to_owned(),
                    wgsl: LIGHTING_COMPOSITE_STORAGE_WGSL.to_owned(),
                }))?;
                let lit_pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: "lighting2d_storage_pipe".to_owned(),
                    shader: lit_shader,
                    vertex_entry: "vs_fullscreen".to_owned(),
                    fragment_entry: Some("fs_lit".to_owned()),
                    bind_group_layouts: vec![lit_bgl],
                    vertex_buffers: vec![],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                }))?;
                Ok(LightingResources::ComputeStorage {
                    raw_buf,
                    prep_buf,
                    prep_bgl,
                    prep_shader,
                    prep_pipe,
                    prep_bg,
                    lit_bgl,
                    lit_shader,
                    lit_pipe,
                    lit_bg,
                })
            } else {
                let ubo_buf = rb.buf(gpu.create_buffer(&BufferDesc {
                    label: "lighting2d_uniform_fallback".to_owned(),
                    size_bytes: block_size,
                    usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                }))?;
                let lit_bgl = rb.bgl(gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                    label: "lighting2d_ubo_bgl".to_owned(),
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
                            kind: BindingKind::UniformBuffer,
                            array_count: None,
                        },
                        BindGroupLayoutEntry {
                            binding: 3,
                            visibility: ShaderStages::FRAGMENT,
                            kind: BindingKind::Texture2d,
                            array_count: None,
                        },
                    ],
                }))?;
                let lit_bg = rb.bg(gpu.create_bind_group(&BindGroupDesc {
                    label: "lighting2d_ubo_bg".to_owned(),
                    layout: lit_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Texture(scene_color),
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Sampler(sampler),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Buffer {
                                buffer: ubo_buf,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 3,
                            resource: BindingResource::Texture(scene_normal),
                        },
                    ],
                }))?;
                let lit_shader = rb.shader(gpu.create_shader(&ShaderDesc {
                    label: "lighting2d_composite_uniform".to_owned(),
                    wgsl: LIGHTING_COMPOSITE_UNIFORM_WGSL.to_owned(),
                }))?;
                let lit_pipe = rb.pipe(gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: "lighting2d_ubo_pipe".to_owned(),
                    shader: lit_shader,
                    vertex_entry: "vs_fullscreen".to_owned(),
                    fragment_entry: Some("fs_lit".to_owned()),
                    bind_group_layouts: vec![lit_bgl],
                    vertex_buffers: vec![],
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                }))?;
                Ok(LightingResources::UniformFallback {
                    ubo_buf,
                    lit_bgl,
                    lit_shader,
                    lit_pipe,
                    lit_bg,
                })
            }
        })
    }

    /// Number of free user sprite texture slots currently available for immediate registration.
    #[must_use]
    pub fn available_sprite_texture_slots(&self) -> u32 {
        self.table
            .max_slots()
            .saturating_sub(1)
            .saturating_sub(self.table.live_count())
            .saturating_sub(self.table.pending_retired_count())
    }

    /// Uploads an RGBA8 sprite texture and registers it in the logical [`TextureTable`].
    pub fn register_rgba8_texture(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> Result<TextureSlotHandle, GpuError> {
        let tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(tex, rgba8) {
            let _ = gpu.destroy_texture(tex);
            return Err(err);
        }
        let slot = match self.table.insert(gpu, tex) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_texture(tex);
                return Err(err);
            }
        };
        self.slot_textures.insert(slot.index(), tex);
        self.slot_texture_dims
            .insert(slot.index(), [width.max(1), height.max(1)]);
        Ok(slot)
    }

    /// Uploads a linearly filtered RGBA8 SDF font atlas for resolution-independent [`crate::SdfFont2d`]
    /// vector text rendering (automatically cleaned up in [`Self::destroy`]).
    pub fn register_sdf_font_atlas(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> Result<SdfFontHandle2d, GpuError> {
        let idx = u32::try_from(self.sdf_font_atlases.len()).map_err(|_| {
            GpuError::ArithmeticOverflow {
                context: "register_sdf_font_atlas::index",
            }
        })?;
        let tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(tex, rgba8) {
            let _ = gpu.destroy_texture(tex);
            return Err(err);
        }
        let bg = match gpu.create_bind_group(&BindGroupDesc {
            label: format!("{label}_sdf_bg"),
            layout: self.sdf_text_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(self.postfx.linear_sampler),
                },
            ],
        }) {
            Ok(bg) => bg,
            Err(err) => {
                let _ = gpu.destroy_texture(tex);
                return Err(err);
            }
        };
        self.sdf_font_atlases.push((tex, bg));
        Ok(SdfFontHandle2d(idx))
    }

    /// Hot-replaces the RGBA8 texture behind an existing live [`TextureSlotHandle`] (e.g. for
    /// runtime palette swaps or seasonal tileset changes) without invalidating the slot handle,
    /// destroying the superseded GPU texture immediately.
    pub fn replace_rgba8_texture(
        &mut self,
        gpu: &mut GpuDevice,
        slot: TextureSlotHandle,
        label: &str,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) -> Result<(), GpuError> {
        let new_tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width,
            height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(new_tex, rgba8) {
            let _ = gpu.destroy_texture(new_tex);
            return Err(err);
        }
        if let Err(err) = self.table.replace(gpu, slot, new_tex) {
            let _ = gpu.destroy_texture(new_tex);
            return Err(err);
        }
        if let Some(mesh2d) = self.mesh2d.as_mut() {
            mesh2d.invalidate_slot(gpu, slot.index())?;
        }
        if let Some(oblique) = self.oblique.as_mut() {
            oblique.invalidate_slot(gpu, slot.index())?;
        }
        if let Some(look) = self.look.as_mut() {
            look.invalidate_fog_noise_slot(gpu, slot.index());
        }
        self.slot_texture_dims
            .insert(slot.index(), [width.max(1), height.max(1)]);
        if let Some(old_tex) = self.slot_textures.insert(slot.index(), new_tex) {
            gpu.destroy_texture(old_tex)?;
        }
        Ok(())
    }

    /// Unregisters a live [`TextureSlotHandle`] from the sprite [`TextureTable`], invalidates any
    /// cached 2D mesh bind group for that slot, and destroys the underlying GPU texture cleanly.
    pub fn unregister_rgba8_texture(
        &mut self,
        gpu: &mut GpuDevice,
        slot: TextureSlotHandle,
    ) -> Result<(), GpuError> {
        self.table.remove(gpu, slot)?;
        if let Some(mesh2d) = self.mesh2d.as_mut() {
            mesh2d.invalidate_slot(gpu, slot.index())?;
        }
        if let Some(oblique) = self.oblique.as_mut() {
            oblique.invalidate_slot(gpu, slot.index())?;
        }
        if let Some(look) = self.look.as_mut() {
            look.invalidate_fog_noise_slot(gpu, slot.index());
        }
        self.slot_texture_dims.remove(&slot.index());
        if let Some(old_tex) = self.slot_textures.remove(&slot.index()) {
            gpu.destroy_texture(old_tex)?;
        }
        Ok(())
    }

    /// Uploads a 1-byte/texel `TextureFormat::R8Unorm` index texture from an [`IndexedImage2d`]
    /// for GPU [`IndexedSprite2d`] rendering (1/4 the VRAM of an expanded RGBA8 sprite).
    pub fn register_index_texture(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        image: &IndexedImage2d,
    ) -> Result<IndexTextureHandle2d, GpuError> {
        let tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width: image.width,
            height: image.height,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(tex, &image.indices) {
            let _ = gpu.destroy_texture(tex);
            return Err(err);
        }
        if let Some((free_idx, slot)) = self
            .index_textures
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.live.is_none() && s.generation < u32::MAX)
        {
            slot.generation = slot.generation.saturating_add(1);
            slot.live = Some((tex, [image.width, image.height]));
            return Ok(IndexTextureHandle2d {
                index: u32::try_from(free_idx).unwrap_or(0),
                generation: slot.generation,
            });
        }
        let idx = u32::try_from(self.index_textures.len()).map_err(|_| {
            let _ = gpu.destroy_texture(tex);
            GpuError::ArithmeticOverflow {
                context: "register_index_texture::index",
            }
        })?;
        self.index_textures.push(IndexTexSlot2d {
            generation: 1,
            live: Some((tex, [image.width, image.height])),
        });
        Ok(IndexTextureHandle2d {
            index: idx,
            generation: 1,
        })
    }

    /// Replaces the `R8Unorm` index texture behind a live [`IndexTextureHandle2d`], invalidating
    /// any cached `(index, palette)` bind groups cleanly before destroying the old texture.
    pub fn replace_index_texture(
        &mut self,
        gpu: &mut GpuDevice,
        handle: IndexTextureHandle2d,
        label: &str,
        image: &IndexedImage2d,
    ) -> Result<(), GpuError> {
        let idx_usize =
            usize::try_from(handle.index()).map_err(|_| GpuError::InvalidDescriptor {
                field: "IndexTextureHandle2d",
                detail: "invalid index texture handle".to_owned(),
            })?;
        let has_live = self
            .index_textures
            .get(idx_usize)
            .is_some_and(|s| s.generation == handle.generation() && s.live.is_some());
        if !has_live {
            return Err(GpuError::InvalidDescriptor {
                field: "IndexTextureHandle2d",
                detail: "stale or unregistered IndexTextureHandle2d".to_owned(),
            });
        }
        if self.index_textures[idx_usize]
            .live
            .is_some_and(|(_, dims)| dims == [image.width, image.height])
            && let Some((existing_tex, _)) = self.index_textures[idx_usize].live
        {
            return gpu.write_texture_2d(existing_tex, &image.indices);
        }
        let new_tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width: image.width,
            height: image.height,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(new_tex, &image.indices) {
            let _ = gpu.destroy_texture(new_tex);
            return Err(err);
        }
        if let Some(igpu) = self.indexed_gpu.as_mut() {
            igpu.invalidate_index_slot(gpu, handle.index())?;
        }
        if let Some((old_tex, _)) = self.index_textures[idx_usize]
            .live
            .replace((new_tex, [image.width, image.height]))
        {
            gpu.destroy_texture(old_tex)?;
        }
        Ok(())
    }

    /// Unregisters a live [`IndexTextureHandle2d`] and destroys its GPU texture and cached bind groups.
    pub fn unregister_index_texture(
        &mut self,
        gpu: &mut GpuDevice,
        handle: IndexTextureHandle2d,
    ) -> Result<(), GpuError> {
        let idx_usize =
            usize::try_from(handle.index()).map_err(|_| GpuError::InvalidDescriptor {
                field: "IndexTextureHandle2d",
                detail: "invalid index texture handle".to_owned(),
            })?;
        let Some(slot) = self.index_textures.get_mut(idx_usize) else {
            return Err(GpuError::InvalidDescriptor {
                field: "IndexTextureHandle2d",
                detail: "out-of-range IndexTextureHandle2d".to_owned(),
            });
        };
        if slot.generation != handle.generation() || slot.live.is_none() {
            return Err(GpuError::InvalidDescriptor {
                field: "IndexTextureHandle2d",
                detail: "stale or already unregistered IndexTextureHandle2d".to_owned(),
            });
        }
        let old = slot.live.take();
        slot.generation = slot.generation.saturating_add(1);
        if let Some(igpu) = self.indexed_gpu.as_mut() {
            igpu.invalidate_index_slot(gpu, handle.index())?;
        }
        if let Some((tex, _)) = old {
            gpu.destroy_texture(tex)?;
        }
        Ok(())
    }

    /// Uploads a multi-row `TextureFormat::Rgba8Unorm` [`PaletteStrip2d`] for GPU
    /// [`IndexedSprite2d`] rendering.
    pub fn register_palette_strip(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        strip: &PaletteStrip2d,
    ) -> Result<PaletteTextureHandle2d, GpuError> {
        let tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width: strip.colors_per_row,
            height: strip.row_count,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(tex, &strip.rgba8) {
            let _ = gpu.destroy_texture(tex);
            return Err(err);
        }
        if let Some((free_idx, slot)) = self
            .palette_strips
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.live.is_none() && s.generation < u32::MAX)
        {
            slot.generation = slot.generation.saturating_add(1);
            slot.live = Some((tex, [strip.colors_per_row, strip.row_count]));
            return Ok(PaletteTextureHandle2d {
                index: u32::try_from(free_idx).unwrap_or(0),
                generation: slot.generation,
            });
        }
        let idx = u32::try_from(self.palette_strips.len()).map_err(|_| {
            let _ = gpu.destroy_texture(tex);
            GpuError::ArithmeticOverflow {
                context: "register_palette_strip::index",
            }
        })?;
        self.palette_strips.push(PaletteStripSlot2d {
            generation: 1,
            live: Some((tex, [strip.colors_per_row, strip.row_count])),
        });
        Ok(PaletteTextureHandle2d {
            index: idx,
            generation: 1,
        })
    }

    /// Updates a live [`PaletteTextureHandle2d`] from `strip` (writing in-place with zero
    /// bind-group churn when `(colors_per_row, row_count)` matches, or replacing cleanly otherwise).
    pub fn update_palette_strip(
        &mut self,
        gpu: &mut GpuDevice,
        handle: PaletteTextureHandle2d,
        label: &str,
        strip: &PaletteStrip2d,
    ) -> Result<(), GpuError> {
        let idx_usize =
            usize::try_from(handle.index()).map_err(|_| GpuError::InvalidDescriptor {
                field: "PaletteTextureHandle2d",
                detail: "invalid palette strip handle".to_owned(),
            })?;
        let has_live = self
            .palette_strips
            .get(idx_usize)
            .is_some_and(|s| s.generation == handle.generation() && s.live.is_some());
        if !has_live {
            return Err(GpuError::InvalidDescriptor {
                field: "PaletteTextureHandle2d",
                detail: "stale or unregistered PaletteTextureHandle2d".to_owned(),
            });
        }
        if self.palette_strips[idx_usize]
            .live
            .is_some_and(|(_, dims)| dims == [strip.colors_per_row, strip.row_count])
            && let Some((existing_tex, _)) = self.palette_strips[idx_usize].live
        {
            return gpu.write_texture_2d(existing_tex, &strip.rgba8);
        }
        let new_tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width: strip.colors_per_row,
            height: strip.row_count,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(new_tex, &strip.rgba8) {
            let _ = gpu.destroy_texture(new_tex);
            return Err(err);
        }
        if let Some(igpu) = self.indexed_gpu.as_mut() {
            igpu.invalidate_palette_slot(gpu, handle.index())?;
        }
        if let Some((old_tex, _)) = self.palette_strips[idx_usize]
            .live
            .replace((new_tex, [strip.colors_per_row, strip.row_count]))
        {
            gpu.destroy_texture(old_tex)?;
        }
        Ok(())
    }

    /// Updates a single row (`0..row_count`) of a live [`PaletteTextureHandle2d`] in place via
    /// [`GpuDevice::write_texture_region`] (zero texture allocations, zero bind-group rebuilds,
    /// retained automatically across `recreate_device_blocking()`).
    pub fn update_palette_row(
        &mut self,
        gpu: &mut GpuDevice,
        handle: PaletteTextureHandle2d,
        row: u32,
        row_rgba8: &[[u8; 4]],
    ) -> Result<(), GpuError> {
        let idx_usize =
            usize::try_from(handle.index()).map_err(|_| GpuError::InvalidDescriptor {
                field: "PaletteTextureHandle2d",
                detail: "invalid palette strip handle".to_owned(),
            })?;
        let Some((tex, [cols, rows])) = self
            .palette_strips
            .get(idx_usize)
            .filter(|s| s.generation == handle.generation())
            .and_then(|s| s.live)
        else {
            return Err(GpuError::InvalidDescriptor {
                field: "PaletteTextureHandle2d",
                detail: "stale or unregistered PaletteTextureHandle2d".to_owned(),
            });
        };
        if row >= rows {
            return Err(GpuError::InvalidDescriptor {
                field: "palette_row",
                detail: format!("palette row {row} >= row_count {rows}"),
            });
        }
        let cols_usize = usize::try_from(cols).unwrap_or(0);
        let mut padded = vec![0u8; cols_usize * 4];
        for (i, &rgba) in row_rgba8.iter().take(cols_usize).enumerate() {
            padded[i * 4..i * 4 + 4].copy_from_slice(&rgba);
        }
        gpu.write_texture_region(tex, 0, [0, row], [cols, 1], cols * 4, &padded)
    }

    /// Unregisters a live [`PaletteTextureHandle2d`] and destroys its GPU texture and cached bind groups.
    pub fn unregister_palette_strip(
        &mut self,
        gpu: &mut GpuDevice,
        handle: PaletteTextureHandle2d,
    ) -> Result<(), GpuError> {
        let idx_usize =
            usize::try_from(handle.index()).map_err(|_| GpuError::InvalidDescriptor {
                field: "PaletteTextureHandle2d",
                detail: "invalid palette strip handle".to_owned(),
            })?;
        let Some(slot) = self.palette_strips.get_mut(idx_usize) else {
            return Err(GpuError::InvalidDescriptor {
                field: "PaletteTextureHandle2d",
                detail: "out-of-range PaletteTextureHandle2d".to_owned(),
            });
        };
        if slot.generation != handle.generation() || slot.live.is_none() {
            return Err(GpuError::InvalidDescriptor {
                field: "PaletteTextureHandle2d",
                detail: "stale or already unregistered PaletteTextureHandle2d".to_owned(),
            });
        }
        let old = slot.live.take();
        slot.generation = slot.generation.saturating_add(1);
        if let Some(igpu) = self.indexed_gpu.as_mut() {
            igpu.invalidate_palette_slot(gpu, handle.index())?;
        }
        if let Some((tex, _)) = old {
            gpu.destroy_texture(tex)?;
        }
        Ok(())
    }

    /// Returns the active logical render target dimensions `(width, height)`.
    #[must_use]
    pub const fn dimensions(&self) -> (u32, u32) {
        (self.config.width, self.config.height)
    }

    /// Resizes viewport-dependent 2D render targets (`scene_color`, `lit_color`) without
    /// reloading sprite textures or pipelines, destroying old target handles cleanly.
    pub fn resize(&mut self, gpu: &mut GpuDevice, width: u32, height: u32) -> Result<(), GpuError> {
        if width == 0 || height == 0 {
            return Err(GpuError::InvalidDescriptor {
                field: "Renderer2d::resize(width/height)",
                detail: format!("width ({width}) and height ({height}) must both be >= 1"),
            });
        }
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(64);
        if width > max_dim || height > max_dim {
            return Err(GpuError::SizeOutOfBounds {
                label: "renderer2d_scene_color".to_owned(),
                requested: u64::from(width.max(height)),
                limit: u64::from(max_dim),
            });
        }
        let new_w = width;
        let new_h = height;
        if new_w == self.config.width && new_h == self.config.height {
            return Ok(());
        }
        let new_scene = gpu.create_texture(&TextureDesc {
            label: "renderer2d_scene_color".to_owned(),
            width: new_w,
            height: new_h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        let new_normal = match gpu.create_texture(&TextureDesc {
            label: "renderer2d_scene_normal".to_owned(),
            width: new_w,
            height: new_h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        }) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.destroy_texture(new_scene);
                return Err(e);
            }
        };
        let new_lit = match gpu.create_texture(&TextureDesc {
            label: "renderer2d_lit_color".to_owned(),
            width: new_w,
            height: new_h,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        }) {
            Ok(t) => t,
            Err(e) => {
                let _ = gpu.destroy_texture(new_normal);
                let _ = gpu.destroy_texture(new_scene);
                return Err(e);
            }
        };
        let sub_res: Result<(), GpuError> = (|| {
            if let Some(lighting) = self.lighting.as_mut() {
                lighting.rebind_scene_textures(gpu, new_scene, new_normal, self.nearest_sampler)?;
            }
            self.postfx.resize(gpu, new_w, new_h, new_scene, new_lit)?;
            if let Some(water) = self.water.as_mut() {
                water.resize(gpu, new_w, new_h)?;
            }
            if let Some(distortion) = self.distortion.as_mut() {
                distortion.resize(gpu, new_w, new_h)?;
            }
            if let Some(fow) = self.fog_of_war.as_mut() {
                fow.resize(gpu, new_w, new_h)?;
            }
            if let Some(stencil) = self.stencil.as_mut() {
                stencil.resize(gpu, new_w, new_h)?;
            }
            if let Some(shadow) = self.shadow.as_mut() {
                shadow.resize(gpu, new_w, new_h)?;
            }
            if let Some(look) = self.look.as_mut() {
                look.resize(gpu, new_w, new_h)?;
            }
            if let Some(oblique) = self.oblique.as_mut() {
                oblique.resize(gpu, new_w, new_h)?;
            }
            Ok(())
        })();
        if let Err(e) = sub_res {
            // Restore lighting/postfx bindings to the still-live old targets before freeing new ones.
            if let Some(lighting) = self.lighting.as_mut() {
                let _ = lighting.rebind_scene_textures(
                    gpu,
                    self.scene_color,
                    self.scene_normal,
                    self.nearest_sampler,
                );
            }
            let _ = self.postfx.resize(
                gpu,
                self.config.width,
                self.config.height,
                self.scene_color,
                self.lit_color,
            );
            let _ = gpu.destroy_texture(new_lit);
            let _ = gpu.destroy_texture(new_normal);
            let _ = gpu.destroy_texture(new_scene);
            return Err(e);
        }
        let old_scene = std::mem::replace(&mut self.scene_color, new_scene);
        let old_normal = std::mem::replace(&mut self.scene_normal, new_normal);
        let old_lit = std::mem::replace(&mut self.lit_color, new_lit);
        self.config.width = new_w;
        self.config.height = new_h;
        gpu.destroy_texture(old_lit)?;
        gpu.destroy_texture(old_normal)?;
        gpu.destroy_texture(old_scene)?;
        Ok(())
    }

    /// Sets the virtual 3D elevation height (in logical pixels above the 2D plane, default `24.0`)
    /// used when computing `N·L` lighting for sprites with [`Sprite2d::normal_texture`].
    pub fn set_normal_light_height_px(&mut self, height_px: f32) {
        self.normal_light_height_px = if height_px.is_finite() {
            height_px.max(1.0)
        } else {
            24.0
        };
    }

    /// Uploads a packed `16×16×16` [`ColorLut2d`] (`256×16` `Rgba8Unorm` strip) into the live 2D
    /// post-FX composite pass in place (automatically retained across live `resize()` and
    /// `recreate_device_blocking()` with zero bind-group rebuilds).
    ///
    /// Blend it onto frames by setting `PostFx2dSettings::lut_intensity` in `(0.0, 1.0]`.
    pub fn set_color_lut(&mut self, gpu: &mut GpuDevice, lut: &ColorLut2d) -> Result<(), GpuError> {
        gpu.write_texture_2d(self.postfx.color_lut_tex, lut.strip_rgba8())
    }

    /// Resets the live 2D post-FX color-grading LUT back to [`ColorLut2d::identity`].
    pub fn clear_color_lut(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        let id = ColorLut2d::identity();
        self.set_color_lut(gpu, &id)
    }

    /// Toggles the removable `lighting_2d` feature on/off without rebuilding pipelines.
    pub fn set_lighting_enabled(&mut self, enabled: bool) -> bool {
        self.features.set_enabled("lighting_2d", enabled)
    }

    /// Unregisters the removable `lighting_2d` feature completely (strongest architectural test).
    pub fn unregister_lighting_feature(&mut self) -> bool {
        if let Some(old) = self.lighting.take() {
            self.retired_lighting.push(old);
        }
        self.features.unregister("lighting_2d")
    }

    /// Active texture-table lowering mode.
    #[must_use]
    pub const fn table_mode(&self) -> ResourceTableMode {
        self.table.mode()
    }

    /// Lazily allocated `TextureFormat::R8Unorm` 2D cast/contact shadow mask texture (`None` until
    /// at least one frame renders active 2D shadows).
    #[must_use]
    pub fn shadow_mask_texture(&self) -> Option<TextureHandle> {
        self.shadow.as_ref().map(|s| s.mask_tex)
    }

    /// Mutable access to this renderer's sliding-window WCAG photosensitivity [`FlashLimiter2d`].
    pub fn flash_limiter_mut(&mut self) -> &mut FlashLimiter2d {
        &mut self.flash_limiter
    }

    /// Uploads a validated `N² × N` (`2 <= N <= 45`) [`GradeLut2d`] RGBA8 strip for [`GradeSettings2d`]
    /// dual-LUT color grading (`engine_render::grade` parity).
    pub fn register_grade_lut(
        &mut self,
        gpu: &mut GpuDevice,
        label: &str,
        lut: &GradeLut2d,
    ) -> Result<GradeLutHandle2d, GpuError> {
        let Some(cube_n) = lut.cube_size() else {
            return Err(GpuError::InvalidDescriptor {
                field: "GradeLut2d",
                detail: format!(
                    "expected N*N x N RGBA8 strip with 2 <= N <= 45, got {}x{} ({} bytes)",
                    lut.width,
                    lut.height,
                    lut.rgba8.len()
                ),
            });
        };
        let tex = gpu.create_texture(&TextureDesc {
            label: label.to_owned(),
            width: lut.width,
            height: lut.height,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(tex, &lut.rgba8) {
            let _ = gpu.destroy_texture(tex);
            return Err(err);
        }
        if let Some((free_idx, slot)) = self
            .grade_luts
            .iter_mut()
            .enumerate()
            .find(|(_, s)| s.live.is_none() && s.generation < u32::MAX)
        {
            slot.generation = slot.generation.saturating_add(1);
            slot.live = Some((tex, cube_n));
            return Ok(GradeLutHandle2d::new(
                u32::try_from(free_idx).unwrap_or(0),
                slot.generation,
            ));
        }
        let idx = u32::try_from(self.grade_luts.len()).map_err(|_| {
            let _ = gpu.destroy_texture(tex);
            GpuError::ArithmeticOverflow {
                context: "register_grade_lut::index",
            }
        })?;
        self.grade_luts.push(GradeLutSlot2d {
            generation: 1,
            live: Some((tex, cube_n)),
        });
        Ok(GradeLutHandle2d::new(idx, 1))
    }

    /// Unregisters a live [`GradeLutHandle2d`] and releases its GPU texture and cached bind groups.
    pub fn unregister_grade_lut(
        &mut self,
        gpu: &mut GpuDevice,
        handle: GradeLutHandle2d,
    ) -> Result<(), GpuError> {
        let idx_usize =
            usize::try_from(handle.index()).map_err(|_| GpuError::InvalidDescriptor {
                field: "GradeLutHandle2d",
                detail: "invalid grade LUT handle".to_owned(),
            })?;
        let Some(slot) = self.grade_luts.get_mut(idx_usize) else {
            return Err(GpuError::InvalidDescriptor {
                field: "GradeLutHandle2d",
                detail: "out-of-range GradeLutHandle2d".to_owned(),
            });
        };
        if slot.generation != handle.generation() || slot.live.is_none() {
            return Err(GpuError::InvalidDescriptor {
                field: "GradeLutHandle2d",
                detail: "stale or already unregistered GradeLutHandle2d".to_owned(),
            });
        }
        let old = slot.live.take();
        slot.generation = slot.generation.saturating_add(1);
        if let Some(look) = self.look.as_mut() {
            look.invalidate_lut_slot(gpu, handle.index());
        }
        if let Some((tex, _)) = old {
            gpu.destroy_texture(tex)?;
        }
        Ok(())
    }

    /// Renders a sorted batch of 2D sprites (plus optional dynamic 2D lighting) into the
    /// offscreen target and returns the final output [`TextureHandle`] + [`FrameStats2d`].
    pub fn render(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        lighting_settings: Option<&Lighting2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_with_shapes(gpu, camera, sprites, &[], lighting_settings)
    }

    /// Renders sorted 2D sprites interleaved with GPU-accelerated SDF [`VectorShape2d`] primitives
    /// in exact `(SortKey2d, stable_id)` painter order, plus optional dynamic 2D lighting.
    ///
    /// When 2D lighting is active, both sprites and vector shapes on `Layer2d::UI` and above
    /// composite unlit on top of the lit world so HUD cards, selection overlays, and pixel text
    /// stay sharp and readable.
    pub fn render_with_shapes(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        lighting_settings: Option<&Lighting2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_full(gpu, camera, sprites, shapes, lighting_settings, None)
    }

    /// Renders a sorted batch of 2D sprites with 8-channel hardware stencil [`SpriteMask2d`]
    /// clipping (`VisibleInsideMask` / `VisibleOutsideMask` across channels `0..=7`) and optional
    /// dynamic 2D lighting.
    ///
    /// When `masks` contains zero active stencil writers, no `Depth24PlusStencil8` texture or
    /// stencil pipeline is allocated or bound (zero GPU overhead).
    pub fn render_with_masks(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        masks: &[SpriteMask2d],
        sprites: &[Sprite2d],
        lighting_settings: Option<&Lighting2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            masks,
            sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            lighting_settings,
            None,
            None,
            None,
        )
    }

    /// Renders a complete 2D scene with 8-channel hardware stencil [`SpriteMask2d`] clipping,
    /// interleaved SDF vector shapes, GPU SDF/MSDF text, 2D triangle meshes, reflective water,
    /// screen-space distortion lenses, dynamic 2D lighting, post-FX, Fog of War, and weather.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_2d_with_masks(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        masks: &[SpriteMask2d],
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        meshes: &[Mesh2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
        fog_of_war: Option<&FogOfWar2dPass<'_>>,
        weather: Option<&Weather2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            masks,
            sprites,
            shapes,
            sdf_glyphs,
            meshes,
            water_regions,
            distortions,
            lighting_settings,
            post_fx,
            fog_of_war,
            weather,
        )
    }

    /// Renders sorted 2D sprites + SDF vector shapes + optional dynamic 2D lighting + optional 2D
    /// post-FX bloom glow, color grading, radial vignette, and screen flash/fade.
    pub fn render_full(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            &[],
            sprites,
            shapes,
            &[],
            &[],
            &[],
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
        )
    }

    /// Renders a complete 2D scene interleaving sprites, SDF vector shapes, and resolution-independent
    /// GPU SDF vector text glyphs in exact `(SortKey2d, stable_id)` painter order, plus optional
    /// dynamic 2D lighting and 2D post-FX.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_2d(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            &[],
            sprites,
            shapes,
            sdf_glyphs,
            &[],
            &[],
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
        )
    }

    /// Renders a complete 2D scene with interleaved sprites, SDF vector shapes, GPU SDF vector text,
    /// screen-space planar reflective 2D water regions (`Water2dRegion`), optional dynamic 2D
    /// lighting, and optional 2D post-FX.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_2d_with_water(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        water_regions: &[Water2dRegion],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            &[],
            sprites,
            shapes,
            sdf_glyphs,
            &[],
            water_regions,
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
        )
    }

    /// Renders a complete 2D scene with interleaved sprites, SDF vector shapes, GPU SDF/MSDF text,
    /// planar reflective 2D water regions, screen-space refraction / distortion lenses
    /// (`Distortion2d`), optional dynamic 2D lighting, and optional 2D post-FX.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_2d_with_fx(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            &[],
            sprites,
            shapes,
            sdf_glyphs,
            &[],
            water_regions,
            distortions,
            lighting_settings,
            post_fx,
            None,
            None,
        )
    }

    /// Renders a complete 2D scene interleaving sprites, SDF vector shapes, GPU SDF/MSDF text,
    /// textured/vertex-colored 2D triangle meshes (including curved ribbon trails, lightning arcs,
    /// and radial UI gauges), planar reflective 2D water regions, screen-space refraction /
    /// distortion lenses, optional dynamic 2D lighting, and optional 2D post-FX.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_2d_complete(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        meshes: &[Mesh2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            &[],
            sprites,
            shapes,
            sdf_glyphs,
            meshes,
            water_regions,
            distortions,
            lighting_settings,
            post_fx,
            None,
            None,
        )
    }

    /// Renders a complete 2D scene plus wall-occluded 2D visibility polygons, persistent
    /// Fog-of-War exploration shroud, or iris-wipe reveal transitions ([`FogOfWar2dPass`]),
    /// keeping `Layer2d::UI` overlays crisp and un-fogged on top.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_2d_with_fog_of_war(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        meshes: &[Mesh2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
        fog_of_war: Option<&FogOfWar2dPass<'_>>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            &[],
            sprites,
            shapes,
            sdf_glyphs,
            meshes,
            water_regions,
            distortions,
            lighting_settings,
            post_fx,
            fog_of_war,
            None,
        )
    }

    /// Renders a complete 2D scene with optional Fog-of-War shroud AND GPU dynamic 2D weather,
    /// drifting ground mist, and diagonal volumetric sun/moon light shafts ([`Weather2dSettings`]),
    /// feeding 2D bloom while keeping `Layer2d::UI` overlays crisp on top.
    #[allow(clippy::too_many_arguments)]
    pub fn render_scene_2d_with_atmosphere(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        meshes: &[Mesh2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
        fog_of_war: Option<&FogOfWar2dPass<'_>>,
        weather: Option<&Weather2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            camera.to_uniform(),
            &[],
            sprites,
            shapes,
            sdf_glyphs,
            meshes,
            water_regions,
            distortions,
            lighting_settings,
            post_fx,
            fog_of_war,
            weather,
        )
    }

    /// Renders a full 2D frame using a [`Camera2dRig`] (applying its zoom + deterministic trauma
    /// screen shake automatically).
    pub fn render_with_rig(
        &mut self,
        gpu: &mut GpuDevice,
        rig: &Camera2dRig,
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal(
            gpu,
            rig.to_uniform(),
            &[],
            sprites,
            shapes,
            &[],
            &[],
            &[],
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
        )
    }

    /// Renders sorted 2D sprites interleaved with GPU-indexed [`IndexedSprite2d`] instances
    /// (`R8Unorm` index texture + multi-row `Rgba8Unorm` palette strip, coalescing different
    /// `palette_row` values into 1 instanced draw call) in exact `(SortKey2d, stable_id)` order.
    pub fn render_indexed(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_ex(
            gpu,
            camera.to_uniform(),
            &[],
            &[],
            sprites,
            indexed_sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
            &[],
            &[],
            None,
            None,
            None,
            0,
            true,
        )
    }

    /// Renders sorted 2D sprites + GPU-indexed [`IndexedSprite2d`] instances with 8-channel
    /// hardware stencil masks ([`SpriteMask2d`] and [`IndexedSpriteMask2d`]).
    #[allow(clippy::too_many_arguments)]
    pub fn render_indexed_with_masks(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        masks: &[SpriteMask2d],
        indexed_masks: &[IndexedSpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_ex(
            gpu,
            camera.to_uniform(),
            masks,
            indexed_masks,
            sprites,
            indexed_sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
            &[],
            &[],
            None,
            None,
            None,
            0,
            true,
        )
    }

    /// Renders sorted 2D sprites with lazy `R8Unorm` `Max`-blend cast-silhouette and Pillow-exact
    /// contact-ellipse shadows (`shadow_settings`), resolving shadows between layers
    /// `< shadow_settings.receivers_below` and layers `>= shadow_settings.receivers_below` (zero GPU
    /// shadow allocations or passes when disabled or empty).
    pub fn render_with_shadows(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        sprites: &[Sprite2d],
        shadow_casters: &[SpriteShadowCaster2d],
        shadow_settings: &ShadowSettings2d,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_ex(
            gpu,
            camera.to_uniform(),
            &[],
            &[],
            sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            None,
            shadow_casters,
            &[],
            Some(shadow_settings),
            None,
            None,
            0,
            true,
        )
    }

    /// Renders sorted RGBA8 & GPU-indexed 2D sprites + hardware stencil masks + lazy `R8Unorm`
    /// `Max`-blend cast-silhouette and Pillow-exact contact-ellipse shadows across both RGBA8 and
    /// GPU-indexed casters.
    #[allow(clippy::too_many_arguments)]
    pub fn render_indexed_with_shadows(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        masks: &[SpriteMask2d],
        indexed_masks: &[IndexedSpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        shadow_casters: &[SpriteShadowCaster2d],
        indexed_shadow_casters: &[IndexedShadowCaster2d],
        shadow_settings: Option<&ShadowSettings2d>,
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_ex(
            gpu,
            camera.to_uniform(),
            masks,
            indexed_masks,
            sprites,
            indexed_sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
            shadow_casters,
            indexed_shadow_casters,
            shadow_settings,
            None,
            None,
            0,
            true,
        )
    }

    /// Renders a 2D scene with full Look-stack support: lazy `R8Unorm` `Max`-blend cast/contact
    /// shadows, arbitrary-`N` (`2..=45`) dual-LUT time-of-day color grading ([`GradeSettings2d`]),
    /// and WCAG photosensitivity-limited [`ScreenTransition2d`] (`Fade`, `Wipe`, `Mosaic`, `Flash`
    /// gated by [`Self::flash_limiter_mut`] at `now_ns` / `flash_enabled`, keeping `Layer2d::UI`
    /// crisp and legible above grades and transitions).
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_look(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        masks: &[SpriteMask2d],
        indexed_masks: &[IndexedSpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        shadow_casters: &[SpriteShadowCaster2d],
        indexed_shadow_casters: &[IndexedShadowCaster2d],
        shadow_settings: Option<&ShadowSettings2d>,
        grade_settings: Option<&GradeSettings2d>,
        transition: Option<&ScreenTransition2d>,
        now_ns: u64,
        flash_enabled: bool,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_look(
            gpu,
            camera.to_uniform(),
            masks,
            indexed_masks,
            sprites,
            indexed_sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            None,
            shadow_casters,
            indexed_shadow_casters,
            shadow_settings,
            grade_settings,
            None,
            None,
            transition,
            now_ns,
            flash_enabled,
        )
    }

    /// Renders a 2D scene with full Look-stack support including world-locked drifting value-noise
    /// [`FogSettings2d`] (paired with `fog_state.snapped_offset(zoom)`) and rectangular logical-pixel
    /// [`VignetteSettings2d`] (`ADR-0006` §7 parity; strict zero GPU allocations/passes when inactive,
    /// keeping `Layer2d::UI` crisp and legible above grades, fog, vignette, and transitions).
    #[allow(clippy::too_many_arguments)]
    pub fn render_with_look_and_fog(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        masks: &[SpriteMask2d],
        indexed_masks: &[IndexedSpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        shadow_casters: &[SpriteShadowCaster2d],
        indexed_shadow_casters: &[IndexedShadowCaster2d],
        shadow_settings: Option<&ShadowSettings2d>,
        grade_settings: Option<&GradeSettings2d>,
        fog: Option<(&FogSettings2d, [f32; 2])>,
        vignette: Option<&VignetteSettings2d>,
        transition: Option<&ScreenTransition2d>,
        now_ns: u64,
        flash_enabled: bool,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_look(
            gpu,
            camera.to_uniform(),
            masks,
            indexed_masks,
            sprites,
            indexed_sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            None,
            None,
            None,
            None,
            shadow_casters,
            indexed_shadow_casters,
            shadow_settings,
            grade_settings,
            fog,
            vignette,
            transition,
            now_ns,
            flash_enabled,
        )
    }

    /// Returns `true` when lazy world-anchored Dual-Filter Kawase 2D bloom GPU resources have been allocated.
    #[must_use]
    pub fn has_world_bloom_gpu_resources(&self) -> bool {
        self.world_bloom.is_some()
    }

    /// Number of world-anchored Kawase bloom level-chain allocations created on this renderer (`0` when unused).
    #[must_use]
    pub fn world_bloom_allocations(&self) -> u64 {
        self.world_bloom
            .as_ref()
            .map_or(0, crate::bloom_post2d::WorldBloom2dPass::allocations)
    }

    /// Returns `true` when lazy 2D post screen-effects (`PostContactShadows` / `GroundFocus2d`) GPU resources have been allocated.
    #[must_use]
    pub fn has_post_effects_gpu_resources(&self) -> bool {
        self.post_effects.is_some()
    }

    /// Returns `true` when lazy `ADR-0006` §8 native-resolution `PostLights` GPU resources have been allocated.
    #[must_use]
    pub fn has_post_lights_gpu_resources(&self) -> bool {
        self.post_lights.is_some()
    }

    /// Returns `true` when lazy fused `ADR-0006` native-resolution `PostResolve` GPU resources have been allocated.
    #[must_use]
    pub fn has_post_resolve_gpu_resources(&self) -> bool {
        self.post_resolve.is_some()
    }

    /// Applies `ADR-0006` §8 native-resolution additive banded `PostLights` onto `target_tex`
    /// (`Rgba8Unorm`), lazily initializing GPU resources only when active (`0` allocations/passes
    /// when `instances` is empty or clipped).
    pub fn apply_post_lights_2d(
        &mut self,
        gpu: &mut GpuDevice,
        target_tex: TextureHandle,
        view: &crate::post_lights_resolve2d::PostViewUniform2d,
        instances: &[crate::post_lights_resolve2d::LightInstance2d],
    ) -> Result<u32, GpuError> {
        if instances.is_empty() {
            return Ok(0);
        }
        let (lo, hi) = crate::post_lights_resolve2d::post_visible_rect_2d(view);
        if lo[0] >= hi[0] || lo[1] >= hi[1] {
            return Ok(0);
        }
        if self.post_lights.is_none() {
            self.post_lights = Some(crate::post_lights_resolve2d::PostLights2dPass::new(gpu)?);
        }
        let pass = self.post_lights.as_mut().expect("post_lights initialized");
        let mut enc = gpu.create_encoder("renderer2d_post_lights");
        let drawn = pass.apply(gpu, &mut enc, target_tex, view, instances)?;
        gpu.try_submit(enc)?;
        Ok(drawn)
    }

    /// Executes fused native-resolution `PostResolve` (`ADR-0006`: bloom `L0` + flat/noise drifting
    /// fog + zoom-compensated vignette + sRGB output pre-linearization) from `post_target_tex` onto
    /// `output_tex` (`dst_format`), lazily initializing GPU resources on first use.
    #[allow(clippy::too_many_arguments)]
    pub fn apply_post_resolve_2d(
        &mut self,
        gpu: &mut GpuDevice,
        post_target_tex: TextureHandle,
        output_tex: TextureHandle,
        dst_format: TextureFormat,
        view: &crate::post_lights_resolve2d::PostViewUniform2d,
        resolve: &crate::post_lights_resolve2d::PostResolveUniform2d,
        bloom_glow_tex: Option<TextureHandle>,
        fog_noise_tex: Option<TextureHandle>,
    ) -> Result<(), GpuError> {
        if self.post_resolve.is_none() {
            self.post_resolve = Some(crate::post_lights_resolve2d::PostResolve2dPass::new(gpu)?);
        }
        let pass = self
            .post_resolve
            .as_mut()
            .expect("post_resolve initialized");
        pass.apply(
            gpu,
            post_target_tex,
            output_tex,
            dst_format,
            view,
            resolve,
            bloom_glow_tex,
            fog_noise_tex,
        )
    }

    /// Applies world-anchored multi-level Dual-Filter Kawase 2D bloom (`ADR-0006` §2, D10) in place
    /// onto `target_tex` (`Rgba8Unorm`), lazily initializing GPU resources only when active and
    /// returning the number of passes executed (`0` when disabled or gated off by `quality`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply_world_bloom_2d(
        &mut self,
        gpu: &mut GpuDevice,
        target_tex: TextureHandle,
        scene_size: [u32; 2],
        target_origin_texels: [i32; 2],
        density: u32,
        quality: crate::look2d::LookQuality2d,
        settings: &crate::bloom_post2d::BloomSettings2d,
    ) -> Result<u32, GpuError> {
        if scene_size[0] == 0 || scene_size[1] == 0 || !settings.is_active_for_quality(quality) {
            return Ok(0);
        }
        if self.world_bloom.is_none() {
            self.world_bloom = Some(crate::bloom_post2d::WorldBloom2dPass::new(gpu)?);
        }
        let pass = self.world_bloom.as_mut().expect("world_bloom initialized");
        let mut enc = gpu.create_encoder("renderer2d_world_bloom");
        let draws = pass.apply(
            gpu,
            &mut enc,
            target_tex,
            scene_size,
            target_origin_texels,
            density,
            quality,
            settings,
        )?;
        gpu.try_submit(enc)?;
        Ok(draws)
    }

    /// Applies 2D `PostContactShadows` and/or `PostDepthOfField` (`GroundFocus2d`) in phase order
    /// onto `target_tex` (`Rgba8Unorm`) inside `aperture_rect_px`, lazily initializing GPU resources
    /// only when active (`0` allocations/passes when inactive).
    pub fn apply_post_effects_2d(
        &mut self,
        gpu: &mut GpuDevice,
        target_tex: TextureHandle,
        target_size: [u32; 2],
        aperture_rect_px: [u32; 4],
        effects: &crate::bloom_post2d::PostEffects2d,
    ) -> Result<u32, GpuError> {
        if target_size[0] == 0 || target_size[1] == 0 || !effects.is_active() {
            return Ok(0);
        }
        if self.post_effects.is_none() {
            self.post_effects = Some(crate::bloom_post2d::PostScreenEffects2dPass::new(gpu)?);
        }
        let pass = self
            .post_effects
            .as_mut()
            .expect("post_effects initialized");
        let mut enc = gpu.create_encoder("renderer2d_post_effects");
        let draws = pass.apply(
            gpu,
            &mut enc,
            target_tex,
            target_size,
            aperture_rect_px,
            effects,
        )?;
        gpu.try_submit(enc)?;
        Ok(draws)
    }

    /// Renders a 2.5D scene combining `(X, Y, H)` [`ObliqueMesh2d`] geometry with ground, crossing
    /// `YSort2d` / [`crate::LightProxy2d`] actor sprites, and UI overlays (`ADR-0008` + `engine_render::oblique`
    /// parity; strict zero GPU allocations/passes when `oblique_meshes.is_empty()`).
    pub fn render_with_oblique(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        oblique_meshes: &[ObliqueMesh2d],
        sprites: &[ObliqueSprite2d],
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        if oblique_meshes.is_empty() {
            let plain: Vec<Sprite2d> = sprites.iter().map(|s| s.sprite).collect();
            return self.render(gpu, camera, &plain, None);
        }
        let cam_u = camera.to_uniform();
        let mut ob_verts: Vec<GpuObliqueVertex2d> = Vec::new();
        let mut ob_batches: Vec<(Option<TextureSlotHandle>, std::ops::Range<u32>)> = Vec::new();
        let drawn_meshes =
            expand_oblique_meshes_2d(cam_u, oblique_meshes, &mut ob_verts, &mut ob_batches);
        if drawn_meshes == 0 || ob_verts.is_empty() {
            let plain: Vec<Sprite2d> = sprites.iter().map(|s| s.sprite).collect();
            return self.render(gpu, camera, &plain, None);
        }

        if self.oblique.is_none() {
            self.oblique = Some(Oblique2dResources::new(
                gpu,
                self.config.width,
                self.config.height,
                self.nearest_sampler,
            )?);
        }

        let ox = f64::from(cam_u.origin_inv_size[0]);
        let oy = f64::from(cam_u.origin_inv_size[1]);
        let effective_foot_sort_y = |os: &ObliqueSprite2d| -> f32 {
            if let Some(fp) = os.foot_px
                && fp[0].is_finite()
                && fp[1].is_finite()
            {
                fp[1]
            } else {
                os.sprite.sort_y
            }
        };
        let anchors =
            collect_shared_group_anchors_raw_2d(sprites.iter().enumerate().map(|(seq, os)| {
                (
                    seq,
                    os.sprite.sorting_group,
                    os.sprite.ysort,
                    os.sprite.blend,
                    effective_foot_sort_y(os),
                    os.sprite.stable_id,
                )
            }));

        let mut ground_list: Vec<(SortKey2d, u64, usize)> = Vec::new();
        let mut actor_list: Vec<(SortKey2d, u64, usize)> = Vec::new();
        let mut ui_list: Vec<(SortKey2d, u64, usize)> = Vec::new();
        for (seq, os) in sprites.iter().enumerate() {
            let mut foot_sp = os.sprite;
            foot_sp.sort_y = effective_foot_sort_y(os);
            let key = resolve_sprite_sort_key_2d(&foot_sp, seq, &anchors);
            let rl = key.outer_layer();
            if rl >= RenderLayer2d::UI {
                ui_list.push((key, os.sprite.stable_id, seq));
            } else if rl < RenderLayer2d::ACTORS {
                ground_list.push((key, os.sprite.stable_id, seq));
            } else {
                actor_list.push((key, os.sprite.stable_id, seq));
            }
        }
        ground_list.sort_unstable_by_key(|&(k, id, s)| (k, id, s));
        actor_list.sort_unstable_by_key(|&(k, id, s)| (k, id, s));
        ui_list.sort_unstable_by_key(|&(k, id, s)| (k, id, s));

        let mut proxy_bank: Vec<[f32; 4]> = Vec::new();
        let max_proxies = usize::try_from(MAX_OBLIQUE_PROXIES_2D).unwrap_or(32);
        let mut used_proxies = 0usize;

        type ObliqueSpriteBatchList2d = (
            Vec<GpuObliqueSpriteInstance2d>,
            Vec<(u32, BlendMode, std::ops::Range<u32>)>,
        );
        let mut pack_oblique_list =
            |list: &[(SortKey2d, u64, usize)], allow_proxy: bool| -> ObliqueSpriteBatchList2d {
                let mut insts = Vec::with_capacity(list.len());
                let mut batches: Vec<(u32, BlendMode, std::ops::Range<u32>)> = Vec::new();
                for &(_, _, idx) in list {
                    let os = &sprites[idx];
                    let sp = &os.sprite;
                    if !sp.pos_px[0].is_finite()
                        || !sp.pos_px[1].is_finite()
                        || !sp.size_px[0].is_finite()
                        || !sp.size_px[1].is_finite()
                        || sp.size_px[0] <= 0.0
                        || sp.size_px[1] <= 0.0
                    {
                        continue;
                    }
                    let Ok(inst_u32) = u32::try_from(insts.len()) else {
                        break;
                    };
                    let (mut u0, mut u1) = (sp.uv_rect[0], sp.uv_rect[2]);
                    let (mut v0, mut v1) = (sp.uv_rect[1], sp.uv_rect[3]);
                    if sp.flip_x {
                        std::mem::swap(&mut u0, &mut u1);
                    }
                    if sp.flip_y {
                        std::mem::swap(&mut v0, &mut v1);
                    }
                    let eff_piv = sp.effective_pivot_uv();
                    let rot = if sp.rotation_rad.is_finite() {
                        sp.rotation_rad
                    } else {
                        0.0
                    };
                    let shear = if sp.sway_shear_x.is_finite() {
                        sp.sway_shear_x
                    } else {
                        0.0
                    };
                    let foot = os.resolved_foot_f64();
                    let base_h = if os.base_height.is_finite() {
                        os.base_height
                    } else {
                        0.0
                    };
                    let flip_sign = if sp.flip_x { -1.0 } else { 1.0 };

                    let mut inv_ts = 1.0_f32;
                    let mut ts = 1.0_f32;
                    let mut p_base = 0.0_f32;
                    let mut p_count = 0.0_f32;
                    if allow_proxy
                        && used_proxies < max_proxies
                        && let Some(proxy) = os.proxy.as_ref().filter(|p| p.validate().is_ok())
                        && !proxy.parts.is_empty()
                    {
                        if proxy_bank.is_empty() {
                            proxy_bank.resize(max_proxies * 8 * 3, [0.0; 4]);
                        }
                        let base_vec = used_proxies * 8 * 3;
                        for (pi, part) in proxy.parts.iter().take(8).enumerate() {
                            let packed = pack_proxy_part_vec4s(&part.shape);
                            proxy_bank[base_vec + pi * 3] = packed[0];
                            proxy_bank[base_vec + pi * 3 + 1] = packed[1];
                            proxy_bank[base_vec + pi * 3 + 2] = packed[2];
                        }
                        inv_ts = 1.0 / proxy.texel_scale;
                        ts = proxy.texel_scale;
                        #[allow(clippy::cast_precision_loss)]
                        {
                            p_base = base_vec as f32;
                            p_count = proxy.parts.len().min(8) as f32;
                        }
                        used_proxies += 1;
                    }

                    #[allow(clippy::cast_possible_truncation)]
                    let pos_rel = [
                        (f64::from(sp.pos_px[0]) - ox) as f32,
                        (f64::from(sp.pos_px[1]) - oy) as f32,
                        sp.size_px[0],
                        sp.size_px[1],
                    ];
                    #[allow(clippy::cast_possible_truncation)]
                    let foot_rel = [(foot[0] - ox) as f32, (foot[1] - oy) as f32];
                    let slot_idx = if self.table.resolve(sp.texture).is_ok() {
                        sp.texture.index()
                    } else {
                        0
                    };
                    let blend = match sp.blend {
                        BlendMode::Opaque => BlendMode::Opaque,
                        BlendMode::Additive => BlendMode::Additive,
                        BlendMode::PremultipliedAlpha => BlendMode::PremultipliedAlpha,
                        _ => BlendMode::AlphaBlend,
                    };
                    insts.push(GpuObliqueSpriteInstance2d {
                        pos_size_rel: pos_rel,
                        uv_rect: [u0, v0, u1, v1],
                        tint: sp.tint,
                        rot_pivot_shear: [rot, eff_piv[0], eff_piv[1], shear],
                        foot_base: [foot_rel[0], foot_rel[1], base_h, flip_sign],
                        proxy_params: [inv_ts, ts, p_base, p_count],
                    });
                    if let Some((ls, lb, lr)) = batches.last_mut()
                        && *ls == slot_idx
                        && *lb == blend
                        && lr.end == inst_u32
                    {
                        lr.end = inst_u32 + 1;
                    } else {
                        batches.push((slot_idx, blend, inst_u32..inst_u32 + 1));
                    }
                }
                (insts, batches)
            };

        let (ground_insts, ground_batches) = pack_oblique_list(&ground_list, false);
        let (actor_insts, actor_batches) = pack_oblique_list(&actor_list, true);
        let (ui_insts, ui_batches) = pack_oblique_list(&ui_list, false);

        let total_sprites = u32::try_from(
            ground_insts
                .len()
                .saturating_add(actor_insts.len())
                .saturating_add(ui_insts.len()),
        )
        .unwrap_or(u32::MAX);
        let total_sprite_draws = u32::try_from(
            ground_batches
                .len()
                .saturating_add(actor_batches.len())
                .saturating_add(ui_batches.len()),
        )
        .unwrap_or(u32::MAX);
        let oblique_tris = u32::try_from(ob_verts.len() / 3).unwrap_or(u32::MAX);

        let (
            depth_tex,
            mesh_pipe,
            mesh_cam_bg,
            mesh_slice,
            resolved_mesh_batches,
            sp_pipes,
            sp_cam_bg,
            ground_slice,
            resolved_ground,
            actor_slice,
            resolved_actor,
            ui_slice,
            resolved_ui,
        ) = {
            let ob = self.oblique.as_mut().expect("oblique initialized");
            ob.mesh_ring.begin_frame();
            ob.sprite_ring.begin_frame();
            ob.write_frame_uniforms(gpu, cam_u, &proxy_bank)?;
            let mesh_slice = ob.mesh_ring.write_slice(gpu, &ob_verts)?;

            let mut resolved_mesh_batches = Vec::with_capacity(ob_batches.len());
            for (tex_opt, range) in ob_batches {
                let bg = match tex_opt {
                    Some(slot) => {
                        if self.table.resolve(slot).is_ok()
                            && let Some(&tex) = self.slot_textures.get(&slot.index())
                        {
                            ob.ensure_slot_bg(gpu, slot.index(), tex, self.nearest_sampler)?
                        } else {
                            let err_tex = self.table.texture_or_error(slot);
                            ob.ensure_slot_bg(gpu, 0, err_tex, self.nearest_sampler)?
                        }
                    }
                    None => ob.white_bg,
                };
                resolved_mesh_batches.push((bg, range));
            }

            let ground_slice = if ground_insts.is_empty() {
                None
            } else {
                Some(ob.sprite_ring.write_slice(gpu, &ground_insts)?)
            };
            let actor_slice = if actor_insts.is_empty() {
                None
            } else {
                Some(ob.sprite_ring.write_slice(gpu, &actor_insts)?)
            };
            let ui_slice = if ui_insts.is_empty() {
                None
            } else {
                Some(ob.sprite_ring.write_slice(gpu, &ui_insts)?)
            };

            let mut resolve_sp = |batches: Vec<(u32, BlendMode, std::ops::Range<u32>)>| -> Result<
                Vec<(BindGroupHandle, usize, std::ops::Range<u32>)>,
                GpuError,
            > {
                let mut out = Vec::with_capacity(batches.len());
                for (slot_idx, blend, range) in batches {
                    let bg = if slot_idx != 0
                        && let Some(&tex) = self.slot_textures.get(&slot_idx)
                    {
                        ob.ensure_slot_bg(gpu, slot_idx, tex, self.nearest_sampler)?
                    } else {
                        let err_tex = self.table.texture_or_error(TextureSlotHandle::invalid());
                        ob.ensure_slot_bg(gpu, 0, err_tex, self.nearest_sampler)?
                    };
                    let p_idx = match blend {
                        BlendMode::Opaque => 0,
                        BlendMode::Additive => 2,
                        BlendMode::PremultipliedAlpha => 3,
                        _ => 1,
                    };
                    out.push((bg, p_idx, range));
                }
                Ok(out)
            };

            let resolved_ground = resolve_sp(ground_batches)?;
            let resolved_actor = resolve_sp(actor_batches)?;
            let resolved_ui = resolve_sp(ui_batches)?;
            (
                ob.depth_tex,
                ob.mesh_pipe,
                ob.mesh_cam_bg,
                mesh_slice,
                resolved_mesh_batches,
                ob.sprite_pipes,
                ob.sprite_cam_bg,
                ground_slice,
                resolved_ground,
                actor_slice,
                resolved_actor,
                ui_slice,
                resolved_ui,
            )
        };

        let clear = ClearColor::from_rgba8(
            self.config.clear_rgba8[0],
            self.config.clear_rgba8[1],
            self.config.clear_rgba8[2],
            self.config.clear_rgba8[3],
        );
        let mut enc = gpu.create_encoder("renderer2d_oblique");
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "oblique_world_2d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(self.scene_color, clear)],
                depth_attachment: Some(DepthAttachment {
                    texture: depth_tex,
                    load: LoadOp::Clear(1.0),
                    store: StoreOp::Discard,
                    stencil: None,
                }),
            },
            |pass| {
                if let Some(gs) = ground_slice {
                    pass.set_bind_group(0, sp_cam_bg)?;
                    pass.set_vertex_buffer_slice(0, gs.buffer, gs.offset, Some(gs.size_bytes))?;
                    for (bg, p_idx, range) in &resolved_ground {
                        pass.set_pipeline(sp_pipes[*p_idx])?;
                        pass.set_bind_group(1, *bg)?;
                        pass.draw(0..6, range.clone());
                    }
                }

                pass.set_pipeline(mesh_pipe)?;
                pass.set_bind_group(0, mesh_cam_bg)?;
                pass.set_vertex_buffer_slice(
                    0,
                    mesh_slice.buffer,
                    mesh_slice.offset,
                    Some(mesh_slice.size_bytes),
                )?;
                for (bg, range) in &resolved_mesh_batches {
                    pass.set_bind_group(1, *bg)?;
                    pass.draw(range.clone(), 0..1);
                }

                if let Some(aslice) = actor_slice {
                    pass.set_bind_group(0, sp_cam_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        aslice.buffer,
                        aslice.offset,
                        Some(aslice.size_bytes),
                    )?;
                    for (bg, p_idx, range) in &resolved_actor {
                        pass.set_pipeline(sp_pipes[*p_idx])?;
                        pass.set_bind_group(1, *bg)?;
                        pass.draw(0..6, range.clone());
                    }
                }
                Ok(())
            },
        )?;

        if let Some(uslice) = ui_slice {
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "oblique_ui_2d".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(self.scene_color),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }],
                    depth_attachment: Some(DepthAttachment {
                        texture: depth_tex,
                        load: LoadOp::Clear(1.0),
                        store: StoreOp::Discard,
                        stencil: None,
                    }),
                },
                |pass| {
                    pass.set_bind_group(0, sp_cam_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        uslice.buffer,
                        uslice.offset,
                        Some(uslice.size_bytes),
                    )?;
                    for (bg, p_idx, range) in &resolved_ui {
                        pass.set_pipeline(sp_pipes[*p_idx])?;
                        pass.set_bind_group(1, *bg)?;
                        pass.draw(0..6, range.clone());
                    }
                    Ok(())
                },
            )?;
        }

        gpu.try_submit(enc)?;

        Ok((
            self.scene_color,
            FrameStats2d {
                sprite_count: total_sprites,
                sprite_draw_calls: total_sprite_draws,
                indexed_sprite_count: 0,
                indexed_sprite_draw_calls: 0,
                shape_count: 0,
                shape_draw_calls: 0,
                sdf_glyph_count: 0,
                sdf_glyph_draw_calls: 0,
                water_region_count: 0,
                distortion_count: 0,
                mesh_count: 0,
                mesh_triangle_count: 0,
                scissor_changes: 0,
                mask_count: 0,
                mask_draw_calls: 0,
                active_mask_channels: 0,
                table_mode: self.table.mode(),
                lighting_active: false,
                used_compute_lighting: false,
                postfx_active: false,
                fog_of_war_active: false,
                weather_active: false,
                shadow_active: false,
                shadow_quad_count: 0,
                shadow_draw_calls: 0,
                grade_active: false,
                fog_active: false,
                vignette_active: false,
                transition_active: false,
                oblique_mesh_count: drawn_meshes,
                oblique_triangle_count: oblique_tris,
            },
        ))
    }

    /// Renders a 2D scene into this renderer's `(W * D + 2) × (H * D + 2)` sub-texel margin target
    /// driven directly by an `ADR-0009` `1/256`-subpixel [`CameraPose`] (e.g. `rig.sample(alpha)`
    /// or `rig.pose()`) for `logical_viewport_px` at `scene_density`, returning
    /// `(scene_margin_tex, sub_texel_frac, stats)` ready for [`Self::composite_upscale_to_texture`]
    /// or [`Self::present_composite_to_surface`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_sub_texel_margin_with_pose(
        &mut self,
        gpu: &mut GpuDevice,
        pose: &CameraPose,
        logical_viewport_px: [u32; 2],
        scene_density: u32,
        masks: &[SpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, [f32; 2], FrameStats2d), GpuError> {
        let cam = Camera2d::from_pose(pose, logical_viewport_px, true);
        self.render_sub_texel_margin_with_density(
            gpu,
            &cam,
            scene_density,
            masks,
            sprites,
            indexed_sprites,
            lighting_settings,
            post_fx,
        )
    }

    /// Renders a 2D scene into this renderer's `(W + 2) × (H + 2)` sub-texel margin target (when
    /// `self.dimensions() == (camera.viewport_px[0] + 2, camera.viewport_px[1] + 2)`) using
    /// [`Camera2d::to_uniform_sub_texel_margin`], returning `(scene_margin_tex, sub_texel_frac, stats)`
    /// ready for [`Self::composite_upscale_to_texture`] or [`Self::present_composite_to_surface`].
    #[allow(clippy::too_many_arguments)]
    pub fn render_sub_texel_margin(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        masks: &[SpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, [f32; 2], FrameStats2d), GpuError> {
        self.render_sub_texel_margin_with_density(
            gpu,
            camera,
            1,
            masks,
            sprites,
            indexed_sprites,
            lighting_settings,
            post_fx,
        )
    }

    /// Renders a 2D scene into this renderer's `(W * D + 2) × (H * D + 2)` sub-texel margin target
    /// at internal `scene_density = D >= 1` using [`Camera2d::to_uniform_sub_texel_margin_with_density`],
    /// returning `(scene_margin_tex, sub_texel_frac, stats)`.
    #[allow(clippy::too_many_arguments)]
    pub fn render_sub_texel_margin_with_density(
        &mut self,
        gpu: &mut GpuDevice,
        camera: &Camera2d,
        scene_density: u32,
        masks: &[SpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
    ) -> Result<(TextureHandle, [f32; 2], FrameStats2d), GpuError> {
        let (cam_ubo, sub_texel_frac) =
            camera.to_uniform_sub_texel_margin_with_density(scene_density);
        let (tex, stats) = self.render_internal_ex(
            gpu,
            cam_ubo,
            masks,
            &[],
            sprites,
            indexed_sprites,
            &[],
            &[],
            &[],
            &[],
            &[],
            lighting_settings,
            post_fx,
            None,
            None,
            &[],
            &[],
            None,
            None,
            None,
            0,
            true,
        )?;
        Ok((tex, sub_texel_frac, stats))
    }

    /// Upscales a `(W*D + 2) × (H*D + 2)` sub-texel margin scene texture into `dst_tex`
    /// (`dst_format`) via the lazily initialized persistent [`CompositeUpscaler2d`].
    pub fn composite_upscale_to_texture(
        &mut self,
        gpu: &mut GpuDevice,
        scene_margin_tex: TextureHandle,
        dst_tex: TextureHandle,
        dst_format: TextureFormat,
        layout: &ViewportLayout2d,
        sub_texel_frac: [f32; 2],
    ) -> Result<(), GpuError> {
        if self.composite_upscaler.is_none() {
            self.composite_upscaler = Some(CompositeUpscaler2d::new(gpu)?);
        }
        self.composite_upscaler
            .as_mut()
            .expect("composite_upscaler initialized")
            .upscale_to_texture(
                gpu,
                scene_margin_tex,
                dst_tex,
                dst_format,
                layout,
                sub_texel_frac,
            )
    }

    /// Upscales a `(W*D + 2) × (H*D + 2)` sub-texel margin scene texture directly onto an acquired
    /// [`SurfaceFrame`] (`surface_format`) via the persistent [`CompositeUpscaler2d`].
    pub fn present_composite_to_surface(
        &mut self,
        gpu: &mut GpuDevice,
        surface_format: TextureFormat,
        frame: &SurfaceFrame,
        scene_margin_tex: TextureHandle,
        layout: &ViewportLayout2d,
        sub_texel_frac: [f32; 2],
    ) -> Result<(), GpuError> {
        if self.composite_upscaler.is_none() {
            self.composite_upscaler = Some(CompositeUpscaler2d::new(gpu)?);
        }
        self.composite_upscaler
            .as_mut()
            .expect("composite_upscaler initialized")
            .upscale_to_surface(
                gpu,
                surface_format,
                frame,
                scene_margin_tex,
                layout,
                sub_texel_frac,
            )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_internal(
        &mut self,
        gpu: &mut GpuDevice,
        cam_ubo: Camera2dUniform,
        masks: &[SpriteMask2d],
        sprites: &[Sprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        meshes: &[Mesh2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
        fog_of_war: Option<&FogOfWar2dPass<'_>>,
        weather: Option<&Weather2dSettings>,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_ex(
            gpu,
            cam_ubo,
            masks,
            &[],
            sprites,
            &[],
            shapes,
            sdf_glyphs,
            meshes,
            water_regions,
            distortions,
            lighting_settings,
            post_fx,
            fog_of_war,
            weather,
            &[],
            &[],
            None,
            None,
            None,
            0,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_internal_ex(
        &mut self,
        gpu: &mut GpuDevice,
        cam_ubo: Camera2dUniform,
        masks: &[SpriteMask2d],
        indexed_masks: &[IndexedSpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        meshes: &[Mesh2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
        fog_of_war: Option<&FogOfWar2dPass<'_>>,
        weather: Option<&Weather2dSettings>,
        shadow_casters: &[SpriteShadowCaster2d],
        indexed_shadow_casters: &[IndexedShadowCaster2d],
        shadow_settings: Option<&ShadowSettings2d>,
        grade_settings: Option<&GradeSettings2d>,
        transition: Option<&ScreenTransition2d>,
        now_ns: u64,
        flash_enabled: bool,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        self.render_internal_look(
            gpu,
            cam_ubo,
            masks,
            indexed_masks,
            sprites,
            indexed_sprites,
            shapes,
            sdf_glyphs,
            meshes,
            water_regions,
            distortions,
            lighting_settings,
            post_fx,
            fog_of_war,
            weather,
            shadow_casters,
            indexed_shadow_casters,
            shadow_settings,
            grade_settings,
            None,
            None,
            transition,
            now_ns,
            flash_enabled,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_internal_look(
        &mut self,
        gpu: &mut GpuDevice,
        cam_ubo: Camera2dUniform,
        masks: &[SpriteMask2d],
        indexed_masks: &[IndexedSpriteMask2d],
        sprites: &[Sprite2d],
        indexed_sprites: &[IndexedSprite2d],
        shapes: &[VectorShape2d],
        sdf_glyphs: &[SdfGlyphQuad2d],
        meshes: &[Mesh2d],
        water_regions: &[Water2dRegion],
        distortions: &[Distortion2d],
        lighting_settings: Option<&Lighting2dSettings>,
        post_fx: Option<&PostFx2dSettings>,
        fog_of_war: Option<&FogOfWar2dPass<'_>>,
        weather: Option<&Weather2dSettings>,
        shadow_casters: &[SpriteShadowCaster2d],
        indexed_shadow_casters: &[IndexedShadowCaster2d],
        shadow_settings: Option<&ShadowSettings2d>,
        grade_settings: Option<&GradeSettings2d>,
        fog: Option<(&FogSettings2d, [f32; 2])>,
        vignette: Option<&VignetteSettings2d>,
        transition: Option<&ScreenTransition2d>,
        now_ns: u64,
        flash_enabled: bool,
    ) -> Result<(TextureHandle, FrameStats2d), GpuError> {
        enum DrawItem<'a> {
            Sprite(&'a Sprite2d),
            IndexedSprite(&'a IndexedSprite2d),
            Shape(&'a VectorShape2d),
            SdfGlyph(&'a SdfGlyphQuad2d),
            Mesh(&'a Mesh2d),
        }
        enum DrawOp {
            Sprite {
                blend: BlendMode,
                bind_group: BindGroupHandle,
                scissor: [u32; 4],
                mask: SpriteMaskInteraction,
                start: u32,
                end: u32,
            },
            IndexedSprite {
                blend: BlendMode,
                bind_group: BindGroupHandle,
                scissor: [u32; 4],
                mask: SpriteMaskInteraction,
                start: u32,
                end: u32,
            },
            Shape {
                blend: BlendMode,
                scissor: [u32; 4],
                start: u32,
                end: u32,
            },
            SdfGlyph {
                bind_group: BindGroupHandle,
                scissor: [u32; 4],
                start: u32,
                end: u32,
            },
            Mesh {
                blend: BlendMode,
                bind_group: BindGroupHandle,
                scissor: [u32; 4],
                index_start: u32,
                index_end: u32,
            },
        }
        struct PassPipelines2d {
            sprite_pipes: [RenderPipelineHandle; 4],
            sprite_test_pipes: [[Option<RenderPipelineHandle>; 8]; 4],
            indexed_pipes: Option<[RenderPipelineHandle; 4]>,
            indexed_test_pipes: [[Option<RenderPipelineHandle>; 8]; 4],
            sdf_alpha: RenderPipelineHandle,
            sdf_additive: RenderPipelineHandle,
            sdf_text: RenderPipelineHandle,
            mesh_handles: Option<(BufferHandle, BufferHandle, [RenderPipelineHandle; 4])>,
        }
        impl DrawOp {
            const fn scissor(&self) -> [u32; 4] {
                match *self {
                    Self::Sprite { scissor, .. }
                    | Self::IndexedSprite { scissor, .. }
                    | Self::Shape { scissor, .. }
                    | Self::SdfGlyph { scissor, .. }
                    | Self::Mesh { scissor, .. } => scissor,
                }
            }
        }
        let target_w = self.config.width;
        let target_h = self.config.height;
        let full_scissor = [0u32, 0u32, target_w, target_h];
        let clamp_scissor = |clip: Option<[u32; 4]>| -> Option<[u32; 4]> {
            let Some([x, y, w, h]) = clip else {
                return Some(full_scissor);
            };
            if x >= target_w || y >= target_h || w == 0 || h == 0 {
                return None;
            }
            let cw = w.min(target_w.saturating_sub(x));
            let ch = h.min(target_h.saturating_sub(y));
            if cw == 0 || ch == 0 {
                None
            } else {
                Some([x, y, cw, ch])
            }
        };

        self.table.begin_frame(gpu)?;
        self.instance_ring.begin_frame();
        self.sdf_ring.begin_frame();
        self.sdf_text_ring.begin_frame();
        let has_any_indexed = !indexed_sprites.is_empty()
            || !indexed_masks.is_empty()
            || (shadow_settings.is_some_and(ShadowSettings2d::is_active)
                && !indexed_shadow_casters.is_empty());
        if has_any_indexed {
            if self.indexed_gpu.is_none() {
                self.indexed_gpu = Some(IndexedSpriteGpuResources::new(
                    gpu,
                    self.camera_bgl,
                    self.config.max_sprites_per_frame,
                )?);
            }
            if let Some(igpu) = self.indexed_gpu.as_mut() {
                igpu.ring.begin_frame();
            }
        }

        let compiled = self
            .features
            .compile_plan(gpu.capabilities())
            .map_err(|e| GpuError::InvalidDescriptor {
                field: "RenderFeatureRegistry",
                detail: e.to_string(),
            })?;
        let lighting_active = lighting_settings.is_some()
            && self.lighting.is_some()
            && compiled
                .pass_plan
                .active_passes
                .iter()
                .any(|p| p == "lighting_2d_composite");
        let used_compute_lighting = lighting_active
            && compiled
                .pass_plan
                .active_passes
                .iter()
                .any(|p| p == "lighting_2d_compute_prep");

        let postfx_active = post_fx.is_some_and(|p| !p.is_identity());
        let fog_of_war_active = fog_of_war.is_some_and(|f| f.settings.enabled);
        let weather_active = weather.is_some_and(Weather2dSettings::is_active);
        let resolved_grade = grade_settings.filter(|g| g.is_active()).and_then(|g| {
            let ha = g.lut_a?;
            let slot_a = self.grade_luts.get(usize::try_from(ha.index()).ok()?)?;
            if slot_a.generation != ha.generation() {
                return None;
            }
            let (tex_a, cube_n) = slot_a.live?;
            let blend_c = if g.blend.is_finite() {
                g.blend.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let (slot_b_key, tex_b, eff_blend) = if blend_c > 0.0
                && let Some(hb) = g.lut_b
                && let Some(slot_b) = usize::try_from(hb.index())
                    .ok()
                    .and_then(|u| self.grade_luts.get(u))
                && slot_b.generation == hb.generation()
                && let Some((tb, nb)) = slot_b.live
                && nb == cube_n
            {
                (hb.index(), tb, blend_c)
            } else {
                (ha.index(), tex_a, 0.0)
            };
            Some((
                (ha.index(), slot_b_key),
                tex_a,
                tex_b,
                eff_blend,
                g.strength.clamp(0.0, 1.0),
                cube_n,
            ))
        });
        let grade_active = resolved_grade.is_some();

        let resolved_transition = match transition {
            Some(tr) if matches!(tr.kind, TransitionKind2d::Flash) => {
                let cov = tr.coverage();
                if self.flash_limiter.allow(tr.id, cov, now_ns, flash_enabled) && cov > 0.0 {
                    Some((tr.kind, cov, tr.color_rgba))
                } else {
                    None
                }
            }
            Some(tr) => {
                self.flash_limiter.interrupt();
                let cov = tr.coverage();
                (cov > 0.0).then_some((tr.kind, cov, tr.color_rgba))
            }
            None => {
                self.flash_limiter.interrupt();
                None
            }
        };
        let transition_active = resolved_transition.is_some();
        let fog_active = fog.is_some_and(|(fs, _)| fs.is_active());
        let vignette_active = vignette.is_some_and(VignetteSettings2d::is_active);

        let defer_ui_overlay = lighting_active
            || !water_regions.is_empty()
            || !distortions.is_empty()
            || fog_of_war_active
            || weather_active
            || grade_active
            || fog_active
            || vignette_active
            || transition_active
            || (postfx_active && post_fx.is_some_and(|p| !p.affect_ui));

        gpu.write_buffer(self.camera_ubo, 0, bytemuck::bytes_of(&cam_ubo))?;
        let cam_origin_f64 = [
            if cam_ubo.origin_inv_size[0].is_finite() {
                f64::from(cam_ubo.origin_inv_size[0])
            } else {
                0.0
            },
            if cam_ubo.origin_inv_size[1].is_finite() {
                f64::from(cam_ubo.origin_inv_size[1])
            } else {
                0.0
            },
        ];

        struct QueuedMask2d<'a> {
            ch: u8,
            tex_bucket: u16,
            stable_id: u64,
            seq: usize,
            mask_draw: &'a SpriteMask2d,
            scissor: [u32; 4],
        }
        // Collect active stencil mask writers (`enabled && size > 0 && valid scissor`), keeping
        // 100% zero cost (no Depth24PlusStencil8 texture or stencil pipelines) when none are active.
        let mut active_channel_bits: u8 = 0;
        let mut raw_masks: Vec<QueuedMask2d<'_>> = Vec::new();
        for (m_seq, m) in masks.iter().enumerate() {
            if !m.mask.enabled || !m.sprite.has_valid_draw_transform() {
                continue;
            }
            let Some(scissor) = clamp_scissor(m.sprite.clip_rect_px) else {
                continue;
            };
            let ch = m.mask.clamped_channel();
            active_channel_bits |= 1u8 << ch;
            let tex_bucket = u16::try_from(m.sprite.texture.index().min(u32::from(u16::MAX)))
                .unwrap_or(u16::MAX);
            raw_masks.push(QueuedMask2d {
                ch,
                tex_bucket,
                stable_id: m.sprite.stable_id,
                seq: m_seq,
                mask_draw: m,
                scissor,
            });
        }
        raw_masks.sort_unstable_by_key(|q| (q.ch, q.tex_bucket, q.stable_id, q.seq));

        let mut mask_instances: Vec<SpriteInstanceGpu> = Vec::with_capacity(raw_masks.len());
        let mut mask_batches: Vec<(u8, BindGroupHandle, [u32; 4], u32, u32)> = Vec::new();
        let mut mask_draw_calls: u32 = 0;
        for q in &raw_masks {
            let ch = q.ch;
            let m = q.mask_draw;
            let scissor = q.scissor;
            let resolved = self.table.resolve_or_error(m.sprite.texture);
            let midx =
                u32::try_from(mask_instances.len()).map_err(|_| GpuError::ArithmeticOverflow {
                    context: "Renderer2d::mask_instance_index",
                })?;
            let [u0, v0, u1, v1] = m.sprite.uv_rect;
            let (fu0, fu1) = if m.sprite.flip_x { (u1, u0) } else { (u0, u1) };
            let (fv0, fv1) = if m.sprite.flip_y { (v1, v0) } else { (v0, v1) };
            let (rot_sin, rot_cos) = m.sprite.rotation_rad.sin_cos();
            let cutoff = m.mask.clamped_alpha_cutoff();
            let gpu_pos = m.sprite.packed_gpu_pos_rel_px(cam_origin_f64);
            mask_instances.push(SpriteInstanceGpu {
                pos_size: [
                    gpu_pos[0],
                    gpu_pos[1],
                    m.sprite.size_px[0],
                    m.sprite.size_px[1],
                ],
                uv_rect: [fu0, fv0, fu1, fv1],
                tint: [1.0, 1.0, 1.0, cutoff],
                tex_index: resolved.shader_index,
                rot_cos,
                rot_sin,
                shear_x: m.sprite.sway_shear_x,
                fx_flash: [0.0; 4],
                fx_outline: [0.0; 4],
                fx_dissolve_color_desat: [0.0; 4],
                fx_params: [0.0; 4],
            });
            if let Some(last) = mask_batches.last_mut()
                && last.0 == ch
                && last.1 == resolved.bind_group
                && last.2 == scissor
            {
                last.4 += 1;
            } else {
                mask_batches.push((ch, resolved.bind_group, scissor, midx, midx + 1));
                mask_draw_calls = mask_draw_calls.saturating_add(1);
            }
        }
        let mut mask_count = u32::try_from(mask_instances.len()).unwrap_or(u32::MAX);

        let indexed_pair_bucket =
            |idx_h: IndexTextureHandle2d, pal_h: PaletteTextureHandle2d| -> u16 {
                let mixed = (idx_h.index().wrapping_mul(257) ^ pal_h.index()) & 0x7FFF;
                0x8000 | u16::try_from(mixed).unwrap_or(0)
            };

        struct QueuedIndexedMask2d<'a> {
            ch: u8,
            pair_bucket: u16,
            stable_id: u64,
            seq: usize,
            mask_draw: &'a IndexedSpriteMask2d,
            scissor: [u32; 4],
            bind_group: BindGroupHandle,
        }
        let mut raw_indexed_masks: Vec<QueuedIndexedMask2d<'_>> = Vec::new();
        for (im_seq, im) in indexed_masks.iter().enumerate() {
            if !im.mask.enabled || !im.sprite.has_valid_draw_transform() {
                continue;
            }
            let Some(scissor) = clamp_scissor(im.sprite.clip_rect_px) else {
                continue;
            };
            let idx_u = usize::try_from(im.sprite.index_texture.index()).unwrap_or(usize::MAX);
            let pal_u = usize::try_from(im.sprite.palette.index()).unwrap_or(usize::MAX);
            let Some((idx_tex, _)) = self
                .index_textures
                .get(idx_u)
                .filter(|s| s.generation == im.sprite.index_texture.generation())
                .and_then(|s| s.live)
            else {
                continue;
            };
            let Some((pal_tex, _)) = self
                .palette_strips
                .get(pal_u)
                .filter(|s| s.generation == im.sprite.palette.generation())
                .and_then(|s| s.live)
            else {
                continue;
            };
            let Some(igpu) = self.indexed_gpu.as_mut() else {
                continue;
            };
            let bg = igpu.bind_group_for_pair(
                gpu,
                im.sprite.index_texture.index(),
                idx_tex,
                im.sprite.palette.index(),
                pal_tex,
                self.nearest_sampler,
            )?;
            let ch = im.mask.clamped_channel();
            active_channel_bits |= 1u8 << ch;
            raw_indexed_masks.push(QueuedIndexedMask2d {
                ch,
                pair_bucket: indexed_pair_bucket(im.sprite.index_texture, im.sprite.palette),
                stable_id: im.sprite.stable_id,
                seq: im_seq,
                mask_draw: im,
                scissor,
                bind_group: bg,
            });
        }
        raw_indexed_masks.sort_unstable_by_key(|q| (q.ch, q.pair_bucket, q.stable_id, q.seq));

        let mut indexed_mask_instances: Vec<SpriteInstanceGpu> =
            Vec::with_capacity(raw_indexed_masks.len());
        let mut indexed_mask_batches: Vec<(u8, BindGroupHandle, [u32; 4], u32, u32)> = Vec::new();
        for q in &raw_indexed_masks {
            let ch = q.ch;
            let im = q.mask_draw;
            let midx = u32::try_from(indexed_mask_instances.len()).map_err(|_| {
                GpuError::ArithmeticOverflow {
                    context: "Renderer2d::indexed_mask_instance_index",
                }
            })?;
            let [u0, v0, u1, v1] = im.sprite.uv_rect;
            let (fu0, fu1) = if im.sprite.flip_x { (u1, u0) } else { (u0, u1) };
            let (fv0, fv1) = if im.sprite.flip_y { (v1, v0) } else { (v0, v1) };
            let (rot_sin, rot_cos) = im.sprite.rotation_rad.sin_cos();
            let cutoff = im.mask.clamped_alpha_cutoff();
            let gpu_pos = im.sprite.packed_gpu_pos_rel_px(cam_origin_f64);
            indexed_mask_instances.push(SpriteInstanceGpu {
                pos_size: [
                    gpu_pos[0],
                    gpu_pos[1],
                    im.sprite.size_px[0],
                    im.sprite.size_px[1],
                ],
                uv_rect: [fu0, fv0, fu1, fv1],
                tint: [1.0, 1.0, 1.0, cutoff],
                tex_index: u32::from(im.sprite.palette_row),
                rot_cos,
                rot_sin,
                shear_x: im.sprite.sway_shear_x,
                fx_flash: [0.0; 4],
                fx_outline: [0.0; 4],
                fx_dissolve_color_desat: [0.0; 4],
                fx_params: [0.0; 4],
            });
            if let Some(last) = indexed_mask_batches.last_mut()
                && last.0 == ch
                && last.1 == q.bind_group
                && last.2 == q.scissor
            {
                last.4 += 1;
            } else {
                indexed_mask_batches.push((ch, q.bind_group, q.scissor, midx, midx + 1));
                mask_draw_calls = mask_draw_calls.saturating_add(1);
            }
        }
        mask_count = mask_count
            .saturating_add(u32::try_from(indexed_mask_instances.len()).unwrap_or(u32::MAX));

        // Sort sprites (including `mask.draw_sprite` masks), GPU-indexed sprites, SDF shapes, and
        // SDF text glyphs deterministically by (SortKey2d, stable_id).
        let base_mask_seq = sprites.len();
        let base_indexed_seq = base_mask_seq.saturating_add(masks.len());
        let base_imask_seq = base_indexed_seq.saturating_add(indexed_sprites.len());
        let shared_group_anchors = collect_shared_group_anchors_raw_2d(
            sprites
                .iter()
                .enumerate()
                .map(|(seq, s)| {
                    (
                        seq,
                        s.sorting_group,
                        s.ysort,
                        s.blend,
                        s.sort_y,
                        s.stable_id,
                    )
                })
                .chain(
                    masks
                        .iter()
                        .enumerate()
                        .filter(|(_, m)| m.mask.draw_sprite)
                        .map(|(m_idx, m)| {
                            let s = &m.sprite;
                            (
                                base_mask_seq.saturating_add(m_idx),
                                s.sorting_group,
                                s.ysort,
                                s.blend,
                                s.sort_y,
                                s.stable_id,
                            )
                        }),
                )
                .chain(indexed_sprites.iter().enumerate().map(|(i_idx, is)| {
                    (
                        base_indexed_seq.saturating_add(i_idx),
                        is.sorting_group,
                        is.ysort,
                        is.blend,
                        is.sort_y,
                        is.stable_id,
                    )
                }))
                .chain(
                    indexed_masks
                        .iter()
                        .enumerate()
                        .filter(|(_, im)| im.mask.draw_sprite)
                        .map(|(im_idx, im)| {
                            let is = &im.sprite;
                            (
                                base_imask_seq.saturating_add(im_idx),
                                is.sorting_group,
                                is.ysort,
                                is.blend,
                                is.sort_y,
                                is.stable_id,
                            )
                        }),
                ),
        );
        let mut keyed: Vec<(SortKey2d, u64, DrawItem<'_>)> = Vec::with_capacity(
            sprites
                .len()
                .saturating_add(masks.len())
                .saturating_add(indexed_sprites.len())
                .saturating_add(indexed_masks.len())
                .saturating_add(shapes.len())
                .saturating_add(sdf_glyphs.len()),
        );
        for (seq, s) in sprites.iter().enumerate() {
            let key = resolve_sprite_sort_key_2d(s, seq, &shared_group_anchors);
            keyed.push((key, s.stable_id, DrawItem::Sprite(s)));
        }
        for (m_idx, m) in masks.iter().enumerate() {
            if !m.mask.draw_sprite {
                continue;
            }
            let s = &m.sprite;
            let seq = base_mask_seq.saturating_add(m_idx);
            let key = resolve_sprite_sort_key_2d(s, seq, &shared_group_anchors);
            keyed.push((key, s.stable_id, DrawItem::Sprite(s)));
        }
        for (i_idx, is) in indexed_sprites.iter().enumerate() {
            let seq = base_indexed_seq.saturating_add(i_idx);
            let key = resolve_item_sort_key_2d(
                is.layer,
                is.render_layer,
                is.ysort,
                is.sorting_group,
                is.blend,
                is.sort_y,
                is.stable_id,
                indexed_pair_bucket(is.index_texture, is.palette),
                seq,
                &shared_group_anchors,
            );
            keyed.push((key, is.stable_id, DrawItem::IndexedSprite(is)));
        }
        for (im_idx, im) in indexed_masks.iter().enumerate() {
            if !im.mask.draw_sprite {
                continue;
            }
            let is = &im.sprite;
            let seq = base_imask_seq.saturating_add(im_idx);
            let key = resolve_item_sort_key_2d(
                is.layer,
                is.render_layer,
                is.ysort,
                is.sorting_group,
                is.blend,
                is.sort_y,
                is.stable_id,
                indexed_pair_bucket(is.index_texture, is.palette),
                seq,
                &shared_group_anchors,
            );
            keyed.push((key, is.stable_id, DrawItem::IndexedSprite(is)));
        }
        for (seq, sh) in shapes.iter().enumerate() {
            let seq_u16 = u16::try_from(seq.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
            let key = SortKey2d::new(sh.layer, sh.blend, sh.sort_y, 0, seq_u16);
            keyed.push((key, sh.stable_id, DrawItem::Shape(sh)));
        }
        for (seq, gl) in sdf_glyphs.iter().enumerate() {
            let font_bucket =
                u16::try_from(gl.font.index().min(u32::from(u16::MAX))).unwrap_or(u16::MAX);
            let seq_u16 = u16::try_from(seq.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
            let key = SortKey2d::new(gl.layer, SDF_TEXT_BLEND, gl.sort_y, font_bucket, seq_u16);
            keyed.push((key, gl.stable_id, DrawItem::SdfGlyph(gl)));
        }
        for (seq, m) in meshes.iter().enumerate() {
            if m.vertices.is_empty() || m.indices.len() < 3 {
                continue;
            }
            let tex_bucket = m.texture.map_or(0, |s| {
                u16::try_from(s.index().min(u32::from(u16::MAX))).unwrap_or(u16::MAX)
            });
            let seq_u16 = u16::try_from(seq.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
            let key = SortKey2d::new(m.layer, m.blend, m.sort_y, tex_bucket, seq_u16);
            keyed.push((key, m.stable_id, DrawItem::Mesh(m)));
        }
        keyed.sort_unstable_by_key(|(k, id, _)| (*k, *id));

        let has_any_mesh = meshes
            .iter()
            .any(|m| !m.vertices.is_empty() && m.indices.len() >= 3);
        if has_any_mesh && self.mesh2d.is_none() {
            self.mesh2d = Some(Mesh2dResources::new(gpu, self.camera_bgl)?);
        }

        let mut shadow_contact_quads: Vec<ShadowQuadGpu> = Vec::new();
        let mut shadow_rgba_raw: Vec<(BindGroupHandle, ShadowQuadGpu)> = Vec::new();
        let mut shadow_indexed_raw: Vec<(BindGroupHandle, ShadowQuadGpu)> = Vec::new();
        let shadow_cap = usize::try_from(MAX_SHADOW_QUADS_2D).unwrap_or(16_384);
        let shadow_anchor_world_px = [
            if cam_ubo.origin_inv_size[0].is_finite() {
                f64::from(cam_ubo.origin_inv_size[0]).floor()
            } else {
                0.0
            },
            if cam_ubo.origin_inv_size[1].is_finite() {
                f64::from(cam_ubo.origin_inv_size[1]).floor()
            } else {
                0.0
            },
        ];
        if let Some(sh_cfg) = shadow_settings.filter(|s| s.is_active()) {
            let eff_sz = sh_cfg.effective_scene_zoom();
            let eff_d = sh_cfg.effective_density();
            let total_now = |c: &[ShadowQuadGpu],
                             r: &[(BindGroupHandle, ShadowQuadGpu)],
                             ix: &[(BindGroupHandle, ShadowQuadGpu)]|
             -> usize {
                c.len().saturating_add(r.len()).saturating_add(ix.len())
            };
            for sc in shadow_casters {
                if total_now(&shadow_contact_quads, &shadow_rgba_raw, &shadow_indexed_raw)
                    >= shadow_cap
                {
                    break;
                }
                let mut anchored_sc = *sc;
                #[allow(clippy::cast_possible_truncation)]
                {
                    anchored_sc.sprite.pos_px = [
                        (f64::from(sc.sprite.pos_px[0]) - shadow_anchor_world_px[0]) as f32,
                        (f64::from(sc.sprite.pos_px[1]) - shadow_anchor_world_px[1]) as f32,
                    ];
                }
                let built = build_caster_shadow_2d(&anchored_sc, sh_cfg);
                if let Some(sil) = built.silhouette
                    && total_now(&shadow_contact_quads, &shadow_rgba_raw, &shadow_indexed_raw)
                        < shadow_cap
                {
                    let resolved = self.table.resolve_or_error(sc.sprite.texture);
                    shadow_rgba_raw.push((
                        resolved.bind_group,
                        ShadowQuadGpu::from_quad_with_anchor(
                            &sil,
                            [0.0, 0.0],
                            resolved.shader_index,
                            eff_sz,
                            eff_d,
                        ),
                    ));
                }
                for cq in &built.contact {
                    if total_now(&shadow_contact_quads, &shadow_rgba_raw, &shadow_indexed_raw)
                        >= shadow_cap
                    {
                        break;
                    }
                    shadow_contact_quads.push(ShadowQuadGpu::from_quad_with_anchor(
                        cq,
                        [0.0, 0.0],
                        0,
                        eff_sz,
                        eff_d,
                    ));
                }
            }
            for isc in indexed_shadow_casters {
                if total_now(&shadow_contact_quads, &shadow_rgba_raw, &shadow_indexed_raw)
                    >= shadow_cap
                {
                    break;
                }
                let idx_u = usize::try_from(isc.sprite.index_texture.index()).unwrap_or(usize::MAX);
                let pal_u = usize::try_from(isc.sprite.palette.index()).unwrap_or(usize::MAX);
                let Some((idx_tex, _)) = self
                    .index_textures
                    .get(idx_u)
                    .filter(|s| s.generation == isc.sprite.index_texture.generation())
                    .and_then(|s| s.live)
                else {
                    continue;
                };
                let Some((pal_tex, _)) = self
                    .palette_strips
                    .get(pal_u)
                    .filter(|s| s.generation == isc.sprite.palette.generation())
                    .and_then(|s| s.live)
                else {
                    continue;
                };
                let Some(igpu) = self.indexed_gpu.as_mut() else {
                    continue;
                };
                let pair_bg = igpu.bind_group_for_pair(
                    gpu,
                    isc.sprite.index_texture.index(),
                    idx_tex,
                    isc.sprite.palette.index(),
                    pal_tex,
                    self.nearest_sampler,
                )?;
                let mut anchored_isc = *isc;
                #[allow(clippy::cast_possible_truncation)]
                {
                    anchored_isc.sprite.pos_px = [
                        (f64::from(isc.sprite.pos_px[0]) - shadow_anchor_world_px[0]) as f32,
                        (f64::from(isc.sprite.pos_px[1]) - shadow_anchor_world_px[1]) as f32,
                    ];
                }
                let built = build_indexed_caster_shadow_2d(&anchored_isc, sh_cfg);
                if let Some(sil) = built.silhouette
                    && total_now(&shadow_contact_quads, &shadow_rgba_raw, &shadow_indexed_raw)
                        < shadow_cap
                {
                    shadow_indexed_raw.push((
                        pair_bg,
                        ShadowQuadGpu::from_quad_with_anchor(&sil, [0.0, 0.0], 0, eff_sz, eff_d),
                    ));
                }
                for cq in &built.contact {
                    if total_now(&shadow_contact_quads, &shadow_rgba_raw, &shadow_indexed_raw)
                        >= shadow_cap
                    {
                        break;
                    }
                    shadow_contact_quads.push(ShadowQuadGpu::from_quad_with_anchor(
                        cq,
                        [0.0, 0.0],
                        0,
                        eff_sz,
                        eff_d,
                    ));
                }
            }
        }
        let shadow_active = !shadow_contact_quads.is_empty()
            || !shadow_rgba_raw.is_empty()
            || !shadow_indexed_raw.is_empty();
        let shadow_split_layer = if shadow_active {
            shadow_settings.map(|s| s.receivers_below)
        } else {
            None
        };

        let mut instances = Vec::with_capacity(sprites.len());
        let mut indexed_instances = Vec::with_capacity(indexed_sprites.len());
        let mut normal_instances: Vec<SpriteInstanceGpu> = Vec::new();
        let mut normal_batches: Vec<(BindGroupHandle, [u32; 4], SpriteMaskInteraction, u32, u32)> =
            Vec::new();
        let mut shape_instances = Vec::with_capacity(shapes.len());
        let mut glyph_instances = Vec::with_capacity(sdf_glyphs.len());
        let mut mesh_vertices: Vec<Vertex2d> = Vec::new();
        let mut mesh_indices: Vec<u32> = Vec::new();
        let mut world_receiver_ops: Vec<DrawOp> = Vec::new();
        let mut world_ops: Vec<DrawOp> = Vec::new();
        let mut ui_ops: Vec<DrawOp> = Vec::new();
        let mut sprite_draw_calls: u32 = 0;
        let mut indexed_sprite_draw_calls: u32 = 0;
        let mut shape_draw_calls: u32 = 0;
        let mut sdf_glyph_draw_calls: u32 = 0;
        let mut mesh_count: u32 = 0;

        for (item_sort_key, _, item) in &keyed {
            match item {
                DrawItem::IndexedSprite(isprite) => {
                    if !isprite.has_valid_draw_transform() {
                        continue;
                    }
                    let Some(scissor) = clamp_scissor(isprite.clip_rect_px) else {
                        continue;
                    };
                    let eff_mask = match isprite.mask_interaction.mode {
                        MaskInteraction::None => SpriteMaskInteraction::NONE,
                        MaskInteraction::VisibleInsideMask => {
                            let ch = isprite.mask_interaction.clamped_channel();
                            if (active_channel_bits & (1u8 << ch)) == 0 {
                                continue;
                            }
                            SpriteMaskInteraction::visible_inside(ch)
                        }
                        MaskInteraction::VisibleOutsideMask => {
                            let ch = isprite.mask_interaction.clamped_channel();
                            if (active_channel_bits & (1u8 << ch)) == 0 {
                                SpriteMaskInteraction::NONE
                            } else {
                                SpriteMaskInteraction::visible_outside(ch)
                            }
                        }
                    };
                    let idx_u =
                        usize::try_from(isprite.index_texture.index()).unwrap_or(usize::MAX);
                    let pal_u = usize::try_from(isprite.palette.index()).unwrap_or(usize::MAX);
                    let Some((idx_tex, _)) = self
                        .index_textures
                        .get(idx_u)
                        .filter(|s| s.generation == isprite.index_texture.generation())
                        .and_then(|s| s.live)
                    else {
                        continue;
                    };
                    let Some((pal_tex, _)) = self
                        .palette_strips
                        .get(pal_u)
                        .filter(|s| s.generation == isprite.palette.generation())
                        .and_then(|s| s.live)
                    else {
                        continue;
                    };
                    let Some(igpu) = self.indexed_gpu.as_mut() else {
                        continue;
                    };
                    let pair_bg = igpu.bind_group_for_pair(
                        gpu,
                        isprite.index_texture.index(),
                        idx_tex,
                        isprite.palette.index(),
                        pal_tex,
                        self.nearest_sampler,
                    )?;
                    let idx = u32::try_from(indexed_instances.len()).map_err(|_| {
                        GpuError::ArithmeticOverflow {
                            context: "Renderer2d::indexed_instance_index",
                        }
                    })?;
                    let [u0, v0, u1, v1] = isprite.uv_rect;
                    let (fu0, fu1) = if isprite.flip_x { (u1, u0) } else { (u0, u1) };
                    let (fv0, fv1) = if isprite.flip_y { (v1, v0) } else { (v0, v1) };
                    let (rot_sin, rot_cos) = isprite.rotation_rad.sin_cos();
                    let gpu_pos = isprite.packed_gpu_pos_rel_px(cam_origin_f64);
                    let fx = isprite.fx;
                    indexed_instances.push(SpriteInstanceGpu {
                        pos_size: [
                            gpu_pos[0],
                            gpu_pos[1],
                            isprite.size_px[0],
                            isprite.size_px[1],
                        ],
                        uv_rect: [fu0, fv0, fu1, fv1],
                        tint: isprite.tint,
                        tex_index: u32::from(isprite.palette_row),
                        rot_cos,
                        rot_sin,
                        shear_x: isprite.sway_shear_x,
                        fx_flash: {
                            let sfx = fx.sanitized();
                            [
                                sfx.flash_color[0],
                                sfx.flash_color[1],
                                sfx.flash_color[2],
                                sfx.flash_amount,
                            ]
                        },
                        fx_outline: fx.sanitized().outline_color,
                        fx_dissolve_color_desat: {
                            let sfx = fx.sanitized();
                            [
                                sfx.dissolve_edge_color[0],
                                sfx.dissolve_edge_color[1],
                                sfx.dissolve_edge_color[2],
                                sfx.desaturate,
                            ]
                        },
                        fx_params: {
                            let sfx = fx.sanitized();
                            [
                                sfx.outline_width_px,
                                sfx.dissolve_amount,
                                sfx.dissolve_edge_width,
                                sfx.dissolve_scale,
                            ]
                        },
                    });
                    let is_ui_unlit =
                        defer_ui_overlay && item_sort_key.outer_layer() >= RenderLayer2d::UI;
                    let target_ops = if is_ui_unlit {
                        &mut ui_ops
                    } else if shadow_split_layer
                        .is_some_and(|cut| item_sort_key.outer_layer() < cut)
                    {
                        &mut world_receiver_ops
                    } else {
                        &mut world_ops
                    };
                    if let Some(DrawOp::IndexedSprite {
                        blend,
                        bind_group,
                        scissor: prev_scissor,
                        mask: prev_mask,
                        end,
                        ..
                    }) = target_ops.last_mut()
                        && *blend == isprite.blend
                        && *bind_group == pair_bg
                        && *prev_scissor == scissor
                        && *prev_mask == eff_mask
                    {
                        *end += 1;
                    } else {
                        target_ops.push(DrawOp::IndexedSprite {
                            blend: isprite.blend,
                            bind_group: pair_bg,
                            scissor,
                            mask: eff_mask,
                            start: idx,
                            end: idx + 1,
                        });
                        indexed_sprite_draw_calls = indexed_sprite_draw_calls.saturating_add(1);
                    }
                }
                DrawItem::Sprite(sprite) => {
                    if !sprite.has_valid_draw_transform() {
                        continue;
                    }
                    let Some(scissor) = clamp_scissor(sprite.clip_rect_px) else {
                        continue;
                    };
                    // Resolve effective stencil interaction against channels written this frame:
                    // - VisibleInsideMask on an unwritten channel (`bit == 0` everywhere) is never visible.
                    // - VisibleOutsideMask on an unwritten channel (`bit == 0` everywhere) is always visible.
                    let eff_mask = match sprite.mask_interaction.mode {
                        MaskInteraction::None => SpriteMaskInteraction::NONE,
                        MaskInteraction::VisibleInsideMask => {
                            let ch = sprite.mask_interaction.clamped_channel();
                            if (active_channel_bits & (1u8 << ch)) == 0 {
                                continue;
                            }
                            SpriteMaskInteraction::visible_inside(ch)
                        }
                        MaskInteraction::VisibleOutsideMask => {
                            let ch = sprite.mask_interaction.clamped_channel();
                            if (active_channel_bits & (1u8 << ch)) == 0 {
                                SpriteMaskInteraction::NONE
                            } else {
                                SpriteMaskInteraction::visible_outside(ch)
                            }
                        }
                    };
                    let resolved = self.table.resolve_or_error(sprite.texture);
                    let idx = u32::try_from(instances.len()).map_err(|_| {
                        GpuError::ArithmeticOverflow {
                            context: "Renderer2d::instance_index",
                        }
                    })?;
                    let [u0, v0, u1, v1] = sprite.uv_rect;
                    let (fu0, fu1) = if sprite.flip_x { (u1, u0) } else { (u0, u1) };
                    let (fv0, fv1) = if sprite.flip_y { (v1, v0) } else { (v0, v1) };
                    let (rot_sin, rot_cos) = sprite.rotation_rad.sin_cos();
                    let gpu_pos = sprite.packed_gpu_pos_rel_px(cam_origin_f64);
                    let fx = sprite.fx.sanitized();
                    instances.push(SpriteInstanceGpu {
                        pos_size: [gpu_pos[0], gpu_pos[1], sprite.size_px[0], sprite.size_px[1]],
                        uv_rect: [fu0, fv0, fu1, fv1],
                        tint: sprite.tint,
                        tex_index: resolved.shader_index,
                        rot_cos,
                        rot_sin,
                        shear_x: sprite.sway_shear_x,
                        fx_flash: [
                            fx.flash_color[0],
                            fx.flash_color[1],
                            fx.flash_color[2],
                            fx.flash_amount,
                        ],
                        fx_outline: fx.outline_color,
                        fx_dissolve_color_desat: [
                            fx.dissolve_edge_color[0],
                            fx.dissolve_edge_color[1],
                            fx.dissolve_edge_color[2],
                            fx.desaturate,
                        ],
                        fx_params: [
                            fx.outline_width_px,
                            fx.dissolve_amount,
                            fx.dissolve_edge_width,
                            fx.dissolve_scale,
                        ],
                    });
                    let is_ui_unlit =
                        defer_ui_overlay && item_sort_key.outer_layer() >= RenderLayer2d::UI;
                    if lighting_active
                        && !is_ui_unlit
                        && let Some(norm_slot) = sprite.normal_texture
                    {
                        let norm_res = self.table.resolve_or_error(norm_slot);
                        let nidx = u32::try_from(normal_instances.len()).map_err(|_| {
                            GpuError::ArithmeticOverflow {
                                context: "Renderer2d::normal_instance_index",
                            }
                        })?;
                        let flip_x_sign = if sprite.flip_x { -1.0 } else { 1.0 };
                        let flip_y_sign = if sprite.flip_y { -1.0 } else { 1.0 };
                        normal_instances.push(SpriteInstanceGpu {
                            pos_size: [
                                gpu_pos[0],
                                gpu_pos[1],
                                sprite.size_px[0],
                                sprite.size_px[1],
                            ],
                            uv_rect: [fu0, fv0, fu1, fv1],
                            tint: [flip_x_sign, flip_y_sign, rot_cos, rot_sin],
                            tex_index: norm_res.shader_index,
                            rot_cos,
                            rot_sin,
                            shear_x: sprite.sway_shear_x,
                            fx_flash: [0.0; 4],
                            fx_outline: [0.0; 4],
                            fx_dissolve_color_desat: [0.0; 4],
                            fx_params: [0.0; 4],
                        });
                        if let Some(last) = normal_batches.last_mut()
                            && last.0 == norm_res.bind_group
                            && last.1 == scissor
                            && last.2 == eff_mask
                        {
                            last.4 += 1;
                        } else {
                            normal_batches.push((
                                norm_res.bind_group,
                                scissor,
                                eff_mask,
                                nidx,
                                nidx + 1,
                            ));
                        }
                    }
                    let target_ops = if is_ui_unlit {
                        &mut ui_ops
                    } else if shadow_split_layer
                        .is_some_and(|cut| item_sort_key.outer_layer() < cut)
                    {
                        &mut world_receiver_ops
                    } else {
                        &mut world_ops
                    };
                    if let Some(DrawOp::Sprite {
                        blend,
                        bind_group,
                        scissor: prev_scissor,
                        mask: prev_mask,
                        end,
                        ..
                    }) = target_ops.last_mut()
                        && *blend == sprite.blend
                        && *bind_group == resolved.bind_group
                        && *prev_scissor == scissor
                        && *prev_mask == eff_mask
                    {
                        *end += 1;
                    } else {
                        target_ops.push(DrawOp::Sprite {
                            blend: sprite.blend,
                            bind_group: resolved.bind_group,
                            scissor,
                            mask: eff_mask,
                            start: idx,
                            end: idx + 1,
                        });
                        sprite_draw_calls = sprite_draw_calls.saturating_add(1);
                    }
                }
                DrawItem::Shape(shape) => {
                    let Some(scissor) = clamp_scissor(shape.clip_rect_px) else {
                        continue;
                    };
                    let idx = u32::try_from(shape_instances.len()).map_err(|_| {
                        GpuError::ArithmeticOverflow {
                            context: "Renderer2d::shape_instance_index",
                        }
                    })?;
                    shape_instances.push(pack_gpu_sdf_shape_rel(shape, cam_origin_f64));
                    let shape_blend = if shape.blend == BlendMode::Additive {
                        BlendMode::Additive
                    } else {
                        BlendMode::PremultipliedAlpha
                    };
                    let target_ops = if defer_ui_overlay && shape.layer >= Layer2d::UI {
                        &mut ui_ops
                    } else if shadow_split_layer
                        .is_some_and(|cut| item_sort_key.outer_layer() < cut)
                    {
                        &mut world_receiver_ops
                    } else {
                        &mut world_ops
                    };
                    if let Some(DrawOp::Shape {
                        blend,
                        scissor: prev_scissor,
                        end,
                        ..
                    }) = target_ops.last_mut()
                        && *blend == shape_blend
                        && *prev_scissor == scissor
                    {
                        *end += 1;
                    } else {
                        target_ops.push(DrawOp::Shape {
                            blend: shape_blend,
                            scissor,
                            start: idx,
                            end: idx + 1,
                        });
                        shape_draw_calls = shape_draw_calls.saturating_add(1);
                    }
                }
                DrawItem::SdfGlyph(glyph) => {
                    let Some(scissor) = clamp_scissor(glyph.clip_rect_px) else {
                        continue;
                    };
                    let font_idx = usize::try_from(glyph.font.index()).unwrap_or(usize::MAX);
                    let Some(&(_, font_bg)) = self.sdf_font_atlases.get(font_idx) else {
                        continue;
                    };
                    let idx = u32::try_from(glyph_instances.len()).map_err(|_| {
                        GpuError::ArithmeticOverflow {
                            context: "Renderer2d::sdf_glyph_index",
                        }
                    })?;
                    glyph_instances.push(pack_gpu_sdf_glyph_rel(glyph, cam_origin_f64));
                    let target_ops = if defer_ui_overlay && glyph.layer >= Layer2d::UI {
                        &mut ui_ops
                    } else if shadow_split_layer
                        .is_some_and(|cut| item_sort_key.outer_layer() < cut)
                    {
                        &mut world_receiver_ops
                    } else {
                        &mut world_ops
                    };
                    if let Some(DrawOp::SdfGlyph {
                        bind_group,
                        scissor: prev_scissor,
                        end,
                        ..
                    }) = target_ops.last_mut()
                        && *bind_group == font_bg
                        && *prev_scissor == scissor
                    {
                        *end += 1;
                    } else {
                        target_ops.push(DrawOp::SdfGlyph {
                            bind_group: font_bg,
                            scissor,
                            start: idx,
                            end: idx + 1,
                        });
                        sdf_glyph_draw_calls = sdf_glyph_draw_calls.saturating_add(1);
                    }
                }
                DrawItem::Mesh(mesh) => {
                    let Some(scissor) = clamp_scissor(mesh.clip_rect_px) else {
                        continue;
                    };
                    let Some(mres) = self.mesh2d.as_mut() else {
                        continue;
                    };
                    let max_v = usize::try_from(MAX_MESH_VERTICES_2D).unwrap_or(16_384);
                    let max_i = usize::try_from(MAX_MESH_INDICES_2D).unwrap_or(49_152);
                    let tri_indices = (mesh.indices.len() / 3) * 3;
                    if tri_indices == 0
                        || mesh_vertices.len().saturating_add(mesh.vertices.len()) > max_v
                        || mesh_indices.len().saturating_add(tri_indices) > max_i
                    {
                        continue;
                    }
                    let base_v = u32::try_from(mesh_vertices.len()).unwrap_or(0);
                    let idx_start = u32::try_from(mesh_indices.len()).unwrap_or(0);
                    let mesh_v_len = u32::try_from(mesh.vertices.len()).unwrap_or(0);
                    mesh_vertices.extend(mesh.vertices.iter().map(|v| {
                        let mut rv = *v;
                        #[allow(clippy::cast_possible_truncation)]
                        {
                            if rv.pos_px[0].is_finite() {
                                rv.pos_px[0] = (f64::from(rv.pos_px[0]) - cam_origin_f64[0]) as f32;
                            }
                            if rv.pos_px[1].is_finite() {
                                rv.pos_px[1] = (f64::from(rv.pos_px[1]) - cam_origin_f64[1]) as f32;
                            }
                        }
                        rv
                    }));
                    for &local_idx in &mesh.indices[..tri_indices] {
                        let clamped = local_idx.min(mesh_v_len.saturating_sub(1));
                        mesh_indices.push(base_v.saturating_add(clamped));
                    }
                    let idx_end = u32::try_from(mesh_indices.len()).unwrap_or(idx_start);
                    let mesh_bg = if let Some(slot) = mesh.texture {
                        if self.table.resolve(slot).is_ok()
                            && let Some(&tex) = self.slot_textures.get(&slot.index())
                        {
                            mres.bind_group_for_slot(gpu, slot.index(), tex)?
                        } else {
                            let err_tex = self.table.texture_or_error(slot);
                            mres.bind_group_for_slot(gpu, 0, err_tex)?
                        }
                    } else {
                        mres.white_bg
                    };
                    let mesh_blend = match mesh.blend {
                        BlendMode::Opaque => BlendMode::Opaque,
                        BlendMode::Additive => BlendMode::Additive,
                        BlendMode::PremultipliedAlpha => BlendMode::PremultipliedAlpha,
                        _ => BlendMode::AlphaBlend,
                    };
                    let target_ops = if defer_ui_overlay && mesh.layer >= Layer2d::UI {
                        &mut ui_ops
                    } else if shadow_split_layer
                        .is_some_and(|cut| item_sort_key.outer_layer() < cut)
                    {
                        &mut world_receiver_ops
                    } else {
                        &mut world_ops
                    };
                    if let Some(DrawOp::Mesh {
                        blend,
                        bind_group,
                        scissor: prev_scissor,
                        index_end,
                        ..
                    }) = target_ops.last_mut()
                        && *blend == mesh_blend
                        && *bind_group == mesh_bg
                        && *prev_scissor == scissor
                        && *index_end == idx_start
                    {
                        *index_end = idx_end;
                    } else {
                        target_ops.push(DrawOp::Mesh {
                            blend: mesh_blend,
                            bind_group: mesh_bg,
                            scissor,
                            index_start: idx_start,
                            index_end: idx_end,
                        });
                    }
                    mesh_count = mesh_count.saturating_add(1);
                }
            }
        }

        let mask_slice = if mask_instances.is_empty() {
            None
        } else {
            Some(self.instance_ring.write_slice(gpu, &mask_instances)?)
        };
        let indexed_mask_slice = if indexed_mask_instances.is_empty() {
            None
        } else if let Some(igpu) = self.indexed_gpu.as_mut() {
            Some(igpu.ring.write_slice(gpu, &indexed_mask_instances)?)
        } else {
            None
        };
        let instance_slice = if instances.is_empty() {
            None
        } else {
            Some(self.instance_ring.write_slice(gpu, &instances)?)
        };
        let indexed_instance_slice = if indexed_instances.is_empty() {
            None
        } else if let Some(igpu) = self.indexed_gpu.as_mut() {
            Some(igpu.ring.write_slice(gpu, &indexed_instances)?)
        } else {
            None
        };
        let normal_slice = if normal_instances.is_empty() {
            None
        } else {
            Some(self.instance_ring.write_slice(gpu, &normal_instances)?)
        };
        let shape_slice = if shape_instances.is_empty() {
            None
        } else {
            Some(self.sdf_ring.write_slice(gpu, &shape_instances)?)
        };
        let glyph_slice = if glyph_instances.is_empty() {
            None
        } else {
            Some(self.sdf_text_ring.write_slice(gpu, &glyph_instances)?)
        };
        let mesh_triangle_count = u32::try_from(mesh_indices.len() / 3).unwrap_or(0);
        if mesh_triangle_count > 0
            && let Some(mres) = self.mesh2d.as_ref()
        {
            gpu.write_buffer(mres.vtx_buf, 0, bytemuck::cast_slice(&mesh_vertices))?;
            gpu.write_buffer(mres.idx_buf, 0, bytemuck::cast_slice(&mesh_indices))?;
        }

        // Lazily initialize and upload reflective 2D water regions only when submitted.
        let water_cap = usize::try_from(MAX_WATER_REGIONS_2D).unwrap_or(64);
        let water_count_usize = water_regions.len().min(water_cap);
        let water_region_count = u32::try_from(water_count_usize).unwrap_or(0);
        if water_region_count > 0 {
            if self.water.is_none() {
                self.water = Some(Water2dResources::new(
                    gpu,
                    self.config.width,
                    self.config.height,
                    self.camera_bgl,
                )?);
            }
            if let Some(water) = self.water.as_ref() {
                let water_gpu: Vec<GpuWater2d> = water_regions[..water_count_usize]
                    .iter()
                    .map(|region| {
                        let mut g = region.to_gpu();
                        g.pos_size[0] = camera_relative_px(g.pos_size[0], cam_origin_f64[0]);
                        g.pos_size[1] = camera_relative_px(g.pos_size[1], cam_origin_f64[1]);
                        g
                    })
                    .collect();
                gpu.write_buffer(water.inst_buf, 0, bytemuck::cast_slice(&water_gpu))?;
            }
        }

        // Lazily initialize and upload screen-space 2D distortion lenses only when submitted.
        let dist_cap = usize::try_from(MAX_DISTORTIONS_2D).unwrap_or(64);
        let dist_count_usize = distortions.len().min(dist_cap);
        let distortion_count = u32::try_from(dist_count_usize).unwrap_or(0);
        if distortion_count > 0 {
            if self.distortion.is_none() {
                self.distortion = Some(Distortion2dResources::new(
                    gpu,
                    self.config.width,
                    self.config.height,
                    self.camera_bgl,
                )?);
            }
            if let Some(dist) = self.distortion.as_ref() {
                let dist_gpu: Vec<GpuDistortion2d> = distortions[..dist_count_usize]
                    .iter()
                    .map(|lens| {
                        let mut g = lens.to_gpu();
                        g.rect[0] = camera_relative_px(g.rect[0], cam_origin_f64[0]);
                        g.rect[1] = camera_relative_px(g.rect[1], cam_origin_f64[1]);
                        g
                    })
                    .collect();
                gpu.write_buffer(dist.inst_buf, 0, bytemuck::cast_slice(&dist_gpu))?;
            }
        }

        // Lazily initialize and upload 2D visibility polygons & Fog-of-War grid only when enabled.
        let mut fow_vis_index_count = 0u32;
        if fog_of_war_active && let Some(fow_pass) = fog_of_war {
            if self.fog_of_war.is_none() {
                self.fog_of_war = Some(FogOfWar2dResources::new(
                    gpu,
                    self.config.width,
                    self.config.height,
                    self.camera_bgl,
                )?);
            }
            if let Some(fow_res) = self.fog_of_war.as_mut() {
                fow_res.sync_explored_grid(gpu, fow_pass.explored_grid)?;
                let mut vis_verts = Vec::new();
                let mut vis_indices = Vec::new();
                for poly in fow_pass.polygons {
                    poly.append_mask_geometry(&mut vis_verts, &mut vis_indices);
                }
                for v in &mut vis_verts {
                    v.pos_world[0] = camera_relative_px(v.pos_world[0], cam_origin_f64[0]);
                    v.pos_world[1] = camera_relative_px(v.pos_world[1], cam_origin_f64[1]);
                }
                if !vis_verts.is_empty() && !vis_indices.is_empty() {
                    gpu.write_buffer(fow_res.vtx_buf, 0, bytemuck::cast_slice(&vis_verts))?;
                    gpu.write_buffer(fow_res.idx_buf, 0, bytemuck::cast_slice(&vis_indices))?;
                    fow_vis_index_count = u32::try_from(vis_indices.len()).unwrap_or(0);
                }
                let fog_u = fow_pass
                    .settings
                    .to_uniform_at_camera(fow_pass.explored_grid, cam_origin_f64);
                gpu.write_buffer(fow_res.fog_ubo, 0, bytemuck::bytes_of(&fog_u))?;
            }
        }

        // Lazily initialize and upload GPU 2D weather & volumetric light shaft uniform only when active.
        if weather_active && let Some(w_settings) = weather {
            if self.weather.is_none() {
                self.weather = Some(Weather2dResources::new(gpu, self.camera_bgl)?);
            }
            if let Some(w_res) = self.weather.as_ref() {
                let wu = w_settings.to_uniform_at_camera(cam_origin_f64);
                gpu.write_buffer(w_res.ubo, 0, bytemuck::bytes_of(&wu))?;
            }
        }

        // Upload lighting parameters if the removable lighting feature is active.
        if lighting_active && let Some(settings) = lighting_settings {
            let light_z = if normal_slice.is_some() {
                self.normal_light_height_px.max(1.0)
            } else {
                0.0
            };
            let raw = pack_raw_lights_with_normal_height(
                settings,
                [self.config.width, self.config.height],
                light_z,
            );
            match self.lighting.as_ref() {
                Some(LightingResources::ComputeStorage { raw_buf, .. }) => {
                    gpu.write_buffer(*raw_buf, 0, bytemuck::bytes_of(&raw))?;
                }
                Some(LightingResources::UniformFallback { ubo_buf, .. }) => {
                    let prepared = preprocess_lights_cpu(&raw);
                    gpu.write_buffer(*ubo_buf, 0, bytemuck::bytes_of(&prepared))?;
                }
                None => {}
            }
        }

        // Lazily compile hardware stencil resources ONLY when `active_channel_bits != 0`.
        let ui_uses_stencil = active_channel_bits != 0
            && ui_ops.iter().any(|op| {
                matches!(
                    op,
                    DrawOp::Sprite { mask, .. } | DrawOp::IndexedSprite { mask, .. }
                        if mask.is_masked()
                )
            });
        let normals_use_stencil = active_channel_bits != 0
            && normal_batches
                .iter()
                .any(|&(_, _, mask, _, _)| mask.is_masked());
        let mut stencil_tex_opt: Option<TextureHandle> = None;
        let mut stencil_pass_pipes: Option<PassPipelines2d> = None;
        let mut stencil_normal_pipes: Option<(
            RenderPipelineHandle,
            [Option<RenderPipelineHandle>; 8],
        )> = None;
        if active_channel_bits != 0 {
            let table_bgl = self.table.bind_group_layout();
            if self.stencil.is_none() {
                self.stencil = Some(StencilMask2dResources::new(
                    gpu,
                    self.config.width,
                    self.config.height,
                    self.sprite_shader,
                    self.camera_bgl,
                    table_bgl,
                )?);
            }
            let mut need_indexed_stencil = false;
            let mut indexed_masked_reqs: Vec<(usize, u8)> = Vec::new();
            if let Some(st) = self.stencil.as_mut() {
                for &(ch, _, _, _, _) in &mask_batches {
                    st.ensure_mask_writer(gpu, self.sprite_shader, self.camera_bgl, table_bgl, ch)?;
                }
                let mut need_sdf = false;
                let mut need_sdf_text = false;
                let mut need_mesh = false;
                let ops_iter =
                    world_receiver_ops
                        .iter()
                        .chain(world_ops.iter())
                        .chain(if ui_uses_stencil {
                            ui_ops.as_slice()
                        } else {
                            &[]
                        });
                for op in ops_iter {
                    match *op {
                        DrawOp::Sprite { blend, mask, .. } => {
                            if mask.is_masked() {
                                st.ensure_sprite_tester(
                                    gpu,
                                    self.sprite_shader,
                                    self.camera_bgl,
                                    table_bgl,
                                    sprite_blend_index(blend),
                                    mask.clamped_channel(),
                                )?;
                            }
                        }
                        DrawOp::IndexedSprite { blend, mask, .. } => {
                            need_indexed_stencil = true;
                            if mask.is_masked() {
                                indexed_masked_reqs
                                    .push((sprite_blend_index(blend), mask.clamped_channel()));
                            }
                        }
                        DrawOp::Shape { .. } => need_sdf = true,
                        DrawOp::SdfGlyph { .. } => need_sdf_text = true,
                        DrawOp::Mesh { .. } => need_mesh = true,
                    }
                }
                let (sdf_a, sdf_add) = if need_sdf {
                    let [a, b] =
                        st.ensure_sdf_passthrough(gpu, self.sdf_shader, self.camera_bgl)?;
                    (a, b)
                } else {
                    (self.sdf_pipe_alpha, self.sdf_pipe_additive)
                };
                let sdf_txt = if need_sdf_text {
                    st.ensure_sdf_text_passthrough(
                        gpu,
                        self.sdf_text_shader,
                        self.camera_bgl,
                        self.sdf_text_bgl,
                    )?
                } else {
                    self.sdf_text_pipe
                };
                let st_mesh_handles = if need_mesh && let Some(mres) = self.mesh2d.as_ref() {
                    let mp = st.ensure_mesh2d_passthrough(gpu, mres, self.camera_bgl)?;
                    Some((mres.vtx_buf, mres.idx_buf, mp))
                } else {
                    self.mesh2d.as_ref().map(|m| {
                        (
                            m.vtx_buf,
                            m.idx_buf,
                            [
                                m.pipe_opaque,
                                m.pipe_alpha,
                                m.pipe_additive,
                                m.pipe_premultiplied,
                            ],
                        )
                    })
                };
                if normals_use_stencil {
                    let npass = st.ensure_normal_passthrough(
                        gpu,
                        self.normal_shader,
                        self.camera_bgl,
                        table_bgl,
                    )?;
                    for &(_, _, mask, _, _) in &normal_batches {
                        if mask.is_masked() {
                            st.ensure_normal_tester(
                                gpu,
                                self.normal_shader,
                                self.camera_bgl,
                                table_bgl,
                                mask.clamped_channel(),
                            )?;
                        }
                    }
                    stencil_normal_pipes = Some((npass, st.normal_test_pipes));
                }
                stencil_tex_opt = Some(st.stencil_tex);
                stencil_pass_pipes = Some(PassPipelines2d {
                    sprite_pipes: st.sprite_passthrough_pipes,
                    sprite_test_pipes: st.sprite_test_pipes,
                    indexed_pipes: None,
                    indexed_test_pipes: [[None; 8]; 4],
                    sdf_alpha: sdf_a,
                    sdf_additive: sdf_add,
                    sdf_text: sdf_txt,
                    mesh_handles: st_mesh_handles,
                });
            }
            if let Some(igpu) = self.indexed_gpu.as_mut() {
                for &(ch, _, _, _, _) in &indexed_mask_batches {
                    igpu.ensure_mask_writer(gpu, self.camera_bgl, ch)?;
                }
                if need_indexed_stencil {
                    let ipass = igpu.ensure_stencil_passthrough(gpu, self.camera_bgl)?;
                    for (b_idx, ch) in indexed_masked_reqs {
                        igpu.ensure_stencil_tester(gpu, self.camera_bgl, b_idx, ch)?;
                    }
                    if let Some(sp) = stencil_pass_pipes.as_mut() {
                        sp.indexed_pipes = Some(ipass);
                        sp.indexed_test_pipes = igpu.stencil_test_pipes;
                    }
                }
            }
        }
        let mask_write_pipes = self
            .stencil
            .as_ref()
            .map_or([None; 8], |st| st.mask_write_pipes);
        let indexed_mask_write_pipes = self
            .indexed_gpu
            .as_ref()
            .map_or([None; 8], |ig| ig.mask_write_pipes);

        struct ShadowPassPlan2d {
            mask_tex: TextureHandle,
            pass_bg: BindGroupHandle,
            slice: engine_gpu::RingSlice,
            contact_pipe: RenderPipelineHandle,
            contact_end: u32,
            rgba_pipe: RenderPipelineHandle,
            rgba_batches: Vec<(BindGroupHandle, u32, u32)>,
            indexed_pipe: Option<RenderPipelineHandle>,
            indexed_batches: Vec<(BindGroupHandle, u32, u32)>,
            resolve_pipe: RenderPipelineHandle,
            resolve_bg: BindGroupHandle,
        }

        let mut shadow_quad_count = 0u32;
        let mut shadow_draw_calls = 0u32;
        let mut shadow_pass_plan: Option<ShadowPassPlan2d> = None;
        if shadow_active && let Some(sh_cfg) = shadow_settings {
            if self.shadow.is_none() {
                self.shadow = Some(Shadow2dGpuResources::new(
                    gpu,
                    self.config.width,
                    self.config.height,
                    self.table.mode(),
                    self.table.bind_group_layout(),
                    self.camera_ubo,
                    self.config.max_sprites_per_frame,
                )?);
            }
            let indexed_bgl_opt = self.indexed_gpu.as_ref().map(|ig| ig.bgl);
            if let Some(sh) = self.shadow.as_mut() {
                sh.ring.begin_frame();
                let indexed_pipe_opt = if !shadow_indexed_raw.is_empty()
                    && let Some(ibgl) = indexed_bgl_opt
                {
                    Some(sh.ensure_indexed_pipe(gpu, ibgl)?)
                } else {
                    None
                };
                let resolve_pipe = if active_channel_bits != 0 {
                    sh.ensure_resolve_stencil_passthrough(gpu)?
                } else {
                    sh.resolve_pipe
                };
                #[allow(clippy::cast_precision_loss)]
                let scene_zoom = sh_cfg.effective_scene_zoom() as f32;
                #[allow(clippy::cast_precision_loss)]
                let art_zoom = sh_cfg.art_zoom() as f32;
                #[allow(clippy::cast_precision_loss)]
                let density_f = sh_cfg.effective_density() as f32;
                let pad_world = if sh_cfg.effective_density() > 1 {
                    1.0 / art_zoom
                } else {
                    0.0
                };
                let grid_u = ShadowGridUniformGpu {
                    scene_zoom_art_zoom_density_pad: [scene_zoom, art_zoom, density_f, pad_world],
                };
                let resolve_u = ShadowResolveUniformGpu {
                    color_opacity: [
                        sh_cfg.color_rgb[0].clamp(0.0, 1.0),
                        sh_cfg.color_rgb[1].clamp(0.0, 1.0),
                        sh_cfg.color_rgb[2].clamp(0.0, 1.0),
                        sh_cfg.opacity.clamp(0.0, 1.0),
                    ],
                };
                #[allow(clippy::cast_possible_truncation)]
                let shadow_cam_u = Camera2dUniform {
                    origin_inv_size: [
                        (f64::from(cam_ubo.origin_inv_size[0]) - shadow_anchor_world_px[0]) as f32,
                        (f64::from(cam_ubo.origin_inv_size[1]) - shadow_anchor_world_px[1]) as f32,
                        cam_ubo.origin_inv_size[2],
                        cam_ubo.origin_inv_size[3],
                    ],
                };
                gpu.write_buffer(sh.cam_ubo, 0, bytemuck::bytes_of(&shadow_cam_u))?;
                gpu.write_buffer(sh.grid_ubo, 0, bytemuck::bytes_of(&grid_u))?;
                gpu.write_buffer(sh.resolve_ubo, 0, bytemuck::bytes_of(&resolve_u))?;

                let mut all_shadow_quads: Vec<ShadowQuadGpu> = Vec::with_capacity(
                    shadow_contact_quads
                        .len()
                        .saturating_add(shadow_rgba_raw.len())
                        .saturating_add(shadow_indexed_raw.len()),
                );
                let contact_end = u32::try_from(shadow_contact_quads.len()).unwrap_or(0);
                all_shadow_quads.extend_from_slice(&shadow_contact_quads);
                if contact_end > 0 {
                    shadow_draw_calls = shadow_draw_calls.saturating_add(1);
                }

                let mut rgba_batches: Vec<(BindGroupHandle, u32, u32)> = Vec::new();
                for &(bg, q) in &shadow_rgba_raw {
                    let cur = u32::try_from(all_shadow_quads.len()).unwrap_or(0);
                    all_shadow_quads.push(q);
                    if let Some(last) = rgba_batches.last_mut()
                        && last.0 == bg
                    {
                        last.2 = cur.saturating_add(1);
                    } else {
                        rgba_batches.push((bg, cur, cur.saturating_add(1)));
                        shadow_draw_calls = shadow_draw_calls.saturating_add(1);
                    }
                }

                let mut indexed_batches: Vec<(BindGroupHandle, u32, u32)> = Vec::new();
                if indexed_pipe_opt.is_some() {
                    for &(bg, q) in &shadow_indexed_raw {
                        let cur = u32::try_from(all_shadow_quads.len()).unwrap_or(0);
                        all_shadow_quads.push(q);
                        if let Some(last) = indexed_batches.last_mut()
                            && last.0 == bg
                        {
                            last.2 = cur.saturating_add(1);
                        } else {
                            indexed_batches.push((bg, cur, cur.saturating_add(1)));
                            shadow_draw_calls = shadow_draw_calls.saturating_add(1);
                        }
                    }
                }

                shadow_quad_count = u32::try_from(all_shadow_quads.len()).unwrap_or(0);
                let sh_slice = sh.ring.write_slice(gpu, &all_shadow_quads)?;
                shadow_pass_plan = Some(ShadowPassPlan2d {
                    mask_tex: sh.mask_tex,
                    pass_bg: sh.pass_bg,
                    slice: sh_slice,
                    contact_pipe: sh.contact_pipe,
                    contact_end,
                    rgba_pipe: sh.rgba_pipe,
                    rgba_batches,
                    indexed_pipe: indexed_pipe_opt,
                    indexed_batches,
                    resolve_pipe,
                    resolve_bg: sh.resolve_bg,
                });
            }
        }

        let mut look_grade_plan: Option<(TextureHandle, RenderPipelineHandle, BindGroupHandle)> =
            None;
        let mut look_fog_plan: Option<(TextureHandle, RenderPipelineHandle, BindGroupHandle)> =
            None;
        let mut look_trans_plan: Option<(TextureHandle, RenderPipelineHandle, BindGroupHandle)> =
            None;
        if grade_active || fog_active || vignette_active || transition_active {
            if self.look.is_none() {
                self.look = Some(Look2dGpuResources::new(
                    gpu,
                    self.config.width,
                    self.config.height,
                )?);
            }
            let resolved_fog_input = if fog_active && let Some((fs, snapped_off)) = fog {
                let nwp = if fs.noise_world_px.is_finite() {
                    fs.noise_world_px.max(1e-4)
                } else {
                    8.0
                };
                if let Some(nslot) = fs.noise
                    && self.table.resolve(nslot).is_ok()
                    && let Some(&ntex) = self.slot_textures.get(&nslot.index())
                {
                    let dims = self
                        .slot_texture_dims
                        .get(&nslot.index())
                        .copied()
                        .unwrap_or([1, 1]);
                    Some((
                        2.0_f32,
                        nslot.index(),
                        Some(ntex),
                        dims,
                        nwp,
                        snapped_off,
                        fs.color_rgb,
                        fs.opacity,
                    ))
                } else {
                    Some((
                        1.0_f32,
                        0u32,
                        None,
                        [1u32, 1u32],
                        nwp,
                        snapped_off,
                        fs.color_rgb,
                        fs.opacity,
                    ))
                }
            } else {
                None
            };
            if let Some(look) = self.look.as_mut() {
                if let Some((pair_key, tex_a, tex_b, blend_c, strength_c, cube_n)) = resolved_grade
                {
                    let gu = crate::look2d::GradeUniform2d {
                        blend: blend_c,
                        strength: strength_c,
                        lut_size: cube_n,
                        bypass: 0.0,
                    };
                    gpu.write_buffer(look.grade_ubo, 0, bytemuck::bytes_of(&gu))?;
                    let gbg = look.grade_bind_group_for_pair(gpu, pair_key, tex_a, tex_b)?;
                    look_grade_plan = Some((look.snapshot_tex, look.grade_pipe, gbg));
                }
                if fog_active || vignette_active {
                    let clean_unit = |v: f32| -> f32 {
                        if v.is_finite() {
                            v.clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    };
                    let ox = if cam_ubo.origin_inv_size[0].is_finite() {
                        f64::from(cam_ubo.origin_inv_size[0])
                    } else {
                        0.0
                    };
                    let oy = if cam_ubo.origin_inv_size[1].is_finite() {
                        f64::from(cam_ubo.origin_inv_size[1])
                    } else {
                        0.0
                    };
                    let inv_w = f64::from(cam_ubo.origin_inv_size[2]);
                    let inv_h = f64::from(cam_ubo.origin_inv_size[3]);
                    let view_world_w = if inv_w.is_finite() && inv_w > 0.0 {
                        1.0 / inv_w
                    } else {
                        f64::from(self.config.width.max(1))
                    };
                    let view_world_h = if inv_h.is_finite() && inv_h > 0.0 {
                        1.0 / inv_h
                    } else {
                        f64::from(self.config.height.max(1))
                    };
                    let step_x = view_world_w / f64::from(self.config.width.max(1));
                    let step_y = view_world_h / f64::from(self.config.height.max(1));

                    let (fog_mode, slot_key, noise_tex_opt, nwp, base_x, base_y, fog_rgba) =
                        if let Some((mode, skey, ntex, [nw, nh], nwp_v, snapped_off, f_rgb, f_op)) =
                            resolved_fog_input
                        {
                            let period_x = (f64::from(nw.max(1)) * f64::from(nwp_v)).max(1.0);
                            let period_y = (f64::from(nh.max(1)) * f64::from(nwp_v)).max(1.0);
                            let off_x = if snapped_off[0].is_finite() {
                                f64::from(snapped_off[0])
                            } else {
                                0.0
                            };
                            let off_y = if snapped_off[1].is_finite() {
                                f64::from(snapped_off[1])
                            } else {
                                0.0
                            };
                            let bx = (ox - off_x).rem_euclid(period_x);
                            let by = (oy - off_y).rem_euclid(period_y);
                            (
                                mode,
                                skey,
                                ntex,
                                nwp_v,
                                bx,
                                by,
                                [
                                    clean_unit(f_rgb[0]),
                                    clean_unit(f_rgb[1]),
                                    clean_unit(f_rgb[2]),
                                    clean_unit(f_op),
                                ],
                            )
                        } else {
                            (0.0_f32, 0u32, None, 8.0_f32, 0.0_f64, 0.0_f64, [0.0; 4])
                        };

                    let (vig_flag, vig_width, vig_rgba) = if let Some(vs) = vignette
                        && vs.is_active()
                    {
                        let vw = if vs.width_px.is_finite() {
                            vs.width_px.max(1.0)
                        } else {
                            40.0
                        };
                        (
                            1.0_f32,
                            vw,
                            [
                                clean_unit(vs.color_rgb[0]),
                                clean_unit(vs.color_rgb[1]),
                                clean_unit(vs.color_rgb[2]),
                                clean_unit(vs.edge_opacity),
                            ],
                        )
                    } else {
                        (0.0_f32, 40.0_f32, [0.0; 4])
                    };

                    #[allow(clippy::cast_possible_truncation)]
                    let fu = FogVignetteUniform2d {
                        flags_params: [fog_mode, vig_flag, nwp, vig_width],
                        world_origin_step: [
                            base_x as f32,
                            base_y as f32,
                            step_x as f32,
                            step_y as f32,
                        ],
                        fog_color_opacity: fog_rgba,
                        vig_color_opacity: vig_rgba,
                    };
                    gpu.write_buffer(look.fog_ubo, 0, bytemuck::bytes_of(&fu))?;
                    let fbg = look.fog_bind_group_for_noise(gpu, slot_key, noise_tex_opt)?;
                    look_fog_plan = Some((look.snapshot_tex, look.fog_pipe, fbg));
                }
                if let Some((kind, cov, color)) = resolved_transition {
                    let (mode_f, block_f) = match kind {
                        TransitionKind2d::Fade | TransitionKind2d::Flash => (0.0, 1.0),
                        TransitionKind2d::Wipe => (1.0, 1.0),
                        TransitionKind2d::Mosaic { block_px } => {
                            #[allow(clippy::cast_precision_loss)]
                            {
                                (2.0, block_px.clamp(1, 1024) as f32)
                            }
                        }
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let wf = self.config.width as f32;
                    #[allow(clippy::cast_precision_loss)]
                    let hf = self.config.height as f32;
                    let tu = TransitionUniformGpu {
                        color: [
                            if color[0].is_finite() {
                                color[0].clamp(0.0, 1.0)
                            } else {
                                0.0
                            },
                            if color[1].is_finite() {
                                color[1].clamp(0.0, 1.0)
                            } else {
                                0.0
                            },
                            if color[2].is_finite() {
                                color[2].clamp(0.0, 1.0)
                            } else {
                                0.0
                            },
                            if color[3].is_finite() {
                                color[3].clamp(0.0, 1.0)
                            } else {
                                1.0
                            },
                        ],
                        mode_strength_block_pad: [mode_f, cov.clamp(0.0, 1.0), block_f, 0.0],
                        rect: [0.0, 0.0, wf, hf],
                    };
                    gpu.write_buffer(look.trans_ubo, 0, bytemuck::bytes_of(&tu))?;
                    look_trans_plan = Some((look.snapshot_tex, look.trans_pipe, look.trans_bg));
                }
            }
        }

        let mut enc: FrameEncoder = gpu.create_encoder("renderer2d_frame");
        if used_compute_lighting
            && let Some(LightingResources::ComputeStorage {
                prep_pipe, prep_bg, ..
            }) = self.lighting.as_ref()
        {
            enc.compute_pass(gpu, "lighting_2d_compute_prep", |cpass| {
                cpass.set_pipeline(*prep_pipe)?;
                cpass.set_bind_group(0, *prep_bg)?;
                cpass.dispatch(1, 1, 1)
            })?;
        }

        let camera_bg = self.camera_bg;
        let quad_ib = self.quad_ib;
        let pipe_opaque = self.pipe_opaque;
        let pipe_alpha = self.pipe_alpha;
        let pipe_additive = self.pipe_additive;
        let pipe_premultiplied = self.pipe_premultiplied;
        let sdf_pipe_alpha = self.sdf_pipe_alpha;
        let sdf_pipe_additive = self.sdf_pipe_additive;
        let sdf_text_pipe = self.sdf_text_pipe;
        let mesh_draw_handles = self.mesh2d.as_ref().map(|m| {
            (
                m.vtx_buf,
                m.idx_buf,
                [
                    m.pipe_opaque,
                    m.pipe_alpha,
                    m.pipe_additive,
                    m.pipe_premultiplied,
                ],
            )
        });

        let plain_indexed_pipes = self.indexed_gpu.as_ref().map(|ig| ig.pipes);
        let plain_pass_pipes = PassPipelines2d {
            sprite_pipes: [pipe_opaque, pipe_alpha, pipe_additive, pipe_premultiplied],
            sprite_test_pipes: [[None; 8]; 4],
            indexed_pipes: plain_indexed_pipes,
            indexed_test_pipes: [[None; 8]; 4],
            sdf_alpha: sdf_pipe_alpha,
            sdf_additive: sdf_pipe_additive,
            sdf_text: sdf_text_pipe,
            mesh_handles: mesh_draw_handles,
        };

        let count_scissor_changes = |ops: &[DrawOp]| -> u32 {
            let mut cur = full_scissor;
            let mut changes = 0u32;
            for op in ops {
                let s = op.scissor();
                if s != cur {
                    cur = s;
                    changes = changes.saturating_add(1);
                }
            }
            changes
        };
        let mut mask_scissor_changes = 0u32;
        {
            let mut cur = full_scissor;
            for &(_, _, s, _, _) in mask_batches.iter().chain(indexed_mask_batches.iter()) {
                if s != cur {
                    cur = s;
                    mask_scissor_changes = mask_scissor_changes.saturating_add(1);
                }
            }
            if cur != full_scissor {
                mask_scissor_changes = mask_scissor_changes.saturating_add(1);
            }
        }
        let scissor_changes = mask_scissor_changes
            .saturating_add(count_scissor_changes(&world_receiver_ops))
            .saturating_add(count_scissor_changes(&world_ops))
            .saturating_add(count_scissor_changes(&ui_ops));

        let emit_ops = |pass: &mut engine_gpu::RenderPassEncoder<'_>,
                        ops: &[DrawOp],
                        pipes: &PassPipelines2d|
         -> Result<(), GpuError> {
            if ops.is_empty() {
                return Ok(());
            }
            pass.set_bind_group(0, camera_bg)?;
            pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
            let mut bound_kind: u8 = 0; // 1 = sprite, 2 = sdf shape, 3 = sdf text glyph, 4 = mesh2d
            let mut current_scissor = full_scissor;
            for op in ops {
                let s = op.scissor();
                if s != current_scissor {
                    pass.set_scissor_rect(s[0], s[1], s[2], s[3]);
                    current_scissor = s;
                }
                match *op {
                    DrawOp::Sprite {
                        blend,
                        bind_group,
                        mask,
                        start,
                        end,
                        ..
                    } => {
                        if let Some(slice) = instance_slice {
                            if bound_kind == 4 {
                                pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                            }
                            if bound_kind != 1 {
                                pass.set_vertex_buffer_slice(
                                    0,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                bound_kind = 1;
                            }
                            let b_idx = sprite_blend_index(blend);
                            if mask.is_masked() {
                                let ch = usize::from(mask.clamped_channel());
                                let pipe =
                                    pipes.sprite_test_pipes[b_idx][ch].ok_or_else(|| {
                                        GpuError::InvalidDescriptor {
                                            field: "Sprite2d.mask_interaction",
                                            detail: format!(
                                                "missing stencil test pipeline for blend {b_idx} ch {ch}"
                                            ),
                                        }
                                    })?;
                                pass.set_pipeline(pipe)?;
                                let stencil_ref = match mask.mode {
                                    MaskInteraction::VisibleInsideMask => 1u32 << ch,
                                    MaskInteraction::VisibleOutsideMask | MaskInteraction::None => {
                                        0
                                    }
                                };
                                pass.set_stencil_reference(stencil_ref);
                            } else {
                                pass.set_pipeline(pipes.sprite_pipes[b_idx])?;
                            }
                            pass.set_bind_group(1, bind_group)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    }
                    DrawOp::IndexedSprite {
                        blend,
                        bind_group,
                        mask,
                        start,
                        end,
                        ..
                    } => {
                        if let (Some(slice), Some(ipipes)) =
                            (indexed_instance_slice, pipes.indexed_pipes)
                        {
                            if bound_kind == 4 {
                                pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                            }
                            if bound_kind != 5 {
                                pass.set_vertex_buffer_slice(
                                    0,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                bound_kind = 5;
                            }
                            let b_idx = sprite_blend_index(blend);
                            if mask.is_masked() {
                                let ch = usize::from(mask.clamped_channel());
                                let pipe =
                                    pipes.indexed_test_pipes[b_idx][ch].ok_or_else(|| {
                                        GpuError::InvalidDescriptor {
                                            field: "IndexedSprite2d.mask_interaction",
                                            detail: format!(
                                                "missing indexed stencil test pipeline for blend {b_idx} ch {ch}"
                                            ),
                                        }
                                    })?;
                                pass.set_pipeline(pipe)?;
                                let stencil_ref = match mask.mode {
                                    MaskInteraction::VisibleInsideMask => 1u32 << ch,
                                    MaskInteraction::VisibleOutsideMask | MaskInteraction::None => {
                                        0
                                    }
                                };
                                pass.set_stencil_reference(stencil_ref);
                            } else {
                                pass.set_pipeline(ipipes[b_idx])?;
                            }
                            pass.set_bind_group(1, bind_group)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    }
                    DrawOp::Shape {
                        blend, start, end, ..
                    } => {
                        if let Some(slice) = shape_slice {
                            if bound_kind == 4 {
                                pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                            }
                            if bound_kind != 2 {
                                pass.set_vertex_buffer_slice(
                                    0,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                bound_kind = 2;
                            }
                            let pipe = if blend == BlendMode::Additive {
                                pipes.sdf_additive
                            } else {
                                pipes.sdf_alpha
                            };
                            pass.set_pipeline(pipe)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    }
                    DrawOp::SdfGlyph {
                        bind_group,
                        start,
                        end,
                        ..
                    } => {
                        if let Some(slice) = glyph_slice {
                            if bound_kind == 4 {
                                pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                            }
                            if bound_kind != 3 {
                                pass.set_vertex_buffer_slice(
                                    0,
                                    slice.buffer,
                                    slice.offset,
                                    Some(slice.size_bytes),
                                )?;
                                bound_kind = 3;
                            }
                            pass.set_pipeline(pipes.sdf_text)?;
                            pass.set_bind_group(1, bind_group)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    }
                    DrawOp::Mesh {
                        blend,
                        bind_group,
                        index_start,
                        index_end,
                        ..
                    } => {
                        if let Some((vtx_buf, idx_buf, m_pipes)) = pipes.mesh_handles {
                            if bound_kind != 4 {
                                pass.set_vertex_buffer(0, vtx_buf)?;
                                pass.set_index_buffer(idx_buf, IndexFormat::Uint32)?;
                                bound_kind = 4;
                            }
                            let pipe = m_pipes[sprite_blend_index(blend)];
                            pass.set_pipeline(pipe)?;
                            pass.set_bind_group(1, bind_group)?;
                            pass.draw_indexed(index_start..index_end, 0, 0..1);
                        }
                    }
                }
            }
            if current_scissor != full_scissor {
                pass.set_scissor_rect(
                    full_scissor[0],
                    full_scissor[1],
                    full_scissor[2],
                    full_scissor[3],
                );
            }
            Ok(())
        };

        if let Some(ref sh_plan) = shadow_pass_plan {
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "shadow_mask_2d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        sh_plan.mask_tex,
                        ClearColor::TRANSPARENT,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_bind_group(0, sh_plan.pass_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        sh_plan.slice.buffer,
                        sh_plan.slice.offset,
                        Some(sh_plan.slice.size_bytes),
                    )?;
                    pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                    if sh_plan.contact_end > 0 {
                        pass.set_pipeline(sh_plan.contact_pipe)?;
                        pass.draw_indexed(0..6, 0, 0..sh_plan.contact_end);
                    }
                    if !sh_plan.rgba_batches.is_empty() {
                        pass.set_pipeline(sh_plan.rgba_pipe)?;
                        for &(bg, start, end) in &sh_plan.rgba_batches {
                            pass.set_bind_group(1, bg)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    }
                    if let Some(ipipe) = sh_plan.indexed_pipe
                        && !sh_plan.indexed_batches.is_empty()
                    {
                        pass.set_pipeline(ipipe)?;
                        for &(bg, start, end) in &sh_plan.indexed_batches {
                            pass.set_bind_group(1, bg)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    }
                    Ok(())
                },
            )?;
        }

        let [cr, cg, cb, ca] = self.config.clear_rgba8;
        let sprites_depth_attachment =
            stencil_tex_opt.map(|stex| DepthAttachment::clear_depth_stencil(stex, 1.0, 0));
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "sprites_2d".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    self.scene_color,
                    ClearColor::from_rgba8(cr, cg, cb, ca),
                )],
                depth_attachment: sprites_depth_attachment,
            },
            |pass| {
                if let Some(m_slice) = mask_slice
                    && !mask_batches.is_empty()
                {
                    pass.set_bind_group(0, camera_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        m_slice.buffer,
                        m_slice.offset,
                        Some(m_slice.size_bytes),
                    )?;
                    pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                    pass.set_stencil_reference(0xFF);
                    let mut cur_mask_scissor = full_scissor;
                    let mut cur_mask_ch: Option<u8> = None;
                    for &(ch, bg, s, start, end) in &mask_batches {
                        if s != cur_mask_scissor {
                            pass.set_scissor_rect(s[0], s[1], s[2], s[3]);
                            cur_mask_scissor = s;
                        }
                        if cur_mask_ch != Some(ch) {
                            let pipe = mask_write_pipes[usize::from(ch)].ok_or_else(|| {
                                GpuError::InvalidDescriptor {
                                    field: "SpriteMask.channel",
                                    detail: format!("missing mask writer pipeline for ch {ch}"),
                                }
                            })?;
                            pass.set_pipeline(pipe)?;
                            cur_mask_ch = Some(ch);
                        }
                        pass.set_bind_group(1, bg)?;
                        pass.draw_indexed(0..6, 0, start..end);
                    }
                    if cur_mask_scissor != full_scissor {
                        pass.set_scissor_rect(
                            full_scissor[0],
                            full_scissor[1],
                            full_scissor[2],
                            full_scissor[3],
                        );
                    }
                }
                if let Some(im_slice) = indexed_mask_slice
                    && !indexed_mask_batches.is_empty()
                {
                    pass.set_bind_group(0, camera_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        im_slice.buffer,
                        im_slice.offset,
                        Some(im_slice.size_bytes),
                    )?;
                    pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                    pass.set_stencil_reference(0xFF);
                    let mut cur_mask_scissor = full_scissor;
                    let mut cur_mask_ch: Option<u8> = None;
                    for &(ch, bg, s, start, end) in &indexed_mask_batches {
                        if s != cur_mask_scissor {
                            pass.set_scissor_rect(s[0], s[1], s[2], s[3]);
                            cur_mask_scissor = s;
                        }
                        if cur_mask_ch != Some(ch) {
                            let pipe =
                                indexed_mask_write_pipes[usize::from(ch)].ok_or_else(|| {
                                    GpuError::InvalidDescriptor {
                                        field: "IndexedSpriteMask2d.channel",
                                        detail: format!(
                                            "missing indexed mask writer pipeline for ch {ch}"
                                        ),
                                    }
                                })?;
                            pass.set_pipeline(pipe)?;
                            cur_mask_ch = Some(ch);
                        }
                        pass.set_bind_group(1, bg)?;
                        pass.draw_indexed(0..6, 0, start..end);
                    }
                    if cur_mask_scissor != full_scissor {
                        pass.set_scissor_rect(
                            full_scissor[0],
                            full_scissor[1],
                            full_scissor[2],
                            full_scissor[3],
                        );
                    }
                }
                let world_pipes = stencil_pass_pipes.as_ref().unwrap_or(&plain_pass_pipes);
                if let Some(ref sh_plan) = shadow_pass_plan {
                    emit_ops(pass, &world_receiver_ops, world_pipes)?;
                    pass.set_pipeline(sh_plan.resolve_pipe)?;
                    pass.set_bind_group(0, sh_plan.resolve_bg)?;
                    pass.draw(0..3, 0..1);
                }
                emit_ops(pass, &world_ops, world_pipes)
            },
        )?;

        // Render tangent-space 2D sprite normal maps into `scene_normal` ONLY when present!
        if let Some(n_slice) = normal_slice {
            let normal_pipe = self.normal_pipe;
            let normals_depth_attachment = if normals_use_stencil {
                stencil_tex_opt.map(|stex| DepthAttachment {
                    texture: stex,
                    load: LoadOp::Load,
                    store: StoreOp::Discard,
                    stencil: None,
                })
            } else {
                None
            };
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "normals_2d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        self.scene_normal,
                        ClearColor::from_rgba8(128, 128, 255, 255),
                    )],
                    depth_attachment: normals_depth_attachment,
                },
                |pass| {
                    pass.set_bind_group(0, camera_bg)?;
                    pass.set_vertex_buffer_slice(
                        0,
                        n_slice.buffer,
                        n_slice.offset,
                        Some(n_slice.size_bytes),
                    )?;
                    pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                    if let Some((n_passthrough, n_testers)) = stencil_normal_pipes {
                        let mut cur_norm_scissor = full_scissor;
                        for &(bg, s, mask, start, end) in &normal_batches {
                            if s != cur_norm_scissor {
                                pass.set_scissor_rect(s[0], s[1], s[2], s[3]);
                                cur_norm_scissor = s;
                            }
                            if mask.is_masked() {
                                let ch = usize::from(mask.clamped_channel());
                                let pipe =
                                    n_testers[ch].ok_or_else(|| GpuError::InvalidDescriptor {
                                        field: "Sprite2d.normal_texture",
                                        detail: format!("missing normal mask tester for ch {ch}"),
                                    })?;
                                pass.set_pipeline(pipe)?;
                                let sref = match mask.mode {
                                    MaskInteraction::VisibleInsideMask => 1u32 << ch,
                                    MaskInteraction::VisibleOutsideMask | MaskInteraction::None => {
                                        0
                                    }
                                };
                                pass.set_stencil_reference(sref);
                            } else {
                                pass.set_pipeline(n_passthrough)?;
                            }
                            pass.set_bind_group(1, bg)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    } else {
                        pass.set_pipeline(normal_pipe)?;
                        let mut cur_norm_scissor = full_scissor;
                        for &(bg, s, _, start, end) in &normal_batches {
                            if s != cur_norm_scissor {
                                pass.set_scissor_rect(s[0], s[1], s[2], s[3]);
                                cur_norm_scissor = s;
                            }
                            pass.set_bind_group(1, bg)?;
                            pass.draw_indexed(0..6, 0, start..end);
                        }
                    }
                    Ok(())
                },
            )?;
        }

        let mut output_tex = if lighting_active {
            if let Some(lighting) = self.lighting.as_ref() {
                let (lit_pipe, lit_bg) = match lighting {
                    LightingResources::ComputeStorage {
                        lit_pipe, lit_bg, ..
                    }
                    | LightingResources::UniformFallback {
                        lit_pipe, lit_bg, ..
                    } => (*lit_pipe, *lit_bg),
                };
                enc.render_pass(
                    gpu,
                    None,
                    &RenderPassDesc {
                        label: "lighting_2d_composite".to_owned(),
                        color_attachments: vec![ColorAttachment::clear_texture(
                            self.lit_color,
                            ClearColor::BLACK,
                        )],
                        depth_attachment: None,
                    },
                    |pass| {
                        pass.set_pipeline(lit_pipe)?;
                        pass.set_bind_group(0, lit_bg)?;
                        pass.draw(0..3, 0..1);
                        Ok(())
                    },
                )?;
                self.lit_color
            } else {
                self.scene_color
            }
        } else {
            self.scene_color
        };

        // Run optional screen-space planar reflective 2D water pass right after lighting (before bloom & UI).
        if water_region_count > 0
            && let Some(water) = self.water.as_ref()
        {
            enc.copy_texture_to_texture_mip(
                gpu,
                output_tex,
                0,
                water.snapshot_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            let w_pipe = water.pipe;
            let w_bg = water.bg;
            let w_buf = water.inst_buf;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "water_2d".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(output_tex),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(w_pipe)?;
                    pass.set_bind_group(0, camera_bg)?;
                    pass.set_bind_group(1, w_bg)?;
                    pass.set_vertex_buffer(0, w_buf)?;
                    pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                    pass.draw_indexed(0..6, 0, 0..water_region_count);
                    Ok(())
                },
            )?;
        }

        // Run optional screen-space 2D shockwave / heat-haze / vortex refraction pass (before bloom & UI).
        if distortion_count > 0
            && let Some(dist) = self.distortion.as_ref()
        {
            enc.copy_texture_to_texture_mip(
                gpu,
                output_tex,
                0,
                dist.snapshot_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            let d_pipe = dist.pipe;
            let d_bg = dist.bg;
            let d_buf = dist.inst_buf;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "distortion_2d".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(output_tex),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(d_pipe)?;
                    pass.set_bind_group(0, camera_bg)?;
                    pass.set_bind_group(1, d_bg)?;
                    pass.set_vertex_buffer(0, d_buf)?;
                    pass.set_index_buffer(quad_ib, IndexFormat::Uint16)?;
                    pass.draw_indexed(0..6, 0, 0..distortion_count);
                    Ok(())
                },
            )?;
        }

        // Optional 2D wall-occluded visibility mask + persistent Fog-of-War shroud pass (before PostFX & UI).
        if fog_of_war_active && let Some(fow) = self.fog_of_war.as_ref() {
            let mask_pipe = fow.mask_pipe;
            let vtx_buf = fow.vtx_buf;
            let idx_buf = fow.idx_buf;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "visibility_mask_2d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        fow.vis_mask_tex,
                        ClearColor::TRANSPARENT,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    if fow_vis_index_count > 0 {
                        pass.set_pipeline(mask_pipe)?;
                        pass.set_bind_group(0, camera_bg)?;
                        pass.set_vertex_buffer(0, vtx_buf)?;
                        pass.set_index_buffer(idx_buf, IndexFormat::Uint32)?;
                        pass.draw_indexed(0..fow_vis_index_count, 0, 0..1);
                    }
                    Ok(())
                },
            )?;

            enc.copy_texture_to_texture_mip(
                gpu,
                output_tex,
                0,
                fow.snapshot_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            let comp_pipe = fow.comp_pipe;
            let comp_bg = fow.comp_bg;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "fog_of_war_composite_2d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        output_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(comp_pipe)?;
                    pass.set_bind_group(0, camera_bg)?;
                    pass.set_bind_group(1, comp_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        // Optional single-pass GPU 2D weather, mist & diagonal volumetric light shafts (before PostFX & UI).
        if weather_active && let Some(w_res) = self.weather.as_ref() {
            let w_pipe = w_res.pipe;
            let w_bg = w_res.bg;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "weather_2d".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(output_tex),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(w_pipe)?;
                    pass.set_bind_group(0, camera_bg)?;
                    pass.set_bind_group(1, w_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        // Run optional 2D Post-FX bloom + color grading + vignette + screen flash/fade!
        if postfx_active && let Some(pfx) = post_fx {
            let from_lit = output_tex == self.lit_color;
            if pfx.uses_bloom() {
                let ext_u = GpuBloom2dUniform {
                    params: [pfx.sanitized().bloom_threshold, 0.22, 0.0, 0.0],
                };
                gpu.write_buffer(self.postfx.extract_ubo, 0, bytemuck::bytes_of(&ext_u))?;
                let ext_bg = if from_lit {
                    self.postfx.extract_bg_lit
                } else {
                    self.postfx.extract_bg_scene
                };
                let ext_pipe = self.postfx.extract_pipe;
                let blur_pipe = self.postfx.blur_pipe;
                let blur_h_bg = self.postfx.blur_h_bg;
                let blur_v_bg = self.postfx.blur_v_bg;
                enc.render_pass(
                    gpu,
                    None,
                    &RenderPassDesc {
                        label: "postfx_2d_bloom_extract".to_owned(),
                        color_attachments: vec![ColorAttachment::clear_texture(
                            self.postfx.bloom_ping,
                            ClearColor::BLACK,
                        )],
                        depth_attachment: None,
                    },
                    |pass| {
                        pass.set_pipeline(ext_pipe)?;
                        pass.set_bind_group(0, ext_bg)?;
                        pass.draw(0..3, 0..1);
                        Ok(())
                    },
                )?;
                enc.render_pass(
                    gpu,
                    None,
                    &RenderPassDesc {
                        label: "postfx_2d_bloom_blur_h".to_owned(),
                        color_attachments: vec![ColorAttachment::clear_texture(
                            self.postfx.bloom_pong,
                            ClearColor::BLACK,
                        )],
                        depth_attachment: None,
                    },
                    |pass| {
                        pass.set_pipeline(blur_pipe)?;
                        pass.set_bind_group(0, blur_h_bg)?;
                        pass.draw(0..3, 0..1);
                        Ok(())
                    },
                )?;
                enc.render_pass(
                    gpu,
                    None,
                    &RenderPassDesc {
                        label: "postfx_2d_bloom_blur_v".to_owned(),
                        color_attachments: vec![ColorAttachment::clear_texture(
                            self.postfx.bloom_ping,
                            ClearColor::BLACK,
                        )],
                        depth_attachment: None,
                    },
                    |pass| {
                        pass.set_pipeline(blur_pipe)?;
                        pass.set_bind_group(0, blur_v_bg)?;
                        pass.draw(0..3, 0..1);
                        Ok(())
                    },
                )?;
            }
            let comp_u = pfx.to_uniform();
            gpu.write_buffer(self.postfx.comp_ubo, 0, bytemuck::bytes_of(&comp_u))?;
            let comp_bg = if from_lit {
                self.postfx.comp_bg_lit
            } else {
                self.postfx.comp_bg_scene
            };
            let comp_pipe = self.postfx.comp_pipe;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "postfx_2d_composite".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        self.postfx.postfx_color,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(comp_pipe)?;
                    pass.set_bind_group(0, comp_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
            output_tex = self.postfx.postfx_color;
        }

        // Optional arbitrary-N (`2..=45`) dual-LUT color-grading pass (before `Layer2d::UI`).
        if let Some((snap_tex, g_pipe, g_bg)) = look_grade_plan {
            enc.copy_texture_to_texture_mip(
                gpu,
                output_tex,
                0,
                snap_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "look_grade_2d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        output_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(g_pipe)?;
                    pass.set_bind_group(0, g_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        // Optional world-locked 2D drifting fog + rectangular edge vignette pass (`ADR-0006` §7;
        // runs after `look_grade_2d` and before `screen_transition_2d` & `Layer2d::UI`).
        if let Some((snap_tex, f_pipe, f_bg)) = look_fog_plan {
            enc.copy_texture_to_texture_mip(
                gpu,
                output_tex,
                0,
                snap_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "fog_vignette_2d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        output_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(f_pipe)?;
                    pass.set_bind_group(0, f_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        // Optional WCAG-limited 2D screen transition pass (`Fade`, `Wipe`, `Mosaic`, `Flash`;
        // runs before `Layer2d::UI` so HUD stays legible during cuts).
        if let Some((snap_tex, t_pipe, t_bg)) = look_trans_plan {
            enc.copy_texture_to_texture_mip(
                gpu,
                output_tex,
                0,
                snap_tex,
                0,
                self.config.width,
                self.config.height,
            )?;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "screen_transition_2d".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        output_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |pass| {
                    pass.set_pipeline(t_pipe)?;
                    pass.set_bind_group(0, t_bg)?;
                    pass.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        // Composite unlit Layer2d::UI overlay (sprites + SDF vector UI shapes) on top of the lit frame.
        if !ui_ops.is_empty() {
            let ui_depth_attachment = if ui_uses_stencil {
                stencil_tex_opt.map(|stex| DepthAttachment {
                    texture: stex,
                    load: LoadOp::Load,
                    store: StoreOp::Discard,
                    stencil: None,
                })
            } else {
                None
            };
            let ui_pipes = if ui_uses_stencil {
                stencil_pass_pipes.as_ref().unwrap_or(&plain_pass_pipes)
            } else {
                &plain_pass_pipes
            };
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "ui_overlay_2d".to_owned(),
                    color_attachments: vec![ColorAttachment {
                        target: ColorTarget::Texture(output_tex),
                        resolve_target: None,
                        load: LoadOp::Load,
                        store: StoreOp::Store,
                    }],
                    depth_attachment: ui_depth_attachment,
                },
                |pass| emit_ops(pass, &ui_ops, ui_pipes),
            )?;
        }

        gpu.try_submit(enc)?;

        Ok((
            output_tex,
            FrameStats2d {
                sprite_count: u32::try_from(instances.len()).unwrap_or(u32::MAX),
                sprite_draw_calls,
                indexed_sprite_count: u32::try_from(indexed_instances.len()).unwrap_or(u32::MAX),
                indexed_sprite_draw_calls,
                shape_count: u32::try_from(shape_instances.len()).unwrap_or(u32::MAX),
                shape_draw_calls,
                sdf_glyph_count: u32::try_from(glyph_instances.len()).unwrap_or(u32::MAX),
                sdf_glyph_draw_calls,
                water_region_count,
                distortion_count,
                mesh_count,
                mesh_triangle_count,
                scissor_changes,
                mask_count,
                mask_draw_calls,
                active_mask_channels: active_channel_bits,
                table_mode: self.table.mode(),
                lighting_active,
                used_compute_lighting,
                postfx_active,
                fog_of_war_active,
                weather_active,
                shadow_active,
                shadow_quad_count,
                shadow_draw_calls,
                grade_active,
                fog_active,
                vignette_active,
                transition_active,
                oblique_mesh_count: 0,
                oblique_triangle_count: 0,
            },
        ))
    }

    /// Blits `output_tex` nearest-neighbor onto an acquired [`SurfaceFrame`] (e.g. browser canvas),
    /// caching one [`RenderPipelineHandle`] per `surface_format` across frames and `recreate_device_blocking()`.
    pub fn present_to_surface(
        &mut self,
        gpu: &mut GpuDevice,
        surface_format: TextureFormat,
        frame: &SurfaceFrame,
        output_tex: TextureHandle,
    ) -> Result<(), GpuError> {
        let pipe = if let Some(&(_, existing)) = self
            .present_pipes
            .iter()
            .find(|&&(f, _)| f == surface_format)
        {
            existing
        } else {
            let created = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: format!("renderer2d_present_pipe_{surface_format:?}"),
                shader: self.present_shader,
                vertex_entry: "vs_fullscreen".to_owned(),
                fragment_entry: Some("fs_present".to_owned()),
                bind_group_layouts: vec![self.present_bgl],
                vertex_buffers: vec![],
                color_targets: vec![ColorTargetState {
                    format: surface_format,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            self.present_pipes.push((surface_format, created));
            created
        };
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "renderer2d_present_bg".to_owned(),
            layout: self.present_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(output_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Sampler(self.nearest_sampler),
                },
            ],
        })?;
        let mut enc = gpu.create_encoder("renderer2d_present");
        let pass_res = enc.render_pass(
            gpu,
            Some(frame),
            &RenderPassDesc {
                label: "renderer2d_present_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_surface(ClearColor::BLACK)],
                depth_attachment: None,
            },
            |pass| {
                pass.set_pipeline(pipe)?;
                pass.set_bind_group(0, bg)?;
                pass.draw(0..3, 0..1);
                Ok(())
            },
        );
        if let Err(err) = pass_res {
            let _ = gpu.destroy_bind_group(bg);
            return Err(err);
        }
        let submit_res = gpu.try_submit(enc);
        let _ = gpu.destroy_bind_group(bg);
        submit_res
    }

    /// Destroys all GPU handles owned by this 2D renderer cleanly (zero leaked handles).
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some(lighting) = self.lighting.take() {
            lighting.destroy(gpu)?;
        }
        for retired in self.retired_lighting.drain(..) {
            retired.destroy(gpu)?;
        }
        if let Some(water) = self.water.take() {
            water.destroy(gpu)?;
        }
        if let Some(distortion) = self.distortion.take() {
            distortion.destroy(gpu)?;
        }
        if let Some(mesh2d) = self.mesh2d.take() {
            mesh2d.destroy(gpu)?;
        }
        if let Some(fow) = self.fog_of_war.take() {
            fow.destroy(gpu)?;
        }
        if let Some(weather) = self.weather.take() {
            weather.destroy(gpu)?;
        }
        if let Some(stencil) = self.stencil.take() {
            stencil.destroy(gpu)?;
        }
        if let Some(shadow) = self.shadow.take() {
            shadow.destroy(gpu)?;
        }
        if let Some(look) = self.look.take() {
            look.destroy(gpu)?;
        }
        if let Some(oblique) = self.oblique.take() {
            oblique.destroy(gpu)?;
        }
        if let Some(wb) = self.world_bloom.take() {
            wb.destroy(gpu)?;
        }
        if let Some(pe) = self.post_effects.take() {
            pe.destroy(gpu)?;
        }
        if let Some(pl) = self.post_lights.take() {
            pl.destroy(gpu)?;
        }
        if let Some(pr) = self.post_resolve.take() {
            pr.destroy(gpu)?;
        }
        for slot in self.grade_luts.drain(..) {
            if let Some((tex, _)) = slot.live {
                gpu.destroy_texture(tex)?;
            }
        }
        if let Some(igpu) = self.indexed_gpu.take() {
            igpu.destroy(gpu)?;
        }
        for slot in self.index_textures.drain(..) {
            if let Some((tex, _)) = slot.live {
                gpu.destroy_texture(tex)?;
            }
        }
        for slot in self.palette_strips.drain(..) {
            if let Some((tex, _)) = slot.live {
                gpu.destroy_texture(tex)?;
            }
        }
        if let Some(upscaler) = self.composite_upscaler.take() {
            upscaler.destroy(gpu)?;
        }
        for (_, pipe) in self.present_pipes.drain(..) {
            gpu.destroy_render_pipeline(pipe)?;
        }
        self.postfx.destroy(gpu)?;
        gpu.destroy_shader(self.present_shader)?;
        gpu.destroy_bind_group_layout(self.present_bgl)?;

        for (tex, bg) in self.sdf_font_atlases.drain(..) {
            gpu.destroy_bind_group(bg)?;
            gpu.destroy_texture(tex)?;
        }
        gpu.destroy_render_pipeline(self.sdf_text_pipe)?;
        gpu.destroy_shader(self.sdf_text_shader)?;
        gpu.destroy_bind_group_layout(self.sdf_text_bgl)?;
        self.sdf_text_ring.destroy(gpu)?;

        gpu.destroy_render_pipeline(self.sdf_pipe_additive)?;
        gpu.destroy_render_pipeline(self.sdf_pipe_alpha)?;
        gpu.destroy_shader(self.sdf_shader)?;
        self.sdf_ring.destroy(gpu)?;

        gpu.destroy_render_pipeline(self.normal_pipe)?;
        gpu.destroy_shader(self.normal_shader)?;
        gpu.destroy_render_pipeline(self.pipe_premultiplied)?;
        gpu.destroy_render_pipeline(self.pipe_additive)?;
        gpu.destroy_render_pipeline(self.pipe_alpha)?;
        gpu.destroy_render_pipeline(self.pipe_opaque)?;
        gpu.destroy_shader(self.sprite_shader)?;

        self.instance_ring.destroy(gpu)?;
        gpu.destroy_bind_group(self.camera_bg)?;
        gpu.destroy_bind_group_layout(self.camera_bgl)?;
        gpu.destroy_buffer(self.camera_ubo)?;
        gpu.destroy_buffer(self.quad_ib)?;

        self.table.destroy(gpu)?;
        self.slot_texture_dims.clear();
        for (_, tex) in std::mem::take(&mut self.slot_textures) {
            gpu.destroy_texture(tex)?;
        }
        gpu.destroy_sampler(self.nearest_sampler)?;
        gpu.destroy_texture(self.lit_color)?;
        gpu.destroy_texture(self.scene_normal)?;
        gpu.destroy_texture(self.scene_color)?;
        Ok(())
    }
}

/// Pure-Rust software reference rasterizer for 8-channel hardware stencil [`SpriteMask2d`] and
/// [`Sprite2d`] rendering (used for cross-backend GPU vs CPU parity proofs).
///
/// Allocates zero stencil memory when no enabled masks are submitted (`active_channel_bits == 0`),
/// and otherwise models the exact 8-bit `Depth24PlusStencil8` bitplane (`1 << channel`),
/// strict `texel.a > clamped_alpha_cutoff()` discard, `draw_sprite` emission, scissor clipping,
/// and `(SortKey2d, stable_id)` painter ordering of [`Renderer2d::render_with_masks`].
#[allow(clippy::too_many_arguments)]
pub fn rasterize_masked_sprites_2d<'a>(
    camera: &Camera2d,
    clear_rgba8: [u8; 4],
    masks: &[SpriteMask2d],
    sprites: &[Sprite2d],
    texture_lookup: impl Fn(TextureSlotHandle) -> Option<(u32, u32, &'a [u8])>,
    canvas_rgba8: &mut [u8],
    width: u32,
    height: u32,
) {
    if width == 0 || height == 0 {
        return;
    }
    let Some(pixel_count_u64) = u64::from(width).checked_mul(u64::from(height)) else {
        return;
    };
    let Some(byte_count_u64) = pixel_count_u64.checked_mul(4) else {
        return;
    };
    let Ok(pixel_count) = usize::try_from(pixel_count_u64) else {
        return;
    };
    let Ok(byte_count) = usize::try_from(byte_count_u64) else {
        return;
    };
    if canvas_rgba8.len() < byte_count {
        return;
    }
    for px in canvas_rgba8[..byte_count].as_chunks_mut::<4>().0 {
        *px = clear_rgba8;
    }

    let clamp_scissor = |clip: Option<[u32; 4]>| -> Option<[u32; 4]> {
        let Some([x, y, w, h]) = clip else {
            return Some([0, 0, width, height]);
        };
        if x >= width || y >= height || w == 0 || h == 0 {
            return None;
        }
        let cw = w.min(width.saturating_sub(x));
        let ch = h.min(height.saturating_sub(y));
        if cw == 0 || ch == 0 {
            None
        } else {
            Some([x, y, cw, ch])
        }
    };

    let cam_u = camera.to_uniform();
    let [ox, oy, inv_w, inv_h] = cam_u.origin_inv_size;
    if !inv_w.is_finite() || !inv_h.is_finite() || inv_w == 0.0 || inv_h == 0.0 {
        return;
    }
    let (ox64, oy64) = (f64::from(ox), f64::from(oy));
    let (inv_w64, inv_h64) = (f64::from(inv_w), f64::from(inv_h));
    let (wf64, hf64) = (f64::from(width), f64::from(height));

    let sample_sprite_texel = |sp: &Sprite2d, rel_px_x: f64, rel_px_y: f64| -> Option<[u8; 4]> {
        if !sp.has_valid_draw_transform() {
            return None;
        }
        let (tex_w, tex_h, tex_bytes) = texture_lookup(sp.texture)?;
        if tex_w == 0 || tex_h == 0 {
            return None;
        }
        let need = usize::try_from(
            u64::from(tex_w)
                .checked_mul(u64::from(tex_h))?
                .checked_mul(4)?,
        )
        .ok()?;
        if tex_bytes.len() < need {
            return None;
        }
        let [pu, pv] = sp.effective_pivot_uv();
        let (w64, h64) = (f64::from(sp.size_px[0]), f64::from(sp.size_px[1]));
        let (pu64, pv64) = (f64::from(pu), f64::from(pv));
        let anchor_rel_x = (f64::from(sp.pos_px[0]) - ox64) + w64 * pu64;
        let anchor_rel_y = (f64::from(sp.pos_px[1]) - oy64) + h64 * pv64;
        let dx = rel_px_x - anchor_rel_x;
        let dy = rel_px_y - anchor_rel_y;
        let (s, c) = f64::from(sp.rotation_rad).sin_cos();
        let rx = dx * c + dy * s;
        let local_y = -dx * s + dy * c;
        let local_x = if sp.sway_shear_x == 0.0 {
            rx
        } else {
            rx - f64::from(sp.sway_shear_x) * local_y
        };
        #[allow(clippy::cast_possible_truncation)]
        let corner_x = (local_x / w64 + pu64) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let corner_y = (local_y / h64 + pv64) as f32;
        if !(0.0..1.0).contains(&corner_x) || !(0.0..1.0).contains(&corner_y) {
            return None;
        }
        let [u0, v0, u1, v1] = sp.uv_rect;
        let (fu0, fu1) = if sp.flip_x { (u1, u0) } else { (u0, u1) };
        let (fv0, fv1) = if sp.flip_y { (v1, v0) } else { (v0, v1) };
        let u = (fu0 + (fu1 - fu0) * corner_x).clamp(0.0, 1.0);
        let v = (fv0 + (fv1 - fv0) * corner_y).clamp(0.0, 1.0);
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let tx = ((u * (tex_w as f32)).floor().max(0.0) as u32).min(tex_w - 1);
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss
        )]
        let ty = ((v * (tex_h as f32)).floor().max(0.0) as u32).min(tex_h - 1);
        let ti = usize::try_from((u64::from(ty) * u64::from(tex_w) + u64::from(tx)) * 4).ok()?;
        Some([
            tex_bytes[ti],
            tex_bytes[ti + 1],
            tex_bytes[ti + 2],
            tex_bytes[ti + 3],
        ])
    };

    let mut active_channel_bits: u8 = 0;
    for m in masks {
        if m.mask.enabled
            && m.sprite.has_valid_draw_transform()
            && clamp_scissor(m.sprite.clip_rect_px).is_some()
        {
            active_channel_bits |= 1u8 << m.mask.clamped_channel();
        }
    }

    let stencil_opt: Option<Vec<u8>> = if active_channel_bits == 0 {
        None
    } else {
        let mut st = vec![0u8; pixel_count];
        for m in masks {
            if !m.mask.enabled {
                continue;
            }
            let Some([sx, sy, sw, sh]) = clamp_scissor(m.sprite.clip_rect_px) else {
                continue;
            };
            let bit = 1u8 << m.mask.clamped_channel();
            let cutoff = m.mask.clamped_alpha_cutoff();
            for py in sy..sy.saturating_add(sh) {
                let rel_y = ((f64::from(py) + 0.5) / hf64) / inv_h64;
                for px in sx..sx.saturating_add(sw) {
                    let rel_x = ((f64::from(px) + 0.5) / wf64) / inv_w64;
                    if let Some(texel) = sample_sprite_texel(&m.sprite, rel_x, rel_y)
                        && (f32::from(texel[3]) / 255.0) > cutoff
                        && let Ok(idx) =
                            usize::try_from(u64::from(py) * u64::from(width) + u64::from(px))
                    {
                        st[idx] |= bit;
                    }
                }
            }
        }
        Some(st)
    };

    let shared_group_anchors = collect_shared_group_anchors_2d(
        sprites.iter().enumerate().chain(
            masks
                .iter()
                .enumerate()
                .filter(|(_, m)| m.mask.draw_sprite)
                .map(|(m_idx, m)| (sprites.len().saturating_add(m_idx), &m.sprite)),
        ),
    );
    let mut sorted: Vec<(SortKey2d, u64, &Sprite2d)> =
        Vec::with_capacity(sprites.len().saturating_add(masks.len()));
    for (seq, s) in sprites.iter().enumerate() {
        sorted.push((
            resolve_sprite_sort_key_2d(s, seq, &shared_group_anchors),
            s.stable_id,
            s,
        ));
    }
    for (m_idx, m) in masks.iter().enumerate() {
        if !m.mask.draw_sprite {
            continue;
        }
        let s = &m.sprite;
        let seq = sprites.len().saturating_add(m_idx);
        sorted.push((
            resolve_sprite_sort_key_2d(s, seq, &shared_group_anchors),
            s.stable_id,
            s,
        ));
    }
    sorted.sort_unstable_by_key(|&(k, id, _)| (k, id));

    let quant_u8 = |v: f32| -> u8 {
        if !v.is_finite() {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        }
    };

    for (_, _, sp) in sorted {
        let Some([sx, sy, sw, sh]) = clamp_scissor(sp.clip_rect_px) else {
            continue;
        };
        let ch = sp.mask_interaction.clamped_channel();
        let ch_bit = 1u8 << ch;
        if sp.mask_interaction.mode == MaskInteraction::VisibleInsideMask
            && (active_channel_bits & ch_bit) == 0
        {
            continue;
        }
        for py in sy..sy.saturating_add(sh) {
            let rel_y = ((f64::from(py) + 0.5) / hf64) / inv_h64;
            for px in sx..sx.saturating_add(sw) {
                let Ok(pidx) = usize::try_from(u64::from(py) * u64::from(width) + u64::from(px))
                else {
                    continue;
                };
                let st_bits = stencil_opt.as_ref().map_or(0u8, |st| st[pidx]);
                match sp.mask_interaction.mode {
                    MaskInteraction::None => {}
                    MaskInteraction::VisibleInsideMask => {
                        if (st_bits & ch_bit) == 0 {
                            continue;
                        }
                    }
                    MaskInteraction::VisibleOutsideMask => {
                        if (st_bits & ch_bit) != 0 {
                            continue;
                        }
                    }
                }
                let rel_x = ((f64::from(px) + 0.5) / wf64) / inv_w64;
                let Some(texel) = sample_sprite_texel(sp, rel_x, rel_y) else {
                    continue;
                };
                let sr = (f32::from(texel[0]) / 255.0) * sp.tint[0];
                let sg = (f32::from(texel[1]) / 255.0) * sp.tint[1];
                let sb = (f32::from(texel[2]) / 255.0) * sp.tint[2];
                let sa = ((f32::from(texel[3]) / 255.0) * sp.tint[3]).clamp(0.0, 1.0);
                let di = pidx * 4;
                let dr = f32::from(canvas_rgba8[di]) / 255.0;
                let dg = f32::from(canvas_rgba8[di + 1]) / 255.0;
                let db = f32::from(canvas_rgba8[di + 2]) / 255.0;
                let da = f32::from(canvas_rgba8[di + 3]) / 255.0;
                let (or, og, ob, oa) = match sp.blend {
                    BlendMode::Opaque => (sr, sg, sb, sa),
                    BlendMode::Additive => (sr * sa + dr, sg * sa + dg, sb * sa + db, sa + da),
                    BlendMode::PremultipliedAlpha => {
                        let inv = 1.0 - sa;
                        (sr + dr * inv, sg + dg * inv, sb + db * inv, sa + da * inv)
                    }
                    _ => {
                        let inv = 1.0 - sa;
                        (
                            sr * sa + dr * inv,
                            sg * sa + dg * inv,
                            sb * sa + db * inv,
                            sa + da * inv,
                        )
                    }
                };
                canvas_rgba8[di] = quant_u8(or);
                canvas_rgba8[di + 1] = quant_u8(og);
                canvas_rgba8[di + 2] = quant_u8(ob);
                canvas_rgba8[di + 3] = quant_u8(oa);
            }
        }
    }
}

/// Pure-Rust software reference rasterizer for GPU-indexed [`IndexedSprite2d`] and
/// [`IndexedSpriteMask2d`] rendering (mirrors [`INDEXED_SPRITE_2D_WGSL`] + [`PaletteStrip2d::lookup`]
/// + 8-channel hardware stencil masks + arbitrary pivots + `YSort2d` / `SortingGroup2d`).
#[allow(clippy::too_many_arguments)]
pub fn rasterize_indexed_sprites_2d<'a>(
    camera: &Camera2d,
    clear_rgba8: [u8; 4],
    indexed_masks: &[IndexedSpriteMask2d],
    indexed_sprites: &[IndexedSprite2d],
    index_lookup: impl Fn(IndexTextureHandle2d) -> Option<&'a IndexedImage2d>,
    palette_lookup: impl Fn(PaletteTextureHandle2d) -> Option<&'a PaletteStrip2d>,
    canvas_rgba8: &mut [u8],
    width: u32,
    height: u32,
) {
    if width == 0 || height == 0 {
        return;
    }
    let Some(pixel_count_u64) = u64::from(width).checked_mul(u64::from(height)) else {
        return;
    };
    let Some(byte_count_u64) = pixel_count_u64.checked_mul(4) else {
        return;
    };
    let (Ok(pixel_count), Ok(byte_count)) = (
        usize::try_from(pixel_count_u64),
        usize::try_from(byte_count_u64),
    ) else {
        return;
    };
    if canvas_rgba8.len() < byte_count {
        return;
    }
    for px in canvas_rgba8[..byte_count].as_chunks_mut::<4>().0 {
        *px = clear_rgba8;
    }

    let clamp_scissor = |clip: Option<[u32; 4]>| -> Option<[u32; 4]> {
        let Some([x, y, w, h]) = clip else {
            return Some([0, 0, width, height]);
        };
        if x >= width || y >= height || w == 0 || h == 0 {
            return None;
        }
        let cw = w.min(width.saturating_sub(x));
        let ch = h.min(height.saturating_sub(y));
        if cw == 0 || ch == 0 {
            None
        } else {
            Some([x, y, cw, ch])
        }
    };

    let cam_u = camera.to_uniform();
    let [ox, oy, inv_w, inv_h] = cam_u.origin_inv_size;
    if !inv_w.is_finite() || !inv_h.is_finite() || inv_w == 0.0 || inv_h == 0.0 {
        return;
    }
    let (ox64, oy64) = (f64::from(ox), f64::from(oy));
    let (inv_w64, inv_h64) = (f64::from(inv_w), f64::from(inv_h));
    let (wf64, hf64) = (f64::from(width), f64::from(height));

    let sample_indexed_texel =
        |sp: &IndexedSprite2d, rel_px_x: f64, rel_px_y: f64| -> Option<[u8; 4]> {
            if !sp.has_valid_draw_transform() {
                return None;
            }
            let img = index_lookup(sp.index_texture)?;
            let strip = palette_lookup(sp.palette)?;
            if img.width == 0 || img.height == 0 {
                return None;
            }
            let need =
                usize::try_from(u64::from(img.width).checked_mul(u64::from(img.height))?).ok()?;
            if img.indices.len() < need {
                return None;
            }
            let [pu, pv] = sp.effective_pivot_uv();
            let (w64, h64) = (f64::from(sp.size_px[0]), f64::from(sp.size_px[1]));
            let (pu64, pv64) = (f64::from(pu), f64::from(pv));
            let anchor_rel_x = (f64::from(sp.pos_px[0]) - ox64) + w64 * pu64;
            let anchor_rel_y = (f64::from(sp.pos_px[1]) - oy64) + h64 * pv64;
            let dx = rel_px_x - anchor_rel_x;
            let dy = rel_px_y - anchor_rel_y;
            let (s, c) = f64::from(sp.rotation_rad).sin_cos();
            let rx = dx * c + dy * s;
            let local_y = -dx * s + dy * c;
            let local_x = if sp.sway_shear_x == 0.0 {
                rx
            } else {
                rx - f64::from(sp.sway_shear_x) * local_y
            };
            #[allow(clippy::cast_possible_truncation)]
            let corner_x = (local_x / w64 + pu64) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let corner_y = (local_y / h64 + pv64) as f32;
            if !(0.0..1.0).contains(&corner_x) || !(0.0..1.0).contains(&corner_y) {
                return None;
            }
            let [u0, v0, u1, v1] = sp.uv_rect;
            let (fu0, fu1) = if sp.flip_x { (u1, u0) } else { (u0, u1) };
            let (fv0, fv1) = if sp.flip_y { (v1, v0) } else { (v0, v1) };
            let u = (fu0 + (fu1 - fu0) * corner_x).clamp(0.0, 1.0);
            let v = (fv0 + (fv1 - fv0) * corner_y).clamp(0.0, 1.0);
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let tx = ((u * (img.width as f32)).floor().max(0.0) as u32).min(img.width - 1);
            #[allow(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss
            )]
            let ty = ((v * (img.height as f32)).floor().max(0.0) as u32).min(img.height - 1);
            let ti = usize::try_from(u64::from(ty) * u64::from(img.width) + u64::from(tx)).ok()?;
            let slot = img.indices[ti];
            strip.lookup(u32::from(sp.palette_row), slot)
        };

    let mut active_channel_bits: u8 = 0;
    for im in indexed_masks {
        if im.mask.enabled
            && im.sprite.has_valid_draw_transform()
            && clamp_scissor(im.sprite.clip_rect_px).is_some()
            && index_lookup(im.sprite.index_texture).is_some()
            && palette_lookup(im.sprite.palette).is_some()
        {
            active_channel_bits |= 1u8 << im.mask.clamped_channel();
        }
    }

    let stencil_opt: Option<Vec<u8>> = if active_channel_bits == 0 {
        None
    } else {
        let mut st = vec![0u8; pixel_count];
        for im in indexed_masks {
            if !im.mask.enabled {
                continue;
            }
            let Some([sx, sy, sw, sh]) = clamp_scissor(im.sprite.clip_rect_px) else {
                continue;
            };
            let bit = 1u8 << im.mask.clamped_channel();
            let cutoff = im.mask.clamped_alpha_cutoff();
            for py in sy..sy.saturating_add(sh) {
                let rel_y = ((f64::from(py) + 0.5) / hf64) / inv_h64;
                for px in sx..sx.saturating_add(sw) {
                    let rel_x = ((f64::from(px) + 0.5) / wf64) / inv_w64;
                    if let Some(texel) = sample_indexed_texel(&im.sprite, rel_x, rel_y)
                        && (f32::from(texel[3]) / 255.0) > cutoff
                        && let Ok(idx) =
                            usize::try_from(u64::from(py) * u64::from(width) + u64::from(px))
                    {
                        st[idx] |= bit;
                    }
                }
            }
        }
        Some(st)
    };

    let pair_bucket = |idx_h: IndexTextureHandle2d, pal_h: PaletteTextureHandle2d| -> u16 {
        let mixed = (idx_h.index().wrapping_mul(257) ^ pal_h.index()) & 0x7FFF;
        0x8000 | u16::try_from(mixed).unwrap_or(0)
    };
    let base_imask = indexed_sprites.len();
    let anchors = collect_shared_group_anchors_raw_2d(
        indexed_sprites
            .iter()
            .enumerate()
            .map(|(seq, s)| {
                (
                    seq,
                    s.sorting_group,
                    s.ysort,
                    s.blend,
                    s.sort_y,
                    s.stable_id,
                )
            })
            .chain(
                indexed_masks
                    .iter()
                    .enumerate()
                    .filter(|(_, im)| im.mask.draw_sprite)
                    .map(|(i, im)| {
                        let s = &im.sprite;
                        (
                            base_imask.saturating_add(i),
                            s.sorting_group,
                            s.ysort,
                            s.blend,
                            s.sort_y,
                            s.stable_id,
                        )
                    }),
            ),
    );
    let mut sorted: Vec<(SortKey2d, u64, &IndexedSprite2d)> =
        Vec::with_capacity(indexed_sprites.len().saturating_add(indexed_masks.len()));
    for (seq, s) in indexed_sprites.iter().enumerate() {
        let k = resolve_item_sort_key_2d(
            s.layer,
            s.render_layer,
            s.ysort,
            s.sorting_group,
            s.blend,
            s.sort_y,
            s.stable_id,
            pair_bucket(s.index_texture, s.palette),
            seq,
            &anchors,
        );
        sorted.push((k, s.stable_id, s));
    }
    for (i, im) in indexed_masks.iter().enumerate() {
        if !im.mask.draw_sprite {
            continue;
        }
        let s = &im.sprite;
        let seq = base_imask.saturating_add(i);
        let k = resolve_item_sort_key_2d(
            s.layer,
            s.render_layer,
            s.ysort,
            s.sorting_group,
            s.blend,
            s.sort_y,
            s.stable_id,
            pair_bucket(s.index_texture, s.palette),
            seq,
            &anchors,
        );
        sorted.push((k, s.stable_id, s));
    }
    sorted.sort_unstable_by_key(|&(k, id, _)| (k, id));

    let quant_u8 = |v: f32| -> u8 {
        if !v.is_finite() {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        }
    };

    for (_, _, sp) in sorted {
        let Some([sx, sy, sw, sh]) = clamp_scissor(sp.clip_rect_px) else {
            continue;
        };
        let ch = sp.mask_interaction.clamped_channel();
        let ch_bit = 1u8 << ch;
        if sp.mask_interaction.mode == MaskInteraction::VisibleInsideMask
            && (active_channel_bits & ch_bit) == 0
        {
            continue;
        }
        for py in sy..sy.saturating_add(sh) {
            let rel_y = ((f64::from(py) + 0.5) / hf64) / inv_h64;
            for px in sx..sx.saturating_add(sw) {
                let Ok(pidx) = usize::try_from(u64::from(py) * u64::from(width) + u64::from(px))
                else {
                    continue;
                };
                let st_bits = stencil_opt.as_ref().map_or(0u8, |st| st[pidx]);
                match sp.mask_interaction.mode {
                    MaskInteraction::None => {}
                    MaskInteraction::VisibleInsideMask => {
                        if (st_bits & ch_bit) == 0 {
                            continue;
                        }
                    }
                    MaskInteraction::VisibleOutsideMask => {
                        if (st_bits & ch_bit) != 0 {
                            continue;
                        }
                    }
                }
                let rel_x = ((f64::from(px) + 0.5) / wf64) / inv_w64;
                let Some(texel) = sample_indexed_texel(sp, rel_x, rel_y) else {
                    continue;
                };
                let sa = ((f32::from(texel[3]) / 255.0) * sp.tint[3]).clamp(0.0, 1.0);
                if sa <= 0.0 {
                    continue;
                }
                let sr = (f32::from(texel[0]) / 255.0) * sp.tint[0];
                let sg = (f32::from(texel[1]) / 255.0) * sp.tint[1];
                let sb = (f32::from(texel[2]) / 255.0) * sp.tint[2];
                let di = pidx * 4;
                let dr = f32::from(canvas_rgba8[di]) / 255.0;
                let dg = f32::from(canvas_rgba8[di + 1]) / 255.0;
                let db = f32::from(canvas_rgba8[di + 2]) / 255.0;
                let da = f32::from(canvas_rgba8[di + 3]) / 255.0;
                let (or, og, ob, oa) = match sp.blend {
                    BlendMode::Opaque => (sr, sg, sb, sa),
                    BlendMode::Additive => (sr * sa + dr, sg * sa + dg, sb * sa + db, sa + da),
                    BlendMode::PremultipliedAlpha => {
                        let inv = 1.0 - sa;
                        (sr + dr * inv, sg + dg * inv, sb + db * inv, sa + da * inv)
                    }
                    _ => {
                        let inv = 1.0 - sa;
                        (
                            sr * sa + dr * inv,
                            sg * sa + dg * inv,
                            sb * sa + db * inv,
                            sa + da * inv,
                        )
                    }
                };
                canvas_rgba8[di] = quant_u8(or);
                canvas_rgba8[di + 1] = quant_u8(og);
                canvas_rgba8[di + 2] = quant_u8(ob);
                canvas_rgba8[di + 3] = quant_u8(oa);
            }
        }
    }
}

#[cfg(all(test, feature = "naga-validate"))]
mod shader_tests {
    use std::mem::offset_of;

    use engine_gpu::{EntryPointSpec, ShaderContract, ShaderStage, ShaderTier, validate_contract};

    use super::*;
    use crate::camera::Camera2dUniform;
    use crate::lighting::GpuLight2d;
    use crate::postfx::GpuPostFx2dUniform;

    #[test]
    fn all_2d_shaders_validate_for_their_tiers_and_match_rust_struct_layouts() {
        let bounded = validate_contract(&ShaderContract {
            name: "sprite_bounded".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SPRITE_BOUNDED_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        bounded
            .assert_struct_layout::<Camera2dUniform>(
                "Camera2dUniform",
                &[(
                    "origin_inv_size",
                    offset_of!(Camera2dUniform, origin_inv_size),
                )],
            )
            .unwrap();

        let _array = validate_contract(&ShaderContract {
            name: "sprite_binding_array".to_owned(),
            tier: ShaderTier::NativeModern,
            wgsl: SPRITE_BINDING_ARRAY_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask"),
            ],
            fallback_shader: Some("sprite_bounded".to_owned()),
            ..ShaderContract::default()
        })
        .unwrap();

        let _norm_bounded = validate_contract(&ShaderContract {
            name: "sprite_normal_bounded".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SPRITE_NORMAL_BOUNDED_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();

        let _norm_array = validate_contract(&ShaderContract {
            name: "sprite_normal_binding_array".to_owned(),
            tier: ShaderTier::NativeModern,
            wgsl: SPRITE_NORMAL_BINDING_ARRAY_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            fallback_shader: Some("sprite_normal_bounded".to_owned()),
            ..ShaderContract::default()
        })
        .unwrap();

        let lit_ubo = validate_contract(&ShaderContract {
            name: "lighting_2d_uniform".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: LIGHTING_COMPOSITE_UNIFORM_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fullscreen"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_lit"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        lit_ubo
            .assert_struct_layout::<GpuLight2d>(
                "GpuLight2d",
                &[
                    (
                        "pos_inv_r2_intensity",
                        offset_of!(GpuLight2d, pos_inv_r2_intensity),
                    ),
                    (
                        "color_source_radius",
                        offset_of!(GpuLight2d, color_source_radius),
                    ),
                    ("spot_dir_cos", offset_of!(GpuLight2d, spot_dir_cos)),
                ],
            )
            .unwrap();
        lit_ubo
            .assert_struct_layout::<GpuLighting2dBlock>(
                "GpuLighting2dBlock",
                &[
                    (
                        "ambient_count",
                        offset_of!(GpuLighting2dBlock, ambient_count),
                    ),
                    ("viewport_pad", offset_of!(GpuLighting2dBlock, viewport_pad)),
                    ("lights", offset_of!(GpuLighting2dBlock, lights)),
                    ("occluders", offset_of!(GpuLighting2dBlock, occluders)),
                ],
            )
            .unwrap();

        let _compute = validate_contract(&ShaderContract {
            name: "lighting_2d_compute_prep".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: LIGHTING_COMPUTE_PREP_WGSL.to_owned(),
            entry_points: vec![EntryPointSpec::new(
                ShaderStage::Compute,
                "cs_prepare_lights",
            )],
            fallback_shader: Some("preprocess_lights_cpu".to_owned()),
            ..ShaderContract::default()
        })
        .unwrap();

        let _lit_storage = validate_contract(&ShaderContract {
            name: "lighting_2d_storage".to_owned(),
            tier: ShaderTier::WebGpuCore,
            wgsl: LIGHTING_COMPOSITE_STORAGE_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fullscreen"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_lit"),
            ],
            fallback_shader: Some("lighting_2d_uniform".to_owned()),
            ..ShaderContract::default()
        })
        .unwrap();

        let _present = validate_contract(&ShaderContract {
            name: "present_nearest".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: PRESENT_NEAREST_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fullscreen"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_present"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();

        let sdf = validate_contract(&ShaderContract {
            name: "sdf_shape_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SDF_SHAPE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        sdf.assert_struct_layout::<Camera2dUniform>(
            "Camera2dUniform",
            &[(
                "origin_inv_size",
                offset_of!(Camera2dUniform, origin_inv_size),
            )],
        )
        .unwrap();

        let pfx_ext = validate_contract(&ShaderContract {
            name: "postfx_2d_extract".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: POSTFX_2D_EXTRACT_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fullscreen"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_extract"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        pfx_ext
            .assert_struct_layout::<GpuBloom2dUniform>(
                "GpuBloom2dUniform",
                &[("params", offset_of!(GpuBloom2dUniform, params))],
            )
            .unwrap();

        let _pfx_blur = validate_contract(&ShaderContract {
            name: "postfx_2d_blur".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: POSTFX_2D_BLUR_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fullscreen"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_blur"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();

        let pfx_comp = validate_contract(&ShaderContract {
            name: "postfx_2d_composite".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: POSTFX_2D_COMPOSITE_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fullscreen"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_composite"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        pfx_comp
            .assert_struct_layout::<GpuPostFx2dUniform>(
                "GpuPostFx2dUniform",
                &[
                    (
                        "bloom_sat_contrast_temp",
                        offset_of!(GpuPostFx2dUniform, bloom_sat_contrast_temp),
                    ),
                    (
                        "tint_vig_smooth_pad",
                        offset_of!(GpuPostFx2dUniform, tint_vig_smooth_pad),
                    ),
                    ("flash_rgba", offset_of!(GpuPostFx2dUniform, flash_rgba)),
                    (
                        "lut_crt_params",
                        offset_of!(GpuPostFx2dUniform, lut_crt_params),
                    ),
                ],
            )
            .unwrap();

        let sdf_txt = validate_contract(&ShaderContract {
            name: "sdf_text_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: SDF_TEXT_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        sdf_txt
            .assert_struct_layout::<Camera2dUniform>(
                "Camera2dUniform",
                &[(
                    "origin_inv_size",
                    offset_of!(Camera2dUniform, origin_inv_size),
                )],
            )
            .unwrap();

        let water_val = validate_contract(&ShaderContract {
            name: "water_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: WATER_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        water_val
            .assert_struct_layout::<Camera2dUniform>(
                "Camera2dUniform",
                &[(
                    "origin_inv_size",
                    offset_of!(Camera2dUniform, origin_inv_size),
                )],
            )
            .unwrap();

        let dist_val = validate_contract(&ShaderContract {
            name: "distortion_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: DISTORTION_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        dist_val
            .assert_struct_layout::<Camera2dUniform>(
                "Camera2dUniform",
                &[(
                    "origin_inv_size",
                    offset_of!(Camera2dUniform, origin_inv_size),
                )],
            )
            .unwrap();

        let mesh_val = validate_contract(&ShaderContract {
            name: "mesh_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: MESH_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        mesh_val
            .assert_struct_layout::<Camera2dUniform>(
                "Camera2dUniform",
                &[(
                    "origin_inv_size",
                    offset_of!(Camera2dUniform, origin_inv_size),
                )],
            )
            .unwrap();

        let vis_val = validate_contract(&ShaderContract {
            name: "visibility_mask_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: VISIBILITY_MASK_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_visibility_mask"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_visibility_mask"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        vis_val
            .assert_struct_layout::<Camera2dUniform>(
                "Camera2d",
                &[(
                    "origin_inv_size",
                    offset_of!(Camera2dUniform, origin_inv_size),
                )],
            )
            .unwrap();

        let fow_val = validate_contract(&ShaderContract {
            name: "fog_of_war_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: FOG_OF_WAR_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_fog_of_war"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_fog_of_war"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        fow_val
            .assert_struct_layout::<GpuFogOfWar2dUniform>(
                "GpuFogOfWar2dUniform",
                &[
                    (
                        "unexplored_rgba",
                        offset_of!(GpuFogOfWar2dUniform, unexplored_rgba),
                    ),
                    (
                        "explored_tint_strength",
                        offset_of!(GpuFogOfWar2dUniform, explored_tint_strength),
                    ),
                    (
                        "grid_offset_inv_size",
                        offset_of!(GpuFogOfWar2dUniform, grid_offset_inv_size),
                    ),
                    ("flags_pad", offset_of!(GpuFogOfWar2dUniform, flags_pad)),
                ],
            )
            .unwrap();

        let weather_val = validate_contract(&ShaderContract {
            name: "weather_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: WEATHER_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_weather_2d"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_weather_2d"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        weather_val
            .assert_struct_layout::<GpuWeather2dUniform>(
                "GpuWeather2dUniform",
                &[
                    (
                        "time_wind_rain_snow",
                        offset_of!(GpuWeather2dUniform, time_wind_rain_snow),
                    ),
                    (
                        "shaft_params",
                        offset_of!(GpuWeather2dUniform, shaft_params),
                    ),
                    ("fog_scales", offset_of!(GpuWeather2dUniform, fog_scales)),
                    ("rain_rgba", offset_of!(GpuWeather2dUniform, rain_rgba)),
                    ("snow_rgba", offset_of!(GpuWeather2dUniform, snow_rgba)),
                    ("shaft_rgba", offset_of!(GpuWeather2dUniform, shaft_rgba)),
                    ("mist_rgba", offset_of!(GpuWeather2dUniform, mist_rgba)),
                    ("cam_mist", offset_of!(GpuWeather2dUniform, cam_mist)),
                    ("cam_rain", offset_of!(GpuWeather2dUniform, cam_rain)),
                    ("cam_snow", offset_of!(GpuWeather2dUniform, cam_snow)),
                    (
                        "cam_shaft_sway",
                        offset_of!(GpuWeather2dUniform, cam_shaft_sway),
                    ),
                ],
            )
            .unwrap();

        let indexed_val = validate_contract(&ShaderContract {
            name: "indexed_sprite_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: INDEXED_SPRITE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_mask"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        indexed_val
            .assert_struct_layout::<Camera2dUniform>(
                "Camera2dUniform",
                &[(
                    "origin_inv_size",
                    offset_of!(Camera2dUniform, origin_inv_size),
                )],
            )
            .unwrap();

        let comp_val = validate_contract(&ShaderContract {
            name: "composite_upscale_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: crate::composite::COMPOSITE_UPSCALE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_main"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_main"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        comp_val
            .assert_struct_layout::<crate::composite::CompositeUniform2d>(
                "CompositeUniform2d",
                &[
                    (
                        "surface_size",
                        offset_of!(crate::composite::CompositeUniform2d, surface_size),
                    ),
                    (
                        "sub_texel_frac",
                        offset_of!(crate::composite::CompositeUniform2d, sub_texel_frac),
                    ),
                    (
                        "dst_origin",
                        offset_of!(crate::composite::CompositeUniform2d, dst_origin),
                    ),
                    (
                        "dst_size",
                        offset_of!(crate::composite::CompositeUniform2d, dst_size),
                    ),
                    (
                        "shift",
                        offset_of!(crate::composite::CompositeUniform2d, shift),
                    ),
                    (
                        "scale",
                        offset_of!(crate::composite::CompositeUniform2d, scale),
                    ),
                    (
                        "srgb_output",
                        offset_of!(crate::composite::CompositeUniform2d, srgb_output),
                    ),
                    (
                        "bar_color",
                        offset_of!(crate::composite::CompositeUniform2d, bar_color),
                    ),
                ],
            )
            .unwrap();

        let bloom_bright = validate_contract(&ShaderContract {
            name: "world_bloom_bright_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: crate::bloom_post2d::WORLD_BLOOM_BRIGHT_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_bloom_bright"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_bloom_bright"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        bloom_bright
            .assert_struct_layout::<crate::bloom_post2d::BloomUniform2d>(
                "BloomUniform2d",
                &[
                    (
                        "anchor",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, anchor),
                    ),
                    (
                        "density",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, density),
                    ),
                    (
                        "threshold",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, threshold),
                    ),
                    (
                        "down_offset",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, down_offset),
                    ),
                    (
                        "up_offset",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, up_offset),
                    ),
                    (
                        "scene_size",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, _pad),
                    ),
                ],
            )
            .unwrap();

        let bloom_kawase = validate_contract(&ShaderContract {
            name: "world_bloom_kawase_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: crate::bloom_post2d::WORLD_BLOOM_KAWASE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_bloom_kawase"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_bloom_down"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_bloom_up"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        bloom_kawase
            .assert_struct_layout::<crate::bloom_post2d::BloomUniform2d>(
                "BloomUniform2d",
                &[
                    (
                        "anchor",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, anchor),
                    ),
                    (
                        "down_offset",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, down_offset),
                    ),
                    (
                        "up_offset",
                        offset_of!(crate::bloom_post2d::BloomUniform2d, up_offset),
                    ),
                ],
            )
            .unwrap();

        let _bloom_resolve = validate_contract(&ShaderContract {
            name: "world_bloom_resolve_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: crate::bloom_post2d::WORLD_BLOOM_RESOLVE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_bloom_resolve"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_bloom_resolve"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();

        let screen_fx = validate_contract(&ShaderContract {
            name: "screen_effects_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: crate::bloom_post2d::SCREEN_EFFECTS_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_screen_effect"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_screen_effect"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        screen_fx
            .assert_struct_layout::<crate::bloom_post2d::ScreenEffectUniform2d>(
                "ScreenEffectUniform2d",
                &[
                    (
                        "color",
                        offset_of!(crate::bloom_post2d::ScreenEffectUniform2d, color),
                    ),
                    (
                        "values",
                        offset_of!(crate::bloom_post2d::ScreenEffectUniform2d, values),
                    ),
                    (
                        "rect",
                        offset_of!(crate::bloom_post2d::ScreenEffectUniform2d, rect),
                    ),
                    (
                        "ellipses",
                        offset_of!(crate::bloom_post2d::ScreenEffectUniform2d, ellipses),
                    ),
                ],
            )
            .unwrap();

        let post_lights = validate_contract(&ShaderContract {
            name: "post_lights_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: crate::post_lights_resolve2d::POST_LIGHTS_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_post_light"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_post_light"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        post_lights
            .assert_struct_layout::<crate::post_lights_resolve2d::PostViewUniform2d>(
                "PostViewUniform2d",
                &[
                    (
                        "surface_size",
                        offset_of!(
                            crate::post_lights_resolve2d::PostViewUniform2d,
                            surface_size
                        ),
                    ),
                    (
                        "px_per_logical",
                        offset_of!(
                            crate::post_lights_resolve2d::PostViewUniform2d,
                            px_per_logical
                        ),
                    ),
                    (
                        "dst_origin",
                        offset_of!(crate::post_lights_resolve2d::PostViewUniform2d, dst_origin),
                    ),
                    (
                        "dst_size",
                        offset_of!(crate::post_lights_resolve2d::PostViewUniform2d, dst_size),
                    ),
                    (
                        "shift",
                        offset_of!(crate::post_lights_resolve2d::PostViewUniform2d, shift),
                    ),
                    (
                        "texel_upscale",
                        offset_of!(
                            crate::post_lights_resolve2d::PostViewUniform2d,
                            texel_upscale
                        ),
                    ),
                    (
                        "zoom",
                        offset_of!(crate::post_lights_resolve2d::PostViewUniform2d, zoom),
                    ),
                    (
                        "scene_origin",
                        offset_of!(
                            crate::post_lights_resolve2d::PostViewUniform2d,
                            scene_origin
                        ),
                    ),
                    (
                        "sub_texel_frac",
                        offset_of!(
                            crate::post_lights_resolve2d::PostViewUniform2d,
                            sub_texel_frac
                        ),
                    ),
                    (
                        "scene_size",
                        offset_of!(crate::post_lights_resolve2d::PostViewUniform2d, scene_size),
                    ),
                    (
                        "globals",
                        offset_of!(crate::post_lights_resolve2d::PostViewUniform2d, globals),
                    ),
                ],
            )
            .unwrap();

        let post_resolve = validate_contract(&ShaderContract {
            name: "post_resolve_2d".to_owned(),
            tier: ShaderTier::WebGl2Compat,
            wgsl: crate::post_lights_resolve2d::POST_RESOLVE_2D_WGSL.to_owned(),
            entry_points: vec![
                EntryPointSpec::new(ShaderStage::Vertex, "vs_post_resolve"),
                EntryPointSpec::new(ShaderStage::Fragment, "fs_post_resolve"),
            ],
            ..ShaderContract::default()
        })
        .unwrap();
        post_resolve
            .assert_struct_layout::<crate::post_lights_resolve2d::PostResolveUniform2d>(
                "PostResolveUniform2d",
                &[
                    (
                        "flags",
                        offset_of!(crate::post_lights_resolve2d::PostResolveUniform2d, flags),
                    ),
                    (
                        "bloom_l0",
                        offset_of!(crate::post_lights_resolve2d::PostResolveUniform2d, bloom_l0),
                    ),
                    (
                        "bloom_params",
                        offset_of!(
                            crate::post_lights_resolve2d::PostResolveUniform2d,
                            bloom_params
                        ),
                    ),
                    (
                        "fog_color_opacity",
                        offset_of!(
                            crate::post_lights_resolve2d::PostResolveUniform2d,
                            fog_color_opacity
                        ),
                    ),
                    (
                        "fog_params",
                        offset_of!(
                            crate::post_lights_resolve2d::PostResolveUniform2d,
                            fog_params
                        ),
                    ),
                    (
                        "vignette_color_opacity",
                        offset_of!(
                            crate::post_lights_resolve2d::PostResolveUniform2d,
                            vignette_color_opacity
                        ),
                    ),
                    (
                        "vignette_params",
                        offset_of!(
                            crate::post_lights_resolve2d::PostResolveUniform2d,
                            vignette_params
                        ),
                    ),
                ],
            )
            .unwrap();
    }

    #[test]
    fn sprite_fx_identity_and_deterministic_digest() {
        let def = SpriteFx2d::default();
        assert!(def.is_identity());
        let flash = SpriteFx2d::hit_flash([1.0, 1.0, 1.0], 0.85);
        assert!(!flash.is_identity());
        assert_ne!(def.state_digest_u64(), flash.state_digest_u64());
        let out = SpriteFx2d::outline([1.0, 0.85, 0.2, 1.0], 1.0);
        assert!(!out.is_identity());
        assert_ne!(out.state_digest_u64(), flash.state_digest_u64());
        let dis = SpriteFx2d::dissolve(0.5, 0.14, [1.0, 0.45, 0.05], 6.0);
        assert!(!dis.is_identity());
        assert_eq!(
            dis.state_digest_u64(),
            SpriteFx2d::dissolve(0.5, 0.14, [1.0, 0.45, 0.05], 6.0).state_digest_u64()
        );
        let gray = SpriteFx2d::grayscale(1.0);
        assert!(!gray.is_identity());
        assert_ne!(gray.state_digest_u64(), def.state_digest_u64());
    }
}

#[cfg(test)]
mod mask_tests {
    use super::*;

    #[test]
    fn sprite_mask_wire_serde_and_cpu_eight_channel_stencil_reference() {
        // Wire parity with engine_core::render_types.
        let inside: MaskInteraction = serde_json::from_str(r#""visible_inside_mask""#).unwrap();
        let outside: MaskInteraction = serde_json::from_str(r#""visible_outside_mask""#).unwrap();
        let none: MaskInteraction = serde_json::from_str(r#""none""#).unwrap();
        assert_eq!(inside, MaskInteraction::VisibleInsideMask);
        assert_eq!(outside, MaskInteraction::VisibleOutsideMask);
        assert_eq!(none, MaskInteraction::None);

        let m_def: SpriteMask = serde_json::from_str("{}").unwrap();
        assert_eq!(m_def.alpha_cutoff, 0.5);
        assert_eq!(m_def.channel, 0);
        assert!(m_def.enabled);
        assert!(!m_def.draw_sprite);

        let nan_mask = SpriteMask {
            alpha_cutoff: f32::NAN,
            channel: 99,
            enabled: true,
            draw_sprite: false,
        };
        assert_eq!(nan_mask.clamped_alpha_cutoff(), 0.5);
        assert_eq!(nan_mask.clamped_channel(), MAX_MASK_CHANNEL);

        let tex_mask: TextureSlotHandle =
            serde_json::from_str(r#"{"index":1,"generation":1}"#).unwrap();
        let tex_fill: TextureSlotHandle =
            serde_json::from_str(r#"{"index":2,"generation":1}"#).unwrap();
        // 2x1 mask texture: left texel alpha=200 (>0.5), right texel alpha=100 (<=0.5).
        let mask_rgba: [u8; 8] = [255, 255, 255, 200, 255, 255, 255, 100];
        let solid_rgba: [u8; 4] = [240, 40, 80, 255];
        let lookup = |slot: TextureSlotHandle| -> Option<(u32, u32, &[u8])> {
            match slot.index() {
                1 => Some((2, 1, &mask_rgba)),
                2 => Some((1, 1, &solid_rgba)),
                _ => None,
            }
        };
        let cam = Camera2d {
            center: [8.0, 4.0],
            viewport_px: [16, 8],
            snap_to_texels: true,
        };

        // Zero active masks: VisibleInsideMask is culled, VisibleOutsideMask draws everywhere.
        let mut canvas = vec![0u8; 16 * 8 * 4];
        let sp_in = Sprite2d::new(tex_fill, [0.0, 0.0], [8.0, 8.0])
            .with_mask_interaction(SpriteMaskInteraction::visible_inside(7));
        let mut sp_out = Sprite2d::new(tex_fill, [8.0, 0.0], [8.0, 8.0])
            .with_mask_interaction(SpriteMaskInteraction::visible_outside(7));
        sp_out.tint = [0.0, 1.0, 0.0, 1.0];
        rasterize_masked_sprites_2d(
            &cam,
            [10, 20, 30, 255],
            &[],
            &[sp_in, sp_out],
            lookup,
            &mut canvas,
            16,
            8,
        );
        assert_eq!(&canvas[0..4], &[10, 20, 30, 255]);
        assert_eq!(&canvas[(12 * 4)..(12 * 4 + 4)], &[0, 40, 0, 255]);

        // Active mask on channel 7 covering [0..16, 0..8]: left half [0..8] passes cutoff, right half [8..16] discards.
        let mask7 = SpriteMask2d::new(tex_mask, [0.0, 0.0], [16.0, 8.0], 7);
        let full_in = Sprite2d::new(tex_fill, [0.0, 0.0], [16.0, 8.0])
            .with_mask_interaction(SpriteMaskInteraction::visible_inside(7));
        rasterize_masked_sprites_2d(
            &cam,
            [10, 20, 30, 255],
            &[mask7],
            &[full_in],
            lookup,
            &mut canvas,
            16,
            8,
        );
        assert_eq!(&canvas[(2 * 4)..(2 * 4 + 4)], &[240, 40, 80, 255]);
        assert_eq!(&canvas[(12 * 4)..(12 * 4 + 4)], &[10, 20, 30, 255]);
    }

    /// Water, distortion and visibility-mask positions are uploaded camera-relative so their
    /// shaders never cancel two 100 km coordinates (Metal's fast math may reassociate).
    #[test]
    fn camera_relative_positions_are_exact_small_offsets_at_100_km() {
        let origin = 100_000_000.0_f64;
        assert_eq!(camera_relative_px(100_000_008.0, origin), 8.0);
        assert_eq!(camera_relative_px(99_999_992.0, origin), -8.0);
        assert_eq!(camera_relative_px(100_000_000.0, origin), 0.0);
        assert_eq!(camera_relative_px(12.5, 0.0), 12.5);
        assert!(camera_relative_px(f32::NAN, origin).is_nan());
        assert_eq!(camera_relative_px(f32::INFINITY, origin), f32::INFINITY);
        assert_eq!(camera_relative_px(3.0, f64::NAN), 3.0);
    }
}
