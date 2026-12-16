//! Lazy `R8Unorm` `Max`-blend 2D cast-silhouette and Pillow-exact contact-ellipse shadows
//! (`engine_render::shadow` parity, WebGL2 `GLSL ES 3.00` and WebGPU portable, zero cost when unused).
//!
//! - When `ShadowSettings2d::enabled` is `false` (default), `opacity <= 0.0`, or no caster emits a
//!   valid silhouette or contact row, [`crate::Renderer2d`] allocates **zero** shadow textures,
//!   shaders, pipelines, or render passes.
//! - When active, `"shadow_mask_2d"` renders cast silhouettes and `pillow_ellipse_rows_2d` contact
//!   spans into a lazy `TextureFormat::R8Unorm` target using
//!   `BlendMode::Custom(BlendState { color: BlendComponent::MAX, alpha: BlendComponent::MAX })` so
//!   overlapping shadows never double-darken, and `"sprites_2d"` resolves the mask between layers
//!   `< settings.receivers_below` (ground/floors) and layers `>= settings.receivers_below` (actors).

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendComponent, BlendMode, BlendState,
    BufferDesc, BufferHandle, BufferRingDesc, BufferUsage, ClearColor, ColorAttachment,
    ColorTarget, ColorTargetState, CompareOp, CullMode, DepthState, DynamicBufferRing,
    EncoderLifecycleToken, FrameEncoder, GpuDevice, GpuError, LoadOp, PrimitiveTopology,
    RenderPassDesc, RenderPipelineDesc, RenderPipelineHandle, ResourceTableMode, ShaderDesc,
    ShaderHandle, ShaderStages, StoreOp, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::camera::Camera2d;
use crate::encode_copies::{EncodeCopies, EncodeSet};
use crate::renderer::{IndexedSprite2d, Sprite2d};
use crate::sort_key::RenderLayer2d;
use crate::ui::{IndexedImage2d, PaletteStrip2d};

/// Hardened policy cap on `pillow_ellipse_rows_2d` width or height (`4096` texels).
pub const MAX_CONTACT_ELLIPSE_DIM_2D: u32 = 4096;

/// Hardened policy cap on total 2D shadow mask quads emitted per frame (`16_384` quads).
pub const MAX_SHADOW_QUADS_2D: u32 = 16_384;

/// Hardened policy cap on `ShadowSettings2d::scene_density` (`64` scene texels per art texel).
pub const MAX_SHADOW_DENSITY_2D: u32 = 64;

/// Hardened policy cap on `ShadowSettings2d::zoom` (`4096` scene texels per world pixel).
pub const MAX_SHADOW_ZOOM_2D: u32 = 4096;

/// Frame-relative opaque texel bounding box (`max_px` exclusive; `engine_render::shadow::OpaqueBounds` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct OpaqueBounds2d {
    /// Inclusive minimum `(x, y)` texel offset inside the sprite's source rectangle.
    pub min_px: [u32; 2],
    /// Exclusive maximum `(x, y)` texel offset inside the sprite's source rectangle.
    pub max_px: [u32; 2],
}

/// Computes frame-relative [`OpaqueBounds2d`] inside `rect_px = [x, y, width, height]` of an RGBA8
/// image (`tex_w × tex_h`) where `f32::from(alpha) / 255.0 > alpha_cutoff`
/// (`engine_render::shadow::opaque_bounds` parity).
#[must_use]
pub fn opaque_bounds_rgba8_2d(
    tex_w: u32,
    tex_h: u32,
    rgba8: &[u8],
    rect_px: [u32; 4],
    alpha_cutoff: f32,
) -> Option<OpaqueBounds2d> {
    if tex_w == 0 || tex_h == 0 || !alpha_cutoff.is_finite() {
        return None;
    }
    let need = usize::try_from(
        u64::from(tex_w)
            .checked_mul(u64::from(tex_h))?
            .checked_mul(4)?,
    )
    .ok()?;
    if rgba8.len() < need {
        return None;
    }
    let rx = rect_px[0].min(tex_w);
    let ry = rect_px[1].min(tex_h);
    let rw = rect_px[2].min(tex_w.saturating_sub(rx));
    let rh = rect_px[3].min(tex_h.saturating_sub(ry));
    if rw == 0 || rh == 0 {
        return None;
    }
    let cutoff = alpha_cutoff.clamp(0.0, 1.0);
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for y in 0..rh {
        let gy = u64::from(ry + y);
        for x in 0..rw {
            let gx = u64::from(rx + x);
            let idx = usize::try_from((gy * u64::from(tex_w) + gx) * 4).ok()?;
            if f32::from(rgba8[idx + 3]) / 255.0 > cutoff {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    (max_x > min_x && max_y > min_y).then_some(OpaqueBounds2d {
        min_px: [min_x, min_y],
        max_px: [max_x, max_y],
    })
}

/// Computes frame-relative [`OpaqueBounds2d`] inside `rect_px = [x, y, width, height]` of an
/// [`IndexedImage2d`] resolved through `palette_row` of `strip` where `alpha / 255.0 > alpha_cutoff`.
#[must_use]
pub fn opaque_bounds_indexed_2d(
    img: &IndexedImage2d,
    strip: &PaletteStrip2d,
    palette_row: u32,
    rect_px: [u32; 4],
    alpha_cutoff: f32,
) -> Option<OpaqueBounds2d> {
    if img.width == 0 || img.height == 0 || !alpha_cutoff.is_finite() {
        return None;
    }
    let need = usize::try_from(u64::from(img.width).checked_mul(u64::from(img.height))?).ok()?;
    if img.indices.len() < need {
        return None;
    }
    let rx = rect_px[0].min(img.width);
    let ry = rect_px[1].min(img.height);
    let rw = rect_px[2].min(img.width.saturating_sub(rx));
    let rh = rect_px[3].min(img.height.saturating_sub(ry));
    if rw == 0 || rh == 0 {
        return None;
    }
    let cutoff = alpha_cutoff.clamp(0.0, 1.0);
    let mut min_x = u32::MAX;
    let mut min_y = u32::MAX;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    for y in 0..rh {
        let gy = u64::from(ry + y);
        for x in 0..rw {
            let gx = u64::from(rx + x);
            let idx = usize::try_from(gy * u64::from(img.width) + gx).ok()?;
            let rgba = strip.lookup(palette_row, img.indices[idx])?;
            if f32::from(rgba[3]) / 255.0 > cutoff {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x + 1);
                max_y = max_y.max(y + 1);
            }
        }
    }
    (max_x > min_x && max_y > min_y).then_some(OpaqueBounds2d {
        min_px: [min_x, min_y],
        max_px: [max_x, max_y],
    })
}

/// Inclusive row spans `(x0, x1)` of Pillow's filled `ImageDraw.ellipse((0, 0, w - 1, h - 1))`
/// (`engine_render::shadow::pillow_ellipse_rows` parity: integer port of Pillow `Draw.c`
/// `ellipse_new` / `quarter_next` doubled-grid Bresenham, capped at [`MAX_CONTACT_ELLIPSE_DIM_2D`]).
#[must_use]
pub fn pillow_ellipse_rows_2d(width: u32, height: u32) -> Vec<(u32, u32)> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let w = width.min(MAX_CONTACT_ELLIPSE_DIM_2D);
    let h = height.min(MAX_CONTACT_ELLIPSE_DIM_2D);
    let (a, b) = (i64::from(w) - 1, i64::from(h) - 1);
    let a2 = i128::from(a) * i128::from(a);
    let b2 = i128::from(b) * i128::from(b);
    let a2b2 = a2 * b2;
    let delta = |x: i64, y: i64| -> i128 {
        let y2 = i128::from(y) * i128::from(y);
        let x2 = i128::from(x) * i128::from(x);
        (a2 * y2 + b2 * x2 - a2b2).abs()
    };
    let h_usize = usize::try_from(h).unwrap_or(0);
    let mut rows = vec![(0u32, 0u32); h_usize];
    let (mut x, mut y, mut last_y) = (a, b % 2, -1i64);
    loop {
        if y != last_y {
            let x0 = u32::try_from((a - x) / 2).unwrap_or(0);
            let x1 = u32::try_from((a + x) / 2).unwrap_or(0);
            if let Ok(lo_row) = usize::try_from((b + y) / 2)
                && lo_row < rows.len()
            {
                rows[lo_row] = (x0, x1);
            }
            if let Ok(hi_row) = usize::try_from((b - y) / 2)
                && hi_row < rows.len()
            {
                rows[hi_row] = (x0, x1);
            }
            last_y = y;
        }
        if x == a % 2 && y == b {
            break;
        }
        let (mut nx, mut ny) = (x, y + 2);
        let mut nd = delta(nx, ny);
        if x > 1 {
            let d = delta(x - 2, y + 2);
            if nd > d {
                (nx, ny, nd) = (x - 2, y + 2, d);
            }
            if nd > delta(x - 2, y) {
                (nx, ny) = (x - 2, y);
            }
        }
        (x, y) = (nx, ny);
    }
    rows
}

/// Scene-wide 2D cast-silhouette & contact-ellipse shadow settings
/// (`engine_render::look::ShadowSettings` parity; off by default with zero GPU cost when disabled).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShadowSettings2d {
    /// Master enable switch (`false` by default — zero GPU passes or allocations when disabled).
    pub enabled: bool,
    /// Shadow tint RGB in `0.0..=1.0` (default `[0.0, 0.0, 0.0]` black).
    pub color_rgb: [f32; 3],
    /// Straight-alpha shadow opacity in `0.0..=1.0` (default `0.35`).
    pub opacity: f32,
    /// Horizontal cast-silhouette shear (`+X` per `+Y` downward, default `0.9`).
    pub shear_x: f32,
    /// Vertical world-pixel offset applied at the foot line of cast silhouettes (default `-3.0`).
    pub anchor_offset_y: f32,
    /// Horizontal world-pixel padding added to contact ellipses (default `8.0`).
    pub contact_pad_x: f32,
    /// Default contact-ellipse height in world pixels (default `10.0`).
    pub contact_height: f32,
    /// Vertical world-pixel offset of the default contact ellipse relative to the foot (default `-6.0`).
    pub contact_offset_y: f32,
    /// Layers strictly `< receivers_below` receive shadows; layers `>= receivers_below` draw over
    /// the resolved shadow without being darkened (default [`RenderLayer2d::ACTORS`]).
    pub receivers_below: RenderLayer2d,
    /// Scene target texels per world pixel (`camera_zoom * scene_density`, default `1`).
    pub zoom: u32,
    /// Scene target texels per art texel (`1` = 1:1 pixel art; `> 1` evaluates uniform `D×D` blocks).
    pub scene_density: u32,
}

impl Default for ShadowSettings2d {
    fn default() -> Self {
        Self {
            enabled: false,
            color_rgb: [0.0, 0.0, 0.0],
            opacity: 0.35,
            shear_x: 0.9,
            anchor_offset_y: -3.0,
            contact_pad_x: 8.0,
            contact_height: 10.0,
            contact_offset_y: -6.0,
            receivers_below: RenderLayer2d::ACTORS,
            zoom: 1,
            scene_density: 1,
        }
    }
}

impl ShadowSettings2d {
    /// Default 2D shadow settings with `enabled = true`.
    #[must_use]
    pub fn enabled_default() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Clamped scene density (`1..=MAX_SHADOW_DENSITY_2D`).
    #[must_use]
    pub fn effective_density(&self) -> u32 {
        self.scene_density.clamp(1, MAX_SHADOW_DENSITY_2D)
    }

    /// Effective art texels per world pixel (`(zoom.clamp(1, MAX_SHADOW_ZOOM_2D) / effective_density()).max(1)`).
    #[must_use]
    pub fn art_zoom(&self) -> u32 {
        let z = self.zoom.clamp(1, MAX_SHADOW_ZOOM_2D);
        let d = self.effective_density();
        (z / d).max(1)
    }

    /// Effective scene texels per world pixel (`art_zoom() * effective_density()`).
    #[must_use]
    pub fn effective_scene_zoom(&self) -> u32 {
        self.art_zoom().saturating_mul(self.effective_density())
    }

    /// Returns `true` when 2D shadows are enabled with positive finite opacity.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.enabled
            && self.opacity.is_finite()
            && self.opacity > 0.0
            && self.color_rgb.iter().all(|c| c.is_finite())
            && self.shear_x.is_finite()
            && self.anchor_offset_y.is_finite()
            && self.contact_pad_x.is_finite()
            && self.contact_height.is_finite()
            && self.contact_offset_y.is_finite()
    }
}

/// Per-entity 2D shadow-caster parameters (`engine_render::components::ShadowCaster` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShadowCaster2d {
    /// Vertical cast-silhouette length factor relative to sprite height above the foot (`0.0` = contact-only).
    pub length: f32,
    /// Whether to emit a Pillow-exact contact ellipse at the foot (default `true`).
    pub contact: bool,
    /// Optional explicit contact-ellipse width before `contact_pad_x` (`None` = opaque bounds width).
    pub contact_width_px: Option<f32>,
    /// Optional explicit contact-ellipse height (`None` = `ShadowSettings2d::contact_height`).
    pub contact_height_px: Option<f32>,
    /// Strict source-texel alpha cutoff (`texel.a > alpha_cutoff`, default `0.0`).
    pub alpha_cutoff: f32,
}

impl Default for ShadowCaster2d {
    fn default() -> Self {
        Self {
            length: 0.32,
            contact: true,
            contact_width_px: None,
            contact_height_px: None,
            alpha_cutoff: 0.0,
        }
    }
}

impl ShadowCaster2d {
    /// Creates a shadow caster with cast-silhouette `length` and contact ellipse enabled.
    #[must_use]
    pub const fn new(length: f32) -> Self {
        Self {
            length,
            contact: true,
            contact_width_px: None,
            contact_height_px: None,
            alpha_cutoff: 0.0,
        }
    }

    /// Creates a contact-ellipse-only shadow caster (`length = 0.0`).
    #[must_use]
    pub const fn contact_only() -> Self {
        Self::new(0.0)
    }

    /// Enables or disables the foot contact ellipse.
    #[must_use]
    pub const fn with_contact(mut self, contact: bool) -> Self {
        self.contact = contact;
        self
    }

    /// Overrides the contact ellipse `(width_px, height_px)`.
    #[must_use]
    pub const fn with_contact_size(
        mut self,
        width_px: Option<f32>,
        height_px: Option<f32>,
    ) -> Self {
        self.contact_width_px = width_px;
        self.contact_height_px = height_px;
        self
    }

    /// Sets the strict source-texel alpha cutoff (`0.0..=1.0`).
    #[must_use]
    pub const fn with_alpha_cutoff(mut self, alpha_cutoff: f32) -> Self {
        self.alpha_cutoff = alpha_cutoff;
        self
    }
}

/// RGBA8 [`Sprite2d`] shadow-caster submission for [`crate::Renderer2d::render_with_shadows`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteShadowCaster2d {
    /// Source sprite (note: `sway_shear_x` is ignored by shadows per `engine_render::shadow` contract).
    pub sprite: Sprite2d,
    /// Full pixel dimensions `[width, height]` of `sprite.texture`.
    pub tex_size_px: [u32; 2],
    /// Optional precomputed frame-relative [`OpaqueBounds2d`] (`None` = full UV source rectangle).
    pub opaque_bounds: Option<OpaqueBounds2d>,
    /// Per-caster silhouette length, contact ellipse, and `alpha_cutoff`.
    pub caster: ShadowCaster2d,
}

impl SpriteShadowCaster2d {
    /// Wraps an RGBA8 [`Sprite2d`] with texture size `tex_size_px` and [`ShadowCaster2d`] parameters.
    #[must_use]
    pub const fn new(sprite: Sprite2d, tex_size_px: [u32; 2], caster: ShadowCaster2d) -> Self {
        Self {
            sprite,
            tex_size_px,
            opaque_bounds: None,
            caster,
        }
    }

    /// Attaches precomputed [`OpaqueBounds2d`] for tight silhouette & contact sizing.
    #[must_use]
    pub const fn with_opaque_bounds(mut self, bounds: Option<OpaqueBounds2d>) -> Self {
        self.opaque_bounds = bounds;
        self
    }
}

/// GPU-indexed [`IndexedSprite2d`] shadow-caster submission for [`crate::Renderer2d::render_with_shadows`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexedShadowCaster2d {
    /// Source GPU-indexed sprite (`sway_shear_x` is ignored by shadows).
    pub sprite: IndexedSprite2d,
    /// Full pixel dimensions `[width, height]` of `sprite.index_texture`.
    pub tex_size_px: [u32; 2],
    /// Optional precomputed frame-relative [`OpaqueBounds2d`].
    pub opaque_bounds: Option<OpaqueBounds2d>,
    /// Per-caster silhouette length, contact ellipse, and `alpha_cutoff`.
    pub caster: ShadowCaster2d,
}

impl IndexedShadowCaster2d {
    /// Wraps an [`IndexedSprite2d`] with index-texture size `tex_size_px` and [`ShadowCaster2d`] parameters.
    #[must_use]
    pub const fn new(
        sprite: IndexedSprite2d,
        tex_size_px: [u32; 2],
        caster: ShadowCaster2d,
    ) -> Self {
        Self {
            sprite,
            tex_size_px,
            opaque_bounds: None,
            caster,
        }
    }

    /// Attaches precomputed [`OpaqueBounds2d`] for tight silhouette & contact sizing.
    #[must_use]
    pub const fn with_opaque_bounds(mut self, bounds: Option<OpaqueBounds2d>) -> Self {
        self.opaque_bounds = bounds;
        self
    }
}

/// One world-space 2D shadow parallelogram or 1-art-texel contact span quad.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShadowQuad2d {
    /// Top-left world-pixel origin `(x, y)` snapped to `1 / art_zoom`.
    pub origin_px: [f32; 2],
    /// Horizontal span width (`axis_x.x`) in world pixels.
    pub width_px: f32,
    /// Horizontal shear displacement (`axis_y.x`) across `height_px` in world pixels (`0.0` on contacts).
    pub shear_dx_px: f32,
    /// Vertical height (`axis_y.y`) in world pixels.
    pub height_px: f32,
    /// Normalized texture UV rectangle `[u0, v0, u1, v1]` (`v` flipped foot -> top on silhouettes).
    pub uv_rect: [f32; 4],
    /// Strict texel alpha cutoff (`0.0..=1.0`).
    pub alpha_cutoff: f32,
    /// Palette strip row for GPU-indexed silhouettes (`0` for RGBA8/contact).
    pub palette_row: u16,
}

/// Emitted shadow geometry for a single 2D caster (`engine_render::shadow::CasterShadow` parity).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CasterShadow2d {
    /// Optional sheared cast-silhouette parallelogram quad.
    pub silhouette: Option<ShadowQuad2d>,
    /// 1-art-texel-tall Pillow contact-ellipse row quads.
    pub contact: Vec<ShadowQuad2d>,
}

#[allow(clippy::too_many_arguments)]
fn build_caster_shadow_common_2d(
    pos_px: [f64; 2],
    size_px: [f32; 2],
    uv_rect: [f32; 4],
    tint_alpha: f32,
    rotation_rad: f32,
    flip_x: bool,
    flip_y: bool,
    effective_pivot_uv: [f32; 2],
    valid_transform: bool,
    tex_size_px: [u32; 2],
    opaque_bounds: Option<OpaqueBounds2d>,
    caster: &ShadowCaster2d,
    settings: &ShadowSettings2d,
    palette_row: u16,
) -> CasterShadow2d {
    if !valid_transform
        || flip_y
        || rotation_rad != 0.0
        || !tint_alpha.is_finite()
        || tint_alpha <= 0.0
        || tex_size_px[0] == 0
        || tex_size_px[1] == 0
        || !uv_rect.iter().all(|v| v.is_finite())
        || !caster.length.is_finite()
        || !caster.alpha_cutoff.is_finite()
        || !settings.shear_x.is_finite()
        || !settings.anchor_offset_y.is_finite()
        || !settings.contact_pad_x.is_finite()
        || !settings.contact_height.is_finite()
        || !settings.contact_offset_y.is_finite()
    {
        return CasterShadow2d::default();
    }
    #[allow(clippy::cast_precision_loss)]
    let (tw, th) = (tex_size_px[0] as f32, tex_size_px[1] as f32);
    let u_min = uv_rect[0].min(uv_rect[2]).clamp(0.0, 1.0);
    let u_max = uv_rect[0].max(uv_rect[2]).clamp(0.0, 1.0);
    let v_min = uv_rect[1].min(uv_rect[3]).clamp(0.0, 1.0);
    let v_max = uv_rect[1].max(uv_rect[3]).clamp(0.0, 1.0);
    let rect_x = (u_min * tw).round().clamp(0.0, tw);
    let rect_y = (v_min * th).round().clamp(0.0, th);
    let rect_w = ((u_max - u_min) * tw).round().clamp(0.0, tw - rect_x);
    let rect_h = ((v_max - v_min) * th).round().clamp(0.0, th - rect_y);
    if rect_w < 1.0 || rect_h < 1.0 {
        return CasterShadow2d::default();
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (rw_u32, rh_u32) = (rect_w as u32, rect_h as u32);
    let bounds = opaque_bounds.unwrap_or(OpaqueBounds2d {
        min_px: [0, 0],
        max_px: [rw_u32, rh_u32],
    });
    let bx0_u = bounds.min_px[0].min(rw_u32);
    let by0_u = bounds.min_px[1].min(rh_u32);
    let bx1_u = bounds.max_px[0].min(rw_u32);
    let by1_u = bounds.max_px[1].min(rh_u32);
    if bx1_u <= bx0_u || by1_u <= by0_u {
        return CasterShadow2d::default();
    }

    let zt = f64::from(settings.art_zoom());
    let snap = |v: f64| (v * zt + 0.5).floor() / zt;
    let snap_len = |v: f64| ((v * zt).round() / zt).max(1.0 / zt);
    let to_f32_opt = |v: f64| -> Option<f32> {
        if v.is_finite() && v.abs() <= f64::from(f32::MAX) {
            #[allow(clippy::cast_possible_truncation)]
            Some(v as f32)
        } else {
            None
        }
    };

    let rect_w_f64 = f64::from(rect_w);
    let rect_h_f64 = f64::from(rect_h);
    let sx = f64::from(size_px[0]) / rect_w_f64;
    let sy = f64::from(size_px[1]) / rect_h_f64;
    // Shadows deliberately ignore `sway_shear_x`: use unswayed `pos_px`.
    // Keep the camera-relative delta in f64 until the art grid is chosen.
    // Narrowing first can round a position just below a half-texel up to the tie.
    let inst_origin = pos_px.map(snap);
    let (bx0_f64, bx1_f64) = (f64::from(bx0_u), f64::from(bx1_u));
    let (c0, c1) = if flip_x {
        (rect_w_f64 - bx1_f64, rect_w_f64 - bx0_f64)
    } else {
        (bx0_f64, bx1_f64)
    };
    let left = snap(inst_origin[0] + c0 * sx);
    let width = snap_len((c1 - c0) * sx);
    let pivot_x = inst_origin[0] + f64::from(effective_pivot_uv[0]) * f64::from(size_px[0]);
    let foot_rows = f64::from(effective_pivot_uv[1]) * rect_h_f64;
    let foot = snap(inst_origin[1] + foot_rows * sy);
    let cutoff = caster.alpha_cutoff.clamp(0.0, 1.0);

    let mut out = CasterShadow2d::default();
    let top = f64::from(by0_u);
    let bottom = foot_rows.min(rect_h_f64);
    let rows = bottom - top;
    let caster_len = f64::from(caster.length);
    let shear_x_f64 = f64::from(settings.shear_x);
    if caster_len > 0.0 && rows >= 1.0 {
        let drop = snap((foot_rows - bottom) * sy * caster_len);
        let h = (rows * sy * caster_len * zt + 1e-3).floor().max(2.0) / zt;
        let shear_dx = shear_x_f64 * h;
        let ox = snap(left + shear_x_f64 * drop);
        let oy = snap(foot + f64::from(settings.anchor_offset_y) + drop);
        if drop.is_finite()
            && let (Some(width_f32), Some(h_f32), Some(shear_f32), Some(ox_f32), Some(oy_f32)) = (
                to_f32_opt(width),
                to_f32_opt(h),
                to_f32_opt(shear_dx),
                to_f32_opt(ox),
                to_f32_opt(oy),
            )
        {
            #[allow(clippy::cast_precision_loss)]
            let (bx0, bx1) = (bx0_u as f32, bx1_u as f32);
            #[allow(clippy::cast_possible_truncation)]
            let (bottom_f32, top_f32) = (bottom as f32, top as f32);
            let (mut u0, mut u1) = ((rect_x + bx0) / tw, (rect_x + bx1) / tw);
            if flip_x {
                std::mem::swap(&mut u0, &mut u1);
            }
            out.silhouette = Some(ShadowQuad2d {
                origin_px: [ox_f32, oy_f32],
                width_px: width_f32,
                shear_dx_px: shear_f32,
                height_px: h_f32,
                uv_rect: [u0, (rect_y + bottom_f32) / th, u1, (rect_y + top_f32) / th],
                alpha_cutoff: cutoff,
                palette_row,
            });
        }
    }

    if caster.contact {
        let cw_base = caster
            .contact_width_px
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or(width, f64::from);
        let ch_base = caster
            .contact_height_px
            .filter(|v| v.is_finite() && *v > 0.0)
            .map_or_else(|| f64::from(settings.contact_height), f64::from);
        let pad_x = f64::from(settings.contact_pad_x);
        let w_raw = cw_base + pad_x;
        if w_raw.is_finite() && w_raw <= f64::from(f32::MAX) && ch_base.is_finite() {
            let w = snap_len(w_raw);
            let h = snap_len(ch_base);
            let x = if caster
                .contact_width_px
                .is_some_and(|v| v.is_finite() && v > 0.0)
            {
                snap(pivot_x - w * 0.5)
            } else {
                snap(left - pad_x * 0.5)
            };
            let y = snap(
                foot + f64::from(settings.contact_offset_y)
                    + (f64::from(settings.contact_height) - h) * 0.5,
            );
            let tw_f = (w * zt).round();
            let th_f = (h * zt).round();
            if tw_f >= 1.0 && th_f >= 1.0 && x.is_finite() && y.is_finite() {
                let max_dim_f = f64::from(MAX_CONTACT_ELLIPSE_DIM_2D);
                // Bounded to `1.0 ..= 4096.0` before cast.
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ell_w = (tw_f.min(max_dim_f)) as u32;
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let ell_h = (th_f.min(max_dim_f)) as u32;
                let spans = pillow_ellipse_rows_2d(ell_w, ell_h);
                out.contact.reserve(spans.len());
                #[allow(clippy::cast_possible_truncation)]
                let row_h_f32 = (1.0 / zt) as f32;
                for (j, (x0, x1)) in spans.into_iter().enumerate() {
                    let j_u32 = u32::try_from(j).unwrap_or(0);
                    let ox_f64 = x + f64::from(x0) / zt;
                    let oy_f64 = y + f64::from(j_u32) / zt;
                    let span_w_f64 = f64::from(x1.saturating_sub(x0).saturating_add(1)) / zt;
                    if let (Some(ox), Some(oy), Some(span_w)) = (
                        to_f32_opt(ox_f64),
                        to_f32_opt(oy_f64),
                        to_f32_opt(span_w_f64),
                    ) {
                        out.contact.push(ShadowQuad2d {
                            origin_px: [ox, oy],
                            width_px: span_w,
                            shear_dx_px: 0.0,
                            height_px: row_h_f32,
                            uv_rect: [0.0; 4],
                            alpha_cutoff: 0.0,
                            palette_row: 0,
                        });
                    }
                }
            }
        }
    }

    out
}

/// Builds snapped world-space [`CasterShadow2d`] quads for an RGBA8 [`SpriteShadowCaster2d`]
/// (`engine_render::shadow::caster_shadow` parity; ignores `sprite.sway_shear_x`).
#[must_use]
pub fn build_caster_shadow_2d(
    caster: &SpriteShadowCaster2d,
    settings: &ShadowSettings2d,
) -> CasterShadow2d {
    let s = &caster.sprite;
    build_caster_shadow_common_2d(
        s.pos_px.map(f64::from),
        s.size_px,
        s.uv_rect,
        s.tint[3],
        s.rotation_rad,
        s.flip_x,
        s.flip_y,
        s.effective_pivot_uv(),
        s.has_valid_draw_transform(),
        caster.tex_size_px,
        caster.opaque_bounds,
        &caster.caster,
        settings,
        0,
    )
}

/// Builds snapped world-space [`CasterShadow2d`] quads for a GPU-indexed [`IndexedShadowCaster2d`]
/// (`engine_render::shadow::caster_shadow` parity; ignores `sprite.sway_shear_x`).
#[must_use]
pub fn build_indexed_caster_shadow_2d(
    caster: &IndexedShadowCaster2d,
    settings: &ShadowSettings2d,
) -> CasterShadow2d {
    let s = &caster.sprite;
    build_caster_shadow_common_2d(
        s.pos_px.map(f64::from),
        s.size_px,
        s.uv_rect,
        s.tint[3],
        s.rotation_rad,
        s.flip_x,
        s.flip_y,
        s.effective_pivot_uv(),
        s.has_valid_draw_transform(),
        caster.tex_size_px,
        caster.opaque_bounds,
        &caster.caster,
        settings,
        s.palette_row,
    )
}

/// Alpha source for [`shadow_mask_cpu_2d`] reference rasterization.
#[derive(Debug, Clone, Copy)]
pub enum ShadowSource2d<'a> {
    /// Solid 1-art-texel contact-ellipse span (always covered inside quad bounds).
    Contact,
    /// RGBA8 texture (`width × height`) tested via `alpha / 255.0 > quad.alpha_cutoff`.
    Rgba8 {
        /// Texture width in texels.
        width: u32,
        /// Texture height in texels.
        height: u32,
        /// Tightly packed RGBA8 bytes (`width * height * 4`).
        rgba8: &'a [u8],
    },
    /// Indexed `R8` image + [`PaletteStrip2d`] tested via `strip.lookup(quad.palette_row, slot).a / 255.0 > quad.alpha_cutoff`.
    Indexed {
        /// Raw 8-bit index image.
        image: &'a IndexedImage2d,
        /// Multi-row RGBA8 palette strip.
        palette: &'a PaletteStrip2d,
    },
}

/// Pure-Rust CPU reference oracle for the `"shadow_mask_2d"` `R8Unorm` `Max`-blend pass
/// (`engine_render::shadow::shadow_mask_cpu` parity across all `zoom` and `scene_density` tiers).
#[must_use]
pub fn shadow_mask_cpu_2d(
    camera: &Camera2d,
    target_width: u32,
    target_height: u32,
    settings: &ShadowSettings2d,
    quads: &[(ShadowQuad2d, ShadowSource2d<'_>)],
) -> Vec<u8> {
    if target_width == 0 || target_height == 0 {
        return Vec::new();
    }
    let Some(pixel_count_u64) = u64::from(target_width).checked_mul(u64::from(target_height))
    else {
        return Vec::new();
    };
    let Ok(pixel_count) = usize::try_from(pixel_count_u64) else {
        return Vec::new();
    };
    let mut mask = vec![0u8; pixel_count];
    if !settings.is_active() || quads.is_empty() {
        return mask;
    }

    let cam_u = camera.to_uniform();
    let [ox, oy, inv_w, inv_h] = cam_u.origin_inv_size;
    if !inv_w.is_finite() || !inv_h.is_finite() || inv_w <= 0.0 || inv_h <= 0.0 {
        return mask;
    }
    #[allow(clippy::cast_precision_loss)]
    let (wf, hf) = (target_width as f32, target_height as f32);
    let eff_density_u32 = settings.effective_density();
    let eff_scene_zoom_u32 = settings.effective_scene_zoom();
    #[allow(clippy::cast_precision_loss)]
    let scene_zoom = eff_scene_zoom_u32 as f32;
    let density = i64::from(eff_density_u32);
    let density_f64 = f64::from(eff_density_u32);
    #[allow(clippy::cast_precision_loss)]
    let art_zoom = settings.art_zoom() as f32;

    for (q, source) in quads {
        if q.width_px <= 0.0
            || q.height_px <= 0.0
            || !q.origin_px[0].is_finite()
            || !q.origin_px[1].is_finite()
            || !q.width_px.is_finite()
            || !q.height_px.is_finite()
            || !q.shear_dx_px.is_finite()
            || !q.uv_rect.iter().all(|v| v.is_finite())
            || !q.alpha_cutoff.is_finite()
        {
            continue;
        }
        let pad_world = if matches!(source, ShadowSource2d::Contact) || density <= 1 {
            0.0
        } else {
            1.0 / art_zoom
        };
        // Camera-relative quad origin so world coordinates at +/- 1e8 preserve sub-texel precision
        // and never overflow `i32` on the GPU.
        let rel_ox = q.origin_px[0] - ox;
        let rel_oy = q.origin_px[1] - oy;
        let min_rx = rel_ox + q.shear_dx_px.min(0.0) - pad_world;
        let max_rx = rel_ox + q.width_px + q.shear_dx_px.max(0.0) + pad_world;
        let min_ry = rel_oy - pad_world;
        let max_ry = rel_oy + q.height_px + pad_world;

        let px0_f = (min_rx * inv_w * wf).floor().max(0.0);
        let px1_f = (max_rx * inv_w * wf).ceil().clamp(0.0, wf);
        let py0_f = (min_ry * inv_h * hf).floor().max(0.0);
        let py1_f = (max_ry * inv_h * hf).ceil().clamp(0.0, hf);
        if px1_f <= px0_f || py1_f <= py0_f {
            continue;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (px0, px1) = (
            (px0_f as u32).min(target_width),
            (px1_f as u32).min(target_width),
        );
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (py0, py1) = (
            (py0_f as u32).min(target_height),
            (py1_f as u32).min(target_height),
        );

        let rem_x =
            (f64::from(q.origin_px[0]) * f64::from(eff_scene_zoom_u32)).rem_euclid(density_f64);
        let rem_y =
            (f64::from(q.origin_px[1]) * f64::from(eff_scene_zoom_u32)).rem_euclid(density_f64);
        #[allow(clippy::cast_possible_truncation)]
        let (rem_xf, rem_yf) = (rem_x as f32, rem_y as f32);
        #[allow(clippy::cast_precision_loss)]
        let density_f = eff_density_u32 as f32;

        for py in py0..py1 {
            #[allow(clippy::cast_precision_loss)]
            let rel_wy = (((py as f32) + 0.5) / hf) / inv_h;
            let local_y = rel_wy - rel_oy;
            for px in px0..px1 {
                let Ok(m_idx) =
                    usize::try_from(u64::from(py) * u64::from(target_width) + u64::from(px))
                else {
                    continue;
                };
                if mask[m_idx] == 255 {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let rel_wx = (((px as f32) + 0.5) / wf) / inv_w;
                let local_x = rel_wx - rel_ox;

                let hit = match *source {
                    ShadowSource2d::Contact => {
                        local_x >= 0.0
                            && local_x < q.width_px
                            && local_y >= 0.0
                            && local_y < q.height_px
                    }
                    ShadowSource2d::Rgba8 {
                        width: tw,
                        height: th,
                        rgba8,
                    } => {
                        if tw == 0 || th == 0 {
                            false
                        } else {
                            #[allow(clippy::cast_possible_truncation)]
                            let wt_rel_x = (local_x * scene_zoom + rem_xf).floor() as i64;
                            #[allow(clippy::cast_possible_truncation)]
                            let wt_rel_y = (local_y * scene_zoom + rem_yf).floor() as i64;
                            let art_rel_x = wt_rel_x.div_euclid(density);
                            let art_rel_y = wt_rel_y.div_euclid(density);
                            #[allow(clippy::cast_precision_loss)]
                            let lc_x = ((art_rel_x as f32) + 0.5 - rem_xf / density_f) / art_zoom;
                            #[allow(clippy::cast_precision_loss)]
                            let lc_y = ((art_rel_y as f32) + 0.5 - rem_yf / density_f) / art_zoom;
                            let v = lc_y / q.height_px.max(1e-4);
                            let u = (lc_x - q.shear_dx_px * v) / q.width_px.max(1e-4);
                            if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                                false
                            } else {
                                let su = q.uv_rect[0] + (q.uv_rect[2] - q.uv_rect[0]) * u;
                                let sv = q.uv_rect[1] + (q.uv_rect[3] - q.uv_rect[1]) * v;
                                #[allow(
                                    clippy::cast_precision_loss,
                                    clippy::cast_possible_truncation
                                )]
                                let tx =
                                    ((su * (tw as f32)).floor() as i64).clamp(0, i64::from(tw) - 1);
                                #[allow(
                                    clippy::cast_precision_loss,
                                    clippy::cast_possible_truncation
                                )]
                                let ty =
                                    ((sv * (th as f32)).floor() as i64).clamp(0, i64::from(th) - 1);
                                let byte_idx = usize::try_from(
                                    (u64::try_from(ty).unwrap_or(0) * u64::from(tw)
                                        + u64::try_from(tx).unwrap_or(0))
                                        * 4,
                                )
                                .ok();
                                byte_idx.is_some_and(|bi| {
                                    bi + 3 < rgba8.len()
                                        && (f32::from(rgba8[bi + 3]) / 255.0) > q.alpha_cutoff
                                })
                            }
                        }
                    }
                    ShadowSource2d::Indexed { image, palette } => {
                        if image.width == 0 || image.height == 0 {
                            false
                        } else {
                            #[allow(clippy::cast_possible_truncation)]
                            let wt_rel_x = (local_x * scene_zoom + rem_xf).floor() as i64;
                            #[allow(clippy::cast_possible_truncation)]
                            let wt_rel_y = (local_y * scene_zoom + rem_yf).floor() as i64;
                            let art_rel_x = wt_rel_x.div_euclid(density);
                            let art_rel_y = wt_rel_y.div_euclid(density);
                            #[allow(clippy::cast_precision_loss)]
                            let lc_x = ((art_rel_x as f32) + 0.5 - rem_xf / density_f) / art_zoom;
                            #[allow(clippy::cast_precision_loss)]
                            let lc_y = ((art_rel_y as f32) + 0.5 - rem_yf / density_f) / art_zoom;
                            let v = lc_y / q.height_px.max(1e-4);
                            let u = (lc_x - q.shear_dx_px * v) / q.width_px.max(1e-4);
                            if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                                false
                            } else {
                                let su = q.uv_rect[0] + (q.uv_rect[2] - q.uv_rect[0]) * u;
                                let sv = q.uv_rect[1] + (q.uv_rect[3] - q.uv_rect[1]) * v;
                                #[allow(
                                    clippy::cast_precision_loss,
                                    clippy::cast_possible_truncation
                                )]
                                let tx = ((su * (image.width as f32)).floor() as i64)
                                    .clamp(0, i64::from(image.width) - 1);
                                #[allow(
                                    clippy::cast_precision_loss,
                                    clippy::cast_possible_truncation
                                )]
                                let ty = ((sv * (image.height as f32)).floor() as i64)
                                    .clamp(0, i64::from(image.height) - 1);
                                let tex_idx = usize::try_from(
                                    u64::try_from(ty).unwrap_or(0) * u64::from(image.width)
                                        + u64::try_from(tx).unwrap_or(0),
                                )
                                .ok();
                                tex_idx.is_some_and(|ti| {
                                    ti < image.indices.len()
                                        && palette
                                            .lookup(u32::from(q.palette_row), image.indices[ti])
                                            .is_some_and(|c| {
                                                (f32::from(c[3]) / 255.0) > q.alpha_cutoff
                                            })
                                })
                            }
                        }
                    }
                };
                if hit {
                    mask[m_idx] = 255;
                }
            }
        }
    }
    mask
}

/// Pure-Rust CPU reference oracle for resolving `mask_r8` over `canvas_rgba8` with straight-alpha
/// `(color_rgb, opacity * (m / 255.0))` (`engine_render::shadow` resolve parity).
pub fn shadow_resolve_cpu_2d(canvas_rgba8: &mut [u8], mask_r8: &[u8], settings: &ShadowSettings2d) {
    if !settings.is_active() {
        return;
    }
    let op = settings.opacity.clamp(0.0, 1.0);
    if op <= 0.0 {
        return;
    }
    let sr = settings.color_rgb[0].clamp(0.0, 1.0);
    let sg = settings.color_rgb[1].clamp(0.0, 1.0);
    let sb = settings.color_rgb[2].clamp(0.0, 1.0);
    let quant_u8 = |v: f32| -> u8 {
        if !v.is_finite() {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (v.clamp(0.0, 1.0) * 255.0).round() as u8
        }
    };
    let n = mask_r8.len().min(canvas_rgba8.len() / 4);
    for (i, &m) in mask_r8[..n].iter().enumerate() {
        if m == 0 {
            continue;
        }
        let sa = op * (f32::from(m) / 255.0);
        let inv = 1.0 - sa;
        let di = i * 4;
        let dr = f32::from(canvas_rgba8[di]) / 255.0;
        let dg = f32::from(canvas_rgba8[di + 1]) / 255.0;
        let db = f32::from(canvas_rgba8[di + 2]) / 255.0;
        let da = f32::from(canvas_rgba8[di + 3]) / 255.0;
        canvas_rgba8[di] = quant_u8(sr * sa + dr * inv);
        canvas_rgba8[di + 1] = quant_u8(sg * sa + dg * inv);
        canvas_rgba8[di + 2] = quant_u8(sb * sa + db * inv);
        canvas_rgba8[di + 3] = quant_u8(sa + da * inv);
    }
}

/// Untextured 1-art-texel contact-ellipse span shader (`R8Unorm`, `BlendComponent::MAX`).
pub const SHADOW_CONTACT_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

struct ShadowGridUniform {
    scene_zoom_art_zoom_density_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(0) @binding(1) var<uniform> shadow_grid: ShadowGridUniform;

struct ShadowInstIn {
    @location(0) origin_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) shear_cutoff_row: vec4<f32>,
    @location(3) tex_meta: vec4<u32>,
    @location(4) origin_rem: vec4<f32>,
};

struct ContactVsOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_contact(@builtin(vertex_index) vid: u32, inst: ShadowInstIn) -> ContactVsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let rel_px = (inst.origin_size.xy - camera.origin_inv_size.xy) + corner * inst.origin_size.zw + vec2<f32>(inst.origin_rem.w * 0.0, shadow_grid.scene_zoom_art_zoom_density_pad.w * 0.0);
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;
    var out: ContactVsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    return out;
}

@fragment
fn fs_contact(_in: ContactVsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// WebGL2 (`GLSL ES 3.00`) and WebGPU portable RGBA8 cast-silhouette shadow mask shader (`R8Unorm`,
/// `BlendComponent::MAX`). Evaluates top-down `world_px` interpolated from `vs_shadow` so WebGL2
/// and WebGPU produce identical art-texel (`div_euclid(wt, density)`) silhouettes without
/// `gl_FragCoord.y` orientation differences.
pub const SHADOW_MASK_BOUNDED_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

struct ShadowGridUniform {
    scene_zoom_art_zoom_density_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(0) @binding(1) var<uniform> shadow_grid: ShadowGridUniform;
@group(1) @binding(0) var sprite_tex: texture_2d<f32>;
@group(1) @binding(1) var sprite_samp: sampler;

struct ShadowInstIn {
    @location(0) origin_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) shear_cutoff_row: vec4<f32>,
    @location(3) tex_meta: vec4<u32>,
    @location(4) origin_rem: vec4<f32>,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) origin_rem: vec2<f32>,
    @location(2) geom: vec3<f32>,
    @location(3) uv_rect: vec4<f32>,
    @location(4) cutoff: f32,
};

fn shadow_div_euclid_1(a: i32, d: i32) -> i32 {
    let q = a / d;
    if (a - q * d < 0) {
        return q - 1;
    }
    return q;
}

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, inst: ShadowInstIn) -> ShadowVsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let pad = shadow_grid.scene_zoom_art_zoom_density_pad.w;
    let shear_dx = inst.shear_cutoff_row.x;
    let off_min = vec2<f32>(min(0.0, shear_dx) - pad, -pad);
    let off_max = vec2<f32>(inst.origin_size.z + max(0.0, shear_dx) + pad, inst.origin_size.w + pad);
    let local_px = mix(off_min, off_max, corner);
    let rel_px = (inst.origin_size.xy - camera.origin_inv_size.xy) + local_px;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    var out: ShadowVsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_px = local_px;
    out.origin_rem = inst.origin_rem.xy;
    out.geom = vec3<f32>(inst.origin_size.z, shear_dx, inst.origin_size.w);
    out.uv_rect = inst.uv_rect;
    out.cutoff = inst.shear_cutoff_row.y;
    return out;
}

@fragment
fn fs_shadow(in: ShadowVsOut) -> @location(0) vec4<f32> {
    let scene_zoom = max(shadow_grid.scene_zoom_art_zoom_density_pad.x, 1.0);
    let art_zoom = max(shadow_grid.scene_zoom_art_zoom_density_pad.y, 1.0);
    let density_f = max(round(shadow_grid.scene_zoom_art_zoom_density_pad.z), 1.0);
    let density = max(i32(density_f), 1);
    let wt_rel = vec2<i32>(floor(in.local_px * scene_zoom + in.origin_rem));
    let art_rel = vec2<i32>(shadow_div_euclid_1(wt_rel.x, density), shadow_div_euclid_1(wt_rel.y, density));
    let local_center = (vec2<f32>(art_rel) + vec2<f32>(0.5) - in.origin_rem / density_f) / art_zoom;
    let v = local_center.y / max(in.geom.z, 0.0001);
    let u = (local_center.x - in.geom.y * v) / max(in.geom.x, 0.0001);
    let inside = u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0;
    let uv = mix(in.uv_rect.xy, in.uv_rect.zw, clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0)));
    let tex_dim = vec2<f32>(max(textureDimensions(sprite_tex), vec2<u32>(1u)));
    let coord = clamp(floor(uv * tex_dim), vec2<f32>(0.0), tex_dim - vec2<f32>(1.0));
    let snapped_uv = (coord + vec2<f32>(0.5)) / tex_dim;
    let a = textureSampleLevel(sprite_tex, sprite_samp, snapped_uv, 0.0).a;
    if (!inside || a <= in.cutoff) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// `Tier3NativeModern` (`NativeBindingArray`) RGBA8 cast-silhouette shadow mask shader.
pub const SHADOW_MASK_BINDING_ARRAY_2D_WGSL: &str = r#"
enable wgpu_binding_array;

struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

struct ShadowGridUniform {
    scene_zoom_art_zoom_density_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(0) @binding(1) var<uniform> shadow_grid: ShadowGridUniform;
@group(1) @binding(0) var sprite_textures: binding_array<texture_2d<f32>, 32>;
@group(1) @binding(1) var sprite_samp: sampler;

struct ShadowInstIn {
    @location(0) origin_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) shear_cutoff_row: vec4<f32>,
    @location(3) tex_meta: vec4<u32>,
    @location(4) origin_rem: vec4<f32>,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) origin_rem: vec2<f32>,
    @location(2) geom: vec3<f32>,
    @location(3) uv_rect: vec4<f32>,
    @location(4) cutoff: f32,
    @location(5) @interpolate(flat) tex_index: u32,
};

fn shadow_div_euclid_1(a: i32, d: i32) -> i32 {
    let q = a / d;
    if (a - q * d < 0) {
        return q - 1;
    }
    return q;
}

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, inst: ShadowInstIn) -> ShadowVsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let pad = shadow_grid.scene_zoom_art_zoom_density_pad.w;
    let shear_dx = inst.shear_cutoff_row.x;
    let off_min = vec2<f32>(min(0.0, shear_dx) - pad, -pad);
    let off_max = vec2<f32>(inst.origin_size.z + max(0.0, shear_dx) + pad, inst.origin_size.w + pad);
    let local_px = mix(off_min, off_max, corner);
    let rel_px = (inst.origin_size.xy - camera.origin_inv_size.xy) + local_px;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    var out: ShadowVsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_px = local_px;
    out.origin_rem = inst.origin_rem.xy;
    out.geom = vec3<f32>(inst.origin_size.z, shear_dx, inst.origin_size.w);
    out.uv_rect = inst.uv_rect;
    out.cutoff = inst.shear_cutoff_row.y;
    out.tex_index = inst.tex_meta.x;
    return out;
}

@fragment
fn fs_shadow(in: ShadowVsOut) -> @location(0) vec4<f32> {
    let scene_zoom = max(shadow_grid.scene_zoom_art_zoom_density_pad.x, 1.0);
    let art_zoom = max(shadow_grid.scene_zoom_art_zoom_density_pad.y, 1.0);
    let density_f = max(round(shadow_grid.scene_zoom_art_zoom_density_pad.z), 1.0);
    let density = max(i32(density_f), 1);
    let wt_rel = vec2<i32>(floor(in.local_px * scene_zoom + in.origin_rem));
    let art_rel = vec2<i32>(shadow_div_euclid_1(wt_rel.x, density), shadow_div_euclid_1(wt_rel.y, density));
    let local_center = (vec2<f32>(art_rel) + vec2<f32>(0.5) - in.origin_rem / density_f) / art_zoom;
    let v = local_center.y / max(in.geom.z, 0.0001);
    let u = (local_center.x - in.geom.y * v) / max(in.geom.x, 0.0001);
    let inside = u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0;
    let uv = mix(in.uv_rect.xy, in.uv_rect.zw, clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0)));
    let tex_dim = vec2<f32>(max(textureDimensions(sprite_textures[in.tex_index]), vec2<u32>(1u)));
    let coord = clamp(floor(uv * tex_dim), vec2<f32>(0.0), tex_dim - vec2<f32>(1.0));
    let snapped_uv = (coord + vec2<f32>(0.5)) / tex_dim;
    let a = textureSampleLevel(sprite_textures[in.tex_index], sprite_samp, snapped_uv, 0.0).a;
    if (!inside || a <= in.cutoff) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// WebGL2 (`GLSL ES 3.00`) and WebGPU portable GPU-indexed (`R8Unorm` + `PaletteStrip2d`)
/// cast-silhouette shadow mask shader.
pub const SHADOW_MASK_INDEXED_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

struct ShadowGridUniform {
    scene_zoom_art_zoom_density_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(0) @binding(1) var<uniform> shadow_grid: ShadowGridUniform;
@group(1) @binding(0) var index_tex: texture_2d<f32>;
@group(1) @binding(1) var index_samp: sampler;
@group(1) @binding(2) var palette_tex: texture_2d<f32>;

struct ShadowInstIn {
    @location(0) origin_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) shear_cutoff_row: vec4<f32>,
    @location(3) tex_meta: vec4<u32>,
    @location(4) origin_rem: vec4<f32>,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) origin_rem: vec2<f32>,
    @location(2) geom: vec3<f32>,
    @location(3) uv_rect: vec4<f32>,
    @location(4) cutoff_row: vec2<f32>,
};

fn shadow_div_euclid_1(a: i32, d: i32) -> i32 {
    let q = a / d;
    if (a - q * d < 0) {
        return q - 1;
    }
    return q;
}

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, inst: ShadowInstIn) -> ShadowVsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let pad = shadow_grid.scene_zoom_art_zoom_density_pad.w;
    let shear_dx = inst.shear_cutoff_row.x;
    let off_min = vec2<f32>(min(0.0, shear_dx) - pad, -pad);
    let off_max = vec2<f32>(inst.origin_size.z + max(0.0, shear_dx) + pad, inst.origin_size.w + pad);
    let local_px = mix(off_min, off_max, corner);
    let rel_px = (inst.origin_size.xy - camera.origin_inv_size.xy) + local_px;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    var out: ShadowVsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_px = local_px;
    out.origin_rem = inst.origin_rem.xy;
    out.geom = vec3<f32>(inst.origin_size.z, shear_dx, inst.origin_size.w);
    out.uv_rect = inst.uv_rect;
    out.cutoff_row = inst.shear_cutoff_row.yz;
    return out;
}

@fragment
fn fs_shadow(in: ShadowVsOut) -> @location(0) vec4<f32> {
    let scene_zoom = max(shadow_grid.scene_zoom_art_zoom_density_pad.x, 1.0);
    let art_zoom = max(shadow_grid.scene_zoom_art_zoom_density_pad.y, 1.0);
    let density_f = max(round(shadow_grid.scene_zoom_art_zoom_density_pad.z), 1.0);
    let density = max(i32(density_f), 1);
    let wt_rel = vec2<i32>(floor(in.local_px * scene_zoom + in.origin_rem));
    let art_rel = vec2<i32>(shadow_div_euclid_1(wt_rel.x, density), shadow_div_euclid_1(wt_rel.y, density));
    let local_center = (vec2<f32>(art_rel) + vec2<f32>(0.5) - in.origin_rem / density_f) / art_zoom;
    let v = local_center.y / max(in.geom.z, 0.0001);
    let u = (local_center.x - in.geom.y * v) / max(in.geom.x, 0.0001);
    let inside = u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0;
    let uv = mix(in.uv_rect.xy, in.uv_rect.zw, clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0)));
    let tex_dim = vec2<f32>(max(textureDimensions(index_tex), vec2<u32>(1u)));
    let coord = clamp(floor(uv * tex_dim), vec2<f32>(0.0), tex_dim - vec2<f32>(1.0));
    let snapped_uv = (coord + vec2<f32>(0.5)) / tex_dim;
    let raw_r = textureSampleLevel(index_tex, index_samp, snapped_uv, 0.0).r;
    let pal_size = vec2<i32>(textureDimensions(palette_tex));
    let slot = clamp(i32(round(raw_r * 255.0)), 0, pal_size.x - 1);
    let row = clamp(i32(round(in.cutoff_row.y)), 0, pal_size.y - 1);
    let a = textureLoad(palette_tex, vec2<i32>(slot, row), 0).a;
    if (!inside || a <= in.cutoff_row.x) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// WebGL2 (`GLSL ES 3.00`) and WebGPU portable fullscreen shadow-mask resolve shader
/// (drawn inside `"sprites_2d"` between receiver layers and caster layers; uses top-down `in.uv`
/// rather than `gl_FragCoord.xy` so WebGL2 and WebGPU match bit-for-bit).
pub const SHADOW_RESOLVE_2D_WGSL: &str = r#"
struct ShadowResolveUniform {
    color_opacity: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_resolve: ShadowResolveUniform;
@group(0) @binding(1) var shadow_mask_tex: texture_2d<f32>;

struct ResolveVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_resolve(@builtin(vertex_index) vid: u32) -> ResolveVsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(3.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let p = pos[vid];
    var out: ResolveVsOut;
    out.clip_pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_resolve(in: ResolveVsOut) -> @location(0) vec4<f32> {
    let dim = vec2<i32>(max(textureDimensions(shadow_mask_tex), vec2<u32>(1u)));
    let coord = clamp(
        vec2<i32>(floor(in.uv * vec2<f32>(dim))),
        vec2<i32>(0),
        dim - vec2<i32>(1),
    );
    let m = textureLoad(shadow_mask_tex, coord, 0).r;
    if (m <= 0.0) {
        discard;
    }
    return vec4<f32>(shadow_resolve.color_opacity.rgb, shadow_resolve.color_opacity.a * m);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ShadowGridUniformGpu {
    pub(crate) scene_zoom_art_zoom_density_pad: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ShadowResolveUniformGpu {
    pub(crate) color_opacity: [f32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ShadowQuadGpu {
    pub(crate) origin_size: [f32; 4],
    pub(crate) uv_rect: [f32; 4],
    pub(crate) shear_cutoff_row: [f32; 4],
    pub(crate) tex_meta: [u32; 4],
    pub(crate) origin_rem: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ShadowQuadGpu>() == 80);
};

impl ShadowQuadGpu {
    pub(crate) fn from_quad_with_anchor(
        q: &ShadowQuad2d,
        anchor_world_px: [f64; 2],
        tex_index: u32,
        eff_scene_zoom: u32,
        eff_density: u32,
    ) -> Self {
        let z = f64::from(eff_scene_zoom.max(1));
        let d = f64::from(eff_density.max(1));
        let anchor_rem_x = (anchor_world_px[0] * z).rem_euclid(d);
        let anchor_rem_y = (anchor_world_px[1] * z).rem_euclid(d);
        let rem_x = ((f64::from(q.origin_px[0]) * z).rem_euclid(d) + anchor_rem_x).rem_euclid(d);
        let rem_y = ((f64::from(q.origin_px[1]) * z).rem_euclid(d) + anchor_rem_y).rem_euclid(d);
        #[allow(clippy::cast_possible_truncation)]
        let (rx, ry) = (rem_x as f32, rem_y as f32);
        Self {
            origin_size: [q.origin_px[0], q.origin_px[1], q.width_px, q.height_px],
            uv_rect: q.uv_rect,
            shear_cutoff_row: [q.shear_dx_px, q.alpha_cutoff, f32::from(q.palette_row), 0.0],
            tex_meta: [tex_index, 0, 0, 0],
            origin_rem: [rx, ry, 0.0, 0.0],
        }
    }

    #[allow(dead_code)]
    pub(crate) fn from_quad(
        q: &ShadowQuad2d,
        tex_index: u32,
        eff_scene_zoom: u32,
        eff_density: u32,
    ) -> Self {
        Self::from_quad_with_anchor(q, [0.0, 0.0], tex_index, eff_scene_zoom, eff_density)
    }
}

pub(crate) fn shadow_quad_instance_layout() -> VertexBufferLayout {
    VertexBufferLayout {
        array_stride: 80,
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
                format: VertexFormat::Uint32x4,
            },
            VertexAttribute {
                offset: 64,
                shader_location: 4,
                format: VertexFormat::Float32x4,
            },
        ],
    }
}

pub(crate) struct Shadow2dGpuResources {
    pub(crate) mask_tex: TextureHandle,
    pub(crate) ring: DynamicBufferRing,
    pub(crate) cam_ubo: BufferHandle,
    pub(crate) grid_ubo: BufferHandle,
    pub(crate) resolve_ubo: BufferHandle,
    pub(crate) pass_bgl: BindGroupLayoutHandle,
    pub(crate) pass_bg: BindGroupHandle,
    pub(crate) resolve_bgl: BindGroupLayoutHandle,
    pub(crate) resolve_bg: BindGroupHandle,
    pub(crate) contact_shader: ShaderHandle,
    pub(crate) contact_pipe: RenderPipelineHandle,
    pub(crate) rgba_shader: ShaderHandle,
    pub(crate) rgba_pipe: RenderPipelineHandle,
    pub(crate) indexed_pipe: Option<(ShaderHandle, RenderPipelineHandle)>,
    pub(crate) resolve_shader: ShaderHandle,
    pub(crate) resolve_pipe: RenderPipelineHandle,
    pub(crate) resolve_stencil_passthrough_pipe: Option<RenderPipelineHandle>,
}

impl Shadow2dGpuResources {
    const MAX_BLEND: BlendMode = BlendMode::Custom(BlendState {
        color: BlendComponent::MAX,
        alpha: BlendComponent::MAX,
    });

    pub(crate) fn new(
        gpu: &mut GpuDevice,
        width: u32,
        height: u32,
        table_mode: ResourceTableMode,
        table_bgl: BindGroupLayoutHandle,
        camera_ubo: BufferHandle,
        max_sprites_per_frame: u32,
    ) -> Result<Self, GpuError> {
        let mask_tex = gpu.create_texture(&TextureDesc {
            label: "renderer2d_shadow_mask_r8".to_owned(),
            width: width.max(1),
            height: height.max(1),
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;

        let _ = max_sprites_per_frame;
        let ring_bytes = u64::from(MAX_SHADOW_QUADS_2D) * 80 + 512;
        let ring = match DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "renderer2d_shadow_quad_ring".to_owned(),
                bytes_per_frame: ring_bytes,
                frames_in_flight: 2,
                usage: BufferUsage::VERTEX,
            },
        ) {
            Ok(r) => r,
            Err(e) => {
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let _ = camera_ubo;
        let cam_ubo = match gpu.create_buffer(&BufferDesc {
            label: "renderer2d_shadow_cam_ubo".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        }) {
            Ok(b) => b,
            Err(e) => {
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let grid_ubo = match gpu.create_buffer(&BufferDesc {
            label: "renderer2d_shadow_grid_ubo".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        }) {
            Ok(b) => b,
            Err(e) => {
                let _ = gpu.destroy_buffer(cam_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let resolve_ubo = match gpu.create_buffer(&BufferDesc {
            label: "renderer2d_shadow_resolve_ubo".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        }) {
            Ok(b) => b,
            Err(e) => {
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = gpu.destroy_buffer(cam_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let pass_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "renderer2d_shadow_pass_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
            ],
        }) {
            Ok(l) => l,
            Err(e) => {
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = gpu.destroy_buffer(cam_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let pass_bg = match gpu.create_bind_group(&BindGroupDesc {
            label: "renderer2d_shadow_pass_bg".to_owned(),
            layout: pass_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: cam_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: grid_ubo,
                        offset: 0,
                        size: None,
                    },
                },
            ],
        }) {
            Ok(bg) => bg,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = gpu.destroy_buffer(cam_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let resolve_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "renderer2d_shadow_resolve_bgl".to_owned(),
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
            ],
        }) {
            Ok(l) => l,
            Err(e) => {
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let resolve_bg = match Self::build_resolve_bg(gpu, resolve_bgl, resolve_ubo, mask_tex) {
            Ok(bg) => bg,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(resolve_bgl);
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let contact_shader = match gpu.create_shader(&ShaderDesc {
            label: "renderer2d_shadow_contact_wgsl".to_owned(),
            wgsl: SHADOW_CONTACT_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.destroy_bind_group(resolve_bg);
                let _ = gpu.destroy_bind_group_layout(resolve_bgl);
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let contact_pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_shadow_contact_pipe".to_owned(),
            shader: contact_shader,
            vertex_entry: "vs_contact".to_owned(),
            fragment_entry: Some("fs_contact".to_owned()),
            bind_group_layouts: vec![pass_bgl],
            vertex_buffers: vec![shadow_quad_instance_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Self::MAX_BLEND,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(contact_shader);
                let _ = gpu.destroy_bind_group(resolve_bg);
                let _ = gpu.destroy_bind_group_layout(resolve_bgl);
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let rgba_wgsl = match table_mode {
            ResourceTableMode::NativeBindingArray => SHADOW_MASK_BINDING_ARRAY_2D_WGSL,
            _ => SHADOW_MASK_BOUNDED_2D_WGSL,
        };
        let rgba_shader = match gpu.create_shader(&ShaderDesc {
            label: "renderer2d_shadow_mask_rgba_wgsl".to_owned(),
            wgsl: rgba_wgsl.to_owned(),
        }) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(contact_pipe);
                let _ = gpu.destroy_shader(contact_shader);
                let _ = gpu.destroy_bind_group(resolve_bg);
                let _ = gpu.destroy_bind_group_layout(resolve_bgl);
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let rgba_pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_shadow_mask_rgba_pipe".to_owned(),
            shader: rgba_shader,
            vertex_entry: "vs_shadow".to_owned(),
            fragment_entry: Some("fs_shadow".to_owned()),
            bind_group_layouts: vec![pass_bgl, table_bgl],
            vertex_buffers: vec![shadow_quad_instance_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Self::MAX_BLEND,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(rgba_shader);
                let _ = gpu.destroy_render_pipeline(contact_pipe);
                let _ = gpu.destroy_shader(contact_shader);
                let _ = gpu.destroy_bind_group(resolve_bg);
                let _ = gpu.destroy_bind_group_layout(resolve_bgl);
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let resolve_shader = match gpu.create_shader(&ShaderDesc {
            label: "renderer2d_shadow_resolve_wgsl".to_owned(),
            wgsl: SHADOW_RESOLVE_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.destroy_render_pipeline(rgba_pipe);
                let _ = gpu.destroy_shader(rgba_shader);
                let _ = gpu.destroy_render_pipeline(contact_pipe);
                let _ = gpu.destroy_shader(contact_shader);
                let _ = gpu.destroy_bind_group(resolve_bg);
                let _ = gpu.destroy_bind_group_layout(resolve_bgl);
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        let resolve_pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_shadow_resolve_pipe".to_owned(),
            shader: resolve_shader,
            vertex_entry: "vs_resolve".to_owned(),
            fragment_entry: Some("fs_resolve".to_owned()),
            bind_group_layouts: vec![resolve_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(resolve_shader);
                let _ = gpu.destroy_render_pipeline(rgba_pipe);
                let _ = gpu.destroy_shader(rgba_shader);
                let _ = gpu.destroy_render_pipeline(contact_pipe);
                let _ = gpu.destroy_shader(contact_shader);
                let _ = gpu.destroy_bind_group(resolve_bg);
                let _ = gpu.destroy_bind_group_layout(resolve_bgl);
                let _ = gpu.destroy_bind_group(pass_bg);
                let _ = gpu.destroy_bind_group_layout(pass_bgl);
                let _ = gpu.destroy_buffer(resolve_ubo);
                let _ = gpu.destroy_buffer(grid_ubo);
                let _ = ring.destroy(gpu);
                let _ = gpu.destroy_texture(mask_tex);
                return Err(e);
            }
        };

        Ok(Self {
            mask_tex,
            ring,
            cam_ubo,
            grid_ubo,
            resolve_ubo,
            pass_bgl,
            pass_bg,
            resolve_bgl,
            resolve_bg,
            contact_shader,
            contact_pipe,
            rgba_shader,
            rgba_pipe,
            indexed_pipe: None,
            resolve_shader,
            resolve_pipe,
            resolve_stencil_passthrough_pipe: None,
        })
    }

    fn build_resolve_bg(
        gpu: &mut GpuDevice,
        resolve_bgl: BindGroupLayoutHandle,
        resolve_ubo: BufferHandle,
        mask_tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        gpu.create_bind_group(&BindGroupDesc {
            label: "renderer2d_shadow_resolve_bg".to_owned(),
            layout: resolve_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: resolve_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(mask_tex),
                },
            ],
        })
    }

    pub(crate) fn ensure_indexed_pipe(
        &mut self,
        gpu: &mut GpuDevice,
        indexed_bgl: BindGroupLayoutHandle,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some((_, pipe)) = self.indexed_pipe {
            return Ok(pipe);
        }
        let shader = gpu.create_shader(&ShaderDesc {
            label: "renderer2d_shadow_mask_indexed_wgsl".to_owned(),
            wgsl: SHADOW_MASK_INDEXED_2D_WGSL.to_owned(),
        })?;
        let pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_shadow_mask_indexed_pipe".to_owned(),
            shader,
            vertex_entry: "vs_shadow".to_owned(),
            fragment_entry: Some("fs_shadow".to_owned()),
            bind_group_layouts: vec![self.pass_bgl, indexed_bgl],
            vertex_buffers: vec![shadow_quad_instance_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Self::MAX_BLEND,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(shader);
                return Err(e);
            }
        };
        self.indexed_pipe = Some((shader, pipe));
        Ok(pipe)
    }

    pub(crate) fn ensure_resolve_stencil_passthrough(
        &mut self,
        gpu: &mut GpuDevice,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(p) = self.resolve_stencil_passthrough_pipe {
            return Ok(p);
        }
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "renderer2d_shadow_resolve_stencil_passthrough_pipe".to_owned(),
            shader: self.resolve_shader,
            vertex_entry: "vs_resolve".to_owned(),
            fragment_entry: Some("fs_resolve".to_owned()),
            bind_group_layouts: vec![self.resolve_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: TextureFormat::Depth24PlusStencil8,
                depth_write: false,
                depth_compare: CompareOp::Always,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.resolve_stencil_passthrough_pipe = Some(pipe);
        Ok(pipe)
    }

    pub(crate) fn resize(
        &mut self,
        gpu: &mut GpuDevice,
        new_w: u32,
        new_h: u32,
    ) -> Result<(), GpuError> {
        let new_tex = gpu.create_texture(&TextureDesc {
            label: "renderer2d_shadow_mask_r8".to_owned(),
            width: new_w.max(1),
            height: new_h.max(1),
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        let new_bg = match Self::build_resolve_bg(gpu, self.resolve_bgl, self.resolve_ubo, new_tex)
        {
            Ok(bg) => bg,
            Err(e) => {
                let _ = gpu.destroy_texture(new_tex);
                return Err(e);
            }
        };
        let old_bg = std::mem::replace(&mut self.resolve_bg, new_bg);
        let old_tex = std::mem::replace(&mut self.mask_tex, new_tex);
        gpu.destroy_bind_group(old_bg)?;
        gpu.destroy_texture(old_tex)?;
        Ok(())
    }

    pub(crate) fn destroy(self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some(p) = self.resolve_stencil_passthrough_pipe {
            gpu.destroy_render_pipeline(p)?;
        }
        gpu.destroy_render_pipeline(self.resolve_pipe)?;
        gpu.destroy_shader(self.resolve_shader)?;
        if let Some((sh, p)) = self.indexed_pipe {
            gpu.destroy_render_pipeline(p)?;
            gpu.destroy_shader(sh)?;
        }
        gpu.destroy_render_pipeline(self.rgba_pipe)?;
        gpu.destroy_shader(self.rgba_shader)?;
        gpu.destroy_render_pipeline(self.contact_pipe)?;
        gpu.destroy_shader(self.contact_shader)?;
        gpu.destroy_bind_group(self.resolve_bg)?;
        gpu.destroy_bind_group_layout(self.resolve_bgl)?;
        gpu.destroy_bind_group(self.pass_bg)?;
        gpu.destroy_bind_group_layout(self.pass_bgl)?;
        gpu.destroy_buffer(self.resolve_ubo)?;
        gpu.destroy_buffer(self.grid_ubo)?;
        gpu.destroy_buffer(self.cam_ubo)?;
        self.ring.destroy(gpu)?;
        gpu.destroy_texture(self.mask_tex)?;
        Ok(())
    }
}

/// Standalone camera-relative 1-art-texel contact-ellipse span shader (`R8Unorm`, `BlendComponent::MAX`,
/// `ShaderTier::WebGl2Compat` GLSL ES 3.00 clean, `+100 km` `0-LSB` invariant).
pub const SHADOW_CONTACT_STANDALONE_2D_WGSL: &str = r#"
struct ShadowStandaloneUniform {
    target_texels_pad: vec4<f32>,
    zoom_density_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_u: ShadowStandaloneUniform;

struct ShadowInstIn {
    @location(0) origin_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) shear_cutoff_row: vec4<f32>,
    @location(3) tex_meta: vec4<u32>,
    @location(4) origin_rem: vec4<f32>,
};

struct ContactVsOut {
    @builtin(position) clip_pos: vec4<f32>,
};

@vertex
fn vs_contact_standalone(@builtin(vertex_index) vid: u32, inst: ShadowInstIn) -> ContactVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid % 6u];
    let cam_px = inst.origin_size.xy + c * inst.origin_size.zw + vec2<f32>(inst.uv_rect.x * 0.0, inst.shear_cutoff_row.x * 0.0 + f32(inst.tex_meta.x) * 0.0 + inst.origin_rem.x * 0.0);
    let scene_zoom = max(shadow_u.zoom_density_pad.x, 1.0);
    let texel = cam_px * scene_zoom;
    let tgt = max(shadow_u.target_texels_pad.xy, vec2<f32>(1.0, 1.0));
    var out: ContactVsOut;
    out.clip_pos = vec4<f32>(
        (texel.x / tgt.x) * 2.0 - 1.0,
        1.0 - (texel.y / tgt.y) * 2.0,
        0.0,
        1.0,
    );
    return out;
}

@fragment
fn fs_contact_standalone(_in: ContactVsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// Standalone camera-relative RGBA8 cast-silhouette shadow mask shader (`R8Unorm`, `BlendComponent::MAX`,
/// `ShaderTier::WebGl2Compat` GLSL ES 3.00 clean, zero samplers via `textureLoad`).
pub const SHADOW_MASK_STANDALONE_RGBA_2D_WGSL: &str = r#"
struct ShadowStandaloneUniform {
    target_texels_pad: vec4<f32>,
    zoom_density_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_u: ShadowStandaloneUniform;
@group(1) @binding(0) var sprite_tex: texture_2d<f32>;

struct ShadowInstIn {
    @location(0) origin_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) shear_cutoff_row: vec4<f32>,
    @location(3) tex_meta: vec4<u32>,
    @location(4) origin_rem: vec4<f32>,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) origin_rem: vec2<f32>,
    @location(2) geom: vec3<f32>,
    @location(3) uv_rect: vec4<f32>,
    @location(4) cutoff_row: vec2<f32>,
};

fn shadow_div_euclid_s(a: i32, d: i32) -> i32 {
    let q = a / d;
    if (a - q * d < 0) {
        return q - 1;
    }
    return q;
}

@vertex
fn vs_shadow_standalone(@builtin(vertex_index) vid: u32, inst: ShadowInstIn) -> ShadowVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid % 6u];
    let pad = shadow_u.zoom_density_pad.w;
    let shear_dx = inst.shear_cutoff_row.x;
    let off_min = vec2<f32>(min(0.0, shear_dx) - pad, -pad);
    let off_max = vec2<f32>(inst.origin_size.z + max(0.0, shear_dx) + pad, inst.origin_size.w + pad);
    let local_px = mix(off_min, off_max, c);
    let cam_px = inst.origin_size.xy + local_px + vec2<f32>(f32(inst.tex_meta.x) * 0.0, 0.0);
    let scene_zoom = max(shadow_u.zoom_density_pad.x, 1.0);
    let texel = cam_px * scene_zoom;
    let tgt = max(shadow_u.target_texels_pad.xy, vec2<f32>(1.0, 1.0));
    var out: ShadowVsOut;
    out.clip_pos = vec4<f32>(
        (texel.x / tgt.x) * 2.0 - 1.0,
        1.0 - (texel.y / tgt.y) * 2.0,
        0.0,
        1.0,
    );
    out.local_px = local_px;
    out.origin_rem = inst.origin_rem.xy;
    out.geom = vec3<f32>(inst.origin_size.z, shear_dx, inst.origin_size.w);
    out.uv_rect = inst.uv_rect;
    out.cutoff_row = inst.shear_cutoff_row.yz;
    return out;
}

@fragment
fn fs_shadow_standalone_rgba(in: ShadowVsOut) -> @location(0) vec4<f32> {
    let scene_zoom = max(shadow_u.zoom_density_pad.x, 1.0);
    let art_zoom = max(shadow_u.zoom_density_pad.y, 1.0);
    let density_f = max(round(shadow_u.zoom_density_pad.z), 1.0);
    let density = max(i32(density_f), 1);
    let wt_rel = vec2<i32>(floor(in.local_px * scene_zoom + in.origin_rem));
    let art_rel = vec2<i32>(shadow_div_euclid_s(wt_rel.x, density), shadow_div_euclid_s(wt_rel.y, density));
    let local_center = (vec2<f32>(art_rel) + vec2<f32>(0.5) - in.origin_rem / density_f) / art_zoom;
    let v = local_center.y / max(in.geom.z, 0.0001);
    let u = (local_center.x - in.geom.y * v) / max(in.geom.x, 0.0001);
    let inside = u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0;
    let uv = mix(in.uv_rect.xy, in.uv_rect.zw, clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0)));
    let tex_dim_i = max(vec2<i32>(textureDimensions(sprite_tex)), vec2<i32>(1, 1));
    let coord = clamp(
        vec2<i32>(floor(uv * vec2<f32>(tex_dim_i))),
        vec2<i32>(0, 0),
        tex_dim_i - vec2<i32>(1, 1),
    );
    let a = textureLoad(sprite_tex, coord, 0).a;
    if (!inside || a <= in.cutoff_row.x) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// Standalone camera-relative indexed-palette (`R8Unorm` + `Rgba8Unorm` palette strip) cast-silhouette
/// shadow mask shader (`ShaderTier::WebGl2Compat` GLSL ES 3.00 clean, zero samplers via `textureLoad`).
pub const SHADOW_MASK_STANDALONE_PALETTE_2D_WGSL: &str = r#"
struct ShadowStandaloneUniform {
    target_texels_pad: vec4<f32>,
    zoom_density_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_u: ShadowStandaloneUniform;
@group(1) @binding(0) var index_tex: texture_2d<f32>;
@group(1) @binding(1) var palette_tex: texture_2d<f32>;

struct ShadowInstIn {
    @location(0) origin_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) shear_cutoff_row: vec4<f32>,
    @location(3) tex_meta: vec4<u32>,
    @location(4) origin_rem: vec4<f32>,
};

struct ShadowVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_px: vec2<f32>,
    @location(1) origin_rem: vec2<f32>,
    @location(2) geom: vec3<f32>,
    @location(3) uv_rect: vec4<f32>,
    @location(4) cutoff_row: vec2<f32>,
};

fn shadow_div_euclid_p(a: i32, d: i32) -> i32 {
    let q = a / d;
    if (a - q * d < 0) {
        return q - 1;
    }
    return q;
}

@vertex
fn vs_shadow_standalone(@builtin(vertex_index) vid: u32, inst: ShadowInstIn) -> ShadowVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid % 6u];
    let pad = shadow_u.zoom_density_pad.w;
    let shear_dx = inst.shear_cutoff_row.x;
    let off_min = vec2<f32>(min(0.0, shear_dx) - pad, -pad);
    let off_max = vec2<f32>(inst.origin_size.z + max(0.0, shear_dx) + pad, inst.origin_size.w + pad);
    let local_px = mix(off_min, off_max, c);
    let cam_px = inst.origin_size.xy + local_px + vec2<f32>(f32(inst.tex_meta.x) * 0.0, 0.0);
    let scene_zoom = max(shadow_u.zoom_density_pad.x, 1.0);
    let texel = cam_px * scene_zoom;
    let tgt = max(shadow_u.target_texels_pad.xy, vec2<f32>(1.0, 1.0));
    var out: ShadowVsOut;
    out.clip_pos = vec4<f32>(
        (texel.x / tgt.x) * 2.0 - 1.0,
        1.0 - (texel.y / tgt.y) * 2.0,
        0.0,
        1.0,
    );
    out.local_px = local_px;
    out.origin_rem = inst.origin_rem.xy;
    out.geom = vec3<f32>(inst.origin_size.z, shear_dx, inst.origin_size.w);
    out.uv_rect = inst.uv_rect;
    out.cutoff_row = inst.shear_cutoff_row.yz;
    return out;
}

@fragment
fn fs_shadow_standalone_palette(in: ShadowVsOut) -> @location(0) vec4<f32> {
    let scene_zoom = max(shadow_u.zoom_density_pad.x, 1.0);
    let art_zoom = max(shadow_u.zoom_density_pad.y, 1.0);
    let density_f = max(round(shadow_u.zoom_density_pad.z), 1.0);
    let density = max(i32(density_f), 1);
    let wt_rel = vec2<i32>(floor(in.local_px * scene_zoom + in.origin_rem));
    let art_rel = vec2<i32>(shadow_div_euclid_p(wt_rel.x, density), shadow_div_euclid_p(wt_rel.y, density));
    let local_center = (vec2<f32>(art_rel) + vec2<f32>(0.5) - in.origin_rem / density_f) / art_zoom;
    let v = local_center.y / max(in.geom.z, 0.0001);
    let u = (local_center.x - in.geom.y * v) / max(in.geom.x, 0.0001);
    let inside = u >= 0.0 && u < 1.0 && v >= 0.0 && v < 1.0;
    let uv = mix(in.uv_rect.xy, in.uv_rect.zw, clamp(vec2<f32>(u, v), vec2<f32>(0.0), vec2<f32>(1.0)));
    let tex_dim_i = max(vec2<i32>(textureDimensions(index_tex)), vec2<i32>(1, 1));
    let coord = clamp(
        vec2<i32>(floor(uv * vec2<f32>(tex_dim_i))),
        vec2<i32>(0, 0),
        tex_dim_i - vec2<i32>(1, 1),
    );
    let raw_r = textureLoad(index_tex, coord, 0).r;
    let pal_size = max(vec2<i32>(textureDimensions(palette_tex)), vec2<i32>(1, 1));
    let slot = clamp(i32(round(raw_r * 255.0)), 0, pal_size.x - 1);
    let row = clamp(i32(round(in.cutoff_row.y)), 0, pal_size.y - 1);
    let a = textureLoad(palette_tex, vec2<i32>(slot, row), 0).a;
    if (!inside || a <= in.cutoff_row.x) {
        discard;
    }
    return vec4<f32>(1.0, 0.0, 0.0, 1.0);
}
"#;

/// Camera-relative uniform block (`32` bytes) for [`Shadow2dPass`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ShadowStandaloneUniform2d {
    /// `(target_width_texels, target_height_texels, 0.0, 0.0)`.
    pub target_texels_pad: [f32; 4],
    /// `(eff_scene_zoom, eff_art_zoom, eff_density, silhouette_pad_world)`.
    pub zoom_density_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ShadowStandaloneUniform2d>() == 32);
};

/// Standalone shadow caster input with `f64` world-space anchor (`+100 km` `0-LSB` invariant,
/// composable directly with [`Shadow2dPass`] and [`crate::LookPasses2d`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ShadowCasterInput2d {
    /// World-space top-left `(x, y)` of the sprite quad in world pixels (`f64` for `+100 km` invariance).
    pub pos_world_px: [f64; 2],
    /// Drawn sprite dimensions `[width_px, height_px]` in world pixels.
    pub size_px: [f32; 2],
    /// Normalized source UV rectangle `[u0, v0, u1, v1]`.
    pub uv_rect: [f32; 4],
    /// Effective normalized pivot `[pu, pv]` inside the drawn quad (`[0.5, 1.0]` bottom-center default).
    pub pivot_uv: [f32; 2],
    /// Sprite alpha multiplier (`<= 0.0` skips shadow casting).
    pub tint_alpha: f32,
    /// Sprite rotation in radians (`!= 0.0` skips projected silhouette per `ADR-0006` shadow contract).
    pub rotation_rad: f32,
    /// Horizontal mirror flag.
    pub flip_x: bool,
    /// Vertical mirror flag (`true` skips projected silhouette per `ADR-0006` shadow contract).
    pub flip_y: bool,
    /// Backing source texture dimensions `[width, height]` in texels (`[1, 1]` for contact-only casters).
    pub tex_size_px: [u32; 2],
    /// Optional precomputed frame-relative [`OpaqueBounds2d`] (`None` uses full source rect).
    pub opaque_bounds: Option<OpaqueBounds2d>,
    /// Per-caster shadow profile (`length`, `contact`, `contact_width_px`, `contact_height_px`, `alpha_cutoff`).
    pub shadow: ShadowCaster2d,
    /// Optional RGBA8 sprite texture (`None` when `indexed_palette` is set or for contact-only casters).
    pub rgba_texture: Option<TextureHandle>,
    /// Optional `(index_tex_r8, palette_tex_rgba8, palette_row)` for indexed-palette silhouette casters.
    pub indexed_palette: Option<(TextureHandle, TextureHandle, u16)>,
    /// Deterministic tie-break / batching key.
    pub stable_id: u64,
}

impl ShadowCasterInput2d {
    /// Constructs an RGBA8 silhouette + contact shadow caster anchored by its top-left world corner
    /// with default bottom-center foot pivot `[0.5, 1.0]`.
    #[must_use]
    pub const fn rgba(
        stable_id: u64,
        texture: TextureHandle,
        tex_size_px: [u32; 2],
        pos_world_px: [f64; 2],
        size_px: [f32; 2],
        shadow: ShadowCaster2d,
    ) -> Self {
        Self {
            pos_world_px,
            size_px,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            pivot_uv: [0.5, 1.0],
            tint_alpha: 1.0,
            rotation_rad: 0.0,
            flip_x: false,
            flip_y: false,
            tex_size_px,
            opaque_bounds: None,
            shadow,
            rgba_texture: Some(texture),
            indexed_palette: None,
            stable_id,
        }
    }

    /// Constructs an indexed-palette (`R8Unorm` + `Rgba8Unorm` palette strip) silhouette + contact
    /// shadow caster anchored by its top-left world corner with bottom-center foot pivot `[0.5, 1.0]`.
    #[must_use]
    pub const fn indexed(
        stable_id: u64,
        indexed_palette: (TextureHandle, TextureHandle, u16),
        tex_size_px: [u32; 2],
        pos_world_px: [f64; 2],
        size_px: [f32; 2],
        shadow: ShadowCaster2d,
    ) -> Self {
        Self {
            pos_world_px,
            size_px,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            pivot_uv: [0.5, 1.0],
            tint_alpha: 1.0,
            rotation_rad: 0.0,
            flip_x: false,
            flip_y: false,
            tex_size_px,
            opaque_bounds: None,
            shadow,
            rgba_texture: None,
            indexed_palette: Some(indexed_palette),
            stable_id,
        }
    }

    /// Constructs a pure Pillow-exact contact-ellipse shadow caster (`length = 0.0`, no texture required).
    #[must_use]
    pub const fn contact_only(
        stable_id: u64,
        pos_world_px: [f64; 2],
        size_px: [f32; 2],
        shadow: ShadowCaster2d,
    ) -> Self {
        Self {
            pos_world_px,
            size_px,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            pivot_uv: [0.5, 1.0],
            tint_alpha: 1.0,
            rotation_rad: 0.0,
            flip_x: false,
            flip_y: false,
            tex_size_px: [1, 1],
            opaque_bounds: None,
            shadow: ShadowCaster2d {
                length: 0.0,
                ..shadow
            },
            rgba_texture: None,
            indexed_palette: None,
            stable_id,
        }
    }

    /// Overrides the normalized foot/anchor pivot `[pu, pv]`.
    #[must_use]
    pub const fn with_pivot_uv(mut self, pivot_uv: [f32; 2]) -> Self {
        self.pivot_uv = pivot_uv;
        self
    }

    /// Attaches precomputed frame-relative [`OpaqueBounds2d`].
    #[must_use]
    pub const fn with_opaque_bounds(mut self, bounds: Option<OpaqueBounds2d>) -> Self {
        self.opaque_bounds = bounds;
        self
    }

    /// Sets horizontal mirroring (`flip_x`).
    #[must_use]
    pub const fn with_flip_x(mut self, flip_x: bool) -> Self {
        self.flip_x = flip_x;
        self
    }

    /// Overrides source UV rectangle `[u0, v0, u1, v1]`.
    #[must_use]
    pub const fn with_uv_rect(mut self, uv_rect: [f32; 4]) -> Self {
        self.uv_rect = uv_rect;
        self
    }
}

/// Per-frame parameters for [`Shadow2dPass::encode_mask`] and [`shadow_mask_standalone_cpu_2d`].
#[derive(Debug, Clone, Copy)]
pub struct ShadowFrame2d<'a> {
    /// Double-precision world coordinate `(x, y)` of the top-left texel `(0, 0)` of the mask target (`+100 km` safe).
    pub camera_origin_world_px: [f64; 2],
    /// Backing `R8Unorm` mask target dimensions `[width, height]` in scene texels.
    pub target_size_texels: [u32; 2],
    /// Integer art-texels per world pixel (`>= 1`).
    pub art_zoom: u32,
    /// Integer scene-texels per art-texel (`>= 1`; `scene_zoom = art_zoom * scene_density`).
    pub scene_density: u32,
    /// Active shadow settings (`enabled`, `shear_x`, `color_rgb`, `opacity`, contact geometry).
    pub settings: &'a ShadowSettings2d,
    /// Submitted shadow casters for this frame.
    pub casters: &'a [ShadowCasterInput2d],
}

/// Per-frame parameters for [`Shadow2dPass::encode_resolve`] / [`Shadow2dPass::encode_resolve_external_mask`].
#[derive(Debug, Clone, Copy)]
pub struct ShadowResolveFrame2d {
    /// Destination `Rgba8Unorm` scene color target (loaded via `LoadOp::Load` over ground receivers).
    pub target_color: TextureHandle,
    /// Target physical pixel dimensions `[width, height]`.
    pub target_size_px: [u32; 2],
    /// Linear/sRGB shadow tint `[r, g, b]` (`0.0..=1.0`).
    pub color_rgb: [f32; 3],
    /// Peak shadow opacity (`0.0..=1.0`) multiplied by `R8Unorm` mask coverage (`<= 1.0`, never double-darkens).
    pub opacity: f32,
}

/// Prepared pipeline + bind-group pair allowing [`crate::Lit2dPass`] to execute fullscreen
/// `SHADOW_RESOLVE_2D_WGSL` in-pass between ground receivers (`< receivers_below`) and foreground
/// casters/oblique meshes (`>= receivers_below`).
#[derive(Debug, Clone, Copy)]
pub struct InPassShadowResolve2d {
    /// `SHADOW_RESOLVE_2D_WGSL` pipeline without depth attachment (`Rgba8Unorm`).
    pub pipeline_no_depth: RenderPipelineHandle,
    /// Optional `SHADOW_RESOLVE_2D_WGSL` pipeline with `Depth24PlusStencil8` (`CompareOp::Always`,
    /// `depth_write: false`) when oblique 2.5D depth is active.
    pub pipeline_depth24s8: Option<RenderPipelineHandle>,
    /// Bind group binding `ShadowResolveUniform` (`@binding(0)`) and the `R8Unorm` mask (`@binding(1)`).
    pub bind_group: BindGroupHandle,
    /// Layer cutoff: sprites with `layer < receivers_below` receive the resolved shadow; sprites
    /// with `layer >= receivers_below` draw above the resolved shadow.
    pub receivers_below: RenderLayer2d,
}

/// Per-frame telemetry emitted by [`Shadow2dPass`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShadowPassStats2d {
    /// `true` when the `R8Unorm` mask pass executed (`settings.is_active()` and `>= 1` quad emitted).
    pub mask_rendered: bool,
    /// `true` when the `Rgba8Unorm` shadow resolve pass executed.
    pub resolve_rendered: bool,
    /// Pillow-exact contact-ellipse span quads uploaded.
    pub contact_quad_count: u32,
    /// Projected RGBA8 silhouette quads uploaded.
    pub projected_rgba_quad_count: u32,
    /// Projected indexed-palette silhouette quads uploaded.
    pub projected_palette_quad_count: u32,
    /// GPU draw calls issued inside the `R8Unorm` mask pass.
    pub mask_draw_calls: u32,
}

fn prepare_caster_shadow_anchored_2d(
    caster: &ShadowCasterInput2d,
    anchor_world_px: [f64; 2],
    working_settings: &ShadowSettings2d,
) -> Option<CasterShadow2d> {
    if !caster.pos_world_px[0].is_finite()
        || !caster.pos_world_px[1].is_finite()
        || !caster.size_px[0].is_finite()
        || !caster.size_px[1].is_finite()
        || caster.size_px[0] <= 0.0
        || caster.size_px[1] <= 0.0
        || !caster.pivot_uv[0].is_finite()
        || !caster.pivot_uv[1].is_finite()
    {
        return None;
    }
    let rel_x = caster.pos_world_px[0] - anchor_world_px[0];
    let rel_y = caster.pos_world_px[1] - anchor_world_px[1];
    if !rel_x.is_finite() || !rel_y.is_finite() || rel_x.abs() > 1.0e8 || rel_y.abs() > 1.0e8 {
        return None;
    }
    let palette_row = caster.indexed_palette.map_or(0, |(_, _, r)| r);
    Some(build_caster_shadow_common_2d(
        [rel_x, rel_y],
        caster.size_px,
        caster.uv_rect,
        caster.tint_alpha,
        caster.rotation_rad,
        caster.flip_x,
        caster.flip_y,
        caster.pivot_uv,
        true,
        caster.tex_size_px,
        caster.opaque_bounds,
        &caster.shadow,
        working_settings,
        palette_row,
    ))
}

/// Pure-Rust CPU reference oracle for [`Shadow2dPass::encode_mask`], preserving exact `0-LSB`
/// world-grid snapping at `+100 km` and fractional camera origins across all `art_zoom` and
/// `scene_density` tiers.
#[must_use]
pub fn shadow_mask_standalone_cpu_2d<'a>(
    frame: &ShadowFrame2d<'_>,
    mut lookup: impl FnMut(&ShadowCasterInput2d) -> ShadowSource2d<'a>,
) -> Vec<u8> {
    let [tw, th] = frame.target_size_texels;
    if tw == 0 || th == 0 {
        return Vec::new();
    }
    let Some(px_u64) = u64::from(tw).checked_mul(u64::from(th)) else {
        return Vec::new();
    };
    let Ok(px_count) = usize::try_from(px_u64) else {
        return Vec::new();
    };
    let mut mask = vec![0u8; px_count];
    if !frame.settings.is_active()
        || frame.casters.is_empty()
        || !frame.camera_origin_world_px[0].is_finite()
        || !frame.camera_origin_world_px[1].is_finite()
    {
        return mask;
    }

    let eff_density_u32 = frame.scene_density.clamp(1, MAX_SHADOW_DENSITY_2D);
    let eff_art_zoom_u32 = frame.art_zoom.clamp(1, MAX_SHADOW_ZOOM_2D);
    let eff_scene_zoom_u32 = eff_art_zoom_u32.saturating_mul(eff_density_u32).max(1);
    let mut working_settings = *frame.settings;
    working_settings.zoom = eff_scene_zoom_u32;
    working_settings.scene_density = eff_density_u32;

    let anchor = [
        frame.camera_origin_world_px[0].floor(),
        frame.camera_origin_world_px[1].floor(),
    ];
    let cam_sub = [
        frame.camera_origin_world_px[0] - anchor[0],
        frame.camera_origin_world_px[1] - anchor[1],
    ];

    #[allow(clippy::cast_precision_loss)]
    let scene_zoom = eff_scene_zoom_u32 as f32;
    #[allow(clippy::cast_precision_loss)]
    let art_zoom = eff_art_zoom_u32 as f32;
    #[allow(clippy::cast_precision_loss)]
    let density_f = eff_density_u32 as f32;
    let density_i64 = i64::from(eff_density_u32);
    let density_f64 = f64::from(eff_density_u32);
    #[allow(clippy::cast_precision_loss)]
    let (tw_f, th_f) = (tw as f32, th as f32);

    let mut eval_quad = |q_anchor: &ShadowQuad2d, source: ShadowSource2d<'a>| {
        if q_anchor.width_px <= 0.0 || q_anchor.height_px <= 0.0 {
            return;
        }
        let pad_world = if matches!(source, ShadowSource2d::Contact) || eff_density_u32 <= 1 {
            0.0
        } else {
            1.0 / art_zoom
        };
        #[allow(clippy::cast_possible_truncation)]
        let rel_ox = (f64::from(q_anchor.origin_px[0]) - cam_sub[0]) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let rel_oy = (f64::from(q_anchor.origin_px[1]) - cam_sub[1]) as f32;

        let min_tx = ((rel_ox + q_anchor.shear_dx_px.min(0.0) - pad_world) * scene_zoom)
            .floor()
            .max(0.0);
        let max_tx = ((rel_ox + q_anchor.width_px + q_anchor.shear_dx_px.max(0.0) + pad_world)
            * scene_zoom)
            .ceil()
            .clamp(0.0, tw_f);
        let min_ty = ((rel_oy - pad_world) * scene_zoom).floor().max(0.0);
        let max_ty = ((rel_oy + q_anchor.height_px + pad_world) * scene_zoom)
            .ceil()
            .clamp(0.0, th_f);
        if max_tx <= min_tx || max_ty <= min_ty {
            return;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (px0, px1) = ((min_tx as u32).min(tw), (max_tx as u32).min(tw));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let (py0, py1) = ((min_ty as u32).min(th), (max_ty as u32).min(th));

        let rem_x = (f64::from(q_anchor.origin_px[0]) * f64::from(eff_scene_zoom_u32))
            .rem_euclid(density_f64);
        let rem_y = (f64::from(q_anchor.origin_px[1]) * f64::from(eff_scene_zoom_u32))
            .rem_euclid(density_f64);
        #[allow(clippy::cast_possible_truncation)]
        let (rem_xf, rem_yf) = (rem_x as f32, rem_y as f32);

        for py in py0..py1 {
            #[allow(clippy::cast_precision_loss)]
            let cam_wy = ((py as f32) + 0.5) / scene_zoom;
            let local_y = cam_wy - rel_oy;
            for px in px0..px1 {
                let Ok(m_idx) = usize::try_from(u64::from(py) * u64::from(tw) + u64::from(px))
                else {
                    continue;
                };
                if mask[m_idx] == 255 {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let cam_wx = ((px as f32) + 0.5) / scene_zoom;
                let local_x = cam_wx - rel_ox;

                let hit = match source {
                    ShadowSource2d::Contact => {
                        local_x >= 0.0
                            && local_x < q_anchor.width_px
                            && local_y >= 0.0
                            && local_y < q_anchor.height_px
                    }
                    ShadowSource2d::Rgba8 {
                        width,
                        height,
                        rgba8,
                    } => {
                        #[allow(clippy::cast_possible_truncation)]
                        let wt_x = (local_x * scene_zoom + rem_xf).floor() as i64;
                        #[allow(clippy::cast_possible_truncation)]
                        let wt_y = (local_y * scene_zoom + rem_yf).floor() as i64;
                        let art_x = wt_x.div_euclid(density_i64);
                        let art_y = wt_y.div_euclid(density_i64);
                        #[allow(clippy::cast_precision_loss)]
                        let lc_x = ((art_x as f32) + 0.5 - rem_xf / density_f) / art_zoom;
                        #[allow(clippy::cast_precision_loss)]
                        let lc_y = ((art_y as f32) + 0.5 - rem_yf / density_f) / art_zoom;
                        let v = lc_y / q_anchor.height_px.max(0.0001);
                        let u = (lc_x - q_anchor.shear_dx_px * v) / q_anchor.width_px.max(0.0001);
                        if !(0.0..1.0).contains(&u)
                            || !(0.0..1.0).contains(&v)
                            || width == 0
                            || height == 0
                        {
                            false
                        } else {
                            let uc = u.clamp(0.0, 1.0);
                            let vc = v.clamp(0.0, 1.0);
                            let uv_x = q_anchor.uv_rect[0]
                                + (q_anchor.uv_rect[2] - q_anchor.uv_rect[0]) * uc;
                            let uv_y = q_anchor.uv_rect[1]
                                + (q_anchor.uv_rect[3] - q_anchor.uv_rect[1]) * vc;
                            #[allow(clippy::cast_precision_loss)]
                            let (wf_t, hf_t) = (width as f32, height as f32);
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let tx = (uv_x * wf_t).floor().clamp(0.0, wf_t - 1.0) as u32;
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let ty = (uv_y * hf_t).floor().clamp(0.0, hf_t - 1.0) as u32;
                            let off_u64 =
                                (u64::from(ty) * u64::from(width) + u64::from(tx)) * 4 + 3;
                            usize::try_from(off_u64).ok().is_some_and(|ai| {
                                rgba8.get(ai).is_some_and(|&a| {
                                    (f32::from(a) / 255.0) > q_anchor.alpha_cutoff
                                })
                            })
                        }
                    }
                    ShadowSource2d::Indexed { image, palette } => {
                        #[allow(clippy::cast_possible_truncation)]
                        let wt_x = (local_x * scene_zoom + rem_xf).floor() as i64;
                        #[allow(clippy::cast_possible_truncation)]
                        let wt_y = (local_y * scene_zoom + rem_yf).floor() as i64;
                        let art_x = wt_x.div_euclid(density_i64);
                        let art_y = wt_y.div_euclid(density_i64);
                        #[allow(clippy::cast_precision_loss)]
                        let lc_x = ((art_x as f32) + 0.5 - rem_xf / density_f) / art_zoom;
                        #[allow(clippy::cast_precision_loss)]
                        let lc_y = ((art_y as f32) + 0.5 - rem_yf / density_f) / art_zoom;
                        let v = lc_y / q_anchor.height_px.max(0.0001);
                        let u = (lc_x - q_anchor.shear_dx_px * v) / q_anchor.width_px.max(0.0001);
                        if !(0.0..1.0).contains(&u)
                            || !(0.0..1.0).contains(&v)
                            || image.width == 0
                            || image.height == 0
                        {
                            false
                        } else {
                            let uc = u.clamp(0.0, 1.0);
                            let vc = v.clamp(0.0, 1.0);
                            let uv_x = q_anchor.uv_rect[0]
                                + (q_anchor.uv_rect[2] - q_anchor.uv_rect[0]) * uc;
                            let uv_y = q_anchor.uv_rect[1]
                                + (q_anchor.uv_rect[3] - q_anchor.uv_rect[1]) * vc;
                            #[allow(clippy::cast_precision_loss)]
                            let (wf_t, hf_t) = (image.width as f32, image.height as f32);
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let tx = (uv_x * wf_t).floor().clamp(0.0, wf_t - 1.0) as u32;
                            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                            let ty = (uv_y * hf_t).floor().clamp(0.0, hf_t - 1.0) as u32;
                            let idx_u64 = u64::from(ty) * u64::from(image.width) + u64::from(tx);
                            usize::try_from(idx_u64).ok().is_some_and(|ti| {
                                image.indices.get(ti).is_some_and(|&slot| {
                                    palette
                                        .lookup(u32::from(q_anchor.palette_row), slot)
                                        .is_some_and(|c| {
                                            (f32::from(c[3]) / 255.0) > q_anchor.alpha_cutoff
                                        })
                                })
                            })
                        }
                    }
                };
                if hit {
                    mask[m_idx] = 255;
                }
            }
        }
    };

    for caster in frame.casters {
        let Some(cs) = prepare_caster_shadow_anchored_2d(caster, anchor, &working_settings) else {
            continue;
        };
        for cq in &cs.contact {
            eval_quad(cq, ShadowSource2d::Contact);
        }
        if let Some(sq) = &cs.silhouette
            && (caster.rgba_texture.is_some() || caster.indexed_palette.is_some())
        {
            let src = lookup(caster);
            if !matches!(src, ShadowSource2d::Contact) {
                eval_quad(sq, src);
            }
        }
    }

    mask
}

/// Public standalone composable GPU executor for 2D `R8Unorm` `Max`-blend cast-silhouette &
/// The mask uniform one [`Shadow2dPass::encode_mask`] writes, with the bind group that reads it.
#[derive(Debug)]
struct ShadowPassSet2d {
    ubo: BufferHandle,
    bg: BindGroupHandle,
}

impl ShadowPassSet2d {
    fn create(gpu: &mut GpuDevice, pass_bgl: BindGroupLayoutHandle) -> Result<Self, GpuError> {
        let ubo = gpu.create_buffer(&BufferDesc {
            label: "shadow2d_standalone_pass_ubo".to_owned(),
            size_bytes: 32,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })?;
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "shadow2d_standalone_pass_bg".to_owned(),
            layout: pass_bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: ubo,
                    offset: 0,
                    size: None,
                },
            }],
        })?;
        Ok(Self { ubo, bg })
    }
}

impl EncodeSet for ShadowPassSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_bind_group(self.bg);
        let _ = gpu.destroy_buffer(self.ubo);
    }
}

/// The resolve uniform one [`Shadow2dPass`] resolve writes, with the bind groups that read it
/// (one per mask texture resolved, the pass's own mask among them).
#[derive(Debug)]
struct ShadowResolveSet2d {
    ubo: BufferHandle,
    bgs: Vec<(TextureHandle, BindGroupHandle)>,
}

impl ShadowResolveSet2d {
    fn create(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let ubo = gpu.create_buffer(&BufferDesc {
            label: "shadow2d_standalone_resolve_ubo".to_owned(),
            size_bytes: 16,
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })?;
        Ok(Self {
            ubo,
            bgs: Vec::new(),
        })
    }
}

impl EncodeSet for ShadowResolveSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        for (_, bg) in self.bgs {
            let _ = gpu.destroy_bind_group(bg);
        }
        let _ = gpu.destroy_buffer(self.ubo);
    }
}

/// Pillow-exact contact-ellipse shadows and `Rgba8Unorm` alpha-over shadow resolve
/// (`engine_render::shadow::ShadowPass` parity, `+100 km` `0-LSB` invariant,
/// `ShaderTier::WebGl2Compat` clean with zero samplers).
pub struct Shadow2dPass {
    mask_tex: TextureHandle,
    /// Encoders that drew into or resolved the mask, or drew from the ring, that may still be
    /// open. While any is, [`Self::begin_frame`] keeps the ring's partition and a resize keeps the
    /// old mask.
    mask_users: Vec<EncoderLifecycleToken>,
    /// Masks replaced by a resize, with the encoders that may still use them.
    retired_masks: Vec<(Vec<EncoderLifecycleToken>, TextureHandle)>,
    width: u32,
    height: u32,
    ring: DynamicBufferRing,
    /// The mask uniform and bind group the next mask encode writes and uses.
    pass: ShadowPassSet2d,
    /// Copies of `pass` for mask encodes that overlap an open encoder's.
    pass_copies: EncodeCopies<ShadowPassSet2d>,
    /// The resolve uniform and bind groups the next resolve writes and uses.
    resolve: ShadowResolveSet2d,
    /// Copies of `resolve` for resolves that overlap an open encoder's.
    resolve_copies: EncodeCopies<ShadowResolveSet2d>,
    pass_bgl: BindGroupLayoutHandle,
    rgba_tex_bgl: BindGroupLayoutHandle,
    palette_tex_bgl: BindGroupLayoutHandle,
    resolve_bgl: BindGroupLayoutHandle,
    contact_shader: ShaderHandle,
    contact_pipe: RenderPipelineHandle,
    rgba_shader: ShaderHandle,
    rgba_pipe: RenderPipelineHandle,
    palette_shader: ShaderHandle,
    palette_pipe: RenderPipelineHandle,
    resolve_shader: ShaderHandle,
    resolve_pipe: RenderPipelineHandle,
    resolve_depth_pipes: Vec<(TextureFormat, RenderPipelineHandle)>,
    rgba_bg_cache: Vec<(TextureHandle, BindGroupHandle)>,
    palette_bg_cache: Vec<(TextureHandle, TextureHandle, BindGroupHandle)>,
    contact_scratch: Vec<ShadowQuadGpu>,
    rgba_scratch: Vec<(TextureHandle, ShadowQuadGpu)>,
    palette_scratch: Vec<(TextureHandle, TextureHandle, ShadowQuadGpu)>,
    mask_has_content: bool,
}

impl Shadow2dPass {
    const MAX_BLEND: BlendMode = BlendMode::Custom(BlendState {
        color: BlendComponent::MAX,
        alpha: BlendComponent::MAX,
    });

    /// Creates a standalone [`Shadow2dPass`] with an initial `width × height` `R8Unorm` mask target.
    pub fn new(gpu: &mut GpuDevice, width: u32, height: u32) -> Result<Self, GpuError> {
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(1);
        if width == 0 || height == 0 || width > max_dim || height > max_dim {
            return Err(GpuError::InvalidDescriptor {
                field: "Shadow2dPass::dimensions",
                detail: format!(
                    "Shadow2dPass dimensions {width}x{height} must be within 1..={max_dim}"
                ),
            });
        }

        #[cfg(feature = "naga-validate")]
        {
            for (name, wgsl, vs, fs) in [
                (
                    "shadow_contact_standalone_2d",
                    SHADOW_CONTACT_STANDALONE_2D_WGSL,
                    "vs_contact_standalone",
                    "fs_contact_standalone",
                ),
                (
                    "shadow_mask_standalone_rgba_2d",
                    SHADOW_MASK_STANDALONE_RGBA_2D_WGSL,
                    "vs_shadow_standalone",
                    "fs_shadow_standalone_rgba",
                ),
                (
                    "shadow_mask_standalone_palette_2d",
                    SHADOW_MASK_STANDALONE_PALETTE_2D_WGSL,
                    "vs_shadow_standalone",
                    "fs_shadow_standalone_palette",
                ),
                (
                    "shadow_resolve_standalone_2d",
                    SHADOW_RESOLVE_2D_WGSL,
                    "vs_resolve",
                    "fs_resolve",
                ),
            ] {
                let validated = engine_gpu::validate_contract(&engine_gpu::ShaderContract {
                    name: name.to_owned(),
                    tier: engine_gpu::ShaderTier::WebGl2Compat,
                    wgsl: wgsl.to_owned(),
                    entry_points: vec![
                        engine_gpu::EntryPointSpec {
                            name: vs.to_owned(),
                            stage: engine_gpu::ShaderStage::Vertex,
                        },
                        engine_gpu::EntryPointSpec {
                            name: fs.to_owned(),
                            stage: engine_gpu::ShaderStage::Fragment,
                        },
                    ],
                    ..engine_gpu::ShaderContract::default()
                })?;
                if name == "shadow_resolve_standalone_2d" {
                    validated.assert_struct_layout::<ShadowResolveUniformGpu>(
                        "ShadowResolveUniform",
                        &[(
                            "color_opacity",
                            std::mem::offset_of!(ShadowResolveUniformGpu, color_opacity),
                        )],
                    )?;
                } else {
                    validated.assert_struct_layout::<ShadowStandaloneUniform2d>(
                        "ShadowStandaloneUniform",
                        &[
                            (
                                "target_texels_pad",
                                std::mem::offset_of!(ShadowStandaloneUniform2d, target_texels_pad),
                            ),
                            (
                                "zoom_density_pad",
                                std::mem::offset_of!(ShadowStandaloneUniform2d, zoom_density_pad),
                            ),
                        ],
                    )?;
                }
            }
        }

        gpu.run_transactional(|gpu| Self::new_inner(gpu, width, height))
    }

    fn new_inner(gpu: &mut GpuDevice, width: u32, height: u32) -> Result<Self, GpuError> {
        let mask_tex = gpu.create_texture(&TextureDesc {
            label: "shadow2d_standalone_mask_r8".to_owned(),
            width,
            height,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        let ring_bytes = u64::from(MAX_SHADOW_QUADS_2D) * 80 + 512;
        let ring = DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "shadow2d_standalone_quad_ring".to_owned(),
                bytes_per_frame: ring_bytes,
                frames_in_flight: 2,
                usage: BufferUsage::VERTEX,
            },
        )?;
        let pass_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "shadow2d_standalone_pass_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            }],
        })?;
        let pass = ShadowPassSet2d::create(gpu, pass_bgl)?;
        let rgba_tex_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "shadow2d_standalone_rgba_tex_bgl".to_owned(),
            entries: vec![BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Texture2dUnfilterable,
                array_count: None,
            }],
        })?;
        let palette_tex_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "shadow2d_standalone_palette_tex_bgl".to_owned(),
            entries: vec![
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::FRAGMENT,
                    kind: BindingKind::Texture2dUnfilterable,
                    array_count: None,
                },
            ],
        })?;
        let resolve_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "shadow2d_standalone_resolve_bgl".to_owned(),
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
            ],
        })?;
        let resolve = ShadowResolveSet2d::create(gpu)?;

        let contact_shader = gpu.create_shader(&ShaderDesc {
            label: "shadow2d_standalone_contact_shader".to_owned(),
            wgsl: SHADOW_CONTACT_STANDALONE_2D_WGSL.to_owned(),
        })?;
        let contact_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "shadow2d_standalone_contact_pipe".to_owned(),
            shader: contact_shader,
            vertex_entry: "vs_contact_standalone".to_owned(),
            fragment_entry: Some("fs_contact_standalone".to_owned()),
            bind_group_layouts: vec![pass_bgl],
            vertex_buffers: vec![shadow_quad_instance_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Self::MAX_BLEND,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;

        let rgba_shader = gpu.create_shader(&ShaderDesc {
            label: "shadow2d_standalone_rgba_shader".to_owned(),
            wgsl: SHADOW_MASK_STANDALONE_RGBA_2D_WGSL.to_owned(),
        })?;
        let rgba_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "shadow2d_standalone_rgba_pipe".to_owned(),
            shader: rgba_shader,
            vertex_entry: "vs_shadow_standalone".to_owned(),
            fragment_entry: Some("fs_shadow_standalone_rgba".to_owned()),
            bind_group_layouts: vec![pass_bgl, rgba_tex_bgl],
            vertex_buffers: vec![shadow_quad_instance_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Self::MAX_BLEND,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;

        let palette_shader = gpu.create_shader(&ShaderDesc {
            label: "shadow2d_standalone_palette_shader".to_owned(),
            wgsl: SHADOW_MASK_STANDALONE_PALETTE_2D_WGSL.to_owned(),
        })?;
        let palette_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "shadow2d_standalone_palette_pipe".to_owned(),
            shader: palette_shader,
            vertex_entry: "vs_shadow_standalone".to_owned(),
            fragment_entry: Some("fs_shadow_standalone_palette".to_owned()),
            bind_group_layouts: vec![pass_bgl, palette_tex_bgl],
            vertex_buffers: vec![shadow_quad_instance_layout()],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::R8Unorm,
                blend: Self::MAX_BLEND,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;

        let resolve_shader = gpu.create_shader(&ShaderDesc {
            label: "shadow2d_standalone_resolve_shader".to_owned(),
            wgsl: SHADOW_RESOLVE_2D_WGSL.to_owned(),
        })?;
        let resolve_pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "shadow2d_standalone_resolve_pipe".to_owned(),
            shader: resolve_shader,
            vertex_entry: "vs_resolve".to_owned(),
            fragment_entry: Some("fs_resolve".to_owned()),
            bind_group_layouts: vec![resolve_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;

        Ok(Self {
            mask_tex,
            width,
            height,
            ring,
            mask_users: Vec::new(),
            retired_masks: Vec::new(),
            pass,
            pass_copies: EncodeCopies::default(),
            resolve,
            resolve_copies: EncodeCopies::default(),
            pass_bgl,
            rgba_tex_bgl,
            palette_tex_bgl,
            resolve_bgl,
            contact_shader,
            contact_pipe,
            rgba_shader,
            rgba_pipe,
            palette_shader,
            palette_pipe,
            resolve_shader,
            resolve_pipe,
            resolve_depth_pipes: Vec::new(),
            rgba_bg_cache: Vec::new(),
            palette_bg_cache: Vec::new(),
            contact_scratch: Vec::new(),
            rgba_scratch: Vec::new(),
            palette_scratch: Vec::new(),
            mask_has_content: false,
        })
    }

    /// Advances the per-frame dynamic vertex buffer ring and evicts stale cached texture bind groups.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) {
        self.free_retired_masks(gpu);
        if self.open_mask_users().is_empty() {
            self.ring.begin_frame();
        }
        self.rgba_bg_cache.retain(|&(tex, bg)| {
            if gpu.texture_format(tex).is_ok() {
                true
            } else {
                let _ = gpu.destroy_bind_group(bg);
                false
            }
        });
        self.palette_bg_cache.retain(|&(itex, ptex, bg)| {
            if gpu.texture_format(itex).is_ok() && gpu.texture_format(ptex).is_ok() {
                true
            } else {
                let _ = gpu.destroy_bind_group(bg);
                false
            }
        });
        self.resolve.bgs.retain(|&(mtex, bg)| {
            if gpu.texture_format(mtex).is_ok() {
                true
            } else {
                let _ = gpu.destroy_bind_group(bg);
                false
            }
        });
    }

    /// Underlying `R8Unorm` shadow mask texture handle.
    #[must_use]
    pub const fn mask_texture(&self) -> TextureHandle {
        self.mask_tex
    }

    /// Current `[width, height]` of [`Self::mask_texture`] in texels.
    #[must_use]
    pub const fn dimensions(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Resizes the internal `R8Unorm` shadow mask texture when `[width, height]` changes.
    pub fn resize(&mut self, gpu: &mut GpuDevice, width: u32, height: u32) -> Result<(), GpuError> {
        let max_dim = gpu.capabilities().max_texture_dimension_2d.max(1);
        if width == 0 || height == 0 || width > max_dim || height > max_dim {
            return Err(GpuError::InvalidDescriptor {
                field: "Shadow2dPass::resize",
                detail: format!(
                    "Shadow2dPass resize dimensions {width}x{height} must be within 1..={max_dim}"
                ),
            });
        }
        if self.width == width && self.height == height {
            return Ok(());
        }
        let new_tex = gpu.create_texture(&TextureDesc {
            label: "shadow2d_standalone_mask_r8".to_owned(),
            width,
            height,
            format: TextureFormat::R8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        let old_tex = std::mem::replace(&mut self.mask_tex, new_tex);
        let users = self.open_mask_users().clone();
        if users.is_empty() {
            let _ = gpu.destroy_texture(old_tex);
        } else {
            self.retired_masks.push((users, old_tex));
        }
        self.width = width;
        self.height = height;
        self.mask_has_content = false;
        Ok(())
    }

    /// The encoders that used the mask or ring and are still open.
    fn open_mask_users(&mut self) -> &Vec<EncoderLifecycleToken> {
        self.mask_users.retain(|t| !t.is_finished());
        &self.mask_users
    }

    /// Records that `enc` uses the mask or ring.
    fn note_mask_user(&mut self, enc: &FrameEncoder) {
        let token = enc.lifecycle_token();
        if !self.mask_users.iter().any(|t| t.same_encoder(&token)) {
            self.mask_users.push(token);
        }
    }

    /// Destroys retired masks no open encoder uses any more.
    fn free_retired_masks(&mut self, gpu: &mut GpuDevice) {
        self.retired_masks.retain_mut(|(users, tex)| {
            users.retain(|t| !t.is_finished());
            if users.is_empty() {
                let _ = gpu.destroy_texture(*tex);
                false
            } else {
                true
            }
        });
    }

    fn ensure_rgba_bg(
        &mut self,
        gpu: &mut GpuDevice,
        tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        if let Some(&(_, bg)) = self.rgba_bg_cache.iter().find(|&&(t, _)| t == tex) {
            return Ok(bg);
        }
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "shadow2d_standalone_rgba_bg".to_owned(),
            layout: self.rgba_tex_bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Texture(tex),
            }],
        })?;
        self.rgba_bg_cache.push((tex, bg));
        Ok(bg)
    }

    fn ensure_palette_bg(
        &mut self,
        gpu: &mut GpuDevice,
        index_tex: TextureHandle,
        palette_tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        if let Some(&(_, _, bg)) = self
            .palette_bg_cache
            .iter()
            .find(|&&(it, pt, _)| it == index_tex && pt == palette_tex)
        {
            return Ok(bg);
        }
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "shadow2d_standalone_palette_bg".to_owned(),
            layout: self.palette_tex_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Texture(index_tex),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(palette_tex),
                },
            ],
        })?;
        self.palette_bg_cache.push((index_tex, palette_tex, bg));
        Ok(bg)
    }

    fn ensure_resolve_bg(
        &mut self,
        gpu: &mut GpuDevice,
        mask_tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        if let Some(&(_, bg)) = self.resolve.bgs.iter().find(|&&(t, _)| t == mask_tex) {
            return Ok(bg);
        }
        let bg = Shadow2dGpuResources::build_resolve_bg(
            gpu,
            self.resolve_bgl,
            self.resolve.ubo,
            mask_tex,
        )?;
        self.resolve.bgs.push((mask_tex, bg));
        Ok(bg)
    }

    fn ensure_resolve_pipe_for_depth(
        &mut self,
        gpu: &mut GpuDevice,
        depth_format: Option<TextureFormat>,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let Some(dfmt) = depth_format else {
            return Ok(self.resolve_pipe);
        };
        if let Some(&(_, pipe)) = self
            .resolve_depth_pipes
            .iter()
            .find(|&&(fmt, _)| fmt == dfmt)
        {
            return Ok(pipe);
        }
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "shadow2d_standalone_resolve_depth_passthrough_pipe".to_owned(),
            shader: self.resolve_shader,
            vertex_entry: "vs_resolve".to_owned(),
            fragment_entry: Some("fs_resolve".to_owned()),
            bind_group_layouts: vec![self.resolve_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: Some(DepthState {
                format: dfmt,
                depth_write: false,
                depth_compare: CompareOp::Always,
                ..DepthState::default()
            }),
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.resolve_depth_pipes.push((dfmt, pipe));
        Ok(pipe)
    }

    fn clear_stale_mask_if_needed(
        &mut self,
        gpu: &GpuDevice,
        enc: &mut FrameEncoder,
    ) -> Result<(), GpuError> {
        if self.mask_has_content {
            let mask_tex = self.mask_tex;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "shadow2d_standalone_clear_empty_mask".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        mask_tex,
                        ClearColor::TRANSPARENT,
                    )],
                    depth_attachment: None,
                },
                |_| Ok(()),
            )?;
            self.mask_has_content = false;
        }
        Ok(())
    }

    /// Encodes the `R8Unorm` `BlendComponent::MAX` shadow mask pass onto `enc`.
    ///
    /// Records **zero** render passes when `!frame.settings.is_active()`, `frame.casters.is_empty()`,
    /// or no caster emits any contact or silhouette quad (unless clearing a non-empty mask from a
    /// prior frame so stale ghost shadows never persist).
    pub fn encode_mask(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        frame: &ShadowFrame2d<'_>,
    ) -> Result<ShadowPassStats2d, GpuError> {
        let [tw, th] = frame.target_size_texels;
        self.free_retired_masks(gpu);
        self.resize(gpu, tw, th)?;
        self.note_mask_user(enc);
        if !frame.settings.is_active()
            || frame.casters.is_empty()
            || !frame.camera_origin_world_px[0].is_finite()
            || !frame.camera_origin_world_px[1].is_finite()
        {
            self.clear_stale_mask_if_needed(gpu, enc)?;
            return Ok(ShadowPassStats2d::default());
        }

        let eff_density = frame.scene_density.clamp(1, MAX_SHADOW_DENSITY_2D);
        let eff_art_zoom = frame.art_zoom.clamp(1, MAX_SHADOW_ZOOM_2D);
        let eff_scene_zoom = eff_art_zoom.saturating_mul(eff_density).max(1);
        let mut working_settings = *frame.settings;
        working_settings.zoom = eff_scene_zoom;
        working_settings.scene_density = eff_density;

        let anchor = [
            frame.camera_origin_world_px[0].floor(),
            frame.camera_origin_world_px[1].floor(),
        ];
        let cam_sub = [
            frame.camera_origin_world_px[0] - anchor[0],
            frame.camera_origin_world_px[1] - anchor[1],
        ];
        let z_f64 = f64::from(eff_scene_zoom);
        let d_f64 = f64::from(eff_density);

        self.contact_scratch.clear();
        self.rgba_scratch.clear();
        self.palette_scratch.clear();
        let max_q = usize::try_from(MAX_SHADOW_QUADS_2D).unwrap_or(16_384);
        let mut total_quads = 0_usize;

        let to_gpu_quad = |q_anchor: &ShadowQuad2d| -> ShadowQuadGpu {
            let rem_x = (f64::from(q_anchor.origin_px[0]) * z_f64).rem_euclid(d_f64);
            let rem_y = (f64::from(q_anchor.origin_px[1]) * z_f64).rem_euclid(d_f64);
            #[allow(clippy::cast_possible_truncation)]
            let (rel_ox, rel_oy, rx, ry) = (
                (f64::from(q_anchor.origin_px[0]) - cam_sub[0]) as f32,
                (f64::from(q_anchor.origin_px[1]) - cam_sub[1]) as f32,
                rem_x as f32,
                rem_y as f32,
            );
            ShadowQuadGpu {
                origin_size: [rel_ox, rel_oy, q_anchor.width_px, q_anchor.height_px],
                uv_rect: q_anchor.uv_rect,
                shear_cutoff_row: [
                    q_anchor.shear_dx_px,
                    q_anchor.alpha_cutoff,
                    f32::from(q_anchor.palette_row),
                    0.0,
                ],
                tex_meta: [0, 0, 0, 0],
                origin_rem: [rx, ry, 0.0, 0.0],
            }
        };

        for caster in frame.casters {
            if total_quads >= max_q {
                break;
            }
            let Some(cs) = prepare_caster_shadow_anchored_2d(caster, anchor, &working_settings)
            else {
                continue;
            };
            for cq in &cs.contact {
                if total_quads >= max_q {
                    break;
                }
                self.contact_scratch.push(to_gpu_quad(cq));
                total_quads += 1;
            }
            if total_quads >= max_q {
                break;
            }
            if let Some(sq) = &cs.silhouette {
                if let Some((index_tex, palette_tex, _)) = caster.indexed_palette {
                    self.palette_scratch
                        .push((index_tex, palette_tex, to_gpu_quad(sq)));
                    total_quads += 1;
                } else if let Some(rgba_tex) = caster.rgba_texture {
                    self.rgba_scratch.push((rgba_tex, to_gpu_quad(sq)));
                    total_quads += 1;
                }
            }
        }

        if total_quads == 0 {
            self.clear_stale_mask_if_needed(gpu, enc)?;
            return Ok(ShadowPassStats2d::default());
        }
        self.mask_has_content = true;

        self.rgba_scratch
            .sort_by_key(|(tex, _)| (tex.index(), tex.generation()));
        self.palette_scratch
            .sort_by_key(|(it, pt, _)| (it.index(), it.generation(), pt.index(), pt.generation()));

        #[allow(clippy::cast_precision_loss)]
        let pad_world = if eff_density <= 1 {
            0.0
        } else {
            1.0 / (eff_art_zoom as f32)
        };
        #[allow(clippy::cast_precision_loss)]
        let ubo = ShadowStandaloneUniform2d {
            target_texels_pad: [tw as f32, th as f32, 0.0, 0.0],
            zoom_density_pad: [
                eff_scene_zoom as f32,
                eff_art_zoom as f32,
                eff_density as f32,
                pad_world,
            ],
        };
        // An open encoder that recorded with the current mask set gets to keep it.
        let pass_bgl = self.pass_bgl;
        self.pass_copies.claim(gpu, enc, &mut self.pass, |gpu| {
            ShadowPassSet2d::create(gpu, pass_bgl)
        })?;
        gpu.write_buffer(self.pass.ubo, 0, bytemuck::bytes_of(&ubo))?;

        let contact_slice = if self.contact_scratch.is_empty() {
            None
        } else {
            let alloc = self
                .ring
                .write_bytes(gpu, bytemuck::cast_slice(&self.contact_scratch))?;
            Some((
                alloc.buffer,
                alloc.offset,
                alloc.size_bytes,
                u32::try_from(self.contact_scratch.len()).unwrap_or(0),
            ))
        };

        let mut rgba_draws = Vec::new();
        {
            let rgba_items = std::mem::take(&mut self.rgba_scratch);
            let mut i = 0;
            while i < rgba_items.len() {
                let tex = rgba_items[i].0;
                let start = i;
                while i < rgba_items.len() && rgba_items[i].0 == tex {
                    i += 1;
                }
                let quads: Vec<ShadowQuadGpu> =
                    rgba_items[start..i].iter().map(|(_, q)| *q).collect();
                let bg = self.ensure_rgba_bg(gpu, tex)?;
                let alloc = self.ring.write_bytes(gpu, bytemuck::cast_slice(&quads))?;
                rgba_draws.push((
                    bg,
                    alloc.buffer,
                    alloc.offset,
                    alloc.size_bytes,
                    u32::try_from(quads.len()).unwrap_or(0),
                ));
            }
            self.rgba_scratch = rgba_items;
        }

        let mut palette_draws = Vec::new();
        {
            let pal_items = std::mem::take(&mut self.palette_scratch);
            let mut i = 0;
            while i < pal_items.len() {
                let (itex, ptex, _) = pal_items[i];
                let start = i;
                while i < pal_items.len() && pal_items[i].0 == itex && pal_items[i].1 == ptex {
                    i += 1;
                }
                let quads: Vec<ShadowQuadGpu> =
                    pal_items[start..i].iter().map(|(_, _, q)| *q).collect();
                let bg = self.ensure_palette_bg(gpu, itex, ptex)?;
                let alloc = self.ring.write_bytes(gpu, bytemuck::cast_slice(&quads))?;
                palette_draws.push((
                    bg,
                    alloc.buffer,
                    alloc.offset,
                    alloc.size_bytes,
                    u32::try_from(quads.len()).unwrap_or(0),
                ));
            }
            self.palette_scratch = pal_items;
        }

        let mask_tex = self.mask_tex;
        let pass_bg = self.pass.bg;
        let contact_pipe = self.contact_pipe;
        let rgba_pipe = self.rgba_pipe;
        let palette_pipe = self.palette_pipe;
        let mut draw_calls = 0_u32;

        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "shadow2d_standalone_mask_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    mask_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            },
            |rp| {
                if let Some((buf, off, sz, count)) = contact_slice
                    && count > 0
                {
                    rp.set_pipeline(contact_pipe)?;
                    rp.set_bind_group(0, pass_bg)?;
                    rp.set_vertex_buffer_slice(0, buf, off, Some(sz))?;
                    rp.draw(0..6, 0..count);
                    draw_calls = draw_calls.saturating_add(1);
                }
                for &(tex_bg, buf, off, sz, count) in &rgba_draws {
                    if count == 0 {
                        continue;
                    }
                    rp.set_pipeline(rgba_pipe)?;
                    rp.set_bind_group(0, pass_bg)?;
                    rp.set_bind_group(1, tex_bg)?;
                    rp.set_vertex_buffer_slice(0, buf, off, Some(sz))?;
                    rp.draw(0..6, 0..count);
                    draw_calls = draw_calls.saturating_add(1);
                }
                for &(tex_bg, buf, off, sz, count) in &palette_draws {
                    if count == 0 {
                        continue;
                    }
                    rp.set_pipeline(palette_pipe)?;
                    rp.set_bind_group(0, pass_bg)?;
                    rp.set_bind_group(1, tex_bg)?;
                    rp.set_vertex_buffer_slice(0, buf, off, Some(sz))?;
                    rp.draw(0..6, 0..count);
                    draw_calls = draw_calls.saturating_add(1);
                }
                Ok(())
            },
        )?;

        Ok(ShadowPassStats2d {
            mask_rendered: true,
            resolve_rendered: false,
            contact_quad_count: u32::try_from(self.contact_scratch.len()).unwrap_or(0),
            projected_rgba_quad_count: u32::try_from(self.rgba_scratch.len()).unwrap_or(0),
            projected_palette_quad_count: u32::try_from(self.palette_scratch.len()).unwrap_or(0),
            mask_draw_calls: draw_calls,
        })
    }

    /// Before a resolve into `enc` writes the resolve uniform: an open encoder that recorded with
    /// the current resolve set gets to keep it.
    fn claim_resolve(&mut self, gpu: &mut GpuDevice, enc: &FrameEncoder) -> Result<(), GpuError> {
        self.note_mask_user(enc);
        self.resolve_copies
            .claim(gpu, enc, &mut self.resolve, ShadowResolveSet2d::create)
    }

    fn write_resolve_uniform(
        &self,
        gpu: &mut GpuDevice,
        color_rgb: [f32; 3],
        opacity: f32,
    ) -> Result<bool, GpuError> {
        if !opacity.is_finite() || opacity <= 0.0 {
            return Ok(false);
        }
        let clean_rgb = color_rgb.map(|c| {
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        let ubo = ShadowResolveUniformGpu {
            color_opacity: [
                clean_rgb[0],
                clean_rgb[1],
                clean_rgb[2],
                opacity.clamp(0.0, 1.0),
            ],
        };
        gpu.write_buffer(self.resolve.ubo, 0, bytemuck::bytes_of(&ubo))?;
        Ok(true)
    }

    /// Prepares an [`InPassShadowResolve2d`] handle pair for executing `SHADOW_RESOLVE_2D_WGSL`
    /// inside [`crate::Lit2dPass::prepare_and_encode_with_shadow_resolve`] between ground and
    /// foreground layers.
    ///
    /// `enc` is the encoder the caller records the resolve into.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_in_pass_resolve(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &FrameEncoder,
        mask_tex: TextureHandle,
        color_rgb: [f32; 3],
        opacity: f32,
        receivers_below: RenderLayer2d,
        with_oblique_depth24s8: bool,
    ) -> Result<Option<InPassShadowResolve2d>, GpuError> {
        self.claim_resolve(gpu, enc)?;
        if !self.write_resolve_uniform(gpu, color_rgb, opacity)? {
            return Ok(None);
        }
        let pipeline_no_depth = self.resolve_pipe;
        let pipeline_depth24s8 = if with_oblique_depth24s8 {
            Some(self.ensure_resolve_pipe_for_depth(gpu, Some(TextureFormat::Depth24PlusStencil8))?)
        } else {
            None
        };
        let bind_group = self.ensure_resolve_bg(gpu, mask_tex)?;
        Ok(Some(InPassShadowResolve2d {
            pipeline_no_depth,
            pipeline_depth24s8,
            bind_group,
            receivers_below,
        }))
    }

    /// Resolves [`Self::mask_texture`] onto `resolve.target_color` (`LoadOp::Load`, `BlendMode::AlphaBlend`).
    pub fn encode_resolve(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        resolve: ShadowResolveFrame2d,
    ) -> Result<bool, GpuError> {
        if !self.mask_has_content {
            return Ok(false);
        }
        self.encode_resolve_external_mask(gpu, enc, self.mask_tex, resolve)
    }

    /// Resolves any `R8Unorm` shadow/proxy mask texture (`mask_tex`, e.g. [`Self::mask_texture`] or
    /// [`crate::ProxyMask2dPass::mask_texture`]) onto `resolve.target_color` (`LoadOp::Load`,
    /// `BlendMode::AlphaBlend`).
    pub fn encode_resolve_external_mask(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        mask_tex: TextureHandle,
        resolve: ShadowResolveFrame2d,
    ) -> Result<bool, GpuError> {
        if resolve.target_size_px[0] == 0 || resolve.target_size_px[1] == 0 {
            return Ok(false);
        }
        self.claim_resolve(gpu, enc)?;
        if !self.write_resolve_uniform(gpu, resolve.color_rgb, resolve.opacity)? {
            return Ok(false);
        }
        let bg = self.ensure_resolve_bg(gpu, mask_tex)?;
        let pipe = self.resolve_pipe;
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "shadow2d_standalone_resolve_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(resolve.target_color),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.set_bind_group(0, bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;
        Ok(true)
    }

    /// Releases all GPU resources owned by this [`Shadow2dPass`].
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        self.resolve_copies.destroy(gpu);
        self.resolve.destroy(gpu);
        for (_, _, bg) in self.palette_bg_cache {
            let _ = gpu.destroy_bind_group(bg);
        }
        for (_, bg) in self.rgba_bg_cache {
            let _ = gpu.destroy_bind_group(bg);
        }
        for (_, pipe) in self.resolve_depth_pipes {
            let _ = gpu.destroy_render_pipeline(pipe);
        }
        let _ = gpu.destroy_render_pipeline(self.resolve_pipe);
        let _ = gpu.destroy_shader(self.resolve_shader);
        let _ = gpu.destroy_render_pipeline(self.palette_pipe);
        let _ = gpu.destroy_shader(self.palette_shader);
        let _ = gpu.destroy_render_pipeline(self.rgba_pipe);
        let _ = gpu.destroy_shader(self.rgba_shader);
        let _ = gpu.destroy_render_pipeline(self.contact_pipe);
        let _ = gpu.destroy_shader(self.contact_shader);
        let _ = gpu.destroy_bind_group_layout(self.resolve_bgl);
        let _ = gpu.destroy_bind_group_layout(self.palette_tex_bgl);
        let _ = gpu.destroy_bind_group_layout(self.rgba_tex_bgl);
        let _ = gpu.destroy_bind_group_layout(self.pass_bgl);
        self.pass_copies.destroy(gpu);
        self.pass.destroy(gpu);
        self.ring.destroy(gpu)?;
        let _ = gpu.destroy_texture(self.mask_tex);
        for (_, tex) in self.retired_masks {
            let _ = gpu.destroy_texture(tex);
        }
        Ok(())
    }
}
