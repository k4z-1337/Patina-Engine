//! GPU-accelerated resolution-independent 2D SDF vector shapes (`RoundedRect`, `Circle`, `Ring`,
//! `Capsule`) with anti-aliased fill, stroke border, and soft drop shadow, plus deterministic
//! rotated 2D sprite & vector shape picking.

use bytemuck::{Pod, Zeroable};
use engine_gpu::BlendMode;
use serde::{Deserialize, Serialize};

use crate::renderer::Sprite2d;
use crate::sort_key::{Layer2d, SortKey2d};

/// Default per-frame capacity for instanced 2D SDF vector shapes.
pub const MAX_SDF_SHAPES_2D: u32 = 1024;

/// Supported analytic 2D signed-distance-field primitive types.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SdfShapeKind2d {
    /// Axis-aligned or rotated rectangle with optional per-corner radius (`param_px`).
    RoundedRect = 0,
    /// Solid or stroked circle (`half_extents_px = [radius, radius]`).
    Circle = 1,
    /// Annular ring (`half_extents_px = [outer_radius, outer_radius]`, `param_px = inner_radius`).
    Ring = 2,
    /// Line segment with rounded end-caps (`half_extents_px = [half_len, radius]`).
    Capsule = 3,
}

impl SdfShapeKind2d {
    #[must_use]
    const fn as_f32(self) -> f32 {
        match self {
            Self::RoundedRect => 0.0,
            Self::Circle => 1.0,
            Self::Ring => 2.0,
            Self::Capsule => 3.0,
        }
    }
}

/// One resolution-independent 2D vector shape drawn via analytic GPU SDF evaluation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VectorShape2d {
    /// Analytic SDF primitive kind.
    pub kind: SdfShapeKind2d,
    /// Center position in world pixels.
    pub center_px: [f32; 2],
    /// Local half-extents in world pixels:
    /// - `RoundedRect`: `[half_width, half_height]`
    /// - `Circle` / `Ring`: `[outer_radius, outer_radius]`
    /// - `Capsule`: `[half_segment_length, cap_radius]`
    pub half_extents_px: [f32; 2],
    /// Clockwise rotation around `center_px` in radians (`0.0` = axis-aligned).
    pub rotation_rad: f32,
    /// Shape-specific scalar parameter in world pixels (`corner_radius` for `RoundedRect`,
    /// `inner_radius` for `Ring`, unused for `Circle`/`Capsule`).
    pub param_px: f32,
    /// Border stroke thickness in world pixels centered on the shape perimeter (`0.0` = no stroke).
    pub stroke_width_px: f32,
    /// Edge anti-aliasing half-width in world pixels (`<= 0.0` uses automatic screen-space `fwidth`).
    pub aa_width_px: f32,
    /// Linear RGBA interior fill color.
    pub fill_rgba: [f32; 4],
    /// Linear RGBA border stroke color.
    pub stroke_rgba: [f32; 4],
    /// Linear RGBA drop shadow color (`alpha == 0.0` disables shadow).
    pub shadow_rgba: [f32; 4],
    /// World-space drop shadow offset in pixels (e.g. `[2.0, 3.0]`, preserved even when rotated).
    pub shadow_offset_px: [f32; 2],
    /// Soft drop shadow blur radius in world pixels.
    pub shadow_blur_px: f32,
    /// Logical render layer (`Layer2d::UI+` renders unlit on top of 2D lighting).
    pub layer: Layer2d,
    /// Blend pipeline (`AlphaBlend`/`PremultipliedAlpha` for standard compositing, `Additive` for glow).
    pub blend: BlendMode,
    /// Painter/Y-sort coordinate matching [`Sprite2d::sort_y`].
    pub sort_y: f32,
    /// Optional render-target pixel scissor rectangle `[x, y, width, height]` (`None` = full viewport).
    pub clip_rect_px: Option<[u32; 4]>,
    /// Deterministic tie-breaker ID.
    pub stable_id: u64,
}

#[inline]
const fn clean_f32(v: f32, lo: f32, hi: f32, def: f32) -> f32 {
    if v.is_finite() {
        if v < lo {
            lo
        } else if v > hi {
            hi
        } else {
            v
        }
    } else {
        def
    }
}

#[inline]
const fn clean_rgba(rgba: [f32; 4]) -> [f32; 4] {
    [
        clean_f32(rgba[0], 0.0, 16.0, 0.0),
        clean_f32(rgba[1], 0.0, 16.0, 0.0),
        clean_f32(rgba[2], 0.0, 16.0, 0.0),
        clean_f32(rgba[3], 0.0, 16.0, 0.0),
    ]
}

impl VectorShape2d {
    /// Creates a rounded rectangle from top-left `pos_px` and `size_px`.
    #[must_use]
    pub fn rounded_rect(
        pos_px: [f32; 2],
        size_px: [f32; 2],
        corner_radius_px: f32,
        fill_rgba: [f32; 4],
    ) -> Self {
        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };
        let px = if pos_px[0].is_finite() {
            f64::from(pos_px[0])
        } else {
            0.0
        };
        let py = if pos_px[1].is_finite() {
            f64::from(pos_px[1])
        } else {
            0.0
        };
        let sx = if size_px[0].is_finite() {
            f64::from(size_px[0]).max(0.0)
        } else {
            0.0
        };
        let sy = if size_px[1].is_finite() {
            f64::from(size_px[1]).max(0.0)
        } else {
            0.0
        };
        let half = [clamp_f32(sx * 0.5).max(0.0), clamp_f32(sy * 0.5).max(0.0)];
        let center = [clamp_f32(px + sx * 0.5), clamp_f32(py + sy * 0.5)];
        let max_r = half[0].min(half[1]);
        Self {
            kind: SdfShapeKind2d::RoundedRect,
            center_px: center,
            half_extents_px: half,
            rotation_rad: 0.0,
            param_px: clean_f32(corner_radius_px, 0.0, max_r, 0.0),
            stroke_width_px: 0.0,
            aa_width_px: 0.0,
            fill_rgba: clean_rgba(fill_rgba),
            stroke_rgba: [0.0; 4],
            shadow_rgba: [0.0; 4],
            shadow_offset_px: [0.0; 2],
            shadow_blur_px: 0.0,
            layer: Layer2d::UI,
            blend: BlendMode::AlphaBlend,
            sort_y: clamp_f32(py + sy),
            clip_rect_px: None,
            stable_id: 0,
        }
    }

    /// Creates a circle centered at `center_px` with `radius_px`.
    #[must_use]
    pub fn circle(center_px: [f32; 2], radius_px: f32, fill_rgba: [f32; 4]) -> Self {
        let cx = clean_f32(center_px[0], -f32::MAX, f32::MAX, 0.0);
        let cy = clean_f32(center_px[1], -f32::MAX, f32::MAX, 0.0);
        let r = clean_f32(radius_px, 0.0, f32::MAX, 0.0);
        #[allow(clippy::cast_possible_truncation)]
        let sort_y =
            (f64::from(cy) + f64::from(r)).clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
        Self {
            kind: SdfShapeKind2d::Circle,
            center_px: [cx, cy],
            half_extents_px: [r, r],
            rotation_rad: 0.0,
            param_px: 0.0,
            stroke_width_px: 0.0,
            aa_width_px: 0.0,
            fill_rgba: clean_rgba(fill_rgba),
            stroke_rgba: [0.0; 4],
            shadow_rgba: [0.0; 4],
            shadow_offset_px: [0.0; 2],
            shadow_blur_px: 0.0,
            layer: Layer2d::UI,
            blend: BlendMode::AlphaBlend,
            sort_y,
            clip_rect_px: None,
            stable_id: 0,
        }
    }

    /// Creates an annular ring centered at `center_px` with `outer_radius_px` and `inner_radius_px`.
    #[must_use]
    pub fn ring(
        center_px: [f32; 2],
        outer_radius_px: f32,
        inner_radius_px: f32,
        fill_rgba: [f32; 4],
    ) -> Self {
        let cx = clean_f32(center_px[0], -f32::MAX, f32::MAX, 0.0);
        let cy = clean_f32(center_px[1], -f32::MAX, f32::MAX, 0.0);
        let outer = clean_f32(outer_radius_px, 0.0, f32::MAX, 0.0);
        let inner = clean_f32(inner_radius_px, 0.0, outer, 0.0);
        #[allow(clippy::cast_possible_truncation)]
        let sort_y = (f64::from(cy) + f64::from(outer))
            .clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
        Self {
            kind: SdfShapeKind2d::Ring,
            center_px: [cx, cy],
            half_extents_px: [outer, outer],
            rotation_rad: 0.0,
            param_px: inner,
            stroke_width_px: 0.0,
            aa_width_px: 0.0,
            fill_rgba: clean_rgba(fill_rgba),
            stroke_rgba: [0.0; 4],
            shadow_rgba: [0.0; 4],
            shadow_offset_px: [0.0; 2],
            shadow_blur_px: 0.0,
            layer: Layer2d::UI,
            blend: BlendMode::AlphaBlend,
            sort_y,
            clip_rect_px: None,
            stable_id: 0,
        }
    }

    /// Creates an anti-aliased line segment with rounded end-caps from `a_px` to `b_px`.
    #[must_use]
    pub fn capsule(a_px: [f32; 2], b_px: [f32; 2], thickness_px: f32, fill_rgba: [f32; 4]) -> Self {
        let clean = |v: f32| -> f64 { if v.is_finite() { f64::from(v) } else { 0.0 } };
        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };
        let ax = clean(a_px[0]);
        let ay = clean(a_px[1]);
        let bx = clean(b_px[0]);
        let by = clean(b_px[1]);
        let dx = bx - ax;
        let dy = by - ay;
        let len = dx.hypot(dy);
        let radius_d = if thickness_px.is_finite() {
            f64::from(thickness_px.max(0.0)) * 0.5
        } else {
            0.0
        };
        let radius = clamp_f32(radius_d);
        let center = [clamp_f32((ax + bx) * 0.5), clamp_f32((ay + by) * 0.5)];
        #[allow(clippy::cast_possible_truncation)]
        let rot = if len.is_finite() && len > 1e-6 {
            dy.atan2(dx) as f32
        } else {
            0.0
        };
        Self {
            kind: SdfShapeKind2d::Capsule,
            center_px: center,
            half_extents_px: [clamp_f32(len * 0.5).max(0.0), radius.max(0.0)],
            rotation_rad: rot,
            param_px: 0.0,
            stroke_width_px: 0.0,
            aa_width_px: 0.0,
            fill_rgba: clean_rgba(fill_rgba),
            stroke_rgba: [0.0; 4],
            shadow_rgba: [0.0; 4],
            shadow_offset_px: [0.0; 2],
            shadow_blur_px: 0.0,
            layer: Layer2d::UI,
            blend: BlendMode::AlphaBlend,
            sort_y: clamp_f32(ay.max(by) + radius_d),
            clip_rect_px: None,
            stable_id: 0,
        }
    }

    /// Assigns an optional hardware scissor clip rectangle `[x, y, width, height]` in target pixels.
    #[must_use]
    pub const fn with_clip_rect(mut self, clip_rect_px: Option<[u32; 4]>) -> Self {
        self.clip_rect_px = clip_rect_px;
        self
    }

    /// Attaches a crisp anti-aliased border stroke centered on the shape boundary.
    #[must_use]
    pub const fn with_stroke(mut self, width_px: f32, rgba: [f32; 4]) -> Self {
        self.stroke_width_px = clean_f32(width_px, 0.0, 1.0e6, 0.0);
        self.stroke_rgba = clean_rgba(rgba);
        self
    }

    /// Attaches a soft world-aligned drop shadow beneath the shape.
    #[must_use]
    pub const fn with_shadow(mut self, offset_px: [f32; 2], blur_px: f32, rgba: [f32; 4]) -> Self {
        self.shadow_offset_px = [
            clean_f32(offset_px[0], -1.0e6, 1.0e6, 0.0),
            clean_f32(offset_px[1], -1.0e6, 1.0e6, 0.0),
        ];
        self.shadow_blur_px = clean_f32(blur_px, 0.0, 1.0e6, 0.0);
        self.shadow_rgba = clean_rgba(rgba);
        self
    }

    /// Sets clockwise rotation in radians around `center_px`.
    #[must_use]
    pub const fn with_rotation(mut self, rotation_rad: f32) -> Self {
        self.rotation_rad = clean_f32(rotation_rad, -f32::MAX, f32::MAX, 0.0);
        self
    }

    /// Sets explicit edge anti-aliasing half-width in world pixels (`0.0` = automatic `fwidth`).
    #[must_use]
    pub const fn with_aa(mut self, aa_width_px: f32) -> Self {
        self.aa_width_px = clean_f32(aa_width_px, 0.0, 1.0e6, 0.0);
        self
    }

    /// Sets the logical render layer (`Layer2d::UI+` renders unlit on top of 2D lighting).
    #[must_use]
    pub const fn with_layer(mut self, layer: Layer2d) -> Self {
        self.layer = layer;
        self
    }

    /// Sets the blend mode (`AlphaBlend` or `Additive`).
    #[must_use]
    pub const fn with_blend(mut self, blend: BlendMode) -> Self {
        self.blend = blend;
        self
    }

    /// Sets the painter/Y-sort coordinate.
    #[must_use]
    pub const fn with_sort_y(mut self, sort_y: f32) -> Self {
        self.sort_y = clean_f32(sort_y, -f32::MAX, f32::MAX, 0.0);
        self
    }

    /// Sets the deterministic tie-breaker ID.
    #[must_use]
    pub const fn with_stable_id(mut self, stable_id: u64) -> Self {
        self.stable_id = stable_id;
        self
    }

    /// Evaluates the exact analytic signed distance in world pixels (`<= 0` inside the shape),
    /// matching [`SDF_SHAPE_2D_WGSL`] and [`pack_gpu_sdf_shape`] sanitization identically.
    #[must_use]
    pub fn signed_distance_px(&self, world_px: [f32; 2]) -> f32 {
        if !world_px[0].is_finite() || !world_px[1].is_finite() {
            return f32::INFINITY;
        }
        let cx = if self.center_px[0].is_finite() {
            f64::from(self.center_px[0])
        } else {
            0.0
        };
        let cy = if self.center_px[1].is_finite() {
            f64::from(self.center_px[1])
        } else {
            0.0
        };
        let dx = f64::from(world_px[0]) - cx;
        let dy = f64::from(world_px[1]) - cy;
        let clean_rot = if self.rotation_rad.is_finite() {
            f64::from(self.rotation_rad).rem_euclid(std::f64::consts::TAU)
        } else {
            0.0
        };
        let (s, c) = clean_rot.sin_cos();
        // Inverse of forward rotation R(x, y) = (x*c - y*s, x*s + y*c).
        let lx = dx * c + dy * s;
        let ly = -dx * s + dy * c;
        let hx = if self.half_extents_px[0].is_finite() {
            f64::from(self.half_extents_px[0].clamp(0.0, 1.0e9))
        } else {
            0.0
        };
        let hy = if self.half_extents_px[1].is_finite() {
            f64::from(self.half_extents_px[1].clamp(0.0, 1.0e9))
        } else {
            0.0
        };
        let param = if self.param_px.is_finite() {
            f64::from(self.param_px)
        } else {
            0.0
        };

        let dist_d = match self.kind {
            SdfShapeKind2d::RoundedRect => {
                let r = param.clamp(0.0, hx.min(hy));
                let qx = lx.abs() - (hx - r).max(0.0);
                let qy = ly.abs() - (hy - r).max(0.0);
                let outside = qx.max(0.0).hypot(qy.max(0.0));
                let inside = qx.max(qy).min(0.0);
                outside + inside - r
            }
            SdfShapeKind2d::Circle => lx.hypot(ly) - hx,
            SdfShapeKind2d::Ring => {
                let inner = param.clamp(0.0, hx);
                let mid = 0.5 * (hx + inner);
                let half_t = 0.5 * (hx - inner).max(0.0);
                (lx.hypot(ly) - mid).abs() - half_t
            }
            SdfShapeKind2d::Capsule => {
                let px = lx - lx.clamp(-hx, hx);
                px.hypot(ly) - hy
            }
        };
        #[allow(clippy::cast_possible_truncation)]
        {
            dist_d.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
        }
    }

    /// Returns `true` when `world_px` lies inside the shape's visible filled or stroked footprint
    /// (honoring `SDF_SHAPE_2D_WGSL` fill & stroke alpha visibility rules).
    #[must_use]
    pub fn contains_point(&self, world_px: [f32; 2]) -> bool {
        let has_fill = self.fill_rgba[3].is_finite() && self.fill_rgba[3] > 0.0005;
        let stroke_w = if self.stroke_width_px.is_finite() {
            self.stroke_width_px.clamp(0.0, 1.0e6)
        } else {
            0.0
        };
        let has_stroke =
            stroke_w > 0.001 && self.stroke_rgba[3].is_finite() && self.stroke_rgba[3] > 0.0001;
        if !has_fill && !has_stroke {
            return false;
        }
        let dist = self.signed_distance_px(world_px);
        if !dist.is_finite() {
            return false;
        }
        let half_stroke = if has_stroke { stroke_w * 0.5 } else { 0.0 };
        if has_fill {
            dist <= half_stroke
        } else {
            dist.abs() <= half_stroke
        }
    }
}

/// GPU per-instance 2D SDF vector shape payload (`112` bytes, `VertexStepMode::Instance`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuSdfShape2d {
    /// `[center_x, center_y, half_x, half_y]`.
    pub center_half: [f32; 4],
    /// `[cos(rot), sin(rot), kind_as_f32, param_px]`.
    pub rot_kind_param: [f32; 4],
    /// `[stroke_width_px, aa_width_px, shadow_blur_px, quad_pad_px]`.
    pub stroke_aa_shadow: [f32; 4],
    /// `[shadow_offset_x, shadow_offset_y, 0.0, 0.0]`.
    pub shadow_offset_pad: [f32; 4],
    /// Linear RGBA fill color.
    pub fill_rgba: [f32; 4],
    /// Linear RGBA stroke color.
    pub stroke_rgba: [f32; 4],
    /// Linear RGBA drop shadow color.
    pub shadow_rgba: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuSdfShape2d>() == 112);
};

/// Packs a [`VectorShape2d`] into its `112`-byte GPU instance payload relative to `cam_origin_f64`
/// (exact `f64` camera-relative subtraction for `+100 km` precision) with conservative quad padding
/// so strokes, anti-aliasing fringes, capsule end-caps, and drop shadows never clip.
#[must_use]
pub fn pack_gpu_sdf_shape_rel(shape: &VectorShape2d, cam_origin_f64: [f64; 2]) -> GpuSdfShape2d {
    let fin = |v: f32, def: f32| -> f32 { if v.is_finite() { v } else { def } };
    let fin_clamp = |v: f32, lo: f32, hi: f32, def: f32| -> f32 {
        if v.is_finite() { v.clamp(lo, hi) } else { def }
    };
    let clean_rot = if shape.rotation_rad.is_finite() {
        f64::from(shape.rotation_rad).rem_euclid(std::f64::consts::TAU)
    } else {
        0.0
    };
    let (rot_sin_f64, rot_cos_f64) = clean_rot.sin_cos();
    #[allow(clippy::cast_possible_truncation)]
    let (rot_sin, rot_cos) = (rot_sin_f64 as f32, rot_cos_f64 as f32);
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
    #[allow(clippy::cast_possible_truncation)]
    let cx = if shape.center_px[0].is_finite() {
        (f64::from(shape.center_px[0]) - ox).clamp(-1.0e12, 1.0e12) as f32
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let cy = if shape.center_px[1].is_finite() {
        (f64::from(shape.center_px[1]) - oy).clamp(-1.0e12, 1.0e12) as f32
    } else {
        0.0
    };
    let hx = fin_clamp(shape.half_extents_px[0], 0.0, 1.0e9, 0.0);
    let hy = fin_clamp(shape.half_extents_px[1], 0.0, 1.0e9, 0.0);
    let stroke_w = fin_clamp(shape.stroke_width_px, 0.0, 1.0e6, 0.0);
    let aa_w = fin_clamp(shape.aa_width_px, 0.0, 1.0e6, 1.25);
    let clean_shadow_rgba = shape.shadow_rgba.map(|c| fin_clamp(c, 0.0, 16.0, 0.0));
    let shadow_ox = fin_clamp(shape.shadow_offset_px[0], -1.0e6, 1.0e6, 0.0);
    let shadow_oy = fin_clamp(shape.shadow_offset_px[1], -1.0e6, 1.0e6, 0.0);
    let shadow_blur = if clean_shadow_rgba[3] > 0.0001 {
        fin_clamp(shape.shadow_blur_px, 0.0, 1.0e6, 0.0)
    } else {
        0.0
    };
    let shadow_reach = if clean_shadow_rgba[3] > 0.0001 {
        shadow_ox.abs().hypot(shadow_oy.abs()) + shadow_blur * 1.5
    } else {
        0.0
    };
    // Capsules extend by cap radius `hy` past `±hx` along local X.
    let cap_extra = if matches!(shape.kind, SdfShapeKind2d::Capsule) {
        hy
    } else {
        0.0
    };
    let quad_pad = cap_extra + stroke_w * 0.5 + aa_w.max(1.5) + shadow_reach + 2.0;

    GpuSdfShape2d {
        center_half: [cx, cy, hx, hy],
        rot_kind_param: [
            rot_cos,
            rot_sin,
            shape.kind.as_f32(),
            fin(shape.param_px, 0.0),
        ],
        stroke_aa_shadow: [stroke_w, aa_w, shadow_blur, quad_pad],
        shadow_offset_pad: [shadow_ox, shadow_oy, 0.0, 0.0],
        fill_rgba: shape.fill_rgba.map(|c| fin_clamp(c, 0.0, 16.0, 0.0)),
        stroke_rgba: shape.stroke_rgba.map(|c| fin_clamp(c, 0.0, 16.0, 0.0)),
        shadow_rgba: clean_shadow_rgba,
    }
}

/// Packs a [`VectorShape2d`] into its `112`-byte GPU instance payload at world origin `[0.0, 0.0]`.
#[must_use]
pub fn pack_gpu_sdf_shape(shape: &VectorShape2d) -> GpuSdfShape2d {
    pack_gpu_sdf_shape_rel(shape, [0.0, 0.0])
}

/// WebGL2 / WebGPU / Vulkan portable instanced 2D SDF vector shape shader.
///
/// Outputs premultiplied RGBA `(rgb * a, a)` so the same fragment shader drives both
/// `BlendMode::PremultipliedAlpha` and `BlendMode::Additive` with zero edge fringing.
pub const SDF_SHAPE_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;

struct InstIn {
    @location(0) center_half: vec4<f32>,
    @location(1) rot_kind_param: vec4<f32>,
    @location(2) stroke_aa_shadow: vec4<f32>,
    @location(3) shadow_offset_pad: vec4<f32>,
    @location(4) fill_rgba: vec4<f32>,
    @location(5) stroke_rgba: vec4<f32>,
    @location(6) shadow_rgba: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) local_pos: vec2<f32>,
    @location(1) half_kind_param: vec4<f32>,
    @location(2) stroke_aa_blur: vec4<f32>,
    @location(3) shadow_local_off: vec2<f32>,
    @location(4) fill_rgba: vec4<f32>,
    @location(5) stroke_rgba: vec4<f32>,
    @location(6) shadow_rgba: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    let corner = corners[vid];
    let pad = inst.stroke_aa_shadow.w;
    let expand_half = inst.center_half.zw + vec2<f32>(pad, pad);
    let local_p = corner * expand_half;
    let c = inst.rot_kind_param.x;
    let s = inst.rot_kind_param.y;
    let rel_px = inst.center_half.xy
        + vec2<f32>(local_p.x * c - local_p.y * s, local_p.x * s + local_p.y * c);
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    // Rotate world drop-shadow offset into local shape coordinates so shadow direction stays world-aligned.
    let sh = inst.shadow_offset_pad.xy;
    let sh_local = vec2<f32>(sh.x * c + sh.y * s, -sh.x * s + sh.y * c);

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.local_pos = local_p;
    out.half_kind_param = vec4<f32>(
        inst.center_half.z,
        inst.center_half.w,
        inst.rot_kind_param.z,
        inst.rot_kind_param.w,
    );
    out.stroke_aa_blur = vec4<f32>(
        inst.stroke_aa_shadow.x,
        inst.stroke_aa_shadow.y,
        inst.stroke_aa_shadow.z,
        0.0,
    );
    out.shadow_local_off = sh_local;
    out.fill_rgba = inst.fill_rgba;
    out.stroke_rgba = inst.stroke_rgba;
    out.shadow_rgba = inst.shadow_rgba;
    return out;
}

fn eval_sdf(p: vec2<f32>, half_ext: vec2<f32>, kind: f32, param: f32) -> f32 {
    if (kind < 0.5) {
        let r = clamp(param, 0.0, min(half_ext.x, half_ext.y));
        let q = abs(p) - max(half_ext - vec2<f32>(r, r), vec2<f32>(0.0));
        return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
    }
    if (kind < 1.5) {
        return length(p) - half_ext.x;
    }
    if (kind < 2.5) {
        let inner = clamp(param, 0.0, half_ext.x);
        let mid = 0.5 * (half_ext.x + inner);
        let half_t = 0.5 * max(half_ext.x - inner, 0.0);
        return abs(length(p) - mid) - half_t;
    }
    let px = p.x - clamp(p.x, -half_ext.x, half_ext.x);
    return length(vec2<f32>(px, p.y)) - half_ext.y;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let half_ext = in.half_kind_param.xy;
    let kind = in.half_kind_param.z;
    let param = in.half_kind_param.w;
    let d = eval_sdf(in.local_pos, half_ext, kind, param);
    let auto_aa = max(fwidth(d) * 0.75, 0.5);
    let aa = select(auto_aa, in.stroke_aa_blur.y, in.stroke_aa_blur.y > 0.0);

    var out_rgb = vec3<f32>(0.0);
    var out_a = 0.0;

    if (in.shadow_rgba.a > 0.0001) {
        let d_sh = eval_sdf(in.local_pos - in.shadow_local_off, half_ext, kind, param);
        let blur = max(in.stroke_aa_blur.z, aa);
        let sh_cov = 1.0 - smoothstep(-blur, blur, d_sh);
        let sh_a = in.shadow_rgba.a * sh_cov;
        out_rgb = in.shadow_rgba.rgb * sh_a;
        out_a = sh_a;
    }

    let fill_cov = 1.0 - smoothstep(-aa, aa, d);
    let fill_a = in.fill_rgba.a * fill_cov;
    out_rgb = in.fill_rgba.rgb * fill_a + out_rgb * (1.0 - fill_a);
    out_a = fill_a + out_a * (1.0 - fill_a);

    let stroke_w = max(in.stroke_aa_blur.x, 0.0);
    if (stroke_w > 0.0001 && in.stroke_rgba.a > 0.0001) {
        let d_stroke = abs(d) - stroke_w * 0.5;
        let stroke_cov = 1.0 - smoothstep(-aa, aa, d_stroke);
        let stroke_a = in.stroke_rgba.a * stroke_cov;
        out_rgb = in.stroke_rgba.rgb * stroke_a + out_rgb * (1.0 - stroke_a);
        out_a = stroke_a + out_a * (1.0 - stroke_a);
    }

    if (out_a <= 0.0005) {
        discard;
    }
    return vec4<f32>(out_rgb, out_a);
}
"#;

/// Result of picking a [`Sprite2d`] at a world-pixel coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PickHit2d {
    /// Index of the hit sprite inside the submitted `sprites` slice.
    pub sprite_index: u32,
    /// [`Sprite2d::stable_id`] of the hit sprite.
    pub stable_id: u64,
    /// Normalized local quad UV `[u, v]` in `[0, 1]` respecting `flip_x` / `flip_y` and `uv_rect`.
    pub local_uv: [f32; 2],
    /// Exact 64-bit painter sort key used to order front-to-back hits.
    pub sort_key: SortKey2d,
}

/// Result of picking a [`VectorShape2d`] at a world-pixel coordinate.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShapePickHit2d {
    /// Index of the hit shape inside the submitted `shapes` slice.
    pub shape_index: u32,
    /// [`VectorShape2d::stable_id`] of the hit shape.
    pub stable_id: u64,
    /// Signed distance in world pixels at the query point (`<= stroke_width * 0.5`).
    pub signed_distance_px: f32,
    /// Exact 64-bit painter sort key used to order front-to-back hits.
    pub sort_key: SortKey2d,
}

/// Tests whether `world_px` lies inside the oriented/sheared bounding quad of `sprite` (honoring
/// `sprite.pivot_uv` with `flip_x`/`flip_y` mirroring and `sprite.sway_shear_x`, matching
/// `Renderer2d`) and returns the sampled texture UV on hit.
#[must_use]
pub fn sprite_contains_world_point(sprite: &Sprite2d, world_px: [f32; 2]) -> Option<[f32; 2]> {
    if !world_px[0].is_finite()
        || !world_px[1].is_finite()
        || !sprite.pos_px[0].is_finite()
        || !sprite.pos_px[1].is_finite()
        || !sprite.size_px[0].is_finite()
        || !sprite.size_px[1].is_finite()
        || !sprite.rotation_rad.is_finite()
        || !sprite.sway_shear_x.is_finite()
        || !sprite.pivot_uv[0].is_finite()
        || !sprite.pivot_uv[1].is_finite()
        || !sprite.uv_rect.iter().all(|v| v.is_finite())
    {
        return None;
    }
    let w = sprite.size_px[0];
    let h = sprite.size_px[1];
    if w <= 0.0 || h <= 0.0 {
        return None;
    }
    let [pu, pv] = sprite.effective_pivot_uv();
    let w_d = f64::from(w);
    let h_d = f64::from(h);
    let pu_d = f64::from(pu);
    let pv_d = f64::from(pv);
    let dx = (f64::from(world_px[0]) - f64::from(sprite.pos_px[0])) - pu_d * w_d;
    let dy = (f64::from(world_px[1]) - f64::from(sprite.pos_px[1])) - pv_d * h_d;
    let (s, c) = f64::from(sprite.rotation_rad).sin_cos();
    // Exact `f64` inverse of shader rotation + sway shear around the effective pivot anchor.
    let rx = dx * c + dy * s;
    let ly = -dx * s + dy * c;
    let lx = if sprite.sway_shear_x == 0.0 {
        rx
    } else {
        rx - f64::from(sprite.sway_shear_x) * ly
    };
    if !lx.is_finite() || !ly.is_finite() {
        return None;
    }
    let corner_u_d = (lx / w_d) + pu_d;
    let corner_v_d = (ly / h_d) + pv_d;
    if !corner_u_d.is_finite()
        || !corner_v_d.is_finite()
        || !(0.0..=1.0).contains(&corner_u_d)
        || !(0.0..=1.0).contains(&corner_v_d)
    {
        return None;
    }
    #[allow(clippy::cast_possible_truncation)]
    let corner_u = corner_u_d as f32;
    #[allow(clippy::cast_possible_truncation)]
    let corner_v = corner_v_d as f32;
    let [u0, v0, u1, v1] = sprite.uv_rect;
    let (fu0, fu1) = if sprite.flip_x { (u1, u0) } else { (u0, u1) };
    let (fv0, fv1) = if sprite.flip_y { (v1, v0) } else { (v0, v1) };
    Some([fu0 + (fu1 - fu0) * corner_u, fv0 + (fv1 - fv0) * corner_v])
}

/// Returns all sprites containing `world_px`, sorted strictly **front-to-back** (the exact reverse
/// of [`crate::Renderer2d`]'s deterministic `(SortKey2d, stable_id)` painter draw order).
#[must_use]
pub fn pick_sprites_2d(world_px: [f32; 2], sprites: &[Sprite2d]) -> Vec<PickHit2d> {
    let anchors = crate::renderer::collect_shared_group_anchors_2d(sprites.iter().enumerate());
    let mut hits = Vec::new();
    for (seq, sprite) in sprites.iter().enumerate() {
        let Some(local_uv) = sprite_contains_world_point(sprite, world_px) else {
            continue;
        };
        let Ok(sprite_index) = u32::try_from(seq) else {
            break;
        };
        let sort_key = crate::renderer::resolve_sprite_sort_key_2d(sprite, seq, &anchors);
        hits.push(PickHit2d {
            sprite_index,
            stable_id: sprite.stable_id,
            local_uv,
            sort_key,
        });
    }
    // Highest (SortKey2d, stable_id) draws last = topmost visible sprite!
    hits.sort_unstable_by_key(|a| std::cmp::Reverse((a.sort_key, a.stable_id)));
    hits
}

/// Returns the single topmost visible sprite at `world_px`, matching [`crate::Renderer2d`].
#[must_use]
pub fn pick_top_sprite_2d(world_px: [f32; 2], sprites: &[Sprite2d]) -> Option<PickHit2d> {
    pick_sprites_2d(world_px, sprites).into_iter().next()
}

/// Returns all [`VectorShape2d`]s containing `world_px`, sorted strictly **front-to-back**.
#[must_use]
pub fn pick_shapes_2d(world_px: [f32; 2], shapes: &[VectorShape2d]) -> Vec<ShapePickHit2d> {
    if !world_px[0].is_finite() || !world_px[1].is_finite() {
        return Vec::new();
    }
    let mut hits = Vec::new();
    for (seq, shape) in shapes.iter().enumerate() {
        if !shape.contains_point(world_px) {
            continue;
        }
        let dist = shape.signed_distance_px(world_px);
        let Ok(shape_index) = u32::try_from(seq) else {
            break;
        };
        let seq_u16 = u16::try_from(seq.min(usize::from(u16::MAX))).unwrap_or(u16::MAX);
        let sort_key = SortKey2d::new(shape.layer, shape.blend, shape.sort_y, 0, seq_u16);
        hits.push(ShapePickHit2d {
            shape_index,
            stable_id: shape.stable_id,
            signed_distance_px: dist,
            sort_key,
        });
    }
    hits.sort_unstable_by_key(|a| std::cmp::Reverse((a.sort_key, a.stable_id)));
    hits
}

/// Returns the single topmost [`VectorShape2d`] at `world_px`.
#[must_use]
pub fn pick_top_shape_2d(world_px: [f32; 2], shapes: &[VectorShape2d]) -> Option<ShapePickHit2d> {
    pick_shapes_2d(world_px, shapes).into_iter().next()
}

#[cfg(test)]
mod tests {
    use std::f32::consts::{FRAC_PI_2, FRAC_PI_4};

    use engine_gpu::TextureSlotHandle;

    use super::*;

    #[test]
    fn analytic_sdf_primitives_match_exact_geometry() {
        // 1. RoundedRect: [10..50] x [20..40], radius 5.
        let rect = VectorShape2d::rounded_rect([10.0, 20.0], [40.0, 20.0], 5.0, [1.0; 4]);
        assert!((rect.signed_distance_px([30.0, 30.0]) - (-10.0)).abs() < 1e-4);
        assert!(rect.signed_distance_px([30.0, 20.0]).abs() < 1e-4);
        // Corner (10, 20) is outside a radius-5 rounded corner by 5*(sqrt(2)-1) ≈ 2.071.
        let corner_d = rect.signed_distance_px([10.0, 20.0]);
        assert!((corner_d - (5.0 * (2.0_f32.sqrt() - 1.0))).abs() < 1e-4);
        assert!(!rect.contains_point([10.0, 20.0]));

        // 2. Circle: center (50, 50), radius 12.
        let circ = VectorShape2d::circle([50.0, 50.0], 12.0, [1.0; 4]);
        assert!((circ.signed_distance_px([50.0, 50.0]) - (-12.0)).abs() < 1e-4);
        assert!(circ.signed_distance_px([62.0, 50.0]).abs() < 1e-4);
        assert!((circ.signed_distance_px([65.0, 50.0]) - 3.0).abs() < 1e-4);

        // 3. Ring: outer 20, inner 12. Center is outside (+12), mid-band r=16 is inside (-4).
        let ring = VectorShape2d::ring([0.0, 0.0], 20.0, 12.0, [1.0; 4]);
        assert!((ring.signed_distance_px([0.0, 0.0]) - 12.0).abs() < 1e-4);
        assert!((ring.signed_distance_px([16.0, 0.0]) - (-4.0)).abs() < 1e-4);
        assert!(ring.signed_distance_px([20.0, 0.0]).abs() < 1e-4);
        assert!(ring.signed_distance_px([12.0, 0.0]).abs() < 1e-4);
        assert!(!ring.contains_point([0.0, 0.0]));
        assert!(ring.contains_point([16.0, 0.0]));

        // 4. Diagonal Capsule from (10, 10) to (30, 30), thickness 6 (radius 3).
        let cap = VectorShape2d::capsule([10.0, 10.0], [30.0, 30.0], 6.0, [1.0; 4]);
        assert!((cap.signed_distance_px([20.0, 20.0]) - (-3.0)).abs() < 1e-4);
        assert!((cap.signed_distance_px([10.0, 10.0]) - (-3.0)).abs() < 1e-4);
        // Point 3px past endpoint (30,30) along (1,1)/sqrt(2) lies right on the cap boundary.
        let s = 3.0 / 2.0_f32.sqrt();
        assert!(cap.signed_distance_px([30.0 + s, 30.0 + s]).abs() < 1e-3);
        assert!(!cap.contains_point([10.0, 30.0]));
    }

    #[test]
    fn rotated_sprite_picking_honors_rotation_flip_and_painter_order() {
        let dummy_tex = TextureSlotHandle::invalid();

        // Back sprite (sort_y = 40), axis-aligned [20..60] x [20..40].
        let mut back = Sprite2d::new(dummy_tex, [20.0, 20.0], [40.0, 20.0]);
        back.sort_y = 40.0;
        back.stable_id = 10;

        // Front sprite (sort_y = 80), 40x10 rotated 90 degrees around center (40, 30) -> spans x=[35..45], y=[10..50]!
        let mut front = Sprite2d::new(dummy_tex, [20.0, 25.0], [40.0, 10.0]);
        front.rotation_rad = FRAC_PI_2;
        front.flip_x = true;
        front.sort_y = 80.0;
        front.stable_id = 20;

        // Submitted OUT of order (front first, back second) to verify SortKey2d ordering!
        let sprites = [front, back];

        // Overlap point (40, 30): BOTH hit, front (stable_id=20) MUST win!
        let hits = pick_sprites_2d([40.0, 30.0], &sprites);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].stable_id, 20);
        assert_eq!(hits[1].stable_id, 10);

        // Point (40, 14): inside rotated vertical bar of `front`, outside `back`!
        let top_tip = pick_top_sprite_2d([40.0, 14.0], &sprites).expect("rotated tip must hit");
        assert_eq!(top_tip.stable_id, 20);
        // Rotated +90 deg CW: local (-X) maps to world (-Y, top), and flip_x reverses u so u≈0.9!
        assert!(
            top_tip.local_uv[0] > 0.8,
            "flip_x should invert u near top tip, got {:?}",
            top_tip.local_uv
        );

        // Point (25, 30): inside unrotated `back`, OUTSIDE rotated `front`!
        let side = pick_top_sprite_2d([25.0, 30.0], &sprites).expect("back sprite must hit");
        assert_eq!(side.stable_id, 10);

        // Rotated shape picking test (45-deg diamond rect).
        let diamond = VectorShape2d::rounded_rect([40.0, 40.0], [20.0, 20.0], 0.0, [1.0; 4])
            .with_rotation(FRAC_PI_4)
            .with_stable_id(99);
        // Center is (50, 50); 45-deg rotated square reaches (50 + 10*sqrt(2), 50) ≈ (64.14, 50).
        assert!(pick_top_shape_2d([63.0, 50.0], &[diamond]).is_some());
        assert!(pick_top_shape_2d([60.0, 60.0], &[diamond]).is_none());
    }
}
