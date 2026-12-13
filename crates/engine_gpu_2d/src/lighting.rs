//! Removable dual-tier dynamic 2D lighting feature (`RenderFeature`) with hard/soft penumbra
//! shadows and directional 2D spotlight cones.
//!
//! - On `Tier1WebGpuCore` / `Tier2` / `Tier3` (`has_compute && has_storage_buffers`):
//!   a `@compute` pass preprocesses active [`PointLight2d`]s (clamping radii, premultiplying
//!   intensity, writing `var<storage, read_write>`) and the lit-composite shader reads from
//!   the resulting storage buffer.
//! - On `Tier0WebGl2Compat` (WebGL2 / GLES 3.0): CPU performs the exact same preprocessing
//!   and uploads the uniform block to a GLSL ES 3.00-verified fragment shader.
//! - Setting [`PointLight2d::source_radius_px`] `> 0.0` enables analytic 2D area-light soft
//!   penumbra shadows (with `0.0` preserving crisp 1-ray pixel-art hard shadows); setting
//!   [`PointLight2d::spot_outer_half_angle_rad`] `< PI` enables smooth Hermite 2D spotlight cones.
//! - Disabling or unregistering [`DynamicLighting2dFeature`] leaves core 2D rendering valid
//!   with zero edits to core code.

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    DeclaredPass, DeclaredTarget, FeatureManifest, GpuTier, PassKind, RenderFeature, TextureFormat,
};
use serde::{Deserialize, Serialize};

/// Maximum dynamic 2D point/spot lights evaluated per frame.
pub const MAX_LIGHTS_2D: usize = 16;

/// Maximum 2D shadow-caster occluder line segments evaluated per frame.
pub const MAX_SHADOW_SEGMENTS_2D: usize = 32;

/// One 2D opaque shadow-casting line segment in logical scene-pixel coordinates.
#[derive(Debug, Default, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShadowSegment2d {
    /// Segment start endpoint `(x, y)` in scene-pixel coordinates.
    pub a_px: [f32; 2],
    /// Segment end endpoint `(x, y)` in scene-pixel coordinates.
    pub b_px: [f32; 2],
}

impl ShadowSegment2d {
    /// Creates a shadow segment connecting `a_px` and `b_px`.
    #[must_use]
    pub const fn new(a_px: [f32; 2], b_px: [f32; 2]) -> Self {
        Self { a_px, b_px }
    }

    /// Creates the four perimeter shadow segments for an axis-aligned rectangle `(x, y, w, h)`.
    #[must_use]
    pub fn from_rect(pos_px: [f32; 2], size_px: [f32; 2]) -> [Self; 4] {
        let f0 = |v: f32| if v.is_finite() { f64::from(v) } else { 0.0 };
        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };
        let x0_d = f0(pos_px[0]);
        let y0_d = f0(pos_px[1]);
        let x0 = clamp_f32(x0_d);
        let y0 = clamp_f32(y0_d);
        let x1 = clamp_f32(x0_d + f0(size_px[0]));
        let y1 = clamp_f32(y0_d + f0(size_px[1]));
        [
            Self::new([x0, y0], [x1, y0]),
            Self::new([x1, y0], [x1, y1]),
            Self::new([x1, y1], [x0, y1]),
            Self::new([x0, y1], [x0, y0]),
        ]
    }
}

/// CPU mirror of the GPU 2D hard ray-segment shadow occlusion test (`true` if `seg` blocks `origin -> target`).
#[must_use]
pub fn segment_occludes_ray_2d(origin: [f32; 2], target: [f32; 2], seg: ShadowSegment2d) -> bool {
    if !origin[0].is_finite()
        || !origin[1].is_finite()
        || !target[0].is_finite()
        || !target[1].is_finite()
        || !seg.a_px[0].is_finite()
        || !seg.a_px[1].is_finite()
        || !seg.b_px[0].is_finite()
        || !seg.b_px[1].is_finite()
    {
        return false;
    }
    let dx = f64::from(target[0]) - f64::from(origin[0]);
    let dy = f64::from(target[1]) - f64::from(origin[1]);
    let ex = f64::from(seg.b_px[0]) - f64::from(seg.a_px[0]);
    let ey = f64::from(seg.b_px[1]) - f64::from(seg.a_px[1]);
    let denom = dx * ey - dy * ex;
    if !denom.is_finite() || denom.abs() <= 1e-4 {
        return false;
    }
    let qx = f64::from(seg.a_px[0]) - f64::from(origin[0]);
    let qy = f64::from(seg.a_px[1]) - f64::from(origin[1]);
    let t = (qx * ey - qy * ex) / denom;
    let u = (qx * dy - qy * dx) / denom;
    t.is_finite() && u.is_finite() && t > 0.002 && t < 0.998 && (0.0..=1.0).contains(&u)
}

/// CPU mirror of the GPU analytic 2D disk-segment soft penumbra occlusion fraction (`0.0` = lit, `1.0` = full umbra).
///
/// When `source_radius_px <= 0.01`, reduces identically to [`segment_occludes_ray_2d`].
#[must_use]
pub fn segment_penumbra_occlusion_2d(
    light_pos: [f32; 2],
    source_radius_px: f32,
    frag_px: [f32; 2],
    seg: ShadowSegment2d,
) -> f32 {
    if !source_radius_px.is_finite()
        || !light_pos[0].is_finite()
        || !light_pos[1].is_finite()
        || !frag_px[0].is_finite()
        || !frag_px[1].is_finite()
        || !seg.a_px[0].is_finite()
        || !seg.a_px[1].is_finite()
        || !seg.b_px[0].is_finite()
        || !seg.b_px[1].is_finite()
    {
        return 0.0;
    }
    if source_radius_px <= 0.01 {
        return if segment_occludes_ray_2d(light_pos, frag_px, seg) {
            1.0
        } else {
            0.0
        };
    }
    let tlx = f64::from(light_pos[0]) - f64::from(frag_px[0]);
    let tly = f64::from(light_pos[1]) - f64::from(frag_px[1]);
    let dist = tlx.hypot(tly);
    let src_r = f64::from(source_radius_px);
    if !dist.is_finite() || dist <= src_r + 0.01 {
        return 0.0;
    }
    let fwd_x = tlx / dist;
    let fwd_y = tly / dist;
    let perp_x = -fwd_y;
    let perp_y = fwd_x;

    let rax = f64::from(seg.a_px[0]) - f64::from(frag_px[0]);
    let ray = f64::from(seg.a_px[1]) - f64::from(frag_px[1]);
    let rbx = f64::from(seg.b_px[0]) - f64::from(frag_px[0]);
    let rby = f64::from(seg.b_px[1]) - f64::from(frag_px[1]);

    let mut ax = rax * fwd_x + ray * fwd_y;
    let mut ay = rax * perp_x + ray * perp_y;
    let mut bx = rbx * fwd_x + rby * fwd_y;
    let mut by = rbx * perp_x + rby * perp_y;

    let eps = 0.05_f64;
    let x_max = dist - 0.05;
    if (ax <= eps && bx <= eps) || (ax >= x_max && bx >= x_max) {
        return 0.0;
    }
    if ax < eps {
        let t = (eps - ax) / (bx - ax).max(1e-5);
        ay += (by - ay) * t;
        ax = eps;
    } else if bx < eps {
        let t = (eps - bx) / (ax - bx).max(1e-5);
        by += (ay - by) * t;
        bx = eps;
    }
    if ax > x_max {
        let t = (x_max - ax) / (bx - ax).min(-1e-5);
        ay += (by - ay) * t;
        ax = x_max;
    } else if bx > x_max {
        let t = (x_max - bx) / (ax - bx).min(-1e-5);
        by += (ay - by) * t;
        bx = x_max;
    }
    let y0 = ay * (dist / ax.max(eps));
    let y1 = by * (dist / bx.max(eps));
    let lo = y0.min(y1).clamp(-src_r, src_r);
    let hi = y0.max(y1).clamp(-src_r, src_r);
    #[allow(clippy::cast_possible_truncation)]
    let out = ((hi - lo) / (2.0 * src_r)).clamp(0.0, 1.0) as f32;
    if out.is_finite() { out } else { 0.0 }
}

/// CPU mirror of the GPU 2D smooth Hermite spotlight cone attenuation factor in `[0.0, 1.0]`.
#[must_use]
pub fn spot_cone_attenuation_2d(
    light_pos: [f32; 2],
    frag_px: [f32; 2],
    direction_rad: f32,
    inner_half_angle_rad: f32,
    outer_half_angle_rad: f32,
) -> f32 {
    if !outer_half_angle_rad.is_finite() || outer_half_angle_rad >= std::f32::consts::PI - 1e-4 {
        return 1.0;
    }
    if !light_pos[0].is_finite()
        || !light_pos[1].is_finite()
        || !frag_px[0].is_finite()
        || !frag_px[1].is_finite()
        || !direction_rad.is_finite()
    {
        return 0.0;
    }
    let dx = f64::from(frag_px[0]) - f64::from(light_pos[0]);
    let dy = f64::from(frag_px[1]) - f64::from(light_pos[1]);
    let len = dx.hypot(dy);
    if !len.is_finite() || len <= 1e-3 {
        return 1.0;
    }
    #[allow(clippy::cast_possible_truncation)]
    let cos_ang = ((dx / len) * f64::from(direction_rad.cos())
        + (dy / len) * f64::from(direction_rad.sin())) as f32;
    let outer = outer_half_angle_rad.clamp(0.01, std::f32::consts::PI);
    let inner = if inner_half_angle_rad.is_finite() {
        inner_half_angle_rad.clamp(0.0, outer)
    } else {
        0.0
    };
    let cos_outer = outer.cos();
    let cos_inner = inner.cos();
    let inv_span = 1.0 / (cos_inner - cos_outer).max(1e-4);
    let t = ((cos_ang - cos_outer) * inv_span).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn default_omni_half_angle() -> f32 {
    std::f32::consts::PI
}

/// One 2D dynamic point or directional spotlight in logical scene-pixel coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PointLight2d {
    /// Light center in logical pixels `(x, y)` relative to the scene target top-left.
    pub pos_px: [f32; 2],
    /// Attenuation radius in logical pixels (`> 0`).
    pub radius_px: f32,
    /// Linear intensity multiplier (`>= 0`).
    pub intensity: f32,
    /// Linear RGB light color.
    pub color_rgb: [f32; 3],
    /// Emitter disk radius in logical pixels for analytic soft penumbra shadows (`0.0` = hard shadows).
    #[serde(default)]
    pub source_radius_px: f32,
    /// Spotlight aim angle in radians (`0.0` = `+X` right, `+PI/2` = `+Y` down in screen coordinates).
    #[serde(default)]
    pub spot_direction_rad: f32,
    /// Spotlight full-brightness inner cone half-angle in radians (`PI` = omnidirectional point light).
    #[serde(default = "default_omni_half_angle")]
    pub spot_inner_half_angle_rad: f32,
    /// Spotlight outer falloff cone half-angle in radians (`PI` = omnidirectional point light).
    #[serde(default = "default_omni_half_angle")]
    pub spot_outer_half_angle_rad: f32,
}

impl Default for PointLight2d {
    fn default() -> Self {
        Self {
            pos_px: [0.0, 0.0],
            radius_px: 64.0,
            intensity: 1.0,
            color_rgb: [1.0, 1.0, 1.0],
            source_radius_px: 0.0,
            spot_direction_rad: 0.0,
            spot_inner_half_angle_rad: std::f32::consts::PI,
            spot_outer_half_angle_rad: std::f32::consts::PI,
        }
    }
}

impl PointLight2d {
    /// Constructs a crisp omnidirectional 2D point light (`source_radius_px = 0.0`).
    #[must_use]
    pub const fn point(
        pos_px: [f32; 2],
        radius_px: f32,
        intensity: f32,
        color_rgb: [f32; 3],
    ) -> Self {
        Self {
            pos_px,
            radius_px,
            intensity,
            color_rgb,
            source_radius_px: 0.0,
            spot_direction_rad: 0.0,
            spot_inner_half_angle_rad: std::f32::consts::PI,
            spot_outer_half_angle_rad: std::f32::consts::PI,
        }
    }

    /// Constructs an omnidirectional area-disk 2D point light with analytic soft penumbra shadows.
    #[must_use]
    pub const fn soft_point(
        pos_px: [f32; 2],
        radius_px: f32,
        source_radius_px: f32,
        intensity: f32,
        color_rgb: [f32; 3],
    ) -> Self {
        Self {
            pos_px,
            radius_px,
            intensity,
            color_rgb,
            source_radius_px,
            spot_direction_rad: 0.0,
            spot_inner_half_angle_rad: std::f32::consts::PI,
            spot_outer_half_angle_rad: std::f32::consts::PI,
        }
    }

    /// Constructs a directional 2D spotlight / flashlight cone with smooth inner-to-outer falloff.
    #[must_use]
    pub const fn spot(
        pos_px: [f32; 2],
        radius_px: f32,
        intensity: f32,
        color_rgb: [f32; 3],
        direction_rad: f32,
        inner_half_angle_rad: f32,
        outer_half_angle_rad: f32,
    ) -> Self {
        Self {
            pos_px,
            radius_px,
            intensity,
            color_rgb,
            source_radius_px: 0.0,
            spot_direction_rad: direction_rad,
            spot_inner_half_angle_rad: inner_half_angle_rad,
            spot_outer_half_angle_rad: outer_half_angle_rad,
        }
    }

    /// Sets the physical area-light emitter disk radius in logical pixels for soft penumbra shadows.
    #[must_use]
    pub const fn with_source_radius(mut self, source_radius_px: f32) -> Self {
        self.source_radius_px = source_radius_px;
        self
    }
}

/// Scene-wide 2D lighting parameters shared identically by modern compute and WebGL2 fallback paths.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Lighting2dSettings {
    /// Ambient base RGB illumination (`[1, 1, 1]` = unlit fullbright).
    pub ambient_rgb: [f32; 3],
    /// Active point/spot lights (at most [`MAX_LIGHTS_2D`]).
    pub lights: Vec<PointLight2d>,
    /// Optional 2D shadow-casting line segments blocking lights (at most [`MAX_SHADOW_SEGMENTS_2D`]).
    #[serde(default)]
    pub occluders: Vec<ShadowSegment2d>,
}

impl Default for Lighting2dSettings {
    fn default() -> Self {
        Self {
            ambient_rgb: [0.25, 0.28, 0.36],
            lights: Vec::new(),
            occluders: Vec::new(),
        }
    }
}

/// GPU-packed single light entry (`48` bytes, std140 & std430 compatible).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuLight2d {
    /// `(pos_x, pos_y, inv_radius_sq, intensity)` (input `.z` = `radius_px` prior to prep).
    pub pos_inv_r2_intensity: [f32; 4],
    /// `(r, g, b, source_radius_px)` (`.rgb` premultiplied by `intensity` during prep).
    pub color_source_radius: [f32; 4],
    /// `(spot_dir_x, spot_dir_y, cos_outer, inv_cos_span)` (`cos_outer <= -1.5` = omnidirectional).
    pub spot_dir_cos: [f32; 4],
}

/// GPU-packed lighting + shadow-occluder uniform/storage block (`32 + 768 + 512 = 1,312` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuLighting2dBlock {
    /// `(ambient_r, ambient_g, ambient_b, light_count_f32)`.
    pub ambient_count: [f32; 4],
    /// `(scene_width, scene_height, occluder_count_f32, 0)`.
    pub viewport_pad: [f32; 4],
    /// Fixed-size array of [`MAX_LIGHTS_2D`] lights.
    pub lights: [GpuLight2d; MAX_LIGHTS_2D],
    /// Fixed-size array of [`MAX_SHADOW_SEGMENTS_2D`] shadow segments `[ax, ay, bx, by]`.
    pub occluders: [[f32; 4]; MAX_SHADOW_SEGMENTS_2D],
}

const _: () = {
    assert!(std::mem::size_of::<GpuLight2d>() == 48);
    assert!(std::mem::size_of::<GpuLighting2dBlock>() == 1312);
};

/// Packs raw lights and shadow occluders into a GPU input block prior to compute or CPU preprocessing.
#[must_use]
pub fn pack_raw_lights(settings: &Lighting2dSettings, viewport_px: [u32; 2]) -> GpuLighting2dBlock {
    pack_raw_lights_with_normal_height(settings, viewport_px, 0.0)
}

/// Packs raw lights, shadow occluders, and an optional 3D light elevation `normal_light_height_px`
/// (`> 0.0` activates tangent-space 2D normal-mapped `N·L` shading in the lighting composite pass;
/// `0.0` keeps flat un-bumped 2D illumination).
#[must_use]
pub fn pack_raw_lights_with_normal_height(
    settings: &Lighting2dSettings,
    viewport_px: [u32; 2],
    normal_light_height_px: f32,
) -> GpuLighting2dBlock {
    let mut lights = [GpuLight2d::default(); MAX_LIGHTS_2D];
    let mut count = 0usize;
    for src in &settings.lights {
        if count >= MAX_LIGHTS_2D {
            break;
        }
        if !src.pos_px[0].is_finite()
            || !src.pos_px[1].is_finite()
            || !src.radius_px.is_finite()
            || src.radius_px <= 0.0
            || !src.intensity.is_finite()
            || src.intensity <= 0.0
        {
            continue;
        }
        let dst = &mut lights[count];
        count += 1;
        let clean_r = src.radius_px.max(1.0);
        let clean_int = src.intensity.max(0.0);
        let clean_src_r = if src.source_radius_px.is_finite() {
            src.source_radius_px.max(0.0)
        } else {
            0.0
        };
        let clean_nonneg = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
        dst.pos_inv_r2_intensity = [src.pos_px[0], src.pos_px[1], clean_r, clean_int];
        dst.color_source_radius = [
            clean_nonneg(src.color_rgb[0]),
            clean_nonneg(src.color_rgb[1]),
            clean_nonneg(src.color_rgb[2]),
            clean_src_r,
        ];
        let outer = src.spot_outer_half_angle_rad;
        if !outer.is_finite() || outer >= std::f32::consts::PI - 1e-4 {
            dst.spot_dir_cos = [1.0, 0.0, -2.0, 0.0];
        } else {
            let clamped_outer = outer.clamp(0.01, std::f32::consts::PI);
            let clamped_inner = if src.spot_inner_half_angle_rad.is_finite() {
                src.spot_inner_half_angle_rad.clamp(0.0, clamped_outer)
            } else {
                0.0
            };
            let dir_rad = if src.spot_direction_rad.is_finite() {
                src.spot_direction_rad
            } else {
                0.0
            };
            let cos_outer = clamped_outer.cos();
            let cos_inner = clamped_inner.cos();
            let inv_span = 1.0 / (cos_inner - cos_outer).max(1e-4);
            dst.spot_dir_cos = [dir_rad.cos(), dir_rad.sin(), cos_outer, inv_span];
        }
    }
    let clean_nonneg = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    let mut occluders = [[0.0_f32; 4]; MAX_SHADOW_SEGMENTS_2D];
    let mut occ_count = 0usize;
    for seg in &settings.occluders {
        if occ_count >= MAX_SHADOW_SEGMENTS_2D {
            break;
        }
        if seg.a_px[0].is_finite()
            && seg.a_px[1].is_finite()
            && seg.b_px[0].is_finite()
            && seg.b_px[1].is_finite()
        {
            occluders[occ_count] = [seg.a_px[0], seg.a_px[1], seg.b_px[0], seg.b_px[1]];
            occ_count += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let count_f32 = count as f32;
    #[allow(clippy::cast_precision_loss)]
    let occ_count_f32 = occ_count as f32;
    #[allow(clippy::cast_precision_loss)]
    let vp = [
        viewport_px[0].max(1) as f32,
        viewport_px[1].max(1) as f32,
        occ_count_f32,
        clean_nonneg(normal_light_height_px),
    ];
    GpuLighting2dBlock {
        ambient_count: [
            clean_nonneg(settings.ambient_rgb[0]),
            clean_nonneg(settings.ambient_rgb[1]),
            clean_nonneg(settings.ambient_rgb[2]),
            count_f32,
        ],
        viewport_pad: vp,
        lights,
        occluders,
    }
}

/// CPU fallback mirror of the `Tier1+` compute light preprocessing pass (produces identical data).
#[must_use]
pub fn preprocess_lights_cpu(raw: &GpuLighting2dBlock) -> GpuLighting2dBlock {
    let clean_nonneg = |v: f32| if v.is_finite() { v.max(0.0) } else { 0.0 };
    let clean_coord = |v: f32| if v.is_finite() { v } else { 0.0 };
    let clamp_premult = |c: f32, intensity: f32| -> f32 {
        let p = f64::from(clean_nonneg(c)) * f64::from(intensity);
        #[allow(clippy::cast_possible_truncation)]
        {
            p.clamp(0.0, f64::from(f32::MAX)) as f32
        }
    };
    let mut out = *raw;
    for c in 0..3 {
        out.ambient_count[c] = clean_nonneg(out.ambient_count[c]);
    }
    out.viewport_pad[0] = clean_nonneg(out.viewport_pad[0]);
    out.viewport_pad[1] = clean_nonneg(out.viewport_pad[1]);
    out.viewport_pad[2] = clean_nonneg(out.viewport_pad[2]);
    out.viewport_pad[3] = clean_nonneg(out.viewport_pad[3]);
    let raw_count = clean_nonneg(raw.ambient_count[3]);
    let max_lights_f = f32::from(u16::try_from(MAX_LIGHTS_2D).unwrap_or(16));
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let count = (raw_count.min(max_lights_f) + 0.5) as usize;
    let active = count.min(MAX_LIGHTS_2D);
    out.ambient_count[3] = u16::try_from(active).unwrap_or(0).into();
    for light in &mut out.lights[..active] {
        light.pos_inv_r2_intensity[0] = clean_coord(light.pos_inv_r2_intensity[0]);
        light.pos_inv_r2_intensity[1] = clean_coord(light.pos_inv_r2_intensity[1]);
        let r_f64 = f64::from(clean_nonneg(light.pos_inv_r2_intensity[2]).max(1.0));
        let intensity = clean_nonneg(light.pos_inv_r2_intensity[3]);
        #[allow(clippy::cast_possible_truncation)]
        let inv_r2 = (1.0 / (r_f64 * r_f64)).clamp(0.0, 1.0) as f32;
        light.pos_inv_r2_intensity[2] = inv_r2;
        light.pos_inv_r2_intensity[3] = intensity;
        light.color_source_radius[0] = clamp_premult(light.color_source_radius[0], intensity);
        light.color_source_radius[1] = clamp_premult(light.color_source_radius[1], intensity);
        light.color_source_radius[2] = clamp_premult(light.color_source_radius[2], intensity);
        light.color_source_radius[3] = clean_nonneg(light.color_source_radius[3]);
        if !light.spot_dir_cos.iter().all(|v| v.is_finite()) {
            light.spot_dir_cos = [1.0, 0.0, -2.0, -2.0];
        }
    }
    for inactive in &mut out.lights[active..] {
        *inactive = GpuLight2d::default();
    }
    for occ in &mut out.occluders {
        if !occ.iter().all(|v| v.is_finite()) {
            *occ = [0.0; 4];
        }
    }
    out
}

fn pack_normal_rgba8(nx: f32, ny: f32, nz: f32, alpha: u8) -> [u8; 4] {
    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-6);
    let q = |v: f32| -> u8 {
        let s = ((v / len) * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            s.floor().clamp(0.0, 255.0) as u8
        }
    };
    [q(nx), q(ny), q(nz), alpha]
}

/// Maximum width/height policy cap for procedural 2D normal-map generators (`1024 × 1024`, `4 MiB`).
pub const MAX_NORMAL_MAP_DIM_2D: u32 = 1024;

/// Generates a 2D tangent-space RGBA8 normal map for a smooth 3D hemisphere/dome of `diameter × diameter`
/// pixels (`+X` right, `+Y` down in 2D screen coordinates, `+Z` toward viewer; transparent outside circle).
#[must_use]
pub fn generate_hemisphere_normal_map_2d(diameter: u32) -> Vec<u8> {
    let d = diameter.clamp(2, MAX_NORMAL_MAP_DIM_2D);
    #[allow(clippy::cast_precision_loss)]
    let df = d as f32;
    let r = df * 0.5;
    let total = usize::try_from(d)
        .unwrap_or(2)
        .saturating_mul(usize::try_from(d).unwrap_or(2))
        .saturating_mul(4);
    let mut out = Vec::with_capacity(total);
    for y in 0..d {
        #[allow(clippy::cast_precision_loss)]
        let ny = ((y as f32 + 0.5) - r) / r;
        for x in 0..d {
            #[allow(clippy::cast_precision_loss)]
            let nx = ((x as f32 + 0.5) - r) / r;
            let r2 = nx * nx + ny * ny;
            if r2 <= 1.0 {
                let nz = (1.0 - r2).max(0.0).sqrt().max(0.05);
                out.extend_from_slice(&pack_normal_rgba8(nx, ny, nz, 255));
            } else {
                out.extend_from_slice(&[128, 128, 255, 0]);
            }
        }
    }
    out
}

/// Generates a 2D tangent-space RGBA8 normal map for a beveled tile (`+X` right, `+Y` down, `+Z` out)
/// with sloped borders of `bevel_px` pixels around a flat center face.
#[must_use]
pub fn generate_beveled_tile_normal_map_2d(width: u32, height: u32, bevel_px: u32) -> Vec<u8> {
    let w = width.clamp(2, MAX_NORMAL_MAP_DIM_2D);
    let h = height.clamp(2, MAX_NORMAL_MAP_DIM_2D);
    let total = usize::try_from(w)
        .unwrap_or(2)
        .saturating_mul(usize::try_from(h).unwrap_or(2))
        .saturating_mul(4);
    if bevel_px == 0 {
        return [128_u8, 128, 255, 255].repeat(total / 4);
    }
    let b = bevel_px.min(w / 2).min(h / 2).max(1);
    #[allow(clippy::cast_precision_loss)]
    let bf = b as f32;
    let mut out = Vec::with_capacity(total);
    for y in 0..h {
        let dy_top = y;
        let dy_bot = h - 1 - y;
        for x in 0..w {
            let dx_left = x;
            let dx_right = w - 1 - x;
            let mut nx = 0.0f32;
            let mut ny = 0.0f32;
            #[allow(clippy::cast_precision_loss)]
            if dx_left < b {
                nx -= 1.0 - (dx_left as f32 / bf);
            } else if dx_right < b {
                nx += 1.0 - (dx_right as f32 / bf);
            }
            #[allow(clippy::cast_precision_loss)]
            if dy_top < b {
                ny -= 1.0 - (dy_top as f32 / bf);
            } else if dy_bot < b {
                ny += 1.0 - (dy_bot as f32 / bf);
            }
            out.extend_from_slice(&pack_normal_rgba8(nx * 0.85, ny * 0.85, 0.75, 255));
        }
    }
    out
}

/// Coarse removable `RenderFeature` declaration for dynamic 2D lighting.
#[derive(Debug, Default, Clone, Copy)]
pub struct DynamicLighting2dFeature;

impl RenderFeature for DynamicLighting2dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "lighting_2d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: true,
            fallback_description:
                "uses compute light preprocessing on Tier1+ and CPU+fragment fallback on Tier0; disabling outputs unlit sprites".to_owned(),
            declared_targets: vec![DeclaredTarget {
                name: "lit_color".to_owned(),
                format: TextureFormat::Rgba8Unorm,
                external: false,
            }],
            declared_passes: vec![
                DeclaredPass {
                    name: "lighting_2d_compute_prep".to_owned(),
                    kind: PassKind::Compute,
                    required_tier: GpuTier::Tier1WebGpuCore,
                    requires_compute: true,
                    requires_storage_buffers: true,
                    fallback_pass: Some("lighting_2d_cpu_prep".to_owned()),
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "lighting_2d_cpu_prep".to_owned(),
                    kind: PassKind::Transfer,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "lighting_2d_composite".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec!["scene_color".to_owned()],
                    outputs: vec!["lit_color".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
            ],
            ..FeatureManifest::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_penumbra_and_spot_cone_match_physical_bounds() {
        // Horizontal wall from x=40..80 at y=40; light at (40, 20) with disk radius R=8px.
        let wall = ShadowSegment2d::new([40.0, 40.0], [80.0, 40.0]);
        let light = [40.0, 20.0];

        // Deep behind the wall center at (60, 60) -> full umbra (occlusion = 1.0).
        let umbra = segment_penumbra_occlusion_2d(light, 8.0, [60.0, 60.0], wall);
        assert!(
            (umbra - 1.0).abs() < 1e-4,
            "expected full umbra, got {umbra}"
        );

        // Directly below the wall's left endpoint x=40 at (40, 60) -> exact 50% penumbra!
        let edge = segment_penumbra_occlusion_2d(light, 8.0, [40.0, 60.0], wall);
        assert!(
            (edge - 0.5).abs() < 1e-3,
            "expected 50% penumbra at edge, got {edge}"
        );

        // Far outside left of the wall at (10, 60) -> completely unoccluded (0.0).
        let lit = segment_penumbra_occlusion_2d(light, 8.0, [10.0, 60.0], wall);
        assert!(lit < 1e-4, "expected fully lit outside penumbra, got {lit}");

        // Hard shadow mode (source_radius = 0.0) gives binary 0.0 or 1.0.
        assert_eq!(
            segment_penumbra_occlusion_2d(light, 0.0, [60.0, 60.0], wall),
            1.0
        );
        assert_eq!(
            segment_penumbra_occlusion_2d(light, 0.0, [10.0, 60.0], wall),
            0.0
        );

        // 2D spotlight pointing right (+X, angle 0) with 20..40 deg cone.
        let inner = 20.0_f32.to_radians();
        let outer = 40.0_f32.to_radians();
        let center_beam = spot_cone_attenuation_2d([0.0, 0.0], [50.0, 0.0], 0.0, inner, outer);
        let edge_beam = spot_cone_attenuation_2d([0.0, 0.0], [50.0, 28.8], 0.0, inner, outer);
        let behind_beam = spot_cone_attenuation_2d([0.0, 0.0], [-50.0, 0.0], 0.0, inner, outer);
        assert!((center_beam - 1.0).abs() < 1e-5);
        assert!(edge_beam > 0.15 && edge_beam < 0.85, "got {edge_beam}");
        assert_eq!(behind_beam, 0.0);

        // Procedural 2D normal-map generators produce symmetric tilted normals & clean masks.
        let hemi = generate_hemisphere_normal_map_2d(16);
        assert_eq!(hemi.len(), 16 * 16 * 4);
        // Corner (0,0) is outside circle -> alpha 0; center (8,8) points almost pure +Z -> B >= 250.
        assert_eq!(hemi[3], 0);
        let center_i = (8 * 16 + 8) * 4;
        assert_eq!(hemi[center_i + 3], 255);
        assert!(hemi[center_i + 2] >= 250);
        // Left side (2,8) tilts -X (R < 80); right side (13,8) tilts +X (R > 175).
        assert!(hemi[(8 * 16 + 2) * 4] < 80);
        assert!(hemi[(8 * 16 + 13) * 4] > 175);

        let bevel = generate_beveled_tile_normal_map_2d(16, 16, 3);
        assert_eq!(bevel.len(), 16 * 16 * 4);
        assert!(bevel[(8 * 16) * 4] < 80); // left bevel tilts -X
        assert!(bevel[(8 * 16 + 15) * 4] > 175); // right bevel tilts +X
        assert_eq!(bevel[(8 * 16 + 8) * 4], 128); // flat center
    }
}
