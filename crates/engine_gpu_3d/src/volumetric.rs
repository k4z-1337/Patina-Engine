//! Camera-relative `f64` volumetric directional sun god-rays / atmospheric light shafts.
//!
//! Renders lazy half-resolution raymarched volumetric scattering driven by the 4-cascade
//! directional shadow map (CSM `2×2` atlas) and a half-resolution linear-depth prepass,
//! followed by a depth-aware bilateral upsample pass composited additively into HDR before
//! SSR, HDR Bloom, and Filmic Tonemapping.
//!
//! - **Zero overhead when disabled:** [`VolumetricLight3dSettings::enabled`] defaults to `false`,
//!   allocating zero extra textures, pipelines, or passes and keeping existing scenes 100%
//!   bit-identical.
//! - **Cross-tier portable:** both [`VOLUMETRIC_RAYMARCH_3D_WGSL`] and
//!   [`VOLUMETRIC_COMPOSITE_3D_WGSL`] validate as `ShaderTier::WebGl2Compat` (GLSL ES 3.00 clean),
//!   executing all `textureSampleCompare` shadow lookups in strict uniform control flow.
//! - **Pointer-width & `+100 km` clean:** height-fog elevation [`VolumetricLight3dSettings::height_base_world`]
//!   is subtracted from `camera.position_world[1]` in `f64` before `f32` uniform packing so
//!   shifting the entire world by `+100 km` produces bit-identical light shafts.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::camera3d::{Camera3d, ProjectionMode3d, f64_to_f32_camera_rel};

/// Minimum allowed raymarch step count per half-res pixel.
pub const MIN_VOLUMETRIC_STEPS_3D: u32 = 8;

/// Maximum allowed raymarch step count per half-res pixel (matches WGSL compile-time loop bound).
pub const MAX_VOLUMETRIC_STEPS_3D: u32 = 32;

/// Volumetric directional light-shaft / god-ray settings on [`crate::Scene3d`].
///
/// Defaults to `enabled: false` (zero allocations or GPU passes).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VolumetricLight3dSettings {
    /// Enable half-res CSM raymarched volumetric god-rays (`false` by default).
    pub enabled: bool,
    /// Volumetric medium scattering/extinction density (`0.0..=1.0`, typical `0.04..=0.14`).
    pub density: f32,
    /// Linear HDR scattering radiance multiplier (`0.0..=8.0`, typical `1.0..=2.5`).
    pub intensity: f32,
    /// Henyey–Greenstein Mie forward-scattering anisotropy `g` (`0.0..=0.92`, typical `0.72`).
    pub anisotropy: f32,
    /// Maximum raymarch distance in meters from the camera (clamped by opaque scene depth).
    pub max_distance: f32,
    /// `f64` world Y elevation where volumetric fog/mist density is strongest (camera-relative).
    pub height_base_world: f64,
    /// Exponential vertical falloff above `height_base_world` (`0.0` = uniform vertical density).
    pub height_falloff: f32,
    /// Subtle ambient in-scattering floor inside shadowed air (`0.0..=0.5`, keep low for crisp shafts).
    pub ambient_scatter: f32,
    /// Linear RGB scattering tint multiplied by the directional sun color.
    pub tint: [f32; 3],
    /// Raymarch sample count (`8..=32`, default `24`).
    pub sample_count: u32,
    /// Bilateral depth-aware upsample sensitivity (smaller = sharper silhouette preservation).
    pub blur_depth_sigma: f32,
}

impl Default for VolumetricLight3dSettings {
    fn default() -> Self {
        let mut s = Self::golden_shafts();
        s.enabled = false;
        s
    }
}

impl VolumetricLight3dSettings {
    /// Ready-to-use warm sunlit god-rays preset (`enabled: true`).
    #[must_use]
    pub fn golden_shafts() -> Self {
        Self {
            enabled: true,
            density: 0.075,
            intensity: 1.55,
            anisotropy: 0.72,
            max_distance: 44.0,
            height_base_world: 0.0,
            height_falloff: 0.06,
            ambient_scatter: 0.04,
            tint: [1.0, 0.92, 0.76],
            sample_count: 24,
            blur_depth_sigma: 0.045,
        }
    }

    /// Evaluates the normalized Henyey–Greenstein Mie scattering phase function (CPU mirror of WGSL).
    #[must_use]
    pub fn evaluate_phase_hg(cos_theta: f32, anisotropy_g: f32) -> f32 {
        let g = if anisotropy_g.is_finite() {
            anisotropy_g.clamp(0.0, 0.92)
        } else {
            0.0
        };
        let ct = if cos_theta.is_finite() {
            cos_theta.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let g2 = g * g;
        let denom = (1.0 + g2 - 2.0 * g * ct).max(0.03);
        ((1.0 - g2) / (4.0 * std::f32::consts::PI * denom * denom.sqrt())).min(4.0)
    }

    /// Evaluates camera-relative `f64` exponential height density multiplier at `world_y`.
    #[must_use]
    pub fn evaluate_height_density(&self, world_y: f64) -> f32 {
        if !world_y.is_finite() || !self.height_base_world.is_finite() {
            return 1.0;
        }
        let def_falloff = Self::golden_shafts().height_falloff;
        let falloff = if self.height_falloff.is_finite() {
            self.height_falloff.clamp(0.0, 1.0e4)
        } else if self.height_falloff.is_nan() {
            def_falloff
        } else if self.height_falloff > 0.0 {
            1.0e4
        } else {
            0.0
        };
        if falloff <= 1e-6 {
            return 1.0;
        }
        let dy = world_y - self.height_base_world;
        if dy <= 0.0 {
            return 1.0;
        }
        let e = (-dy * f64::from(falloff)).exp();
        #[allow(clippy::cast_possible_truncation)]
        let out = e.clamp(0.0, 1.0) as f32;
        if out.is_finite() { out } else { 0.0 }
    }

    /// Packs the camera-relative GPU uniform (`144` bytes) for [`VOLUMETRIC_RAYMARCH_3D_WGSL`]
    /// assuming [`ProjectionMode3d::Perspective`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn to_raymarch_uniform(
        &self,
        camera: &Camera3d,
        full_width: u32,
        full_height: u32,
        half_width: u32,
        half_height: u32,
        sun_color: [f32; 3],
        hdr_encode_scale: f32,
        shadows_enabled: bool,
    ) -> VolumetricRaymarchUniform3d {
        self.to_raymarch_uniform_with_projection(
            camera,
            ProjectionMode3d::Perspective,
            full_width,
            full_height,
            half_width,
            half_height,
            sun_color,
            hdr_encode_scale,
            shadows_enabled,
        )
    }

    /// Packs the camera-relative GPU uniform (`144` bytes) for [`VOLUMETRIC_RAYMARCH_3D_WGSL`]
    /// across [`ProjectionMode3d::Perspective`], [`ProjectionMode3d::Orthographic`], and
    /// [`ProjectionMode3d::Oblique2p5d`].
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn to_raymarch_uniform_with_projection(
        &self,
        camera: &Camera3d,
        projection: ProjectionMode3d,
        full_width: u32,
        full_height: u32,
        half_width: u32,
        half_height: u32,
        sun_color: [f32; 3],
        hdr_encode_scale: f32,
        shadows_enabled: bool,
    ) -> VolumetricRaymarchUniform3d {
        #[allow(clippy::cast_possible_truncation)]
        let full_w_f = (f64::from(full_width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let full_h_f = (f64::from(full_height.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let half_w_f = (f64::from(half_width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let half_h_f = (f64::from(half_height.max(1)) as f32).max(1.0);
        let aspect = (full_w_f / full_h_f).clamp(0.05, 100.0);
        let (cam_right, cam_up, cam_fwd) = camera.basis_vectors();
        let (near, far) = camera.safe_clip_planes();

        let (proj_mode, right_v, up_v, fwd_v, scale_x, scale_y, near_v, far_v, rel_target) =
            match projection {
                ProjectionMode3d::Perspective => {
                    let (tan_x, tan_y) = camera.frustum_tangents(aspect);
                    (
                        0.0_f32,
                        cam_right,
                        cam_up,
                        cam_fwd,
                        tan_x,
                        tan_y,
                        near,
                        far,
                        [0.0_f32; 3],
                    )
                }
                ProjectionMode3d::Orthographic { vertical_size } => {
                    let half_h =
                        0.5 * ProjectionMode3d::sanitized_ortho_vertical_size(vertical_size);
                    let half_w = half_h * aspect;
                    (
                        1.0_f32,
                        cam_right,
                        cam_up,
                        cam_fwd,
                        half_w,
                        half_h,
                        near,
                        far,
                        [0.0_f32; 3],
                    )
                }
                ProjectionMode3d::Oblique2p5d {
                    vertical_size,
                    height_range_meters,
                } => {
                    let (v_size, h_range) = ProjectionMode3d::sanitized_oblique_params(
                        vertical_size,
                        height_range_meters,
                    );
                    let half_h = 0.5 * v_size;
                    let half_w = half_h * aspect;
                    let near_m = half_h + 2.0 * h_range;
                    let span_m = 2.0 * half_h + 4.0 * h_range;
                    let (rt, r_east, f_north) = camera.oblique_ground_frame();
                    let ray_dir = (f_north - glam::Vec3::Y) * std::f32::consts::FRAC_1_SQRT_2;
                    let depth_span = (span_m * std::f32::consts::FRAC_1_SQRT_2).max(1.0);
                    (
                        2.0_f32,
                        r_east,
                        glam::Vec3::Y,
                        ray_dir,
                        half_w,
                        half_h,
                        near_m,
                        depth_span,
                        rt.to_array(),
                    )
                }
            };

        let cam_y_rel_base =
            if camera.position_world[1].is_finite() && self.height_base_world.is_finite() {
                let delta = camera.position_world[1] - self.height_base_world;
                if delta.is_finite() {
                    f64_to_f32_camera_rel(delta)
                } else if delta > 0.0 {
                    1.0e18
                } else {
                    -1.0e18
                }
            } else {
                0.0
            };
        let steps = self
            .sample_count
            .clamp(MIN_VOLUMETRIC_STEPS_3D, MAX_VOLUMETRIC_STEPS_3D);
        let steps_f = f32::from(u16::try_from(steps).unwrap_or(24));
        let clean = |v: f32, lo: f32, hi: f32, fallback: f32| -> f32 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let def = Self::golden_shafts();
        let t0 = clean(self.tint[0], 0.0, 1.0e4, def.tint[0]);
        let t1 = clean(self.tint[1], 0.0, 1.0e4, def.tint[1]);
        let t2 = clean(self.tint[2], 0.0, 1.0e4, def.tint[2]);
        let sc0 = clean(sun_color[0], 0.0, 1.0e4, 1.0);
        let sc1 = clean(sun_color[1], 0.0, 1.0e4, 1.0);
        let sc2 = clean(sun_color[2], 0.0, 1.0e4, 1.0);

        VolumetricRaymarchUniform3d {
            cam_right_tan_x: [right_v.x, right_v.y, right_v.z, scale_x],
            cam_up_tan_y: [up_v.x, up_v.y, up_v.z, scale_y],
            cam_forward_near: [fwd_v.x, fwd_v.y, fwd_v.z, near_v],
            far_maxdist_camy_falloff: [
                far_v,
                clean(self.max_distance, 1.0, 1.0e7, def.max_distance),
                cam_y_rel_base,
                clean(self.height_falloff, 0.0, 1.0e4, def.height_falloff),
            ],
            density_int_g_amb: [
                clean(self.density, 0.0, 2.0, def.density),
                clean(self.intensity, 0.0, 1.0e4, def.intensity),
                clean(self.anisotropy, 0.0, 0.92, def.anisotropy),
                clean(self.ambient_scatter, 0.0, 1.0, def.ambient_scatter),
            ],
            tint_hdr_scale: [
                (t0 * sc0).clamp(0.0, 1.0e6),
                (t1 * sc1).clamp(0.0, 1.0e6),
                (t2 * sc2).clamp(0.0, 1.0e6),
                clean(hdr_encode_scale, 1.0e-4, 1.0e4, 1.0),
            ],
            half_res_steps_shadows: [
                half_w_f,
                half_h_f,
                steps_f,
                if shadows_enabled { 1.0 } else { 0.0 },
            ],
            inv_full_wh_pad: [1.0 / full_w_f, 1.0 / full_h_f, proj_mode, 0.0],
            shadow_bias_pad: [0.0025, rel_target[0], rel_target[1], rel_target[2]],
        }
    }

    /// Deterministic cross-width `u64` FNV-1a state digest of all volumetric settings.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix_u8 = |state: &mut u64, b: u8| {
            *state ^= u64::from(b);
            *state = state.wrapping_mul(0x0100_0000_01b3);
        };
        let mix_f32 = |state: &mut u64, v: f32| {
            let bits = if v == 0.0 {
                0.0_f32.to_bits()
            } else if v.is_nan() {
                0x7fc0_0000
            } else {
                v.to_bits()
            };
            for byte in bits.to_le_bytes() {
                mix_u8(state, byte);
            }
        };
        mix_u8(&mut h, u8::from(self.enabled));
        for v in [
            self.density,
            self.intensity,
            self.anisotropy,
            self.max_distance,
            self.height_falloff,
            self.ambient_scatter,
            self.tint[0],
            self.tint[1],
            self.tint[2],
            self.blur_depth_sigma,
        ] {
            mix_f32(&mut h, v);
        }
        let base_bits = if self.height_base_world == 0.0 {
            0.0_f64.to_bits()
        } else if self.height_base_world.is_nan() {
            0x7ff8_0000_0000_0000
        } else {
            self.height_base_world.to_bits()
        };
        for byte in base_bits.to_le_bytes() {
            mix_u8(&mut h, byte);
        }
        for byte in self.sample_count.to_le_bytes() {
            mix_u8(&mut h, byte);
        }
        h
    }
}

/// Half-resolution volumetric raymarch uniform (`144` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricRaymarchUniform3d {
    /// `xyz` = camera right axis, `w` = `tan_half_fov_x`.
    pub cam_right_tan_x: [f32; 4],
    /// `xyz` = camera up axis, `w` = `tan_half_fov_y`.
    pub cam_up_tan_y: [f32; 4],
    /// `xyz` = camera forward axis, `w` = `near`.
    pub cam_forward_near: [f32; 4],
    /// `[far, max_distance, cam_y - height_base_world, height_falloff]`.
    pub far_maxdist_camy_falloff: [f32; 4],
    /// `[density, intensity, anisotropy_g, ambient_scatter]`.
    pub density_int_g_amb: [f32; 4],
    /// `[tint_r * sun_r, tint_g * sun_g, tint_b * sun_b, hdr_encode_scale]`.
    pub tint_hdr_scale: [f32; 4],
    /// `[half_w, half_h, active_steps_f32, shadows_enabled_0_or_1]`.
    pub half_res_steps_shadows: [f32; 4],
    /// `[1.0 / full_w, 1.0 / full_h, 0.0, 0.0]`.
    pub inv_full_wh_pad: [f32; 4],
    /// `[shadow_depth_bias, 0.0, 0.0, 0.0]`.
    pub shadow_bias_pad: [f32; 4],
}

/// Depth-aware bilateral volumetric upsample composite uniform (`32` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VolumetricCompositeUniform3d {
    /// `[1.0 / half_w, 1.0 / half_h, far, blur_depth_sigma]`.
    pub inv_half_wh_far_sigma: [f32; 4],
    /// `[1.0, 0.0, 0.0, 0.0]` reserved alignment pad.
    pub params_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<VolumetricRaymarchUniform3d>() == 144);
    assert!(std::mem::size_of::<VolumetricCompositeUniform3d>() == 32);
};

/// Half-resolution CSM raymarched volumetric light-shaft shader (`ShaderTier::WebGl2Compat`).
///
/// Executes a fixed 32-iteration loop with Interleaved Gradient Noise jitter and samples
/// all 4 CSM tiles in strict uniform control flow for WebGPU + GLSL ES 3.00 portability.
pub const VOLUMETRIC_RAYMARCH_3D_WGSL: &str = r#"
struct FrameUniform3d {
    view_proj: mat4x4<f32>,
    view: mat4x4<f32>,
    light_view_projs: array<mat4x4<f32>, 4>,
    sun_dir_intensity: vec4<f32>,
    sun_color_shadow: vec4<f32>,
    sky_horizon_near: vec4<f32>,
    sky_zenith_far: vec4<f32>,
    ground_ambient_hdr_scale: vec4<f32>,
    viewport_cluster: vec4<f32>,
    counts: vec4<u32>,
    debug_params: vec4<f32>,
    csm_params: vec4<f32>,
    sh_irradiance: array<vec4<f32>, 9>,
    fog_color_density: vec4<f32>,
    fog_params: vec4<f32>,
    fog_sun_scatter: vec4<f32>,
};

struct VolumetricRaymarchUniform3d {
    cam_right_tan_x: vec4<f32>,
    cam_up_tan_y: vec4<f32>,
    cam_forward_near: vec4<f32>,
    far_maxdist_camy_falloff: vec4<f32>,
    density_int_g_amb: vec4<f32>,
    tint_hdr_scale: vec4<f32>,
    half_res_steps_shadows: vec4<f32>,
    inv_full_wh_pad: vec4<f32>,
    shadow_bias_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(0) @binding(1) var<uniform> vol: VolumetricRaymarchUniform3d;
@group(0) @binding(2) var prepass_tex: texture_2d<f32>;
@group(0) @binding(3) var shadow_map: texture_depth_2d;
@group(0) @binding(4) var shadow_sampler: sampler_comparison;
@group(0) @binding(5) var nearest_sampler: sampler;

struct VolVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_vol_raymarch(@builtin(vertex_index) vid: u32) -> VolVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: VolVsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn unpack_linear_depth(ba: vec2<f32>, far_plane: f32) -> f32 {
    let hi = floor(ba.x * 255.0 + 0.5);
    let lo = floor(ba.y * 255.0 + 0.5);
    return ((hi * 256.0 + lo) / 65535.0) * far_plane;
}

fn vol_ign(pixel_xy: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(pixel_xy, vec2<f32>(0.06711056, 0.00583715))));
}

fn vol_phase_hg(cos_theta: f32, g: f32) -> f32 {
    let g2 = g * g;
    let denom = max(1.0 + g2 - 2.0 * g * clamp(cos_theta, -1.0, 1.0), 0.03);
    return min((1.0 - g2) / (12.5663706 * denom * sqrt(denom)), 4.0);
}

fn vol_sample_tile(
    light_clip: vec4<f32>,
    tile_offset: vec2<f32>,
    bias: f32,
    texel_half: f32,
) -> vec2<f32> {
    let proj = light_clip.xyz / max(abs(light_clip.w), 1e-5);
    let uv = vec2<f32>(proj.x * 0.5 + 0.5, 0.5 - proj.y * 0.5);
    let depth = proj.z;
    let in_bounds = uv.x >= 0.004 && uv.x <= 0.996 && uv.y >= 0.004 && uv.y <= 0.996 && depth >= 0.0 && depth <= 1.0;
    let pad = 2.0 * texel_half;
    let au = clamp(tile_offset.x + uv.x * 0.5, tile_offset.x + pad, tile_offset.x + 0.5 - pad);
    let av = clamp(tile_offset.y + uv.y * 0.5, tile_offset.y + pad, tile_offset.y + 0.5 - pad);
    let ref_d = clamp(depth - bias, 0.0, 1.0);
    let lit = textureSampleCompare(shadow_map, shadow_sampler, vec2<f32>(au, av), ref_d);
    return vec2<f32>(select(1.0, lit, in_bounds), select(0.0, 1.0, in_bounds));
}

fn vol_sample_csm(rel_world: vec3<f32>, view_d: f32, bias: f32, texel_half: f32) -> f32 {
    let p4 = vec4<f32>(rel_world, 1.0);
    let c0 = vol_sample_tile(frame.light_view_projs[0] * p4, vec2<f32>(0.0, 0.0), bias, texel_half);
    let c1 = vol_sample_tile(frame.light_view_projs[1] * p4, vec2<f32>(0.5, 0.0), bias * 1.4, texel_half);
    let c2 = vol_sample_tile(frame.light_view_projs[2] * p4, vec2<f32>(0.0, 0.5), bias * 1.9, texel_half);
    let c3 = vol_sample_tile(frame.light_view_projs[3] * p4, vec2<f32>(0.5, 0.5), bias * 2.5, texel_half);

    if (vol.inv_full_wh_pad.z > 1.5) {
        var ob_lit = 1.0;
        ob_lit = select(ob_lit, c3.x, c3.y > 0.5);
        ob_lit = select(ob_lit, c2.x, c2.y > 0.5);
        ob_lit = select(ob_lit, c1.x, c1.y > 0.5);
        ob_lit = select(ob_lit, c0.x, c0.y > 0.5);
        return ob_lit;
    }

    let s0 = max(frame.csm_params.x, 0.5);
    let s1 = max(frame.csm_params.y, s0 + 0.5);
    let s2 = max(frame.csm_params.z, s1 + 0.5);
    let max_d = max(frame.csm_params.w, s2 + 0.5);

    var lit = 1.0;
    lit = select(lit, c3.x, view_d < max_d && c3.y > 0.5);
    lit = select(lit, c2.x, view_d < s2 && c2.y > 0.5);
    lit = select(lit, c1.x, view_d < s1 && c1.y > 0.5);
    lit = select(lit, c0.x, view_d < s0 && c0.y > 0.5);
    let fade = smoothstep(max_d * 0.88, max_d, view_d);
    return mix(lit, 1.0, fade);
}

@fragment
fn fs_vol_raymarch(in: VolVsOut) -> @location(0) vec4<f32> {
    let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    let proj_mode = vol.inv_full_wh_pad.z;
    let far_p = vol.far_maxdist_camy_falloff.x;
    let max_dist = vol.far_maxdist_camy_falloff.y;
    let cam_y_rel = vol.far_maxdist_camy_falloff.z;
    let h_falloff = vol.far_maxdist_camy_falloff.w;
    let near_p = vol.cam_forward_near.w;

    var ray_origin = vec3<f32>(0.0, 0.0, 0.0);
    var ray_dir = vol.cam_forward_near.xyz;
    var cos_forward = 1.0;
    if (proj_mode < 0.5) {
        let ray_unnorm = vol.cam_forward_near.xyz
            + ndc.x * vol.cam_right_tan_x.w * vol.cam_right_tan_x.xyz
            + ndc.y * vol.cam_up_tan_y.w * vol.cam_up_tan_y.xyz;
        let ray_len = max(length(ray_unnorm), 1e-5);
        ray_dir = ray_unnorm / ray_len;
        cos_forward = 1.0 / ray_len;
    } else if (proj_mode < 1.5) {
        ray_dir = normalize(vol.cam_forward_near.xyz);
        ray_origin = (ndc.x * vol.cam_right_tan_x.w) * vol.cam_right_tan_x.xyz
            + (ndc.y * vol.cam_up_tan_y.w) * vol.cam_up_tan_y.xyz
            + near_p * ray_dir;
    } else {
        ray_dir = normalize(vol.cam_forward_near.xyz);
        let s_south = vec3<f32>(
            -vol.cam_forward_near.x * 1.41421356,
            0.0,
            -vol.cam_forward_near.z * 1.41421356,
        );
        let y0 = 0.5 * (near_p + ndc.y * vol.cam_up_tan_y.w);
        let s0 = 0.5 * (near_p - ndc.y * vol.cam_up_tan_y.w);
        ray_origin = vol.shadow_bias_pad.yzw
            + (ndc.x * vol.cam_right_tan_x.w) * vol.cam_right_tan_x.xyz
            + vec3<f32>(0.0, y0, 0.0)
            + s0 * s_south;
    }

    let prepass_sample = textureSample(prepass_tex, nearest_sampler, in.uv);
    let scene_view_z = unpack_linear_depth(prepass_sample.ba, far_p);
    var scene_ray_dist = scene_view_z / max(cos_forward, 0.2);
    if (proj_mode >= 0.5 && proj_mode < 1.5) {
        scene_ray_dist = max(scene_view_z - near_p, 0.0);
    }
    let march_dist = min(scene_ray_dist, max_dist);

    let active_steps_f = clamp(vol.half_res_steps_shadows.z, 8.0, 32.0);
    let active_steps_u = u32(active_steps_f + 0.5);
    let step_len = march_dist / active_steps_f;

    let jitter = vol_ign(floor(in.pos.xy));
    let sun_dir = normalize(frame.sun_dir_intensity.xyz);
    let cos_theta = dot(ray_dir, sun_dir);
    let phase = vol_phase_hg(cos_theta, vol.density_int_g_amb.z);

    let density = vol.density_int_g_amb.x;
    let intensity = vol.density_int_g_amb.y;
    let amb_floor = vol.density_int_g_amb.w;
    let use_shadows = vol.half_res_steps_shadows.w > 0.5;
    let texel_half = frame.viewport_cluster.w * 0.5;
    let bias = vol.shadow_bias_pad.x;

    var scatter_acc = 0.0;
    var transmittance = 1.0;

    // Fixed 32-iteration loop keeps every textureSampleCompare in strict uniform control flow.
    for (var s: u32 = 0u; s < 32u; s = s + 1u) {
        let step_active = s < active_steps_u;
        let t_dist = (f32(min(s, active_steps_u - 1u)) + jitter) * step_len;
        let rel_pos = ray_origin + ray_dir * t_dist;
        let ortho_view_d = max(-(frame.view * vec4<f32>(rel_pos, 1.0)).z, 0.0);
        let view_d = select(ortho_view_d, t_dist * cos_forward, proj_mode < 0.5);

        let raw_lit = vol_sample_csm(rel_pos, view_d, bias, texel_half);
        let shadow_vis = select(1.0, raw_lit, use_shadows);

        let h_above = max(rel_pos.y + cam_y_rel, 0.0);
        let h_mult = exp(-h_above * h_falloff);
        let local_density = density * h_mult;
        let step_ext = local_density * step_len;

        let contrib = transmittance * step_ext * (shadow_vis * (0.25 + phase * 3.5) + amb_floor);
        scatter_acc = scatter_acc + select(0.0, contrib, step_active);
        transmittance = transmittance * select(1.0, exp(-step_ext), step_active);
    }

    let sun_energy = max(frame.sun_dir_intensity.w, 0.15);
    let rgb = vol.tint_hdr_scale.xyz * (scatter_acc * intensity * sun_energy);
    return vec4<f32>(rgb * vol.tint_hdr_scale.w, 1.0);
}
"#;

/// Depth-aware bilateral upsample & additive HDR composite shader (`ShaderTier::WebGl2Compat`).
pub const VOLUMETRIC_COMPOSITE_3D_WGSL: &str = r#"
struct VolumetricCompositeUniform3d {
    inv_half_wh_far_sigma: vec4<f32>,
    params_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> comp: VolumetricCompositeUniform3d;
@group(0) @binding(1) var vol_tex: texture_2d<f32>;
@group(0) @binding(2) var prepass_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var nearest_sampler: sampler;

struct CompVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_vol_composite(@builtin(vertex_index) vid: u32) -> CompVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: CompVsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn unpack_depth01(ba: vec2<f32>) -> f32 {
    let hi = floor(ba.x * 255.0 + 0.5);
    let lo = floor(ba.y * 255.0 + 0.5);
    return (hi * 256.0 + lo) / 65535.0;
}

@fragment
fn fs_vol_composite(in: CompVsOut) -> @location(0) vec4<f32> {
    let inv_wh = comp.inv_half_wh_far_sigma.xy;
    let sigma = max(comp.inv_half_wh_far_sigma.w, 1e-4);

    let center_d = unpack_depth01(textureSample(prepass_tex, nearest_sampler, in.uv).ba);
    var sum_rgb = vec3<f32>(0.0);
    var sum_w = 0.0;

    // 3x3 depth-aware bilateral blur smooths half-res IGN jitter while preserving object silhouettes.
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let off = vec2<f32>(f32(dx), f32(dy)) * inv_wh;
            let suv = clamp(in.uv + off, vec2<f32>(0.001), vec2<f32>(0.999));
            let s_d = unpack_depth01(textureSample(prepass_tex, nearest_sampler, suv).ba);
            let dd = abs(s_d - center_d) / sigma;
            let spatial = select(0.55, 1.0, dx == 0 && dy == 0);
            let w = spatial * exp(-dd * dd * 0.5);
            sum_rgb = sum_rgb + textureSample(vol_tex, linear_sampler, suv).rgb * w;
            sum_w = sum_w + w;
        }
    }

    let final_rgb = sum_rgb / max(sum_w, 1e-5);
    return vec4<f32>(final_rgb, 1.0);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn volumetric_phase_height_uniform_and_100km_invariance() {
        let def = VolumetricLight3dSettings::default();
        assert!(!def.enabled, "volumetric light shafts default disabled");

        let shafts = VolumetricLight3dSettings::golden_shafts();
        assert!(shafts.enabled);

        // Henyey-Greenstein strongly favors forward scattering (cos_theta -> +1).
        let fwd = VolumetricLight3dSettings::evaluate_phase_hg(0.96, shafts.anisotropy);
        let side = VolumetricLight3dSettings::evaluate_phase_hg(0.0, shafts.anisotropy);
        let back = VolumetricLight3dSettings::evaluate_phase_hg(-0.9, shafts.anisotropy);
        assert!(
            fwd > side * 4.0 && side > back,
            "HG phase must peak forward: fwd={fwd} side={side} back={back}"
        );

        // Height density decays smoothly with elevation above height_base_world.
        assert!((shafts.evaluate_height_density(0.0) - 1.0).abs() < 1e-6);
        assert!(shafts.evaluate_height_density(12.0) < shafts.evaluate_height_density(2.0));

        // +100 km camera-relative shift produces bit-identical GPU raymarch uniform!
        let cam0 = Camera3d {
            position_world: [2.0, 3.5, 8.0],
            target_world: [0.0, 2.0, 0.0],
            ..Camera3d::default()
        };
        let mut shafts_far = shafts;
        shafts_far.height_base_world = shafts.height_base_world - 5_000.0;
        let cam_far = Camera3d {
            position_world: [100_002.0, -4_996.5, 100_008.0],
            target_world: [100_000.0, -4_998.0, 100_000.0],
            ..Camera3d::default()
        };
        let u0 = shafts.to_raymarch_uniform(&cam0, 320, 180, 160, 90, [1.0, 0.95, 0.85], 1.0, true);
        let u1 = shafts_far.to_raymarch_uniform(
            &cam_far,
            320,
            180,
            160,
            90,
            [1.0, 0.95, 0.85],
            1.0,
            true,
        );
        assert_eq!(
            bytemuck::bytes_of(&u0),
            bytemuck::bytes_of(&u1),
            "volumetric uniform must be 100% bit-identical under +100 km world shift"
        );

        let d0 = shafts.state_digest_u64();
        let mut altered = shafts;
        altered.density = 0.12;
        assert_eq!(d0, shafts.state_digest_u64());
        assert_ne!(d0, altered.state_digest_u64());
    }
}
