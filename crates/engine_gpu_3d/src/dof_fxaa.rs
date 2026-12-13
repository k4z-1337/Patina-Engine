//! Camera-relative Cinema Bokeh Depth-of-Field (DoF) and FXAA 3.11 edge-aware post-process
//! anti-aliasing for [`crate::Renderer3d`].
//!
//! Both passes are **lazy and opt-in** (`enabled: false` by default):
//! - When disabled, zero extra textures, pipelines, or passes are allocated and existing frames
//!   remain 100% bit-identical.
//! - **Cinema Bokeh DoF ([`DOF_BOKEH_3D_WGSL`]):** runs on resolved single-sample HDR before
//!   HDR Bloom & Tonemap using a 16-tap golden-angle Vogel-disk bokeh gather weighted by signed
//!   near/far Circle-of-Confusion (CoC) from a full-res linear-depth prepass, preventing sharp
//!   focal objects from bleeding into out-of-focus backgrounds while boosting bright HDR bokeh
//!   highlights.
//! - **FXAA 3.11 ([`FXAA_3D_WGSL`]):** runs on sRGB-ready LDR right after Filmic Tonemap,
//!   detecting diagonal staircase silhouettes via Rec.709 local luma contrast, walking 4 bilateral
//!   edge-span search steps to smooth jagged silhouettes (especially valuable on `1×` WebGPU /
//!   WebGL2 browser surfaces), and early-exiting bit-identically on flat interiors.
//! - Both shaders validate as `ShaderTier::WebGl2Compat` (GLSL ES 3.00 clean, uniform
//!   `textureSampleLevel`) across Vulkan, WebGPU, GL, and WebGL2.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

/// Cinema Bokeh Depth-of-Field lens parameters on [`crate::Scene3d`].
///
/// Defaults to `enabled: false` (zero GPU allocations or passes).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DepthOfField3dSettings {
    /// Enable full-res HDR 16-tap Vogel-disk Bokeh Depth-of-Field (`false` by default).
    pub enabled: bool,
    /// Focal plane distance from the camera in meters (`> 0.0`).
    pub focus_distance: f32,
    /// Half-width in meters of the sharp in-focus zone around `focus_distance`.
    pub focus_range: f32,
    /// Maximum Circle-of-Confusion blur radius in pixels (`0.0..=16.0`).
    pub aperture_blur_px: f32,
    /// Foreground (closer than `focus_distance - focus_range`) CoC scale multiplier.
    pub near_blur_scale: f32,
    /// Background (farther than `focus_distance + focus_range`) CoC scale multiplier.
    pub far_blur_scale: f32,
    /// Extra energy weighting for bright HDR specular highlights inside out-of-focus bokeh disks.
    pub bokeh_highlight_boost: f32,
}

impl Default for DepthOfField3dSettings {
    fn default() -> Self {
        let mut s = Self::cinematic(8.0, 2.0, 6.0);
        s.enabled = false;
        s
    }
}

impl DepthOfField3dSettings {
    /// Creates an enabled Cinema Bokeh DoF preset focused at `focus_distance` meters.
    #[must_use]
    pub const fn cinematic(focus_distance: f32, focus_range: f32, aperture_blur_px: f32) -> Self {
        Self {
            enabled: true,
            focus_distance,
            focus_range,
            aperture_blur_px,
            near_blur_scale: 1.0,
            far_blur_scale: 1.0,
            bokeh_highlight_boost: 1.25,
        }
    }

    /// Evaluates the signed Circle-of-Confusion in `[-1.0, +1.0]` for a view-space linear depth
    /// (exact CPU mirror of `dof_signed_coc` in [`DOF_BOKEH_3D_WGSL`]):
    /// - `< 0.0`: near foreground out-of-focus
    /// - `0.0`: inside sharp focal band
    /// - `> 0.0`: far background out-of-focus
    #[must_use]
    pub fn evaluate_signed_coc(&self, linear_depth: f32) -> f32 {
        if !linear_depth.is_finite() {
            return if linear_depth.is_sign_positive() && linear_depth.is_infinite() {
                if self.far_blur_scale.is_finite() {
                    self.far_blur_scale.clamp(0.0, 1.0)
                } else {
                    1.0
                }
            } else {
                0.0
            };
        }
        let def = Self::default();
        let focus = f64::from(if self.focus_distance.is_finite() {
            self.focus_distance.clamp(0.1, 1.0e7)
        } else {
            def.focus_distance
        });
        let range = f64::from(if self.focus_range.is_finite() {
            self.focus_range.clamp(0.05, 1.0e6)
        } else {
            def.focus_range
        });
        let near_scale = f64::from(if self.near_blur_scale.is_finite() {
            self.near_blur_scale.clamp(0.0, 4.0)
        } else {
            def.near_blur_scale
        });
        let far_scale = f64::from(if self.far_blur_scale.is_finite() {
            self.far_blur_scale.clamp(0.0, 4.0)
        } else {
            def.far_blur_scale
        });
        let delta = f64::from(linear_depth) - focus;
        if !delta.is_finite() || delta.abs() <= range {
            return 0.0;
        }
        if delta < 0.0 {
            if near_scale <= 0.0 {
                return 0.0;
            }
            let near_span = (focus - range).max(0.25);
            let t = ((-delta - range) / near_span) * near_scale;
            if t.is_finite() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    -(t.clamp(0.0, 1.0) as f32)
                }
            } else {
                0.0
            }
        } else {
            if far_scale <= 0.0 {
                return 0.0;
            }
            let far_span = (focus * 0.85 + range).max(0.5);
            let t = ((delta - range) / far_span) * far_scale;
            if t.is_finite() {
                #[allow(clippy::cast_possible_truncation)]
                {
                    t.clamp(0.0, 1.0) as f32
                }
            } else {
                #[allow(clippy::cast_possible_truncation)]
                {
                    far_scale.clamp(0.0, 1.0) as f32
                }
            }
        }
    }

    /// Packs this configuration into the 48-byte GPU uniform for [`DOF_BOKEH_3D_WGSL`].
    #[must_use]
    pub fn to_uniform(
        &self,
        width: u32,
        height: u32,
        far_plane: f32,
        hdr_decode_scale: f32,
    ) -> DofUniform3d {
        #[allow(clippy::cast_possible_truncation)]
        let wf = (f64::from(width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let hf = (f64::from(height.max(1)) as f32).max(1.0);
        let clean = |v: f32, lo: f32, hi: f32, fallback: f32| -> f32 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let def = Self::default();
        DofUniform3d {
            inv_wh_far_focus: [
                1.0 / wf,
                1.0 / hf,
                clean(far_plane, 1.0, 1.0e8, 80.0),
                clean(self.focus_distance, 0.1, 1.0e7, def.focus_distance),
            ],
            range_blur_near_far: [
                clean(self.focus_range, 0.05, 1.0e6, def.focus_range),
                clean(self.aperture_blur_px, 0.0, 16.0, def.aperture_blur_px),
                clean(self.near_blur_scale, 0.0, 4.0, def.near_blur_scale),
                clean(self.far_blur_scale, 0.0, 4.0, def.far_blur_scale),
            ],
            bokeh_hdr_pad: [
                clean(
                    self.bokeh_highlight_boost,
                    0.0,
                    4.0,
                    def.bokeh_highlight_boost,
                ),
                clean(hdr_decode_scale, 0.25, 1.0e4, 1.0),
                0.0,
                0.0,
            ],
        }
    }

    /// Deterministic cross-width `u64` FNV-1a state digest.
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
            self.focus_distance,
            self.focus_range,
            self.aperture_blur_px,
            self.near_blur_scale,
            self.far_blur_scale,
            self.bokeh_highlight_boost,
        ] {
            mix_f32(&mut h, v);
        }
        h
    }
}

/// Edge-aware FXAA 3.11 post-process anti-aliasing settings on [`crate::Scene3d`].
///
/// Defaults to `enabled: false` (zero GPU allocations or passes).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Fxaa3dSettings {
    /// Enable FXAA 3.11 edge-aware anti-aliasing over the tonemapped LDR frame (`false` by default).
    pub enabled: bool,
    /// Relative local contrast threshold (`0.063..=0.25`, default `0.125`).
    pub edge_threshold: f32,
    /// Absolute dark-region contrast floor (`0.01..=0.10`, default `0.0312`).
    pub edge_threshold_min: f32,
    /// Sub-pixel aliasing removal blend strength (`0.0..=1.0`, default `0.75`).
    pub subpix_quality: f32,
}

impl Default for Fxaa3dSettings {
    fn default() -> Self {
        let mut s = Self::high_quality();
        s.enabled = false;
        s
    }
}

impl Fxaa3dSettings {
    /// High-quality FXAA 3.11 preset (`enabled: true`).
    #[must_use]
    pub const fn high_quality() -> Self {
        Self {
            enabled: true,
            edge_threshold: 0.125,
            edge_threshold_min: 0.0312,
            subpix_quality: 0.75,
        }
    }

    /// Packs this configuration into the 32-byte GPU uniform for [`FXAA_3D_WGSL`].
    #[must_use]
    pub fn to_uniform(&self, width: u32, height: u32) -> FxaaUniform3d {
        #[allow(clippy::cast_possible_truncation)]
        let wf = (f64::from(width.max(1)) as f32).max(1.0);
        #[allow(clippy::cast_possible_truncation)]
        let hf = (f64::from(height.max(1)) as f32).max(1.0);
        let clean = |v: f32, lo: f32, hi: f32, fallback: f32| -> f32 {
            if v.is_finite() {
                v.clamp(lo, hi)
            } else {
                fallback
            }
        };
        let def = Self::high_quality();
        FxaaUniform3d {
            inv_wh_thresh_min: [
                1.0 / wf,
                1.0 / hf,
                clean(self.edge_threshold, 0.02, 0.5, def.edge_threshold),
                clean(self.edge_threshold_min, 0.005, 0.25, def.edge_threshold_min),
            ],
            subpix_pad: [
                clean(self.subpix_quality, 0.0, 1.0, def.subpix_quality),
                0.0,
                0.0,
                0.0,
            ],
        }
    }

    /// Deterministic cross-width `u64` FNV-1a state digest.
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
            self.edge_threshold,
            self.edge_threshold_min,
            self.subpix_quality,
        ] {
            mix_f32(&mut h, v);
        }
        h
    }
}

/// GPU uniform for [`DOF_BOKEH_3D_WGSL`] (`48` bytes = `3 × vec4<f32>`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct DofUniform3d {
    /// `[1.0 / width, 1.0 / height, far_plane, focus_distance]`.
    pub inv_wh_far_focus: [f32; 4],
    /// `[focus_range, aperture_blur_px, near_blur_scale, far_blur_scale]`.
    pub range_blur_near_far: [f32; 4],
    /// `[bokeh_highlight_boost, hdr_decode_scale, 0.0, 0.0]`.
    pub bokeh_hdr_pad: [f32; 4],
}

/// GPU uniform for [`FXAA_3D_WGSL`] (`32` bytes = `2 × vec4<f32>`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct FxaaUniform3d {
    /// `[1.0 / width, 1.0 / height, edge_threshold, edge_threshold_min]`.
    pub inv_wh_thresh_min: [f32; 4],
    /// `[subpix_quality, output_is_srgb, 0.0, 0.0]`.
    pub subpix_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<DofUniform3d>() == 48);
    assert!(std::mem::size_of::<FxaaUniform3d>() == 32);
};

macro_rules! dof_prepass_3d_wgsl {
    ($preamble:expr, $mat_bindings:expr, $mat_sampler:expr) => {
        concat!(
            $preamble,
            r#"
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

struct ObjectUniform3d {
    model: mat4x4<f32>,
    normal_c0_metallic: vec4<f32>,
    normal_c1_roughness: vec4<f32>,
    normal_c2_checker: vec4<f32>,
    base_color_tonemap: vec4<f32>,
    emissive_style: vec4<f32>,
    cel_params: vec4<f32>,
    outline_color_pad: vec4<f32>,
    texture_slots: vec4<u32>,
    uv_normal_params: vec4<f32>,
    pbr_ext: vec4<f32>,
    triplanar_phase_sharp: vec4<f32>,
};

struct ObjectTable3d {
    items: array<ObjectUniform3d, 64>,
};

struct SkinPalette3d {
    joints: array<mat4x4<f32>, 64>,
};

@group(0) @binding(0) var<uniform> frame: FrameUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;
"#,
            $mat_bindings,
            r#"

struct DofPrepassOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) view_depth: f32,
    @location(2) uv: vec2<f32>,
    @location(3) rel_world_pos: vec3<f32>,
    @location(4) world_normal: vec3<f32>,
    @location(5) @interpolate(flat) object_index: u32,
};

fn eval_dof_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let j0 = min(base + (joints_packed & 0xffu), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 0xffu), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 0xffu), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 0xffu), 63u);
    let w_sum = weights.x + weights.y + weights.z + weights.w;
    if (w_sum <= 1e-4) {
        return skin_palette.joints[j0];
    }
    let nw = weights / w_sum;
    return skin_palette.joints[j0] * nw.x
        + skin_palette.joints[j1] * nw.y
        + skin_palette.joints[j2] * nw.z
        + skin_palette.joints[j3] * nw.w;
}

fn dof_oct_encode_view_n(n_in: vec3<f32>) -> vec2<f32> {
    let n = normalize(n_in);
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = vec2<f32>(n.x / denom, n.y / denom);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    return clamp(p * 0.5 + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
}

@vertex
fn vs_dof_prepass(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) object_index: u32,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
) -> DofPrepassOut {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_dof_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    let skin_mat3 = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
    var active_model = obj.model;
    var nmat = mat3x3<f32>(
        obj.normal_c0_metallic.xyz,
        obj.normal_c1_roughness.xyz,
        obj.normal_c2_checker.xyz,
    );
    if (inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(inst_c0, inst_c1, inst_c2, inst_c3);
        let c0 = inst_c0.xyz;
        let c1 = inst_c1.xyz;
        let c2 = inst_c2.xyz;
        let cof0 = cross(c1, c2);
        let cof1 = cross(c2, c0);
        let cof2 = cross(c0, c1);
        let det_inst = dot(c0, cof0);
        let inv_det = select(1.0, 1.0 / det_inst, abs(det_inst) > 1e-8);
        nmat = mat3x3<f32>(cof0 * inv_det, cof1 * inv_det, cof2 * inv_det);
    }
    let rel_world = active_model * (skin_mat * vec4<f32>(position, 1.0));
    let raw_n = nmat * (skin_mat3 * normal);
    let world_n = select(vec3<f32>(0.0, 1.0, 0.0), normalize(raw_n), dot(raw_n, raw_n) > 1e-12);
    let view_pos = (frame.view * rel_world).xyz;
    let view_n = normalize((frame.view * vec4<f32>(world_n, 0.0)).xyz);

    var out: DofPrepassOut;
    out.clip_pos = frame.view_proj * rel_world;
    out.view_normal = view_n;
    // Camera-to-surface focal-plane depth `-view_pos.z` across Perspective, Orthographic, AND Oblique2p5d!
    out.view_depth = -view_pos.z;
    out.uv = uv;
    out.rel_world_pos = rel_world.xyz;
    out.world_normal = world_n;
    out.object_index = idx;
    return out;
}
"#,
            $mat_sampler,
            r#"
@fragment
fn fs_dof_prepass(
    in: DofPrepassOut,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let obj = objects.items[in.object_index];
    let cutoff_milli = obj.texture_slots.w & 0xFFFFu;
    if (cutoff_milli > 0u) {
        let uv_scale_xy = vec2<f32>(obj.uv_normal_params.x, obj.uv_normal_params.z);
        let tex_uv = in.uv * uv_scale_xy + obj.cel_params.yz;
        var raw_a = sample_dof_cutout_albedo_lod0(tex_uv, obj.texture_slots.x);
        let tri_scale = obj.pbr_ext.z;
        if (tri_scale > 0.0001) {
            let n_geom = normalize(in.world_normal);
            let tri_p = in.rel_world_pos * tri_scale + obj.triplanar_phase_sharp.xyz;
            let sharpness = clamp(obj.triplanar_phase_sharp.w, 1.0, 16.0);
            let bw_raw = pow(max(abs(n_geom), vec3<f32>(1e-4)), vec3<f32>(sharpness));
            let bw = bw_raw / max(bw_raw.x + bw_raw.y + bw_raw.z, 1e-4);
            raw_a = sample_dof_cutout_albedo_lod0(tri_p.zy, obj.texture_slots.x) * bw.x
                + sample_dof_cutout_albedo_lod0(tri_p.xz, obj.texture_slots.x) * bw.y
                + sample_dof_cutout_albedo_lod0(tri_p.xy, obj.texture_slots.x) * bw.z;
        }
        let base_alpha = clamp(raw_a * obj.outline_color_pad.w, 0.0, 1.0);
        if (base_alpha < f32(cutoff_milli) * 0.001) {
            discard;
        }
    }
    let face_n = select(-in.view_normal, in.view_normal, front_facing);
    let enc_n = dof_oct_encode_view_n(face_n);
    let max_d = max(frame.sky_zenith_far.w, 1.0);
    let d_norm = clamp(max(in.view_depth, 0.0) / max_d, 0.0, 0.996);
    let scaled = d_norm * 255.0;
    let d_hi = floor(scaled) / 255.0;
    let d_lo = fract(scaled);
    return vec4<f32>(enc_n.x, enc_n.y, d_hi, d_lo);
}
"#
        )
    };
}

/// Full-resolution linear focal-plane depth prepass shader for Cinema Bokeh DoF using bounded
/// `@group(2)` material maps (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean, honors `AlphaMode3d::Mask`
/// alpha-cutout discard and camera-look-axis depth across `Perspective`, `Orthographic`, and `Oblique2p5d`).
pub const DOF_PREPASS_3D_WGSL: &str = dof_prepass_3d_wgsl!(
    "",
    "@group(2) @binding(0) var albedo_tex: texture_2d<f32>;\n@group(2) @binding(1) var normal_tex: texture_2d<f32>;\n@group(2) @binding(2) var orm_tex: texture_2d<f32>;\n@group(2) @binding(3) var mat_sampler: sampler;\n@group(2) @binding(4) var emissive_tex: texture_2d<f32>;",
    r#"
fn sample_dof_cutout_albedo_lod0(uv: vec2<f32>, _slot: u32) -> f32 {
    return textureSampleLevel(albedo_tex, mat_sampler, uv, 0.0).a;
}
"#
);

/// Full-resolution linear focal-plane depth prepass shader for Cinema Bokeh DoF using native
/// `binding_array` (`Tier3NativeModern`).
pub const DOF_PREPASS_BINDING_ARRAY_3D_WGSL: &str = dof_prepass_3d_wgsl!(
    "enable wgpu_binding_array;\n",
    "@group(2) @binding(0) var mat_textures: binding_array<texture_2d<f32>, 32>;\n@group(2) @binding(1) var mat_sampler: sampler;",
    r#"
fn sample_dof_cutout_albedo_lod0(uv: vec2<f32>, slot: u32) -> f32 {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).a;
}
"#
);

/// 16-tap golden-angle Vogel-disk Cinema Bokeh Depth-of-Field WGSL shader
/// (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean, uniform `textureSampleLevel`).
pub const DOF_BOKEH_3D_WGSL: &str = r#"
struct DofUniform3d {
    inv_wh_far_focus: vec4<f32>,
    range_blur_near_far: vec4<f32>,
    bokeh_hdr_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> dof: DofUniform3d;
@group(0) @binding(1) var hdr_snap_tex: texture_2d<f32>;
@group(0) @binding(2) var prepass_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var nearest_sampler: sampler;

struct DofVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_dof(@builtin(vertex_index) vid: u32) -> DofVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: DofVsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn dof_unpack_depth(ba: vec2<f32>, far_plane: f32) -> f32 {
    return clamp(ba.x + ba.y / 255.0, 0.0, 1.0) * far_plane;
}

fn dof_signed_coc(depth: f32) -> f32 {
    let focus = max(dof.inv_wh_far_focus.w, 0.1);
    let range = max(dof.range_blur_near_far.x, 0.05);
    let delta = depth - focus;
    if (abs(delta) <= range) {
        return 0.0;
    }
    if (delta < 0.0) {
        let near_span = max(focus - range, 0.25);
        let t = ((-delta - range) / near_span) * max(dof.range_blur_near_far.z, 0.0);
        return -clamp(t, 0.0, 1.0);
    }
    let far_span = max(focus * 0.85 + range, 0.5);
    let t = ((delta - range) / far_span) * max(dof.range_blur_near_far.w, 0.0);
    return clamp(t, 0.0, 1.0);
}

@fragment
fn fs_dof(in: DofVsOut) -> @location(0) vec4<f32> {
    let inv_wh = dof.inv_wh_far_focus.xy;
    let far_p = dof.inv_wh_far_focus.z;
    let max_blur = dof.range_blur_near_far.y;
    let highlight_boost = dof.bokeh_hdr_pad.x;
    let hdr_decode = dof.bokeh_hdr_pad.y;

    let center_hdr = textureSampleLevel(hdr_snap_tex, linear_sampler, in.uv, 0.0);
    let center_d = dof_unpack_depth(textureSampleLevel(prepass_tex, nearest_sampler, in.uv, 0.0).ba, far_p);
    let center_coc = dof_signed_coc(center_d);
    let center_rad = abs(center_coc) * max_blur;

    if (max_blur <= 0.05) {
        return center_hdr;
    }

    // Golden-angle Vogel disk (16 taps) for clean circular cinema bokeh with zero grid banding.
    let probe_rad = max(center_rad, max_blur * 0.45);
    var accum_rgb = center_hdr.rgb;
    var accum_w = 1.0;

    for (var i: u32 = 0u; i < 16u; i = i + 1u) {
        let fi = f32(i) + 0.5;
        let r_norm = sqrt(fi / 16.0);
        let theta = fi * 2.39996323; // golden angle (~137.508 deg)
        let tap_px = vec2<f32>(cos(theta), sin(theta)) * (r_norm * probe_rad);
        let tap_uv = clamp(in.uv + tap_px * inv_wh, vec2<f32>(0.001), vec2<f32>(0.999));

        let tap_d = dof_unpack_depth(textureSampleLevel(prepass_tex, nearest_sampler, tap_uv, 0.0).ba, far_p);
        let tap_coc = dof_signed_coc(tap_d);
        let tap_rad = abs(tap_coc) * max_blur;
        let tap_dist_px = r_norm * probe_rad;

        // Depth-aware CoC scatter acceptance:
        // - Near foreground bokeh (tap_coc < -0.1) bleeds softly over further pixels within tap_rad.
        // - Sharp focal objects (center_rad < 0.25) strictly reject far-background bleeding!
        let is_near_bleed = tap_coc < -0.10 && tap_d < center_d && tap_rad >= tap_dist_px;
        let is_same_or_far = center_rad >= 0.25
            && tap_dist_px <= center_rad
            && (tap_d + 0.25 >= center_d || tap_rad >= tap_dist_px);

        let accept = select(0.0, 1.0, is_near_bleed || is_same_or_far);
        let tap_rgb = textureSampleLevel(hdr_snap_tex, linear_sampler, tap_uv, 0.0).rgb;
        let tap_luma = dot(tap_rgb * hdr_decode, vec3<f32>(0.2126, 0.7152, 0.0722));
        let bokeh_w = accept * (1.0 + highlight_boost * max(tap_luma - 0.85, 0.0));

        accum_rgb = accum_rgb + tap_rgb * bokeh_w;
        accum_w = accum_w + bokeh_w;
    }

    return vec4<f32>(accum_rgb / max(accum_w, 1e-5), center_hdr.a);
}
"#;

/// Edge-aware FXAA 3.11 post-process anti-aliasing WGSL shader
/// (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean, uniform `textureSampleLevel`).
pub const FXAA_3D_WGSL: &str = r#"
struct FxaaUniform3d {
    inv_wh_thresh_min: vec4<f32>,
    subpix_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> fxaa: FxaaUniform3d;
@group(0) @binding(1) var ldr_snap_tex: texture_2d<f32>;
@group(0) @binding(2) var linear_sampler: sampler;

struct FxaaVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fxaa(@builtin(vertex_index) vid: u32) -> FxaaVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: FxaaVsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn fxaa_luma(rgb: vec3<f32>) -> f32 {
    return dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
}

fn fxaa_srgb_to_linear_channel(c: f32) -> f32 {
    let x = clamp(c, 0.0, 1.0);
    if (x <= 0.04045) {
        return x / 12.92;
    }
    return pow((x + 0.055) / 1.055, 2.4);
}

fn fxaa_encode_output(srgb_rgba: vec4<f32>) -> vec4<f32> {
    if (fxaa.subpix_pad.y > 0.5) {
        return vec4<f32>(
            fxaa_srgb_to_linear_channel(srgb_rgba.r),
            fxaa_srgb_to_linear_channel(srgb_rgba.g),
            fxaa_srgb_to_linear_channel(srgb_rgba.b),
            srgb_rgba.a,
        );
    }
    return srgb_rgba;
}

fn eval_fxaa_srgb(in: FxaaVsOut) -> vec4<f32> {
    let inv = fxaa.inv_wh_thresh_min.xy;
    let edge_thresh = fxaa.inv_wh_thresh_min.z;
    let edge_thresh_min = fxaa.inv_wh_thresh_min.w;
    let subpix_q = fxaa.subpix_pad.x;

    let rgba_m = textureSampleLevel(ldr_snap_tex, linear_sampler, in.uv, 0.0);
    let rgb_n = textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>(0.0, -inv.y), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb;
    let rgb_s = textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>(0.0,  inv.y), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb;
    let rgb_w = textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>(-inv.x, 0.0), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb;
    let rgb_e = textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>( inv.x, 0.0), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb;

    let luma_m = fxaa_luma(rgba_m.rgb);
    let luma_n = fxaa_luma(rgb_n);
    let luma_s = fxaa_luma(rgb_s);
    let luma_w = fxaa_luma(rgb_w);
    let luma_e = fxaa_luma(rgb_e);

    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let luma_range = luma_max - luma_min;

    // Early exit: flat interiors & low-contrast gradients stay 100% bit-identical!
    if (luma_range < max(edge_thresh_min, luma_max * edge_thresh)) {
        return rgba_m;
    }

    let luma_nw = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>(-inv.x, -inv.y), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb);
    let luma_ne = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>( inv.x, -inv.y), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb);
    let luma_sw = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>(-inv.x,  inv.y), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb);
    let luma_se = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(in.uv + vec2<f32>( inv.x,  inv.y), vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb);

    let luma_ns = luma_n + luma_s;
    let luma_we = luma_w + luma_e;
    let subpix_rcp = 1.0 / max(luma_range, 1e-5);
    let subpix_avg = (2.0 * (luma_ns + luma_we) + (luma_nw + luma_ne + luma_sw + luma_se)) * (1.0 / 12.0);
    let subpix_t = clamp(abs(subpix_avg - luma_m) * subpix_rcp, 0.0, 1.0);
    let subpix_smooth = (-2.0 * subpix_t + 3.0) * subpix_t * subpix_t;
    let subpix_offset = subpix_smooth * subpix_smooth * subpix_q;

    // Classify horizontal vs vertical edge orientation.
    let edge_h = abs(-2.0 * luma_w + luma_nw + luma_sw)
        + abs(-2.0 * luma_m + luma_n + luma_s) * 2.0
        + abs(-2.0 * luma_e + luma_ne + luma_se);
    let edge_v = abs(-2.0 * luma_n + luma_nw + luma_ne)
        + abs(-2.0 * luma_m + luma_w + luma_e) * 2.0
        + abs(-2.0 * luma_s + luma_sw + luma_se);
    let is_horizontal = edge_h >= edge_v;

    let luma1 = select(luma_w, luma_n, is_horizontal);
    let luma2 = select(luma_e, luma_s, is_horizontal);
    let grad1 = abs(luma1 - luma_m);
    let grad2 = abs(luma2 - luma_m);
    let is_1_steepest = grad1 >= grad2;
    let grad_scaled = 0.25 * max(grad1, grad2);

    let step_len_base = select(inv.x, inv.y, is_horizontal);
    let step_len = select(step_len_base, -step_len_base, is_1_steepest);
    let luma_local_avg = 0.5 * (select(luma2, luma1, is_1_steepest) + luma_m);

    var curr_uv = in.uv;
    if (is_horizontal) {
        curr_uv.y = curr_uv.y + step_len * 0.5;
    } else {
        curr_uv.x = curr_uv.x + step_len * 0.5;
    }

    let edge_step = select(vec2<f32>(0.0, inv.y), vec2<f32>(inv.x, 0.0), is_horizontal);
    var uv1 = curr_uv - edge_step;
    var uv2 = curr_uv + edge_step;

    var luma_end1 = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(uv1, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb) - luma_local_avg;
    var luma_end2 = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(uv2, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb) - luma_local_avg;
    var reached1 = abs(luma_end1) >= grad_scaled;
    var reached2 = abs(luma_end2) >= grad_scaled;

    // 4-step bilateral edge-span search along edge tangent.
    for (var step_i: u32 = 0u; step_i < 4u; step_i = step_i + 1u) {
        if (!reached1) {
            uv1 = uv1 - edge_step * 1.5;
            luma_end1 = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(uv1, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb) - luma_local_avg;
            reached1 = abs(luma_end1) >= grad_scaled;
        }
        if (!reached2) {
            uv2 = uv2 + edge_step * 1.5;
            luma_end2 = fxaa_luma(textureSampleLevel(ldr_snap_tex, linear_sampler, clamp(uv2, vec2<f32>(0.0005), vec2<f32>(0.9995)), 0.0).rgb) - luma_local_avg;
            reached2 = abs(luma_end2) >= grad_scaled;
        }
    }

    let dist1 = select(in.uv.y - uv1.y, in.uv.x - uv1.x, is_horizontal);
    let dist2 = select(uv2.y - in.uv.y, uv2.x - in.uv.x, is_horizontal);
    let is_dir1 = dist1 < dist2;
    let dist_min = min(dist1, dist2);
    let span = max(dist1 + dist2, 1e-5);
    let pixel_offset = -dist_min / span + 0.5;

    let luma_m_smaller = luma_m < luma_local_avg;
    let correct_var = (select(luma_end2, luma_end1, is_dir1) < 0.0) != luma_m_smaller;
    let edge_offset = select(0.0, pixel_offset, correct_var);
    let final_offset = max(edge_offset, subpix_offset);

    var final_uv = in.uv;
    if (is_horizontal) {
        final_uv.y = final_uv.y + final_offset * step_len;
    } else {
        final_uv.x = final_uv.x + final_offset * step_len;
    }

    let final_rgb = textureSampleLevel(
        ldr_snap_tex,
        linear_sampler,
        clamp(final_uv, vec2<f32>(0.0005), vec2<f32>(0.9995)),
        0.0,
    ).rgb;
    return vec4<f32>(final_rgb, rgba_m.a);
}

@fragment
fn fs_fxaa(in: FxaaVsOut) -> @location(0) vec4<f32> {
    return fxaa_encode_output(eval_fxaa_srgb(in));
}

@fragment
fn fs_fxaa_srgb_target(in: FxaaVsOut) -> @location(0) vec4<f32> {
    let srgb_rgba = eval_fxaa_srgb(in);
    return vec4<f32>(
        fxaa_srgb_to_linear_channel(srgb_rgba.r),
        fxaa_srgb_to_linear_channel(srgb_rgba.g),
        fxaa_srgb_to_linear_channel(srgb_rgba.b),
        srgb_rgba.a,
    );
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dof_coc_fxaa_uniforms_and_digests_are_deterministic() {
        let def_dof = DepthOfField3dSettings::default();
        let def_fxaa = Fxaa3dSettings::default();
        assert!(!def_dof.enabled && !def_fxaa.enabled);

        let dof = DepthOfField3dSettings::cinematic(8.0, 2.0, 6.0);
        assert_eq!(
            dof.evaluate_signed_coc(8.0),
            0.0,
            "exact focal plane must have CoC == 0"
        );
        assert_eq!(
            dof.evaluate_signed_coc(6.5),
            0.0,
            "inside focus_range must have CoC == 0"
        );
        assert_eq!(
            dof.evaluate_signed_coc(9.5),
            0.0,
            "inside focus_range must have CoC == 0"
        );
        assert!(
            dof.evaluate_signed_coc(2.5) < -0.4,
            "near foreground must have negative CoC"
        );
        assert!(
            dof.evaluate_signed_coc(18.0) > 0.6,
            "far background must have positive CoC"
        );

        let fxaa = Fxaa3dSettings::high_quality();
        assert!(fxaa.enabled);
        let u_dof = dof.to_uniform(320, 180, 100.0, 1.0);
        let u_fxaa = fxaa.to_uniform(320, 180);
        assert_eq!(std::mem::size_of_val(&u_dof), 48);
        assert_eq!(std::mem::size_of_val(&u_fxaa), 32);

        assert_eq!(dof.state_digest_u64(), dof.state_digest_u64());
        assert_ne!(dof.state_digest_u64(), def_dof.state_digest_u64());
        assert_eq!(fxaa.state_digest_u64(), fxaa.state_digest_u64());
        assert_ne!(fxaa.state_digest_u64(), def_fxaa.state_digest_u64());
    }
}
