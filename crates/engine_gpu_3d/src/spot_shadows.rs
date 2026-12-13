//! Camera-relative `f64` perspective shadow-casting spotlights (`2×2` `Depth24Plus` atlas,
//! up to [`MAX_SHADOW_SPOT_LIGHTS_3D`] = 4 simultaneous shadow-casting [`SpotLight3d`]s).
//!
//! - Renders all active shadow-casting spotlights inside **1 shared depth pass** using
//!   `set_viewport` + `set_scissor_rect` across 4 atlas quadrants (`TL`, `TR`, `BL`, `BR`),
//!   honoring GPU skeletal skinning, hardware instancing, and double-sided materials.
//! - Samples all 4 tiles with `2×2` hardware PCF in strict uniform control flow inside the
//!   Forward+ PBR & Cel fragment shaders (100% WebGPU and GLSL ES 3.00 compliant).
//! - Skips the depth pass completely when no spotlight sets `casts_shadow = true` (zero
//!   draw calls and bit-identical output on scenes without shadowed spotlights).
//! - Computes perspective light-space view-projection matrices from camera-relative `f64`
//!   coordinates so `+100 km` world shifts render bit-identically.

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::camera3d::{Camera3d, SpotLight3d, look_at_rh, perspective_rh_zo};

/// Maximum simultaneous perspective shadow-casting spotlights packed in the `2×2` atlas.
pub const MAX_SHADOW_SPOT_LIGHTS_3D: u32 = 4;

/// Resolution of each quadrant in the `2×2` spotlight perspective shadow atlas (`512×512` total).
pub const SPOT_SHADOW_TILE_DIM_3D: u32 = 256;

/// Uniform table of up to 4 camera-relative spotlight perspective shadow matrices (`320` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SpotShadowTable3d {
    /// Camera-relative perspective light-space `view_proj` matrix for each atlas slot `0..4`.
    pub view_projs: [[[f32; 4]; 4]; 4],
    /// `[enabled (0.0/1.0), depth_bias, texel_half, 0.0]` for each atlas slot `0..4`.
    pub params: [[f32; 4]; 4],
}

impl Default for SpotShadowTable3d {
    fn default() -> Self {
        let ident = Mat4::IDENTITY.to_cols_array_2d();
        Self {
            view_projs: [ident; 4],
            params: [[0.0, 0.0025, 0.5 / 256.0, 0.0]; 4],
        }
    }
}

/// Per-tile slot selector uniform (`16` bytes) for [`SPOT_SHADOW_DEPTH_WGSL`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct SpotShadowSlotUniform3d {
    /// Active spotlight atlas slot index (`0.0`, `1.0`, `2.0`, or `3.0`).
    pub slot_index: f32,
    /// Explicit 16-byte alignment padding.
    pub _pad0: f32,
    /// Explicit 16-byte alignment padding.
    pub _pad1: f32,
    /// Explicit 16-byte alignment padding.
    pub _pad2: f32,
}

const _: () = {
    assert!(std::mem::size_of::<SpotShadowTable3d>() == 320);
    assert!(std::mem::size_of::<SpotShadowSlotUniform3d>() == 16);
};

/// Computes the camera-relative `f64` perspective light-space view-projection matrix (`[0, 1]` Z)
/// matching a [`SpotLight3d`]'s cone apex, direction, outer cone angle, and attenuation range.
#[must_use]
pub fn spot_light_view_proj_camera_relative(spot: &SpotLight3d, camera: &Camera3d) -> Mat4 {
    let eye_rel: Vec3 = camera.relative_position(spot.position_world);
    let dir = {
        let dx = f64::from(spot.direction[0]);
        let dy = f64::from(spot.direction[1]);
        let dz = f64::from(spot.direction[2]);
        let len = (dx * dx + dy * dy + dz * dz).sqrt();
        if len.is_finite() && len > 1e-30 {
            #[allow(clippy::cast_possible_truncation)]
            Vec3::new((dx / len) as f32, (dy / len) as f32, (dz / len) as f32)
        } else {
            Vec3::NEG_Y
        }
    };
    let up = if dir.y.abs() > 0.97 { Vec3::Z } else { Vec3::Y };
    let view = look_at_rh(eye_rel, eye_rel + dir, up);
    let outer = if spot.outer_angle_rad.is_finite() {
        spot.outer_angle_rad.clamp(0.05, 1.48)
    } else {
        0.6
    };
    let fov_y = (outer * 2.0).clamp(0.10, 2.96);
    let far = if spot.range.is_finite() {
        spot.range.clamp(0.5, 10_000.0)
    } else {
        25.0
    };
    let near = (far * 0.015).clamp(0.06, 0.40).min(far * 0.25);
    let proj = perspective_rh_zo(fov_y, 1.0, near, far);
    proj * view
}

/// Perspective spotlight shadow-atlas depth shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
///
/// Shares `@group(1)` (`ObjectTable3d` + `SkinPalette3d`) and vertex/instance layouts with
/// `SHADOW_DEPTH_WGSL`, supporting static, skinned, hardware-instanced, and double-sided casters.
pub const SPOT_SHADOW_DEPTH_WGSL: &str = r#"
struct SpotShadowTable3d {
    view_projs: array<mat4x4<f32>, 4>,
    params: array<vec4<f32>, 4>,
};

struct SpotShadowSlotUniform3d {
    slot_index: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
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

@group(0) @binding(0) var<uniform> spot_shadows: SpotShadowTable3d;
@group(0) @binding(1) var<uniform> spot_slot: SpotShadowSlotUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;

fn eval_spot_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-4);
    let wn = weights / w_sum;
    let j0 = min(base + (joints_packed & 255u), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 255u), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 255u), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 255u), 63u);
    return skin_palette.joints[j0] * wn.x
         + skin_palette.joints[j1] * wn.y
         + skin_palette.joints[j2] * wn.z
         + skin_palette.joints[j3] * wn.w;
}

@vertex
fn vs_spot_shadow(
    @location(0) position: vec3<f32>,
    @location(3) object_index: u32,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
) -> @builtin(position) vec4<f32> {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_spot_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    var active_model = obj.model;
    if (inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(inst_c0, inst_c1, inst_c2, inst_c3);
    }
    let rel_world = active_model * (skin_mat * vec4<f32>(position, 1.0));
    let s = spot_slot.slot_index;
    if (s > 2.5) {
        return spot_shadows.view_projs[3] * rel_world;
    } else if (s > 1.5) {
        return spot_shadows.view_projs[2] * rel_world;
    } else if (s > 0.5) {
        return spot_shadows.view_projs[1] * rel_world;
    }
    return spot_shadows.view_projs[0] * rel_world;
}

@fragment
fn fs_spot_shadow() {}
"#;

macro_rules! spot_shadow_cutout_wgsl {
    ($enable_header:expr, $mat_bindings:expr, $mat_sampler:expr) => {
        concat!(
            $enable_header,
            r#"
struct SpotShadowTable3d {
    view_projs: array<mat4x4<f32>, 4>,
    params: array<vec4<f32>, 4>,
};

struct SpotShadowSlotUniform3d {
    slot_index: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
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

@group(0) @binding(0) var<uniform> spot_shadows: SpotShadowTable3d;
@group(0) @binding(1) var<uniform> spot_slot: SpotShadowSlotUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;
"#,
            $mat_bindings,
            r#"

struct SpotCutoutVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) object_index: u32,
};

fn eval_spot_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
    if (skin_flag < 0.5) {
        return mat4x4<f32>(
            vec4<f32>(1.0, 0.0, 0.0, 0.0),
            vec4<f32>(0.0, 1.0, 0.0, 0.0),
            vec4<f32>(0.0, 0.0, 1.0, 0.0),
            vec4<f32>(0.0, 0.0, 0.0, 1.0),
        );
    }
    let base = u32(floor(skin_flag + 0.5)) - 1u;
    let w_sum = max(weights.x + weights.y + weights.z + weights.w, 1e-4);
    let wn = weights / w_sum;
    let j0 = min(base + (joints_packed & 255u), 63u);
    let j1 = min(base + ((joints_packed >> 8u) & 255u), 63u);
    let j2 = min(base + ((joints_packed >> 16u) & 255u), 63u);
    let j3 = min(base + ((joints_packed >> 24u) & 255u), 63u);
    return skin_palette.joints[j0] * wn.x
         + skin_palette.joints[j1] * wn.y
         + skin_palette.joints[j2] * wn.z
         + skin_palette.joints[j3] * wn.w;
}

@vertex
fn vs_spot_shadow_cutout(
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
) -> SpotCutoutVsOut {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_spot_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    let skin_rot = mat3x3<f32>(skin_mat[0].xyz, skin_mat[1].xyz, skin_mat[2].xyz);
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
    let s = spot_slot.slot_index;
    var clip_pos: vec4<f32>;
    if (s > 2.5) {
        clip_pos = spot_shadows.view_projs[3] * rel_world;
    } else if (s > 1.5) {
        clip_pos = spot_shadows.view_projs[2] * rel_world;
    } else if (s > 0.5) {
        clip_pos = spot_shadows.view_projs[1] * rel_world;
    } else {
        clip_pos = spot_shadows.view_projs[0] * rel_world;
    }
    var out: SpotCutoutVsOut;
    out.clip_pos = clip_pos;
    out.rel_world_pos = rel_world.xyz;
    out.world_normal = normalize(nmat * normalize(skin_rot * normal));
    out.uv = uv;
    out.object_index = idx;
    return out;
}
"#,
            $mat_sampler,
            r#"
@fragment
fn fs_spot_shadow_cutout(in: SpotCutoutVsOut) {
    let obj = objects.items[in.object_index];
    let cutoff_milli = obj.texture_slots.w & 0xFFFFu;
    if (cutoff_milli == 0u) {
        return;
    }
    let uv_scale_xy = vec2<f32>(obj.uv_normal_params.x, obj.uv_normal_params.z);
    let tex_uv = in.uv * uv_scale_xy + obj.cel_params.yz;
    var raw_a = sample_cutout_albedo_lod0(tex_uv, obj.texture_slots.x);
    let tri_scale = obj.pbr_ext.z;
    if (tri_scale > 0.0001) {
        let n_geom = normalize(in.world_normal);
        let tri_p = in.rel_world_pos * tri_scale + obj.triplanar_phase_sharp.xyz;
        let sharpness = clamp(obj.triplanar_phase_sharp.w, 1.0, 16.0);
        let bw_raw = pow(max(abs(n_geom), vec3<f32>(1e-4)), vec3<f32>(sharpness));
        let bw = bw_raw / max(bw_raw.x + bw_raw.y + bw_raw.z, 1e-4);
        raw_a = sample_cutout_albedo_lod0(tri_p.zy, obj.texture_slots.x) * bw.x
            + sample_cutout_albedo_lod0(tri_p.xz, obj.texture_slots.x) * bw.y
            + sample_cutout_albedo_lod0(tri_p.xy, obj.texture_slots.x) * bw.z;
    }
    let base_alpha = clamp(raw_a * obj.outline_color_pad.w, 0.0, 1.0);
    if (base_alpha < f32(cutoff_milli) * 0.001) {
        discard;
    }
}
"#
        )
    };
}

/// Alpha-cutout (`AlphaMode3d::Mask`) spotlight shadow-atlas shader using native `binding_array` (`Tier3NativeModern`).
pub const SPOT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL: &str = spot_shadow_cutout_wgsl!(
    "enable wgpu_binding_array;\n",
    "@group(2) @binding(0) var mat_textures: binding_array<texture_2d<f32>, 32>;\n@group(2) @binding(1) var mat_sampler: sampler;",
    r#"
fn sample_cutout_albedo_lod0(uv: vec2<f32>, slot: u32) -> f32 {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).a;
}
"#
);

/// Alpha-cutout (`AlphaMode3d::Mask`) spotlight shadow-atlas shader using bounded `@group(2)` maps (`ShaderTier::WebGl2Compat`).
pub const SPOT_SHADOW_CUTOUT_BOUNDED_WGSL: &str = spot_shadow_cutout_wgsl!(
    "",
    "@group(2) @binding(0) var albedo_tex: texture_2d<f32>;\n@group(2) @binding(1) var normal_tex: texture_2d<f32>;\n@group(2) @binding(2) var orm_tex: texture_2d<f32>;\n@group(2) @binding(3) var mat_sampler: sampler;\n@group(2) @binding(4) var emissive_tex: texture_2d<f32>;",
    r#"
fn sample_cutout_albedo_lod0(uv: vec2<f32>, _slot: u32) -> f32 {
    return textureSampleLevel(albedo_tex, mat_sampler, uv, 0.0).a;
}
"#
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spot_light_perspective_matrix_projects_cone_center_and_is_100km_bit_identical() {
        let spot0 = SpotLight3d {
            position_world: [0.0, 5.0, 2.0],
            direction: [0.0, -1.0, -0.5],
            color: [1.0, 0.9, 0.7],
            intensity: 12.0,
            range: 20.0,
            inner_angle_rad: 0.30,
            outer_angle_rad: 0.55,
            casts_shadow: true,
            shadow_bias: 0.0025,
        };
        let cam0 = Camera3d::default();
        let vp0 = spot_light_view_proj_camera_relative(&spot0, &cam0);

        // Point directly ahead along the spotlight beam at 4 m maps to NDC (0, 0) with depth in (0, 1).
        let dir = Vec3::from_array(spot0.direction).normalize();
        let target_world = [
            spot0.position_world[0] + f64::from(dir.x) * 4.0,
            spot0.position_world[1] + f64::from(dir.y) * 4.0,
            spot0.position_world[2] + f64::from(dir.z) * 4.0,
        ];
        let target_rel = cam0.relative_position(target_world);
        let clip = vp0 * target_rel.extend(1.0);
        assert!(clip.w > 0.0);
        let ndc = clip.truncate() / clip.w;
        assert!(
            ndc.x.abs() < 1e-4 && ndc.y.abs() < 1e-4,
            "beam center must hit NDC origin: {ndc:?}"
        );
        assert!(
            ndc.z > 0.5 && ndc.z < 1.0,
            "4m depth must lie inside (0, 1): {}",
            ndc.z
        );

        // +100 km world shift produces 100% bit-identical perspective light-space matrix!
        let off = [100_000.0, -5_000.0, 100_000.0];
        let spot_far = SpotLight3d {
            position_world: [
                spot0.position_world[0] + off[0],
                spot0.position_world[1] + off[1],
                spot0.position_world[2] + off[2],
            ],
            ..spot0
        };
        let cam_far = Camera3d {
            position_world: [
                cam0.position_world[0] + off[0],
                cam0.position_world[1] + off[1],
                cam0.position_world[2] + off[2],
            ],
            target_world: [
                cam0.target_world[0] + off[0],
                cam0.target_world[1] + off[1],
                cam0.target_world[2] + off[2],
            ],
            ..cam0
        };
        let vp_far = spot_light_view_proj_camera_relative(&spot_far, &cam_far);
        assert_eq!(vp0.to_cols_array(), vp_far.to_cols_array());
    }
}
