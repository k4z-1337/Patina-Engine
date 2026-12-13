//! Camera-relative `f64` omnidirectional 360° shadow-casting point lights (`768×1024` `Depth24Plus`
//! `3×2`-per-light cube-face atlas, up to [`MAX_SHADOW_POINT_LIGHTS_3D`] = 2 simultaneous 360°
//! shadow-casting [`PointLight3d`]s).
//!
//! - Renders all 6 exact 90°-FOV linear perspective cube faces (`+X, -X, +Y, -Y, +Z, -Z`) per
//!   active shadow-casting point light inside **1 shared depth pass** using `set_viewport` +
//!   `set_scissor_rect`, honoring GPU skeletal skinning, hardware instancing, and double-sided
//!   casters (zero paraboloid distortion even on low-poly walls/floors/boxes).
//! - Computes the dominant cube face, half-texel-clamped atlas UV, and exact perspective NDC
//!   depth analytically in the Forward+ PBR & Cel fragment shaders using a compact `64`-byte
//!   [`PointShadowTable3d`] and samples `2×2` hardware PCF in strict uniform control flow
//!   (100% WebGPU and GLSL ES 3.00 compliant, zero `texture_depth_cube` requirement).
//! - Skips the depth pass completely when no point light sets `casts_shadow = true` (0 draws and
//!   bit-identical output on scenes without shadowed point lights).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};

use crate::camera3d::{Camera3d, PointLight3d, look_to_rh, perspective_rh_zo};

/// Maximum simultaneous omnidirectional 360° shadow-casting point lights (`2 × 6 = 12` faces).
pub const MAX_SHADOW_POINT_LIGHTS_3D: u32 = 2;

/// Resolution of each cube-face tile inside the point-light shadow atlas (`256×256` per face).
pub const POINT_SHADOW_TILE_DIM_3D: u32 = 256;

/// Total width of the `3 × 4` point-light shadow atlas (`3 × 256 = 768` texels).
pub const POINT_SHADOW_ATLAS_WIDTH_3D: u32 = POINT_SHADOW_TILE_DIM_3D * 3;

/// Total height of the `3 × 4` point-light shadow atlas (`4 × 256 = 1024` texels: 2 rows per light).
pub const POINT_SHADOW_ATLAS_HEIGHT_3D: u32 = POINT_SHADOW_TILE_DIM_3D * 4;

/// Total cube-face tiles across all shadow-casting point light slots (`2 × 6 = 12`).
pub const POINT_SHADOW_TOTAL_TILES_3D: usize = 12;

/// Compact fragment-stage uniform table for up to 2 omnidirectional shadow-casting point lights (`64` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PointShadowTable3d {
    /// `[rel_pos_x, rel_pos_y, rel_pos_z, far_range]` in camera-relative coordinates for each slot `0..2`.
    pub pos_range: [[f32; 4]; 2],
    /// `[enabled (0.0/1.0), depth_bias, near_plane, 0.0]` for each slot `0..2`.
    pub params: [[f32; 4]; 2],
}

impl Default for PointShadowTable3d {
    fn default() -> Self {
        Self {
            pos_range: [[0.0, 0.0, 0.0, 10.0]; 2],
            params: [[0.0, 0.0025, 0.08, 0.0]; 2],
        }
    }
}

/// Per-face camera-relative perspective light-space matrix uniform (`64` bytes) for
/// [`POINT_SHADOW_DEPTH_WGSL`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PointShadowFaceUniform3d {
    /// Camera-relative 90°-FOV cube-face `proj * view` matrix.
    pub view_proj: [[f32; 4]; 4],
}

impl Default for PointShadowFaceUniform3d {
    fn default() -> Self {
        Self {
            view_proj: Mat4::IDENTITY.to_cols_array_2d(),
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<PointShadowTable3d>() == 64);
    assert!(std::mem::size_of::<PointShadowFaceUniform3d>() == 64);
};

/// Returns the clamped `(near, far)` clip planes used for a shadow-casting [`PointLight3d`].
#[must_use]
pub fn point_light_shadow_clip_planes(radius: f32) -> (f32, f32) {
    let far = if radius.is_finite() {
        radius.clamp(0.5, 10_000.0)
    } else {
        25.0
    };
    let near = (far * 0.012).clamp(0.05, 0.25).min(far * 0.25);
    (near, far)
}

/// Computes all 6 camera-relative `f64` 90°-FOV perspective cube-face `view_proj` matrices
/// (`[+X, -X, +Y, -Y, +Z, -Z]`) for a shadow-casting [`PointLight3d`].
#[must_use]
pub fn point_light_cube_face_view_projs(light: &PointLight3d, camera: &Camera3d) -> [Mat4; 6] {
    let eye_rel: Vec3 = camera.relative_position(light.position_world);
    let (near, far) = point_light_shadow_clip_planes(light.radius);
    let proj = perspective_rh_zo(std::f32::consts::FRAC_PI_2, 1.0, near, far);

    const FACE_DIRS: [(Vec3, Vec3); 6] = [
        (Vec3::X, Vec3::Y),         // 0: +X
        (Vec3::NEG_X, Vec3::Y),     // 1: -X
        (Vec3::Y, Vec3::Z),         // 2: +Y
        (Vec3::NEG_Y, Vec3::NEG_Z), // 3: -Y
        (Vec3::Z, Vec3::Y),         // 4: +Z
        (Vec3::NEG_Z, Vec3::Y),     // 5: -Z
    ];

    let mut mats = [Mat4::IDENTITY; 6];
    for (i, &(dir, up)) in FACE_DIRS.iter().enumerate() {
        let view = look_to_rh(eye_rel, dir, up);
        mats[i] = proj * view;
    }
    mats
}

/// Analytic CPU mirror of the WGSL cube-face selector, local UV, and `[0, 1]` NDC depth calculation
/// used by `sample_point_shadows_pcf` (for unit verification against [`point_light_cube_face_view_projs`]).
#[must_use]
pub fn point_shadow_analytic_face_uv_depth(d: Vec3, near: f32, far: f32) -> (u32, [f32; 2], f32) {
    let fin = |v: f32| -> f64 { if v.is_finite() { f64::from(v) } else { 0.0 } };
    let dx = fin(d.x);
    let dy = fin(d.y);
    let dz = fin(d.z);
    let ax = dx.abs();
    let ay = dy.abs();
    let az = dz.abs();
    let (face, axis, sc, tc) = if ax >= ay && ax >= az {
        if dx >= 0.0 {
            (0u32, ax, dz, dy) // +X
        } else {
            (1u32, ax, -dz, dy) // -X
        }
    } else if ay >= ax && ay >= az {
        if dy >= 0.0 {
            (2u32, ay, dx, dz) // +Y
        } else {
            (3u32, ay, dx, -dz) // -Y
        }
    } else if dz >= 0.0 {
        (4u32, az, -dx, dy) // +Z
    } else {
        (5u32, az, dx, dy) // -Z
    };
    let safe_axis = axis.max(1e-5);
    #[allow(clippy::cast_possible_truncation)]
    let u = (0.5 + 0.5 * (sc / safe_axis)).clamp(0.0, 1.0) as f32;
    #[allow(clippy::cast_possible_truncation)]
    let v = (0.5 - 0.5 * (tc / safe_axis)).clamp(0.0, 1.0) as f32;
    let n = if near.is_finite() {
        f64::from(near).max(1e-4)
    } else {
        0.05
    };
    let f = if far.is_finite() && f64::from(far) > n + 1e-4 {
        f64::from(far)
    } else {
        n + 1.0
    };
    // Rewrite `(f * (axis - n)) / (axis * (f - n))` as `(f / (f - n)) * (1.0 - n / axis)` so
    // `f * axis` never overflows even for `axis ~ 1e38`!
    let ndc_z_f64 = (f / (f - n)) * (1.0 - n / safe_axis);
    #[allow(clippy::cast_possible_truncation)]
    let ndc_z = if ndc_z_f64.is_finite() {
        ndc_z_f64 as f32
    } else {
        1.0
    };
    (face, [u, v], ndc_z)
}

/// Omnidirectional point-light cube-face shadow-atlas depth shader (`ShaderTier::WebGl2Compat`,
/// GLSL ES 3.00 clean).
///
/// Shares `@group(1)` (`ObjectTable3d` + `SkinPalette3d`) and vertex/instance layouts with
/// `SHADOW_DEPTH_WGSL`, supporting static, skinned, hardware-instanced, and double-sided casters.
pub const POINT_SHADOW_DEPTH_WGSL: &str = r#"
struct PointShadowFaceUniform3d {
    view_proj: mat4x4<f32>,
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

@group(0) @binding(0) var<uniform> point_face: PointShadowFaceUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;

fn eval_point_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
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
fn vs_point_shadow(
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
    let skin_mat = eval_point_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
    var active_model = obj.model;
    if (inst_tint.w > 0.5) {
        active_model = mat4x4<f32>(inst_c0, inst_c1, inst_c2, inst_c3);
    }
    let rel_world = active_model * (skin_mat * vec4<f32>(position, 1.0));
    return point_face.view_proj * rel_world;
}

@fragment
fn fs_point_shadow() {}
"#;

macro_rules! point_shadow_cutout_wgsl {
    ($enable_header:expr, $mat_bindings:expr, $mat_sampler:expr) => {
        concat!(
            $enable_header,
            r#"
struct PointShadowFaceUniform3d {
    view_proj: mat4x4<f32>,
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

@group(0) @binding(0) var<uniform> point_face: PointShadowFaceUniform3d;
@group(1) @binding(0) var<uniform> objects: ObjectTable3d;
@group(1) @binding(1) var<uniform> skin_palette: SkinPalette3d;
"#,
            $mat_bindings,
            r#"

struct PointCutoutVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) rel_world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) object_index: u32,
};

fn eval_point_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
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
fn vs_point_shadow_cutout(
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
) -> PointCutoutVsOut {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_point_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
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
    var out: PointCutoutVsOut;
    out.clip_pos = point_face.view_proj * rel_world;
    out.rel_world_pos = rel_world.xyz;
    let raw_wn = nmat * (skin_rot * normal);
    let wn_l2 = dot(raw_wn, raw_wn);
    out.world_normal = select(vec3<f32>(0.0, 1.0, 0.0), raw_wn * inverseSqrt(max(wn_l2, 1e-12)), wn_l2 > 1e-12);
    out.uv = uv;
    out.object_index = idx;
    return out;
}
"#,
            $mat_sampler,
            r#"
@fragment
fn fs_point_shadow_cutout(in: PointCutoutVsOut) {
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
        let ng_l2 = dot(in.world_normal, in.world_normal);
        let n_geom = select(vec3<f32>(0.0, 1.0, 0.0), in.world_normal * inverseSqrt(max(ng_l2, 1e-12)), ng_l2 > 1e-12);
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

/// Alpha-cutout (`AlphaMode3d::Mask`) point-light cube-face shadow-atlas shader using native `binding_array` (`Tier3NativeModern`).
pub const POINT_SHADOW_CUTOUT_BINDING_ARRAY_WGSL: &str = point_shadow_cutout_wgsl!(
    "enable wgpu_binding_array;\n",
    "@group(2) @binding(0) var mat_textures: binding_array<texture_2d<f32>, 32>;\n@group(2) @binding(1) var mat_sampler: sampler;",
    r#"
fn sample_cutout_albedo_lod0(uv: vec2<f32>, slot: u32) -> f32 {
    return textureSampleLevel(mat_textures[min(slot, 31u)], mat_sampler, uv, 0.0).a;
}
"#
);

/// Alpha-cutout (`AlphaMode3d::Mask`) point-light cube-face shadow-atlas shader using bounded `@group(2)` maps (`ShaderTier::WebGl2Compat`).
pub const POINT_SHADOW_CUTOUT_BOUNDED_WGSL: &str = point_shadow_cutout_wgsl!(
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
    fn all_six_cube_faces_match_analytic_uv_depth_and_are_100km_bit_identical() {
        let light0 = PointLight3d {
            position_world: [1.5, 2.2, -0.8],
            color: [1.0, 0.8, 0.5],
            intensity: 16.0,
            radius: 12.0,
            casts_shadow: true,
            shadow_bias: 0.0025,
        };
        let cam0 = Camera3d::default();
        let faces0 = point_light_cube_face_view_projs(&light0, &cam0);
        let (near, far) = point_light_shadow_clip_planes(light0.radius);
        let light_rel = cam0.relative_position(light0.position_world);

        // Probe off-center points in all 6 cube face cones (+X, -X, +Y, -Y, +Z, -Z):
        // analytic UV + NDC Z MUST match exact matrix projection `faces[f] * p` to < 1e-5!
        let probes = [
            (0u32, Vec3::new(3.2, 1.1, -0.7)),  // +X
            (1u32, Vec3::new(-4.1, -0.9, 1.4)), // -X
            (2u32, Vec3::new(0.8, 3.6, -1.2)),  // +Y
            (3u32, Vec3::new(-1.0, -2.8, 0.9)), // -Y
            (4u32, Vec3::new(-1.1, 0.7, 3.5)),  // +Z
            (5u32, Vec3::new(1.3, -0.6, -4.4)), // -Z
        ];
        for (expected_face, delta) in probes {
            let (face, [au, av], az) = point_shadow_analytic_face_uv_depth(delta, near, far);
            assert_eq!(face, expected_face);
            let p_rel = light_rel + delta;
            let clip = faces0[usize::try_from(face).unwrap()] * p_rel.extend(1.0);
            assert!(clip.w > 0.0);
            let ndc = clip.truncate() / clip.w;
            let mu = 0.5 + 0.5 * ndc.x;
            let mv = 0.5 - 0.5 * ndc.y;
            assert!(
                (au - mu).abs() < 1e-5 && (av - mv).abs() < 1e-5 && (az - ndc.z).abs() < 1e-5,
                "face {face} analytic ({au},{av},{az}) vs matrix ({mu},{mv},{})",
                ndc.z
            );
        }

        // +100 km camera-relative shift produces 100% bit-identical cube-face matrices!
        let off = [100_000.0, -5_000.0, 100_000.0];
        let light_far = PointLight3d {
            position_world: [
                light0.position_world[0] + off[0],
                light0.position_world[1] + off[1],
                light0.position_world[2] + off[2],
            ],
            ..light0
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
        let faces_far = point_light_cube_face_view_projs(&light_far, &cam_far);
        for i in 0..6 {
            assert_eq!(faces0[i].to_cols_array(), faces_far[i].to_cols_array());
        }
    }
}
