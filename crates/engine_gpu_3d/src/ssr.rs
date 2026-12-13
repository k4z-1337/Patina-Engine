//! Removable half-resolution Screen-Space Reflections (`Ssr3dFeature`) for `engine_gpu_3d`.
//!
//! Renders a self-contained half-resolution 1× MRT geometry prepass:
//! - Attachment 0 (`Rgba8Unorm`): Octahedral view-space normal (`.rg`) + 16-bit packed linear depth (`.ba`)
//! - Attachment 1 (`Rgba8Unorm`): Surface roughness (`.r`), metallic (`.g`), cel-style flag (`.b`)
//!
//! Followed by a view-space linear + 4-step binary-refinement raymarch pass (`SSR_TRACE_WGSL`)
//! reading the resolved single-sample HDR scene (`hdr_color_tex`) so reflections work identically
//! across **MSAA 4× and MSAA 1×**, and across **Vulkan, WebGPU, GL, and WebGL2** (`GLSL ES 3.00`).
//! Disabling `enable_ssr` binds a 1×1 transparent black fallback with zero shader permutations.

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    DeclaredPass, DeclaredTarget, FeatureManifest, GpuTier, PassKind, RenderFeature, TextureFormat,
};

/// Removable Screen-Space Reflections render feature (`Ssr3dFeature`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Ssr3dFeature;

impl RenderFeature for Ssr3dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "ssr_3d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: true,
            fallback_description:
                "disables half-res screen-space reflections and keeps split-sum specular IBL"
                    .to_owned(),
            declared_targets: vec![
                DeclaredTarget {
                    name: "ssr_gbuf_nd_3d".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                },
                DeclaredTarget {
                    name: "ssr_gbuf_mat_3d".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                },
                DeclaredTarget {
                    name: "ssr_color_3d".to_owned(),
                    format: TextureFormat::Rgba16Float,
                    external: false,
                },
            ],
            declared_passes: vec![
                DeclaredPass {
                    name: "ssr_prepass_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    outputs: vec!["ssr_gbuf_nd_3d".to_owned(), "ssr_gbuf_mat_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "ssr_trace_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec![
                        "hdr_color_3d".to_owned(),
                        "ssr_gbuf_nd_3d".to_owned(),
                        "ssr_gbuf_mat_3d".to_owned(),
                    ],
                    outputs: vec!["ssr_color_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
            ],
            ..FeatureManifest::default()
        }
    }
}

/// Uniform block for the half-resolution SSR raymarch pass (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct SsrUniform3d {
    /// `[tan_x, tan_y, max_depth, max_ray_distance]`.
    pub params0: [f32; 4],
    /// `[thickness, intensity, max_roughness, inv_width]`.
    pub params1: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<SsrUniform3d>() == 32);
};

/// Half-resolution MRT prepass writing View-Space Normal + 16-bit Linear Depth (`@location(0)`)
/// and PBR surface Roughness / Metallic / Style (`@location(1)`), GLSL ES 3.00 clean.
pub const SSR_PREPASS_WGSL: &str = r#"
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

struct SsrPrepassOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) view_depth: f32,
    @location(2) @interpolate(flat) object_index: u32,
};

struct SsrGbufOut {
    @location(0) normal_depth: vec4<f32>,
    @location(1) mat_props: vec4<f32>,
};

fn eval_skin_matrix(skin_flag: f32, joints_packed: u32, weights: vec4<f32>) -> mat4x4<f32> {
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

fn oct_encode_view_n(n_in: vec3<f32>) -> vec2<f32> {
    let nl2 = dot(n_in, n_in);
    let n = select(vec3<f32>(0.0, 0.0, 1.0), n_in * inverseSqrt(max(nl2, 1e-12)), nl2 > 1e-12);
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
fn vs_ssr_prepass(
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(3) object_index: u32,
    @location(5) joints_packed: u32,
    @location(6) weights: vec4<f32>,
    @location(7) inst_c0: vec4<f32>,
    @location(8) inst_c1: vec4<f32>,
    @location(9) inst_c2: vec4<f32>,
    @location(10) inst_c3: vec4<f32>,
    @location(11) inst_tint: vec4<f32>,
) -> SsrPrepassOut {
    let idx = min(object_index, 63u);
    let obj = objects.items[idx];
    let skin_mat = eval_skin_matrix(obj.uv_normal_params.w, joints_packed, weights);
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
    let raw_wn = nmat * (skin_mat3 * normal);
    let wn_l2 = dot(raw_wn, raw_wn);
    let world_n = select(vec3<f32>(0.0, 1.0, 0.0), raw_wn * inverseSqrt(max(wn_l2, 1e-12)), wn_l2 > 1e-12);
    let view_pos = (frame.view * rel_world).xyz;
    let raw_vn = (frame.view * vec4<f32>(world_n, 0.0)).xyz;
    let vn_l2 = dot(raw_vn, raw_vn);
    let view_n = select(vec3<f32>(0.0, 0.0, 1.0), raw_vn * inverseSqrt(max(vn_l2, 1e-12)), vn_l2 > 1e-12);

    var out: SsrPrepassOut;
    out.clip_pos = frame.view_proj * rel_world;
    out.view_normal = view_n;
    // Keep signed linear view depth unclamped in VS so near-plane clipping stays affine.
    out.view_depth = -view_pos.z;
    out.object_index = idx;
    return out;
}

@fragment
fn fs_ssr_prepass(
    in: SsrPrepassOut,
    @builtin(front_facing) front_facing: bool,
) -> SsrGbufOut {
    let obj = objects.items[in.object_index];
    let face_n = select(-in.view_normal, in.view_normal, front_facing);
    let enc_n = oct_encode_view_n(face_n);
    let max_d = max(frame.sky_zenith_far.w, 1.0);
    let d_norm = clamp(max(in.view_depth, 0.0) / max_d, 0.0, 0.996);
    let scaled = d_norm * 255.0;
    let d_hi = floor(scaled) / 255.0;
    let d_lo = fract(scaled);

    var out: SsrGbufOut;
    out.normal_depth = vec4<f32>(enc_n.x, enc_n.y, d_hi, d_lo);
    let is_unlit = abs(obj.emissive_style.w - 2.0) < 0.5;
    out.mat_props = vec4<f32>(
        select(clamp(obj.normal_c1_roughness.w, 0.0, 1.0), 1.0, is_unlit),
        select(clamp(obj.normal_c0_metallic.w, 0.0, 1.0), 0.0, is_unlit),
        clamp(obj.emissive_style.w, 0.0, 1.0),
        1.0,
    );
    return out;
}
"#;

/// View-space linear + 4-step binary-refinement Screen-Space Reflection raymarcher
/// (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const SSR_TRACE_WGSL: &str = r#"
struct SsrUniform3d {
    params0: vec4<f32>,
    params1: vec4<f32>,
};

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var gbuf_nd_tex: texture_2d<f32>;
@group(0) @binding(2) var gbuf_mat_tex: texture_2d<f32>;
@group(0) @binding(3) var linear_sampler: sampler;
@group(0) @binding(4) var nearest_sampler: sampler;
@group(0) @binding(5) var<uniform> ssr: SsrUniform3d;

struct QuadOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ssr_quad(@builtin(vertex_index) vid: u32) -> QuadOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: QuadOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

fn oct_decode_view_n(uv: vec2<f32>) -> vec3<f32> {
    let fx = uv.x * 2.0 - 1.0;
    let fy = uv.y * 2.0 - 1.0;
    let z = 1.0 - abs(fx) - abs(fy);
    var x = fx;
    var y = fy;
    if (z < 0.0) {
        let sx = select(-1.0, 1.0, fx >= 0.0);
        let sy = select(-1.0, 1.0, fy >= 0.0);
        x = (1.0 - abs(fy)) * sx;
        y = (1.0 - abs(fx)) * sy;
    }
    return normalize(vec3<f32>(x, y, z));
}

fn decode_depth_16(hi_lo: vec2<f32>) -> f32 {
    return hi_lo.x + hi_lo.y / 255.0;
}

fn reconstruct_view_pos(uv: vec2<f32>, linear_z: f32, tan_xy: vec2<f32>) -> vec3<f32> {
    let ndc_x = uv.x * 2.0 - 1.0;
    let ndc_y = 1.0 - uv.y * 2.0;
    return vec3<f32>(ndc_x * tan_xy.x * linear_z, ndc_y * tan_xy.y * linear_z, -linear_z);
}

fn project_view_to_uv(p: vec3<f32>, tan_xy: vec2<f32>) -> vec2<f32> {
    let inv_z = 1.0 / max(-p.z, 1e-4);
    let ndc_x = (p.x * inv_z) / max(tan_xy.x, 1e-4);
    let ndc_y = (p.y * inv_z) / max(tan_xy.y, 1e-4);
    return vec2<f32>(ndc_x * 0.5 + 0.5, 0.5 - ndc_y * 0.5);
}

@fragment
fn fs_ssr_trace(in: QuadOut) -> @location(0) vec4<f32> {
    let tan_xy = ssr.params0.xy;
    let max_depth = max(ssr.params0.z, 1.0);
    let max_dist = max(ssr.params0.w, 1.0);
    let thickness = max(ssr.params1.x, 0.05);
    let intensity = max(ssr.params1.y, 0.0);
    let max_rough = clamp(ssr.params1.z, 0.05, 0.95);

    let nd0 = textureSampleLevel(gbuf_nd_tex, nearest_sampler, in.uv, 0.0);
    let d0_norm = decode_depth_16(nd0.ba);
    if (d0_norm >= 0.990 || intensity <= 0.001) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let mat0 = textureSampleLevel(gbuf_mat_tex, nearest_sampler, in.uv, 0.0);
    let roughness = mat0.r;
    let metallic = mat0.g;
    let is_cel = mat0.b;
    if (is_cel > 0.5 || roughness >= max_rough) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let linear_z0 = d0_norm * max_depth;
    let p0 = reconstruct_view_pos(in.uv, linear_z0, tan_xy);
    let n0 = oct_decode_view_n(nd0.rg);
    let v_dir = normalize(-p0);
    let r_dir = normalize(reflect(-v_dir, n0));

    let gloss = clamp(1.0 - roughness / max_rough, 0.0, 1.0);
    let gloss2 = gloss * gloss;
    let f0 = mix(0.08, 0.95, metallic);
    let n_dot_v = max(dot(n0, v_dir), 0.0);
    let fresnel = f0 + (1.0 - f0) * pow(clamp(1.0 - n_dot_v, 0.0, 1.0), 5.0);
    let refl_weight = clamp(gloss2 * fresnel * intensity, 0.0, 1.0);
    if (refl_weight <= 0.005) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    // Deterministic interleaved gradient noise jitter avoids discrete depth stair-stepping.
    let ign = fract(52.9829189 * fract(dot(in.pos.xy, vec2<f32>(0.06711056, 0.00583715))));
    let step_len = max_dist / 28.0;
    let start_p = p0 + n0 * 0.05 + r_dir * (0.04 + ign * step_len * 0.35);

    var found = false;
    var hit_uv = in.uv;
    var hit_t = max_dist;
    var prev_t = 0.0;

    for (var i: u32 = 0u; i < 28u; i = i + 1u) {
        if (found) {
            continue;
        }
        let t = f32(i + 1u) * step_len;
        let sample_p = start_p + r_dir * t;
        if (sample_p.z >= -0.15) {
            prev_t = t;
            continue;
        }
        let s_uv = project_view_to_uv(sample_p, tan_xy);
        if (s_uv.x < 0.003 || s_uv.x > 0.997 || s_uv.y < 0.003 || s_uv.y > 0.997) {
            prev_t = t;
            continue;
        }
        let s_nd = textureSampleLevel(gbuf_nd_tex, nearest_sampler, s_uv, 0.0);
        let s_d_norm = decode_depth_16(s_nd.ba);
        if (s_d_norm < 0.990) {
            let scene_z = s_d_norm * max_depth;
            let ray_z = -sample_p.z;
            let diff = ray_z - scene_z;
            if (diff > 0.0 && diff < thickness) {
                // 4-step binary refinement between prev_t and t
                var lo = prev_t;
                var hi = t;
                var best_uv = s_uv;
                var best_t = t;
                for (var b: u32 = 0u; b < 4u; b = b + 1u) {
                    let mid = 0.5 * (lo + hi);
                    let mp = start_p + r_dir * mid;
                    let m_uv = project_view_to_uv(mp, tan_xy);
                    let m_nd = textureSampleLevel(gbuf_nd_tex, nearest_sampler, clamp(m_uv, vec2<f32>(0.002), vec2<f32>(0.998)), 0.0);
                    let m_z = decode_depth_16(m_nd.ba) * max_depth;
                    let m_ray_z = -mp.z;
                    if (m_ray_z - m_z > 0.0) {
                        hi = mid;
                        best_uv = m_uv;
                        best_t = mid;
                    } else {
                        lo = mid;
                    }
                }
                hit_uv = clamp(best_uv, vec2<f32>(0.002), vec2<f32>(0.998));
                hit_t = best_t;
                found = true;
            }
        }
        prev_t = t;
    }

    if (!found) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let edge_x = min(hit_uv.x, 1.0 - hit_uv.x);
    let edge_y = min(hit_uv.y, 1.0 - hit_uv.y);
    let edge_fade = smoothstep(0.0, 0.07, min(edge_x, edge_y));
    let dist_fade = 1.0 - smoothstep(max_dist * 0.65, max_dist, hit_t);
    let conf = clamp(refl_weight * edge_fade * dist_fade, 0.0, 1.0);
    let refl_hdr = textureSampleLevel(hdr_tex, linear_sampler, hit_uv, 0.0).rgb;
    return vec4<f32>(refl_hdr, conf);
}
"#;
