//! Removable Screen-Space Ambient Occlusion (`Ssao3dFeature`) for `engine_gpu_3d`.
//!
//! Uses a half-resolution 1× View-Space Normal (octahedral `.rg`) + 16-bit Packed Linear Depth
//! (`.ba`) prepass in `Rgba8Unorm`, followed by a 12-tap Vogel-spiral horizon SSAO pass and a
//! separable 5-tap depth-aware bilateral blur.
//!
//! Works identically across **MSAA 4× and MSAA 1×**, and across **Vulkan, WebGPU, GL, and WebGL2**
//! (`ShaderTier::WebGl2Compat` / GLSL ES 3.00) without requiring multisampled depth resolves or
//! float-filterable render targets.

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    DeclaredPass, DeclaredTarget, FeatureManifest, GpuTier, PassKind, RenderFeature, TextureFormat,
};

/// Removable Screen-Space Ambient Occlusion render feature (`Ssao3dFeature`).
///
/// Disabling or removing this feature binds a 1×1 white fallback texture (`AO = 1.0`) to the
/// Forward+ pass with zero shader permutations and zero cost.
#[derive(Debug, Default, Clone, Copy)]
pub struct Ssao3dFeature;

impl RenderFeature for Ssao3dFeature {
    fn manifest(&self) -> FeatureManifest {
        FeatureManifest {
            name: "ssao_3d".to_owned(),
            version: 1,
            required_tier: GpuTier::Tier0WebGl2Compat,
            optional: true,
            fallback_description: "disables half-res SSAO and binds neutral AO = 1.0 fallback"
                .to_owned(),
            declared_targets: vec![
                DeclaredTarget {
                    name: "ssao_prepass_3d".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                },
                DeclaredTarget {
                    name: "ssao_ping_3d".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                },
                DeclaredTarget {
                    name: "ssao_pong_3d".to_owned(),
                    format: TextureFormat::Rgba8Unorm,
                    external: false,
                },
            ],
            declared_passes: vec![
                DeclaredPass {
                    name: "ssao_prepass_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    outputs: vec!["ssao_prepass_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "ssao_occlusion_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec!["ssao_prepass_3d".to_owned()],
                    outputs: vec!["ssao_ping_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "ssao_blur_h_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec!["ssao_ping_3d".to_owned()],
                    outputs: vec!["ssao_pong_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
                DeclaredPass {
                    name: "ssao_blur_v_3d".to_owned(),
                    kind: PassKind::Render,
                    required_tier: GpuTier::Tier0WebGl2Compat,
                    inputs: vec!["ssao_pong_3d".to_owned()],
                    outputs: vec!["ssao_ping_3d".to_owned()],
                    optional: true,
                    ..DeclaredPass::default()
                },
            ],
            ..FeatureManifest::default()
        }
    }
}

/// Uniform block for the half-resolution SSAO occlusion pass (`32` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct SsaoUniform3d {
    /// `[tan_x, tan_y, max_depth, radius]`.
    pub params0: [f32; 4],
    /// `[bias, intensity, inv_width, inv_height]`.
    pub params1: [f32; 4],
}

/// Uniform block for the separable depth-aware SSAO bilateral blur (`16` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Pod, Zeroable)]
pub struct SsaoBlurUniform3d {
    /// `[step_u, step_v, depth_threshold, _pad]`.
    pub dir_thresh: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<SsaoUniform3d>() == 32);
    assert!(std::mem::size_of::<SsaoBlurUniform3d>() == 16);
};

/// Half-resolution View-Space Normal + 16-bit Packed Linear Depth prepass (`ShaderTier::WebGl2Compat`).
///
/// Reuses `FrameUniform3d`, `ObjectTable3d`, and `SkinPalette3d` so GPU skeletal skinning deforms
/// SSAO geometry crevices identically to Forward+ and Shadows.
pub const SSAO_PREPASS_WGSL: &str = r#"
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

struct SsaoPrepassOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) view_normal: vec3<f32>,
    @location(1) view_depth: f32,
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
fn vs_ssao_prepass(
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
) -> SsaoPrepassOut {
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

    var out: SsaoPrepassOut;
    out.clip_pos = frame.view_proj * rel_world;
    out.view_normal = view_n;
    // Keep signed linear view depth unclamped in VS on Perspective/Orthographic; on Oblique2p5d
    // (`frame.debug_params.y > 1.5`), store hardware clip Z scaled by `far` so `d_norm == clip_pos.z`.
    out.view_depth = select(
        -view_pos.z,
        out.clip_pos.z * max(frame.sky_zenith_far.w, 1.0),
        frame.debug_params.y > 1.5,
    );
    return out;
}

@fragment
fn fs_ssao_prepass(
    in: SsaoPrepassOut,
    @builtin(front_facing) front_facing: bool,
) -> @location(0) vec4<f32> {
    let face_n = select(-in.view_normal, in.view_normal, front_facing);
    let enc_n = oct_encode_view_n(face_n);
    let max_d = max(frame.sky_zenith_far.w, 1.0);
    let d_norm = clamp(max(in.view_depth, 0.0) / max_d, 0.0, 0.996);
    let scaled = d_norm * 255.0;
    let d_hi = floor(scaled) / 255.0;
    let d_lo = fract(scaled);
    return vec4<f32>(enc_n.x, enc_n.y, d_hi, d_lo);
}
"#;

/// 12-tap Vogel-spiral horizon SSAO pass (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const SSAO_OCCLUSION_WGSL: &str = r#"
struct SsaoUniform3d {
    params0: vec4<f32>,
    params1: vec4<f32>,
};

@group(0) @binding(0) var prepass_tex: texture_2d<f32>;
@group(0) @binding(1) var nearest_sampler: sampler;
@group(0) @binding(2) var<uniform> ssao: SsaoUniform3d;

struct QuadOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ssao_quad(@builtin(vertex_index) vid: u32) -> QuadOut {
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

@fragment
fn fs_ssao_occlusion(in: QuadOut) -> @location(0) vec4<f32> {
    let center = textureSampleLevel(prepass_tex, nearest_sampler, in.uv, 0.0);
    let d_norm = decode_depth_16(center.ba);
    if (d_norm >= 0.994) {
        return vec4<f32>(1.0, center.b, center.a, 1.0);
    }

    let tan_xy = ssao.params0.xy;
    let max_depth = max(ssao.params0.z, 1.0);
    let radius = max(ssao.params0.w, 0.05);
    let bias = ssao.params1.x;
    let intensity = ssao.params1.y;

    let c_z = d_norm * max_depth;
    let c_pos = reconstruct_view_pos(in.uv, c_z, tan_xy);
    let c_n = oct_decode_view_n(center.rg);

    // Deterministic per-pixel Interleaved Gradient Noise rotation (zero temporal shimmer).
    let px = floor(in.pos.xy);
    let ign = fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715))));
    let base_angle = ign * 6.2831853;

    let uv_rad = clamp(
        vec2<f32>(
            radius / max(c_z * tan_xy.x * 2.0, 0.05),
            radius / max(c_z * tan_xy.y * 2.0, 0.05),
        ),
        vec2<f32>(0.012),
        vec2<f32>(0.14),
    );

    var occ: f32 = 0.0;
    for (var k: u32 = 0u; k < 12u; k = k + 1u) {
        let kf = f32(k);
        let r_frac = sqrt((kf + 0.5) / 12.0);
        let ang = kf * 2.3999632 + base_angle;
        let offset = vec2<f32>(cos(ang), sin(ang)) * (r_frac * uv_rad);
        let s_uv = clamp(in.uv + offset, vec2<f32>(0.002), vec2<f32>(0.998));

        let s_raw = textureSampleLevel(prepass_tex, nearest_sampler, s_uv, 0.0);
        let s_d_norm = decode_depth_16(s_raw.ba);
        if (s_d_norm < 0.994) {
            let s_pos = reconstruct_view_pos(s_uv, s_d_norm * max_depth, tan_xy);
            let diff = s_pos - c_pos;
            let dist = length(diff);
            if (dist > 1e-4 && dist < radius) {
                let dir = diff / dist;
                let ndotd = max(dot(c_n, dir) - bias, 0.0);
                let dist_ratio = dist / radius;
                let falloff = clamp(1.0 - dist_ratio * dist_ratio, 0.0, 1.0);
                occ = occ + ndotd * falloff;
            }
        }
    }

    // Analytic 2*pi hemisphere solid-angle normalization: a 90-degree concave corner has
    // E[cos(theta) * (1 - r^2)] ~= 0.08 -> 0.08 * 6.28 = 0.50 occlusion (50% sky visibility).
    let raw_ao = clamp(1.0 - (occ / 12.0) * 6.2831853 * intensity, 0.12, 1.0);
    let ao = raw_ao * raw_ao;
    return vec4<f32>(clamp(ao, 0.12, 1.0), center.b, center.a, 1.0);
}
"#;

/// Separable 5-tap depth-aware bilateral SSAO blur (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const SSAO_BLUR_WGSL: &str = r#"
struct SsaoBlurUniform3d {
    dir_thresh: vec4<f32>,
};

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var nearest_sampler: sampler;
@group(0) @binding(2) var<uniform> blur: SsaoBlurUniform3d;

struct BlurOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_ssao_blur(@builtin(vertex_index) vid: u32) -> BlurOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    let p = positions[vid];
    var out: BlurOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_ssao_blur(in: BlurOut) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(src_tex, nearest_sampler, in.uv, 0.0);
    let c_depth = c.g + c.b / 255.0;
    if (c_depth >= 0.994) {
        return vec4<f32>(1.0, c.g, c.b, 1.0);
    }

    let step_uv = blur.dir_thresh.xy;
    let inv_thresh = 1.0 / max(blur.dir_thresh.z, 1e-4);

    let w_spatial = array<f32, 5>(0.12, 0.22, 0.32, 0.22, 0.12);
    let offsets = array<f32, 5>(-2.0, -1.0, 0.0, 1.0, 2.0);

    var ao_sum: f32 = 0.0;
    var w_sum: f32 = 0.0;
    for (var i: u32 = 0u; i < 5u; i = i + 1u) {
        let s_uv = clamp(in.uv + step_uv * offsets[i], vec2<f32>(0.002), vec2<f32>(0.998));
        let s = textureSampleLevel(src_tex, nearest_sampler, s_uv, 0.0);
        let s_depth = s.g + s.b / 255.0;
        let depth_w = exp(-abs(s_depth - c_depth) * inv_thresh);
        let w = w_spatial[i] * depth_w;
        ao_sum = ao_sum + s.r * w;
        w_sum = w_sum + w;
    }

    let final_ao = clamp(ao_sum / max(w_sum, 1e-4), 0.14, 1.0);
    return vec4<f32>(final_ao, c.g, c.b, 1.0);
}
"#;
