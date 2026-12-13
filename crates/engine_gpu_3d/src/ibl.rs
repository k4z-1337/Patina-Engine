//! Physically-based Image-Based Lighting (IBL) for `engine_gpu_3d`:
//! - **Diffuse IBL (`ShIrradianceL2`):** Order-2 Spherical Harmonics pre-convolved irradiance
//!   (Ramamoorthi & Hanrahan 2001) stored in 9 `vec4<f32>` (`144` bytes `Pod + Zeroable`).
//! - **Specular IBL (`PrefilteredEnvMap3d` + `BrdfLut3d`):** Epic/Karis Split-Sum GGX IBL using a
//!   5-mip `64×64` octahedral prefiltered environment texture (`write_texture_2d_mip`, mips `0..=4`
//!   spanning `roughness = 0.0..=1.0`) with smooth Reinhard HDR-in-RGBA8 encoding plus a `64×64`
//!   split-sum GGX BRDF integration LUT (`Rgba8Unorm`). Both are standard 2D textures that work
//!   identically across Vulkan, Metal, DX12, WebGPU, and WebGL2 (`Tier0`) without requiring
//!   float-filterable cubemaps.

use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};

use crate::camera3d::Camera3d;

/// Base width & height of the octahedral prefiltered specular environment map (`64×64`).
pub const PREFILTER_ENV_BASE_DIM: u32 = 64;
/// Number of roughness mip levels in [`PrefilteredEnvMap3d`] (`64, 32, 16, 8, 4`).
pub const PREFILTER_ENV_MIP_LEVELS: u32 = 5;
/// Width & height of the GGX split-sum BRDF integration LUT (`64×64`).
pub const BRDF_LUT_DIM: u32 = 64;
/// Row stride in RGBA8 texels (`64 * 4 = 256` bytes, matching WebGPU's `COPY_BYTES_PER_ROW_ALIGNMENT`).
pub const PREFILTER_ENV_ROW_STRIDE_TEXELS: u32 = 64;

/// GPU `@compute` uniform for GGX octahedral specular IBL prefiltering (`32` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PrefilterIblUniform3d {
    /// Destination mip width & height in texels (`32, 16, 8, 4`).
    pub dst_dim: u32,
    /// Staging buffer row stride in RGBA8 texels (`64` -> `256` bytes/row).
    pub row_stride_texels: u32,
    /// Number of Hammersley GGX importance samples (`32, 48, 64, 64`).
    pub sample_count: u32,
    /// Destination mip level index (`1..5`).
    pub mip_level: u32,
    /// Target GGX roughness in `[0.0, 1.0]`.
    pub roughness: f32,
    /// Alignment padding.
    pub _pad0: f32,
    /// Alignment padding.
    pub _pad1: f32,
    /// Alignment padding.
    pub _pad2: f32,
}

const _: () = {
    assert!(std::mem::size_of::<PrefilterIblUniform3d>() == 32);
};

/// Result report returned by [`crate::Renderer3d::prefilter_environment_from_base_mip0`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefilterIblReport3d {
    /// `true` on `Tier1WebGpuCore+` when GPU `@compute` generated roughness mips `1..5`;
    /// `false` on `Tier0WebGl2Compat` when the bit-matched CPU fallback ran instead.
    pub used_gpu_compute: bool,
    /// Total mip levels populated (`PREFILTER_ENV_MIP_LEVELS = 5`).
    pub mips_generated: u32,
}

/// Configuration for capturing a live 3D environment reflection/GI probe inside a [`crate::Scene3d`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeCapture3dConfig {
    /// Double-precision world-space probe center (camera-relative `+100 km` safe).
    pub origin_world: [f64; 3],
    /// Near clip distance for the 6 probe face cameras (set larger than any host sphere radius to avoid self-reflection).
    pub near: f32,
    /// Far clip distance for the 6 probe face cameras.
    pub far: f32,
    /// Indices into `Scene3d::items` to hide during capture (e.g. the glossy hero mesh receiving this probe).
    pub skip_item_indices: Vec<usize>,
}

impl Default for ProbeCapture3dConfig {
    fn default() -> Self {
        Self {
            origin_world: [0.0, 1.0, 0.0],
            near: 0.35,
            far: 60.0,
            skip_item_indices: Vec::new(),
        }
    }
}

/// Result report returned by [`crate::Renderer3d::capture_environment_probe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProbeCaptureReport3d {
    /// Number of cube faces rendered (`6`).
    pub faces_rendered: u32,
    /// `true` on `Tier1+` (GPU `@compute` prefilter); `false` on `Tier0` (GLSL ES 3.00 fragment GPU prefilter).
    pub used_gpu_compute_prefilter: bool,
    /// Total specular IBL mip levels populated (`5`).
    pub mips_generated: u32,
}

/// Uniform for stitching one live HDR cube-face view into the `64×64` octahedral environment map (`64` bytes).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ProbeStitchUniform3d {
    /// `xyz` = face camera world right axis, `w` = face index (`0..=5`: `+X,-X,+Y,-Y,+Z,-Z`).
    pub right_face: [f32; 4],
    /// `xyz` = face camera world up axis, `w` = unused.
    pub up_pad: [f32; 4],
    /// `xyz` = face camera world forward axis, `w` = unused.
    pub forward_pad: [f32; 4],
    /// `(uv_scale_x, uv_scale_y, hdr_decode_scale, 0.0)`.
    pub uv_scale_decode: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<ProbeStitchUniform3d>() == 64);
};

/// Builds the 6 orthonormal 90° cube-face [`Camera3d`] views (`+X, -X, +Y, -Y, +Z, -Z`) centered at
/// `origin_world` in `f64`, plus `(uv_scale_x, uv_scale_y)` mapping `[-1, 1]` face NDC cleanly
/// inside the central square of any viewport aspect ratio (landscape or portrait).
#[must_use]
pub fn cube_face_cameras_3d(
    origin_world: [f64; 3],
    viewport_aspect: f32,
    near: f32,
    far: f32,
) -> ([Camera3d; 6], [f32; 2]) {
    let raw_aspect = if viewport_aspect.is_finite() && viewport_aspect > 0.0 {
        viewport_aspect
    } else {
        1.0
    };
    let aspect = raw_aspect.clamp(0.25, 4.0);
    let (fov_y_radians, uv_scale) = if aspect >= 1.0 {
        (std::f32::consts::FRAC_PI_2, [0.5 / aspect, 0.5])
    } else {
        let fov = (2.0 * (1.0 / aspect).atan()).min(2.75);
        (fov, [0.5, 0.5 * aspect])
    };
    let dirs_ups: [([f64; 3], [f32; 3]); 6] = [
        ([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),   // 0: +X
        ([-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]),  // 1: -X
        ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),   // 2: +Y
        ([0.0, -1.0, 0.0], [0.0, 0.0, -1.0]), // 3: -Y
        ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0]),   // 4: +Z
        ([0.0, 0.0, -1.0], [0.0, 1.0, 0.0]),  // 5: -Z
    ];
    let clean_orig = [
        if origin_world[0].is_finite() {
            origin_world[0].clamp(-1.0e300, 1.0e300)
        } else {
            0.0
        },
        if origin_world[1].is_finite() {
            origin_world[1].clamp(-1.0e300, 1.0e300)
        } else {
            0.0
        },
        if origin_world[2].is_finite() {
            origin_world[2].clamp(-1.0e300, 1.0e300)
        } else {
            0.0
        },
    ];
    let step = (clean_orig[0]
        .abs()
        .max(clean_orig[1].abs())
        .max(clean_orig[2].abs())
        * 1.0e-12)
        .max(1.0);
    let safe_near = if near.is_finite() {
        near.clamp(0.05, 1.0e4)
    } else {
        0.1
    };
    let safe_far = if far.is_finite() {
        far.clamp(safe_near + 1.0, 1.0e6)
    } else {
        safe_near + 100.0
    };
    let cameras = dirs_ups.map(|(dir, up)| Camera3d {
        position_world: clean_orig,
        target_world: [
            clean_orig[0] + dir[0] * step,
            clean_orig[1] + dir[1] * step,
            clean_orig[2] + dir[2] * step,
        ],
        up,
        fov_y_radians,
        near: safe_near,
        far: safe_far,
    });
    (cameras, uv_scale)
}

/// WebGL2 / WebGPU / Vulkan portable shader stitching one rendered HDR cube face into the
/// `64×64` Reinhard-encoded octahedral environment map (`ShaderTier::WebGl2Compat`).
pub const PROBE_FACE_TO_OCT_WGSL: &str = r#"
struct ProbeStitchUniform3d {
    right_face: vec4<f32>,
    up_pad: vec4<f32>,
    forward_pad: vec4<f32>,
    uv_scale_decode: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: ProbeStitchUniform3d;
@group(0) @binding(1) var hdr_face_tex: texture_2d<f32>;
@group(0) @binding(2) var hdr_face_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_stitch(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fn oct_decode_dir(uv: vec2<f32>) -> vec3<f32> {
    let fx = uv.x * 2.0 - 1.0;
    let fz = uv.y * 2.0 - 1.0;
    let y = 1.0 - abs(fx) - abs(fz);
    var x = fx;
    var z = fz;
    if (y < 0.0) {
        let sx = select(-1.0, 1.0, fx >= 0.0);
        let sz = select(-1.0, 1.0, fz >= 0.0);
        x = (1.0 - abs(fz)) * sx;
        z = (1.0 - abs(fx)) * sz;
    }
    return normalize(vec3<f32>(x, y, z));
}

fn dominant_face_index(d: vec3<f32>) -> u32 {
    let ax = abs(d.x);
    let ay = abs(d.y);
    let az = abs(d.z);
    if (ax >= ay && ax >= az) {
        return select(1u, 0u, d.x >= 0.0);
    }
    if (ay >= az) {
        return select(3u, 2u, d.y >= 0.0);
    }
    return select(5u, 4u, d.z >= 0.0);
}

@fragment
fn fs_stitch(in: VsOut) -> @location(0) vec4<f32> {
    let d = oct_decode_dir(in.uv);
    let face_id = u32(params.right_face.w + 0.5);
    let dom = dominant_face_index(d);
    let fwd_d = max(dot(d, params.forward_pad.xyz), 1e-4);
    let u_ndc = dot(d, params.right_face.xyz) / fwd_d;
    let v_ndc = dot(d, params.up_pad.xyz) / fwd_d;
    let vp_uv = clamp(
        vec2<f32>(
            0.5 + u_ndc * params.uv_scale_decode.x,
            0.5 - v_ndc * params.uv_scale_decode.y,
        ),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    // Sample unconditionally in uniform control flow before discarding non-matching faces.
    let hdr = max(
        textureSample(hdr_face_tex, hdr_face_samp, vp_uv).rgb * params.uv_scale_decode.z,
        vec3<f32>(0.0),
    );
    if (dom != face_id) {
        discard;
    }
    let enc = clamp(hdr / (vec3<f32>(1.0) + hdr), vec3<f32>(0.0), vec3<f32>(0.98));
    return vec4<f32>(enc, 1.0);
}
"#;

/// `Tier0WebGl2Compat` GLSL ES 3.00 fragment fallback mirror of [`PREFILTER_ENV_COMPUTE_WGSL`]
/// enabling 100% GPU-side GGX roughness mip prefiltering on WebGL2/GL with zero CPU readback.
pub const PREFILTER_ENV_FRAG_WGSL: &str = r#"
struct PrefilterIblUniform3d {
    dst_dim: u32,
    row_stride_texels: u32,
    sample_count: u32,
    mip_level: u32,
    roughness: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: PrefilterIblUniform3d;
@group(0) @binding(1) var src_env_tex: texture_2d<f32>;
@group(0) @binding(2) var src_env_samp: sampler;

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_prefilter(@builtin(vertex_index) vid: u32) -> VsOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(3.0, -1.0),
        vec2<f32>(-1.0, 3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.clip_pos = vec4<f32>(pos[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fn oct_decode_dir(uv: vec2<f32>) -> vec3<f32> {
    let fx = uv.x * 2.0 - 1.0;
    let fz = uv.y * 2.0 - 1.0;
    let y = 1.0 - abs(fx) - abs(fz);
    var x = fx;
    var z = fz;
    if (y < 0.0) {
        let sx = select(-1.0, 1.0, fx >= 0.0);
        let sz = select(-1.0, 1.0, fz >= 0.0);
        x = (1.0 - abs(fz)) * sx;
        z = (1.0 - abs(fx)) * sz;
    }
    return normalize(vec3<f32>(x, y, z));
}

fn oct_encode_dir(dir: vec3<f32>) -> vec2<f32> {
    let n = normalize(dir);
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = vec2<f32>(n.x / denom, n.z / denom);
    if (n.y < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sz = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sz);
    }
    return p * 0.5 + vec2<f32>(0.5, 0.5);
}

fn decode_hdr_reinhard(enc: vec3<f32>) -> vec3<f32> {
    let c = clamp(enc, vec3<f32>(0.0), vec3<f32>(0.98));
    return c / max(vec3<f32>(1.0) - c, vec3<f32>(0.02));
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley_2d(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(max(n, 1u)), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 6.28318530718 * xi.x;
    let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h_local.x + bitangent * h_local.y + n * h_local.z);
}

@fragment
fn fs_prefilter(in: VsOut) -> @location(0) vec4<f32> {
    let r_dir = oct_decode_dir(in.uv);
    var rad = vec3<f32>(0.0);
    if (params.mip_level == 0u || params.sample_count <= 1u) {
        let enc = textureSampleLevel(src_env_tex, src_env_samp, in.uv, 0.0).rgb;
        rad = decode_hdr_reinhard(enc);
    } else {
        var acc = vec3<f32>(0.0);
        var total_w = 0.0;
        let sc = min(params.sample_count, 64u);
        for (var s = 0u; s < 64u; s = s + 1u) {
            if (s >= sc) {
                break;
            }
            let xi = hammersley_2d(s, sc);
            let h = importance_sample_ggx(xi, r_dir, params.roughness);
            let l = normalize(2.0 * dot(r_dir, h) * h - r_dir);
            let n_dot_l = max(dot(r_dir, l), 0.0);
            if (n_dot_l > 0.0) {
                let sample_uv = oct_encode_dir(l);
                let enc = textureSampleLevel(src_env_tex, src_env_samp, sample_uv, 0.0).rgb;
                acc = acc + decode_hdr_reinhard(enc) * n_dot_l;
                total_w = total_w + n_dot_l;
            }
        }
        if (total_w > 1e-5) {
            rad = acc / total_w;
        } else {
            let enc = textureSampleLevel(src_env_tex, src_env_samp, in.uv, 0.0).rgb;
            rad = decode_hdr_reinhard(enc);
        }
    }
    let out_enc = clamp(rad / (vec3<f32>(1.0) + rad), vec3<f32>(0.0), vec3<f32>(0.98));
    return vec4<f32>(out_enc, 1.0);
}
"#;

/// `Tier1WebGpuCore+` `@compute` shader prefiltering a `64×64` octahedral environment map into
/// roughness mip levels `1..5` via Hammersley GGX importance sampling.
pub const PREFILTER_ENV_COMPUTE_WGSL: &str = r#"
struct PrefilterIblUniform3d {
    dst_dim: u32,
    row_stride_texels: u32,
    sample_count: u32,
    mip_level: u32,
    roughness: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0) var<uniform> params: PrefilterIblUniform3d;
@group(0) @binding(1) var src_env_tex: texture_2d<f32>;
@group(0) @binding(2) var src_env_samp: sampler;
@group(0) @binding(3) var<storage, read_write> dst_pixels: array<u32>;

fn oct_decode_dir(uv: vec2<f32>) -> vec3<f32> {
    let fx = uv.x * 2.0 - 1.0;
    let fz = uv.y * 2.0 - 1.0;
    let y = 1.0 - abs(fx) - abs(fz);
    var x = fx;
    var z = fz;
    if (y < 0.0) {
        let sx = select(-1.0, 1.0, fx >= 0.0);
        let sz = select(-1.0, 1.0, fz >= 0.0);
        x = (1.0 - abs(fz)) * sx;
        z = (1.0 - abs(fx)) * sz;
    }
    return normalize(vec3<f32>(x, y, z));
}

fn oct_encode_dir(dir: vec3<f32>) -> vec2<f32> {
    let n = normalize(dir);
    let denom = max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    var p = vec2<f32>(n.x / denom, n.z / denom);
    if (n.y < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sz = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sz);
    }
    return p * 0.5 + vec2<f32>(0.5, 0.5);
}

fn decode_hdr_reinhard(enc: vec3<f32>) -> vec3<f32> {
    let c = clamp(enc, vec3<f32>(0.0), vec3<f32>(0.98));
    return c / max(vec3<f32>(1.0) - c, vec3<f32>(0.02));
}

fn encode_hdr_reinhard_u8(linear_hdr: f32) -> u32 {
    let v = max(linear_hdr, 0.0);
    let enc = clamp(v / (1.0 + v), 0.0, 0.98);
    return u32(floor(clamp(enc, 0.0, 1.0) * 255.0 + 0.5));
}

fn radical_inverse_vdc(bits_in: u32) -> f32 {
    var bits = (bits_in << 16u) | (bits_in >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return f32(bits) * 2.3283064365386963e-10;
}

fn hammersley_2d(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(max(n, 1u)), radical_inverse_vdc(i));
}

fn importance_sample_ggx(xi: vec2<f32>, n: vec3<f32>, roughness: f32) -> vec3<f32> {
    let a = roughness * roughness;
    let phi = 6.28318530718 * xi.x;
    let cos_theta = sqrt(max((1.0 - xi.y) / max(1.0 + (a * a - 1.0) * xi.y, 1e-6), 0.0));
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let h_local = vec3<f32>(cos(phi) * sin_theta, sin(phi) * sin_theta, cos_theta);
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return normalize(tangent * h_local.x + bitangent * h_local.y + n * h_local.z);
}

@compute @workgroup_size(8, 8, 1)
fn cs_prefilter_env(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.dst_dim || gid.y >= params.dst_dim) {
        return;
    }
    let dim_f = max(f32(params.dst_dim), 1.0);
    let uv = vec2<f32>((f32(gid.x) + 0.5) / dim_f, (f32(gid.y) + 0.5) / dim_f);
    let r_dir = oct_decode_dir(uv);

    var rad = vec3<f32>(0.0);
    if (params.mip_level == 0u || params.sample_count <= 1u) {
        let enc = textureSampleLevel(src_env_tex, src_env_samp, uv, 0.0).rgb;
        rad = decode_hdr_reinhard(enc);
    } else {
        var acc = vec3<f32>(0.0);
        var total_w = 0.0;
        for (var s = 0u; s < params.sample_count; s = s + 1u) {
            let xi = hammersley_2d(s, params.sample_count);
            let h = importance_sample_ggx(xi, r_dir, params.roughness);
            let l = normalize(2.0 * dot(r_dir, h) * h - r_dir);
            let n_dot_l = max(dot(r_dir, l), 0.0);
            if (n_dot_l > 0.0) {
                let sample_uv = oct_encode_dir(l);
                let enc = textureSampleLevel(src_env_tex, src_env_samp, sample_uv, 0.0).rgb;
                acc = acc + decode_hdr_reinhard(enc) * n_dot_l;
                total_w = total_w + n_dot_l;
            }
        }
        if (total_w > 1e-5) {
            rad = acc / total_w;
        } else {
            let enc = textureSampleLevel(src_env_tex, src_env_samp, uv, 0.0).rgb;
            rad = decode_hdr_reinhard(enc);
        }
    }

    let r = encode_hdr_reinhard_u8(rad.x);
    let g = encode_hdr_reinhard_u8(rad.y);
    let b = encode_hdr_reinhard_u8(rad.z);
    let packed = (r & 255u) | ((g & 255u) << 8u) | ((b & 255u) << 16u) | (255u << 24u);
    dst_pixels[gid.y * params.row_stride_texels + gid.x] = packed;
}
"#;

/// 9 pre-convolved Order-2 Spherical Harmonics RGB irradiance coefficients (`144` bytes).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ShIrradianceL2 {
    /// `coeffs[i].xyz` = pre-scaled linear RGB irradiance term for SH basis `i` (`0..9`), `w = 0`.
    pub coeffs: [[f32; 4]; 9],
}

impl Default for ShIrradianceL2 {
    fn default() -> Self {
        Self::from_sky(
            [0.08, 0.22, 0.60],
            [0.46, 0.68, 0.95],
            [0.12, 0.13, 0.17],
            [0.55, 0.92, 0.36],
            [1.0, 0.96, 0.88],
            0.35,
        )
    }
}

const _: () = {
    assert!(std::mem::size_of::<ShIrradianceL2>() == 144);
};

// Real orthonormal L0..L2 SH basis constants:
const Y0: f32 = 0.282_094_8;
const Y1: f32 = 0.488_602_52;
const Y2_XY: f32 = 1.092_548_5;
const Y2_Z2: f32 = 0.315_391_57;
const Y2_X2Y2: f32 = 0.546_274_24;

// Cosine irradiance lobe convolution weights divided by PI (for Lambertian diffuse `E(n)/pi`):
// A0/pi = 1.0, A1/pi = 2/3, A2/pi = 1/4.
const A0_OVER_PI: f32 = 1.0;
const A1_OVER_PI: f32 = 2.0 / 3.0;
const A2_OVER_PI: f32 = 0.25;

#[inline]
fn sh_basis_unscaled(n: Vec3) -> [f32; 9] {
    [
        Y0,
        Y1 * n.y,
        Y1 * n.z,
        Y1 * n.x,
        Y2_XY * n.x * n.y,
        Y2_XY * n.y * n.z,
        Y2_Z2 * (3.0 * n.z * n.z - 1.0),
        Y2_XY * n.x * n.z,
        Y2_X2Y2 * (n.x * n.x - n.y * n.y),
    ]
}

impl ShIrradianceL2 {
    /// Projects an arbitrary directional radiance function `radiance(dir)` over the unit sphere
    /// using deterministic 256-point Fibonacci-sphere quadrature into pre-convolved L2 SH.
    #[must_use]
    pub fn project<F>(radiance: F) -> Self
    where
        F: Fn(Vec3) -> Vec3,
    {
        const SAMPLES: u32 = 256;
        let golden_angle = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let d_omega =
            (4.0 * std::f32::consts::PI) / f32::from(u16::try_from(SAMPLES).unwrap_or(256));

        let mut raw = [Vec3::ZERO; 9];
        for i in 0..SAMPLES {
            let fi = f64::from(i) + 0.5;
            let y = 1.0 - 2.0 * (fi / f64::from(SAMPLES));
            let r = (1.0 - y * y).max(0.0).sqrt();
            let theta = golden_angle * fi;
            let dir = Vec3::new(
                crate::camera3d::f64_to_f32_camera_rel(r * theta.cos()),
                crate::camera3d::f64_to_f32_camera_rel(y),
                crate::camera3d::f64_to_f32_camera_rel(r * theta.sin()),
            )
            .normalize_or(Vec3::Y);

            let raw_rad = radiance(dir);
            let rad = Vec3::new(
                if raw_rad.x.is_finite() {
                    raw_rad.x
                } else {
                    0.0
                },
                if raw_rad.y.is_finite() {
                    raw_rad.y
                } else {
                    0.0
                },
                if raw_rad.z.is_finite() {
                    raw_rad.z
                } else {
                    0.0
                },
            );
            let b = sh_basis_unscaled(dir);
            for k in 0..9 {
                raw[k] += rad * (b[k] * d_omega);
            }
        }

        // Pre-bake `(A_l / pi) * Y_const` so shader evaluation uses raw polynomial terms directly:
        // [1, y, z, x, x*y, y*z, 3*z*z - 1, x*z, x*x - y*y]
        let scales = [
            A0_OVER_PI * Y0,
            A1_OVER_PI * Y1,
            A1_OVER_PI * Y1,
            A1_OVER_PI * Y1,
            A2_OVER_PI * Y2_XY,
            A2_OVER_PI * Y2_XY,
            A2_OVER_PI * Y2_Z2,
            A2_OVER_PI * Y2_XY,
            A2_OVER_PI * Y2_X2Y2,
        ];
        let mut coeffs = [[0.0f32; 4]; 9];
        for k in 0..9 {
            let c = raw[k] * scales[k];
            coeffs[k] = [c.x, c.y, c.z, 0.0];
        }
        Self { coeffs }
    }

    /// Generates an analytical sky + horizon + ground bounce + solar atmospheric scatter L2 SH probe.
    #[must_use]
    pub fn from_sky(
        zenith: [f32; 3],
        horizon: [f32; 3],
        ground: [f32; 3],
        sun_dir: [f32; 3],
        sun_color: [f32; 3],
        sun_scatter_strength: f32,
    ) -> Self {
        let clean3 = |c: [f32; 3]| {
            Vec3::new(
                if c[0].is_finite() {
                    c[0].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[1].is_finite() {
                    c[1].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[2].is_finite() {
                    c[2].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
            )
        };
        let z_col = clean3(zenith);
        let h_col = clean3(horizon);
        let g_col = clean3(ground);
        let s_dir = normalize_vec3_f64_or_ibl(Vec3::from_array(sun_dir), Vec3::Y);
        let s_col = clean3(sun_color);
        let s_str = if sun_scatter_strength.is_finite() {
            sun_scatter_strength.clamp(0.0, 1.0e4)
        } else {
            0.0
        };

        Self::project(|dir| {
            let up_t = dir.y.clamp(0.0, 1.0);
            let sky = h_col.lerp(z_col, up_t.powf(0.58));
            let below_t = (-dir.y * 4.0).clamp(0.0, 1.0);
            let base = sky.lerp(g_col, below_t);
            let sun_glow = dir.dot(s_dir).max(0.0).powf(4.0) * s_str;
            base * 0.42 + s_col * sun_glow
        })
    }

    /// Projects a captured `64×64` Reinhard-HDR octahedral RGBA8 environment map into pre-convolved
    /// Order-2 SH diffuse irradiance (giving matte PBR surfaces live directional GI color bounce).
    pub fn from_octahedral_mip0(oct_rgba8: &[u8]) -> Result<Self, &'static str> {
        let dim = usize::try_from(PREFILTER_ENV_BASE_DIM).unwrap_or(64);
        let expected = dim.saturating_mul(dim).saturating_mul(4);
        if oct_rgba8.len() != expected {
            return Err("oct_rgba8 must be exactly 64x64x4 RGBA8 bytes");
        }
        let dim_f = f32::from(u16::try_from(PREFILTER_ENV_BASE_DIM).unwrap_or(64));
        Ok(Self::project(|dir| {
            let uv = oct_encode_dir(dir);
            let fx = (uv[0].clamp(0.0, 1.0) * dim_f - 0.5).clamp(0.0, dim_f - 1.0);
            let fy = (uv[1].clamp(0.0, 1.0) * dim_f - 0.5).clamp(0.0, dim_f - 1.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let x0 = (fx.floor() as usize).min(dim - 1);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let y0 = (fy.floor() as usize).min(dim - 1);
            let x1 = (x0 + 1).min(dim - 1);
            let y1 = (y0 + 1).min(dim - 1);
            let tx = fx - fx.floor();
            let ty = fy - fy.floor();
            let fetch = |x: usize, y: usize| -> Vec3 {
                let i = (y * dim + x) * 4;
                Vec3::new(
                    f32::from(oct_rgba8[i]) / 255.0,
                    f32::from(oct_rgba8[i + 1]) / 255.0,
                    f32::from(oct_rgba8[i + 2]) / 255.0,
                )
            };
            let enc = fetch(x0, y0)
                .lerp(fetch(x1, y0), tx)
                .lerp(fetch(x0, y1).lerp(fetch(x1, y1), tx), ty);
            Vec3::new(
                decode_hdr_reinhard_f32(enc.x),
                decode_hdr_reinhard_f32(enc.y),
                decode_hdr_reinhard_f32(enc.z),
            )
        }))
    }

    /// Evaluates pre-convolved diffuse irradiance `E(n) / pi` in linear RGB (matches WGSL identically).
    #[must_use]
    pub fn evaluate(&self, normal: Vec3) -> Vec3 {
        let n = normalize_vec3_f64_or_ibl(normal, Vec3::Y);
        let nd = glam::DVec3::new(f64::from(n.x), f64::from(n.y), f64::from(n.z));
        let fin = |v: f32| -> f64 { if v.is_finite() { f64::from(v) } else { 0.0 } };
        let c = |i: usize| {
            glam::DVec3::new(
                fin(self.coeffs[i][0]),
                fin(self.coeffs[i][1]),
                fin(self.coeffs[i][2]),
            )
        };
        let res = c(0)
            + c(1) * nd.y
            + c(2) * nd.z
            + c(3) * nd.x
            + c(4) * (nd.x * nd.y)
            + c(5) * (nd.y * nd.z)
            + c(6) * (3.0 * nd.z * nd.z - 1.0)
            + c(7) * (nd.x * nd.z)
            + c(8) * (nd.x * nd.x - nd.y * nd.y);
        #[allow(clippy::cast_possible_truncation)]
        Vec3::new(
            res.x.clamp(0.0, f64::from(f32::MAX)) as f32,
            res.y.clamp(0.0, f64::from(f32::MAX)) as f32,
            res.z.clamp(0.0, f64::from(f32::MAX)) as f32,
        )
    }
}

#[inline]
fn normalize_vec3_f64_or_ibl(v: Vec3, fallback: Vec3) -> Vec3 {
    if !v.is_finite() {
        return fallback;
    }
    let (vx, vy, vz) = (f64::from(v.x), f64::from(v.y), f64::from(v.z));
    let max_abs = vx.abs().max(vy.abs()).max(vz.abs());
    if max_abs <= 0.0 {
        return fallback;
    }
    let dv = glam::DVec3::new(vx / max_abs, vy / max_abs, vz / max_abs);
    let len = dv.length();
    if !len.is_finite() || len <= 0.0 {
        return fallback;
    }
    let dn = dv / len;
    #[allow(clippy::cast_possible_truncation)]
    Vec3::new(dn.x as f32, dn.y as f32, dn.z as f32)
}

/// Encodes a unit 3D direction (`Y`-up) into `[0, 1]²` octahedral UV coordinates.
///
/// The upper hemisphere (`dir.y >= 0`) maps seamlessly into the central diamond so the sky zenith
/// has no pole pinch or seam; matches WGSL `oct_encode_env` identically.
#[must_use]
pub fn oct_encode_dir(dir: Vec3) -> [f32; 2] {
    let n = normalize_vec3_f64_or_ibl(dir, Vec3::Y);
    let denom = (n.x.abs() + n.y.abs() + n.z.abs()).max(1e-6);
    let mut p = Vec2::new(n.x / denom, n.z / denom);
    if n.y < 0.0 {
        let sx = if p.x >= 0.0 { 1.0 } else { -1.0 };
        let sz = if p.y >= 0.0 { 1.0 } else { -1.0 };
        p = Vec2::new((1.0 - p.y.abs()) * sx, (1.0 - p.x.abs()) * sz);
    }
    [p.x * 0.5 + 0.5, p.y * 0.5 + 0.5]
}

/// Decodes `[0, 1]²` octahedral UV coordinates back to a unit 3D direction (`Y`-up).
#[must_use]
pub fn oct_decode_dir(uv: [f32; 2]) -> Vec3 {
    if !uv[0].is_finite() || !uv[1].is_finite() {
        return Vec3::Y;
    }
    let u = uv[0].clamp(0.0, 1.0);
    let v = uv[1].clamp(0.0, 1.0);
    let fx = u * 2.0 - 1.0;
    let fz = v * 2.0 - 1.0;
    let y = 1.0 - fx.abs() - fz.abs();
    let (x, z) = if y < 0.0 {
        let sx = if fx >= 0.0 { 1.0 } else { -1.0 };
        let sz = if fz >= 0.0 { 1.0 } else { -1.0 };
        ((1.0 - fz.abs()) * sx, (1.0 - fx.abs()) * sz)
    } else {
        (fx, fz)
    };
    normalize_vec3_f64_or_ibl(Vec3::new(x, y, z), Vec3::Y)
}

#[inline]
fn quantize_unorm8(v: f32) -> u8 {
    let clamped = (v.clamp(0.0, 1.0) * 255.0 + 0.5).floor();
    // SAFETY OF CAST: `clamped` is in `[0.0, 255.0]` after clamp+floor.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        clamped as u8
    }
}

/// Smooth hardware-filterable Reinhard HDR-to-UNORM8 encoding (`c / (1 + c)`).
///
/// Monotonically maps `[0, 49]` linear HDR radiance into `[0.0, 0.98]` without RGBM seam
/// discontinuities under trilinear mip interpolation across WebGL2/WebGPU/Vulkan.
#[inline]
#[must_use]
pub fn encode_hdr_reinhard_u8(linear_hdr: f32) -> u8 {
    if linear_hdr.is_nan() || linear_hdr <= 0.0 {
        return 0;
    }
    let v = linear_hdr.min(49.0);
    let enc = (v / (1.0 + v)).clamp(0.0, 0.98);
    quantize_unorm8(enc)
}

/// Inverse of [`encode_hdr_reinhard_u8`] matching WGSL `decode_env_hdr`.
#[inline]
#[must_use]
pub fn decode_hdr_reinhard_f32(encoded_01: f32) -> f32 {
    if !encoded_01.is_finite() {
        return 0.0;
    }
    let c = encoded_01.clamp(0.0, 0.98);
    c / (1.0 - c).max(0.02)
}

#[inline]
fn radical_inverse_vdc(mut bits: u32) -> f32 {
    bits = bits.rotate_right(16);
    bits = ((bits & 0x5555_5555) << 1) | ((bits & 0xAAAA_AAAA) >> 1);
    bits = ((bits & 0x3333_3333) << 2) | ((bits & 0xCCCC_CCCC) >> 2);
    bits = ((bits & 0x0F0F_0F0F) << 4) | ((bits & 0xF0F0_F0F0) >> 4);
    bits = ((bits & 0x00FF_00FF) << 8) | ((bits & 0xFF00_FF00) >> 8);
    let denom = f64::from(1u32 << 16) * f64::from(1u32 << 16);
    crate::camera3d::f64_to_f32_camera_rel(f64::from(bits) / denom)
}

#[inline]
fn hammersley_2d(i: u32, n: u32) -> [f32; 2] {
    let u = crate::camera3d::f64_to_f32_camera_rel(f64::from(i) / f64::from(n.max(1)));
    [u, radical_inverse_vdc(i)]
}

#[inline]
fn importance_sample_ggx(xi: [f32; 2], n: Vec3, roughness: f32) -> Vec3 {
    let a = roughness * roughness;
    let phi = 2.0 * std::f32::consts::PI * xi[0];
    let cos_theta = ((1.0 - xi[1]) / (1.0 + (a * a - 1.0) * xi[1]).max(1e-6))
        .max(0.0)
        .sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();

    let h_local = Vec3::new(phi.cos() * sin_theta, phi.sin() * sin_theta, cos_theta);
    let up = if n.z.abs() < 0.999 { Vec3::Z } else { Vec3::X };
    let tangent = up.cross(n).normalize_or(Vec3::X);
    let bitangent = n.cross(tangent);
    (tangent * h_local.x + bitangent * h_local.y + n * h_local.z).normalize_or(n)
}

#[inline]
fn geometry_schlick_ggx_ibl(n_dot_v: f32, roughness: f32) -> f32 {
    let a = roughness;
    let k = (a * a) * 0.5;
    let denom = n_dot_v * (1.0 - k) + k;
    n_dot_v / denom.max(1e-5)
}

#[inline]
fn geometry_smith_ibl(n_dot_v: f32, n_dot_l: f32, roughness: f32) -> f32 {
    geometry_schlick_ggx_ibl(n_dot_v, roughness) * geometry_schlick_ggx_ibl(n_dot_l, roughness)
}

fn fnv1a_64_slices(slices: &[&[u8]]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for slice in slices {
        let len_u64 = u64::try_from(slice.len()).unwrap_or(u64::MAX);
        for b in len_u64.to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        for &b in *slice {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    hash
}

/// 5-mip octahedral GGX prefiltered specular environment map (`64×64` down to `4×4`, `Rgba8Unorm`).
///
/// Uploaded into `Renderer3d` via `GpuDevice::write_texture_2d_mip` so mip `0` encodes mirror-sharp
/// reflections (`roughness = 0.0`) and mips `1..=4` encode progressively wider GGX lobes up to
/// `roughness = 1.0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefilteredEnvMap3d {
    /// Base mip width (`PREFILTER_ENV_BASE_DIM`).
    pub width: u32,
    /// Base mip height (`PREFILTER_ENV_BASE_DIM`).
    pub height: u32,
    /// `PREFILTER_ENV_MIP_LEVELS` tightly packed `Rgba8Unorm` mip payloads (`[0]` = `64×64`, `[4]` = `4×4`).
    pub mips: Vec<Vec<u8>>,
}

impl Default for PrefilteredEnvMap3d {
    fn default() -> Self {
        Self::from_sky(
            [0.08, 0.22, 0.60],
            [0.46, 0.68, 0.95],
            [0.12, 0.13, 0.17],
            [0.55, 0.92, 0.36],
            [1.0, 0.96, 0.88],
            1.0,
        )
    }
}

impl PrefilteredEnvMap3d {
    /// Generates all 5 GGX roughness mip levels (`0.0, 0.25, 0.5, 0.75, 1.0`) from an arbitrary
    /// linear HDR radiance function `radiance(dir)`.
    #[must_use]
    pub fn from_radiance<F>(radiance: F) -> Self
    where
        F: Fn(Vec3) -> Vec3,
    {
        let mut mips = Vec::with_capacity(usize::try_from(PREFILTER_ENV_MIP_LEVELS).unwrap_or(5));
        for mip in 0..PREFILTER_ENV_MIP_LEVELS {
            let dim = (PREFILTER_ENV_BASE_DIM >> mip).max(1);
            let dim_f = f32::from(u16::try_from(dim).unwrap_or(1));
            let roughness = f32::from(u8::try_from(mip).unwrap_or(0))
                / f32::from(u8::try_from(PREFILTER_ENV_MIP_LEVELS - 1).unwrap_or(4));
            let sample_count: u32 = match mip {
                0 => 1,
                1 => 32,
                2 => 48,
                _ => 64,
            };

            let byte_len = usize::try_from(dim)
                .unwrap_or(1)
                .saturating_mul(usize::try_from(dim).unwrap_or(1))
                .saturating_mul(4);
            let mut data = Vec::with_capacity(byte_len);

            for y in 0..dim {
                let v = (f32::from(u16::try_from(y).unwrap_or(0)) + 0.5) / dim_f;
                for x in 0..dim {
                    let u = (f32::from(u16::try_from(x).unwrap_or(0)) + 0.5) / dim_f;
                    let r_dir = oct_decode_dir([u, v]);

                    let rad = if mip == 0 {
                        let raw_s = radiance(r_dir);
                        Vec3::new(
                            if raw_s.x.is_finite() {
                                raw_s.x.max(0.0)
                            } else {
                                0.0
                            },
                            if raw_s.y.is_finite() {
                                raw_s.y.max(0.0)
                            } else {
                                0.0
                            },
                            if raw_s.z.is_finite() {
                                raw_s.z.max(0.0)
                            } else {
                                0.0
                            },
                        )
                    } else {
                        let mut acc = Vec3::ZERO;
                        let mut total_weight = 0.0f32;
                        for s in 0..sample_count {
                            let xi = hammersley_2d(s, sample_count);
                            let h = importance_sample_ggx(xi, r_dir, roughness);
                            let l = (2.0 * r_dir.dot(h) * h - r_dir).normalize_or(r_dir);
                            let n_dot_l = r_dir.dot(l).max(0.0);
                            if n_dot_l > 0.0 {
                                let raw_s = radiance(l);
                                let clean_s = Vec3::new(
                                    if raw_s.x.is_finite() {
                                        raw_s.x.max(0.0)
                                    } else {
                                        0.0
                                    },
                                    if raw_s.y.is_finite() {
                                        raw_s.y.max(0.0)
                                    } else {
                                        0.0
                                    },
                                    if raw_s.z.is_finite() {
                                        raw_s.z.max(0.0)
                                    } else {
                                        0.0
                                    },
                                );
                                acc += clean_s * n_dot_l;
                                total_weight += n_dot_l;
                            }
                        }
                        if total_weight > 1e-5 {
                            acc / total_weight
                        } else {
                            let raw_s = radiance(r_dir);
                            Vec3::new(
                                if raw_s.x.is_finite() {
                                    raw_s.x.max(0.0)
                                } else {
                                    0.0
                                },
                                if raw_s.y.is_finite() {
                                    raw_s.y.max(0.0)
                                } else {
                                    0.0
                                },
                                if raw_s.z.is_finite() {
                                    raw_s.z.max(0.0)
                                } else {
                                    0.0
                                },
                            )
                        }
                    };

                    data.push(encode_hdr_reinhard_u8(rad.x));
                    data.push(encode_hdr_reinhard_u8(rad.y));
                    data.push(encode_hdr_reinhard_u8(rad.z));
                    data.push(255);
                }
            }
            mips.push(data);
        }

        Self {
            width: PREFILTER_ENV_BASE_DIM,
            height: PREFILTER_ENV_BASE_DIM,
            mips,
        }
    }

    /// Generates an analytical sky + crisp solar disk + ground bounce specular environment map
    /// matching `SKY_WGSL` so glossy metals reflect the visible sky and sun direction.
    #[must_use]
    pub fn from_sky(
        zenith: [f32; 3],
        horizon: [f32; 3],
        ground: [f32; 3],
        sun_dir: [f32; 3],
        sun_color: [f32; 3],
        intensity_scale: f32,
    ) -> Self {
        let clean3 = |c: [f32; 3]| {
            Vec3::new(
                if c[0].is_finite() {
                    c[0].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[1].is_finite() {
                    c[1].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[2].is_finite() {
                    c[2].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
            )
        };
        let z_col = clean3(zenith);
        let h_col = clean3(horizon);
        let g_col = clean3(ground);
        let s_dir = normalize_vec3_f64_or_ibl(Vec3::from_array(sun_dir), Vec3::Y);
        let s_col = clean3(sun_color);
        let scale = if intensity_scale.is_finite() {
            intensity_scale.clamp(0.0, 1.0e4)
        } else {
            1.0
        };

        Self::from_radiance(|dir| {
            let up_t = dir.y.clamp(0.0, 1.0);
            let sky = h_col.lerp(z_col, up_t.powf(0.58));
            let below_t = (-dir.y * 4.0).clamp(0.0, 1.0);
            let base = sky.lerp(g_col, below_t);
            let sun_dot = dir.dot(s_dir).max(0.0);
            let sun_halo = sun_dot.powf(40.0) * 0.55 + sun_dot.powf(256.0) * 3.5;
            (base * 0.55 + s_col * sun_halo) * scale
        })
    }

    /// Renders only the base `64×64` octahedral `Rgba8Unorm` radiance mip `0` (`16_384` bytes)
    /// from an arbitrary HDR radiance function, ready for GPU `@compute` prefiltering via
    /// [`crate::Renderer3d::prefilter_environment_from_base_mip0`].
    #[must_use]
    pub fn render_base_mip0_from_radiance<F>(radiance: F) -> Vec<u8>
    where
        F: Fn(Vec3) -> Vec3,
    {
        let dim = PREFILTER_ENV_BASE_DIM;
        let dim_f = f32::from(u16::try_from(dim).unwrap_or(64));
        let byte_len = usize::try_from(dim)
            .unwrap_or(64)
            .saturating_mul(usize::try_from(dim).unwrap_or(64))
            .saturating_mul(4);
        let mut data = Vec::with_capacity(byte_len);
        for y in 0..dim {
            let v = (f32::from(u16::try_from(y).unwrap_or(0)) + 0.5) / dim_f;
            for x in 0..dim {
                let u = (f32::from(u16::try_from(x).unwrap_or(0)) + 0.5) / dim_f;
                let dir = oct_decode_dir([u, v]);
                let raw_rad = radiance(dir);
                let rad = Vec3::new(
                    if raw_rad.x.is_finite() {
                        raw_rad.x.max(0.0)
                    } else {
                        0.0
                    },
                    if raw_rad.y.is_finite() {
                        raw_rad.y.max(0.0)
                    } else {
                        0.0
                    },
                    if raw_rad.z.is_finite() {
                        raw_rad.z.max(0.0)
                    } else {
                        0.0
                    },
                );
                data.push(encode_hdr_reinhard_u8(rad.x));
                data.push(encode_hdr_reinhard_u8(rad.y));
                data.push(encode_hdr_reinhard_u8(rad.z));
                data.push(255);
            }
        }
        data
    }

    /// Renders only the base `64×64` octahedral sky radiance mip `0` for GPU or CPU prefiltering.
    #[must_use]
    pub fn render_base_mip0_from_sky(
        zenith: [f32; 3],
        horizon: [f32; 3],
        ground: [f32; 3],
        sun_dir: [f32; 3],
        sun_color: [f32; 3],
        intensity_scale: f32,
    ) -> Vec<u8> {
        let clean3 = |c: [f32; 3]| {
            Vec3::new(
                if c[0].is_finite() {
                    c[0].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[1].is_finite() {
                    c[1].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
                if c[2].is_finite() {
                    c[2].clamp(0.0, 1.0e4)
                } else {
                    0.0
                },
            )
        };
        let z_col = clean3(zenith);
        let h_col = clean3(horizon);
        let g_col = clean3(ground);
        let s_dir = normalize_vec3_f64_or_ibl(Vec3::from_array(sun_dir), Vec3::Y);
        let s_col = clean3(sun_color);
        let scale = if intensity_scale.is_finite() {
            intensity_scale.clamp(0.0, 1.0e4)
        } else {
            1.0
        };
        Self::render_base_mip0_from_radiance(|dir| {
            let up_t = dir.y.clamp(0.0, 1.0);
            let sky = h_col.lerp(z_col, up_t.powf(0.58));
            let below_t = (-dir.y * 4.0).clamp(0.0, 1.0);
            let base = sky.lerp(g_col, below_t);
            let sun_dot = dir.dot(s_dir).max(0.0);
            let sun_halo = sun_dot.powf(40.0) * 0.55 + sun_dot.powf(256.0) * 3.5;
            (base * 0.55 + s_col * sun_halo) * scale
        })
    }

    /// CPU GGX prefiltering from an authored/captured `64×64` octahedral `Rgba8Unorm` base mip `0`,
    /// mirroring [`PREFILTER_ENV_COMPUTE_WGSL`] identically for `Tier0WebGl2Compat` (GL / WebGL2).
    pub fn from_octahedral_mip0(base_mip0_rgba8: &[u8]) -> Result<Self, &'static str> {
        let dim = usize::try_from(PREFILTER_ENV_BASE_DIM).unwrap_or(64);
        let expected = dim.saturating_mul(dim).saturating_mul(4);
        if base_mip0_rgba8.len() != expected {
            return Err("base_mip0_rgba8 must be exactly 64x64x4 RGBA8 bytes");
        }
        let dim_f = f32::from(u16::try_from(PREFILTER_ENV_BASE_DIM).unwrap_or(64));
        let sample_base = |uv: [f32; 2]| -> Vec3 {
            let fx = (uv[0].clamp(0.0, 1.0) * dim_f - 0.5).clamp(0.0, dim_f - 1.0);
            let fy = (uv[1].clamp(0.0, 1.0) * dim_f - 0.5).clamp(0.0, dim_f - 1.0);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let x0 = (fx.floor() as usize).min(dim - 1);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let y0 = (fy.floor() as usize).min(dim - 1);
            let x1 = (x0 + 1).min(dim - 1);
            let y1 = (y0 + 1).min(dim - 1);
            let tx = fx - fx.floor();
            let ty = fy - fy.floor();
            let fetch = |x: usize, y: usize| -> Vec3 {
                let i = (y * dim + x) * 4;
                Vec3::new(
                    f32::from(base_mip0_rgba8[i]) / 255.0,
                    f32::from(base_mip0_rgba8[i + 1]) / 255.0,
                    f32::from(base_mip0_rgba8[i + 2]) / 255.0,
                )
            };
            let c00 = fetch(x0, y0);
            let c10 = fetch(x1, y0);
            let c01 = fetch(x0, y1);
            let c11 = fetch(x1, y1);
            let enc = c00.lerp(c10, tx).lerp(c01.lerp(c11, tx), ty);
            Vec3::new(
                decode_hdr_reinhard_f32(enc.x),
                decode_hdr_reinhard_f32(enc.y),
                decode_hdr_reinhard_f32(enc.z),
            )
        };

        let mut mips = Vec::with_capacity(usize::try_from(PREFILTER_ENV_MIP_LEVELS).unwrap_or(5));
        mips.push(base_mip0_rgba8.to_vec());
        for mip in 1..PREFILTER_ENV_MIP_LEVELS {
            let mip_dim = (PREFILTER_ENV_BASE_DIM >> mip).max(1);
            let mip_dim_f = f32::from(u16::try_from(mip_dim).unwrap_or(1));
            let roughness = f32::from(u8::try_from(mip).unwrap_or(0))
                / f32::from(u8::try_from(PREFILTER_ENV_MIP_LEVELS - 1).unwrap_or(4));
            let sample_count: u32 = match mip {
                1 => 32,
                2 => 48,
                _ => 64,
            };
            let byte_len = usize::try_from(mip_dim)
                .unwrap_or(1)
                .saturating_mul(usize::try_from(mip_dim).unwrap_or(1))
                .saturating_mul(4);
            let mut data = Vec::with_capacity(byte_len);
            for y in 0..mip_dim {
                let v = (f32::from(u16::try_from(y).unwrap_or(0)) + 0.5) / mip_dim_f;
                for x in 0..mip_dim {
                    let u = (f32::from(u16::try_from(x).unwrap_or(0)) + 0.5) / mip_dim_f;
                    let r_dir = oct_decode_dir([u, v]);
                    let mut acc = Vec3::ZERO;
                    let mut total_weight = 0.0f32;
                    for s in 0..sample_count {
                        let xi = hammersley_2d(s, sample_count);
                        let h = importance_sample_ggx(xi, r_dir, roughness);
                        let l = (2.0 * r_dir.dot(h) * h - r_dir).normalize_or(r_dir);
                        let n_dot_l = r_dir.dot(l).max(0.0);
                        if n_dot_l > 0.0 {
                            acc += sample_base(oct_encode_dir(l)) * n_dot_l;
                            total_weight += n_dot_l;
                        }
                    }
                    let rad = if total_weight > 1e-5 {
                        acc / total_weight
                    } else {
                        sample_base([u, v])
                    };
                    data.push(encode_hdr_reinhard_u8(rad.x));
                    data.push(encode_hdr_reinhard_u8(rad.y));
                    data.push(encode_hdr_reinhard_u8(rad.z));
                    data.push(255);
                }
            }
            mips.push(data);
        }
        Ok(Self {
            width: PREFILTER_ENV_BASE_DIM,
            height: PREFILTER_ENV_BASE_DIM,
            mips,
        })
    }

    /// Deterministic fixed-width 64-bit content digest over dimensions and all 5 mip payloads.
    #[must_use]
    pub fn content_digest_u64(&self) -> u64 {
        let w_le = self.width.to_le_bytes();
        let h_le = self.height.to_le_bytes();
        let mut refs: Vec<&[u8]> = Vec::with_capacity(self.mips.len() + 2);
        refs.push(&w_le);
        refs.push(&h_le);
        refs.extend(self.mips.iter().map(Vec::as_slice));
        fnv1a_64_slices(&refs)
    }
}

/// Split-sum GGX BRDF integration LUT (`64×64`, `Rgba8Unorm`: `R = scale`, `G = bias`).
///
/// Evaluated at `(u = NdotV, v = roughness)` so fragment shaders compute physically based
/// specular IBL via `prefiltered * (F0 * lut.r + lut.g)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrdfLut3d {
    /// Width (`BRDF_LUT_DIM`).
    pub width: u32,
    /// Height (`BRDF_LUT_DIM`).
    pub height: u32,
    /// Tightly packed `64×64×4` `Rgba8Unorm` bytes (`R = scale`, `G = bias`, `B = 0`, `A = 255`).
    pub rgba8: Vec<u8>,
}

impl Default for BrdfLut3d {
    fn default() -> Self {
        Self::generate()
    }
}

impl BrdfLut3d {
    /// Deterministically integrates the Karis/UE4 GGX split-sum BRDF LUT across `64×64`.
    #[must_use]
    pub fn generate() -> Self {
        const SAMPLES: u32 = 32;
        let dim = BRDF_LUT_DIM;
        let dim_f = f32::from(u16::try_from(dim).unwrap_or(64));
        let samples_f = f32::from(u16::try_from(SAMPLES).unwrap_or(32));

        let byte_len = usize::try_from(dim)
            .unwrap_or(64)
            .saturating_mul(usize::try_from(dim).unwrap_or(64))
            .saturating_mul(4);
        let mut rgba8 = Vec::with_capacity(byte_len);

        for y in 0..dim {
            let roughness = ((f32::from(u16::try_from(y).unwrap_or(0)) + 0.5) / dim_f).max(0.04);
            for x in 0..dim {
                let n_dot_v = ((f32::from(u16::try_from(x).unwrap_or(0)) + 0.5) / dim_f).max(1e-3);
                let v = Vec3::new((1.0 - n_dot_v * n_dot_v).max(0.0).sqrt(), 0.0, n_dot_v);

                let mut a_sum = 0.0f32;
                let mut b_sum = 0.0f32;
                for i in 0..SAMPLES {
                    let xi = hammersley_2d(i, SAMPLES);
                    let h = importance_sample_ggx(xi, Vec3::Z, roughness);
                    let l = (2.0 * v.dot(h) * h - v).normalize_or(Vec3::Z);

                    let n_dot_l = l.z.max(0.0);
                    let n_dot_h = h.z.max(0.0);
                    let v_dot_h = v.dot(h).max(0.0);
                    if n_dot_l > 0.0 {
                        let g = geometry_smith_ibl(n_dot_v, n_dot_l, roughness);
                        let g_vis = (g * v_dot_h) / (n_dot_h * n_dot_v).max(1e-5);
                        let fc = (1.0 - v_dot_h).clamp(0.0, 1.0).powi(5);
                        a_sum += (1.0 - fc) * g_vis;
                        b_sum += fc * g_vis;
                    }
                }

                let scale = (a_sum / samples_f).clamp(0.0, 1.0);
                let bias = (b_sum / samples_f).clamp(0.0, 1.0);
                rgba8.push(quantize_unorm8(scale));
                rgba8.push(quantize_unorm8(bias));
                rgba8.push(0);
                rgba8.push(255);
            }
        }

        Self {
            width: dim,
            height: dim,
            rgba8,
        }
    }

    /// Deterministic fixed-width 64-bit content digest of dimensions and LUT bytes.
    #[must_use]
    pub fn content_digest_u64(&self) -> u64 {
        let w_le = self.width.to_le_bytes();
        let h_le = self.height.to_le_bytes();
        fnv1a_64_slices(&[&w_le, &h_le, &self.rgba8])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uniform_white_sky_conserves_unit_irradiance_in_all_directions() {
        let sh = ShIrradianceL2::project(|_| Vec3::ONE);
        for dir in [
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::Z,
            Vec3::NEG_Z,
        ] {
            let e = sh.evaluate(dir);
            assert!(
                (e - Vec3::ONE).length() < 0.015,
                "uniform sky must conserve unit irradiance along {dir:?}, got {e:?}"
            );
        }
    }

    #[test]
    fn sky_probe_is_brighter_upward_and_toward_sun_than_downward() {
        let sh = ShIrradianceL2::default();
        let up = sh.evaluate(Vec3::Y);
        let down = sh.evaluate(Vec3::NEG_Y);
        let sun_side = sh.evaluate(Vec3::new(0.6, 0.7, 0.4).normalize());
        let opp_side = sh.evaluate(Vec3::new(-0.6, 0.2, -0.4).normalize());
        assert!(
            up.z > down.z * 2.0,
            "expected blue sky brighter upward: up={up:?} down={down:?}"
        );
        assert!(
            sun_side.x > opp_side.x * 1.2,
            "expected directional solar scatter on sun side: sun={sun_side:?} opp={opp_side:?}"
        );
    }

    #[test]
    fn octahedral_encode_decode_roundtrips_directions_across_sphere() {
        let dirs = [
            Vec3::Y,
            Vec3::NEG_Y,
            Vec3::X,
            Vec3::NEG_X,
            Vec3::Z,
            Vec3::NEG_Z,
            Vec3::new(0.55, 0.92, 0.36).normalize(),
            Vec3::new(-0.4, -0.7, 0.5).normalize(),
            Vec3::new(0.8, -0.1, -0.6).normalize(),
        ];
        for dir in dirs {
            let uv = oct_encode_dir(dir);
            assert!(
                (0.0..=1.0).contains(&uv[0]) && (0.0..=1.0).contains(&uv[1]),
                "UV out of range for {dir:?}: {uv:?}"
            );
            let decoded = oct_decode_dir(uv);
            assert!(
                decoded.dot(dir) > 0.9999,
                "octahedral roundtrip drifted: in={dir:?} uv={uv:?} out={decoded:?}"
            );
        }
    }

    #[test]
    fn hdr_reinhard_encoding_preserves_monotonic_dynamic_range() {
        let inputs = [0.0f32, 0.25, 0.75, 1.5, 4.0, 12.0];
        let mut prev_u8 = 0u8;
        let mut prev_dec = -1.0f32;
        for &v in &inputs {
            let enc = encode_hdr_reinhard_u8(v);
            let dec = decode_hdr_reinhard_f32(f32::from(enc) / 255.0);
            assert!(enc >= prev_u8);
            assert!(dec > prev_dec);
            prev_u8 = enc;
            prev_dec = dec;
        }
        assert!(
            decode_hdr_reinhard_f32(f32::from(encode_hdr_reinhard_u8(4.0)) / 255.0) > 3.5,
            "HDR peak 4.0 must decode cleanly above 3.5"
        );
    }

    #[test]
    fn prefiltered_env_map_blurs_peak_sun_energy_monotonically_with_roughness() {
        let env = PrefilteredEnvMap3d::default();
        assert_eq!(env.mips.len(), 5);
        assert_eq!(env.mips[0].len(), 64 * 64 * 4);
        assert_eq!(env.mips[1].len(), 32 * 32 * 4);
        assert_eq!(env.mips[2].len(), 16 * 16 * 4);
        assert_eq!(env.mips[3].len(), 8 * 8 * 4);
        assert_eq!(env.mips[4].len(), 4 * 4 * 4);

        let peak_luma = |mip: &[u8]| -> f32 {
            mip.as_chunks::<4>()
                .0
                .iter()
                .map(|px| {
                    let r = decode_hdr_reinhard_f32(f32::from(px[0]) / 255.0);
                    let g = decode_hdr_reinhard_f32(f32::from(px[1]) / 255.0);
                    let b = decode_hdr_reinhard_f32(f32::from(px[2]) / 255.0);
                    0.2126 * r + 0.7152 * g + 0.0722 * b
                })
                .fold(0.0f32, f32::max)
        };
        let p0 = peak_luma(&env.mips[0]);
        let p2 = peak_luma(&env.mips[2]);
        let p4 = peak_luma(&env.mips[4]);
        assert!(
            p0 > p2 * 1.5 && p2 > p4,
            "GGX prefilter must soften sharp sun peak across roughness mips: p0={p0} p2={p2} p4={p4}"
        );

        // Determinism check
        let env_b = PrefilteredEnvMap3d::default();
        assert_eq!(env.content_digest_u64(), env_b.content_digest_u64());

        // Mip-0 re-prefilter parity check (CPU fallback for Tier0WebGl2Compat)
        let mip0 = PrefilteredEnvMap3d::render_base_mip0_from_sky(
            [0.08, 0.22, 0.60],
            [0.46, 0.68, 0.95],
            [0.12, 0.13, 0.17],
            [0.55, 0.92, 0.36],
            [1.0, 0.96, 0.88],
            1.0,
        );
        let from_m0 = PrefilteredEnvMap3d::from_octahedral_mip0(&mip0).unwrap();
        assert_eq!(from_m0.mips[0], mip0);
        assert!(peak_luma(&from_m0.mips[0]) > peak_luma(&from_m0.mips[2]) * 1.4);
        assert!(peak_luma(&from_m0.mips[2]) > peak_luma(&from_m0.mips[4]));
        assert!(PrefilteredEnvMap3d::from_octahedral_mip0(&[0u8; 16]).is_err());
    }

    #[test]
    fn brdf_lut_conserves_energy_and_exhibits_grazing_fresnel_lift() {
        let lut = BrdfLut3d::generate();
        assert_eq!(lut.rgba8.len(), 64 * 64 * 4);

        let sample = |x: usize, y: usize| -> (f32, f32) {
            let idx = (y * 64 + x) * 4;
            (
                f32::from(lut.rgba8[idx]) / 255.0,
                f32::from(lut.rgba8[idx + 1]) / 255.0,
            )
        };

        // Energy conservation: white furnace (`F0 = 1`) -> `scale + bias <= 1.05` everywhere.
        for y in 0..64 {
            for x in 0..64 {
                let (s, b) = sample(x, y);
                assert!(
                    s + b <= 1.05,
                    "BRDF LUT violated energy conservation at ({x},{y}): scale={s} bias={b}"
                );
            }
        }

        // Smooth surface (`y = 6`, roughness ~ 0.1): grazing angle (`x = 2`) has much higher Fresnel
        // bias than head-on (`x = 60`), while head-on has high scale (~1.0).
        let (scale_head_on, bias_head_on) = sample(60, 6);
        let (_scale_grazing, bias_grazing) = sample(2, 6);
        assert!(
            scale_head_on > 0.85,
            "smooth head-on scale should approach 1.0, got {scale_head_on}"
        );
        assert!(
            bias_grazing > bias_head_on * 4.0,
            "grazing Fresnel bias should strongly exceed head-on: grazing={bias_grazing} head_on={bias_head_on}"
        );
    }

    #[test]
    fn cube_face_cameras_are_orthonormal_100km_invariant_and_sh_projects_octahedral_bounce() {
        let (cams_origin, scale_land) =
            cube_face_cameras_3d([0.0, 1.0, 0.0], 16.0 / 9.0, 0.3, 50.0);
        let (cams_far, _) =
            cube_face_cameras_3d([100_000.0, -5_000.0, 100_000.0], 16.0 / 9.0, 0.3, 50.0);
        assert!((scale_land[1] - 0.5).abs() < 1e-6);
        assert!((scale_land[0] - (0.5 / (16.0 / 9.0))).abs() < 1e-5);
        for f in 0..6 {
            let (r, u, fwd) = cams_origin[f].basis_vectors();
            assert!((r.length() - 1.0).abs() < 1e-5);
            assert!((u.length() - 1.0).abs() < 1e-5);
            assert!((fwd.length() - 1.0).abs() < 1e-5);
            assert!(r.dot(u).abs() < 1e-5 && r.dot(fwd).abs() < 1e-5 && u.dot(fwd).abs() < 1e-5);
            assert_eq!(
                cams_origin[f].view_matrix_camera_relative(),
                cams_far[f].view_matrix_camera_relative(),
                "cube face {f} view matrix must be bit-identical at +100 km"
            );
        }

        // Portrait viewport crops vertically while keeping full horizontal FOV!
        let (cams_port, scale_port) = cube_face_cameras_3d([0.0; 3], 0.5, 0.3, 50.0);
        assert!((scale_port[0] - 0.5).abs() < 1e-6);
        assert!((scale_port[1] - 0.25).abs() < 1e-6);
        assert!(cams_port[0].fov_y_radians > std::f32::consts::FRAC_PI_2);

        // Octahedral SH projection recovers directional red (+X) vs blue (-X) room walls!
        let room_oct = PrefilteredEnvMap3d::render_base_mip0_from_radiance(|dir| {
            if dir.x > 0.0 {
                Vec3::new(2.0, 0.1, 0.1)
            } else {
                Vec3::new(0.1, 0.2, 2.0)
            }
        });
        let sh = ShIrradianceL2::from_octahedral_mip0(&room_oct).unwrap();
        let east = sh.evaluate(Vec3::X);
        let west = sh.evaluate(Vec3::NEG_X);
        assert!(
            east.x > east.z * 2.5 && west.z > west.x * 2.5,
            "octahedral SH must recover red east vs blue west GI bounce: east={east:?} west={west:?}"
        );
    }
}
