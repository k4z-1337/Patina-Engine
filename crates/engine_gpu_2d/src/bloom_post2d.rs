//! World-anchored multi-level Dual-Filter Kawase 2D bloom (`ADR-0006` §2, D10 / `engine_render::bloom`
//! parity) and native 2D post screen effects (`PostContact2d` normalized-aperture contact shadow
//! ellipses and `GroundFocus2d` 2D ground-plane screen-Y Depth-of-Field, `engine_render::post_registry`
//! parity), built 100% on [`engine_gpu`] with zero direct `wgpu` dependency and zero GPU cost when disabled.

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode,
    BufferDesc, BufferHandle, BufferUsage, ClearColor, ColorAttachment, ColorTargetState, CullMode,
    FilterMode, FrameEncoder, GpuDevice, GpuError, LoadOp, PrimitiveTopology, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineHandle, SamplerDesc, SamplerHandle, ShaderDesc, ShaderHandle,
    ShaderStages, StoreOp, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
};
use serde::{Deserialize, Serialize};

use crate::encode_copies::{EncodeCopies, EncodeSet};
use crate::look2d::LookQuality2d;

/// Maximum 2D normalized-aperture contact shadow ellipses drawn per frame (`engine_render::post_registry` parity).
pub const MAX_POST_CONTACTS_2D: usize = 32;

/// Maximum Dual-Filter Kawase pyramid levels (`1..=6`, `engine_render::bloom` parity).
pub const MAX_BLOOM_LEVELS_2D: u32 = 6;

/// Maximum scene density factor accepted by [`bloom_anchor_2d`] and [`bloom_level_sizes_2d`].
pub const MAX_BLOOM_DENSITY_2D: u32 = 64;

/// Policy cap on width or height (`4096` texels) for CPU bloom reference mirrors (`bloom_bright_cpu_2d`
/// and `bloom_blur_cpu_2d`).
pub const MAX_BLOOM_CPU_DIM_2D: u32 = 4096;

/// `PostBloom`: world-anchored multi-level Dual-Filter Kawase 2D bloom settings
/// (`ADR-0006` §2, D10 / `engine_render::look::BloomSettings` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BloomSettings2d {
    /// Master enable flag (default `false`: zero GPU allocations or passes when disabled).
    pub enabled: bool,
    /// Rec.601 luma (`0.0..=1.0`) a texel must exceed to contribute to `L0` bright extraction.
    pub threshold: f32,
    /// Additive resolve glow multiplier (`<= 0.0` skips all bloom passes).
    pub intensity: f32,
    /// Number of Kawase pyramid levels (`1..=6`, default `3`).
    pub levels: u32,
    /// Dual-Filter Kawase downsample diagonal offset in source texels (default `2.0`).
    pub down_offset: f32,
    /// Dual-Filter Kawase upsample offset unit in source texels (default `0.5625`).
    pub up_offset: f32,
}

impl Default for BloomSettings2d {
    fn default() -> Self {
        Self {
            enabled: false,
            threshold: 215.0 / 255.0,
            intensity: 0.35,
            levels: 3,
            down_offset: 2.0,
            up_offset: 0.5625,
        }
    }
}

impl BloomSettings2d {
    /// Returns `true` when this bloom configuration is active under `quality`
    /// (`enabled && quality >= LookQuality2d::High && intensity > 0.0`).
    #[must_use]
    pub fn is_active_for_quality(&self, quality: LookQuality2d) -> bool {
        self.enabled && quality.allows_bloom() && self.intensity.is_finite() && self.intensity > 0.0
    }

    /// Sanitizes all public fields without calling `.clamp()` on `NaN` or `±Inf`.
    #[must_use]
    pub fn sanitized(self) -> Self {
        let def = Self::default();
        let clean = |v: f32, lo: f32, hi: f32, fb: f32| -> f32 {
            if v.is_finite() { v.clamp(lo, hi) } else { fb }
        };
        Self {
            enabled: self.enabled,
            threshold: clean(self.threshold, 0.0, 1.0, def.threshold),
            intensity: clean(self.intensity, 0.0, 16.0, 0.0),
            levels: self.levels.clamp(1, MAX_BLOOM_LEVELS_2D),
            down_offset: clean(self.down_offset, 0.0, 16.0, def.down_offset),
            up_offset: clean(self.up_offset, 0.0, 16.0, def.up_offset),
        }
    }
}

/// `struct BloomUniform2d` (`32` bytes `#[repr(C)]`, matching `engine_render::bloom::BloomUniform`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct BloomUniform2d {
    /// World-aligned grid anchor in scene target texels.
    pub anchor: [i32; 2],
    /// Scene density factor (`>= 1`).
    pub density: i32,
    /// Rec.601 luma threshold (`0.0..=1.0`).
    pub threshold: f32,
    /// Dual-Filter Kawase downsample offset in source texels.
    pub down_offset: f32,
    /// Dual-Filter Kawase upsample offset in source texels.
    pub up_offset: f32,
    /// Explicit 16-byte std140 tail padding (`scene_size` in bright pass / `src_size` in Kawase passes).
    pub _pad: [f32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<BloomUniform2d>() == 32);
};

/// World-aligned grid anchor in scene target texels (`rem_euclid` against `density << (levels - 1)`).
///
/// Computed in `i64` so extreme negative or `+100 km` origins never overflow.
#[must_use]
pub fn bloom_anchor_2d(target_origin_texels: [i32; 2], density: u32, levels: u32) -> [i32; 2] {
    bloom_anchor_i64_2d(
        [
            i64::from(target_origin_texels[0]),
            i64::from(target_origin_texels[1]),
        ],
        density,
        levels,
    )
}

/// `i64`-origin overload of [`bloom_anchor_2d`] preserving exact periodic phase beyond `i32::MAX` texels.
#[must_use]
pub fn bloom_anchor_i64_2d(target_origin_texels: [i64; 2], density: u32, levels: u32) -> [i32; 2] {
    let d = u64::from(density.clamp(1, MAX_BLOOM_DENSITY_2D));
    let n = levels.clamp(1, MAX_BLOOM_LEVELS_2D);
    let p = i64::try_from(d << (n - 1)).unwrap_or(1).max(1);
    let ax = i32::try_from(target_origin_texels[0].rem_euclid(p)).unwrap_or(0);
    let ay = i32::try_from(target_origin_texels[1].rem_euclid(p)).unwrap_or(0);
    [ax, ay]
}

/// Level sizes `[L0, L1, ..., L_{n-1}]`; `L0` is sized for the worst-case anchor so it never
/// reallocates while camera scrolling (`engine_render::bloom::bloom_level_sizes` parity).
#[must_use]
pub fn bloom_level_sizes_2d(
    scene_target_size: [u32; 2],
    density: u32,
    levels: u32,
) -> Vec<[u32; 2]> {
    let d = u64::from(density.clamp(1, MAX_BLOOM_DENSITY_2D));
    let n = levels.clamp(1, MAX_BLOOM_LEVELS_2D);
    let p = d << (n - 1);
    let w0 = u32::try_from((u64::from(scene_target_size[0]).saturating_add(p)).div_ceil(d))
        .unwrap_or(u32::MAX)
        .max(1);
    let h0 = u32::try_from((u64::from(scene_target_size[1]).saturating_add(p)).div_ceil(d))
        .unwrap_or(u32::MAX)
        .max(1);
    let mut s = [w0, h0];
    let mut out = Vec::with_capacity(usize::try_from(n).unwrap_or(1));
    out.push(s);
    for _ in 1..n {
        s = [s[0].div_ceil(2).max(1), s[1].div_ceil(2).max(1)];
        out.push(s);
    }
    out
}

/// CPU reference mirror of `fs_bloom_bright` (`engine_render::bloom::bloom_bright_cpu` parity).
#[must_use]
pub fn bloom_bright_cpu_2d(
    l0_size: [u32; 2],
    density: u32,
    anchor: [i32; 2],
    threshold: f32,
    scene: impl Fn([i32; 2]) -> Option<[f32; 3]>,
) -> Vec<[f32; 3]> {
    if l0_size[0] == 0
        || l0_size[1] == 0
        || l0_size[0] > MAX_BLOOM_CPU_DIM_2D
        || l0_size[1] > MAX_BLOOM_CPU_DIM_2D
    {
        return Vec::new();
    }
    let d_u32 = density.clamp(1, MAX_BLOOM_DENSITY_2D);
    let d = i64::from(d_u32);
    #[allow(clippy::cast_precision_loss)]
    let inv = 1.0 / ((d_u32 * d_u32) as f32);
    let thresh = if threshold.is_finite() {
        threshold.clamp(0.0, 1.0)
    } else {
        215.0 / 255.0
    };
    let cap = usize::try_from(u64::from(l0_size[0]) * u64::from(l0_size[1])).unwrap_or(0);
    let mut out = Vec::with_capacity(cap);
    for jy in 0..l0_size[1] {
        for jx in 0..l0_size[0] {
            let mut sum = [0.0_f32; 3];
            for dy in 0..d {
                for dx in 0..d {
                    let tx = i64::from(jx) * d - i64::from(anchor[0]) + dx;
                    let ty = i64::from(jy) * d - i64::from(anchor[1]) + dy;
                    if let (Ok(tx_i), Ok(ty_i)) = (i32::try_from(tx), i32::try_from(ty))
                        && let Some(raw_c) = scene([tx_i, ty_i])
                    {
                        let c = raw_c.map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 });
                        let luma = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
                        if luma > thresh {
                            sum[0] += c[0];
                            sum[1] += c[1];
                            sum[2] += c[2];
                        }
                    }
                }
            }
            out.push([sum[0] * inv, sum[1] * inv, sum[2] * inv]);
        }
    }
    out
}

fn quantize_u8_rgb_2d(buf: &mut [[f32; 3]]) {
    for px in buf {
        *px = px.map(|c| {
            if c.is_finite() {
                (c.clamp(0.0, 1.0) * 255.0).round() / 255.0
            } else {
                0.0
            }
        });
    }
}

/// Bilinear sample with `ClampToEdge` at texel-space coordinate `texel` (texel centres at `i + 0.5`).
#[must_use]
pub fn bloom_sample_cpu_2d(glow: &[[f32; 3]], size: [u32; 2], texel: [f32; 2]) -> [f32; 3] {
    let w = size[0].max(1);
    let h = size[1].max(1);
    let req_len = usize::try_from(u64::from(w) * u64::from(h)).unwrap_or(0);
    if glow.len() < req_len || req_len == 0 || !texel[0].is_finite() || !texel[1].is_finite() {
        return [0.0; 3];
    }
    #[allow(clippy::cast_precision_loss)]
    let max_x = (w - 1) as f32;
    #[allow(clippy::cast_precision_loss)]
    let max_y = (h - 1) as f32;
    let sx = (texel[0] - 0.5).clamp(0.0, max_x);
    let sy = (texel[1] - 0.5).clamp(0.0, max_y);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let x0 = (sx.floor() as u32).min(w - 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let y0 = (sy.floor() as u32).min(h - 1);
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    #[allow(clippy::cast_precision_loss)]
    let fx = (sx - x0 as f32).clamp(0.0, 1.0);
    #[allow(clippy::cast_precision_loss)]
    let fy = (sy - y0 as f32).clamp(0.0, 1.0);
    let at = |x: u32, y: u32| -> [f32; 3] {
        let idx = usize::try_from(u64::from(y) * u64::from(w) + u64::from(x)).unwrap_or(0);
        glow[idx]
    };
    let (a, b, c, d) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    [0, 1, 2].map(|k| {
        let top = a[k] * (1.0 - fx) + b[k] * fx;
        let bot = c[k] * (1.0 - fx) + d[k] * fx;
        top * (1.0 - fy) + bot * fy
    })
}

/// CPU reference mirror of the Dual-Filter Kawase downsample + upsample chain
/// (`quantize` rounds each pass to `Rgba8Unorm` precision; `engine_render::bloom::bloom_blur_cpu` parity).
#[must_use]
pub fn bloom_blur_cpu_2d(
    l0: &[[f32; 3]],
    sizes: &[[u32; 2]],
    down_offset: f32,
    up_offset: f32,
    quantize: bool,
) -> Vec<[f32; 3]> {
    if sizes.is_empty()
        || sizes
            .iter()
            .any(|&[w, h]| w == 0 || h == 0 || w > MAX_BLOOM_CPU_DIM_2D || h > MAX_BLOOM_CPU_DIM_2D)
    {
        return Vec::new();
    }
    let exp0 = usize::try_from(u64::from(sizes[0][0]) * u64::from(sizes[0][1])).unwrap_or(0);
    if l0.len() < exp0 {
        return Vec::new();
    }
    let o = if down_offset.is_finite() {
        down_offset.clamp(0.0, 16.0)
    } else {
        2.0
    };
    let u = if up_offset.is_finite() {
        up_offset.clamp(0.0, 16.0)
    } else {
        0.5625
    };
    let mut chain: Vec<Vec<[f32; 3]>> = Vec::with_capacity(sizes.len());
    let mut first = l0[..exp0].to_vec();
    if quantize {
        quantize_u8_rgb_2d(&mut first);
    }
    chain.push(first);

    for i in 0..sizes.len() - 1 {
        let src = &chain[i];
        let src_sz = sizes[i];
        let dst_sz = sizes[i + 1];
        let cap = usize::try_from(u64::from(dst_sz[0]) * u64::from(dst_sz[1])).unwrap_or(0);
        let mut dst = Vec::with_capacity(cap);
        for y in 0..dst_sz[1] {
            for x in 0..dst_sz[0] {
                #[allow(clippy::cast_precision_loss)]
                let cx = (x as f32 + 0.5) * 2.0;
                #[allow(clippy::cast_precision_loss)]
                let cy = (y as f32 + 0.5) * 2.0;
                let t0 = bloom_sample_cpu_2d(src, src_sz, [cx, cy]);
                let t1 = bloom_sample_cpu_2d(src, src_sz, [cx - o, cy - o]);
                let t2 = bloom_sample_cpu_2d(src, src_sz, [cx + o, cy - o]);
                let t3 = bloom_sample_cpu_2d(src, src_sz, [cx - o, cy + o]);
                let t4 = bloom_sample_cpu_2d(src, src_sz, [cx + o, cy + o]);
                dst.push([0, 1, 2].map(|k| (4.0 * t0[k] + t1[k] + t2[k] + t3[k] + t4[k]) / 8.0));
            }
        }
        if quantize {
            quantize_u8_rgb_2d(&mut dst);
        }
        chain.push(dst);
    }

    for i in (0..sizes.len() - 1).rev() {
        let src_sz = sizes[i + 1];
        let dst_sz = sizes[i];
        let cap = usize::try_from(u64::from(dst_sz[0]) * u64::from(dst_sz[1])).unwrap_or(0);
        let mut dst = Vec::with_capacity(cap);
        {
            let src = &chain[i + 1];
            for y in 0..dst_sz[1] {
                for x in 0..dst_sz[0] {
                    #[allow(clippy::cast_precision_loss)]
                    let cx = (x as f32 + 0.5) * 0.5;
                    #[allow(clippy::cast_precision_loss)]
                    let cy = (y as f32 + 0.5) * 0.5;
                    let a0 = bloom_sample_cpu_2d(src, src_sz, [cx - 2.0 * u, cy]);
                    let a1 = bloom_sample_cpu_2d(src, src_sz, [cx + 2.0 * u, cy]);
                    let a2 = bloom_sample_cpu_2d(src, src_sz, [cx, cy - 2.0 * u]);
                    let a3 = bloom_sample_cpu_2d(src, src_sz, [cx, cy + 2.0 * u]);
                    let d0 = bloom_sample_cpu_2d(src, src_sz, [cx - u, cy - u]);
                    let d1 = bloom_sample_cpu_2d(src, src_sz, [cx + u, cy - u]);
                    let d2 = bloom_sample_cpu_2d(src, src_sz, [cx - u, cy + u]);
                    let d3 = bloom_sample_cpu_2d(src, src_sz, [cx + u, cy + u]);
                    dst.push([0, 1, 2].map(|k| {
                        (a0[k] + a1[k] + a2[k] + a3[k] + 2.0 * (d0[k] + d1[k] + d2[k] + d3[k]))
                            / 12.0
                    }));
                }
            }
        }
        if quantize {
            quantize_u8_rgb_2d(&mut dst);
        }
        chain[i] = dst;
    }

    chain.swap_remove(0)
}

/// CPU reference mirror of world-anchored bloom resolve onto an `Rgba8Unorm` scene image.
#[must_use]
pub fn bloom_resolve_cpu_2d(
    scene_rgba8: &[u8],
    scene_size: [u32; 2],
    glow_l0: &[[f32; 3]],
    l0_size: [u32; 2],
    anchor: [i32; 2],
    density: u32,
    intensity: f32,
) -> Vec<u8> {
    let w = scene_size[0];
    let h = scene_size[1];
    let Some(expected_u64) = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(4))
    else {
        return Vec::new();
    };
    let Ok(expected) = usize::try_from(expected_u64) else {
        return Vec::new();
    };
    if scene_rgba8.len() < expected {
        return Vec::new();
    }
    let gain = if intensity.is_finite() {
        intensity.clamp(0.0, 16.0)
    } else {
        0.0
    };
    if gain <= 0.0 {
        return scene_rgba8[..expected].to_vec();
    }
    #[allow(clippy::cast_precision_loss)]
    let d_f = density.clamp(1, MAX_BLOOM_DENSITY_2D) as f32;
    #[allow(clippy::cast_precision_loss)]
    let ax_f = anchor[0] as f32;
    #[allow(clippy::cast_precision_loss)]
    let ay_f = anchor[1] as f32;

    let mut out = scene_rgba8[..expected].to_vec();
    for py in 0..h {
        for px in 0..w {
            let idx =
                usize::try_from((u64::from(py) * u64::from(w) + u64::from(px)) * 4).unwrap_or(0);
            #[allow(clippy::cast_precision_loss)]
            let sx = px as f32 + 0.5;
            #[allow(clippy::cast_precision_loss)]
            let sy = py as f32 + 0.5;
            let lx = (sx + ax_f) / d_f;
            let ly = (sy + ay_f) / d_f;
            let glow = bloom_sample_cpu_2d(glow_l0, l0_size, [lx, ly]);
            for k in 0..3 {
                let base = f32::from(out[idx + k]) / 255.0;
                let resolved = (base + glow[k] * gain).clamp(0.0, 1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let byte = (resolved * 255.0 + 0.5) as u8;
                out[idx + k] = byte;
            }
        }
    }
    out
}

/// World-anchored `L0` bright-pass shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const WORLD_BLOOM_BRIGHT_2D_WGSL: &str = r#"
struct BloomUniform2d {
    anchor: vec2<i32>,
    density: i32,
    threshold: f32,
    down_offset: f32,
    up_offset: f32,
    scene_size: vec2<f32>,
};

@group(0) @binding(0) var<uniform> bloom: BloomUniform2d;
@group(0) @binding(1) var scene_src: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_bloom_bright(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

@fragment
fn fs_bloom_bright(in: VsOut) -> @location(0) vec4<f32> {
    let j = vec2<i32>(floor(in.pos.xy));
    let d = clamp(bloom.density, 1, 64);
    let sw = i32(bloom.scene_size.x);
    let sh = i32(bloom.scene_size.y);
    var sum = vec3<f32>(0.0, 0.0, 0.0);
    for (var dy: i32 = 0; dy < d; dy = dy + 1) {
        for (var dx: i32 = 0; dx < d; dx = dx + 1) {
            let t = j * d - bloom.anchor + vec2<i32>(dx, dy);
            if (t.x >= 0 && t.y >= 0 && t.x < sw && t.y < sh) {
                let c = textureLoad(scene_src, t, 0).rgb;
                let luma = dot(c, vec3<f32>(0.299, 0.587, 0.114));
                if (luma > bloom.threshold) {
                    sum = sum + c;
                }
            }
        }
    }
    let inv_area = 1.0 / f32(d * d);
    return vec4<f32>(sum * inv_area, 1.0);
}
"#;

/// Dual-Filter Kawase downsample + upsample shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const WORLD_BLOOM_KAWASE_2D_WGSL: &str = r#"
struct BloomUniform2d {
    anchor: vec2<i32>,
    density: i32,
    threshold: f32,
    down_offset: f32,
    up_offset: f32,
    src_size: vec2<f32>,
};

@group(0) @binding(0) var<uniform> bloom: BloomUniform2d;
@group(0) @binding(1) var bloom_src: texture_2d<f32>;
@group(0) @binding(2) var bloom_linear: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_bloom_kawase(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn bloom_tap(texel: vec2<f32>, inv_size: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(bloom_src, bloom_linear, texel * inv_size, 0.0).rgb;
}

@fragment
fn fs_bloom_down(in: VsOut) -> @location(0) vec4<f32> {
    let inv = vec2<f32>(1.0, 1.0) / max(bloom.src_size, vec2<f32>(1.0, 1.0));
    let c = in.pos.xy * 2.0;
    let o = bloom.down_offset;
    var sum = bloom_tap(c, inv) * 4.0;
    sum = sum + bloom_tap(c + vec2<f32>(-o, -o), inv);
    sum = sum + bloom_tap(c + vec2<f32>(o, -o), inv);
    sum = sum + bloom_tap(c + vec2<f32>(-o, o), inv);
    sum = sum + bloom_tap(c + vec2<f32>(o, o), inv);
    return vec4<f32>(sum * 0.125, 1.0);
}

@fragment
fn fs_bloom_up(in: VsOut) -> @location(0) vec4<f32> {
    let inv = vec2<f32>(1.0, 1.0) / max(bloom.src_size, vec2<f32>(1.0, 1.0));
    let c = in.pos.xy * 0.5;
    let u = bloom.up_offset;
    var sum = bloom_tap(c + vec2<f32>(-2.0 * u, 0.0), inv);
    sum = sum + bloom_tap(c + vec2<f32>(2.0 * u, 0.0), inv);
    sum = sum + bloom_tap(c + vec2<f32>(0.0, -2.0 * u), inv);
    sum = sum + bloom_tap(c + vec2<f32>(0.0, 2.0 * u), inv);
    sum = sum + 2.0 * bloom_tap(c + vec2<f32>(-u, -u), inv);
    sum = sum + 2.0 * bloom_tap(c + vec2<f32>(u, -u), inv);
    sum = sum + 2.0 * bloom_tap(c + vec2<f32>(-u, u), inv);
    sum = sum + 2.0 * bloom_tap(c + vec2<f32>(u, u), inv);
    return vec4<f32>(sum / 12.0, 1.0);
}
"#;

/// World-anchored bloom resolve shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const WORLD_BLOOM_RESOLVE_2D_WGSL: &str = r#"
struct BloomResolveUniform2d {
    anchor_density_pad: vec4<i32>,
    l0_size_intensity_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> resolve: BloomResolveUniform2d;
@group(0) @binding(1) var scene_src: texture_2d<f32>;
@group(0) @binding(2) var bloom_l0: texture_2d<f32>;
@group(0) @binding(3) var bloom_linear: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_bloom_resolve(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

@fragment
fn fs_bloom_resolve(in: VsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.pos.xy));
    let base = textureLoad(scene_src, p, 0);
    let s = vec2<f32>(p) + vec2<f32>(0.5, 0.5);
    let anchor = vec2<f32>(f32(resolve.anchor_density_pad.x), f32(resolve.anchor_density_pad.y));
    let d = f32(max(resolve.anchor_density_pad.z, 1));
    let l0_size = max(resolve.l0_size_intensity_pad.xy, vec2<f32>(1.0, 1.0));
    let l = (s + anchor) / d;
    let glow = textureSampleLevel(bloom_l0, bloom_linear, l / l0_size, 0.0).rgb;
    let out_rgb = min(base.rgb + glow * resolve.l0_size_intensity_pad.z, vec3<f32>(1.0, 1.0, 1.0));
    return vec4<f32>(out_rgb, base.a);
}
"#;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
struct BloomResolveUniform2d {
    anchor_density_pad: [i32; 4],
    l0_size_intensity_pad: [f32; 4],
}

#[derive(Debug)]
struct BloomLevelGpu2d {
    size: [u32; 2],
    texture: TextureHandle,
    down_ubo: BufferHandle,
    up_ubo: BufferHandle,
    down_bg: BindGroupHandle,
    up_bg: BindGroupHandle,
}

#[derive(Debug)]
struct BloomChainGpu2d {
    spec: ([u32; 2], u32, u32),
    snapshot_tex: TextureHandle,
    bright_bg: BindGroupHandle,
    resolve_bg: BindGroupHandle,
    levels: Vec<BloomLevelGpu2d>,
}

/// Prepared level-0 glow output returned by [`WorldBloom2dPass::encode_glow`] for fused
/// native-resolution [`crate::PostResolve2dPass`] consumption (`engine_render::look_passes::LookPasses` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BloomGlowPrepared2d {
    /// Level-0 bloom pyramid texture containing the reconstructed multi-level Kawase glow.
    pub l0_texture: TextureHandle,
    /// Backing dimensions `[width, height]` of [`Self::l0_texture`] in texels.
    pub l0_size: [u32; 2],
    /// World-anchored sub-block offset `[ax, ay]` in scene texels (`0 <= anchor < density * 2^(levels - 1)`).
    pub anchor: [i32; 2],
    /// Number of active pyramid levels encoded into [`Self::l0_texture`].
    pub levels: u32,
}

/// The uniforms one [`WorldBloom2dPass`] bloom writes, with the pyramid whose bind groups read them.
#[derive(Debug)]
struct BloomSet2d {
    bright_ubo: BufferHandle,
    resolve_ubo: BufferHandle,
    chain: Option<BloomChainGpu2d>,
}

impl BloomSet2d {
    fn create(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        gpu.run_transactional(|gpu| {
            let bright_ubo = gpu.create_buffer(&BufferDesc {
                label: "world_bloom_2d_bright_ubo".to_owned(),
                size_bytes: u64::try_from(std::mem::size_of::<BloomUniform2d>()).unwrap_or(32),
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            let resolve_ubo = gpu.create_buffer(&BufferDesc {
                label: "world_bloom_2d_resolve_ubo".to_owned(),
                size_bytes: u64::try_from(std::mem::size_of::<BloomResolveUniform2d>())
                    .unwrap_or(32),
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            Ok(Self {
                bright_ubo,
                resolve_ubo,
                chain: None,
            })
        })
    }
}

impl EncodeSet for BloomSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        if let Some(chain) = self.chain {
            WorldBloom2dPass::destroy_chain(chain, gpu);
        }
        let _ = gpu.destroy_buffer(self.resolve_ubo);
        let _ = gpu.destroy_buffer(self.bright_ubo);
    }
}

/// Lazy GPU executor for world-anchored multi-level Dual-Filter Kawase 2D bloom (`ADR-0006` §2, D10).
///
/// Allocates zero GPU resources until an active [`BloomSettings2d`] frame is rendered, and caches
/// worst-case-anchor level sizes so camera scrolling causes **zero** steady-state reallocations.
#[derive(Debug)]
pub struct WorldBloom2dPass {
    linear_sampler: SamplerHandle,
    /// The uniforms and pyramid the next bloom writes and uses.
    set: BloomSet2d,
    /// Copies of `set` for blooms that overlap an open encoder's.
    copies: EncodeCopies<BloomSet2d>,
    bright_bgl: BindGroupLayoutHandle,
    kawase_bgl: BindGroupLayoutHandle,
    resolve_bgl: BindGroupLayoutHandle,
    bright_shader: ShaderHandle,
    kawase_shader: ShaderHandle,
    resolve_shader: ShaderHandle,
    bright_pipe: RenderPipelineHandle,
    down_pipe: RenderPipelineHandle,
    up_pipe: RenderPipelineHandle,
    resolve_pipe: RenderPipelineHandle,
    allocations: u64,
}

impl WorldBloom2dPass {
    /// Creates the pipeline shell for world-anchored Dual-Filter Kawase 2D bloom (level textures
    /// remain unallocated until [`Self::apply`] runs with active settings).
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let mut textures = Vec::<TextureHandle>::new();
        let mut buffers = Vec::<BufferHandle>::new();
        let mut samplers = Vec::<SamplerHandle>::new();
        let mut bgls = Vec::<BindGroupLayoutHandle>::new();
        let mut shaders = Vec::<ShaderHandle>::new();
        let mut pipes = Vec::<RenderPipelineHandle>::new();

        let built = (|| -> Result<Self, GpuError> {
            let linear_sampler = gpu.create_sampler(&SamplerDesc {
                label: "world_bloom_2d_linear_sampler".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?;
            samplers.push(linear_sampler);

            let set = BloomSet2d::create(gpu)?;
            buffers.push(set.bright_ubo);
            buffers.push(set.resolve_ubo);

            let bright_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "world_bloom_2d_bright_bgl".to_owned(),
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
            bgls.push(bright_bgl);

            let kawase_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "world_bloom_2d_kawase_bgl".to_owned(),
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
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?;
            bgls.push(kawase_bgl);

            let resolve_bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "world_bloom_2d_resolve_bgl".to_owned(),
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
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?;
            bgls.push(resolve_bgl);

            let bright_shader = gpu.create_shader(&ShaderDesc {
                label: "world_bloom_2d_bright_wgsl".to_owned(),
                wgsl: WORLD_BLOOM_BRIGHT_2D_WGSL.to_owned(),
            })?;
            shaders.push(bright_shader);

            let kawase_shader = gpu.create_shader(&ShaderDesc {
                label: "world_bloom_2d_kawase_wgsl".to_owned(),
                wgsl: WORLD_BLOOM_KAWASE_2D_WGSL.to_owned(),
            })?;
            shaders.push(kawase_shader);

            let resolve_shader = gpu.create_shader(&ShaderDesc {
                label: "world_bloom_2d_resolve_wgsl".to_owned(),
                wgsl: WORLD_BLOOM_RESOLVE_2D_WGSL.to_owned(),
            })?;
            shaders.push(resolve_shader);

            let make_pipe = |gpu: &mut GpuDevice,
                             label: &str,
                             shader: ShaderHandle,
                             vs: &str,
                             fs: &str,
                             bgl: BindGroupLayoutHandle|
             -> Result<RenderPipelineHandle, GpuError> {
                gpu.create_render_pipeline(&RenderPipelineDesc {
                    label: label.to_owned(),
                    shader,
                    vertex_entry: vs.to_owned(),
                    fragment_entry: Some(fs.to_owned()),
                    bind_group_layouts: vec![bgl],
                    vertex_buffers: Vec::new(),
                    color_targets: vec![ColorTargetState {
                        format: TextureFormat::Rgba8Unorm,
                        blend: BlendMode::Opaque,
                    }],
                    depth: None,
                    topology: PrimitiveTopology::TriangleList,
                    cull_mode: CullMode::None,
                    sample_count: 1,
                })
            };

            let bright_pipe = make_pipe(
                gpu,
                "world_bloom_2d_bright_pipe",
                bright_shader,
                "vs_bloom_bright",
                "fs_bloom_bright",
                bright_bgl,
            )?;
            pipes.push(bright_pipe);

            let down_pipe = make_pipe(
                gpu,
                "world_bloom_2d_down_pipe",
                kawase_shader,
                "vs_bloom_kawase",
                "fs_bloom_down",
                kawase_bgl,
            )?;
            pipes.push(down_pipe);

            let up_pipe = make_pipe(
                gpu,
                "world_bloom_2d_up_pipe",
                kawase_shader,
                "vs_bloom_kawase",
                "fs_bloom_up",
                kawase_bgl,
            )?;
            pipes.push(up_pipe);

            let resolve_pipe = make_pipe(
                gpu,
                "world_bloom_2d_resolve_pipe",
                resolve_shader,
                "vs_bloom_resolve",
                "fs_bloom_resolve",
                resolve_bgl,
            )?;
            pipes.push(resolve_pipe);

            let _ = &mut textures;
            Ok(Self {
                linear_sampler,
                set,
                copies: EncodeCopies::default(),
                bright_bgl,
                kawase_bgl,
                resolve_bgl,
                bright_shader,
                kawase_shader,
                resolve_shader,
                bright_pipe,
                down_pipe,
                up_pipe,
                resolve_pipe,
                allocations: 0,
            })
        })();

        match built {
            Ok(s) => Ok(s),
            Err(e) => {
                for h in pipes.into_iter().rev() {
                    let _ = gpu.destroy_render_pipeline(h);
                }
                for h in shaders.into_iter().rev() {
                    let _ = gpu.destroy_shader(h);
                }
                for h in bgls.into_iter().rev() {
                    let _ = gpu.destroy_bind_group_layout(h);
                }
                for h in buffers.into_iter().rev() {
                    let _ = gpu.destroy_buffer(h);
                }
                for h in samplers.into_iter().rev() {
                    let _ = gpu.destroy_sampler(h);
                }
                Err(e)
            }
        }
    }

    /// Number of level-chain allocations performed so far (`1` across arbitrary steady-state camera scrolling).
    #[must_use]
    pub const fn allocations(&self) -> u64 {
        self.allocations
    }

    fn destroy_chain(chain: BloomChainGpu2d, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_bind_group(chain.resolve_bg);
        let _ = gpu.destroy_bind_group(chain.bright_bg);
        let _ = gpu.destroy_texture(chain.snapshot_tex);
        for lvl in chain.levels.into_iter().rev() {
            let _ = gpu.destroy_bind_group(lvl.up_bg);
            let _ = gpu.destroy_bind_group(lvl.down_bg);
            let _ = gpu.destroy_buffer(lvl.up_ubo);
            let _ = gpu.destroy_buffer(lvl.down_ubo);
            let _ = gpu.destroy_texture(lvl.texture);
        }
    }

    fn ensure_chain(
        &mut self,
        gpu: &mut GpuDevice,
        scene_size: [u32; 2],
        density: u32,
        levels: u32,
    ) -> Result<(), GpuError> {
        let spec = (scene_size, density, levels);
        if self.set.chain.as_ref().is_some_and(|c| c.spec == spec) {
            return Ok(());
        }
        let sizes = bloom_level_sizes_2d(scene_size, density, levels);
        let mut rb_tex = Vec::<TextureHandle>::new();
        let mut rb_buf = Vec::<BufferHandle>::new();
        let mut rb_bg = Vec::<BindGroupHandle>::new();

        let built = (|| -> Result<BloomChainGpu2d, GpuError> {
            let snapshot_tex = gpu.create_texture(&TextureDesc {
                label: "world_bloom_2d_scene_snapshot".to_owned(),
                width: scene_size[0].max(1),
                height: scene_size[1].max(1),
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            rb_tex.push(snapshot_tex);

            let mut gpu_levels = Vec::with_capacity(sizes.len());
            for (idx, &sz) in sizes.iter().enumerate() {
                let tex = gpu.create_texture(&TextureDesc {
                    label: format!("world_bloom_2d_L{idx}"),
                    width: sz[0].max(1),
                    height: sz[1].max(1),
                    format: TextureFormat::Rgba8Unorm,
                    usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED,
                    ..TextureDesc::default()
                })?;
                rb_tex.push(tex);
                let down_ubo = gpu.create_buffer(&BufferDesc {
                    label: format!("world_bloom_2d_L{idx}_down_ubo"),
                    size_bytes: u64::try_from(std::mem::size_of::<BloomUniform2d>()).unwrap_or(32),
                    usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                })?;
                rb_buf.push(down_ubo);
                let up_ubo = gpu.create_buffer(&BufferDesc {
                    label: format!("world_bloom_2d_L{idx}_up_ubo"),
                    size_bytes: u64::try_from(std::mem::size_of::<BloomUniform2d>()).unwrap_or(32),
                    usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
                })?;
                rb_buf.push(up_ubo);
                let down_bg = gpu.create_bind_group(&BindGroupDesc {
                    label: format!("world_bloom_2d_L{idx}_down_bg"),
                    layout: self.kawase_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: down_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(tex),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                    ],
                })?;
                rb_bg.push(down_bg);
                let up_bg = gpu.create_bind_group(&BindGroupDesc {
                    label: format!("world_bloom_2d_L{idx}_up_bg"),
                    layout: self.kawase_bgl,
                    entries: vec![
                        BindGroupEntry {
                            binding: 0,
                            resource: BindingResource::Buffer {
                                buffer: up_ubo,
                                offset: 0,
                                size: None,
                            },
                        },
                        BindGroupEntry {
                            binding: 1,
                            resource: BindingResource::Texture(tex),
                        },
                        BindGroupEntry {
                            binding: 2,
                            resource: BindingResource::Sampler(self.linear_sampler),
                        },
                    ],
                })?;
                rb_bg.push(up_bg);
                gpu_levels.push(BloomLevelGpu2d {
                    size: sz,
                    texture: tex,
                    down_ubo,
                    up_ubo,
                    down_bg,
                    up_bg,
                });
            }

            let bright_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "world_bloom_2d_bright_bg".to_owned(),
                layout: self.bright_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: self.set.bright_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(snapshot_tex),
                    },
                ],
            })?;
            rb_bg.push(bright_bg);

            let resolve_bg = gpu.create_bind_group(&BindGroupDesc {
                label: "world_bloom_2d_resolve_bg".to_owned(),
                layout: self.resolve_bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Buffer {
                            buffer: self.set.resolve_ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Texture(snapshot_tex),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::Texture(gpu_levels[0].texture),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::Sampler(self.linear_sampler),
                    },
                ],
            })?;
            rb_bg.push(resolve_bg);

            Ok(BloomChainGpu2d {
                spec,
                snapshot_tex,
                bright_bg,
                resolve_bg,
                levels: gpu_levels,
            })
        })();

        match built {
            Ok(new_chain) => {
                if let Some(old) = self.set.chain.replace(new_chain) {
                    Self::destroy_chain(old, gpu);
                }
                self.allocations = self.allocations.saturating_add(1);
                Ok(())
            }
            Err(e) => {
                for h in rb_bg.into_iter().rev() {
                    let _ = gpu.destroy_bind_group(h);
                }
                for h in rb_buf.into_iter().rev() {
                    let _ = gpu.destroy_buffer(h);
                }
                for h in rb_tex.into_iter().rev() {
                    let _ = gpu.destroy_texture(h);
                }
                Err(e)
            }
        }
    }

    /// Executes the world-anchored Dual-Filter Kawase bloom chain + resolve onto `target_tex`
    /// (`Rgba8Unorm`), returning the number of render passes recorded (`0` when inactive).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target_tex: TextureHandle,
        scene_size: [u32; 2],
        target_origin_texels: [i32; 2],
        density: u32,
        quality: LookQuality2d,
        settings: &BloomSettings2d,
    ) -> Result<u32, GpuError> {
        if scene_size[0] == 0 || scene_size[1] == 0 || !settings.is_active_for_quality(quality) {
            return Ok(0);
        }
        let cfg = settings.sanitized();
        let d = density.clamp(1, MAX_BLOOM_DENSITY_2D);
        let n = cfg.levels;
        // An open encoder that recorded with the current set gets to keep it.
        self.copies
            .claim(gpu, enc, &mut self.set, BloomSet2d::create)?;
        self.ensure_chain(gpu, scene_size, d, n)?;

        let anchor = bloom_anchor_2d(target_origin_texels, d, n);
        let chain = self.set.chain.as_ref().expect("bloom chain ensured");
        #[allow(clippy::cast_precision_loss)]
        let scene_sz_f = [scene_size[0] as f32, scene_size[1] as f32];
        let d_i32 = i32::try_from(d).unwrap_or(1);

        gpu.write_buffer(
            self.set.bright_ubo,
            0,
            bytemuck::bytes_of(&BloomUniform2d {
                anchor,
                density: d_i32,
                threshold: cfg.threshold,
                down_offset: cfg.down_offset,
                up_offset: cfg.up_offset,
                _pad: scene_sz_f,
            }),
        )?;

        for lvl in &chain.levels {
            #[allow(clippy::cast_precision_loss)]
            let src_sz_f = [lvl.size[0] as f32, lvl.size[1] as f32];
            let u = BloomUniform2d {
                anchor,
                density: d_i32,
                threshold: cfg.threshold,
                down_offset: cfg.down_offset,
                up_offset: cfg.up_offset,
                _pad: src_sz_f,
            };
            gpu.write_buffer(lvl.down_ubo, 0, bytemuck::bytes_of(&u))?;
            gpu.write_buffer(lvl.up_ubo, 0, bytemuck::bytes_of(&u))?;
        }

        let l0_sz = chain.levels[0].size;
        #[allow(clippy::cast_precision_loss)]
        let resolve_u = BloomResolveUniform2d {
            anchor_density_pad: [anchor[0], anchor[1], d_i32, 0],
            l0_size_intensity_pad: [l0_sz[0] as f32, l0_sz[1] as f32, cfg.intensity, 0.0],
        };
        gpu.write_buffer(self.set.resolve_ubo, 0, bytemuck::bytes_of(&resolve_u))?;

        enc.copy_texture_to_texture_mip(
            gpu,
            target_tex,
            0,
            chain.snapshot_tex,
            0,
            scene_size[0],
            scene_size[1],
        )?;

        let bright_pipe = self.bright_pipe;
        let down_pipe = self.down_pipe;
        let up_pipe = self.up_pipe;
        let resolve_pipe = self.resolve_pipe;
        let bright_bg = chain.bright_bg;
        let resolve_bg = chain.resolve_bg;

        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "world_bloom_2d_bright_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    chain.levels[0].texture,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(bright_pipe)?;
                rp.set_bind_group(0, bright_bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;

        let level_count = chain.levels.len();
        for i in 0..level_count - 1 {
            let dst_tex = chain.levels[i + 1].texture;
            let src_bg = chain.levels[i].down_bg;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "world_bloom_2d_down_pass".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        dst_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |rp| {
                    rp.set_pipeline(down_pipe)?;
                    rp.set_bind_group(0, src_bg)?;
                    rp.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        for i in (0..level_count - 1).rev() {
            let dst_tex = chain.levels[i].texture;
            let src_bg = chain.levels[i + 1].up_bg;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "world_bloom_2d_up_pass".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        dst_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |rp| {
                    rp.set_pipeline(up_pipe)?;
                    rp.set_bind_group(0, src_bg)?;
                    rp.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "world_bloom_2d_resolve_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: engine_gpu::ColorTarget::Texture(target_tex),
                    resolve_target: None,
                    load: LoadOp::Clear(ClearColor::BLACK),
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(resolve_pipe)?;
                rp.set_bind_group(0, resolve_bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;

        Ok(u32::try_from(2 * level_count).unwrap_or(0))
    }

    /// Builds the world-anchored Dual-Filter Kawase bloom pyramid from `scene_tex` (`Rgba8Unorm`)
    /// into internal `L0` without resolving over `scene_tex`, returning
    /// `Some(`[`BloomGlowPrepared2d`]`)` for fused native-resolution
    /// [`crate::PostResolve2dPass`] consumption (`engine_render::look_passes::LookPasses` parity).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_glow(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        scene_tex: TextureHandle,
        scene_size: [u32; 2],
        target_origin_texels: [i64; 2],
        density: u32,
        quality: LookQuality2d,
        settings: &BloomSettings2d,
    ) -> Result<Option<BloomGlowPrepared2d>, GpuError> {
        if scene_size[0] == 0 || scene_size[1] == 0 || !settings.is_active_for_quality(quality) {
            return Ok(None);
        }
        let cfg = settings.sanitized();
        let d = density.clamp(1, MAX_BLOOM_DENSITY_2D);
        let n = cfg.levels;
        // An open encoder that recorded with the current set gets to keep it.
        self.copies
            .claim(gpu, enc, &mut self.set, BloomSet2d::create)?;
        self.ensure_chain(gpu, scene_size, d, n)?;

        let anchor = bloom_anchor_i64_2d(target_origin_texels, d, n);
        let chain = self.set.chain.as_ref().expect("bloom chain ensured");
        #[allow(clippy::cast_precision_loss)]
        let scene_sz_f = [scene_size[0] as f32, scene_size[1] as f32];
        let d_i32 = i32::try_from(d).unwrap_or(1);

        gpu.write_buffer(
            self.set.bright_ubo,
            0,
            bytemuck::bytes_of(&BloomUniform2d {
                anchor,
                density: d_i32,
                threshold: cfg.threshold,
                down_offset: cfg.down_offset,
                up_offset: cfg.up_offset,
                _pad: scene_sz_f,
            }),
        )?;

        for lvl in &chain.levels {
            #[allow(clippy::cast_precision_loss)]
            let src_sz_f = [lvl.size[0] as f32, lvl.size[1] as f32];
            let u = BloomUniform2d {
                anchor,
                density: d_i32,
                threshold: cfg.threshold,
                down_offset: cfg.down_offset,
                up_offset: cfg.up_offset,
                _pad: src_sz_f,
            };
            gpu.write_buffer(lvl.down_ubo, 0, bytemuck::bytes_of(&u))?;
            gpu.write_buffer(lvl.up_ubo, 0, bytemuck::bytes_of(&u))?;
        }

        enc.copy_texture_to_texture_mip(
            gpu,
            scene_tex,
            0,
            chain.snapshot_tex,
            0,
            scene_size[0],
            scene_size[1],
        )?;

        let bright_pipe = self.bright_pipe;
        let down_pipe = self.down_pipe;
        let up_pipe = self.up_pipe;
        let bright_bg = chain.bright_bg;
        let l0_tex = chain.levels[0].texture;
        let l0_sz = chain.levels[0].size;

        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "world_bloom_2d_bright_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(l0_tex, ClearColor::BLACK)],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(bright_pipe)?;
                rp.set_bind_group(0, bright_bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;

        let level_count = chain.levels.len();
        for i in 0..level_count - 1 {
            let dst_tex = chain.levels[i + 1].texture;
            let src_bg = chain.levels[i].down_bg;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "world_bloom_2d_down_pass".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        dst_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |rp| {
                    rp.set_pipeline(down_pipe)?;
                    rp.set_bind_group(0, src_bg)?;
                    rp.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        for i in (0..level_count - 1).rev() {
            let dst_tex = chain.levels[i].texture;
            let src_bg = chain.levels[i + 1].up_bg;
            enc.render_pass(
                gpu,
                None,
                &RenderPassDesc {
                    label: "world_bloom_2d_up_pass".to_owned(),
                    color_attachments: vec![ColorAttachment::clear_texture(
                        dst_tex,
                        ClearColor::BLACK,
                    )],
                    depth_attachment: None,
                },
                |rp| {
                    rp.set_pipeline(up_pipe)?;
                    rp.set_bind_group(0, src_bg)?;
                    rp.draw(0..3, 0..1);
                    Ok(())
                },
            )?;
        }

        Ok(Some(BloomGlowPrepared2d {
            l0_texture: l0_tex,
            l0_size: l0_sz,
            anchor,
            levels: n,
        }))
    }

    /// Releases all GPU resources owned by this bloom pass.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        self.copies.destroy(gpu);
        self.set.destroy(gpu);
        let _ = gpu.destroy_render_pipeline(self.resolve_pipe);
        let _ = gpu.destroy_render_pipeline(self.up_pipe);
        let _ = gpu.destroy_render_pipeline(self.down_pipe);
        let _ = gpu.destroy_render_pipeline(self.bright_pipe);
        let _ = gpu.destroy_shader(self.resolve_shader);
        let _ = gpu.destroy_shader(self.kawase_shader);
        let _ = gpu.destroy_shader(self.bright_shader);
        let _ = gpu.destroy_bind_group_layout(self.resolve_bgl);
        let _ = gpu.destroy_bind_group_layout(self.kawase_bgl);
        let _ = gpu.destroy_bind_group_layout(self.bright_bgl);
        let _ = gpu.destroy_sampler(self.linear_sampler);
        Ok(())
    }
}

/// `f64` world-space (`+100 km`-safe) foot-anchored 2D contact shadow ellipse projected into
/// normalized active-aperture [`PostContact2d`] coordinates at `RenderPhase2d::PostContactShadows`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostContactWorld2d {
    /// `f64` world-space foot center `[x, y]` in world pixels.
    pub foot_world_px: [f64; 2],
    /// Semi-axes `[rx, ry]` in logical world pixels (`> 0`).
    pub radius_world_px: [f32; 2],
}

impl PostContactWorld2d {
    /// Projects this world-space ellipse into normalized active-aperture [`PostContact2d`]
    /// coordinates given `camera_origin_world_px` (`f64` top-left of the active logical viewport)
    /// and `logical_view_size_px` (`[width, height]` in world pixels), returning `None` when
    /// non-finite, non-positive, or completely outside a conservative `[-1, 2]²` culling margin.
    #[must_use]
    pub fn project_to_aperture(
        &self,
        camera_origin_world_px: [f64; 2],
        logical_view_size_px: [f64; 2],
    ) -> Option<PostContact2d> {
        if !self.foot_world_px[0].is_finite()
            || !self.foot_world_px[1].is_finite()
            || !self.radius_world_px[0].is_finite()
            || !self.radius_world_px[1].is_finite()
            || self.radius_world_px[0].min(self.radius_world_px[1]) <= 0.0
            || !camera_origin_world_px[0].is_finite()
            || !camera_origin_world_px[1].is_finite()
            || !logical_view_size_px[0].is_finite()
            || !logical_view_size_px[1].is_finite()
            || logical_view_size_px[0] <= 0.0
            || logical_view_size_px[1] <= 0.0
        {
            return None;
        }
        let u = (self.foot_world_px[0] - camera_origin_world_px[0]) / logical_view_size_px[0];
        let v = (self.foot_world_px[1] - camera_origin_world_px[1]) / logical_view_size_px[1];
        let rx = f64::from(self.radius_world_px[0]) / logical_view_size_px[0];
        let ry = f64::from(self.radius_world_px[1]) / logical_view_size_px[1];
        if !u.is_finite() || !v.is_finite() || !rx.is_finite() || !ry.is_finite() {
            return None;
        }
        if u + rx < 0.0 || u - rx > 1.0 || v + ry < 0.0 || v - ry > 1.0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)]
        let c = PostContact2d {
            center: [u as f32, v as f32],
            radius: [rx as f32, ry as f32],
        };
        c.is_valid().then_some(c)
    }
}

/// One normalized-aperture 2D contact shadow ellipse (`engine_render::post_registry::PostContact` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PostContact2d {
    /// Ellipse center `(u, v)` in normalized active-aperture coordinates (`[0, 1]²`, top-left origin).
    pub center: [f32; 2],
    /// Ellipse semi-axes `(rx, ry)` in normalized active-aperture coordinates (`> 0`).
    pub radius: [f32; 2],
}

impl PostContact2d {
    /// Returns `true` when both `center` and `radius` are finite and `min(rx, ry) > 0.0`.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.center[0].is_finite()
            && self.center[1].is_finite()
            && self.radius[0].is_finite()
            && self.radius[1].is_finite()
            && self.radius[0].min(self.radius[1]) > 0.0
    }
}

/// Screen-Y ground-plane Depth-of-Field settings (`engine_render::post_registry::GroundFocus` parity).
///
/// Pixels inside `[center_y - half_width, center_y + half_width]` remain `0-LSB` untouched; pixels
/// outside blur with a dilated `3×3` box kernel up to `min(max_radius_px, 32.0)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GroundFocus2d {
    /// Normalized screen-Y focus band center (`0.0..=1.0`, top-left origin).
    pub center_y: f32,
    /// Normalized half-width of the razor-sharp focus band (`0.0..=1.0`).
    pub half_width: f32,
    /// Maximum dilation radius in pixels at maximal out-of-band distance (`<= 32.0`).
    pub max_radius_px: f32,
}

impl GroundFocus2d {
    /// Returns `true` when all fields are finite and `max_radius_px > 0.0`.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.center_y.is_finite()
            && self.half_width.is_finite()
            && self.max_radius_px.is_finite()
            && self.max_radius_px > 0.0
    }
}

/// Native 2D post screen effects (`PostContactShadows` + `PostDepthOfField`; `engine_render::post_registry::PostEffects` parity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PostEffects2d {
    /// Up to [`MAX_POST_CONTACTS_2D`] normalized-aperture contact shadow ellipses.
    pub contacts: Vec<PostContact2d>,
    /// Artist sRGB contact-darkening color + max opacity `[r, g, b, a]` (default `[0, 0, 0, 0.35]`).
    pub contact_color: [f32; 4],
    /// Optional 2D ground-plane screen-Y Depth-of-Field band.
    pub focus: Option<GroundFocus2d>,
}

impl Default for PostEffects2d {
    fn default() -> Self {
        Self {
            contacts: Vec::new(),
            contact_color: [0.0, 0.0, 0.0, 0.35],
            focus: None,
        }
    }
}

impl PostEffects2d {
    /// Returns `true` when `contact_color[3] > 0.0` and at least one valid [`PostContact2d`] is present.
    #[must_use]
    pub fn has_contacts(&self) -> bool {
        self.contact_color[3].is_finite()
            && self.contact_color[3] > 0.0
            && self.contacts.iter().any(PostContact2d::is_valid)
    }

    /// Returns the active [`GroundFocus2d`], if valid and `max_radius_px > 0.0`.
    #[must_use]
    pub fn active_focus(&self) -> Option<GroundFocus2d> {
        self.focus.filter(GroundFocus2d::is_active)
    }

    /// Returns `true` when either contact shadows or ground-focus DoF is active.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.has_contacts() || self.active_focus().is_some()
    }
}

fn clip_aperture_rect_2d(size: [u32; 2], rect: [u32; 4]) -> Option<[u32; 4]> {
    if size[0] == 0 || size[1] == 0 {
        return None;
    }
    let x0 = rect[0].min(size[0]);
    let y0 = rect[1].min(size[1]);
    let x1 = rect[0].saturating_add(rect[2]).min(size[0]);
    let y1 = rect[1].saturating_add(rect[3]).min(size[1]);
    let w = x1.saturating_sub(x0);
    let h = y1.saturating_sub(y0);
    (w > 0 && h > 0).then_some([x0, y0, w, h])
}

/// CPU reference mirror of `PostContactShadows` (`mode == 3u` in `screen_effects.wgsl`).
pub fn post_contact_shadows_cpu_2d(
    rgba8: &mut [u8],
    size: [u32; 2],
    rect: [u32; 4],
    contacts: &[PostContact2d],
    contact_color: [f32; 4],
) {
    let Some([rx, ry, rw, rh]) = clip_aperture_rect_2d(size, rect) else {
        return;
    };
    let Some(req_u64) = u64::from(size[0])
        .checked_mul(u64::from(size[1]))
        .and_then(|px| px.checked_mul(4))
    else {
        return;
    };
    let Ok(req) = usize::try_from(req_u64) else {
        return;
    };
    if rgba8.len() < req || !contact_color[3].is_finite() || contact_color[3] <= 0.0 {
        return;
    }
    let valid: Vec<PostContact2d> = contacts
        .iter()
        .copied()
        .filter(PostContact2d::is_valid)
        .take(MAX_POST_CONTACTS_2D)
        .collect();
    if valid.is_empty() {
        return;
    }
    let clean_col = contact_color.map(|c| {
        if c.is_finite() {
            c.clamp(0.0, 1.0)
        } else {
            0.0
        }
    });
    #[allow(clippy::cast_precision_loss)]
    let (rx_f, ry_f, rw_f, rh_f) = (rx as f32, ry as f32, rw as f32, rh as f32);

    for py in ry..(ry + rh) {
        #[allow(clippy::cast_precision_loss)]
        let uvy = (py as f32 + 0.5 - ry_f) / rh_f;
        for px in rx..(rx + rw) {
            #[allow(clippy::cast_precision_loss)]
            let uvx = (px as f32 + 0.5 - rx_f) / rw_f;
            let mut shadow = 0.0_f32;
            for e in &valid {
                let dx = (uvx - e.center[0]) / e.radius[0].max(1e-6);
                let dy = (uvy - e.center[1]) / e.radius[1].max(1e-6);
                let d2 = dx * dx + dy * dy;
                if d2.is_finite() {
                    shadow = shadow.max((1.0 - d2).max(0.0));
                }
            }
            let t = (shadow * clean_col[3]).clamp(0.0, 1.0);
            let idx = usize::try_from((u64::from(py) * u64::from(size[0]) + u64::from(px)) * 4)
                .unwrap_or(0);
            for k in 0..3 {
                let src = f32::from(rgba8[idx + k]) / 255.0;
                let mixed = (src + (clean_col[k] - src) * t).clamp(0.0, 1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let byte = (mixed * 255.0 + 0.5) as u8;
                rgba8[idx + k] = byte;
            }
        }
    }
}

/// CPU reference mirror of `PostDepthOfField` (`GroundFocus`, `mode == 4u` in `screen_effects.wgsl`).
pub fn post_ground_focus_dof_cpu_2d(
    rgba8: &mut [u8],
    size: [u32; 2],
    rect: [u32; 4],
    focus: GroundFocus2d,
) {
    let Some([rx, ry, rw, rh]) = clip_aperture_rect_2d(size, rect) else {
        return;
    };
    if !focus.is_active() {
        return;
    }
    let Some(req_u64) = u64::from(size[0])
        .checked_mul(u64::from(size[1]))
        .and_then(|px| px.checked_mul(4))
    else {
        return;
    };
    let Ok(req) = usize::try_from(req_u64) else {
        return;
    };
    if rgba8.len() < req {
        return;
    }
    let cy = focus.center_y.clamp(0.0, 1.0);
    let hw = focus.half_width.clamp(0.0, 1.0);
    let max_r = focus.max_radius_px.min(32.0);
    let snap = rgba8[..req].to_vec();

    let lo_x = i64::from(rx);
    let lo_y = i64::from(ry);
    let hi_x = i64::from(rx + rw - 1);
    let hi_y = i64::from(ry + rh - 1);
    #[allow(clippy::cast_precision_loss)]
    let (ry_f, rh_f) = (ry as f32, rh as f32);

    for py in ry..(ry + rh) {
        #[allow(clippy::cast_precision_loss)]
        let uvy = (py as f32 + 0.5 - ry_f) / rh_f;
        let band_dist = ((uvy - cy).abs() - hw).clamp(0.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let radius = i64::from((max_r * band_dist).round_ties_even() as i32);
        if radius <= 0 {
            continue;
        }
        for px in rx..(rx + rw) {
            let mut sum = [0.0_f32; 4];
            for dy in -1_i64..=1 {
                let sy =
                    u32::try_from((i64::from(py) + dy * radius).clamp(lo_y, hi_y)).unwrap_or(0);
                for dx in -1_i64..=1 {
                    let sx =
                        u32::try_from((i64::from(px) + dx * radius).clamp(lo_x, hi_x)).unwrap_or(0);
                    let s_idx =
                        usize::try_from((u64::from(sy) * u64::from(size[0]) + u64::from(sx)) * 4)
                            .unwrap_or(0);
                    for k in 0..4 {
                        sum[k] += f32::from(snap[s_idx + k]) / 255.0;
                    }
                }
            }
            let d_idx = usize::try_from((u64::from(py) * u64::from(size[0]) + u64::from(px)) * 4)
                .unwrap_or(0);
            for k in 0..4 {
                let avg = (sum[k] / 9.0).clamp(0.0, 1.0);
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let byte = (avg * 255.0 + 0.5) as u8;
                rgba8[d_idx + k] = byte;
            }
        }
    }
}

/// `struct ScreenEffectUniform2d` (`560` bytes `#[repr(C)]`, matching `engine_render::post_registry::Uniform`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct ScreenEffectUniform2d {
    /// RGBA color + opacity (`[r, g, b, a]`).
    pub color: [f32; 4],
    /// `[mode, param_y, param_z, param_w]`.
    pub values: [f32; 4],
    /// Active aperture `[x, y, width, height]` in target pixels.
    pub rect: [f32; 4],
    /// Up to 32 normalized-aperture ellipses `[cx, cy, rx, ry]`.
    pub ellipses: [[f32; 4]; MAX_POST_CONTACTS_2D],
}

const _: () = {
    assert!(std::mem::size_of::<ScreenEffectUniform2d>() == 560);
};

/// Portable 2D post screen-effects shader (`PostContactShadows` mode `3` & `PostDepthOfField`
/// `GroundFocus` mode `4`, `ShaderTier::WebGl2Compat` GLSL ES 3.00 clean).
pub const SCREEN_EFFECTS_2D_WGSL: &str = r#"
struct ScreenEffectUniform2d {
    color: vec4<f32>,
    values: vec4<f32>,
    rect: vec4<f32>,
    ellipses: array<vec4<f32>, 32>,
};

@group(0) @binding(0) var input_color: texture_2d<f32>;
@group(0) @binding(1) var<uniform> effect: ScreenEffectUniform2d;

struct VsOut {
    @builtin(position) clip_position: vec4<f32>,
};

@vertex
fn vs_screen_effect(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: VsOut;
    out.clip_position = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn source_pixel(pixel: vec2<i32>) -> vec4<f32> {
    let lo = vec2<i32>(i32(effect.rect.x), i32(effect.rect.y));
    let hi = max(lo + vec2<i32>(i32(effect.rect.z), i32(effect.rect.w)) - vec2<i32>(1, 1), lo);
    return textureLoad(input_color, clamp(pixel, lo, hi), 0);
}

@fragment
fn fs_screen_effect(in: VsOut) -> @location(0) vec4<f32> {
    let pixel = vec2<i32>(floor(in.clip_position.xy));
    let rect_size = max(effect.rect.zw, vec2<f32>(1.0, 1.0));
    let uv = (vec2<f32>(pixel) + vec2<f32>(0.5, 0.5) - effect.rect.xy) / rect_size;
    let original = source_pixel(pixel);
    let mode = u32(effect.values.x + 0.5);
    let strength = effect.values.y;
    if (mode == 3u) {
        let count = min(u32(effect.values.z + 0.5), 32u);
        var shadow: f32 = 0.0;
        for (var j: u32 = 0u; j < 32u; j = j + 1u) {
            if (j < count) {
                let e = effect.ellipses[j];
                let d = (uv - e.xy) / max(e.zw, vec2<f32>(1e-6, 1e-6));
                shadow = max(shadow, max(1.0 - dot(d, d), 0.0));
            }
        }
        let amount = clamp(shadow * strength * effect.color.a, 0.0, 1.0);
        return vec4<f32>(mix(original.rgb, effect.color.rgb, amount), original.a);
    }
    if (mode == 4u) {
        let band_dist = clamp(abs(uv.y - strength) - effect.values.z, 0.0, 1.0);
        let radius = i32(round(effect.values.w * band_dist));
        if (radius <= 0) {
            return original;
        }
        var blur = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                blur = blur + source_pixel(pixel + vec2<i32>(dx, dy) * radius);
            }
        }
        return blur / 9.0;
    }
    let amount = clamp(strength * effect.color.a, 0.0, 1.0);
    return vec4<f32>(mix(original.rgb, effect.color.rgb, amount), original.a);
}
"#;

#[derive(Debug)]
struct ScreenEffectSlot2d {
    size: [u32; 2],
    snapshot_tex: TextureHandle,
    ubo: BufferHandle,
    bg: BindGroupHandle,
}

/// Lazy GPU executor for 2D `PostContactShadows` and `PostDepthOfField` (`GroundFocus2d`).
#[derive(Debug)]
pub struct PostScreenEffects2dPass {
    bgl: BindGroupLayoutHandle,
    shader: ShaderHandle,
    pipe: RenderPipelineHandle,
    contact_slot: EffectSlotSet2d,
    /// Copies of `contact_slot` for draws that overlap an open encoder's.
    contact_copies: EncodeCopies<EffectSlotSet2d>,
    dof_slot: EffectSlotSet2d,
    /// Copies of `dof_slot` for draws that overlap an open encoder's.
    dof_copies: EncodeCopies<EffectSlotSet2d>,
}

/// One stage's snapshot, uniform and bind group, made on first use at the target's size.
#[derive(Debug, Default)]
struct EffectSlotSet2d(Option<ScreenEffectSlot2d>);

impl EncodeSet for EffectSlotSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        if let Some(slot) = self.0 {
            PostScreenEffects2dPass::destroy_slot(slot, gpu);
        }
    }
}

impl PostScreenEffects2dPass {
    /// Initializes the `SCREEN_EFFECTS_2D_WGSL` pipeline (per-stage scratch snapshots remain lazy).
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "post_screen_effects_2d_bgl".to_owned(),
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
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                },
            ],
        })?;
        let shader = match gpu.create_shader(&ShaderDesc {
            label: "post_screen_effects_2d_wgsl".to_owned(),
            wgsl: SCREEN_EFFECTS_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(e) => {
                let _ = gpu.destroy_bind_group_layout(bgl);
                return Err(e);
            }
        };
        let pipe = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "post_screen_effects_2d_pipe".to_owned(),
            shader,
            vertex_entry: "vs_screen_effect".to_owned(),
            fragment_entry: Some("fs_screen_effect".to_owned()),
            bind_group_layouts: vec![bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(e) => {
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                return Err(e);
            }
        };
        Ok(Self {
            bgl,
            shader,
            pipe,
            contact_slot: EffectSlotSet2d::default(),
            contact_copies: EncodeCopies::default(),
            dof_slot: EffectSlotSet2d::default(),
            dof_copies: EncodeCopies::default(),
        })
    }

    fn destroy_slot(slot: ScreenEffectSlot2d, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_bind_group(slot.bg);
        let _ = gpu.destroy_buffer(slot.ubo);
        let _ = gpu.destroy_texture(slot.snapshot_tex);
    }

    fn ensure_slot<'a>(
        bgl: BindGroupLayoutHandle,
        slot: &'a mut Option<ScreenEffectSlot2d>,
        gpu: &mut GpuDevice,
        label: &str,
        size: [u32; 2],
    ) -> Result<&'a ScreenEffectSlot2d, GpuError> {
        if slot.as_ref().is_none_or(|s| s.size != size) {
            let snap = gpu.create_texture(&TextureDesc {
                label: format!("{label}_snapshot"),
                width: size[0].max(1),
                height: size[1].max(1),
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            let ubo = match gpu.create_buffer(&BufferDesc {
                label: format!("{label}_ubo"),
                size_bytes: u64::try_from(std::mem::size_of::<ScreenEffectUniform2d>())
                    .unwrap_or(560),
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            }) {
                Ok(b) => b,
                Err(e) => {
                    let _ = gpu.destroy_texture(snap);
                    return Err(e);
                }
            };
            let bg = match gpu.create_bind_group(&BindGroupDesc {
                label: format!("{label}_bg"),
                layout: bgl,
                entries: vec![
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::Texture(snap),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::Buffer {
                            buffer: ubo,
                            offset: 0,
                            size: None,
                        },
                    },
                ],
            }) {
                Ok(bg) => bg,
                Err(e) => {
                    let _ = gpu.destroy_buffer(ubo);
                    let _ = gpu.destroy_texture(snap);
                    return Err(e);
                }
            };
            if let Some(old) = slot.replace(ScreenEffectSlot2d {
                size,
                snapshot_tex: snap,
                ubo,
                bg,
            }) {
                Self::destroy_slot(old, gpu);
            }
        }
        Ok(slot.as_ref().expect("slot ensured"))
    }

    /// Encodes `RenderPhase2d::PostContactShadows` (`contacts` + `contact_color`) onto `target_tex`
    /// inside `aperture_rect_px` without running `GroundFocus2d` (`Ok(true)` iff drawn).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_contacts(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target_tex: TextureHandle,
        target_size: [u32; 2],
        aperture_rect_px: [u32; 4],
        contacts: &[PostContact2d],
        contact_color: [f32; 4],
    ) -> Result<bool, GpuError> {
        let Some([rx, ry, rw, rh]) = clip_aperture_rect_2d(target_size, aperture_rect_px) else {
            return Ok(false);
        };
        if !contact_color[3].is_finite()
            || contact_color[3] <= 0.0
            || !contacts.iter().any(PostContact2d::is_valid)
        {
            return Ok(false);
        }
        #[allow(clippy::cast_precision_loss)]
        let rect_f = [rx as f32, ry as f32, rw as f32, rh as f32];
        let pipe = self.pipe;
        let bgl = self.bgl;
        // An open encoder that recorded with the current slot gets to keep it.
        self.contact_copies
            .claim(gpu, enc, &mut self.contact_slot, |_| {
                Ok(EffectSlotSet2d::default())
            })?;
        let slot = Self::ensure_slot(
            bgl,
            &mut self.contact_slot.0,
            gpu,
            "post_contact_shadows_2d",
            target_size,
        )?;
        let mut u = ScreenEffectUniform2d::zeroed();
        u.color = contact_color.map(|c| {
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            }
        });
        u.rect = rect_f;
        let mut count = 0u32;
        for (dst, c) in u
            .ellipses
            .iter_mut()
            .zip(contacts.iter().copied().filter(PostContact2d::is_valid))
        {
            *dst = [c.center[0], c.center[1], c.radius[0], c.radius[1]];
            count += 1;
        }
        #[allow(clippy::cast_precision_loss)]
        {
            u.values = [3.0, 1.0, count as f32, 0.0];
        }
        gpu.write_buffer(slot.ubo, 0, bytemuck::bytes_of(&u))?;
        enc.copy_texture_to_texture_mip(
            gpu,
            target_tex,
            0,
            slot.snapshot_tex,
            0,
            target_size[0],
            target_size[1],
        )?;
        let bg = slot.bg;
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "post_contact_shadows_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: engine_gpu::ColorTarget::Texture(target_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.set_scissor_rect(rx, ry, rw, rh);
                rp.set_bind_group(0, bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;
        Ok(true)
    }

    /// Encodes `RenderPhase2d::PostDepthOfField` (`GroundFocus2d`) onto `target_tex` inside
    /// `aperture_rect_px` (`Ok(true)` iff drawn).
    pub fn encode_ground_focus_dof(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target_tex: TextureHandle,
        target_size: [u32; 2],
        aperture_rect_px: [u32; 4],
        focus: GroundFocus2d,
    ) -> Result<bool, GpuError> {
        let Some([rx, ry, rw, rh]) = clip_aperture_rect_2d(target_size, aperture_rect_px) else {
            return Ok(false);
        };
        if !focus.is_active() {
            return Ok(false);
        }
        #[allow(clippy::cast_precision_loss)]
        let rect_f = [rx as f32, ry as f32, rw as f32, rh as f32];
        let pipe = self.pipe;
        let bgl = self.bgl;
        // An open encoder that recorded with the current slot gets to keep it.
        self.dof_copies.claim(gpu, enc, &mut self.dof_slot, |_| {
            Ok(EffectSlotSet2d::default())
        })?;
        let slot = Self::ensure_slot(
            bgl,
            &mut self.dof_slot.0,
            gpu,
            "post_ground_focus_dof_2d",
            target_size,
        )?;
        let mut u = ScreenEffectUniform2d::zeroed();
        u.rect = rect_f;
        u.values = [
            4.0,
            focus.center_y.clamp(0.0, 1.0),
            focus.half_width.clamp(0.0, 1.0),
            focus.max_radius_px.min(32.0),
        ];
        gpu.write_buffer(slot.ubo, 0, bytemuck::bytes_of(&u))?;
        enc.copy_texture_to_texture_mip(
            gpu,
            target_tex,
            0,
            slot.snapshot_tex,
            0,
            target_size[0],
            target_size[1],
        )?;
        let bg = slot.bg;
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "post_ground_focus_dof_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: engine_gpu::ColorTarget::Texture(target_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.set_scissor_rect(rx, ry, rw, rh);
                rp.set_bind_group(0, bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;
        Ok(true)
    }

    /// Applies `PostContactShadows` (followed by `PostDepthOfField` `GroundFocus2d` in phase order)
    /// onto `target_tex` inside `aperture_rect_px`, returning the number of passes drawn (`0..=2`).
    pub fn apply(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target_tex: TextureHandle,
        target_size: [u32; 2],
        aperture_rect_px: [u32; 4],
        effects: &PostEffects2d,
    ) -> Result<u32, GpuError> {
        let mut draws = 0u32;
        if self.encode_contacts(
            gpu,
            enc,
            target_tex,
            target_size,
            aperture_rect_px,
            &effects.contacts,
            effects.contact_color,
        )? {
            draws += 1;
        }
        if let Some(f) = effects.active_focus()
            && self.encode_ground_focus_dof(
                gpu,
                enc,
                target_tex,
                target_size,
                aperture_rect_px,
                f,
            )?
        {
            draws += 1;
        }
        Ok(draws)
    }

    /// Releases all GPU resources owned by this screen-effects pass.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        self.contact_copies.destroy(gpu);
        std::mem::take(&mut self.contact_slot).destroy(gpu);
        self.dof_copies.destroy(gpu);
        std::mem::take(&mut self.dof_slot).destroy(gpu);
        let _ = gpu.destroy_render_pipeline(self.pipe);
        let _ = gpu.destroy_shader(self.shader);
        let _ = gpu.destroy_bind_group_layout(self.bgl);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;

    #[test]
    fn bloom_uniform_and_level_anchor_contracts_match_origin_main() {
        assert_eq!(size_of::<BloomUniform2d>(), 32);
        assert_eq!(offset_of!(BloomUniform2d, anchor), 0);
        assert_eq!(offset_of!(BloomUniform2d, density), 8);
        assert_eq!(offset_of!(BloomUniform2d, threshold), 12);
        assert_eq!(offset_of!(BloomUniform2d, down_offset), 16);
        assert_eq!(offset_of!(BloomUniform2d, up_offset), 20);

        assert_eq!(
            bloom_level_sizes_2d([642, 362], 1, 3),
            vec![[646, 366], [323, 183], [162, 92]]
        );
        assert_eq!(
            bloom_level_sizes_2d([1282, 722], 2, 3),
            vec![[645, 365], [323, 183], [162, 92]]
        );

        assert_eq!(bloom_anchor_2d([-1, -1], 1, 3), [3, 3]);
        assert_eq!(bloom_anchor_2d([5, 6], 1, 3), [1, 2]);
        assert_eq!(bloom_anchor_2d([-1, -1], 2, 3), [7, 7]);
        // Overflow safety on i32::MIN:
        let min_anchor = bloom_anchor_2d([i32::MIN, i32::MIN], 2, 6);
        assert!(min_anchor[0] >= 0 && min_anchor[1] >= 0);
    }

    #[test]
    fn kawase_impulse_energy_sigma_gaussian_fit_and_world_scroll_invariance() {
        // 1. Unit impulse at center `(32, 32)` on a `64x64` scene at defaults
        //    `(density=1, levels=3, down_offset=2.0, up_offset=0.5625)`:
        let scene_sz = [64u32, 64u32];
        let cfg = BloomSettings2d::default();
        let sizes = bloom_level_sizes_2d(scene_sz, 1, cfg.levels);
        let anchor = bloom_anchor_2d([0, 0], 1, cfg.levels);
        let l0 = bloom_bright_cpu_2d(sizes[0], 1, anchor, 0.5, |t| {
            if t == [32, 32] {
                Some([1.0, 1.0, 1.0])
            } else if t[0] >= 0 && t[1] >= 0 && t[0] < 64 && t[1] < 64 {
                Some([0.0, 0.0, 0.0])
            } else {
                None
            }
        });
        let blurred = bloom_blur_cpu_2d(&l0, &sizes, cfg.down_offset, cfg.up_offset, false);
        let l0_w = sizes[0][0];
        let l0_h = sizes[0][1];

        let mut mass = 0.0_f64;
        let mut var_x = 0.0_f64;
        let mut max_support_r = 0_i32;
        for y in 0..l0_h {
            for x in 0..l0_w {
                let idx = usize::try_from(u64::from(y) * u64::from(l0_w) + u64::from(x)).unwrap();
                let v = f64::from(blurred[idx][0]);
                mass += v;
                let dx = i32::try_from(x).unwrap() - 32;
                let dy = i32::try_from(y).unwrap() - 32;
                var_x += v * f64::from(dx * dx);
                if v > 1e-4 {
                    max_support_r = max_support_r.max(dx.abs().max(dy.abs()));
                }
            }
        }
        assert!(
            (mass - 1.0).abs() < 1e-3,
            "Dual-Filter Kawase unit impulse must conserve energy (1.0 ± 1e-3), got {mass}"
        );
        let sigma = (var_x / mass).sqrt();
        assert!(
            (4.70..=4.90).contains(&sigma),
            "default Kawase 3-level sigma must sit near ~4.80 px, got {sigma}"
        );
        assert!(
            max_support_r <= 18,
            "default Kawase 3-level support radius must be <= 18 px, got {max_support_r}"
        );

        // 2. World-anchored scroll invariance: a bright world pixel at `(100, 90)` scrolled across
        //    prime camera origins `[68, 58]` vs `[71, 61]` vs `[-13, -7]` (when in view) produces
        //    identical glow at `(100 - origin)` to `<= 1e-5`!
        let eval_world_glow = |origin: [i32; 2]| -> f32 {
            let anc = bloom_anchor_2d(origin, 1, cfg.levels);
            let b0 = bloom_bright_cpu_2d(sizes[0], 1, anc, cfg.threshold, |t| {
                if t[0] < 0 || t[1] < 0 || t[0] >= 64 || t[1] >= 64 {
                    return None;
                }
                let world = [origin[0] + t[0], origin[1] + t[1]];
                if world == [100, 90] {
                    Some([1.0, 1.0, 1.0])
                } else {
                    Some([0.0, 0.0, 0.0])
                }
            });
            let bl = bloom_blur_cpu_2d(&b0, &sizes, cfg.down_offset, cfg.up_offset, false);
            // Sample 2 world pixels to the right of the bright texel (`world = (102, 90)`):
            let p = [102 - origin[0], 90 - origin[1]];
            let lx = f32::from(i16::try_from(p[0]).unwrap())
                + 0.5
                + f32::from(i16::try_from(anc[0]).unwrap());
            let ly = f32::from(i16::try_from(p[1]).unwrap())
                + 0.5
                + f32::from(i16::try_from(anc[1]).unwrap());
            bloom_sample_cpu_2d(&bl, sizes[0], [lx, ly])[0]
        };
        let g_a = eval_world_glow([68, 58]);
        let g_b = eval_world_glow([71, 61]);
        let g_c = eval_world_glow([73, 55]);
        assert!(
            (g_a - g_b).abs() <= 1e-5 && (g_a - g_c).abs() <= 1e-5,
            "world-anchored bloom must not shimmer across camera scroll origins: {g_a}, {g_b}, {g_c}"
        );
    }

    #[test]
    fn post_contact_shadows_and_ground_focus_dof_cpu_invariants() {
        let mut img = vec![200u8; 32 * 32 * 4];
        // Stamp a sharp bright feature inside focus band (`y = 16`, `uv.y = 0.515`) and out of band (`y = 2`).
        for x in 14..18 {
            let in_band = (16 * 32 + x) * 4;
            img[in_band..in_band + 4].copy_from_slice(&[255, 20, 20, 255]);
            let out_band = (2 * 32 + x) * 4;
            img[out_band..out_band + 4].copy_from_slice(&[255, 20, 20, 255]);
        }
        let before = img.clone();
        post_ground_focus_dof_cpu_2d(
            &mut img,
            [32, 32],
            [0, 0, 32, 32],
            GroundFocus2d {
                center_y: 0.5,
                half_width: 0.15,
                max_radius_px: 6.0,
            },
        );
        // Inside focus band (`y = 16`) must be 0-LSB identical!
        assert_eq!(
            &img[16 * 32 * 4..17 * 32 * 4],
            &before[16 * 32 * 4..17 * 32 * 4]
        );
        // Far outside focus band (`y = 2`) must blur!
        assert_ne!(
            &img[2 * 32 * 4..3 * 32 * 4],
            &before[2 * 32 * 4..3 * 32 * 4]
        );

        // Contact shadow darkens ellipse center while preserving alpha and ignoring NaN contacts.
        let mut c_img = vec![200u8; 16 * 16 * 4];
        post_contact_shadows_cpu_2d(
            &mut c_img,
            [16, 16],
            [0, 0, 16, 16],
            &[
                PostContact2d {
                    center: [f32::NAN, 0.5],
                    radius: [0.2, 0.2],
                },
                PostContact2d {
                    center: [0.5, 0.5],
                    radius: [0.25, 0.25],
                },
            ],
            [0.0, 0.0, 0.0, 0.5],
        );
        let center_px = (8 * 16 + 8) * 4;
        let corner_px = 0;
        assert!(c_img[center_px] < 120 && c_img[center_px + 3] == 200);
        assert_eq!(c_img[corner_px], 200);
    }
}
