//! Native-resolution `PostLights` (`ADR-0006` §8 / `engine_render::lights` parity), shared
//! `PostViewUniform2d` (`96` B, `engine_render::post::PostViewUniform` parity), and fused
//! `PostResolveUniform2d` (`112` B, `engine_render::post::PostResolveUniform` parity: world-anchored
//! bloom `L0` + flat/noise drifting fog + zoom-compensated vignette + sRGB output pre-linearization),
//! built 100% on [`engine_gpu`] with zero direct `wgpu` dependency and zero GPU cost when disabled.

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    AddressMode, BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc,
    BindGroupLayoutEntry, BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode,
    BufferDesc, BufferHandle, BufferRingDesc, BufferUsage, ClearColor, ColorAttachment,
    ColorTarget, ColorTargetState, CullMode, DynamicBufferRing, EncoderLifecycleToken, FilterMode,
    FrameEncoder, GpuDevice, GpuError, LoadOp, PrimitiveTopology, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineHandle, RingSlice, SamplerDesc, SamplerHandle, ShaderDesc,
    ShaderHandle, ShaderStages, StoreOp, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::bloom_post2d::bloom_sample_cpu_2d;
use crate::encode_copies::{EncodeCopies, EncodeSet};

/// Fog resolve mode `0`: disabled (`engine_render::post::FOG_OFF` parity).
pub const FOG_OFF_2D: u32 = 0;

/// Fog resolve mode `1`: uniform flat fog (`engine_render::post::FOG_FLAT` parity).
pub const FOG_FLAT_2D: u32 = 1;

/// Fog resolve mode `2`: tileable 2D drifting noise fog (`engine_render::post::FOG_NOISE` parity).
pub const FOG_NOISE_2D: u32 = 2;

/// Hardened policy cap on native-resolution `PostLights` instances drawn per frame.
pub const MAX_POST_LIGHTS_2D: usize = 256;

/// `struct PostView` (`96` bytes `#[repr(C)]`, byte-for-byte parity with `engine_render::post::PostViewUniform`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PostViewUniform2d {
    /// Physical output surface size `[width, height]` in pixels (`offset 0`).
    pub surface_size: [f32; 2],
    /// Output aperture pixels per logical game pixel (`dst_size / logical_size`, `offset 8`).
    pub px_per_logical: [f32; 2],
    /// Top-left aperture origin `[x, y]` in output surface pixels (`offset 16`).
    pub dst_origin: [i32; 2],
    /// Aperture size `[width, height]` in output surface pixels (`offset 24`).
    pub dst_size: [i32; 2],
    /// Integer sub-pixel composite shift `[sx, sy]` in output pixels (`offset 32`).
    pub shift: [i32; 2],
    /// Integer texel upscale factor (`> 0` for integer upscale, `0` for fractional sharp-bilinear, `offset 40`).
    pub texel_upscale: i32,
    /// Scene zoom (`camera.zoom * scene_density`, `>= 1.0`, `offset 44`).
    pub zoom: f32,
    /// `SceneView::target_origin_texels` (`offset 48`).
    pub scene_origin: [f32; 2],
    /// Fractional camera sub-texel remainder `[fx, fy]` in `[0, 1)` (`offset 56`).
    pub sub_texel_frac: [f32; 2],
    /// Unmargined scene size `[width, height]` in scene texels (`offset 64`).
    pub scene_size: [f32; 2],
    /// Explicit 16-byte std140 padding (`offset 72`).
    pub _pad: [f32; 2],
    /// `FrameGlobals::to_vec4` (`offset 80`).
    pub globals: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<PostViewUniform2d>() == 96);
};

impl PostViewUniform2d {
    #[inline]
    fn raw_scale(&self) -> [f32; 2] {
        #[allow(clippy::cast_precision_loss)]
        let dw = self.dst_size[0] as f32;
        #[allow(clippy::cast_precision_loss)]
        let dh = self.dst_size[1] as f32;
        let sw = if self.scene_size[0].is_finite() && self.scene_size[0] > 1e-4 {
            self.scene_size[0]
        } else {
            1.0
        };
        let sh = if self.scene_size[1].is_finite() && self.scene_size[1] > 1e-4 {
            self.scene_size[1]
        } else {
            1.0
        };
        let rx = dw / sw;
        let ry = dh / sh;
        [
            if rx.is_finite() { rx.max(1e-4) } else { 1.0 },
            if ry.is_finite() { ry.max(1e-4) } else { 1.0 },
        ]
    }

    #[inline]
    fn safe_zoom(&self) -> f32 {
        if self.zoom.is_finite() && self.zoom > 1e-4 {
            self.zoom
        } else {
            1.0
        }
    }
}

/// Continuous `SceneTarget` texel coordinate (1-texel margin included) of continuous output position `x`
/// (`engine_render::post::post_pixel_to_texel` parity).
#[must_use]
pub fn post_pixel_to_texel_2d(u: &PostViewUniform2d, x: [f32; 2]) -> [f32; 2] {
    if !x[0].is_finite() || !x[1].is_finite() {
        return [1.0, 1.0];
    }
    #[allow(clippy::cast_precision_loss)]
    let dx = x[0] - (u.dst_origin[0] as f32);
    #[allow(clippy::cast_precision_loss)]
    let dy = x[1] - (u.dst_origin[1] as f32);
    if u.texel_upscale > 0 {
        #[allow(clippy::cast_precision_loss)]
        let s = u.texel_upscale as f32;
        #[allow(clippy::cast_precision_loss)]
        let sx = u.shift[0] as f32;
        #[allow(clippy::cast_precision_loss)]
        let sy = u.shift[1] as f32;
        [(dx + sx) / s + 1.0, (dy + sy) / s + 1.0]
    } else {
        let rs = u.raw_scale();
        let fx = if u.sub_texel_frac[0].is_finite() {
            u.sub_texel_frac[0]
        } else {
            0.0
        };
        let fy = if u.sub_texel_frac[1].is_finite() {
            u.sub_texel_frac[1]
        } else {
            0.0
        };
        [dx / rs[0] + fx + 1.0, dy / rs[1] + fy + 1.0]
    }
}

/// Continuous `SceneTarget` texel coordinate at pixel center `p + 0.5`
/// (`engine_render::post::post_scene_texel` parity).
#[must_use]
pub fn post_scene_texel_2d(u: &PostViewUniform2d, p: [i32; 2]) -> [f32; 2] {
    #[allow(clippy::cast_precision_loss)]
    let px = p[0] as f32 + 0.5;
    #[allow(clippy::cast_precision_loss)]
    let py = p[1] as f32 + 0.5;
    post_pixel_to_texel_2d(u, [px, py])
}

/// Exact inverse of [`post_pixel_to_texel_2d`] (`engine_render::post::post_texel_to_pixel` parity).
#[must_use]
pub fn post_texel_to_pixel_2d(u: &PostViewUniform2d, t: [f32; 2]) -> [f32; 2] {
    if !t[0].is_finite() || !t[1].is_finite() {
        return [0.0, 0.0];
    }
    #[allow(clippy::cast_precision_loss)]
    let ox = u.dst_origin[0] as f32;
    #[allow(clippy::cast_precision_loss)]
    let oy = u.dst_origin[1] as f32;
    if u.texel_upscale > 0 {
        #[allow(clippy::cast_precision_loss)]
        let s = u.texel_upscale as f32;
        #[allow(clippy::cast_precision_loss)]
        let sx = u.shift[0] as f32;
        #[allow(clippy::cast_precision_loss)]
        let sy = u.shift[1] as f32;
        [(t[0] - 1.0) * s - sx + ox, (t[1] - 1.0) * s - sy + oy]
    } else {
        let rs = u.raw_scale();
        let fx = if u.sub_texel_frac[0].is_finite() {
            u.sub_texel_frac[0]
        } else {
            0.0
        };
        let fy = if u.sub_texel_frac[1].is_finite() {
            u.sub_texel_frac[1]
        } else {
            0.0
        };
        [
            (t[0] - 1.0 - fx) * rs[0] + ox,
            (t[1] - 1.0 - fy) * rs[1] + oy,
        ]
    }
}

/// Converts `SceneTarget` texel coordinate `t` into world pixels (`engine_render::post::post_texel_to_world` parity).
#[must_use]
pub fn post_texel_to_world_2d(u: &PostViewUniform2d, t: [f32; 2]) -> [f32; 2] {
    let z = f64::from(u.safe_zoom());
    let ox = if u.scene_origin[0].is_finite() {
        f64::from(u.scene_origin[0])
    } else {
        0.0
    };
    let oy = if u.scene_origin[1].is_finite() {
        f64::from(u.scene_origin[1])
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    [
        ((ox + f64::from(t[0])) / z) as f32,
        ((oy + f64::from(t[1])) / z) as f32,
    ]
}

/// Converts world pixel coordinate `w` into `SceneTarget` texel coordinates (`engine_render::post::post_world_to_texel` parity).
#[must_use]
pub fn post_world_to_texel_2d(u: &PostViewUniform2d, w: [f32; 2]) -> [f32; 2] {
    let z = f64::from(u.safe_zoom());
    let ox = if u.scene_origin[0].is_finite() {
        f64::from(u.scene_origin[0])
    } else {
        0.0
    };
    let oy = if u.scene_origin[1].is_finite() {
        f64::from(u.scene_origin[1])
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    [
        (f64::from(w[0]) * z - ox) as f32,
        (f64::from(w[1]) * z - oy) as f32,
    ]
}

/// `[min, max)` in output surface pixels of `aperture ∩ output` (`engine_render::post::post_visible_rect` parity).
#[must_use]
pub fn post_visible_rect_2d(u: &PostViewUniform2d) -> ([i32; 2], [i32; 2]) {
    let sw = if u.surface_size[0].is_finite() && u.surface_size[0] > 0.0 {
        #[allow(clippy::cast_possible_truncation)]
        let v = u.surface_size[0].min(2_147_483_520.0) as i32;
        v
    } else {
        0
    };
    let sh = if u.surface_size[1].is_finite() && u.surface_size[1] > 0.0 {
        #[allow(clippy::cast_possible_truncation)]
        let v = u.surface_size[1].min(2_147_483_520.0) as i32;
        v
    } else {
        0
    };
    let min_x = u.dst_origin[0].max(0);
    let min_y = u.dst_origin[1].max(0);
    let end_x = i64::from(u.dst_origin[0]) + i64::from(u.dst_size[0]);
    let end_y = i64::from(u.dst_origin[1]) + i64::from(u.dst_size[1]);
    let max_x = i32::try_from(end_x.min(i64::from(sw)).max(i64::from(min_x))).unwrap_or(min_x);
    let max_y = i32::try_from(end_y.min(i64::from(sh)).max(i64::from(min_y))).unwrap_or(min_y);
    ([min_x, min_y], [max_x, max_y])
}

/// Returns `true` when output pixel `p` lies inside `aperture ∩ output`.
#[must_use]
pub fn post_is_visible_2d(u: &PostViewUniform2d, p: [i32; 2]) -> bool {
    let (lo, hi) = post_visible_rect_2d(u);
    p[0] >= lo[0] && p[1] >= lo[1] && p[0] < hi[0] && p[1] < hi[1]
}

/// Whole logical pixels between `p` and the nearest edge of `aperture ∩ output` (`0.0` on the edge row;
/// `engine_render::post::post_logical_px_from_edge` parity).
#[must_use]
pub fn post_logical_px_from_edge_2d(u: &PostViewUniform2d, p: [i32; 2]) -> f32 {
    let (lo, hi_excl) = post_visible_rect_2d(u);
    let hi_x = i64::from(hi_excl[0]) - 1;
    let hi_y = i64::from(hi_excl[1]) - 1;
    let px = i64::from(p[0]);
    let py = i64::from(p[1]);
    let dx = (px - i64::from(lo[0])).min(hi_x - px);
    let dy = (py - i64::from(lo[1])).min(hi_y - py);
    let px_lx = if u.px_per_logical[0].is_finite() && u.px_per_logical[0] > 1e-4 {
        f64::from(u.px_per_logical[0])
    } else {
        1.0
    };
    let px_ly = if u.px_per_logical[1].is_finite() && u.px_per_logical[1] > 1e-4 {
        f64::from(u.px_per_logical[1])
    } else {
        1.0
    };
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let lx = ((dx as f64) / px_lx).floor() as f32;
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let ly = ((dy as f64) / px_ly).floor() as f32;
    lx.min(ly)
}

/// Per-instance vertex payload for `PostLights` (`32` bytes `#[repr(C)]`, byte-for-byte parity with
/// `engine_render::lights::LightInstance`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct LightInstance2d {
    /// Whole-texel-snapped world position `[x, y]`.
    pub center: [f32; 2],
    /// Falloff radius in world pixels (`> 0`).
    pub radius: f32,
    /// Quantized concentric band count (`>= 1`).
    pub bands: f32,
    /// Pre-multiplied additive RGB intensity `[r * global, g * global, b * global, 1.0]`.
    pub color: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<LightInstance2d>() == 32);
};

/// Authored 2D Look-stack point light input (`engine_render::look::ExtractedLight` parity).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExtractedPostLight2d {
    /// Light center in world pixels.
    pub position: [f32; 2],
    /// Light radius in world pixels (`> 0`).
    pub radius: f32,
    /// Number of discrete pixel-art radial falloff bands (`>= 1`).
    pub bands: u32,
    /// Linear/artist RGB tint `[r, g, b]`.
    pub color: [f32; 3],
}

/// Quantized radial band intensity at `distance` world px (`engine_render::lights::light_band` parity).
#[must_use]
pub fn post_light_band_2d(distance: f32, radius: f32, bands: u32) -> f32 {
    if !distance.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return 0.0;
    }
    let t = (1.0 - distance / radius.max(1e-4)).clamp(0.0, 1.0);
    #[allow(clippy::cast_precision_loss)]
    let b = bands.clamp(1, 4096) as f32;
    (t * b).ceil() / b
}

/// Snaps each light center to whole scene texels, culls discs (`radius + 1 / zoom`) against the
/// visible world rectangle of `view`, and writes up to [`MAX_POST_LIGHTS_2D`] instances into `out`.
pub fn build_post_light_instances_2d(
    lights: &[ExtractedPostLight2d],
    global_intensity: f32,
    view: &PostViewUniform2d,
    out: &mut Vec<LightInstance2d>,
) {
    out.clear();
    if !global_intensity.is_finite() || global_intensity <= 0.0 {
        return;
    }
    let z = f64::from(view.safe_zoom());
    let sw = if view.scene_size[0].is_finite() {
        view.scene_size[0].max(0.0)
    } else {
        0.0
    };
    let sh = if view.scene_size[1].is_finite() {
        view.scene_size[1].max(0.0)
    } else {
        0.0
    };
    let ox_d = if view.scene_origin[0].is_finite() {
        f64::from(view.scene_origin[0])
    } else {
        0.0
    };
    let oy_d = if view.scene_origin[1].is_finite() {
        f64::from(view.scene_origin[1])
    } else {
        0.0
    };
    let w_min = [ox_d / z, oy_d / z];
    let w_max = [
        (ox_d + f64::from(sw) + 2.0) / z,
        (oy_d + f64::from(sh) + 2.0) / z,
    ];
    let min_x = w_min[0].min(w_max[0]);
    let max_x = w_min[0].max(w_max[0]);
    let min_y = w_min[1].min(w_max[1]);
    let max_y = w_min[1].max(w_max[1]);

    for l in lights {
        if out.len() >= MAX_POST_LIGHTS_2D {
            break;
        }
        if !l.position[0].is_finite()
            || !l.position[1].is_finite()
            || !l.radius.is_finite()
            || l.radius <= 0.0
        {
            continue;
        }
        let cx_d = (f64::from(l.position[0]) * z + 0.5).floor() / z;
        let cy_d = (f64::from(l.position[1]) * z + 0.5).floor() / z;
        let reach_d = f64::from(l.radius) + 1.0 / z;
        if cx_d + reach_d <= min_x
            || cx_d - reach_d >= max_x
            || cy_d + reach_d <= min_y
            || cy_d - reach_d >= max_y
        {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let cx = cx_d as f32;
        #[allow(clippy::cast_possible_truncation)]
        let cy = cy_d as f32;
        #[allow(clippy::cast_precision_loss)]
        let bands_f = l.bands.clamp(1, 4096) as f32;
        let clean_c = l
            .color
            .map(|c| if c.is_finite() { c.max(0.0) } else { 0.0 });
        out.push(LightInstance2d {
            center: [cx, cy],
            radius: l.radius,
            bands: bands_f,
            color: [
                clean_c[0] * global_intensity,
                clean_c[1] * global_intensity,
                clean_c[2] * global_intensity,
                1.0,
            ],
        });
    }
}

/// CPU reference mirror of `PostLights` (`fs_light` additive art-texel-snapped banded point lights
/// onto an `Rgba8Unorm` native-resolution `PostTarget`).
pub fn post_lights_cpu_2d(
    rgba8: &mut [u8],
    surface_size: [u32; 2],
    view: &PostViewUniform2d,
    instances: &[LightInstance2d],
) {
    if instances.is_empty() || surface_size[0] == 0 || surface_size[1] == 0 {
        return;
    }
    let Some(req_u64) = u64::from(surface_size[0])
        .checked_mul(u64::from(surface_size[1]))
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
    let (lo, hi) = post_visible_rect_2d(view);
    if lo[0] >= hi[0] || lo[1] >= hi[1] {
        return;
    }
    let z = f64::from(view.safe_zoom());
    let ox_d = if view.scene_origin[0].is_finite() {
        f64::from(view.scene_origin[0])
    } else {
        0.0
    };
    let oy_d = if view.scene_origin[1].is_finite() {
        f64::from(view.scene_origin[1])
    } else {
        0.0
    };

    for py in lo[1]..hi[1] {
        for px in lo[0]..hi[0] {
            let st = post_scene_texel_2d(view, [px, py]);
            let art_texel_x = f64::from(st[0].floor()) + 0.5;
            let art_texel_y = f64::from(st[1].floor()) + 0.5;
            let art_world_d = [(ox_d + art_texel_x) / z, (oy_d + art_texel_y) / z];
            let idx = usize::try_from(
                (u64::try_from(py).unwrap_or(0) * u64::from(surface_size[0])
                    + u64::try_from(px).unwrap_or(0))
                    * 4,
            )
            .unwrap_or(0);
            for inst in instances {
                if !inst.center[0].is_finite()
                    || !inst.center[1].is_finite()
                    || !inst.radius.is_finite()
                    || inst.radius <= 0.0
                {
                    continue;
                }
                // Match quad rasterization bounds `center ± (radius + 1 / zoom)` in `f64` camera-relative texel space.
                let reach_d = f64::from(inst.radius) + 1.0 / z;
                let cx_d = f64::from(inst.center[0]);
                let cy_d = f64::from(inst.center[1]);
                #[allow(clippy::cast_possible_truncation)]
                let t_min = [
                    ((cx_d - reach_d) * z - ox_d) as f32,
                    ((cy_d - reach_d) * z - oy_d) as f32,
                ];
                #[allow(clippy::cast_possible_truncation)]
                let t_max = [
                    ((cx_d + reach_d) * z - ox_d) as f32,
                    ((cy_d + reach_d) * z - oy_d) as f32,
                ];
                let p_min = post_texel_to_pixel_2d(view, t_min);
                let p_max = post_texel_to_pixel_2d(view, t_max);
                #[allow(clippy::cast_precision_loss)]
                let fpx = px as f32 + 0.5;
                #[allow(clippy::cast_precision_loss)]
                let fpy = py as f32 + 0.5;
                if fpx < p_min[0] || fpx >= p_max[0] || fpy < p_min[1] || fpy >= p_max[1] {
                    continue;
                }
                let dx_d = art_world_d[0] - cx_d;
                let dy_d = art_world_d[1] - cy_d;
                #[allow(clippy::cast_possible_truncation)]
                let dist = dx_d.hypot(dy_d) as f32;
                let t = (1.0 - dist / inst.radius.max(1e-4)).clamp(0.0, 1.0);
                let b = if inst.bands.is_finite() {
                    inst.bands.max(1.0)
                } else {
                    1.0
                };
                let q = (t * b).ceil() / b;
                if !q.is_finite() || q <= 0.0 {
                    continue;
                }
                // `BlendMode::Additive` on `Rgba8Unorm` (`One + One`) quantizes each pass draw onto `u8`.
                for k in 0..3 {
                    let cur = f32::from(rgba8[idx + k]) / 255.0;
                    let col_k = if inst.color[k].is_finite() {
                        inst.color[k].max(0.0)
                    } else {
                        0.0
                    };
                    let add = (col_k * q).clamp(0.0, 1.0);
                    let sum = (cur + add).clamp(0.0, 1.0);
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let byte = (sum * 255.0 + 0.5) as u8;
                    rgba8[idx + k] = byte;
                }
            }
        }
    }
}

/// Shared WGSL `PostView` definitions (`post_common.wgsl` + `lights.wgsl` parity, `ShaderTier::WebGl2Compat` clean).
pub const POST_LIGHTS_2D_WGSL: &str = r#"
struct PostViewUniform2d {
    surface_size: vec2<f32>,
    px_per_logical: vec2<f32>,
    dst_origin: vec2<i32>,
    dst_size: vec2<i32>,
    shift: vec2<i32>,
    texel_upscale: i32,
    zoom: f32,
    scene_origin: vec2<f32>,
    sub_texel_frac: vec2<f32>,
    scene_size: vec2<f32>,
    _pad: vec2<f32>,
    globals: vec4<f32>,
};

@group(0) @binding(0) var<uniform> post_view: PostViewUniform2d;

fn post_frag_pixel(frag: vec4<f32>) -> vec2<i32> {
    return vec2<i32>(floor(frag.xy));
}

fn post_raw_scale() -> vec2<f32> {
    return max(vec2<f32>(post_view.dst_size) / max(post_view.scene_size, vec2<f32>(1.0)), vec2<f32>(0.0001));
}

fn post_pixel_to_texel(x: vec2<f32>) -> vec2<f32> {
    let d = x - vec2<f32>(post_view.dst_origin);
    if (post_view.texel_upscale > 0) {
        return (d + vec2<f32>(post_view.shift)) / f32(post_view.texel_upscale) + vec2<f32>(1.0);
    }
    return d / post_raw_scale() + post_view.sub_texel_frac + vec2<f32>(1.0);
}

fn post_texel_to_pixel(t: vec2<f32>) -> vec2<f32> {
    let o = vec2<f32>(post_view.dst_origin);
    if (post_view.texel_upscale > 0) {
        return (t - vec2<f32>(1.0)) * f32(post_view.texel_upscale) - vec2<f32>(post_view.shift) + o;
    }
    return (t - vec2<f32>(1.0) - post_view.sub_texel_frac) * post_raw_scale() + o;
}

fn post_scene_texel(p: vec2<i32>) -> vec2<f32> {
    return post_pixel_to_texel(vec2<f32>(p) + vec2<f32>(0.5));
}

fn post_texel_to_world(t: vec2<f32>) -> vec2<f32> {
    return (post_view.scene_origin + t) / max(post_view.zoom, 0.0001);
}

fn post_world_to_texel(w: vec2<f32>) -> vec2<f32> {
    return w * max(post_view.zoom, 0.0001) - post_view.scene_origin;
}

struct LightIn {
    @location(0) center: vec2<f32>,
    @location(1) radius_bands: vec2<f32>,
    @location(2) color: vec4<f32>,
};

struct LightOut {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) center: vec2<f32>,
    @location(1) radius_bands: vec2<f32>,
    @location(2) color: vec4<f32>,
};

@vertex
fn vs_post_light(@builtin(vertex_index) vid: u32, light: LightIn) -> LightOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
    );
    let corner = corners[vid % 6u];
    let z = max(post_view.zoom, 0.0001);
    let reach = light.radius_bands.x + 1.0 / z;
    let world = light.center + (corner * 2.0 - vec2<f32>(1.0)) * reach;
    let pixel = post_texel_to_pixel(post_world_to_texel(world));
    let surf = max(post_view.surface_size, vec2<f32>(1.0));
    var out: LightOut;
    out.clip_position = vec4<f32>(
        pixel.x / surf.x * 2.0 - 1.0,
        1.0 - pixel.y / surf.y * 2.0,
        0.0,
        1.0,
    );
    out.center = light.center;
    out.radius_bands = light.radius_bands;
    out.color = light.color;
    return out;
}

@fragment
fn fs_post_light(in: LightOut) -> @location(0) vec4<f32> {
    let p = post_frag_pixel(in.clip_position);
    let w = post_texel_to_world(floor(post_scene_texel(p)) + vec2<f32>(0.5));
    let t = clamp(1.0 - distance(w, in.center) / max(in.radius_bands.x, 0.0001), 0.0, 1.0);
    let bands = max(in.radius_bands.y, 1.0);
    let q = ceil(t * bands) / bands;
    return vec4<f32>(in.color.rgb * q, 0.0);
}
"#;

/// The view uniform, instance buffer and bind group one [`PostLights2dPass`] draw writes and uses.
#[derive(Debug)]
struct PostLightsEncodeSet2d {
    view_ubo: BufferHandle,
    inst_buf: BufferHandle,
    bg: BindGroupHandle,
}

impl PostLightsEncodeSet2d {
    fn create(gpu: &mut GpuDevice, bgl: BindGroupLayoutHandle) -> Result<Self, GpuError> {
        let view_ubo = gpu.create_buffer(&BufferDesc {
            label: "post_lights_2d_view_ubo".to_owned(),
            size_bytes: u64::try_from(std::mem::size_of::<PostViewUniform2d>()).unwrap_or(96),
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })?;
        let inst_bytes = u64::try_from(
            MAX_POST_LIGHTS_2D.saturating_mul(std::mem::size_of::<LightInstance2d>()),
        )
        .unwrap_or(8192);
        let inst_buf = gpu.create_buffer(&BufferDesc {
            label: "post_lights_2d_instances".to_owned(),
            size_bytes: inst_bytes,
            usage: BufferUsage::VERTEX | BufferUsage::COPY_DST,
        })?;
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "post_lights_2d_bg".to_owned(),
            layout: bgl,
            entries: vec![BindGroupEntry {
                binding: 0,
                resource: BindingResource::Buffer {
                    buffer: view_ubo,
                    offset: 0,
                    size: None,
                },
            }],
        })?;
        Ok(Self {
            view_ubo,
            inst_buf,
            bg,
        })
    }
}

impl EncodeSet for PostLightsEncodeSet2d {
    fn destroy(self, gpu: &mut GpuDevice) {
        let _ = gpu.destroy_bind_group(self.bg);
        let _ = gpu.destroy_buffer(self.inst_buf);
        let _ = gpu.destroy_buffer(self.view_ubo);
    }
}

/// Lazy GPU executor for `ADR-0006` §8 native-resolution additive banded `PostLights`.
#[derive(Debug)]
pub struct PostLights2dPass {
    /// The resources the next draw writes.
    set: PostLightsEncodeSet2d,
    /// Copies of `set` for draws that overlap an open encoder's.
    copies: EncodeCopies<PostLightsEncodeSet2d>,
    bgl: BindGroupLayoutHandle,
    shader: ShaderHandle,
    pipe: RenderPipelineHandle,
}

impl PostLights2dPass {
    /// Initializes the `POST_LIGHTS_2D_WGSL` pipeline and pre-sized instance buffer.
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        gpu.run_transactional(|gpu| {
            let bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "post_lights_2d_bgl".to_owned(),
                entries: vec![BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::VERTEX | ShaderStages::FRAGMENT,
                    kind: BindingKind::UniformBuffer,
                    array_count: None,
                }],
            })?;
            let set = PostLightsEncodeSet2d::create(gpu, bgl)?;
            let shader = gpu.create_shader(&ShaderDesc {
                label: "post_lights_2d_wgsl".to_owned(),
                wgsl: POST_LIGHTS_2D_WGSL.to_owned(),
            })?;
            let inst_layout = VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<LightInstance2d>()).unwrap_or(32),
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        offset: 0,
                        shader_location: 0,
                        format: VertexFormat::Float32x2,
                    },
                    VertexAttribute {
                        offset: 8,
                        shader_location: 1,
                        format: VertexFormat::Float32x2,
                    },
                    VertexAttribute {
                        offset: 16,
                        shader_location: 2,
                        format: VertexFormat::Float32x4,
                    },
                ],
            };
            let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "post_lights_2d_pipe".to_owned(),
                shader,
                vertex_entry: "vs_post_light".to_owned(),
                fragment_entry: Some("fs_post_light".to_owned()),
                bind_group_layouts: vec![bgl],
                vertex_buffers: vec![inst_layout],
                color_targets: vec![ColorTargetState {
                    format: TextureFormat::Rgba8Unorm,
                    blend: BlendMode::Additive,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })?;
            Ok(Self {
                set,
                copies: EncodeCopies::default(),
                bgl,
                shader,
                pipe,
            })
        })
    }

    /// Draws `instances` additively onto `target_tex` (`Rgba8Unorm`) scissored to `aperture ∩ output`,
    /// returning the number of light instances drawn (`0` when empty or clipped).
    pub fn apply(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target_tex: TextureHandle,
        view: &PostViewUniform2d,
        instances: &[LightInstance2d],
    ) -> Result<u32, GpuError> {
        self.apply_scissored(gpu, enc, target_tex, view, instances, None)
    }

    /// Variant of [`Self::apply`] intersecting the visible aperture with an optional unzoomed
    /// `scissor_override` (`ZoomFrame2d::base_scissor_px`) so zoomed sub-block overflow never
    /// bleeds additive post-lights onto letterbox bars (`ADR-0009` §10).
    pub fn apply_scissored(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target_tex: TextureHandle,
        view: &PostViewUniform2d,
        instances: &[LightInstance2d],
        scissor_override: Option<[u32; 4]>,
    ) -> Result<u32, GpuError> {
        if instances.is_empty() {
            return Ok(0);
        }
        let (lo, hi) = post_visible_rect_2d(view);
        if lo[0] >= hi[0] || lo[1] >= hi[1] {
            return Ok(0);
        }
        let raw_rect = [
            u32::try_from(lo[0]).unwrap_or(0),
            u32::try_from(lo[1]).unwrap_or(0),
            u32::try_from(hi[0] - lo[0]).unwrap_or(0),
            u32::try_from(hi[1] - lo[1]).unwrap_or(0),
        ];
        if raw_rect[2] == 0 || raw_rect[3] == 0 {
            return Ok(0);
        }
        let (tw, th) = gpu.texture_dimensions(target_tex)?;
        let Some([sx, sy, sw, sh]) = (match scissor_override {
            Some(ov) => crate::composite::intersect_scissor_2d(raw_rect, ov, [tw, th]),
            None => crate::composite::intersect_scissor_2d(raw_rect, [0, 0, tw, th], [tw, th]),
        }) else {
            return Ok(0);
        };

        let capped = &instances[..instances.len().min(MAX_POST_LIGHTS_2D)];
        let count = u32::try_from(capped.len()).unwrap_or(0);
        // An open encoder that recorded with the current set gets to keep it.
        let bgl = self.bgl;
        self.copies.claim(gpu, enc, &mut self.set, |gpu| {
            PostLightsEncodeSet2d::create(gpu, bgl)
        })?;
        gpu.write_buffer(self.set.view_ubo, 0, bytemuck::bytes_of(view))?;
        gpu.write_buffer(self.set.inst_buf, 0, bytemuck::cast_slice(capped))?;

        let pipe = self.pipe;
        let bg = self.set.bg;
        let inst_buf = self.set.inst_buf;
        let inst_bytes = u64::try_from(std::mem::size_of_val(capped)).unwrap_or(0);
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "post_lights_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(target_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.set_scissor_rect(sx, sy, sw, sh);
                rp.set_bind_group(0, bg)?;
                rp.set_vertex_buffer_slice(0, inst_buf, 0, Some(inst_bytes))?;
                rp.draw(0..6, 0..count);
                Ok(())
            },
        )?;
        Ok(count)
    }

    /// Releases all GPU resources owned by this pass.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        let _ = gpu.destroy_render_pipeline(self.pipe);
        let _ = gpu.destroy_shader(self.shader);
        self.copies.destroy(gpu);
        self.set.destroy(gpu);
        let _ = gpu.destroy_bind_group_layout(self.bgl);
        Ok(())
    }
}

/// `ResolveParams` (`112` bytes `#[repr(C)]`, byte-for-byte parity with `engine_render::post::PostResolveUniform`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct PostResolveUniform2d {
    /// `[srgb_output, bloom_active, fog_mode (0/1/2), vignette_active]` (`offset 0`).
    pub flags: [u32; 4],
    /// `[l0_w, l0_h, anchor_x, anchor_y]` (`offset 16`).
    pub bloom_l0: [f32; 4],
    /// `[scene_density, bloom_intensity, 0, 0]` (`offset 32`).
    pub bloom_params: [f32; 4],
    /// `[r, g, b, opacity]` in raw sRGB (`offset 48`).
    pub fog_color_opacity: [f32; 4],
    /// `[drift_x, drift_y, noise_world_px, 0]` (`offset 64`).
    pub fog_params: [f32; 4],
    /// `[r, g, b, edge_opacity]` in raw sRGB (`offset 80`).
    pub vignette_color_opacity: [f32; 4],
    /// `[width_logical_px, 0, 0, 0]` (`offset 96`).
    pub vignette_params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<PostResolveUniform2d>() == 112);
};

#[inline]
fn srgb_to_linear_channel_2d(c: f32) -> f32 {
    let x = if c.is_finite() {
        c.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if x <= 0.04045 {
        x / 12.92
    } else {
        #[allow(clippy::cast_possible_truncation)]
        let lin = ((f64::from(x) + 0.055) / 1.055).powf(2.4) as f32;
        lin
    }
}

fn sample_tileable_fog_noise_cpu_2d(
    noise_r8_or_rgba8: &[u8],
    noise_size: [u32; 2],
    stride_bytes: u32,
    world_xy: [f32; 2],
    noise_world_px: f32,
) -> f32 {
    let nw = noise_size[0].max(1);
    let nh = noise_size[1].max(1);
    let stride = stride_bytes.max(1);
    let req = usize::try_from(u64::from(nw) * u64::from(nh) * u64::from(stride)).unwrap_or(0);
    if noise_r8_or_rgba8.len() < req || req == 0 {
        return 1.0;
    }
    if !world_xy[0].is_finite() || !world_xy[1].is_finite() {
        return 1.0;
    }
    let scale = if noise_world_px.is_finite() && noise_world_px > 1e-4 {
        f64::from(noise_world_px)
    } else {
        1.0
    };
    let sw = f64::from(nw);
    let sh = f64::from(nh);
    let nx = f64::from(world_xy[0]) / scale - 0.5;
    let ny = f64::from(world_xy[1]) / scale - 0.5;
    let mut wx = nx.rem_euclid(sw);
    if wx >= sw || !wx.is_finite() {
        wx = 0.0;
    }
    let mut wy = ny.rem_euclid(sh);
    if wy >= sh || !wy.is_finite() {
        wy = 0.0;
    }
    let bx = wx.floor();
    let by = wy.floor();
    #[allow(clippy::cast_possible_truncation)]
    let fx = ((wx - bx) as f32).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation)]
    let fy = ((wy - by) as f32).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let i0x = (bx as u32) % nw;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let i0y = (by as u32) % nh;
    let i1x = (i0x + 1) % nw;
    let i1y = (i0y + 1) % nh;
    let at = |x: u32, y: u32| -> f32 {
        let off =
            usize::try_from((u64::from(y) * u64::from(nw) + u64::from(x)) * u64::from(stride))
                .unwrap_or(0);
        f32::from(noise_r8_or_rgba8[off]) / 255.0
    };
    let a = at(i0x, i0y);
    let b = at(i1x, i0y);
    let c = at(i0x, i1y);
    let d = at(i1x, i1y);
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    top + (bot - top) * fy
}

/// CPU reference mirror of fused `fs_post_resolve` (`ADR-0006` / `engine_render::post` parity).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn post_resolve_cpu_2d(
    post_target_rgba8: &[u8],
    surface_size: [u32; 2],
    view: &PostViewUniform2d,
    resolve: &PostResolveUniform2d,
    bloom_glow_l0: Option<(&[[f32; 3]], [u32; 2])>,
    fog_noise_rgba8: Option<(&[u8], [u32; 2])>,
) -> Vec<u8> {
    post_resolve_cpu_with_zoom_2d(
        post_target_rgba8,
        surface_size,
        view,
        resolve,
        bloom_glow_l0,
        fog_noise_rgba8,
        None,
    )
}

/// Zoom-aware CPU reference mirror of [`PostResolve2dPass::encode_with_clear_and_scissor`],
/// enforcing [`crate::composite::ZoomFrame2d`] opaque bar clear and `base_scissor_px` isolation.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn post_resolve_cpu_with_zoom_2d(
    post_target_rgba8: &[u8],
    surface_size: [u32; 2],
    view: &PostViewUniform2d,
    resolve: &PostResolveUniform2d,
    bloom_glow_l0: Option<(&[[f32; 3]], [u32; 2])>,
    fog_noise_rgba8: Option<(&[u8], [u32; 2])>,
    zoom_frame: Option<&crate::composite::ZoomFrame2d>,
) -> Vec<u8> {
    let w = surface_size[0];
    let h = surface_size[1];
    let Some(req_u64) = u64::from(w)
        .checked_mul(u64::from(h))
        .and_then(|px| px.checked_mul(4))
    else {
        return Vec::new();
    };
    let Ok(req) = usize::try_from(req_u64) else {
        return Vec::new();
    };
    if post_target_rgba8.len() < req {
        return Vec::new();
    }

    let zf_scissor = zoom_frame.map(|zf| {
        zf.base_scissor_px
            .and_then(|sc| crate::composite::intersect_scissor_2d(sc, [0, 0, w, h], [w, h]))
    });
    let bar_clear_bytes = zoom_frame.map(|zf| {
        let mut c = [
            f32::from(zf.bar_rgba8[0]) / 255.0,
            f32::from(zf.bar_rgba8[1]) / 255.0,
            f32::from(zf.bar_rgba8[2]) / 255.0,
        ];
        if resolve.flags[0] != 0 {
            c = c.map(srgb_to_linear_channel_2d);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        [
            (c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            (c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8,
            255,
        ]
    });

    let mut out = vec![0u8; req];
    for py in 0..h {
        for px in 0..w {
            let idx =
                usize::try_from((u64::from(py) * u64::from(w) + u64::from(px)) * 4).unwrap_or(0);
            if let (Some(sc_opt), Some(bar_px)) = (zf_scissor, bar_clear_bytes) {
                let inside = sc_opt.is_some_and(|[sx, sy, sw, sh]| {
                    px >= sx
                        && py >= sy
                        && u64::from(px) < u64::from(sx) + u64::from(sw)
                        && u64::from(py) < u64::from(sy) + u64::from(sh)
                });
                if !inside {
                    out[idx..idx + 4].copy_from_slice(&bar_px);
                    continue;
                }
            }
            let mut c = [
                f32::from(post_target_rgba8[idx]) / 255.0,
                f32::from(post_target_rgba8[idx + 1]) / 255.0,
                f32::from(post_target_rgba8[idx + 2]) / 255.0,
            ];
            let p_i = [
                i32::try_from(px).unwrap_or(i32::MAX),
                i32::try_from(py).unwrap_or(i32::MAX),
            ];
            if post_is_visible_2d(view, p_i) {
                let clamp01_finite = |v: f32| {
                    if v.is_finite() {
                        v.clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                };
                let s = post_scene_texel_2d(view, p_i);
                if resolve.flags[1] != 0
                    && let Some((glow, l0_sz)) = bloom_glow_l0
                {
                    let dens = if resolve.bloom_params[0].is_finite() {
                        resolve.bloom_params[0].max(1.0)
                    } else {
                        1.0
                    };
                    let b_off_x = if resolve.bloom_l0[2].is_finite() {
                        resolve.bloom_l0[2]
                    } else {
                        0.0
                    };
                    let b_off_y = if resolve.bloom_l0[3].is_finite() {
                        resolve.bloom_l0[3]
                    } else {
                        0.0
                    };
                    let native_bloom_space =
                        resolve.bloom_params[2].is_finite() && resolve.bloom_params[2] > 0.5;
                    let s_bloom = if native_bloom_space {
                        #[allow(clippy::cast_precision_loss)]
                        [p_i[0] as f32 + 0.5, p_i[1] as f32 + 0.5]
                    } else {
                        s
                    };
                    let lx = (s_bloom[0] + b_off_x) / dens;
                    let ly = (s_bloom[1] + b_off_y) / dens;
                    let g = bloom_sample_cpu_2d(glow, l0_sz, [lx, ly]);
                    let gain = if resolve.bloom_params[1].is_finite() {
                        resolve.bloom_params[1].max(0.0)
                    } else {
                        0.0
                    };
                    for k in 0..3 {
                        c[k] = (c[k] + g[k] * gain).min(1.0);
                    }
                }
                if resolve.flags[2] != 0 {
                    let mut af = clamp01_finite(resolve.fog_color_opacity[3]);
                    if resolve.flags[2] == FOG_NOISE_2D
                        && let Some((noise_bytes, noise_sz)) = fog_noise_rgba8
                    {
                        let w_xy =
                            post_texel_to_world_2d(view, [s[0].floor() + 0.5, s[1].floor() + 0.5]);
                        let drift_x = if resolve.fog_params[0].is_finite() {
                            resolve.fog_params[0]
                        } else {
                            0.0
                        };
                        let drift_y = if resolve.fog_params[1].is_finite() {
                            resolve.fog_params[1]
                        } else {
                            0.0
                        };
                        let drifted = [w_xy[0] - drift_x, w_xy[1] - drift_y];
                        af *= sample_tileable_fog_noise_cpu_2d(
                            noise_bytes,
                            noise_sz,
                            4,
                            drifted,
                            resolve.fog_params[2],
                        );
                    }
                    for (k, ch) in c.iter_mut().enumerate() {
                        let fc = clamp01_finite(resolve.fog_color_opacity[k]);
                        *ch += (fc - *ch) * af;
                    }
                }
                if resolve.flags[3] != 0 {
                    let edge = post_logical_px_from_edge_2d(view, p_i);
                    let vw = if resolve.vignette_params[0].is_finite() {
                        resolve.vignette_params[0].max(1.0)
                    } else {
                        1.0
                    };
                    let av = clamp01_finite(resolve.vignette_color_opacity[3])
                        * (1.0 - edge / vw).max(0.0);
                    for (k, ch) in c.iter_mut().enumerate() {
                        let vc = clamp01_finite(resolve.vignette_color_opacity[k]);
                        *ch += (vc - *ch) * av;
                    }
                }
            }
            if resolve.flags[0] != 0 {
                c = c.map(srgb_to_linear_channel_2d);
            }
            for k in 0..3 {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let byte = (c[k].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                out[idx + k] = byte;
            }
            out[idx + 3] = 255;
        }
    }
    out
}

/// Fused native-resolution `PostResolve` WGSL shader (`post_common.wgsl` + `post_resolve.wgsl` parity,
/// `ShaderTier::WebGl2Compat` GLSL ES 3.00 clean).
pub const POST_RESOLVE_2D_WGSL: &str = r#"
struct PostViewUniform2d {
    surface_size: vec2<f32>,
    px_per_logical: vec2<f32>,
    dst_origin: vec2<i32>,
    dst_size: vec2<i32>,
    shift: vec2<i32>,
    texel_upscale: i32,
    zoom: f32,
    scene_origin: vec2<f32>,
    sub_texel_frac: vec2<f32>,
    scene_size: vec2<f32>,
    _pad: vec2<f32>,
    globals: vec4<f32>,
};

struct PostResolveUniform2d {
    flags: vec4<u32>,
    bloom_l0: vec4<f32>,
    bloom_params: vec4<f32>,
    fog_color_opacity: vec4<f32>,
    fog_params: vec4<f32>,
    vignette_color_opacity: vec4<f32>,
    vignette_params: vec4<f32>,
};

@group(0) @binding(0) var<uniform> post_view: PostViewUniform2d;
@group(0) @binding(1) var<uniform> resolve: PostResolveUniform2d;
@group(0) @binding(2) var post_target: texture_2d<f32>;
@group(0) @binding(3) var bloom_glow: texture_2d<f32>;
@group(0) @binding(4) var fog_noise: texture_2d<f32>;
@group(0) @binding(5) var bloom_linear: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_post_resolve(@builtin(vertex_index) vid: u32) -> VsOut {
    let x = f32(i32(vid & 1u) * 4 - 1);
    let y = f32(i32(vid & 2u) * 2 - 1);
    var out: VsOut;
    out.pos = vec4<f32>(x, y, 0.0, 1.0);
    return out;
}

fn post_frag_pixel(frag: vec4<f32>) -> vec2<i32> {
    return vec2<i32>(floor(frag.xy));
}

fn post_raw_scale() -> vec2<f32> {
    return max(vec2<f32>(post_view.dst_size) / max(post_view.scene_size, vec2<f32>(1.0)), vec2<f32>(0.0001));
}

fn post_pixel_to_texel(x: vec2<f32>) -> vec2<f32> {
    let d = x - vec2<f32>(post_view.dst_origin);
    if (post_view.texel_upscale > 0) {
        return (d + vec2<f32>(post_view.shift)) / f32(post_view.texel_upscale) + vec2<f32>(1.0);
    }
    return d / post_raw_scale() + post_view.sub_texel_frac + vec2<f32>(1.0);
}

fn post_scene_texel(p: vec2<i32>) -> vec2<f32> {
    return post_pixel_to_texel(vec2<f32>(p) + vec2<f32>(0.5));
}

fn post_texel_to_world(t: vec2<f32>) -> vec2<f32> {
    return (post_view.scene_origin + t) / max(post_view.zoom, 0.0001);
}

fn post_visible_min() -> vec2<i32> {
    return max(post_view.dst_origin, vec2<i32>(0));
}

fn post_visible_max() -> vec2<i32> {
    return min(post_view.dst_origin + post_view.dst_size, vec2<i32>(post_view.surface_size));
}

fn post_is_visible(p: vec2<i32>) -> bool {
    let lo = post_visible_min();
    let hi = post_visible_max();
    return p.x >= lo.x && p.y >= lo.y && p.x < hi.x && p.y < hi.y;
}

fn post_logical_px_from_edge(p: vec2<i32>) -> f32 {
    let lo = post_visible_min();
    let hi = post_visible_max() - vec2<i32>(1);
    let px_l = max(post_view.px_per_logical, vec2<f32>(0.0001));
    let l = floor(vec2<f32>(min(p - lo, hi - p)) / px_l);
    return min(l.x, l.y);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn fog_density(w: vec2<f32>) -> f32 {
    let size = max(textureDimensions(fog_noise), vec2<u32>(1u));
    let sizef = vec2<f32>(size);
    let scale = max(resolve.fog_params.z, 0.0001);
    let n = w / scale - vec2<f32>(0.5);
    let wrapped = max(n - sizef * floor(n / sizef), vec2<f32>(0.0));
    let base = floor(wrapped);
    let f = wrapped - base;
    let i0 = min(vec2<u32>(base), size - vec2<u32>(1u));
    let i1 = (i0 + vec2<u32>(1u)) % size;
    let a = textureLoad(fog_noise, vec2<i32>(i0), 0).r;
    let b = textureLoad(fog_noise, vec2<i32>(i32(i1.x), i32(i0.y)), 0).r;
    let c = textureLoad(fog_noise, vec2<i32>(i32(i0.x), i32(i1.y)), 0).r;
    let d = textureLoad(fog_noise, vec2<i32>(i1), 0).r;
    return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

@fragment
fn fs_post_resolve(in: VsOut) -> @location(0) vec4<f32> {
    let p = post_frag_pixel(in.pos);
    let src_dim = vec2<i32>(max(textureDimensions(post_target), vec2<u32>(1u)));
    let p_clamped = clamp(p, vec2<i32>(0), src_dim - vec2<i32>(1));
    var c = textureLoad(post_target, p_clamped, 0).rgb;
    if (post_is_visible(p)) {
        let s = post_scene_texel(p);
        if (resolve.flags.y != 0u) {
            let dens = max(resolve.bloom_params.x, 1.0);
            let l0_sz = max(resolve.bloom_l0.xy, vec2<f32>(1.0));
            let s_bloom = select(s, vec2<f32>(p) + vec2<f32>(0.5), resolve.bloom_params.z > 0.5);
            let l = (s_bloom + resolve.bloom_l0.zw) / dens;
            let glow = textureSampleLevel(bloom_glow, bloom_linear, l / l0_sz, 0.0).rgb;
            c = min(c + glow * max(resolve.bloom_params.y, 0.0), vec3<f32>(1.0));
        }
        if (resolve.flags.z != 0u) {
            var af = clamp(resolve.fog_color_opacity.a, 0.0, 1.0);
            if (resolve.flags.z == 2u) {
                let w = post_texel_to_world(floor(s) + vec2<f32>(0.5)) - resolve.fog_params.xy;
                af = af * fog_density(w);
            }
            c = mix(c, clamp(resolve.fog_color_opacity.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), af);
        }
        if (resolve.flags.w != 0u) {
            let edge = post_logical_px_from_edge(p);
            let vw = max(resolve.vignette_params.x, 1.0);
            let av = clamp(resolve.vignette_color_opacity.a, 0.0, 1.0) * max(0.0, 1.0 - edge / vw);
            c = mix(c, clamp(resolve.vignette_color_opacity.rgb, vec3<f32>(0.0), vec3<f32>(1.0)), av);
        }
    }
    if (resolve.flags.x != 0u) {
        c = srgb_to_linear(c);
    }
    return vec4<f32>(c, 1.0);
}
"#;

/// Lazy GPU executor for fused native-resolution `PostResolve` (`ADR-0006` / `engine_render::post` parity).
#[derive(Debug)]
pub struct PostResolve2dPass {
    view_ubo: BufferHandle,
    resolve_ubo: BufferHandle,
    ubo_ring: DynamicBufferRing,
    /// Rings replaced by a grown one, with the encoders that may still read them. A ring is
    /// destroyed when its slot comes round again and all of those encoders have finished.
    in_flight_rings: [Vec<(Vec<EncoderLifecycleToken>, DynamicBufferRing)>; 3],
    in_flight_bgs: [Vec<BindGroupHandle>; 3],
    frame_slot: usize,
    /// Encoders [`Self::encode_with_clear_and_scissor`] recorded into that may still be open. While
    /// any is, [`Self::begin_frame`] keeps the ring's partition, whose slots those encoders read.
    open_encoders: Vec<EncoderLifecycleToken>,
    linear_sampler: SamplerHandle,
    dummy_black_tex: TextureHandle,
    dummy_white_tex: TextureHandle,
    bgl: BindGroupLayoutHandle,
    shader: ShaderHandle,
    pipe_rgba8: RenderPipelineHandle,
    pipe_srgb: Option<RenderPipelineHandle>,
    pipe_bgra8: Option<RenderPipelineHandle>,
    pipe_bgra8_srgb: Option<RenderPipelineHandle>,
}

impl PostResolve2dPass {
    /// Initializes the `POST_RESOLVE_2D_WGSL` pipeline and `1×1` fallback textures.
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let mut textures = Vec::<TextureHandle>::new();
        let mut buffers = Vec::<BufferHandle>::new();
        let mut samplers = Vec::<SamplerHandle>::new();
        let mut bgls = Vec::<BindGroupLayoutHandle>::new();
        let mut shaders = Vec::<ShaderHandle>::new();
        let mut pipes = Vec::<RenderPipelineHandle>::new();

        let built = (|| -> Result<Self, GpuError> {
            let view_ubo = gpu.create_buffer(&BufferDesc {
                label: "post_resolve_2d_view_ubo".to_owned(),
                size_bytes: u64::try_from(std::mem::size_of::<PostViewUniform2d>()).unwrap_or(96),
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            buffers.push(view_ubo);

            let resolve_ubo = gpu.create_buffer(&BufferDesc {
                label: "post_resolve_2d_params_ubo".to_owned(),
                size_bytes: u64::try_from(std::mem::size_of::<PostResolveUniform2d>())
                    .unwrap_or(112),
                usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
            })?;
            buffers.push(resolve_ubo);

            let linear_sampler = gpu.create_sampler(&SamplerDesc {
                label: "post_resolve_2d_linear_sampler".to_owned(),
                min_filter: FilterMode::Linear,
                mag_filter: FilterMode::Linear,
                mipmap_filter: FilterMode::Nearest,
                address_u: AddressMode::ClampToEdge,
                address_v: AddressMode::ClampToEdge,
                ..SamplerDesc::default()
            })?;
            samplers.push(linear_sampler);

            let dummy_black_tex = gpu.create_texture(&TextureDesc {
                label: "post_resolve_2d_dummy_black".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            textures.push(dummy_black_tex);
            gpu.write_texture_2d(dummy_black_tex, &[0, 0, 0, 255])?;

            let dummy_white_tex = gpu.create_texture(&TextureDesc {
                label: "post_resolve_2d_dummy_white".to_owned(),
                width: 1,
                height: 1,
                format: TextureFormat::Rgba8Unorm,
                usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
                ..TextureDesc::default()
            })?;
            textures.push(dummy_white_tex);
            gpu.write_texture_2d(dummy_white_tex, &[255, 255, 255, 255])?;

            let bgl = gpu.create_bind_group_layout(&BindGroupLayoutDesc {
                label: "post_resolve_2d_bgl".to_owned(),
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
                        kind: BindingKind::UniformBuffer,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 2,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2dUnfilterable,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 3,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2d,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 4,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Texture2dUnfilterable,
                        array_count: None,
                    },
                    BindGroupLayoutEntry {
                        binding: 5,
                        visibility: ShaderStages::FRAGMENT,
                        kind: BindingKind::Sampler,
                        array_count: None,
                    },
                ],
            })?;
            bgls.push(bgl);

            let shader = gpu.create_shader(&ShaderDesc {
                label: "post_resolve_2d_wgsl".to_owned(),
                wgsl: POST_RESOLVE_2D_WGSL.to_owned(),
            })?;
            shaders.push(shader);

            let pipe_rgba8 = gpu.create_render_pipeline(&RenderPipelineDesc {
                label: "post_resolve_2d_pipe_rgba8".to_owned(),
                shader,
                vertex_entry: "vs_post_resolve".to_owned(),
                fragment_entry: Some("fs_post_resolve".to_owned()),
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
            })?;
            pipes.push(pipe_rgba8);

            let ubo_ring = DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "post_resolve_2d_ubo_ring".to_owned(),
                    bytes_per_frame: 16_384,
                    frames_in_flight: 3,
                    usage: BufferUsage::UNIFORM,
                },
            )?;

            Ok(Self {
                view_ubo,
                resolve_ubo,
                ubo_ring,
                in_flight_rings: [Vec::new(), Vec::new(), Vec::new()],
                in_flight_bgs: [Vec::new(), Vec::new(), Vec::new()],
                frame_slot: 0,
                open_encoders: Vec::new(),
                linear_sampler,
                dummy_black_tex,
                dummy_white_tex,
                bgl,
                shader,
                pipe_rgba8,
                pipe_srgb: None,
                pipe_bgra8: None,
                pipe_bgra8_srgb: None,
            })
        })();

        if built.is_err() {
            for p in pipes.into_iter().rev() {
                let _ = gpu.destroy_render_pipeline(p);
            }
            for s in shaders.into_iter().rev() {
                let _ = gpu.destroy_shader(s);
            }
            for l in bgls.into_iter().rev() {
                let _ = gpu.destroy_bind_group_layout(l);
            }
            for t in textures.into_iter().rev() {
                let _ = gpu.destroy_texture(t);
            }
            for s in samplers.into_iter().rev() {
                let _ = gpu.destroy_sampler(s);
            }
            for b in buffers.into_iter().rev() {
                let _ = gpu.destroy_buffer(b);
            }
        }
        built
    }

    fn ensure_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        dst_format: TextureFormat,
    ) -> Result<RenderPipelineHandle, GpuError> {
        let compile_for = |gpu: &mut GpuDevice,
                           shader: ShaderHandle,
                           bgl: BindGroupLayoutHandle,
                           fmt: TextureFormat,
                           label: &str|
         -> Result<RenderPipelineHandle, GpuError> {
            gpu.create_render_pipeline(&RenderPipelineDesc {
                label: label.to_owned(),
                shader,
                vertex_entry: "vs_post_resolve".to_owned(),
                fragment_entry: Some("fs_post_resolve".to_owned()),
                bind_group_layouts: vec![bgl],
                vertex_buffers: Vec::new(),
                color_targets: vec![ColorTargetState {
                    format: fmt,
                    blend: BlendMode::Opaque,
                }],
                depth: None,
                topology: PrimitiveTopology::TriangleList,
                cull_mode: CullMode::None,
                sample_count: 1,
            })
        };
        match dst_format {
            TextureFormat::Rgba8Unorm => Ok(self.pipe_rgba8),
            TextureFormat::Rgba8UnormSrgb => {
                if let Some(p) = self.pipe_srgb {
                    return Ok(p);
                }
                let p = compile_for(
                    gpu,
                    self.shader,
                    self.bgl,
                    TextureFormat::Rgba8UnormSrgb,
                    "post_resolve_2d_pipe_srgb",
                )?;
                self.pipe_srgb = Some(p);
                Ok(p)
            }
            TextureFormat::Bgra8Unorm => {
                if let Some(p) = self.pipe_bgra8 {
                    return Ok(p);
                }
                let p = compile_for(
                    gpu,
                    self.shader,
                    self.bgl,
                    TextureFormat::Bgra8Unorm,
                    "post_resolve_2d_pipe_bgra8",
                )?;
                self.pipe_bgra8 = Some(p);
                Ok(p)
            }
            TextureFormat::Bgra8UnormSrgb => {
                if let Some(p) = self.pipe_bgra8_srgb {
                    return Ok(p);
                }
                let p = compile_for(
                    gpu,
                    self.shader,
                    self.bgl,
                    TextureFormat::Bgra8UnormSrgb,
                    "post_resolve_2d_pipe_bgra8_srgb",
                )?;
                self.pipe_bgra8_srgb = Some(p);
                Ok(p)
            }
            other => Err(GpuError::InvalidDescriptor {
                field: "PostResolve2dPass::dst_format",
                detail: format!("unsupported destination format `{other:?}`"),
            }),
        }
    }

    /// Advances the per-frame dynamic uniform ring and reclaims 3-frame-retired bind groups/rings.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) {
        self.frame_slot = (self.frame_slot + 1) % 3;
        for bg in self.in_flight_bgs[self.frame_slot].drain(..) {
            let _ = gpu.destroy_bind_group(bg);
        }
        let slot = std::mem::take(&mut self.in_flight_rings[self.frame_slot]);
        for (mut users, ring) in slot {
            users.retain(|t| !t.is_finished());
            if users.is_empty() {
                let _ = ring.destroy(gpu);
            } else {
                self.in_flight_rings[self.frame_slot].push((users, ring));
            }
        }
        self.open_encoders.retain(|t| !t.is_finished());
        if self.open_encoders.is_empty() {
            self.ubo_ring.begin_frame();
        }
    }

    fn alloc_uniform_slice(
        &mut self,
        gpu: &mut GpuDevice,
        bytes: &[u8],
    ) -> Result<RingSlice, GpuError> {
        let needed = u64::try_from(bytes.len()).unwrap_or(112);
        let align = u64::from(
            gpu.capabilities()
                .min_uniform_buffer_offset_alignment
                .max(256),
        );
        let step = needed.div_ceil(align).saturating_mul(align).max(256);
        if self.ubo_ring.used_in_frame().saturating_add(step) > self.ubo_ring.bytes_per_frame() {
            let next_bpf = self
                .ubo_ring
                .bytes_per_frame()
                .saturating_mul(2)
                .max(step.saturating_mul(16));
            let new_ring = DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "post_resolve_2d_ubo_ring_grown".to_owned(),
                    bytes_per_frame: next_bpf,
                    frames_in_flight: 3,
                    usage: BufferUsage::UNIFORM,
                },
            )?;
            let old_ring = std::mem::replace(&mut self.ubo_ring, new_ring);
            self.open_encoders.retain(|t| !t.is_finished());
            let users = self.open_encoders.clone();
            self.in_flight_rings[self.frame_slot].push((users, old_ring));
        }
        self.ubo_ring.write_bytes(gpu, bytes)
    }

    fn build_transient_bg(
        &mut self,
        gpu: &mut GpuDevice,
        view_slice: RingSlice,
        resolve_slice: RingSlice,
        post_target_tex: TextureHandle,
        bloom_tex: TextureHandle,
        fog_tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        let view_sz = u64::try_from(std::mem::size_of::<PostViewUniform2d>()).unwrap_or(96);
        let res_sz = u64::try_from(std::mem::size_of::<PostResolveUniform2d>()).unwrap_or(112);
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "post_resolve_2d_transient_bg".to_owned(),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: view_slice.buffer,
                        offset: view_slice.offset,
                        size: Some(view_sz),
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: resolve_slice.buffer,
                        offset: resolve_slice.offset,
                        size: Some(res_sz),
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(post_target_tex),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Texture(bloom_tex),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Texture(fog_tex),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::Sampler(self.linear_sampler),
                },
            ],
        })?;
        self.in_flight_bgs[self.frame_slot].push(bg);
        Ok(bg)
    }

    /// Encodes fused `PostResolve` from `post_target_tex` onto `output_tex` (`dst_format`)
    /// inside an existing [`FrameEncoder`] without submitting mid-frame.
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        post_target_tex: TextureHandle,
        output_tex: TextureHandle,
        dst_format: TextureFormat,
        view: &PostViewUniform2d,
        resolve: &PostResolveUniform2d,
        bloom_glow_tex: Option<TextureHandle>,
        fog_noise_tex: Option<TextureHandle>,
    ) -> Result<(), GpuError> {
        self.encode_with_clear_and_scissor(
            gpu,
            enc,
            post_target_tex,
            output_tex,
            dst_format,
            view,
            resolve,
            bloom_glow_tex,
            fog_noise_tex,
            ClearColor::BLACK,
            None,
        )
    }

    /// Variant of [`Self::encode`] clearing `output_tex` to `clear_color` (e.g. letterbox
    /// `bar_clear_color`) and scissoring the fullscreen resolve draw to `scissor_rect_px`
    /// (`ZoomFrame2d::base_scissor_px` `ADR-0009` §10 parity).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_with_clear_and_scissor(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        post_target_tex: TextureHandle,
        output_tex: TextureHandle,
        dst_format: TextureFormat,
        view: &PostViewUniform2d,
        resolve: &PostResolveUniform2d,
        bloom_glow_tex: Option<TextureHandle>,
        fog_noise_tex: Option<TextureHandle>,
        clear_color: ClearColor,
        scissor_rect_px: Option<[u32; 4]>,
    ) -> Result<(), GpuError> {
        let pipe = self.ensure_pipeline(gpu, dst_format)?;
        let token = enc.lifecycle_token();
        if !self.open_encoders.iter().any(|t| t.same_encoder(&token)) {
            self.open_encoders.push(token);
        }
        let view_slice = self.alloc_uniform_slice(gpu, bytemuck::bytes_of(view))?;
        let resolve_slice = self.alloc_uniform_slice(gpu, bytemuck::bytes_of(resolve))?;
        let bloom_tex = bloom_glow_tex.unwrap_or(self.dummy_black_tex);
        let fog_tex = fog_noise_tex.unwrap_or(self.dummy_white_tex);
        let bg = self.build_transient_bg(
            gpu,
            view_slice,
            resolve_slice,
            post_target_tex,
            bloom_tex,
            fog_tex,
        )?;
        let (out_w, out_h) = gpu.texture_dimensions(output_tex)?;
        let clipped_scissor = scissor_rect_px.map(|sc| {
            crate::composite::intersect_scissor_2d(sc, [0, 0, out_w, out_h], [out_w, out_h])
        });
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "post_resolve_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(output_tex, clear_color)],
                depth_attachment: None,
            },
            |rp| {
                match clipped_scissor {
                    None => {
                        rp.set_pipeline(pipe)?;
                        rp.set_bind_group(0, bg)?;
                        rp.draw(0..3, 0..1);
                    }
                    Some(Some([sx, sy, sw, sh])) => {
                        rp.set_scissor_rect(sx, sy, sw, sh);
                        rp.set_pipeline(pipe)?;
                        rp.set_bind_group(0, bg)?;
                        rp.draw(0..3, 0..1);
                    }
                    Some(None) => {}
                }
                Ok(())
            },
        )
    }

    /// Executes fused `PostResolve` from `post_target_tex` onto `output_tex` (`dst_format`).
    #[allow(clippy::too_many_arguments)]
    pub fn apply(
        &mut self,
        gpu: &mut GpuDevice,
        post_target_tex: TextureHandle,
        output_tex: TextureHandle,
        dst_format: TextureFormat,
        view: &PostViewUniform2d,
        resolve: &PostResolveUniform2d,
        bloom_glow_tex: Option<TextureHandle>,
        fog_noise_tex: Option<TextureHandle>,
    ) -> Result<(), GpuError> {
        let pipe = self.ensure_pipeline(gpu, dst_format)?;
        gpu.write_buffer(self.view_ubo, 0, bytemuck::bytes_of(view))?;
        gpu.write_buffer(self.resolve_ubo, 0, bytemuck::bytes_of(resolve))?;

        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "post_resolve_2d_frame_bg".to_owned(),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: self.view_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Buffer {
                        buffer: self.resolve_ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Texture(post_target_tex),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::Texture(
                        bloom_glow_tex.unwrap_or(self.dummy_black_tex),
                    ),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: BindingResource::Texture(
                        fog_noise_tex.unwrap_or(self.dummy_white_tex),
                    ),
                },
                BindGroupEntry {
                    binding: 5,
                    resource: BindingResource::Sampler(self.linear_sampler),
                },
            ],
        })?;

        let mut enc = gpu.create_encoder("post_resolve_2d");
        let pass_res = enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "post_resolve_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    output_tex,
                    ClearColor::BLACK,
                )],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(pipe)?;
                rp.set_bind_group(0, bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        );
        let submit_res = if pass_res.is_ok() {
            gpu.try_submit(enc)
        } else {
            Ok(())
        };
        let _ = gpu.destroy_bind_group(bg);
        pass_res?;
        submit_res
    }

    /// Releases all GPU resources owned by this pass.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for slot in &mut self.in_flight_bgs {
            for bg in slot.drain(..) {
                let _ = gpu.destroy_bind_group(bg);
            }
        }
        for slot in &mut self.in_flight_rings {
            for (_, ring) in slot.drain(..) {
                let _ = ring.destroy(gpu);
            }
        }
        let _ = self.ubo_ring.destroy(gpu);
        for p in [
            self.pipe_srgb.take(),
            self.pipe_bgra8.take(),
            self.pipe_bgra8_srgb.take(),
        ]
        .into_iter()
        .flatten()
        {
            let _ = gpu.destroy_render_pipeline(p);
        }
        let _ = gpu.destroy_render_pipeline(self.pipe_rgba8);
        let _ = gpu.destroy_shader(self.shader);
        let _ = gpu.destroy_bind_group_layout(self.bgl);
        let _ = gpu.destroy_texture(self.dummy_white_tex);
        let _ = gpu.destroy_texture(self.dummy_black_tex);
        let _ = gpu.destroy_sampler(self.linear_sampler);
        let _ = gpu.destroy_buffer(self.resolve_ubo);
        let _ = gpu.destroy_buffer(self.view_ubo);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::mem::{offset_of, size_of};

    use super::*;

    #[test]
    fn post_view_light_instance_and_resolve_uniform_layouts_match_origin_main() {
        assert_eq!(size_of::<PostViewUniform2d>(), 96);
        assert_eq!(offset_of!(PostViewUniform2d, surface_size), 0);
        assert_eq!(offset_of!(PostViewUniform2d, px_per_logical), 8);
        assert_eq!(offset_of!(PostViewUniform2d, dst_origin), 16);
        assert_eq!(offset_of!(PostViewUniform2d, dst_size), 24);
        assert_eq!(offset_of!(PostViewUniform2d, shift), 32);
        assert_eq!(offset_of!(PostViewUniform2d, texel_upscale), 40);
        assert_eq!(offset_of!(PostViewUniform2d, zoom), 44);
        assert_eq!(offset_of!(PostViewUniform2d, scene_origin), 48);
        assert_eq!(offset_of!(PostViewUniform2d, sub_texel_frac), 56);
        assert_eq!(offset_of!(PostViewUniform2d, scene_size), 64);
        assert_eq!(offset_of!(PostViewUniform2d, globals), 80);

        assert_eq!(size_of::<LightInstance2d>(), 32);
        assert_eq!(offset_of!(LightInstance2d, center), 0);
        assert_eq!(offset_of!(LightInstance2d, radius), 8);
        assert_eq!(offset_of!(LightInstance2d, bands), 12);
        assert_eq!(offset_of!(LightInstance2d, color), 16);

        assert_eq!(size_of::<PostResolveUniform2d>(), 112);
        assert_eq!(offset_of!(PostResolveUniform2d, flags), 0);
        assert_eq!(offset_of!(PostResolveUniform2d, bloom_l0), 16);
        assert_eq!(offset_of!(PostResolveUniform2d, bloom_params), 32);
        assert_eq!(offset_of!(PostResolveUniform2d, fog_color_opacity), 48);
        assert_eq!(offset_of!(PostResolveUniform2d, fog_params), 64);
        assert_eq!(offset_of!(PostResolveUniform2d, vignette_color_opacity), 80);
        assert_eq!(offset_of!(PostResolveUniform2d, vignette_params), 96);
    }

    #[test]
    fn post_coord_roundtrips_and_banded_light_quantization_invariants() {
        let view_int = PostViewUniform2d {
            surface_size: [64.0, 48.0],
            px_per_logical: [2.0, 2.0],
            dst_origin: [0, 4],
            dst_size: [64, 40],
            shift: [1, -1],
            texel_upscale: 2,
            zoom: 1.0,
            scene_origin: [10.0, 20.0],
            sub_texel_frac: [0.25, 0.75],
            scene_size: [32.0, 20.0],
            _pad: [0.0; 2],
            globals: [0.0; 4],
        };
        for p in [[8.5_f32, 12.5], [31.25, 29.75]] {
            let t = post_pixel_to_texel_2d(&view_int, p);
            let back = post_texel_to_pixel_2d(&view_int, t);
            assert!((back[0] - p[0]).abs() < 1e-4 && (back[1] - p[1]).abs() < 1e-4);
            let w = post_texel_to_world_2d(&view_int, t);
            let t2 = post_world_to_texel_2d(&view_int, w);
            assert!((t2[0] - t[0]).abs() < 1e-4 && (t2[1] - t[1]).abs() < 1e-4);
        }
        assert_eq!(post_visible_rect_2d(&view_int), ([0, 4], [64, 44]));
        assert!(!post_is_visible_2d(&view_int, [10, 2]));
        assert!(post_is_visible_2d(&view_int, [10, 4]));
        assert_eq!(post_logical_px_from_edge_2d(&view_int, [10, 4]), 0.0);
        assert_eq!(post_logical_px_from_edge_2d(&view_int, [10, 6]), 1.0);

        // 4-band pixel-art point light steps cleanly across `0.25`, `0.50`, `0.75`, `1.00`, `0.0`.
        assert_eq!(post_light_band_2d(0.0, 16.0, 4), 1.0);
        assert_eq!(post_light_band_2d(5.0, 16.0, 4), 0.75);
        assert_eq!(post_light_band_2d(9.0, 16.0, 4), 0.50);
        assert_eq!(post_light_band_2d(13.0, 16.0, 4), 0.25);
        assert_eq!(post_light_band_2d(16.0, 16.0, 4), 0.0);
        assert_eq!(post_light_band_2d(f32::NAN, 16.0, 4), 0.0);
    }
}
