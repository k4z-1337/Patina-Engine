//! Resolution-independent GPU Signed-Distance-Field (SDF) vector font baker, text layout, and
//! shader (`ShaderTier::WebGl2Compat` — smooth scaling, crisp outlines, and soft drop shadows at
//! any size across Vulkan, GL, WebGPU, and WebGL2).

use bytemuck::{Pod, Zeroable};
use engine_gpu::{BlendMode, GpuDevice, GpuError};
use serde::{Deserialize, Serialize};

use crate::renderer::Renderer2d;
use crate::sort_key::Layer2d;
use crate::text::{TextAlign2d, ascii_5x7_bitmap};

/// Width & height in texels of each SDF glyph cell in the built-in atlas (`16×16`).
pub const SDF_FONT_CELL_DIM: u32 = 16;
/// Columns in the built-in SDF ASCII atlas (`16 × 6 = 96` cells for `0x20..=0x7F`).
pub const SDF_FONT_ATLAS_COLS: u32 = 16;
/// Rows in the built-in SDF ASCII atlas.
pub const SDF_FONT_ATLAS_ROWS: u32 = 6;
/// Default maximum instanced SDF glyph quads per frame.
pub const MAX_SDF_GLYPHS_2D: u32 = 2048;

/// Handle to a linearly filtered SDF font atlas registered in [`Renderer2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SdfFontHandle2d(pub(crate) u32);

impl SdfFontHandle2d {
    /// Fixed-width atlas slot index.
    #[must_use]
    pub const fn index(self) -> u32 {
        self.0
    }
}

/// Visual and layout styling for resolution-independent GPU SDF text emitted by [`SdfFont2d`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SdfTextStyle2d {
    /// Target visual glyph height in world pixels (supports any fractional size, e.g. `12.5`..`140.0`).
    pub font_size_px: f32,
    /// Linear RGBA interior glyph fill color.
    pub fill_rgba: [f32; 4],
    /// Crisp outer border outline thickness in SDF units (`0.0` = none, `0.08..=0.22` = bold outline).
    pub outline_width_sdf: f32,
    /// Linear RGBA outline stroke color.
    pub outline_rgba: [f32; 4],
    /// Drop shadow offset in world pixels (`[0.0, 0.0]` or `alpha == 0.0` disables shadow).
    pub shadow_offset_px: [f32; 2],
    /// Linear RGBA soft drop shadow color.
    pub shadow_rgba: [f32; 4],
    /// Extra edge softness in SDF units (`0.0` = razor-crisp automatic `fwidth` anti-aliasing).
    pub softness: f32,
    /// Horizontal text alignment.
    pub align: TextAlign2d,
    /// Optional word-wrap width in world pixels.
    pub max_width_px: Option<f32>,
    /// Extra vertical spacing added between lines in world pixels.
    pub extra_line_spacing_px: f32,
    /// Logical render layer (`Layer2d::UI` composites crisp & unlit over 2D lighting/post-FX).
    pub layer: Layer2d,
    /// Painter/Y-sort coordinate matching [`crate::Sprite2d::sort_y`].
    pub sort_y: f32,
}

impl Default for SdfTextStyle2d {
    fn default() -> Self {
        Self {
            font_size_px: 20.0,
            fill_rgba: [1.0, 1.0, 1.0, 1.0],
            outline_width_sdf: 0.0,
            outline_rgba: [0.0, 0.0, 0.0, 0.0],
            shadow_offset_px: [0.0, 0.0],
            shadow_rgba: [0.0, 0.0, 0.0, 0.0],
            softness: 0.0,
            align: TextAlign2d::Left,
            max_width_px: None,
            extra_line_spacing_px: 0.0,
            layer: Layer2d::UI,
            sort_y: 0.0,
        }
    }
}

/// One positioned SDF vector glyph quad submitted to [`Renderer2d::render_scene_2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SdfGlyphQuad2d {
    /// Registered linearly filtered SDF font atlas handle.
    pub font: SdfFontHandle2d,
    /// Top-left quad position in world pixels.
    pub pos_px: [f32; 2],
    /// Drawn quad width & height in world pixels.
    pub size_px: [f32; 2],
    /// Atlas UV rectangle `[u0, v0, u1, v1]` of this glyph cell.
    pub uv_rect: [f32; 4],
    /// Linear RGBA interior glyph fill color.
    pub fill_rgba: [f32; 4],
    /// Linear RGBA outline stroke color.
    pub outline_rgba: [f32; 4],
    /// Linear RGBA drop shadow color.
    pub shadow_rgba: [f32; 4],
    /// Outline thickness in SDF units (`0.0..=0.35`).
    pub outline_width_sdf: f32,
    /// Drop shadow offset in UV space `(du, dv)` derived from `shadow_offset_px`.
    pub shadow_offset_uv: [f32; 2],
    /// Extra edge softness in SDF units.
    pub softness: f32,
    /// Logical render layer.
    pub layer: Layer2d,
    /// Painter/Y-sort coordinate.
    pub sort_y: f32,
    /// Optional render-target pixel scissor rectangle `[x, y, width, height]` (`None` = full viewport).
    pub clip_rect_px: Option<[u32; 4]>,
    /// Deterministic tie-breaker ID.
    pub stable_id: u64,
}

impl SdfGlyphQuad2d {
    /// Assigns an optional hardware scissor clip rectangle `[x, y, width, height]` in target pixels.
    #[must_use]
    pub const fn with_clip_rect(mut self, clip_rect_px: Option<[u32; 4]>) -> Self {
        self.clip_rect_px = clip_rect_px;
        self
    }
}

/// GPU per-instance SDF glyph payload (`96` bytes, `VertexStepMode::Instance`).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuSdfGlyph2d {
    /// `[x, y, w, h]` in world pixels.
    pub pos_size: [f32; 4],
    /// `[u0, v0, u1, v1]` normalized atlas cell UV bounds.
    pub uv_rect: [f32; 4],
    /// Linear RGBA interior fill color.
    pub fill_rgba: [f32; 4],
    /// Linear RGBA outline border color.
    pub outline_rgba: [f32; 4],
    /// Linear RGBA drop shadow color.
    pub shadow_rgba: [f32; 4],
    /// `[outline_width_sdf, shadow_off_u, shadow_off_v, softness]`.
    pub params: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<GpuSdfGlyph2d>() == 96);
};

/// Packs an [`SdfGlyphQuad2d`] into its `96`-byte GPU instance struct relative to `cam_origin_f64`
/// (exact `f64` camera-relative subtraction for `+100 km` precision), sanitizing any non-finite
/// float lanes.
#[must_use]
pub fn pack_gpu_sdf_glyph_rel(g: &SdfGlyphQuad2d, cam_origin_f64: [f64; 2]) -> GpuSdfGlyph2d {
    let f = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
    let clamp_f = |v: f32, lo: f32, hi: f32, fallback: f32| {
        if v.is_finite() {
            v.clamp(lo, hi)
        } else {
            fallback
        }
    };
    let clean_rgba = |c: [f32; 4]| {
        [
            clamp_f(c[0], 0.0, 1.0, 0.0),
            clamp_f(c[1], 0.0, 1.0, 0.0),
            clamp_f(c[2], 0.0, 1.0, 0.0),
            clamp_f(c[3], 0.0, 1.0, 0.0),
        ]
    };
    let ox = if cam_origin_f64[0].is_finite() {
        cam_origin_f64[0]
    } else {
        0.0
    };
    let oy = if cam_origin_f64[1].is_finite() {
        cam_origin_f64[1]
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let gx = if g.pos_px[0].is_finite() {
        (f64::from(g.pos_px[0]) - ox) as f32
    } else {
        0.0
    };
    #[allow(clippy::cast_possible_truncation)]
    let gy = if g.pos_px[1].is_finite() {
        (f64::from(g.pos_px[1]) - oy) as f32
    } else {
        0.0
    };
    GpuSdfGlyph2d {
        pos_size: [
            gx,
            gy,
            clamp_f(g.size_px[0], 0.0, 16_384.0, 0.0),
            clamp_f(g.size_px[1], 0.0, 16_384.0, 0.0),
        ],
        uv_rect: [
            clamp_f(g.uv_rect[0], 0.0, 1.0, 0.0),
            clamp_f(g.uv_rect[1], 0.0, 1.0, 0.0),
            clamp_f(g.uv_rect[2], 0.0, 1.0, 0.0),
            clamp_f(g.uv_rect[3], 0.0, 1.0, 0.0),
        ],
        fill_rgba: clean_rgba(g.fill_rgba),
        outline_rgba: clean_rgba(g.outline_rgba),
        shadow_rgba: clean_rgba(g.shadow_rgba),
        params: [
            clamp_f(g.outline_width_sdf, 0.0, 0.35, 0.0),
            f(g.shadow_offset_uv[0], 0.0),
            f(g.shadow_offset_uv[1], 0.0),
            clamp_f(g.softness, 0.0, 0.25, 0.0),
        ],
    }
}

/// Packs an [`SdfGlyphQuad2d`] into its `96`-byte GPU instance struct at world origin `[0.0, 0.0]`.
#[must_use]
pub fn pack_gpu_sdf_glyph(g: &SdfGlyphQuad2d) -> GpuSdfGlyph2d {
    pack_gpu_sdf_glyph_rel(g, [0.0, 0.0])
}

/// WebGL2 / WebGPU / Vulkan portable GPU SDF vector text shader (`ShaderTier::WebGl2Compat`).
///
/// Outputs premultiplied RGBA `(rgb * a, a)` for crisp outlines and soft drop shadows with zero
/// dark halo fringing under `BlendMode::PremultipliedAlpha`.
pub const SDF_TEXT_2D_WGSL: &str = r#"
struct Camera2dUniform {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> camera: Camera2dUniform;
@group(1) @binding(0) var atlas_tex: texture_2d<f32>;
@group(1) @binding(1) var atlas_samp: sampler;

struct InstIn {
    @location(0) pos_size: vec4<f32>,
    @location(1) uv_rect: vec4<f32>,
    @location(2) fill_rgba: vec4<f32>,
    @location(3) outline_rgba: vec4<f32>,
    @location(4) shadow_rgba: vec4<f32>,
    @location(5) params: vec4<f32>,
};

struct VsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) uv_bounds: vec4<f32>,
    @location(2) fill_rgba: vec4<f32>,
    @location(3) outline_rgba: vec4<f32>,
    @location(4) shadow_rgba: vec4<f32>,
    @location(5) params: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, inst: InstIn) -> VsOut {
    var corners = array<vec2<f32>, 4>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let corner = corners[vid];
    let rel_px = inst.pos_size.xy + corner * inst.pos_size.zw;
    let ndc_x = rel_px.x * camera.origin_inv_size.z * 2.0 - 1.0;
    let ndc_y = 1.0 - rel_px.y * camera.origin_inv_size.w * 2.0;

    var out: VsOut;
    out.clip_pos = vec4<f32>(ndc_x, ndc_y, 0.0, 1.0);
    out.uv = mix(inst.uv_rect.xy, inst.uv_rect.zw, corner);
    out.uv_bounds = inst.uv_rect;
    out.fill_rgba = inst.fill_rgba;
    out.outline_rgba = inst.outline_rgba;
    out.shadow_rgba = inst.shadow_rgba;
    out.params = inst.params;
    return out;
}

fn median3(r: f32, g: f32, b: f32) -> f32 {
    return max(min(r, g), min(max(r, g), b));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let sample_c = textureSample(atlas_tex, atlas_samp, in.uv);
    let sd = median3(sample_c.r, sample_c.g, sample_c.b);
    let sh_uv = clamp(in.uv - in.params.yz, in.uv_bounds.xy, in.uv_bounds.zw);
    let sh_c = textureSample(atlas_tex, atlas_samp, sh_uv);
    let sh_sd = median3(sh_c.r, sh_c.g, sh_c.b);
    let aa = max(fwidth(sd) * 0.75, 0.015) + in.params.w;

    var out_rgb = vec3<f32>(0.0);
    var out_a = 0.0;

    if (in.shadow_rgba.a > 0.0001) {
        let sh_edge = max(0.5 - in.params.x * 0.75, 0.12);
        let sh_aa = max(aa * 2.2, 0.055);
        let sh_cov = smoothstep(sh_edge - sh_aa, sh_edge + sh_aa, sh_sd);
        let sh_a = in.shadow_rgba.a * sh_cov;
        out_rgb = in.shadow_rgba.rgb * sh_a;
        out_a = sh_a;
    }

    let outline_w = max(in.params.x, 0.0);
    if (outline_w > 0.0001 && in.outline_rgba.a > 0.0001) {
        let out_edge = max(0.5 - outline_w, 0.08);
        let out_cov = smoothstep(out_edge - aa, out_edge + aa, sd);
        let oa = in.outline_rgba.a * out_cov;
        out_rgb = in.outline_rgba.rgb * oa + out_rgb * (1.0 - oa);
        out_a = oa + out_a * (1.0 - oa);
    }

    let fill_cov = smoothstep(0.5 - aa, 0.5 + aa, sd);
    let fa = in.fill_rgba.a * fill_cov;
    out_rgb = in.fill_rgba.rgb * fa + out_rgb * (1.0 - fa);
    out_a = fa + out_a * (1.0 - fa);

    if (out_a <= 0.0005) {
        discard;
    }
    return vec4<f32>(out_rgb, out_a);
}
"#;

#[inline]
fn dist_point_to_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let abx = b[0] - a[0];
    let aby = b[1] - a[1];
    let len2 = abx * abx + aby * aby;
    if len2 <= 1e-6 {
        return (p[0] - a[0]).hypot(p[1] - a[1]);
    }
    let t = (((p[0] - a[0]) * abx + (p[1] - a[1]) * aby) / len2).clamp(0.0, 1.0);
    let qx = a[0] + abx * t;
    let qy = a[1] + aby * t;
    (p[0] - qx).hypot(p[1] - qy)
}

#[inline]
fn quantize_sdf_byte(signed_dist: f32, spread: f32) -> u8 {
    // Negative signed_dist = inside -> > 0.5; positive = outside -> < 0.5.
    let eff_spread = if spread.is_finite() {
        spread.clamp(0.5, 4096.0)
    } else {
        4.0
    };
    let sd = if signed_dist.is_finite() {
        signed_dist
    } else {
        0.0
    };
    let norm = (0.5 - sd / (2.0 * eff_spread)).clamp(0.0, 1.0);
    let scaled = (norm * 255.0 + 0.5).floor();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        scaled.clamp(0.0, 255.0) as u8
    }
}

/// Bakes the built-in `256×96` (`16×6` cells of `16×16` texels) continuous stroke-connected SDF
/// font atlas for printable ASCII (`0x20..=0x7E`), connecting adjacent orthogonal & diagonal
/// glyph strokes with smooth capsules for resolution-independent vector rendering.
#[must_use]
pub fn bake_builtin_sdf_font_atlas() -> (u32, u32, Vec<u8>) {
    let atlas_w = SDF_FONT_ATLAS_COLS * SDF_FONT_CELL_DIM;
    let atlas_h = SDF_FONT_ATLAS_ROWS * SDF_FONT_CELL_DIM;
    let total = usize::try_from(u64::from(atlas_w) * u64::from(atlas_h) * 4).unwrap_or(0);
    let mut rgba = vec![0u8; total];
    // Initialize alpha to 255 everywhere and SDF to 0 (far outside).
    for px in rgba.as_chunks_mut::<4>().0 {
        px[3] = 255;
    }

    let cell = SDF_FONT_CELL_DIM;
    let cell_f = f32::from(u16::try_from(cell).unwrap_or(16));
    let stroke_r = 0.52_f32;
    let spread = 3.2_f32;

    let mut segments: Vec<([f32; 2], [f32; 2])> = Vec::with_capacity(32);

    for code in 0x20u8..=0x7Eu8 {
        let ch = char::from(code);
        let rows = ascii_5x7_bitmap(ch);
        let is_on = |gx: i32, gy: i32| -> bool {
            if !(0..5).contains(&gx) || !(0..7).contains(&gy) {
                return false;
            }
            let r = rows[usize::try_from(gy).unwrap_or(0)];
            let bit = u32::try_from(4 - gx).unwrap_or(0);
            ((r >> bit) & 1) != 0
        };

        segments.clear();
        for gy in 0..7i32 {
            for gx in 0..5i32 {
                if !is_on(gx, gy) {
                    continue;
                }
                #[allow(clippy::cast_precision_loss)]
                let p = [gx as f32 + 0.5, gy as f32 + 0.5];
                let mut connected = false;
                // Orthogonal neighbors (+X, +Y)
                if is_on(gx + 1, gy) {
                    segments.push((p, [p[0] + 1.0, p[1]]));
                    connected = true;
                }
                if is_on(gx, gy + 1) {
                    segments.push((p, [p[0], p[1] + 1.0]));
                    connected = true;
                }
                // Diagonal strokes when not bridged orthogonally (gives crisp vector A, V, W, X, O, 0!)
                if is_on(gx + 1, gy + 1) && !is_on(gx + 1, gy) && !is_on(gx, gy + 1) {
                    segments.push((p, [p[0] + 1.0, p[1] + 1.0]));
                    connected = true;
                }
                if is_on(gx - 1, gy + 1) && !is_on(gx - 1, gy) && !is_on(gx, gy + 1) {
                    segments.push((p, [p[0] - 1.0, p[1] + 1.0]));
                    connected = true;
                }
                // Also include isolated dots / endpoints that had no outgoing forward segment
                if !connected {
                    segments.push((p, p));
                }
            }
        }

        let glyph_idx = u32::from(code - 0x20);
        let col = glyph_idx % SDF_FONT_ATLAS_COLS;
        let row = glyph_idx / SDF_FONT_ATLAS_COLS;
        let ox = col * cell;
        let oy = row * cell;

        for ty in 0..cell {
            // Map cell texels [0..16] into glyph grid [-2.0 .. 9.0] horizontally and [-2.0 .. 9.0] vertically
            // so the 5x7 glyph sits centered with generous 3-unit SDF margin all around!
            let vy = (f32::from(u16::try_from(ty).unwrap_or(0)) + 0.5) / cell_f * 11.0 - 2.0;
            for tx in 0..cell {
                let vx = (f32::from(u16::try_from(tx).unwrap_or(0)) + 0.5) / cell_f * 11.0 - 3.0;
                let sd_byte = if segments.is_empty() {
                    0u8
                } else {
                    let mut min_d = f32::INFINITY;
                    for &(a, b) in &segments {
                        min_d = min_d.min(dist_point_to_segment([vx, vy], a, b));
                    }
                    quantize_sdf_byte(min_d - stroke_r, spread)
                };
                let px_i = usize::try_from((oy + ty) * atlas_w + (ox + tx)).unwrap_or(0) * 4;
                rgba[px_i] = sd_byte;
                rgba[px_i + 1] = sd_byte;
                rgba[px_i + 2] = sd_byte;
                rgba[px_i + 3] = 255;
            }
        }
    }

    (atlas_w, atlas_h, rgba)
}

/// Hardened policy cap on `bake_sdf_from_alpha_mask` width or height (`2048` texels).
pub const MAX_SDF_MASK_DIM_2D: u32 = 2048;

/// Bakes an exact Euclidean Signed-Distance-Field `Rgba8Unorm` texture from any single-channel
/// alpha mask (`alpha >= 128` = inside), suitable for runtime baking of external / TrueType glyphs.
///
/// Returns an empty `Vec` if `width` or `height` is `0`, exceeds [`MAX_SDF_MASK_DIM_2D`], or
/// `alpha_mask.len() < width * height`.
#[must_use]
pub fn bake_sdf_from_alpha_mask(
    width: u32,
    height: u32,
    alpha_mask: &[u8],
    spread_px: f32,
) -> Vec<u8> {
    if width == 0 || height == 0 || width > MAX_SDF_MASK_DIM_2D || height > MAX_SDF_MASK_DIM_2D {
        return Vec::new();
    }
    let Ok(w) = usize::try_from(width) else {
        return Vec::new();
    };
    let Ok(h) = usize::try_from(height) else {
        return Vec::new();
    };
    let Some(count) = w.checked_mul(h) else {
        return Vec::new();
    };
    if alpha_mask.len() < count {
        return Vec::new();
    }

    // Separable Felzenszwalb-Huttenlocher exact O(W*H) Euclidean squared distance transform!
    let edt_1d = |f: &[f32], out: &mut [f32], v: &mut [usize], z: &mut [f32]| {
        let n = f.len();
        if n == 0 {
            return;
        }
        let mut k: usize = 0;
        v[0] = 0;
        z[0] = f32::NEG_INFINITY;
        z[1] = f32::INFINITY;
        for q in 1..n {
            #[allow(clippy::cast_precision_loss)]
            let qf = q as f32;
            loop {
                let vk = v[k];
                #[allow(clippy::cast_precision_loss)]
                let vkf = vk as f32;
                let s = ((f[q] + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        let mut k_scan = 0usize;
        for (q, dst) in out.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let qf = q as f32;
            while z[k_scan + 1] < qf {
                k_scan += 1;
            }
            let vk = v[k_scan];
            #[allow(clippy::cast_precision_loss)]
            let d = qf - vk as f32;
            *dst = d * d + f[vk];
        }
    };

    let compute_edt = |inside_is_zero: bool| -> Vec<f32> {
        const INF: f32 = 1e12;
        let mut grid = vec![INF; count];
        for i in 0..count {
            let is_in = alpha_mask[i] >= 128;
            if is_in == inside_is_zero {
                grid[i] = 0.0;
            }
        }
        let max_dim = w.max(h);
        let mut line_in = vec![0.0f32; max_dim];
        let mut line_out = vec![0.0f32; max_dim];
        let mut v = vec![0usize; max_dim];
        let mut z = vec![0.0f32; max_dim + 1];

        // Columns
        for x in 0..w {
            for y in 0..h {
                line_in[y] = grid[y * w + x];
            }
            edt_1d(&line_in[..h], &mut line_out[..h], &mut v[..h], &mut z[..=h]);
            for y in 0..h {
                grid[y * w + x] = line_out[y];
            }
        }
        // Rows
        for y in 0..h {
            let row = y * w;
            line_in[..w].copy_from_slice(&grid[row..row + w]);
            edt_1d(&line_in[..w], &mut line_out[..w], &mut v[..w], &mut z[..=w]);
            grid[row..row + w].copy_from_slice(&line_out[..w]);
        }
        for d2 in &mut grid {
            *d2 = d2.max(0.0).sqrt();
        }
        grid
    };

    let dist_to_inside = compute_edt(true);
    let dist_to_outside = compute_edt(false);
    let mut rgba = vec![0u8; count.saturating_mul(4)];
    for i in 0..count {
        let sd = if alpha_mask[i] >= 128 {
            -(dist_to_outside[i] - 0.5).max(0.0)
        } else {
            (dist_to_inside[i] - 0.5).max(0.0)
        };
        let b = quantize_sdf_byte(sd, spread_px);
        let o = i * 4;
        rgba[o] = b;
        rgba[o + 1] = b;
        rgba[o + 2] = b;
        rgba[o + 3] = 255;
    }
    rgba
}

/// Uploaded GPU SDF vector font ready to emit smooth, resolution-independent text quads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SdfFont2d {
    /// Registered linearly filtered SDF atlas handle inside [`Renderer2d`].
    pub handle: SdfFontHandle2d,
}

impl SdfFont2d {
    /// Bakes and uploads the built-in continuous-stroke ASCII SDF atlas into `renderer`.
    pub fn upload_builtin(
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
    ) -> Result<Self, GpuError> {
        let (w, h, rgba) = bake_builtin_sdf_font_atlas();
        let handle = renderer.register_sdf_font_atlas(gpu, "builtin_sdf_ascii", w, h, &rgba)?;
        Ok(Self { handle })
    }

    #[inline]
    fn clean_font_size_px(style: &SdfTextStyle2d) -> f32 {
        if style.font_size_px.is_finite() {
            style.font_size_px.clamp(4.0, 16_384.0)
        } else {
            16.0
        }
    }

    #[inline]
    fn metrics(style: &SdfTextStyle2d) -> (f32, f32, f32) {
        let size = Self::clean_font_size_px(style);
        let extra = if style.extra_line_spacing_px.is_finite() {
            style.extra_line_spacing_px.clamp(-16_384.0, 16_384.0)
        } else {
            0.0
        };
        // Glyph body spans 7/11 of cell height, so quad_dim scales by 11/7 to hit `font_size_px` cap height.
        let quad_dim = size * (11.0 / 7.0);
        let adv_x = size * (6.2 / 7.0);
        let line_h = (size * 1.25 + extra).max(0.0);
        (quad_dim, adv_x, line_h)
    }

    /// Deterministically wraps `text` into visual lines honoring `\n` and `style.max_width_px`.
    #[must_use]
    pub fn wrap_lines(text: &str, style: &SdfTextStyle2d) -> Vec<String> {
        let (_, adv_x, _) = Self::metrics(style);
        let max_chars = style.max_width_px.filter(|mw| mw.is_finite()).map(|mw| {
            let ratio = (f64::from(mw.max(adv_x)) / f64::from(adv_x.max(1e-4)))
                .floor()
                .clamp(1.0, 1_048_576.0);
            // Bound proven: ratio in [1.0, 1_048_576.0] fits losslessly in u32 and usize.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let c_u32 = ratio as u32;
            usize::try_from(c_u32).unwrap_or(1).max(1)
        });
        let mut lines = Vec::new();
        for para in text.split('\n') {
            let Some(limit) = max_chars else {
                lines.push(para.to_owned());
                continue;
            };
            if para.is_empty() {
                lines.push(String::new());
                continue;
            }
            let mut cur = String::new();
            for word in para.split_whitespace() {
                let w_len = word.chars().count();
                if cur.is_empty() {
                    if w_len <= limit {
                        cur.push_str(word);
                    } else {
                        for ch in word.chars() {
                            if cur.chars().count() >= limit {
                                lines.push(std::mem::take(&mut cur));
                            }
                            cur.push(ch);
                        }
                    }
                } else if cur.chars().count() + 1 + w_len <= limit {
                    cur.push(' ');
                    cur.push_str(word);
                } else {
                    lines.push(std::mem::take(&mut cur));
                    if w_len <= limit {
                        cur.push_str(word);
                    } else {
                        for ch in word.chars() {
                            if cur.chars().count() >= limit {
                                lines.push(std::mem::take(&mut cur));
                            }
                            cur.push(ch);
                        }
                    }
                }
            }
            lines.push(cur);
        }
        lines
    }

    /// Measures `(width_px, height_px)` of wrapped SDF text without allocating GPU quads.
    #[must_use]
    pub fn measure_text_px(text: &str, style: &SdfTextStyle2d) -> [f32; 2] {
        let size = Self::clean_font_size_px(style);
        let (_, adv_x, line_h) = Self::metrics(style);
        let lines = Self::wrap_lines(text, style);
        let max_chars = lines.iter().map(|l| l.chars().count()).max().unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let width = max_chars as f32 * adv_x;
        #[allow(clippy::cast_precision_loss)]
        let height = match lines.len() {
            0 => 0.0,
            1 => size,
            n => (n - 1) as f32 * line_h + size,
        };
        [width, height]
    }

    /// Emits resolution-independent [`SdfGlyphQuad2d`] instances for `text` anchored at `pos_px`.
    pub fn emit_text(
        &self,
        text: &str,
        pos_px: [f32; 2],
        style: &SdfTextStyle2d,
        stable_id_base: u64,
        out: &mut Vec<SdfGlyphQuad2d>,
    ) -> u32 {
        let base_pos = [
            if pos_px[0].is_finite() {
                pos_px[0]
            } else {
                0.0
            },
            if pos_px[1].is_finite() {
                pos_px[1]
            } else {
                0.0
            },
        ];
        let sh_off_px = [
            if style.shadow_offset_px[0].is_finite() {
                style.shadow_offset_px[0]
            } else {
                0.0
            },
            if style.shadow_offset_px[1].is_finite() {
                style.shadow_offset_px[1]
            } else {
                0.0
            },
        ];
        let clean_mw = style.max_width_px.filter(|mw| mw.is_finite());
        let (quad_dim, adv_x, line_h) = Self::metrics(style);
        let lines = Self::wrap_lines(text, style);
        let inv_cols = 1.0 / f32::from(u16::try_from(SDF_FONT_ATLAS_COLS).unwrap_or(16));
        let inv_rows = 1.0 / f32::from(u16::try_from(SDF_FONT_ATLAS_ROWS).unwrap_or(6));
        let pad_x = quad_dim * (3.0 / 11.0);
        let pad_y = quad_dim * (2.0 / 11.0);
        let shadow_off_uv = [
            (sh_off_px[0] / quad_dim) * inv_cols,
            (sh_off_px[1] / quad_dim) * inv_rows,
        ];

        let mut emitted: u32 = 0;
        for (line_idx, line) in lines.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let line_w = line.chars().count() as f32 * adv_x;
            let start_x = match style.align {
                TextAlign2d::Left => base_pos[0],
                TextAlign2d::Center => {
                    if let Some(mw) = clean_mw {
                        base_pos[0] + (mw - line_w) * 0.5
                    } else {
                        base_pos[0] - line_w * 0.5
                    }
                }
                TextAlign2d::Right => {
                    if let Some(mw) = clean_mw {
                        base_pos[0] + (mw - line_w)
                    } else {
                        base_pos[0] - line_w
                    }
                }
            };
            #[allow(clippy::cast_precision_loss)]
            let base_y = base_pos[1] + line_idx as f32 * line_h;

            for (ch_idx, ch) in line.chars().enumerate() {
                if ch == ' ' {
                    continue;
                }
                let code = u32::from(ch);
                let glyph_idx = if (0x20..=0x7E).contains(&code) {
                    code - 0x20
                } else {
                    u32::from(b'?' - 0x20)
                };
                let col = glyph_idx % SDF_FONT_ATLAS_COLS;
                let row = glyph_idx / SDF_FONT_ATLAS_COLS;
                let u0 = f32::from(u16::try_from(col).unwrap_or(0)) * inv_cols;
                let v0 = f32::from(u16::try_from(row).unwrap_or(0)) * inv_rows;
                let u1 = u0 + inv_cols;
                let v1 = v0 + inv_rows;
                #[allow(clippy::cast_precision_loss)]
                let gx = start_x + ch_idx as f32 * adv_x - pad_x;
                let gy = base_y - pad_y;
                out.push(SdfGlyphQuad2d {
                    font: self.handle,
                    pos_px: [gx, gy],
                    size_px: [quad_dim, quad_dim],
                    uv_rect: [u0, v0, u1, v1],
                    fill_rgba: style.fill_rgba,
                    outline_rgba: style.outline_rgba,
                    shadow_rgba: style.shadow_rgba,
                    outline_width_sdf: style.outline_width_sdf,
                    shadow_offset_uv: shadow_off_uv,
                    softness: style.softness,
                    layer: style.layer,
                    sort_y: style.sort_y,
                    clip_rect_px: None,
                    stable_id: stable_id_base.saturating_add(u64::from(emitted)),
                });
                emitted = emitted.saturating_add(1);
            }
        }
        emitted
    }
}

/// Blend mode used by the SDF vector text pipeline (premultiplied alpha).
pub(crate) const SDF_TEXT_BLEND: BlendMode = BlendMode::PremultipliedAlpha;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_sdf_atlas_and_exact_edt_mask_baker_produce_smooth_signed_distances() {
        let (w, h, rgba) = bake_builtin_sdf_font_atlas();
        assert_eq!(w, 256);
        assert_eq!(h, 96);
        assert_eq!(rgba.len(), 256 * 96 * 4);

        // Glyph 'X' (0x58, index 56 = row 3, col 8): center texel (8, 8) sits on the diagonal cross -> inside (> 135)!
        let col = (u32::from(b'X' - 0x20)) % 16;
        let row = (u32::from(b'X' - 0x20)) / 16;
        let sample = |tx: u32, ty: u32| -> u8 {
            let x = col * 16 + tx;
            let y = row * 16 + ty;
            rgba[usize::try_from((y * w + x) * 4).unwrap()]
        };
        assert!(
            sample(8, 8) > 135,
            "center of continuous stroke 'X' must be inside SDF (> 135), got {}",
            sample(8, 8)
        );
        assert!(
            sample(0, 0) < 110,
            "corner of cell must be outside SDF (< 110), got {}",
            sample(0, 0)
        );

        // Exact O(W*H) Euclidean distance transform baker on a 32x32 disk mask (radius 8).
        let mut mask = vec![0u8; 32 * 32];
        for y in 0..32i32 {
            for x in 0..32i32 {
                let d2 = (x - 16) * (x - 16) + (y - 16) * (y - 16);
                if d2 <= 64 {
                    mask[usize::try_from(y * 32 + x).unwrap()] = 255;
                }
            }
        }
        let baked = bake_sdf_from_alpha_mask(32, 32, &mask, 8.0);
        let center_sd = baked[(16 * 32 + 16) * 4];
        let edge_sd = baked[(16 * 32 + 24) * 4];
        let outside_sd = baked[(16 * 32 + 28) * 4];
        assert!(
            center_sd > 220 && (115..=145).contains(&edge_sd) && outside_sd < 90,
            "EDT SDF must monotonically cross 128 at boundary: center={center_sd} edge={edge_sd} out={outside_sd}"
        );

        // Measure + emit text layout check
        let font = SdfFont2d {
            handle: SdfFontHandle2d(0),
        };
        let style = SdfTextStyle2d {
            font_size_px: 28.0,
            max_width_px: Some(120.0),
            align: TextAlign2d::Center,
            ..SdfTextStyle2d::default()
        };
        let dims = SdfFont2d::measure_text_px("PATINA VECTOR", &style);
        assert!(
            dims[0] > 40.0 && dims[1] > 40.0,
            "wrapped 2-line dims: {dims:?}"
        );
        let mut quads = Vec::new();
        let n = font.emit_text("PATINA VECTOR", [80.0, 20.0], &style, 10, &mut quads);
        assert_eq!(n, 12); // 13 chars minus 1 space
        assert_eq!(quads.len(), 12);
    }
}
