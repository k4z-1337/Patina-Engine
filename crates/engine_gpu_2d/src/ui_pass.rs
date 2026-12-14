//! Retained integer-scaled UI canvas & premultiplied sRGB-aware composite pass
//! ([`UiTarget2d`], [`UiQuad2d`], [`ExtractedUi2d`], [`UiLayer2dPass`], `RenderPhase2d::Ui`,
//! `ADR-0004` & `ADR-0009` §10, `engine_render::ui_pass` parity).
//!
//! Renders crisp HUD/UI panels, 9-slices ([`crate::NineSlice2d::emit_ui_quads`]), icons, and bars
//! into a lazy `(ui_w + 2) × (ui_h + 2)` `Rgba8Unorm` canvas (`+1` transparent border margin) at
//! an **unzoomed integer UI scale** (`S_ui = config.ui_scale.unwrap_or(unzoomed_world_scale)`),
//! and composites **after** [`crate::CompositeUpscaler2d`] and world post-FX so UI is never
//! corrupted by 3D LUT color grading, screen transitions, fog/vignette, sub-texel camera shifts,
//! or `ViewportConfig2d::zoom_steps`.
//!
//! - **Zero cost when empty:** When [`ExtractedUi2d::quads`] has zero visible quads,
//!   [`UiLayer2dPass`] allocates **zero** `Rgba8Unorm` canvas texture (`canvas_allocated() == false`,
//!   `canvas_texture_bytes() == 0`) and records **zero** GPU render passes.
//! - **WebGL2 (`#version 300 es`) clean:** Both [`UI_CANVAS_QUAD_2D_WGSL`] and
//!   [`UI_COMPOSITE_2D_WGSL`] use `BindingKind::Texture2dUnfilterable` + integer `textureLoad`
//!   (`texelFetch`) with zero sampler objects and zero non-zero `first_instance` draws.

use std::collections::BTreeMap;

use bytemuck::{Pod, Zeroable};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode, BufferRingDesc, BufferUsage,
    ClearColor, ColorAttachment, ColorTarget, ColorTargetState, CullMode, DynamicBufferRing,
    EncoderLifecycleToken, FrameEncoder, GpuDevice, GpuError, LoadOp, PrimitiveTopology,
    RenderPassDesc, RenderPipelineDesc, RenderPipelineHandle, RingSlice, ShaderDesc, ShaderHandle,
    ShaderStages, StoreOp, SurfaceFrame, TextureDesc, TextureFormat, TextureHandle, TextureUsage,
    VertexAttribute, VertexBufferLayout, VertexFormat, VertexStepMode,
};
use serde::{Deserialize, Serialize};

use crate::composite::{ViewportConfig2d, ViewportLayout2d};

/// Hardened policy cap on total UI quads processed per frame (`65,536` quads = `3 MiB` instances).
pub const MAX_UI_QUADS_PER_FRAME_2D: u32 = 65_536;

/// Resolved integer-scaled UI canvas dimensions (`ADR-0004` & `ADR-0009` §10;
/// `engine_render::UiTarget` parity).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiTarget2d {
    /// Physical output target dimensions `[width, height]` in pixels (`>= 1`).
    pub surface_size_px: [u32; 2],
    /// Logical UI coordinate-space dimensions `[ui_w, ui_h]` in UI pixels (`surface / scale`, `>= 1`).
    pub logical_size_px: [u32; 2],
    /// Backing `Rgba8Unorm` canvas dimensions `[ui_w + 2, ui_h + 2]` including the 1-texel border margin.
    pub canvas_size_texels: [u32; 2],
    /// Integer UI upscale factor `S_ui >= 1` (independent of [`ViewportConfig2d::zoom_steps`]).
    pub scale: u32,
}

impl UiTarget2d {
    /// Computes the [`UiTarget2d`] for `surface_size_px` from `config` (inheriting the unzoomed
    /// [`ViewportLayout2d`] integer scale when `config.ui_scale` is `None`).
    #[must_use]
    pub fn compute(config: &ViewportConfig2d, surface_size_px: [u32; 2]) -> Self {
        Self::compute_clamped(config, surface_size_px, u32::MAX)
    }

    /// Computes the [`UiTarget2d`] for `surface_size_px`, clamping `canvas_size_texels` within
    /// `max_texture_dimension` (`>= 3`).
    #[must_use]
    pub fn compute_clamped(
        config: &ViewportConfig2d,
        surface_size_px: [u32; 2],
        max_texture_dimension: u32,
    ) -> Self {
        let unzoomed_cfg = ViewportConfig2d {
            zoom_steps: 0,
            ..*config
        };
        let unzoomed = ViewportLayout2d::compute_clamped(
            &unzoomed_cfg,
            surface_size_px,
            max_texture_dimension,
        );
        let scale = config.ui_scale.unwrap_or(unzoomed.scale).max(1);
        Self::from_scale(surface_size_px, scale, max_texture_dimension)
    }

    /// Builds a [`UiTarget2d`] directly from `surface_size_px` and explicit integer `ui_scale`,
    /// clamping `canvas_size_texels` to `max_texture_dimension`.
    #[must_use]
    pub fn from_scale(
        surface_size_px: [u32; 2],
        ui_scale: u32,
        max_texture_dimension: u32,
    ) -> Self {
        let phys_w = surface_size_px[0].max(1);
        let phys_h = surface_size_px[1].max(1);
        let scale = ui_scale.max(1);
        let max_logical = max_texture_dimension.saturating_sub(2).max(1);
        let ui_w = (phys_w / scale).max(1).min(max_logical);
        let ui_h = (phys_h / scale).max(1).min(max_logical);
        Self {
            surface_size_px: [phys_w, phys_h],
            logical_size_px: [ui_w, ui_h],
            canvas_size_texels: [ui_w.saturating_add(2), ui_h.saturating_add(2)],
            scale,
        }
    }

    /// Exact `u64` byte footprint of the `(ui_w + 2) × (ui_h + 2)` `Rgba8Unorm` canvas texture.
    #[must_use]
    pub fn canvas_byte_size(&self) -> u64 {
        u64::from(self.canvas_size_texels[0])
            .saturating_mul(u64::from(self.canvas_size_texels[1]))
            .saturating_mul(4)
    }
}

/// Pure CPU coordinate mapper: maps physical output pixel `[px, py]` to logical UI canvas pixel
/// `[ux, uy]`, returning `None` for negative coordinates or trailing remainder bands
/// (`px >= ui_w * scale` or `py >= ui_h * scale`; `engine_render::ui_pass::ui_source_pixel` parity).
#[must_use]
pub fn ui_source_pixel_2d(target: &UiTarget2d, surface_px: [i32; 2]) -> Option<[i32; 2]> {
    if surface_px[0] < 0 || surface_px[1] < 0 {
        return None;
    }
    let s = i64::from(target.scale.max(1));
    let ux = i64::from(surface_px[0]) / s;
    let uy = i64::from(surface_px[1]) / s;
    if ux < i64::from(target.logical_size_px[0]) && uy < i64::from(target.logical_size_px[1]) {
        Some([
            i32::try_from(ux).unwrap_or(0),
            i32::try_from(uy).unwrap_or(0),
        ])
    } else {
        None
    }
}

/// Authoring record for one retained UI quad in logical [`UiTarget2d`] pixels (top-left `(0, 0)`, `+Y` down).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct UiQuad2d {
    /// Destination rectangle `[x, y, width, height]` in logical UI pixels.
    pub rect_px: [f32; 4],
    /// Normalized `[u0, v0, u1, v1]` source sub-rect inside `texture` (default `[0.0, 0.0, 1.0, 1.0]`).
    pub uv_rect: [f32; 4],
    /// Straight-alpha sRGB tint multiplier `[r, g, b, a]` in `[0.0, 1.0]`.
    pub tint_rgba: [f32; 4],
    /// Optional `Rgba8Unorm` UI sprite/atlas/icon texture (`None` uses the built-in `1×1` opaque white texel).
    pub texture: Option<TextureHandle>,
    /// Optional scissor clip `[x, y, width, height]` in logical UI pixels (`ClipStack2d::current()`).
    pub clip_rect_px: Option<[u32; 4]>,
}

impl UiQuad2d {
    /// Constructs an untextured solid-color UI rectangle `[x, y, width, height]` in logical UI pixels.
    #[must_use]
    pub const fn solid(rect_px: [f32; 4], tint_rgba: [f32; 4]) -> Self {
        Self {
            rect_px,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint_rgba,
            texture: None,
            clip_rect_px: None,
        }
    }

    /// Constructs a textured UI quad `[x, y, width, height]` with normalized `[u0, v0, u1, v1]` UVs.
    #[must_use]
    pub const fn textured(
        texture: TextureHandle,
        rect_px: [f32; 4],
        uv_rect: [f32; 4],
        tint_rgba: [f32; 4],
    ) -> Self {
        Self {
            rect_px,
            uv_rect,
            tint_rgba,
            texture: Some(texture),
            clip_rect_px: None,
        }
    }

    /// Attaches a logical UI scissor clip rectangle `[x, y, width, height]`.
    #[must_use]
    pub const fn with_clip_rect(mut self, clip_rect_px: Option<[u32; 4]>) -> Self {
        self.clip_rect_px = clip_rect_px;
        self
    }
}

/// Frame-extracted UI draw list preserving strict painter's back-to-front submission order.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExtractedUi2d {
    /// Ordered back-to-front UI quads in logical [`UiTarget2d`] pixel coordinates.
    pub quads: Vec<UiQuad2d>,
}

impl ExtractedUi2d {
    /// Creates an empty [`ExtractedUi2d`] draw list.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends one [`UiQuad2d`] in painter's back-to-front order.
    pub fn push(&mut self, quad: UiQuad2d) {
        self.quads.push(quad);
    }

    /// Clears all queued quads while preserving `Vec` capacity.
    pub fn clear(&mut self) {
        self.quads.clear();
    }

    /// Returns `true` when no UI quads are queued.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.quads.is_empty()
    }
}

/// 16-byte vertex uniform for [`UI_CANVAS_QUAD_2D_WGSL`].
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct UiCanvasUniform2d {
    /// `[canvas_width_texels, canvas_height_texels, margin_texels (1.0), 0.0]`.
    pub canvas_size_margin: [f32; 4],
}

/// 48-byte per-instance GPU record for [`UI_CANVAS_QUAD_2D_WGSL`] (`VertexStepMode::Instance`, 3 × `Float32x4`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct UiQuadInstance2d {
    /// Clipped logical UI destination `[x, y, w, h]` (`w > 0, h > 0`).
    pub dst_rect: [f32; 4],
    /// Proportionally clipped normalized UV rectangle `[u0, v0, u1, v1]`.
    pub src_uv_rect: [f32; 4],
    /// Sanitized straight-alpha sRGB tint `[r, g, b, a]` in `[0.0, 1.0]`.
    pub tint: [f32; 4],
}

/// 32-byte composite uniform for [`UI_COMPOSITE_2D_WGSL`] (`engine_render::ui_pass::UiCompositeUniform` parity).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct UiCompositeUniform2d {
    /// Physical output target size `[width, height]` in pixels.
    pub surface_size: [f32; 2],
    /// Logical UI canvas dimensions `[ui_w, ui_h]` (excluding `+2` margin).
    pub ui_size: [i32; 2],
    /// Integer UI upscale factor `S_ui >= 1`.
    pub scale: i32,
    /// `1` when compositing onto an `*Srgb` target (`Rgba8UnormSrgb` / `Bgra8UnormSrgb`), `0` otherwise.
    pub srgb_output: u32,
    /// Explicit 16-byte struct alignment padding.
    pub _pad: [u32; 2],
}

const _: () = {
    assert!(std::mem::size_of::<UiCanvasUniform2d>() == 16);
    assert!(std::mem::size_of::<UiQuadInstance2d>() == 48);
    assert!(std::mem::size_of::<UiCompositeUniform2d>() == 32);
};

/// Per-frame execution telemetry returned by [`UiLayer2dPass`].
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct UiLayerStats2d {
    /// `true` when at least 1 visible clipped UI quad was rasterized and composited.
    pub executed: bool,
    /// Total quads submitted in [`ExtractedUi2d::quads`].
    pub quads_submitted: u32,
    /// Visible clipped quads uploaded and drawn into `ui_canvas`.
    pub quads_drawn: u32,
    /// Contiguous texture-batched instanced draw calls issued in the canvas pass.
    pub canvas_draw_batches: u32,
    /// Total GPU draw calls issued (`canvas_draw_batches + 1` when `executed`, `0` when empty).
    pub draw_calls: u32,
    /// Logical UI dimensions `[ui_w, ui_h]`.
    pub ui_logical_size_px: [u32; 2],
    /// Backing `Rgba8Unorm` canvas dimensions `[ui_w + 2, ui_h + 2]`.
    pub canvas_size_texels: [u32; 2],
    /// Integer UI upscale factor `S_ui >= 1`.
    pub ui_scale: u32,
}

/// `ShaderTier::WebGl2Compat` (`#version 300 es`) instanced UI canvas shader (`textureLoad` nearest,
/// zero samplers; `BlendMode::AlphaBlend` over transparent black inductively builds premultiplied sRGB).
pub const UI_CANVAS_QUAD_2D_WGSL: &str = r#"
struct UiCanvasUniform2d {
    canvas_size_margin: vec4<f32>,
};

@group(0) @binding(0) var<uniform> canvas_u: UiCanvasUniform2d;
@group(0) @binding(1) var quad_tex: texture_2d<f32>;

struct UiQuadVsOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) tint: vec4<f32>,
};

@vertex
fn vs_ui_quad(
    @builtin(vertex_index) vid: u32,
    @location(0) dst_rect: vec4<f32>,
    @location(1) src_uv_rect: vec4<f32>,
    @location(2) tint: vec4<f32>,
) -> UiQuadVsOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 0.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(0.0, 1.0),
    );
    let c = corners[vid % 6u];
    let margin = canvas_u.canvas_size_margin.z;
    let canvas_wh = max(canvas_u.canvas_size_margin.xy, vec2<f32>(1.0, 1.0));
    let px = dst_rect.xy + c * dst_rect.zw + vec2<f32>(margin, margin);
    let ndc = vec2<f32>(
        (px.x / canvas_wh.x) * 2.0 - 1.0,
        1.0 - (px.y / canvas_wh.y) * 2.0,
    );
    var out: UiQuadVsOut;
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = mix(src_uv_rect.xy, src_uv_rect.zw, c);
    out.tint = clamp(tint, vec4<f32>(0.0), vec4<f32>(1.0));
    return out;
}

@fragment
fn fs_ui_quad(in: UiQuadVsOut) -> @location(0) vec4<f32> {
    let dims_u = textureDimensions(quad_tex);
    let dims_i = max(vec2<i32>(dims_u), vec2<i32>(1, 1));
    let dims_f = vec2<f32>(f32(dims_i.x), f32(dims_i.y));
    let texel = clamp(
        vec2<i32>(floor(in.uv * dims_f)),
        vec2<i32>(0, 0),
        dims_i - vec2<i32>(1, 1),
    );
    let sample_c = textureLoad(quad_tex, texel, 0);
    let out_c = sample_c * in.tint;
    if (out_c.a <= 0.0) {
        discard;
    }
    return out_c;
}
"#;

/// `ShaderTier::WebGl2Compat` (`#version 300 es`) premultiplied-alpha integer UI composite shader
/// (`crates/engine_render/src/shaders/ui_composite.wgsl` parity).
pub const UI_COMPOSITE_2D_WGSL: &str = r#"
struct UiCompositeUniform2d {
    surface_size: vec2<f32>,
    ui_size: vec2<i32>,
    scale: i32,
    srgb_output: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: UiCompositeUniform2d;
@group(0) @binding(1) var ui_canvas: texture_2d<f32>;

struct VsOut {
    @builtin(position) position: vec4<f32>,
    @location(0) pixel: vec2<f32>,
};

@vertex
fn vs_ui_composite(@builtin(vertex_index) vertex_index: u32) -> VsOut {
    let x = f32(i32(vertex_index & 1u) * 4 - 1);
    let y = f32(i32(vertex_index & 2u) * 2 - 1);
    var out: VsOut;
    out.position = vec4<f32>(x, y, 0.0, 1.0);
    let uv = vec2<f32>((x + 1.0) * 0.5, (1.0 - y) * 0.5);
    out.pixel = uv * params.surface_size;
    return out;
}

fn srgb_to_linear_ch(c: f32) -> f32 {
    if (c <= 0.04045) {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        srgb_to_linear_ch(c.r),
        srgb_to_linear_ch(c.g),
        srgb_to_linear_ch(c.b),
    );
}

@fragment
fn fs_ui_composite(in: VsOut) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.pixel));
    let s = max(params.scale, 1);
    let ui = p / s;
    if (ui.x < 0 || ui.y < 0 || ui.x >= params.ui_size.x || ui.y >= params.ui_size.y) {
        discard;
    }
    let color = textureLoad(ui_canvas, ui + vec2<i32>(1, 1), 0);
    if (color.a <= 0.0) {
        discard;
    }
    if (params.srgb_output != 0u) {
        let straight = clamp(color.rgb / color.a, vec3<f32>(0.0), vec3<f32>(1.0));
        return vec4<f32>(srgb_to_linear(straight) * color.a, color.a);
    }
    return color;
}
"#;

pub(crate) fn clip_ui_quad_2d(
    quad: &UiQuad2d,
    logical_size_px: [u32; 2],
    fallback_white: TextureHandle,
) -> Option<(TextureHandle, UiQuadInstance2d)> {
    if !quad.rect_px.iter().all(|v| v.is_finite()) || !quad.uv_rect.iter().all(|v| v.is_finite()) {
        return None;
    }
    let sanitize_ch = |c: f32| -> f32 {
        if c.is_finite() {
            c.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let tint = [
        sanitize_ch(quad.tint_rgba[0]),
        sanitize_ch(quad.tint_rgba[1]),
        sanitize_ch(quad.tint_rgba[2]),
        sanitize_ch(quad.tint_rgba[3]),
    ];
    if tint[3] <= 0.0 {
        return None;
    }
    let x0 = f64::from(quad.rect_px[0]);
    let y0 = f64::from(quad.rect_px[1]);
    let w = f64::from(quad.rect_px[2]);
    let h = f64::from(quad.rect_px[3]);
    if w <= 1.0e-6 || h <= 1.0e-6 {
        return None;
    }
    let x1 = x0 + w;
    let y1 = y0 + h;

    let mut bound_x0 = 0.0_f64;
    let mut bound_y0 = 0.0_f64;
    let mut bound_x1 = f64::from(logical_size_px[0].max(1));
    let mut bound_y1 = f64::from(logical_size_px[1].max(1));

    if let Some([cx, cy, cw, ch]) = quad.clip_rect_px {
        if cw == 0 || ch == 0 {
            return None;
        }
        let cx0 = f64::from(cx);
        let cy0 = f64::from(cy);
        let cx1 = cx0 + f64::from(cw);
        let cy1 = cy0 + f64::from(ch);
        bound_x0 = bound_x0.max(cx0);
        bound_y0 = bound_y0.max(cy0);
        bound_x1 = bound_x1.min(cx1);
        bound_y1 = bound_y1.min(cy1);
    }

    let cx0 = x0.max(bound_x0);
    let cy0 = y0.max(bound_y0);
    let cx1 = x1.min(bound_x1);
    let cy1 = y1.min(bound_y1);
    if cx1 - cx0 <= 1.0e-6 || cy1 - cy0 <= 1.0e-6 {
        return None;
    }

    let tx0 = ((cx0 - x0) / w).clamp(0.0, 1.0);
    let tx1 = ((cx1 - x0) / w).clamp(0.0, 1.0);
    let ty0 = ((cy0 - y0) / h).clamp(0.0, 1.0);
    let ty1 = ((cy1 - y0) / h).clamp(0.0, 1.0);

    let u0 = f64::from(quad.uv_rect[0]);
    let v0 = f64::from(quad.uv_rect[1]);
    let u1 = f64::from(quad.uv_rect[2]);
    let v1 = f64::from(quad.uv_rect[3]);

    let cu0 = u0 + (u1 - u0) * tx0;
    let cu1 = u0 + (u1 - u0) * tx1;
    let cv0 = v0 + (v1 - v0) * ty0;
    let cv1 = v0 + (v1 - v0) * ty1;

    let tex = quad.texture.unwrap_or(fallback_white);
    #[allow(clippy::cast_possible_truncation)]
    let inst = UiQuadInstance2d {
        dst_rect: [
            cx0 as f32,
            cy0 as f32,
            (cx1 - cx0) as f32,
            (cy1 - cy0) as f32,
        ],
        src_uv_rect: [cu0 as f32, cv0 as f32, cu1 as f32, cv1 as f32],
        tint,
    };
    Some((tex, inst))
}

fn srgb_to_linear_f64_2d(c: f64) -> f64 {
    let cl = c.clamp(0.0, 1.0);
    if cl <= 0.04045 {
        cl / 12.92
    } else {
        ((cl + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_to_srgb_u8_2d(v: f64) -> u8 {
    let cl = v.clamp(0.0, 1.0);
    let s = if cl <= 0.003_130_8 {
        cl * 12.92
    } else {
        1.055 * cl.powf(1.0 / 2.4) - 0.055
    };
    let q = (s * 255.0).round().clamp(0.0, 255.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        q as u8
    }
}

fn quantize_u8_2d(v: f64) -> u8 {
    let q = (v.clamp(0.0, 1.0) * 255.0).round().clamp(0.0, 255.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        q as u8
    }
}

/// Pure-Rust CPU reference oracle for [`UI_CANVAS_QUAD_2D_WGSL`]: rasterizes `quads` at pixel
/// centers `(ux + 0.5, uy + 0.5)` into the `(ui_w + 2) × (ui_h + 2)` premultiplied-sRGB `Rgba8Unorm`
/// canvas (`+1` transparent border margin).
#[must_use]
pub fn ui_canvas_rasterize_cpu_2d(
    target: &UiTarget2d,
    quads: &[UiQuad2d],
    textures: &BTreeMap<TextureHandle, ([u32; 2], Vec<u8>)>,
) -> Vec<u8> {
    let cw = usize::try_from(target.canvas_size_texels[0].max(3)).unwrap_or(3);
    let ch = usize::try_from(target.canvas_size_texels[1].max(3)).unwrap_or(3);
    let mut canvas = vec![0_u8; cw.saturating_mul(ch).saturating_mul(4)];
    let dummy_white = TextureHandle::invalid();

    for quad in quads
        .iter()
        .take(usize::try_from(MAX_UI_QUADS_PER_FRAME_2D).unwrap_or(65_536))
    {
        let Some((tex_h, inst)) = clip_ui_quad_2d(quad, target.logical_size_px, dummy_white) else {
            continue;
        };
        let x0 = f64::from(inst.dst_rect[0]);
        let y0 = f64::from(inst.dst_rect[1]);
        let w = f64::from(inst.dst_rect[2]);
        let h = f64::from(inst.dst_rect[3]);
        let x1 = x0 + w;
        let y1 = y0 + h;

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_ux = x0.floor().max(0.0) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_ux = (x1.ceil().max(0.0) as u32).min(target.logical_size_px[0]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let min_uy = y0.floor().max(0.0) as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let max_uy = (y1.ceil().max(0.0) as u32).min(target.logical_size_px[1]);

        let tex_entry = quad.texture.and_then(|th| textures.get(&th));
        let _ = tex_h;

        for uy in min_uy..max_uy {
            let py_center = f64::from(uy) + 0.5;
            if py_center < y0 || py_center >= y1 {
                continue;
            }
            let ty = ((py_center - y0) / h).clamp(0.0, 1.0);
            let v = f64::from(inst.src_uv_rect[1])
                + (f64::from(inst.src_uv_rect[3]) - f64::from(inst.src_uv_rect[1])) * ty;

            for ux in min_ux..max_ux {
                let px_center = f64::from(ux) + 0.5;
                if px_center < x0 || px_center >= x1 {
                    continue;
                }
                let tx = ((px_center - x0) / w).clamp(0.0, 1.0);
                let u = f64::from(inst.src_uv_rect[0])
                    + (f64::from(inst.src_uv_rect[2]) - f64::from(inst.src_uv_rect[0])) * tx;

                let sample_rgba = if let Some(([tw, th], bytes)) = tex_entry {
                    let tw_u = (*tw).max(1);
                    let th_u = (*th).max(1);
                    let tw_i = i64::from(tw_u);
                    let th_i = i64::from(th_u);
                    #[allow(clippy::cast_possible_truncation)]
                    let sx = ((u * f64::from(tw_u)).floor() as i64).clamp(0, tw_i - 1);
                    #[allow(clippy::cast_possible_truncation)]
                    let sy = ((v * f64::from(th_u)).floor() as i64).clamp(0, th_i - 1);
                    let idx = usize::try_from((sy * tw_i + sx) * 4).unwrap_or(0);
                    if idx + 4 <= bytes.len() {
                        [
                            f64::from(bytes[idx]) / 255.0,
                            f64::from(bytes[idx + 1]) / 255.0,
                            f64::from(bytes[idx + 2]) / 255.0,
                            f64::from(bytes[idx + 3]) / 255.0,
                        ]
                    } else {
                        [1.0, 1.0, 1.0, 1.0]
                    }
                } else {
                    [1.0, 1.0, 1.0, 1.0]
                };

                let sr = sample_rgba[0] * f64::from(inst.tint[0]);
                let sg = sample_rgba[1] * f64::from(inst.tint[1]);
                let sb = sample_rgba[2] * f64::from(inst.tint[2]);
                let sa = sample_rgba[3] * f64::from(inst.tint[3]);
                if sa <= 0.0 {
                    continue;
                }

                let cx_idx = usize::try_from(ux + 1).unwrap_or(1);
                let cy_idx = usize::try_from(uy + 1).unwrap_or(1);
                let dst_i = (cy_idx * cw + cx_idx) * 4;
                let dr = f64::from(canvas[dst_i]) / 255.0;
                let dg = f64::from(canvas[dst_i + 1]) / 255.0;
                let db = f64::from(canvas[dst_i + 2]) / 255.0;
                let da = f64::from(canvas[dst_i + 3]) / 255.0;

                // Exact `BlendMode::AlphaBlend` (`SrcAlpha / OneMinusSrcAlpha`, `One / OneMinusSrcAlpha`):
                canvas[dst_i] = quantize_u8_2d(sr * sa + dr * (1.0 - sa));
                canvas[dst_i + 1] = quantize_u8_2d(sg * sa + dg * (1.0 - sa));
                canvas[dst_i + 2] = quantize_u8_2d(sb * sa + db * (1.0 - sa));
                canvas[dst_i + 3] = quantize_u8_2d(sa + da * (1.0 - sa));
            }
        }
    }
    canvas
}

/// Pure-Rust CPU reference oracle for [`UI_COMPOSITE_2D_WGSL`]: composites the `(ui_w + 2) × (ui_h + 2)`
/// premultiplied-sRGB `ui_canvas_rgba8` over `base_surface_rgba8` (`BlendMode::PremultipliedAlpha`),
/// honoring `srgb_output` pre-linearization and leaving trailing remainder bands untouched.
pub fn ui_composite_cpu_2d(
    target: &UiTarget2d,
    ui_canvas_rgba8: &[u8],
    base_surface_rgba8: &mut [u8],
    srgb_output: bool,
) {
    let surf_w = target.surface_size_px[0].max(1);
    let surf_h = target.surface_size_px[1].max(1);
    let cw = usize::try_from(target.canvas_size_texels[0].max(3)).unwrap_or(3);
    let ch = usize::try_from(target.canvas_size_texels[1].max(3)).unwrap_or(3);
    if ui_canvas_rgba8.len() < cw.saturating_mul(ch).saturating_mul(4) {
        return;
    }
    let expected_surf = usize::try_from(surf_w)
        .unwrap_or(1)
        .saturating_mul(usize::try_from(surf_h).unwrap_or(1))
        .saturating_mul(4);
    if base_surface_rgba8.len() < expected_surf {
        return;
    }

    for py in 0..surf_h {
        let Ok(py_i32) = i32::try_from(py) else {
            break;
        };
        for px in 0..surf_w {
            let Ok(px_i32) = i32::try_from(px) else {
                break;
            };
            let Some([ux, uy]) = ui_source_pixel_2d(target, [px_i32, py_i32]) else {
                continue;
            };
            let Ok(cx_idx) = usize::try_from(ux + 1) else {
                continue;
            };
            let Ok(cy_idx) = usize::try_from(uy + 1) else {
                continue;
            };
            let src_i = (cy_idx * cw + cx_idx) * 4;
            let sa_u8 = ui_canvas_rgba8[src_i + 3];
            if sa_u8 == 0 {
                continue;
            }
            let sr = f64::from(ui_canvas_rgba8[src_i]) / 255.0;
            let sg = f64::from(ui_canvas_rgba8[src_i + 1]) / 255.0;
            let sb = f64::from(ui_canvas_rgba8[src_i + 2]) / 255.0;
            let sa = f64::from(sa_u8) / 255.0;

            let dst_i = usize::try_from((py * surf_w + px) * 4).unwrap_or(0);
            let dr = f64::from(base_surface_rgba8[dst_i]) / 255.0;
            let dg = f64::from(base_surface_rgba8[dst_i + 1]) / 255.0;
            let db = f64::from(base_surface_rgba8[dst_i + 2]) / 255.0;
            let da = f64::from(base_surface_rgba8[dst_i + 3]) / 255.0;

            if srgb_output {
                let st_r = (sr / sa).clamp(0.0, 1.0);
                let st_g = (sg / sa).clamp(0.0, 1.0);
                let st_b = (sb / sa).clamp(0.0, 1.0);
                let pm_lin_r = srgb_to_linear_f64_2d(st_r) * sa;
                let pm_lin_g = srgb_to_linear_f64_2d(st_g) * sa;
                let pm_lin_b = srgb_to_linear_f64_2d(st_b) * sa;

                let out_lin_r = pm_lin_r + srgb_to_linear_f64_2d(dr) * (1.0 - sa);
                let out_lin_g = pm_lin_g + srgb_to_linear_f64_2d(dg) * (1.0 - sa);
                let out_lin_b = pm_lin_b + srgb_to_linear_f64_2d(db) * (1.0 - sa);
                base_surface_rgba8[dst_i] = linear_to_srgb_u8_2d(out_lin_r);
                base_surface_rgba8[dst_i + 1] = linear_to_srgb_u8_2d(out_lin_g);
                base_surface_rgba8[dst_i + 2] = linear_to_srgb_u8_2d(out_lin_b);
            } else {
                base_surface_rgba8[dst_i] = quantize_u8_2d(sr + dr * (1.0 - sa));
                base_surface_rgba8[dst_i + 1] = quantize_u8_2d(sg + dg * (1.0 - sa));
                base_surface_rgba8[dst_i + 2] = quantize_u8_2d(sb + db * (1.0 - sa));
            }
            base_surface_rgba8[dst_i + 3] = quantize_u8_2d(sa + da * (1.0 - sa));
        }
    }
}

/// GPU pass for `RenderPhase2d::Ui` (`ADR-0004` & `ADR-0009` §10; `engine_render::ui_pass` parity).
///
/// Whether every encoder in `users` has been submitted or dropped.
fn all_finished(users: &[EncoderLifecycleToken]) -> bool {
    users.iter().all(EncoderLifecycleToken::is_finished)
}

/// Allocates **zero** `Rgba8Unorm` canvas texture until a frame submits at least 1 visible UI quad.
pub struct UiLayer2dPass {
    white_tex: TextureHandle,
    quad_bgl: BindGroupLayoutHandle,
    composite_bgl: BindGroupLayoutHandle,
    quad_shader: ShaderHandle,
    composite_shader: ShaderHandle,
    quad_pipeline: RenderPipelineHandle,
    composite_pipelines: Vec<(TextureFormat, RenderPipelineHandle)>,
    inst_ring: DynamicBufferRing,
    ubo_ring: DynamicBufferRing,
    /// Every encoder this pass recorded into that may still be open: more than one can be open
    /// at once (say a viewport and an offscreen capture), and each may use the canvas and ring
    /// slots. Finished ones are dropped whenever the list is read.
    open_encoders: Vec<EncoderLifecycleToken>,
    canvas_tex: Option<(TextureHandle, [u32; 2])>,
    /// Retired resources: frames left, and the encoders that were open (and so may use them)
    /// when they were retired. The countdown starts once all of those have finished.
    retired_bgs: Vec<(u8, Vec<EncoderLifecycleToken>, BindGroupHandle)>,
    retired_rings: Vec<(u8, Vec<EncoderLifecycleToken>, DynamicBufferRing)>,
    retired_canvases: Vec<(u8, Vec<EncoderLifecycleToken>, TextureHandle)>,
    scratch_batches: Vec<(TextureHandle, u32, u32)>,
    scratch_instances: Vec<UiQuadInstance2d>,
}

struct PreparedUiComposite2d {
    comp_pipe: RenderPipelineHandle,
    comp_bg: BindGroupHandle,
    quads_drawn: u32,
    batch_count: u32,
}

impl UiLayer2dPass {
    /// Creates a [`UiLayer2dPass`] on `gpu` (`0` canvas texture bytes allocated until non-empty UI renders).
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let white_tex = gpu.create_texture(&TextureDesc {
            label: "ui_layer_2d_white_1x1".to_owned(),
            width: 1,
            height: 1,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::SAMPLED | TextureUsage::COPY_DST,
            ..TextureDesc::default()
        })?;
        if let Err(err) = gpu.write_texture_2d(white_tex, &[255, 255, 255, 255]) {
            let _ = gpu.destroy_texture(white_tex);
            return Err(err);
        }

        let entries = vec![
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::VERTEX_FRAGMENT,
                kind: BindingKind::UniformBuffer,
                array_count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::FRAGMENT,
                kind: BindingKind::Texture2dUnfilterable,
                array_count: None,
            },
        ];

        let quad_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "ui_layer_2d_quad_bgl".to_owned(),
            entries: entries.clone(),
        }) {
            Ok(l) => l,
            Err(err) => {
                let _ = gpu.destroy_texture(white_tex);
                return Err(err);
            }
        };

        let composite_bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "ui_layer_2d_composite_bgl".to_owned(),
            entries,
        }) {
            Ok(l) => l,
            Err(err) => {
                let _ = gpu.destroy_bind_group_layout(quad_bgl);
                let _ = gpu.destroy_texture(white_tex);
                return Err(err);
            }
        };

        let quad_shader = match gpu.create_shader(&ShaderDesc {
            label: "ui_canvas_quad_2d_wgsl".to_owned(),
            wgsl: UI_CANVAS_QUAD_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_bind_group_layout(composite_bgl);
                let _ = gpu.destroy_bind_group_layout(quad_bgl);
                let _ = gpu.destroy_texture(white_tex);
                return Err(err);
            }
        };

        let composite_shader = match gpu.create_shader(&ShaderDesc {
            label: "ui_composite_2d_wgsl".to_owned(),
            wgsl: UI_COMPOSITE_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_shader(quad_shader);
                let _ = gpu.destroy_bind_group_layout(composite_bgl);
                let _ = gpu.destroy_bind_group_layout(quad_bgl);
                let _ = gpu.destroy_texture(white_tex);
                return Err(err);
            }
        };

        let quad_pipeline = match gpu.create_render_pipeline(&RenderPipelineDesc {
            label: "ui_layer_2d_quad_pipeline".to_owned(),
            shader: quad_shader,
            vertex_entry: "vs_ui_quad".to_owned(),
            fragment_entry: Some("fs_ui_quad".to_owned()),
            bind_group_layouts: vec![quad_bgl],
            vertex_buffers: vec![VertexBufferLayout {
                array_stride: u64::try_from(std::mem::size_of::<UiQuadInstance2d>()).unwrap_or(48),
                step_mode: VertexStepMode::Instance,
                attributes: vec![
                    VertexAttribute {
                        shader_location: 0,
                        offset: 0,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        shader_location: 1,
                        offset: 16,
                        format: VertexFormat::Float32x4,
                    },
                    VertexAttribute {
                        shader_location: 2,
                        offset: 32,
                        format: VertexFormat::Float32x4,
                    },
                ],
            }],
            color_targets: vec![ColorTargetState {
                format: TextureFormat::Rgba8Unorm,
                blend: BlendMode::AlphaBlend,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        }) {
            Ok(p) => p,
            Err(err) => {
                let _ = gpu.destroy_shader(composite_shader);
                let _ = gpu.destroy_shader(quad_shader);
                let _ = gpu.destroy_bind_group_layout(composite_bgl);
                let _ = gpu.destroy_bind_group_layout(quad_bgl);
                let _ = gpu.destroy_texture(white_tex);
                return Err(err);
            }
        };

        let inst_ring = match DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "ui_layer_2d_inst_ring".to_owned(),
                bytes_per_frame: 64 * 48,
                frames_in_flight: 3,
                usage: BufferUsage::VERTEX,
            },
        ) {
            Ok(r) => r,
            Err(err) => {
                let _ = gpu.destroy_render_pipeline(quad_pipeline);
                let _ = gpu.destroy_shader(composite_shader);
                let _ = gpu.destroy_shader(quad_shader);
                let _ = gpu.destroy_bind_group_layout(composite_bgl);
                let _ = gpu.destroy_bind_group_layout(quad_bgl);
                let _ = gpu.destroy_texture(white_tex);
                return Err(err);
            }
        };

        let ubo_ring = match DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "ui_layer_2d_ubo_ring".to_owned(),
                bytes_per_frame: 4096,
                frames_in_flight: 3,
                usage: BufferUsage::UNIFORM,
            },
        ) {
            Ok(r) => r,
            Err(err) => {
                let _ = inst_ring.destroy(gpu);
                let _ = gpu.destroy_render_pipeline(quad_pipeline);
                let _ = gpu.destroy_shader(composite_shader);
                let _ = gpu.destroy_shader(quad_shader);
                let _ = gpu.destroy_bind_group_layout(composite_bgl);
                let _ = gpu.destroy_bind_group_layout(quad_bgl);
                let _ = gpu.destroy_texture(white_tex);
                return Err(err);
            }
        };

        Ok(Self {
            white_tex,
            quad_bgl,
            composite_bgl,
            quad_shader,
            composite_shader,
            quad_pipeline,
            composite_pipelines: Vec::new(),
            inst_ring,
            ubo_ring,
            open_encoders: Vec::new(),
            canvas_tex: None,
            retired_bgs: Vec::new(),
            retired_rings: Vec::new(),
            retired_canvases: Vec::new(),
            scratch_batches: Vec::new(),
            scratch_instances: Vec::new(),
        })
    }

    /// The encoders this pass recorded into that are still open.
    fn open_encoders(&mut self) -> Vec<EncoderLifecycleToken> {
        self.open_encoders.retain(|t| !t.is_finished());
        self.open_encoders.clone()
    }

    /// The open encoders, with `current` (the one recording now) among them.
    fn open_encoders_with(
        &mut self,
        current: &EncoderLifecycleToken,
    ) -> Vec<EncoderLifecycleToken> {
        let mut open = self.open_encoders();
        if !open.iter().any(|t| t.same_encoder(current)) {
            open.push(current.clone());
        }
        open
    }

    /// Advances per-frame instance/uniform buffer rings (once no open encoder is still recording)
    /// and reclaims 3-frame-retired resources from completed frames.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) {
        if self.open_encoders().is_empty() {
            self.inst_ring.begin_frame();
            self.ubo_ring.begin_frame();
        }
        self.retired_bgs.retain_mut(|(left, tok, bg)| {
            if all_finished(tok) {
                *left = left.saturating_sub(1);
                if *left == 0 {
                    let _ = gpu.destroy_bind_group(*bg);
                    return false;
                }
            }
            true
        });
        let mut kept_rings = Vec::with_capacity(self.retired_rings.len());
        for (mut left, tok, ring) in self.retired_rings.drain(..) {
            if all_finished(&tok) {
                left = left.saturating_sub(1);
                if left == 0 {
                    let _ = ring.destroy(gpu);
                    continue;
                }
            }
            kept_rings.push((left, tok, ring));
        }
        self.retired_rings = kept_rings;
        self.retired_canvases.retain_mut(|(left, tok, tex)| {
            if all_finished(tok) {
                *left = left.saturating_sub(1);
                if *left == 0 {
                    let _ = gpu.destroy_texture(*tex);
                    return false;
                }
            }
            true
        });
    }

    /// Returns the active `(ui_w + 2) × (ui_h + 2)` `Rgba8Unorm` UI canvas texture if allocated.
    #[must_use]
    pub fn canvas_texture(&self) -> Option<TextureHandle> {
        self.canvas_tex.map(|(t, _)| t)
    }

    /// Returns `true` when the lazy `(ui_w + 2) × (ui_h + 2)` `Rgba8Unorm` canvas is currently allocated.
    #[must_use]
    pub const fn canvas_allocated(&self) -> bool {
        self.canvas_tex.is_some()
    }

    /// Returns the byte footprint (`u64`) of the currently allocated UI canvas texture (`0` when unallocated).
    #[must_use]
    pub fn canvas_texture_bytes(&self) -> u64 {
        self.canvas_tex.map_or(0, |(_, [w, h])| {
            u64::from(w).saturating_mul(u64::from(h)).saturating_mul(4)
        })
    }

    /// Releases the lazy `(ui_w + 2) × (ui_h + 2)` UI canvas texture when UI transitions back to empty,
    /// retiring in-flight textures safely when an encoder is still open or frames are in flight.
    pub fn release_canvas(&mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some((tex, _)) = self.canvas_tex.take() {
            let open = self.open_encoders();
            if open.is_empty() {
                gpu.destroy_texture(tex)?;
            } else {
                self.retired_canvases.push((3, open, tex));
            }
        }
        self.retired_canvases.retain_mut(|(left, tok, tex)| {
            if all_finished(tok) {
                *left = left.saturating_sub(1);
                if *left == 0 {
                    let _ = gpu.destroy_texture(*tex);
                    return false;
                }
            }
            true
        });
        Ok(())
    }

    fn alloc_ubo_slice(
        &mut self,
        gpu: &mut GpuDevice,
        bytes: &[u8],
        enc_tok: &EncoderLifecycleToken,
    ) -> Result<RingSlice, GpuError> {
        let needed = u64::try_from(bytes.len()).unwrap_or(64);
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
                    label: "ui_layer_2d_ubo_ring_grown".to_owned(),
                    bytes_per_frame: next_bpf,
                    frames_in_flight: 3,
                    usage: BufferUsage::UNIFORM,
                },
            )?;
            let old_ring = std::mem::replace(&mut self.ubo_ring, new_ring);
            let users = self.open_encoders_with(enc_tok);
            self.retired_rings.push((3, users, old_ring));
        }
        self.ubo_ring.write_bytes(gpu, bytes)
    }

    fn ensure_canvas(
        &mut self,
        gpu: &mut GpuDevice,
        canvas_size: [u32; 2],
        enc_tok: &EncoderLifecycleToken,
    ) -> Result<TextureHandle, GpuError> {
        let cw = canvas_size[0].max(3);
        let ch = canvas_size[1].max(3);
        if let Some((tex, sz)) = self.canvas_tex
            && sz == [cw, ch]
        {
            return Ok(tex);
        }

        let tex = gpu.create_texture(&TextureDesc {
            label: "ui_layer_2d_canvas_rgba8".to_owned(),
            width: cw,
            height: ch,
            format: TextureFormat::Rgba8Unorm,
            usage: TextureUsage::RENDER_ATTACHMENT | TextureUsage::SAMPLED | TextureUsage::COPY_SRC,
            ..TextureDesc::default()
        })?;
        if let Some((old_tex, _)) = self.canvas_tex.replace((tex, [cw, ch])) {
            let users = self.open_encoders_with(enc_tok);
            self.retired_canvases.push((3, users, old_tex));
        }
        Ok(tex)
    }

    fn build_transient_quad_bg(
        &mut self,
        gpu: &mut GpuDevice,
        canvas_ubo_slice: RingSlice,
        tex: TextureHandle,
        enc_tok: &EncoderLifecycleToken,
    ) -> Result<(TextureHandle, BindGroupHandle), GpuError> {
        let eff_tex = if tex == self.white_tex || gpu.texture_format(tex).is_ok() {
            tex
        } else {
            self.white_tex
        };
        let ubo_sz = u64::try_from(std::mem::size_of::<UiCanvasUniform2d>()).unwrap_or(16);
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "ui_layer_2d_quad_transient_bg".to_owned(),
            layout: self.quad_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: canvas_ubo_slice.buffer,
                        offset: canvas_ubo_slice.offset,
                        size: Some(ubo_sz),
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(eff_tex),
                },
            ],
        })?;
        let users = self.open_encoders_with(enc_tok);
        self.retired_bgs.push((3, users, bg));
        Ok((eff_tex, bg))
    }

    fn build_transient_composite_bg(
        &mut self,
        gpu: &mut GpuDevice,
        comp_ubo_slice: RingSlice,
        canvas_tex: TextureHandle,
        enc_tok: &EncoderLifecycleToken,
    ) -> Result<BindGroupHandle, GpuError> {
        let ubo_sz = u64::try_from(std::mem::size_of::<UiCompositeUniform2d>()).unwrap_or(32);
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "ui_layer_2d_composite_transient_bg".to_owned(),
            layout: self.composite_bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: comp_ubo_slice.buffer,
                        offset: comp_ubo_slice.offset,
                        size: Some(ubo_sz),
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(canvas_tex),
                },
            ],
        })?;
        let users = self.open_encoders_with(enc_tok);
        self.retired_bgs.push((3, users, bg));
        Ok(bg)
    }

    fn ensure_composite_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        format: TextureFormat,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(&(_, pipe)) = self.composite_pipelines.iter().find(|&&(f, _)| f == format) {
            return Ok(pipe);
        }
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: format!("ui_layer_2d_composite_{format:?}"),
            shader: self.composite_shader,
            vertex_entry: "vs_ui_composite".to_owned(),
            fragment_entry: Some("fs_ui_composite".to_owned()),
            bind_group_layouts: vec![self.composite_bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format,
                blend: BlendMode::PremultipliedAlpha,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.composite_pipelines.push((format, pipe));
        Ok(pipe)
    }

    fn prepare_canvas_and_batches(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target: &UiTarget2d,
        extracted: &ExtractedUi2d,
        dst_format: TextureFormat,
    ) -> Result<Option<PreparedUiComposite2d>, GpuError> {
        if extracted.quads.is_empty() {
            return Ok(None);
        }

        self.scratch_instances.clear();
        self.scratch_batches.clear();
        let white = self.white_tex;
        let cap = usize::try_from(MAX_UI_QUADS_PER_FRAME_2D).unwrap_or(65_536);

        for quad in extracted.quads.iter().take(cap) {
            let Some((tex, inst)) = clip_ui_quad_2d(quad, target.logical_size_px, white) else {
                continue;
            };
            let idx = u32::try_from(self.scratch_instances.len()).unwrap_or(u32::MAX);
            self.scratch_instances.push(inst);
            if let Some(last) = self.scratch_batches.last_mut()
                && last.0 == tex
            {
                last.2 = last.2.saturating_add(1);
            } else {
                self.scratch_batches.push((tex, idx, 1));
            }
        }

        if self.scratch_instances.is_empty() {
            return Ok(None);
        }

        let enc_tok = enc.lifecycle_token();
        if !self.open_encoders.iter().any(|t| t.same_encoder(&enc_tok)) {
            self.open_encoders.push(enc_tok.clone());
        }
        let users = self.open_encoders();

        let inst_bytes = bytemuck::cast_slice(&self.scratch_instances);
        let needed_bytes = u64::try_from(inst_bytes.len()).unwrap_or(u64::MAX);
        if self
            .inst_ring
            .used_in_frame()
            .saturating_add(needed_bytes)
            .saturating_add(16)
            > self.inst_ring.bytes_per_frame()
        {
            let next_bpf = self
                .inst_ring
                .used_in_frame()
                .saturating_add(needed_bytes)
                .saturating_add(16)
                .next_power_of_two()
                .max(64 * 48);
            let new_ring = DynamicBufferRing::new(
                gpu,
                &BufferRingDesc {
                    label: "ui_layer_2d_inst_ring_grown".to_owned(),
                    bytes_per_frame: next_bpf,
                    frames_in_flight: 3,
                    usage: BufferUsage::VERTEX,
                },
            )?;
            let old_ring = std::mem::replace(&mut self.inst_ring, new_ring);
            self.retired_rings.push((3, users, old_ring));
        }
        let slice = self.inst_ring.write_bytes(gpu, inst_bytes)?;

        let canvas_tex = self.ensure_canvas(gpu, target.canvas_size_texels, &enc_tok)?;
        let comp_pipe = self.ensure_composite_pipeline(gpu, dst_format)?;

        #[allow(clippy::cast_precision_loss)]
        let canvas_u = UiCanvasUniform2d {
            canvas_size_margin: [
                target.canvas_size_texels[0].max(3) as f32,
                target.canvas_size_texels[1].max(3) as f32,
                1.0,
                0.0,
            ],
        };
        let canvas_ubo_slice =
            self.alloc_ubo_slice(gpu, bytemuck::bytes_of(&canvas_u), &enc_tok)?;

        #[allow(clippy::cast_precision_loss)]
        let comp_u = UiCompositeUniform2d {
            surface_size: [
                target.surface_size_px[0].max(1) as f32,
                target.surface_size_px[1].max(1) as f32,
            ],
            ui_size: [
                i32::try_from(target.logical_size_px[0].max(1)).unwrap_or(i32::MAX),
                i32::try_from(target.logical_size_px[1].max(1)).unwrap_or(i32::MAX),
            ],
            scale: i32::try_from(target.scale.max(1)).unwrap_or(i32::MAX),
            srgb_output: u32::from(dst_format.is_srgb()),
            _pad: [0, 0],
        };
        let comp_ubo_slice = self.alloc_ubo_slice(gpu, bytemuck::bytes_of(&comp_u), &enc_tok)?;
        let comp_bg =
            self.build_transient_composite_bg(gpu, comp_ubo_slice, canvas_tex, &enc_tok)?;

        let mut pass_quad_bgs: Vec<(TextureHandle, BindGroupHandle)> = Vec::new();
        let mut resolved_batches = Vec::with_capacity(self.scratch_batches.len());
        let raw_batches: Vec<(TextureHandle, u32, u32)> = self.scratch_batches.clone();
        for (tex, start_idx, count) in raw_batches {
            let eff_tex = if tex == self.white_tex || gpu.texture_format(tex).is_ok() {
                tex
            } else {
                self.white_tex
            };
            let bg =
                if let Some(&(_, existing)) = pass_quad_bgs.iter().find(|&&(t, _)| t == eff_tex) {
                    existing
                } else {
                    let (et, created) =
                        self.build_transient_quad_bg(gpu, canvas_ubo_slice, eff_tex, &enc_tok)?;
                    pass_quad_bgs.push((et, created));
                    created
                };
            resolved_batches.push((bg, start_idx, count));
        }

        let quad_pipe = self.quad_pipeline;
        let stride_u64 = u64::try_from(std::mem::size_of::<UiQuadInstance2d>()).unwrap_or(48);
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "ui_layer_2d_canvas_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(
                    canvas_tex,
                    ClearColor::TRANSPARENT,
                )],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(quad_pipe)?;
                for &(bg, start_idx, count) in &resolved_batches {
                    let byte_off = slice
                        .offset
                        .saturating_add(u64::from(start_idx).saturating_mul(stride_u64));
                    let byte_len = u64::from(count).saturating_mul(stride_u64);
                    rp.set_bind_group(0, bg)?;
                    rp.set_vertex_buffer_slice(0, slice.buffer, byte_off, Some(byte_len))?;
                    // Always `first_instance = 0` via sub-sliced VBO for 100% WebGL2 portability!
                    rp.draw(0..6, 0..count);
                }
                Ok(())
            },
        )?;

        let quads_drawn = u32::try_from(self.scratch_instances.len()).unwrap_or(u32::MAX);
        let batch_count = u32::try_from(resolved_batches.len()).unwrap_or(u32::MAX);
        Ok(Some(PreparedUiComposite2d {
            comp_pipe,
            comp_bg,
            quads_drawn,
            batch_count,
        }))
    }

    /// Encodes `RenderPhase2d::Ui` (`ui_canvas` rasterization + premultiplied sRGB-aware composite)
    /// onto `dst_output` (`dst_format`) on an existing [`FrameEncoder`] without submitting mid-frame.
    pub fn encode_to_texture(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target: &UiTarget2d,
        extracted: &ExtractedUi2d,
        dst_output: TextureHandle,
        dst_format: TextureFormat,
    ) -> Result<UiLayerStats2d, GpuError> {
        let quads_submitted = u32::try_from(extracted.quads.len()).unwrap_or(u32::MAX);
        let Some(PreparedUiComposite2d {
            comp_pipe,
            comp_bg,
            quads_drawn,
            batch_count,
        }) = self.prepare_canvas_and_batches(gpu, enc, target, extracted, dst_format)?
        else {
            return Ok(UiLayerStats2d {
                executed: false,
                quads_submitted,
                quads_drawn: 0,
                canvas_draw_batches: 0,
                draw_calls: 0,
                ui_logical_size_px: target.logical_size_px,
                canvas_size_texels: target.canvas_size_texels,
                ui_scale: target.scale,
            });
        };

        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "ui_layer_2d_composite_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(dst_output),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(comp_pipe)?;
                rp.set_bind_group(0, comp_bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;

        Ok(UiLayerStats2d {
            executed: true,
            quads_submitted,
            quads_drawn,
            canvas_draw_batches: batch_count,
            draw_calls: batch_count.saturating_add(1),
            ui_logical_size_px: target.logical_size_px,
            canvas_size_texels: target.canvas_size_texels,
            ui_scale: target.scale,
        })
    }

    /// Encodes `RenderPhase2d::Ui` directly onto an acquired swapchain [`SurfaceFrame`] (`surface_format`).
    pub fn encode_to_surface(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut FrameEncoder,
        target: &UiTarget2d,
        extracted: &ExtractedUi2d,
        frame: &SurfaceFrame,
        surface_format: TextureFormat,
    ) -> Result<UiLayerStats2d, GpuError> {
        let quads_submitted = u32::try_from(extracted.quads.len()).unwrap_or(u32::MAX);
        let Some(PreparedUiComposite2d {
            comp_pipe,
            comp_bg,
            quads_drawn,
            batch_count,
        }) = self.prepare_canvas_and_batches(gpu, enc, target, extracted, surface_format)?
        else {
            return Ok(UiLayerStats2d {
                executed: false,
                quads_submitted,
                quads_drawn: 0,
                canvas_draw_batches: 0,
                draw_calls: 0,
                ui_logical_size_px: target.logical_size_px,
                canvas_size_texels: target.canvas_size_texels,
                ui_scale: target.scale,
            });
        };

        enc.render_pass(
            gpu,
            Some(frame),
            &RenderPassDesc {
                label: "ui_layer_2d_composite_surface_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Surface,
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |rp| {
                rp.set_pipeline(comp_pipe)?;
                rp.set_bind_group(0, comp_bg)?;
                rp.draw(0..3, 0..1);
                Ok(())
            },
        )?;

        Ok(UiLayerStats2d {
            executed: true,
            quads_submitted,
            quads_drawn,
            canvas_draw_batches: batch_count,
            draw_calls: batch_count.saturating_add(1),
            ui_logical_size_px: target.logical_size_px,
            canvas_size_texels: target.canvas_size_texels,
            ui_scale: target.scale,
        })
    }

    /// Destroys every GPU buffer, texture, bind group, pipeline, and shader owned by this pass.
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        if let Some((tex, _)) = self.canvas_tex.take() {
            let _ = gpu.destroy_texture(tex);
        }
        for (_, _, tex) in self.retired_canvases.drain(..) {
            let _ = gpu.destroy_texture(tex);
        }
        for (_, _, bg) in self.retired_bgs.drain(..) {
            let _ = gpu.destroy_bind_group(bg);
        }
        for (_, _, ring) in self.retired_rings.drain(..) {
            let _ = ring.destroy(gpu);
        }
        self.inst_ring.destroy(gpu)?;
        self.ubo_ring.destroy(gpu)?;
        for (_, pipe) in self.composite_pipelines.drain(..) {
            let _ = gpu.destroy_render_pipeline(pipe);
        }
        let _ = gpu.destroy_render_pipeline(self.quad_pipeline);
        let _ = gpu.destroy_shader(self.composite_shader);
        let _ = gpu.destroy_shader(self.quad_shader);
        let _ = gpu.destroy_bind_group_layout(self.composite_bgl);
        let _ = gpu.destroy_bind_group_layout(self.quad_bgl);
        let _ = gpu.destroy_texture(self.white_tex);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::composite::ScalingMode2d;

    #[test]
    fn ui_target_ignores_world_zoom_steps_and_ui_source_pixel_rejects_trailing_band() {
        let cfg = ViewportConfig2d {
            internal_size_px: [160, 90],
            scaling_mode: ScalingMode2d::Letterbox {
                bar_rgba8: [0, 0, 0, 255],
            },
            zoom_steps: 2,
            ui_scale: None,
            ..ViewportConfig2d::default()
        };
        // 481 x 271 physical: unzoomed world scale is 3 (even though zoom_steps = 2 zooms world to 5!).
        let ui = UiTarget2d::compute(&cfg, [481, 271]);
        assert_eq!(ui.scale, 3);
        assert_eq!(ui.logical_size_px, [160, 90]);
        assert_eq!(ui.canvas_size_texels, [162, 92]);

        assert_eq!(ui_source_pixel_2d(&ui, [-1, 0]), None);
        assert_eq!(ui_source_pixel_2d(&ui, [0, 0]), Some([0, 0]));
        assert_eq!(ui_source_pixel_2d(&ui, [479, 269]), Some([159, 89]));
        // Remainder column 480 and row 270 lie outside `160 * 3` / `90 * 3`!
        assert_eq!(ui_source_pixel_2d(&ui, [480, 0]), None);
        assert_eq!(ui_source_pixel_2d(&ui, [0, 270]), None);

        let explicit = ViewportConfig2d {
            ui_scale: Some(2),
            ..cfg
        };
        let ui_exp = UiTarget2d::compute(&explicit, [481, 271]);
        assert_eq!(ui_exp.scale, 2);
        assert_eq!(ui_exp.logical_size_px, [240, 135]);
    }

    #[cfg(feature = "naga-validate")]
    #[test]
    fn ui_layer_2d_shaders_pass_webgl2_es300_contract() {
        use engine_gpu::{ShaderContract, ShaderTier, validate_contract};

        let q = validate_contract(&ShaderContract {
            name: "ui_canvas_quad_2d".to_owned(),
            contract_version: 1,
            tier: ShaderTier::WebGl2Compat,
            wgsl: UI_CANVAS_QUAD_2D_WGSL.to_owned(),
            entry_points: Vec::new(),
            fallback_shader: None,
        })
        .expect("UI_CANVAS_QUAD_2D_WGSL must pass WebGL2 ES 3.00 shader contract");
        assert!(!q.glsl_es300_sources.is_empty());

        let c = validate_contract(&ShaderContract {
            name: "ui_composite_2d".to_owned(),
            contract_version: 1,
            tier: ShaderTier::WebGl2Compat,
            wgsl: UI_COMPOSITE_2D_WGSL.to_owned(),
            entry_points: Vec::new(),
            fallback_shader: None,
        })
        .expect("UI_COMPOSITE_2D_WGSL must pass WebGL2 ES 3.00 shader contract");
        assert!(!c.glsl_es300_sources.is_empty());
    }
}
