//! Sub-texel pixel-art composite upscaling (`CompositeUpscale`, `ADR-0002` §§2–3) built purely
//! on [`engine_gpu`]: integer nearest `sub_pixel_shift_2d` block upscaling, 4-tap linear-light
//! sharp-bilinear fractional fallback, `Letterbox` / `Expand` / `IntegerCrop` + `zoom_steps`
//! scissored [`ViewportLayout2d`], sRGB-aware output pre-linearization, and a pure-Rust CPU
//! reference oracle ([`composite_upscale_cpu_2d`]).

use bytemuck::{Pod, Zeroable};
use engine_camera::{ViewCrop, ViewInfo, zoomed_scale};
use engine_gpu::{
    BindGroupDesc, BindGroupEntry, BindGroupHandle, BindGroupLayoutDesc, BindGroupLayoutEntry,
    BindGroupLayoutHandle, BindingKind, BindingResource, BlendMode, BufferDesc, BufferHandle,
    BufferRingDesc, BufferUsage, ClearColor, ColorAttachment, ColorTarget, ColorTargetState,
    CullMode, DynamicBufferRing, GpuDevice, GpuError, LoadOp, PrimitiveTopology, RenderPassDesc,
    RenderPipelineDesc, RenderPipelineHandle, RingSlice, ShaderDesc, ShaderHandle, ShaderStages,
    StoreOp, SurfaceFrame, TextureFormat, TextureHandle,
};
use serde::{Deserialize, Serialize};

/// Pixel-art viewport scaling policy mirroring `engine_core::ScalingMode` on `origin/main`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScalingMode2d {
    /// Largest integer scale fitting inside the output surface, centered with solid bars.
    Letterbox {
        /// Bar RGBA8 color in sRGB space (default `[0, 0, 0, 255]`).
        bar_rgba8: [u8; 4],
    },
    /// Same integer scale as `Letterbox`, expanding `logical_size_px` to cover the surface.
    Expand,
    /// Smallest integer scale covering the entire surface, centering and cropping edges.
    IntegerCrop,
}

impl Default for ScalingMode2d {
    fn default() -> Self {
        Self::Letterbox {
            bar_rgba8: [0, 0, 0, 255],
        }
    }
}

/// Configuration for [`ViewportLayout2d::compute`] and [`ViewportLayout2d::compute_clamped`],
/// mirroring `engine_core::ViewportConfig` + `engine_render::ViewportLayout::zoomed`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewportConfig2d {
    /// Base internal logical resolution `[width, height]` in world pixels (default `[640, 360]`).
    pub internal_size_px: [u32; 2],
    /// Integer scaling mode (`Letterbox`, `Expand`, or `IntegerCrop`).
    pub scaling_mode: ScalingMode2d,
    /// Signed integer composite-scale step offset (`S' = D * max(S/D + zoom_steps, 1)` on integer
    /// layouts, scissored to the unzoomed visible aperture; default `0`).
    pub zoom_steps: i32,
    /// When `Some(min_scale)` and `raw_scale < min_scale` in `Letterbox` or `Expand`, switches to
    /// an aspect-preserving fractional aperture upscaled via 4-tap sharp-bilinear.
    pub sharp_upscale_below_scale: Option<u32>,
    /// Optional minimum logical view size in `Expand` mode.
    pub min_view_size_px: Option<[u32; 2]>,
    /// Optional maximum logical view size in `Expand` mode.
    pub max_view_size_px: Option<[u32; 2]>,
    /// Internal `SceneTarget` sample density per logical world pixel (`1` default; `2` for 2× HD).
    pub scene_density: u32,
    /// Optional explicit integer UI canvas scale `S_ui >= 1` (`None` inherits the unzoomed
    /// [`ViewportLayout2d`] integer scale independently of [`Self::zoom_steps`]; `ADR-0009` §10).
    #[serde(default)]
    pub ui_scale: Option<u32>,
}

impl Default for ViewportConfig2d {
    fn default() -> Self {
        Self {
            internal_size_px: [640, 360],
            scaling_mode: ScalingMode2d::default(),
            zoom_steps: 0,
            sharp_upscale_below_scale: None,
            min_view_size_px: None,
            max_view_size_px: None,
            scene_density: 1,
            ui_scale: None,
        }
    }
}

fn fit_aspect_aperture_2d(
    base_w: u32,
    base_h: u32,
    phys_w: u32,
    phys_h: u32,
) -> ([u32; 2], [i32; 2]) {
    let lhs = u64::from(phys_w) * u64::from(base_h);
    let rhs = u64::from(phys_h) * u64::from(base_w);
    let (dst_w, dst_h) = if lhs == rhs {
        (phys_w, phys_h)
    } else if lhs < rhs {
        let h_u64 = ((lhs + u64::from(base_w) / 2) / u64::from(base_w))
            .max(1)
            .min(u64::from(phys_h));
        (phys_w, u32::try_from(h_u64).unwrap_or(phys_h))
    } else {
        let w_u64 = ((rhs + u64::from(base_h) / 2) / u64::from(base_h))
            .max(1)
            .min(u64::from(phys_w));
        (u32::try_from(w_u64).unwrap_or(phys_w), phys_h)
    };
    let ox = i32::try_from((i64::from(phys_w) - i64::from(dst_w)) / 2).unwrap_or(0);
    let oy = i32::try_from((i64::from(phys_h) - i64::from(dst_h)) / 2).unwrap_or(0);
    ([dst_w, dst_h], [ox, oy])
}

/// Resolved integer (or sharp-fractional) placement of a `(W*D + 2) × (H*D + 2)` sub-texel margin
/// scene target onto a physical surface or output texture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ViewportLayout2d {
    /// Physical output size `[width, height]` in pixels.
    pub surface_size_px: [u32; 2],
    /// Logical scene size `[W, H]` in world pixels (excluding the `+2` margin).
    pub logical_size_px: [u32; 2],
    /// Whole-number logical upscale factor `S >= 1` (`1` on fractional sharp-bilinear fallback).
    pub scale: u32,
    /// Internal `SceneTarget` sample density per logical world pixel (`>= 1`).
    pub scene_density: u32,
    /// Top-left destination origin `[x, y]` on the output surface (may be negative when cropped).
    pub dst_origin_px: [i32; 2],
    /// Destination aperture size `[width, height]` in physical pixels.
    pub dst_size_px: [u32; 2],
    /// Letterbox bar RGBA8 color in sRGB space.
    pub bar_rgba8: [u8; 4],
    /// Unzoomed visible aperture scissor `[x, y, width, height]` clipped to `surface_size_px`
    /// (`None` if completely off-surface). Keeps any `zoom_steps != 0` overflow band masked to
    /// `bar_rgba8`.
    pub scissor_rect_px: Option<[u32; 4]>,
}

impl ViewportLayout2d {
    /// Computes the viewport layout for `surface_size_px`.
    #[must_use]
    pub fn compute(config: &ViewportConfig2d, surface_size_px: [u32; 2]) -> Self {
        Self::compute_clamped(config, surface_size_px, u32::MAX)
    }

    /// Computes the viewport layout for `surface_size_px`, clamping `logical_size_px` so the
    /// `(W*D + 2) × (H*D + 2)` scene target fits within `max_texture_dimension`.
    #[must_use]
    pub fn compute_clamped(
        config: &ViewportConfig2d,
        surface_size_px: [u32; 2],
        max_texture_dimension: u32,
    ) -> Self {
        let phys_w = surface_size_px[0].max(1);
        let phys_h = surface_size_px[1].max(1);
        let base_w = config.internal_size_px[0].max(1);
        let base_h = config.internal_size_px[1].max(1);
        let density = config.scene_density.max(1);
        let bar_rgba8 = match config.scaling_mode {
            ScalingMode2d::Letterbox { bar_rgba8 } => bar_rgba8,
            ScalingMode2d::Expand | ScalingMode2d::IntegerCrop => [0, 0, 0, 255],
        };

        let center_origin = |pw: u32, dw: u32| -> i32 {
            i32::try_from((i64::from(pw) - i64::from(dw)) / 2).unwrap_or(0)
        };

        let (mut logical, mut scale, mut dst_origin, mut dst_size) = match config.scaling_mode {
            ScalingMode2d::Letterbox { .. } => {
                let raw_scale = (phys_w / base_w).min(phys_h / base_h);
                if config
                    .sharp_upscale_below_scale
                    .is_some_and(|min_s| raw_scale < min_s)
                {
                    let (ds, orig) = fit_aspect_aperture_2d(base_w, base_h, phys_w, phys_h);
                    ([base_w, base_h], 1, orig, ds)
                } else {
                    let s = raw_scale.max(1);
                    let dw = base_w.saturating_mul(s);
                    let dh = base_h.saturating_mul(s);
                    (
                        [base_w, base_h],
                        s,
                        [center_origin(phys_w, dw), center_origin(phys_h, dh)],
                        [dw, dh],
                    )
                }
            }
            ScalingMode2d::Expand => {
                let min_v = config
                    .min_view_size_px
                    .map(|[mw, mh]| [mw.max(1), mh.max(1)]);
                let raw_scale = match min_v {
                    Some([mw, mh]) => (phys_w / mw).min(phys_h / mh),
                    None => (phys_w / base_w).min(phys_h / base_h),
                };
                if config
                    .sharp_upscale_below_scale
                    .is_some_and(|min_s| raw_scale < min_s)
                {
                    let (ds, orig) = fit_aspect_aperture_2d(base_w, base_h, phys_w, phys_h);
                    ([base_w, base_h], 1, orig, ds)
                } else {
                    let s = raw_scale.max(1);
                    let (exp_w, exp_h) = if min_v.is_some() || config.max_view_size_px.is_some() {
                        let lo = min_v.unwrap_or([base_w, base_h]);
                        let hi = config
                            .max_view_size_px
                            .map_or([u32::MAX, u32::MAX], |[xw, xh]| {
                                [xw.max(lo[0]), xh.max(lo[1])]
                            });
                        (
                            phys_w.div_ceil(s).clamp(lo[0], hi[0]),
                            phys_h.div_ceil(s).clamp(lo[1], hi[1]),
                        )
                    } else {
                        (
                            phys_w.div_ceil(s).max(base_w),
                            phys_h.div_ceil(s).max(base_h),
                        )
                    };
                    let dw = exp_w.saturating_mul(s);
                    let dh = exp_h.saturating_mul(s);
                    (
                        [exp_w, exp_h],
                        s,
                        [center_origin(phys_w, dw), center_origin(phys_h, dh)],
                        [dw, dh],
                    )
                }
            }
            ScalingMode2d::IntegerCrop => {
                let s = phys_w.div_ceil(base_w).max(phys_h.div_ceil(base_h)).max(1);
                let dw = base_w.saturating_mul(s);
                let dh = base_h.saturating_mul(s);
                (
                    [base_w, base_h],
                    s,
                    [center_origin(phys_w, dw), center_origin(phys_h, dh)],
                    [dw, dh],
                )
            }
        };

        let max_logical = (max_texture_dimension.saturating_sub(2) / density).max(1);
        let clamp_logical =
            |log: &mut [u32; 2], sc: u32, d_orig: &mut [i32; 2], d_size: &mut [u32; 2]| {
                if log[0] > max_logical || log[1] > max_logical {
                    let is_frac = *d_size != [log[0].saturating_mul(sc), log[1].saturating_mul(sc)];
                    let clamped = [log[0].min(max_logical), log[1].min(max_logical)];
                    let old_dst = *d_size;
                    let new_dst = if is_frac {
                        [
                            u32::try_from(
                                ((u64::from(old_dst[0]) * u64::from(clamped[0]))
                                    / u64::from(log[0].max(1)))
                                .max(1),
                            )
                            .unwrap_or(1),
                            u32::try_from(
                                ((u64::from(old_dst[1]) * u64::from(clamped[1]))
                                    / u64::from(log[1].max(1)))
                                .max(1),
                            )
                            .unwrap_or(1),
                        ]
                    } else {
                        [clamped[0].saturating_mul(sc), clamped[1].saturating_mul(sc)]
                    };
                    let shrink_x = (i64::from(old_dst[0]) - i64::from(new_dst[0])) / 2;
                    let shrink_y = (i64::from(old_dst[1]) - i64::from(new_dst[1])) / 2;
                    *log = clamped;
                    *d_size = new_dst;
                    d_orig[0] = i32::try_from(i64::from(d_orig[0]) + shrink_x).unwrap_or(d_orig[0]);
                    d_orig[1] = i32::try_from(i64::from(d_orig[1]) + shrink_y).unwrap_or(d_orig[1]);
                }
            };

        clamp_logical(&mut logical, scale, &mut dst_origin, &mut dst_size);

        let base_layout = Self {
            surface_size_px: [phys_w, phys_h],
            logical_size_px: logical,
            scale,
            scene_density: density,
            dst_origin_px: dst_origin,
            dst_size_px: dst_size,
            bar_rgba8,
            scissor_rect_px: None,
        };
        let scissor_rect_px = base_layout.compute_visible_scissor();

        // Apply integer composite zoom steps (keeping `scissor_rect_px` pinned to the unzoomed
        // visible aperture so any sub-block overflow stays masked to `bar_rgba8`).
        if config.zoom_steps != 0 && !base_layout.is_fractional_upscale() {
            let base_steps = i64::from(scale / density);
            let new_steps = (base_steps + i64::from(config.zoom_steps)).max(1);
            if let Some(s2_i64) = new_steps.checked_mul(i64::from(density))
                && let Ok(s2) = u32::try_from(s2_i64)
                && s2 >= 1
            {
                let aperture = dst_size;
                let z_log = [
                    aperture[0].div_ceil(s2).clamp(1, max_logical),
                    aperture[1].div_ceil(s2).clamp(1, max_logical),
                ];
                if let (Ok(zw_i32), Ok(zh_i32)) = (
                    i32::try_from(u64::from(z_log[0]) * u64::from(s2)),
                    i32::try_from(u64::from(z_log[1]) * u64::from(s2)),
                ) && let (Ok(zox), Ok(zoy)) = (
                    i32::try_from(
                        i64::from(dst_origin[0]) + (i64::from(aperture[0]) - i64::from(zw_i32)) / 2,
                    ),
                    i32::try_from(
                        i64::from(dst_origin[1]) + (i64::from(aperture[1]) - i64::from(zh_i32)) / 2,
                    ),
                ) {
                    logical = z_log;
                    scale = s2;
                    dst_origin = [zox, zoy];
                    dst_size = [zw_i32.unsigned_abs(), zh_i32.unsigned_abs()];
                }
            }
        }

        Self {
            surface_size_px: [phys_w, phys_h],
            logical_size_px: logical,
            scale,
            scene_density: density,
            dst_origin_px: dst_origin,
            dst_size_px: dst_size,
            bar_rgba8,
            scissor_rect_px,
        }
    }

    fn compute_visible_scissor(&self) -> Option<[u32; 4]> {
        let surf_w = i64::from(self.surface_size_px[0]);
        let surf_h = i64::from(self.surface_size_px[1]);
        let x0 = i64::from(self.dst_origin_px[0]).clamp(0, surf_w);
        let y0 = i64::from(self.dst_origin_px[1]).clamp(0, surf_h);
        let x1 =
            (i64::from(self.dst_origin_px[0]) + i64::from(self.dst_size_px[0])).clamp(0, surf_w);
        let y1 =
            (i64::from(self.dst_origin_px[1]) + i64::from(self.dst_size_px[1])).clamp(0, surf_h);
        if x1 <= x0 || y1 <= y0 {
            return None;
        }
        Some([
            u32::try_from(x0).unwrap_or(0),
            u32::try_from(y0).unwrap_or(0),
            u32::try_from(x1 - x0).unwrap_or(0),
            u32::try_from(y1 - y0).unwrap_or(0),
        ])
    }

    /// Returns `true` when `dst_size_px` differs from `logical_size_px * scale` (4-tap sharp-bilinear).
    #[must_use]
    pub fn is_fractional_upscale(&self) -> bool {
        let s = self.scale.max(1);
        self.dst_size_px
            != [
                self.logical_size_px[0].saturating_mul(s),
                self.logical_size_px[1].saturating_mul(s),
            ]
    }

    /// Interior `SceneTarget` resolution in texels (`logical_size_px * scene_density`, excluding `+2` margin).
    #[must_use]
    pub fn scene_size_px(&self) -> [u32; 2] {
        let d = self.scene_density.max(1);
        [
            self.logical_size_px[0].max(1).saturating_mul(d),
            self.logical_size_px[1].max(1).saturating_mul(d),
        ]
    }

    /// Total `(W*D + 2) × (H*D + 2)` `SceneTarget` dimensions including the 1-texel border margin.
    #[must_use]
    pub fn scene_target_size_px(&self) -> [u32; 2] {
        let [sw, sh] = self.scene_size_px();
        [sw.saturating_add(2), sh.saturating_add(2)]
    }

    /// Whole-number physical pixels per `SceneTarget` texel on the exact integer upscale path, or
    /// `None` when 4-tap sharp-bilinear filtering is active.
    #[must_use]
    pub fn texel_upscale(&self) -> Option<u32> {
        let d = self.scene_density.max(1);
        (!self.is_fractional_upscale() && self.scale.is_multiple_of(d))
            .then(|| (self.scale / d).max(1))
    }

    /// Applies `steps` whole-number `ADR-0009` §10 composite zoom steps (`S' = D * (S/D + steps)`),
    /// shrinking `logical_size_px` to `ceil(aperture / S')` while preserving the unzoomed
    /// `scissor_rect_px` (`engine_render::ViewportLayout::zoomed` parity).
    #[must_use]
    pub fn zoomed(&self, steps: u32) -> Self {
        if steps == 0 || self.is_fractional_upscale() {
            return *self;
        }
        let d = self.scene_density.max(1);
        let Some(s2) = zoomed_scale(self.scale, d, steps) else {
            return *self;
        };
        let aperture = self.dst_size_px;
        let logical = [
            aperture[0].div_ceil(s2).max(1),
            aperture[1].div_ceil(s2).max(1),
        ];
        let size = |l: u32| i32::try_from(u64::from(l) * u64::from(s2)).ok();
        let origin = |o: i32, a: u32, z: i32| {
            i32::try_from(i64::from(o) + (i64::from(a) - i64::from(z)) / 2).ok()
        };
        let (Some(w), Some(h)) = (size(logical[0]), size(logical[1])) else {
            return *self;
        };
        let (Some(ox), Some(oy)) = (
            origin(self.dst_origin_px[0], aperture[0], w),
            origin(self.dst_origin_px[1], aperture[1], h),
        ) else {
            return *self;
        };
        Self {
            surface_size_px: self.surface_size_px,
            logical_size_px: logical,
            scale: s2,
            scene_density: self.scene_density,
            dst_origin_px: [ox, oy],
            dst_size_px: [w.unsigned_abs(), h.unsigned_abs()],
            bar_rgba8: self.bar_rgba8,
            scissor_rect_px: self.scissor_rect_px,
        }
    }

    /// Builds [`engine_camera::ViewInfo`] for this layout at whole-number `camera_zoom` under
    /// `Letterbox` / `Expand` (`engine_render::camera_view_info` parity).
    #[must_use]
    pub fn camera_view_info(&self, camera_zoom: u32) -> ViewInfo {
        camera_view_info_2d(self, camera_zoom)
    }

    /// Builds [`engine_camera::ViewInfo`] for this layout under `scaling_mode` at whole-number
    /// `camera_zoom`, computing the cropped visible aperture + [`ViewCrop`] under
    /// [`ScalingMode2d::IntegerCrop`] (`ADR-0009` §10, `engine_render::camera_view_info_for_mode`
    /// parity).
    #[must_use]
    pub fn camera_view_info_for_mode(
        &self,
        scaling_mode: ScalingMode2d,
        camera_zoom: u32,
    ) -> ViewInfo {
        camera_view_info_for_mode_2d(self, scaling_mode, camera_zoom)
    }
}

/// Output-aperture scissor and bar-clear contract under discrete camera zoom (`ADR-0009` §10).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ZoomFrame2d {
    /// Unzoomed (`zoom_steps == 0`) output scissor `[x, y, width, height]` (`None` if completely off-surface).
    pub base_scissor_px: Option<[u32; 4]>,
    /// Unzoomed integer upscale factor `S >= 1` (`vignette_width_for_zoom_2d` & `PostLights` band scale).
    pub base_scale: u32,
    /// Unzoomed letterbox bar sRGB RGBA8 bytes.
    pub bar_rgba8: [u8; 4],
}

impl ZoomFrame2d {
    /// Returns the opaque render-pass [`ClearColor`] for `output_format` (`linear` when `is_srgb()`,
    /// raw sRGB otherwise) with `a = 1.0`.
    #[must_use]
    pub fn bar_clear_color(&self, output_format: TextureFormat) -> ClearColor {
        let mut rgba = self.bar_rgba8;
        rgba[3] = 255;
        composite_clear_color_2d(rgba, output_format.is_srgb())
    }
}

/// Computes the zoomed [`ViewportLayout2d`] (`zoom_steps` composite steps) together with its
/// unzoomed [`ZoomFrame2d`] scissor and bar-clear contract (`origin/main:zoomed_layout` parity).
#[must_use]
pub fn zoomed_layout_2d(
    config: &ViewportConfig2d,
    surface_size_px: [u32; 2],
    zoom_steps: u32,
) -> (ViewportLayout2d, ZoomFrame2d) {
    let base_cfg = ViewportConfig2d {
        zoom_steps: 0,
        ..*config
    };
    let base = ViewportLayout2d::compute(&base_cfg, surface_size_px);
    let zoomed = base.zoomed(zoom_steps);
    let zf = ZoomFrame2d {
        base_scissor_px: base.scissor_rect_px,
        base_scale: base.scale,
        bar_rgba8: base.bar_rgba8,
    };
    (zoomed, zf)
}

/// Checked `u64` intersection of two `[x, y, width, height]` scissor rectangles clipped to
/// `target_size_px` (`None` if empty or zero-sized; never wraps `x + width`).
#[must_use]
pub fn intersect_scissor_2d(
    a: [u32; 4],
    b: [u32; 4],
    target_size_px: [u32; 2],
) -> Option<[u32; 4]> {
    let tw = u64::from(target_size_px[0]);
    let th = u64::from(target_size_px[1]);
    if tw == 0 || th == 0 || a[2] == 0 || a[3] == 0 || b[2] == 0 || b[3] == 0 {
        return None;
    }
    let ax0 = u64::from(a[0]);
    let ay0 = u64::from(a[1]);
    let ax1 = ax0.saturating_add(u64::from(a[2])).min(tw);
    let ay1 = ay0.saturating_add(u64::from(a[3])).min(th);

    let bx0 = u64::from(b[0]);
    let by0 = u64::from(b[1]);
    let bx1 = bx0.saturating_add(u64::from(b[2])).min(tw);
    let by1 = by0.saturating_add(u64::from(b[3])).min(th);

    let x0 = ax0.max(bx0);
    let y0 = ay0.max(by0);
    let x1 = ax1.min(bx1);
    let y1 = ay1.min(by1);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some([
        u32::try_from(x0).ok()?,
        u32::try_from(y0).ok()?,
        u32::try_from(x1 - x0).ok()?,
        u32::try_from(y1 - y0).ok()?,
    ])
}

/// Builds [`engine_camera::ViewInfo`] from `layout` at whole-number `camera_zoom` with full
/// `logical_size_px` (`engine_render::camera_view_info` parity).
#[must_use]
pub fn camera_view_info_2d(layout: &ViewportLayout2d, camera_zoom: u32) -> ViewInfo {
    ViewInfo {
        logical_size: glam::UVec2::from_array(layout.logical_size_px),
        scale: layout.scale,
        scene_density: layout.scene_density,
        camera_zoom: camera_zoom.max(1),
        texel_upscale: layout.texel_upscale(),
        fractional: layout.is_fractional_upscale(),
        crop: None,
    }
}

/// Builds [`engine_camera::ViewInfo`] from `layout` and `scaling_mode` at whole-number
/// `camera_zoom`, populating [`ViewCrop`] (`min(logical, ceil(surface / S) + 1)`) under
/// [`ScalingMode2d::IntegerCrop`] on integer paths (`engine_render::camera_view_info_for_mode`
/// parity).
#[must_use]
pub fn camera_view_info_for_mode_2d(
    layout: &ViewportLayout2d,
    scaling_mode: ScalingMode2d,
    camera_zoom: u32,
) -> ViewInfo {
    let mut view = camera_view_info_2d(layout, camera_zoom);
    if matches!(scaling_mode, ScalingMode2d::IntegerCrop) && !layout.is_fractional_upscale() {
        let s = layout.scale.max(1);
        let visible = |surface: u32, logical: u32| {
            surface
                .max(1)
                .div_ceil(s)
                .saturating_add(1)
                .min(logical.max(1))
        };
        let surf = glam::UVec2::from_array(layout.surface_size_px).max(glam::UVec2::ONE);
        let full = glam::UVec2::from_array(layout.logical_size_px).max(glam::UVec2::ONE);
        view.logical_size = glam::UVec2::new(visible(surf.x, full.x), visible(surf.y, full.y));
        view.crop = Some(ViewCrop {
            surface_size: surf,
            full_logical_size: full,
        });
    }
    view
}

/// Physical-pixel shift applied at integer upscale: `round(clamp(frac, 0..1) * scale)` in `[0, scale]`.
#[must_use]
pub fn sub_pixel_shift_2d(sub_texel_frac: [f32; 2], scale: u32) -> [i32; 2] {
    let s = scale.max(1);
    let s_i32 = i32::try_from(s).unwrap_or(i32::MAX);
    #[allow(clippy::cast_precision_loss)]
    let sf = s as f32;
    let axis = |f: f32| -> i32 {
        let clean = if f.is_finite() {
            f.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rounded = (f64::from(clean) * f64::from(sf))
            .round()
            .clamp(0.0, f64::from(s_i32));
        #[allow(clippy::cast_possible_truncation)]
        {
            rounded as i32
        }
    };
    [axis(sub_texel_frac[0]), axis(sub_texel_frac[1])]
}

/// Scene texel `[tx, ty]` sampled by physical pixel `pixel` on the exact integer upscale path, or
/// `None` if `pixel` falls on a letterbox bar.
#[must_use]
pub fn composite_source_texel_2d(
    layout: &ViewportLayout2d,
    shift: [i32; 2],
    pixel: [i32; 2],
) -> Option<[i32; 2]> {
    let dx = i64::from(pixel[0]) - i64::from(layout.dst_origin_px[0]);
    let dy = i64::from(pixel[1]) - i64::from(layout.dst_origin_px[1]);
    let dw = i64::from(layout.dst_size_px[0]);
    let dh = i64::from(layout.dst_size_px[1]);
    if dx < 0 || dy < 0 || dx >= dw || dy >= dh {
        return None;
    }
    let scale = i64::from(layout.texel_upscale().unwrap_or(layout.scale.max(1)).max(1));
    let [tw, th] = layout.scene_target_size_px();
    let max_x = i64::from(tw.saturating_sub(1));
    let max_y = i64::from(th.saturating_sub(1));
    let tx = ((dx + i64::from(shift[0])) / scale + 1).clamp(0, max_x);
    let ty = ((dy + i64::from(shift[1])) / scale + 1).clamp(0, max_y);
    Some([
        i32::try_from(tx).unwrap_or(i32::MAX),
        i32::try_from(ty).unwrap_or(i32::MAX),
    ])
}

/// 4-tap sharp-bilinear sample coordinates `(t0, t1, f_sharp)` in `(W*D + 2) × (H*D + 2)` scene
/// texel space for physical pixel `pixel`, or `None` if `pixel` falls on a letterbox bar.
#[must_use]
pub fn composite_sharp_bilinear_sample_2d(
    layout: &ViewportLayout2d,
    sub_texel_frac: [f32; 2],
    pixel: [i32; 2],
) -> Option<([i32; 2], [i32; 2], [f32; 2])> {
    let [sw, sh] = layout.scene_size_px();
    composite_sharp_bilinear_for_logical_2d(
        [sw.max(1), sh.max(1)],
        layout.dst_origin_px,
        layout.dst_size_px,
        sub_texel_frac,
        pixel,
    )
}

fn composite_sharp_bilinear_for_logical_2d(
    logical_size_px: [u32; 2],
    dst_origin_px: [i32; 2],
    dst_size_px: [u32; 2],
    sub_texel_frac: [f32; 2],
    pixel: [i32; 2],
) -> Option<([i32; 2], [i32; 2], [f32; 2])> {
    let dx = i64::from(pixel[0]) - i64::from(dst_origin_px[0]);
    let dy = i64::from(pixel[1]) - i64::from(dst_origin_px[1]);
    let dw = i64::from(dst_size_px[0]);
    let dh = i64::from(dst_size_px[1]);
    if dx < 0 || dy < 0 || dx >= dw || dy >= dh {
        return None;
    }
    let lw_u32 = logical_size_px[0].max(1);
    let lh_u32 = logical_size_px[1].max(1);
    let lw = i64::from(lw_u32);
    let lh = i64::from(lh_u32);
    #[allow(clippy::cast_precision_loss)]
    let raw_sx = ((dw as f32) / (lw_u32 as f32)).max(0.0001);
    #[allow(clippy::cast_precision_loss)]
    let raw_sy = ((dh as f32) / (lh_u32 as f32)).max(0.0001);
    let sharp_x = raw_sx.max(1.0);
    let sharp_y = raw_sy.max(1.0);
    let fx = if sub_texel_frac[0].is_finite() {
        sub_texel_frac[0].clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fy = if sub_texel_frac[1].is_finite() {
        sub_texel_frac[1].clamp(0.0, 1.0)
    } else {
        0.0
    };
    #[allow(clippy::cast_precision_loss)]
    let src_x = ((dx as f32) + 0.5) / raw_sx + fx;
    #[allow(clippy::cast_precision_loss)]
    let src_y = ((dy as f32) + 0.5) / raw_sy + fy;
    let cx = src_x - 0.5;
    let cy = src_y - 0.5;
    let bx_f = cx.floor();
    let by_f = cy.floor();
    let frac_x = ((cx - bx_f - 0.5) * sharp_x + 0.5).clamp(0.0, 1.0);
    let frac_y = ((cy - by_f - 0.5) * sharp_y + 0.5).clamp(0.0, 1.0);
    #[allow(clippy::cast_possible_truncation)]
    let bx = f64::from(bx_f).clamp(-1.0e12, 1.0e12) as i64;
    #[allow(clippy::cast_possible_truncation)]
    let by = f64::from(by_f).clamp(-1.0e12, 1.0e12) as i64;
    let max_tx = (if fx > 0.0 { lw + 1 } else { lw }).min(i64::from(i32::MAX));
    let max_ty = (if fy > 0.0 { lh + 1 } else { lh }).min(i64::from(i32::MAX));
    let t0 = [
        i32::try_from((bx + 1).clamp(1, max_tx)).unwrap_or(i32::MAX),
        i32::try_from((by + 1).clamp(1, max_ty)).unwrap_or(i32::MAX),
    ];
    let t1 = [
        i32::try_from((bx + 2).clamp(1, max_tx)).unwrap_or(i32::MAX),
        i32::try_from((by + 2).clamp(1, max_ty)).unwrap_or(i32::MAX),
    ];
    Some((t0, t1, [frac_x, frac_y]))
}

/// GPU uniform block (`64` bytes, std140) consumed by [`COMPOSITE_UPSCALE_2D_WGSL`].
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct CompositeUniform2d {
    /// Output surface dimensions `[width, height]` in physical pixels.
    pub surface_size: [f32; 2],
    /// Sub-texel camera remainder `[fx, fy]` in `[0.0, 1.0)`.
    pub sub_texel_frac: [f32; 2],
    /// Destination aperture origin `[x, y]` in physical pixels.
    pub dst_origin: [i32; 2],
    /// Destination aperture size `[width, height]` in physical pixels.
    pub dst_size: [i32; 2],
    /// Integer sub-pixel shift `round(frac * scale)` in `[0, scale]`.
    pub shift: [i32; 2],
    /// Whole-number texel upscale factor (`0` when fractional 4-tap sharp-bilinear is active).
    pub scale: i32,
    /// `1` when rendering into an `*Srgb` target (shader pre-linearizes raw sRGB scene bytes), `0` otherwise.
    pub srgb_output: u32,
    /// Raw sRGB bar RGBA color in `[0.0, 1.0]`.
    pub bar_color: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<CompositeUniform2d>() == 64);
};

impl CompositeUniform2d {
    /// Builds a [`CompositeUniform2d`] for `layout`, `sub_texel_frac`, and `srgb_output`.
    #[must_use]
    pub fn from_layout(
        layout: &ViewportLayout2d,
        sub_texel_frac: [f32; 2],
        srgb_output: bool,
    ) -> Self {
        #[allow(clippy::cast_precision_loss)]
        let surface_size = [
            layout.surface_size_px[0].max(1) as f32,
            layout.surface_size_px[1].max(1) as f32,
        ];
        let clean_frac = [
            if sub_texel_frac[0].is_finite() {
                sub_texel_frac[0].clamp(0.0, 1.0)
            } else {
                0.0
            },
            if sub_texel_frac[1].is_finite() {
                sub_texel_frac[1].clamp(0.0, 1.0)
            } else {
                0.0
            },
        ];
        let texel_scale_opt = layout.texel_upscale();
        let texel_scale_u32 = texel_scale_opt.unwrap_or(0);
        let shift = texel_scale_opt.map_or([0, 0], |ts| sub_pixel_shift_2d(clean_frac, ts));
        Self {
            surface_size,
            sub_texel_frac: clean_frac,
            dst_origin: layout.dst_origin_px,
            dst_size: [
                i32::try_from(layout.dst_size_px[0]).unwrap_or(i32::MAX),
                i32::try_from(layout.dst_size_px[1]).unwrap_or(i32::MAX),
            ],
            shift,
            scale: i32::try_from(texel_scale_u32).unwrap_or(0),
            srgb_output: u32::from(srgb_output),
            bar_color: layout.bar_rgba8.map(|b| f32::from(b) / 255.0),
        }
    }
}

/// WebGL2 (`GLSL ES 3.00`) and WebGPU portable sub-texel pixel-art composite upscaler WGSL shader,
/// matching `engine_render`'s `composite.wgsl` (`textureLoad` integer shift + 4-tap sharp-bilinear).
pub const COMPOSITE_UPSCALE_2D_WGSL: &str = r#"
struct CompositeUniform2d {
    surface_size: vec2<f32>,
    sub_texel_frac: vec2<f32>,
    dst_origin: vec2<i32>,
    dst_size: vec2<i32>,
    shift: vec2<i32>,
    scale: i32,
    srgb_output: u32,
    bar_color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> params: CompositeUniform2d;
@group(0) @binding(1) var scene: texture_2d<f32>;

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) pixel: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    let uv = vec2<f32>(f32((vertex_index << 1u) & 2u), f32(vertex_index & 2u));
    var out: VertexOutput;
    out.clip_position = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    out.pixel = uv * params.surface_size;
    return out;
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let clamped = max(c, vec3<f32>(0.0));
    let lo = clamped * 12.92;
    let hi = 1.055 * pow(clamped, vec3<f32>(1.0 / 2.4)) - vec3<f32>(0.055);
    return select(hi, lo, clamped <= vec3<f32>(0.0031308));
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.pixel));
    let d = p - params.dst_origin;
    if (any(d < vec2<i32>(0)) || any(d >= params.dst_size)) {
        var bar = params.bar_color.rgb;
        if (params.srgb_output != 0u) {
            bar = srgb_to_linear(bar);
        }
        return vec4<f32>(bar, params.bar_color.a);
    }

    let size = vec2<i32>(textureDimensions(scene));
    let logical_size = max(size - vec2<i32>(2), vec2<i32>(1));
    if (params.scale > 0 && all(params.dst_size == logical_size * params.scale)) {
        let texel = clamp(
            (d + params.shift) / params.scale + vec2<i32>(1),
            vec2<i32>(0),
            size - vec2<i32>(1),
        );
        var color = textureLoad(scene, texel, 0).rgb;
        if (params.srgb_output != 0u) {
            color = srgb_to_linear(color);
        }
        return vec4<f32>(color, 1.0);
    }

    let raw_scale_xy = max(
        vec2<f32>(params.dst_size) / vec2<f32>(logical_size),
        vec2<f32>(0.0001),
    );
    let sharpness = max(raw_scale_xy, vec2<f32>(1.0));
    let frac = clamp(params.sub_texel_frac, vec2<f32>(0.0), vec2<f32>(1.0));
    let src = (vec2<f32>(d) + vec2<f32>(0.5)) / raw_scale_xy + frac;
    let centered = src - vec2<f32>(0.5);
    let base_floor = floor(centered);
    let f = centered - base_floor;
    let f_sharp = clamp(
        (f - vec2<f32>(0.5)) * sharpness + vec2<f32>(0.5),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    let min_t = vec2<i32>(1);
    var max_tx = logical_size.x;
    if (frac.x > 0.0) {
        max_tx = size.x - 1;
    }
    var max_ty = logical_size.y;
    if (frac.y > 0.0) {
        max_ty = size.y - 1;
    }
    let max_t = vec2<i32>(max_tx, max_ty);
    let base_i = vec2<i32>(base_floor);
    let t0 = clamp(base_i + vec2<i32>(1), min_t, max_t);
    let t1 = clamp(base_i + vec2<i32>(2), min_t, max_t);

    let c00 = srgb_to_linear(textureLoad(scene, vec2<i32>(t0.x, t0.y), 0).rgb);
    let c10 = srgb_to_linear(textureLoad(scene, vec2<i32>(t1.x, t0.y), 0).rgb);
    let c01 = srgb_to_linear(textureLoad(scene, vec2<i32>(t0.x, t1.y), 0).rgb);
    let c11 = srgb_to_linear(textureLoad(scene, vec2<i32>(t1.x, t1.y), 0).rgb);
    let top = mix(c00, c10, f_sharp.x);
    let bot = mix(c01, c11, f_sharp.x);
    var blended = mix(top, bot, f_sharp.y);
    if (params.srgb_output == 0u) {
        blended = linear_to_srgb(blended);
    }
    return vec4<f32>(blended, 1.0);
}

@fragment
fn fs_overlay_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let p = vec2<i32>(floor(in.pixel));
    let d = p - params.dst_origin;
    if (any(d < vec2<i32>(0)) || any(d >= params.dst_size)) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let size = vec2<i32>(textureDimensions(scene));
    let logical_size = max(size - vec2<i32>(2), vec2<i32>(1));
    if (params.scale > 0 && all(params.dst_size == logical_size * params.scale)) {
        let texel = clamp(
            (d + params.shift) / params.scale + vec2<i32>(1),
            vec2<i32>(0),
            size - vec2<i32>(1),
        );
        let sample = textureLoad(scene, texel, 0);
        var color = sample.rgb;
        if (params.srgb_output != 0u) {
            color = srgb_to_linear(color);
        }
        return vec4<f32>(color, clamp(sample.a, 0.0, 1.0));
    }

    let raw_scale_xy = max(
        vec2<f32>(params.dst_size) / vec2<f32>(logical_size),
        vec2<f32>(0.0001),
    );
    let sharpness = max(raw_scale_xy, vec2<f32>(1.0));
    let frac = clamp(params.sub_texel_frac, vec2<f32>(0.0), vec2<f32>(1.0));
    let src = (vec2<f32>(d) + vec2<f32>(0.5)) / raw_scale_xy + frac;
    let centered = src - vec2<f32>(0.5);
    let base_floor = floor(centered);
    let f = centered - base_floor;
    let f_sharp = clamp(
        (f - vec2<f32>(0.5)) * sharpness + vec2<f32>(0.5),
        vec2<f32>(0.0),
        vec2<f32>(1.0),
    );
    let min_t = vec2<i32>(1);
    var max_tx = logical_size.x;
    if (frac.x > 0.0) {
        max_tx = size.x - 1;
    }
    var max_ty = logical_size.y;
    if (frac.y > 0.0) {
        max_ty = size.y - 1;
    }
    let max_t = vec2<i32>(max_tx, max_ty);
    let base_i = vec2<i32>(base_floor);
    let t0 = clamp(base_i + vec2<i32>(1), min_t, max_t);
    let t1 = clamp(base_i + vec2<i32>(2), min_t, max_t);

    let s00 = textureLoad(scene, vec2<i32>(t0.x, t0.y), 0);
    let s10 = textureLoad(scene, vec2<i32>(t1.x, t0.y), 0);
    let s01 = textureLoad(scene, vec2<i32>(t0.x, t1.y), 0);
    let s11 = textureLoad(scene, vec2<i32>(t1.x, t1.y), 0);
    let p00 = vec4<f32>(srgb_to_linear(s00.rgb) * s00.a, s00.a);
    let p10 = vec4<f32>(srgb_to_linear(s10.rgb) * s10.a, s10.a);
    let p01 = vec4<f32>(srgb_to_linear(s01.rgb) * s01.a, s01.a);
    let p11 = vec4<f32>(srgb_to_linear(s11.rgb) * s11.a, s11.a);
    let top = mix(p00, p10, f_sharp.x);
    let bot = mix(p01, p11, f_sharp.x);
    let pm = mix(top, bot, f_sharp.y);
    if (pm.a <= 1.0e-5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }
    var rgb = pm.rgb / pm.a;
    if (params.srgb_output == 0u) {
        rgb = linear_to_srgb(rgb);
    }
    return vec4<f32>(rgb, clamp(pm.a, 0.0, 1.0));
}
"#;

fn srgb_channel_to_linear_f64(u: u8) -> f64 {
    let c = f64::from(u) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn srgb_channel_to_linear_f32(u: u8) -> f32 {
    let c = f32::from(u) / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn linear_channel_to_srgb_u8(v: f32) -> u8 {
    let c = v.max(0.0);
    let s = if c <= 0.003_130_8 {
        c * 12.92
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    };
    let q = (f64::from(s) * 255.0).round().clamp(0.0, 255.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        q as u8
    }
}

/// Computes the render-pass [`ClearColor`] for `bar_rgba8`, linearizing RGB when `srgb_output` is
/// `true` so hardware `*Srgb` framebuffer encoding writes the exact `bar_rgba8` bytes.
#[must_use]
pub fn composite_clear_color_2d(bar_rgba8: [u8; 4], srgb_output: bool) -> ClearColor {
    if srgb_output {
        ClearColor {
            r: srgb_channel_to_linear_f64(bar_rgba8[0]),
            g: srgb_channel_to_linear_f64(bar_rgba8[1]),
            b: srgb_channel_to_linear_f64(bar_rgba8[2]),
            a: f64::from(bar_rgba8[3]) / 255.0,
        }
    } else {
        ClearColor {
            r: f64::from(bar_rgba8[0]) / 255.0,
            g: f64::from(bar_rgba8[1]) / 255.0,
            b: f64::from(bar_rgba8[2]) / 255.0,
            a: f64::from(bar_rgba8[3]) / 255.0,
        }
    }
}

/// Persistent GPU sub-texel pixel-art composite upscaler caching one [`RenderPipelineHandle`] per
/// output [`TextureFormat`] across frames, `resize()`, and `recreate_device_blocking()`.
pub struct CompositeUpscaler2d {
    ubo: BufferHandle,
    ubo_ring: DynamicBufferRing,
    in_flight_rings: [Vec<DynamicBufferRing>; 3],
    in_flight_bgs: [Vec<BindGroupHandle>; 3],
    frame_slot: usize,
    bgl: BindGroupLayoutHandle,
    shader: ShaderHandle,
    pipelines: Vec<(TextureFormat, RenderPipelineHandle)>,
    overlay_pipelines: Vec<(TextureFormat, RenderPipelineHandle)>,
}

impl CompositeUpscaler2d {
    /// Creates a [`CompositeUpscaler2d`] on `gpu`.
    pub fn new(gpu: &mut GpuDevice) -> Result<Self, GpuError> {
        let ubo = gpu.create_buffer(&BufferDesc {
            label: "composite_upscale_2d_ubo".to_owned(),
            size_bytes: u64::try_from(std::mem::size_of::<CompositeUniform2d>()).unwrap_or(64),
            usage: BufferUsage::UNIFORM | BufferUsage::COPY_DST,
        })?;
        let bgl = match gpu.create_bind_group_layout(&BindGroupLayoutDesc {
            label: "composite_upscale_2d_bgl".to_owned(),
            entries: vec![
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
            ],
        }) {
            Ok(l) => l,
            Err(err) => {
                let _ = gpu.destroy_buffer(ubo);
                return Err(err);
            }
        };
        let shader = match gpu.create_shader(&ShaderDesc {
            label: "composite_upscale_2d_wgsl".to_owned(),
            wgsl: COMPOSITE_UPSCALE_2D_WGSL.to_owned(),
        }) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = gpu.destroy_buffer(ubo);
                return Err(err);
            }
        };
        let ubo_ring = match DynamicBufferRing::new(
            gpu,
            &BufferRingDesc {
                label: "composite_upscale_2d_ubo_ring".to_owned(),
                bytes_per_frame: 4096,
                frames_in_flight: 3,
                usage: BufferUsage::UNIFORM,
            },
        ) {
            Ok(r) => r,
            Err(err) => {
                let _ = gpu.destroy_shader(shader);
                let _ = gpu.destroy_bind_group_layout(bgl);
                let _ = gpu.destroy_buffer(ubo);
                return Err(err);
            }
        };
        Ok(Self {
            ubo,
            ubo_ring,
            in_flight_rings: [Vec::new(), Vec::new(), Vec::new()],
            in_flight_bgs: [Vec::new(), Vec::new(), Vec::new()],
            frame_slot: 0,
            bgl,
            shader,
            pipelines: Vec::new(),
            overlay_pipelines: Vec::new(),
        })
    }

    /// Advances the per-frame dynamic uniform ring and reclaims 3-frame-retired bind groups/rings.
    pub fn begin_frame(&mut self, gpu: &mut GpuDevice) {
        self.frame_slot = (self.frame_slot + 1) % 3;
        for bg in self.in_flight_bgs[self.frame_slot].drain(..) {
            let _ = gpu.destroy_bind_group(bg);
        }
        for ring in self.in_flight_rings[self.frame_slot].drain(..) {
            let _ = ring.destroy(gpu);
        }
        self.ubo_ring.begin_frame();
    }

    fn alloc_uniform_slice(
        &mut self,
        gpu: &mut GpuDevice,
        uniform: &CompositeUniform2d,
    ) -> Result<RingSlice, GpuError> {
        let bytes = bytemuck::bytes_of(uniform);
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
                    label: "composite_upscale_2d_ubo_ring_grown".to_owned(),
                    bytes_per_frame: next_bpf,
                    frames_in_flight: 3,
                    usage: BufferUsage::UNIFORM,
                },
            )?;
            let old_ring = std::mem::replace(&mut self.ubo_ring, new_ring);
            self.in_flight_rings[self.frame_slot].push(old_ring);
        }
        self.ubo_ring.write_bytes(gpu, bytes)
    }

    fn build_transient_scene_bg(
        &mut self,
        gpu: &mut GpuDevice,
        ubo_slice: RingSlice,
        scene_margin_tex: TextureHandle,
    ) -> Result<BindGroupHandle, GpuError> {
        let ubo_sz = u64::try_from(std::mem::size_of::<CompositeUniform2d>()).unwrap_or(64);
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "composite_upscale_2d_transient_bg".to_owned(),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: ubo_slice.buffer,
                        offset: ubo_slice.offset,
                        size: Some(ubo_sz),
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(scene_margin_tex),
                },
            ],
        })?;
        self.in_flight_bgs[self.frame_slot].push(bg);
        Ok(bg)
    }

    /// Encodes `scene_margin_tex -> dst_tex` (`dst_format`) onto an existing [`engine_gpu::FrameEncoder`]
    /// without submitting mid-frame.
    #[allow(clippy::too_many_arguments)]
    pub fn encode_to_texture(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut engine_gpu::FrameEncoder,
        scene_margin_tex: TextureHandle,
        dst_tex: TextureHandle,
        dst_format: TextureFormat,
        layout: &ViewportLayout2d,
        sub_texel_frac: [f32; 2],
    ) -> Result<(), GpuError> {
        let srgb_output = dst_format.is_srgb();
        let pipe = self.ensure_pipeline(gpu, dst_format)?;
        let uniform = CompositeUniform2d::from_layout(layout, sub_texel_frac, srgb_output);
        let slice = self.alloc_uniform_slice(gpu, &uniform)?;
        let bg = self.build_transient_scene_bg(gpu, slice, scene_margin_tex)?;
        let clear = composite_clear_color_2d(layout.bar_rgba8, srgb_output);
        let (dst_w, dst_h) = gpu.texture_dimensions(dst_tex)?;
        let scissor = clip_composite_scissor_2d(layout.scissor_rect_px, dst_w, dst_h);
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "composite_upscale_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(dst_tex, clear)],
                depth_attachment: None,
            },
            |pass| {
                if let Some([sx, sy, sw, sh]) = scissor {
                    pass.set_scissor_rect(sx, sy, sw, sh);
                    pass.set_pipeline(pipe)?;
                    pass.set_bind_group(0, bg)?;
                    pass.draw(0..3, 0..1);
                }
                Ok(())
            },
        )
    }

    fn ensure_overlay_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        format: TextureFormat,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(&(_, pipe)) = self.overlay_pipelines.iter().find(|&&(f, _)| f == format) {
            return Ok(pipe);
        }
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: format!("overlay_composite_2d_{format:?}"),
            shader: self.shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_overlay_main".to_owned()),
            bind_group_layouts: vec![self.bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format,
                blend: BlendMode::AlphaBlend,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.overlay_pipelines.push((format, pipe));
        Ok(pipe)
    }

    /// Alpha-blends a transparent `(W*D + 2) × (H*D + 2)` `scene_margin_tex` over an already-rendered
    /// `dst_tex` (`LoadOp::Load`, scissored to `layout.scissor_rect_px`, Route B `OverlayComposite`
    /// `ADR-0010` §4 parity).
    #[allow(clippy::too_many_arguments)]
    pub fn encode_overlay_to_texture(
        &mut self,
        gpu: &mut GpuDevice,
        enc: &mut engine_gpu::FrameEncoder,
        scene_margin_tex: TextureHandle,
        dst_tex: TextureHandle,
        dst_format: TextureFormat,
        layout: &ViewportLayout2d,
        sub_texel_frac: [f32; 2],
    ) -> Result<(), GpuError> {
        let srgb_output = dst_format.is_srgb();
        let pipe = self.ensure_overlay_pipeline(gpu, dst_format)?;
        let uniform = CompositeUniform2d::from_layout(layout, sub_texel_frac, srgb_output);
        let slice = self.alloc_uniform_slice(gpu, &uniform)?;
        let bg = self.build_transient_scene_bg(gpu, slice, scene_margin_tex)?;
        let (dst_w, dst_h) = gpu.texture_dimensions(dst_tex)?;
        let scissor = clip_composite_scissor_2d(layout.scissor_rect_px, dst_w, dst_h);
        enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "overlay_composite_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment {
                    target: ColorTarget::Texture(dst_tex),
                    resolve_target: None,
                    load: LoadOp::Load,
                    store: StoreOp::Store,
                }],
                depth_attachment: None,
            },
            |pass| {
                if let Some([sx, sy, sw, sh]) = scissor {
                    pass.set_scissor_rect(sx, sy, sw, sh);
                    pass.set_pipeline(pipe)?;
                    pass.set_bind_group(0, bg)?;
                    pass.draw(0..3, 0..1);
                }
                Ok(())
            },
        )
    }

    fn ensure_pipeline(
        &mut self,
        gpu: &mut GpuDevice,
        format: TextureFormat,
    ) -> Result<RenderPipelineHandle, GpuError> {
        if let Some(&(_, pipe)) = self.pipelines.iter().find(|&&(f, _)| f == format) {
            return Ok(pipe);
        }
        let pipe = gpu.create_render_pipeline(&RenderPipelineDesc {
            label: format!("composite_upscale_2d_{format:?}"),
            shader: self.shader,
            vertex_entry: "vs_main".to_owned(),
            fragment_entry: Some("fs_main".to_owned()),
            bind_group_layouts: vec![self.bgl],
            vertex_buffers: Vec::new(),
            color_targets: vec![ColorTargetState {
                format,
                blend: BlendMode::Opaque,
            }],
            depth: None,
            topology: PrimitiveTopology::TriangleList,
            cull_mode: CullMode::None,
            sample_count: 1,
        })?;
        self.pipelines.push((format, pipe));
        Ok(pipe)
    }

    /// Upscales a `(W*D + 2) × (H*D + 2)` `scene_margin_tex` into `dst_tex` (`dst_format`) using
    /// `layout` and `sub_texel_frac`.
    pub fn upscale_to_texture(
        &mut self,
        gpu: &mut GpuDevice,
        scene_margin_tex: TextureHandle,
        dst_tex: TextureHandle,
        dst_format: TextureFormat,
        layout: &ViewportLayout2d,
        sub_texel_frac: [f32; 2],
    ) -> Result<(), GpuError> {
        let srgb_output = dst_format.is_srgb();
        let pipe = self.ensure_pipeline(gpu, dst_format)?;
        let uniform = CompositeUniform2d::from_layout(layout, sub_texel_frac, srgb_output);
        gpu.write_buffer(self.ubo, 0, bytemuck::bytes_of(&uniform))?;
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "composite_upscale_2d_bg".to_owned(),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: self.ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(scene_margin_tex),
                },
            ],
        })?;
        let clear = composite_clear_color_2d(layout.bar_rgba8, srgb_output);
        let (dst_w, dst_h) = gpu.texture_dimensions(dst_tex)?;
        let scissor = clip_composite_scissor_2d(layout.scissor_rect_px, dst_w, dst_h);
        let mut enc = gpu.create_encoder("composite_upscale_2d");
        let pass_res = enc.render_pass(
            gpu,
            None,
            &RenderPassDesc {
                label: "composite_upscale_2d_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_texture(dst_tex, clear)],
                depth_attachment: None,
            },
            |pass| {
                if let Some([sx, sy, sw, sh]) = scissor {
                    pass.set_scissor_rect(sx, sy, sw, sh);
                    pass.set_pipeline(pipe)?;
                    pass.set_bind_group(0, bg)?;
                    pass.draw(0..3, 0..1);
                }
                Ok(())
            },
        );
        if let Err(err) = pass_res {
            let _ = gpu.destroy_bind_group(bg);
            return Err(err);
        }
        let submit_res = gpu.try_submit(enc);
        let _ = gpu.destroy_bind_group(bg);
        submit_res
    }

    /// Upscales a `(W*D + 2) × (H*D + 2)` `scene_margin_tex` directly onto an acquired
    /// [`SurfaceFrame`] (`surface_format`).
    pub fn upscale_to_surface(
        &mut self,
        gpu: &mut GpuDevice,
        surface_format: TextureFormat,
        frame: &SurfaceFrame,
        scene_margin_tex: TextureHandle,
        layout: &ViewportLayout2d,
        sub_texel_frac: [f32; 2],
    ) -> Result<(), GpuError> {
        let srgb_output = surface_format.is_srgb();
        let pipe = self.ensure_pipeline(gpu, surface_format)?;
        let uniform = CompositeUniform2d::from_layout(layout, sub_texel_frac, srgb_output);
        gpu.write_buffer(self.ubo, 0, bytemuck::bytes_of(&uniform))?;
        let bg = gpu.create_bind_group(&BindGroupDesc {
            label: "composite_upscale_2d_surface_bg".to_owned(),
            layout: self.bgl,
            entries: vec![
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::Buffer {
                        buffer: self.ubo,
                        offset: 0,
                        size: None,
                    },
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::Texture(scene_margin_tex),
                },
            ],
        })?;
        let clear = composite_clear_color_2d(layout.bar_rgba8, srgb_output);
        let (surf_w, surf_h) = frame.dimensions();
        let scissor = clip_composite_scissor_2d(layout.scissor_rect_px, surf_w, surf_h);
        let mut enc = gpu.create_encoder("composite_upscale_2d_surface");
        let pass_res = enc.render_pass(
            gpu,
            Some(frame),
            &RenderPassDesc {
                label: "composite_upscale_2d_surface_pass".to_owned(),
                color_attachments: vec![ColorAttachment::clear_surface(clear)],
                depth_attachment: None,
            },
            |pass| {
                if let Some([sx, sy, sw, sh]) = scissor {
                    pass.set_scissor_rect(sx, sy, sw, sh);
                    pass.set_pipeline(pipe)?;
                    pass.set_bind_group(0, bg)?;
                    pass.draw(0..3, 0..1);
                }
                Ok(())
            },
        );
        if let Err(err) = pass_res {
            let _ = gpu.destroy_bind_group(bg);
            return Err(err);
        }
        let submit_res = gpu.try_submit(enc);
        let _ = gpu.destroy_bind_group(bg);
        submit_res
    }

    /// Destroys all GPU handles owned by this [`CompositeUpscaler2d`].
    pub fn destroy(mut self, gpu: &mut GpuDevice) -> Result<(), GpuError> {
        for slot in &mut self.in_flight_bgs {
            for bg in slot.drain(..) {
                gpu.destroy_bind_group(bg)?;
            }
        }
        for slot in &mut self.in_flight_rings {
            for ring in slot.drain(..) {
                ring.destroy(gpu)?;
            }
        }
        self.ubo_ring.destroy(gpu)?;
        for (_, pipe) in self.pipelines.drain(..) {
            gpu.destroy_render_pipeline(pipe)?;
        }
        for (_, pipe) in self.overlay_pipelines.drain(..) {
            gpu.destroy_render_pipeline(pipe)?;
        }
        gpu.destroy_shader(self.shader)?;
        gpu.destroy_bind_group_layout(self.bgl)?;
        gpu.destroy_buffer(self.ubo)?;
        Ok(())
    }
}

fn clip_composite_scissor_2d(
    scissor: Option<[u32; 4]>,
    target_w: u32,
    target_h: u32,
) -> Option<[u32; 4]> {
    let [sx, sy, sw, sh] = scissor?;
    if sx >= target_w || sy >= target_h || sw == 0 || sh == 0 {
        return None;
    }
    let x_end = sx.saturating_add(sw).min(target_w);
    let y_end = sy.saturating_add(sh).min(target_h);
    let cw = x_end.saturating_sub(sx);
    let ch = y_end.saturating_sub(sy);
    (cw > 0 && ch > 0).then_some([sx, sy, cw, ch])
}

/// Pure-Rust CPU reference oracle for [`CompositeUpscaler2d`], mirroring both the exact integer
/// `sub_pixel_shift_2d` path and the fractional 4-tap linear-light sharp-bilinear path of
/// [`COMPOSITE_UPSCALE_2D_WGSL`] (including letterbox bars and `layout.scissor_rect_px`).
pub fn composite_upscale_cpu_2d(
    scene_rgba8: &[u8],
    scene_target_size_px: [u32; 2],
    layout: &ViewportLayout2d,
    sub_texel_frac: [f32; 2],
    out_rgba8: &mut [u8],
) {
    let scene_w = scene_target_size_px[0];
    let scene_h = scene_target_size_px[1];
    let out_w = layout.surface_size_px[0];
    let out_h = layout.surface_size_px[1];
    if scene_w == 0 || scene_h == 0 || out_w == 0 || out_h == 0 {
        return;
    }
    let Some(scene_need) = u64::from(scene_w)
        .checked_mul(u64::from(scene_h))
        .and_then(|p| p.checked_mul(4))
        .and_then(|b| usize::try_from(b).ok())
    else {
        return;
    };
    let Some(out_need) = u64::from(out_w)
        .checked_mul(u64::from(out_h))
        .and_then(|p| p.checked_mul(4))
        .and_then(|b| usize::try_from(b).ok())
    else {
        return;
    };
    if scene_rgba8.len() < scene_need || out_rgba8.len() < out_need {
        return;
    }

    for px in out_rgba8[..out_need].as_chunks_mut::<4>().0 {
        px.copy_from_slice(&layout.bar_rgba8);
    }
    let Some([sx, sy, sw, sh]) = layout.scissor_rect_px else {
        return;
    };

    let logical_w = scene_w.saturating_sub(2).max(1);
    let logical_h = scene_h.saturating_sub(2).max(1);
    let texel_scale_opt = layout.texel_upscale();
    let texel_scale_u32 = texel_scale_opt.unwrap_or(0);
    let scale_i64 = i64::from(texel_scale_u32);
    let dst_w_i64 = i64::from(layout.dst_size_px[0]);
    let dst_h_i64 = i64::from(layout.dst_size_px[1]);
    let log_w_i64 = i64::from(logical_w);
    let log_h_i64 = i64::from(logical_h);
    let is_integer = scale_i64 > 0
        && dst_w_i64 == log_w_i64.saturating_mul(scale_i64)
        && dst_h_i64 == log_h_i64.saturating_mul(scale_i64);
    let shift = texel_scale_opt.map_or([0, 0], |ts| sub_pixel_shift_2d(sub_texel_frac, ts));
    let max_tx = i32::try_from(scene_w - 1).unwrap_or(0);
    let max_ty = i32::try_from(scene_h - 1).unwrap_or(0);

    let fetch_rgb = |tx: i32, ty: i32| -> [u8; 3] {
        let cx = u32::try_from(tx.clamp(0, max_tx)).unwrap_or(0);
        let cy = u32::try_from(ty.clamp(0, max_ty)).unwrap_or(0);
        let idx =
            usize::try_from((u64::from(cy) * u64::from(scene_w) + u64::from(cx)) * 4).unwrap_or(0);
        [scene_rgba8[idx], scene_rgba8[idx + 1], scene_rgba8[idx + 2]]
    };

    let x_end = sx.saturating_add(sw).min(out_w);
    let y_end = sy.saturating_add(sh).min(out_h);
    let out_w_usize = usize::try_from(out_w).unwrap_or(0);

    for py in sy..y_end {
        let py_i32 = i32::try_from(py).unwrap_or(0);
        let py_usize = usize::try_from(py).unwrap_or(0);
        for px in sx..x_end {
            let px_i32 = i32::try_from(px).unwrap_or(0);
            let dx = i64::from(px) - i64::from(layout.dst_origin_px[0]);
            let dy = i64::from(py) - i64::from(layout.dst_origin_px[1]);
            if dx < 0 || dy < 0 || dx >= dst_w_i64 || dy >= dst_h_i64 {
                continue;
            }
            let out_idx = (py_usize * out_w_usize + usize::try_from(px).unwrap_or(0)) * 4;
            if is_integer {
                let tx = i32::try_from(
                    ((dx + i64::from(shift[0])) / scale_i64 + 1).clamp(0, i64::from(max_tx)),
                )
                .unwrap_or(0);
                let ty = i32::try_from(
                    ((dy + i64::from(shift[1])) / scale_i64 + 1).clamp(0, i64::from(max_ty)),
                )
                .unwrap_or(0);
                let [r, g, b] = fetch_rgb(tx, ty);
                out_rgba8[out_idx..out_idx + 4].copy_from_slice(&[r, g, b, 255]);
            } else if let Some((t0, t1, f_sharp)) = composite_sharp_bilinear_for_logical_2d(
                [logical_w, logical_h],
                layout.dst_origin_px,
                layout.dst_size_px,
                sub_texel_frac,
                [px_i32, py_i32],
            ) {
                let c00 = fetch_rgb(t0[0], t0[1]).map(srgb_channel_to_linear_f32);
                let c10 = fetch_rgb(t1[0], t0[1]).map(srgb_channel_to_linear_f32);
                let c01 = fetch_rgb(t0[0], t1[1]).map(srgb_channel_to_linear_f32);
                let c11 = fetch_rgb(t1[0], t1[1]).map(srgb_channel_to_linear_f32);
                let mut rgb = [0u8; 3];
                for c in 0..3 {
                    let top = c00[c] + (c10[c] - c00[c]) * f_sharp[0];
                    let bot = c01[c] + (c11[c] - c01[c]) * f_sharp[0];
                    let lin = top + (bot - top) * f_sharp[1];
                    rgb[c] = linear_channel_to_srgb_u8(lin);
                }
                out_rgba8[out_idx..out_idx + 4].copy_from_slice(&[rgb[0], rgb[1], rgb[2], 255]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viewport_layout_letterbox_expand_integer_crop_zoom_steps_and_fractional_fallback() {
        // 1. Letterbox 320x180 -> 1000x600: scale = 3 (960x540 centered at [20, 30]).
        let cfg = ViewportConfig2d {
            internal_size_px: [320, 180],
            scaling_mode: ScalingMode2d::Letterbox {
                bar_rgba8: [12, 16, 24, 255],
            },
            ..ViewportConfig2d::default()
        };
        let lb = ViewportLayout2d::compute(&cfg, [1000, 600]);
        assert_eq!(lb.scale, 3);
        assert_eq!(lb.logical_size_px, [320, 180]);
        assert_eq!(lb.dst_size_px, [960, 540]);
        assert_eq!(lb.dst_origin_px, [20, 30]);
        assert_eq!(lb.scene_target_size_px(), [322, 182]);
        assert_eq!(lb.scissor_rect_px, Some([20, 30, 960, 540]));
        assert_eq!(lb.texel_upscale(), Some(3));

        // 2. Zoom +1 step (`scale = 4`) shrinks logical view to ceil(960/4) x ceil(540/4) = 240x135,
        //    preserving unzoomed scissor [20, 30, 960, 540]!
        let zoomed_cfg = ViewportConfig2d {
            zoom_steps: 1,
            ..cfg
        };
        let zm = ViewportLayout2d::compute(&zoomed_cfg, [1000, 600]);
        assert_eq!(zm.scale, 4);
        assert_eq!(zm.logical_size_px, [240, 135]);
        assert_eq!(zm.scissor_rect_px, Some([20, 30, 960, 540]));

        // 3. Expand 320x180 -> 1000x600: scale = 3, logical = ceil(1000/3) x ceil(600/3) = 334x200.
        let exp = ViewportLayout2d::compute(
            &ViewportConfig2d {
                scaling_mode: ScalingMode2d::Expand,
                ..cfg
            },
            [1000, 600],
        );
        assert_eq!(exp.scale, 3);
        assert_eq!(exp.logical_size_px, [334, 200]);
        assert_eq!(exp.dst_origin_px, [-1, 0]);

        // 4. IntegerCrop 320x180 -> 1000x600: scale = max(ceil(1000/320), ceil(600/180)) = 4 (1280x720).
        let crop = ViewportLayout2d::compute(
            &ViewportConfig2d {
                scaling_mode: ScalingMode2d::IntegerCrop,
                ..cfg
            },
            [1000, 600],
        );
        assert_eq!(crop.scale, 4);
        assert_eq!(crop.dst_size_px, [1280, 720]);
        assert_eq!(crop.dst_origin_px, [-140, -60]);
        assert_eq!(crop.scissor_rect_px, Some([0, 0, 1000, 600]));

        // 5. Fractional sharp-bilinear fallback when `raw_scale < 2` (480x270 = 1.5x of 320x180):
        let frac_layout = ViewportLayout2d::compute(
            &ViewportConfig2d {
                sharp_upscale_below_scale: Some(2),
                ..cfg
            },
            [480, 300],
        );
        assert!(frac_layout.is_fractional_upscale());
        assert_eq!(frac_layout.texel_upscale(), None);
        assert_eq!(frac_layout.dst_size_px, [480, 270]);
        assert_eq!(frac_layout.dst_origin_px, [0, 15]);
    }

    #[test]
    fn composite_uniform_and_cpu_upscaler_respect_scene_density_shift() {
        // 64x36 logical @ scene_density = 2 -> 128x72 interior SceneTarget (130x74 with margin),
        // upscaled to 256x144 physical (`scale = 4`, `texel_upscale = Some(2)`).
        // With `sub_texel_frac = [0.5, 0.75]`, shift MUST be `round([0.5, 0.75] * 2) = [1, 2]`
        // (matching `composite_source_texel_2d`), NEVER `round([0.5, 0.75] * 4) = [2, 3]`!
        let cfg = ViewportConfig2d {
            internal_size_px: [64, 36],
            scene_density: 2,
            ..ViewportConfig2d::default()
        };
        let layout = ViewportLayout2d::compute(&cfg, [256, 144]);
        assert_eq!(layout.scale, 4);
        assert_eq!(layout.texel_upscale(), Some(2));

        let frac = [0.5, 0.75];
        let u = CompositeUniform2d::from_layout(&layout, frac, false);
        assert_eq!(u.scale, 2);
        assert_eq!(
            u.shift,
            [1, 2],
            "CompositeUniform2d::from_layout must scale shift by texel_upscale (2), not layout.scale (4)"
        );

        let [tw, th] = layout.scene_target_size_px();
        assert_eq!([tw, th], [130, 74]);
        let mut scene = vec![0u8; (tw * th * 4) as usize];
        // Paint margin+interior row `ty = 2` bright green and `ty = 3` bright red.
        for x in 0..tw {
            let i2 = ((2 * tw + x) * 4) as usize;
            scene[i2..i2 + 4].copy_from_slice(&[20, 220, 60, 255]);
            let i3 = ((3 * tw + x) * 4) as usize;
            scene[i3..i3 + 4].copy_from_slice(&[230, 30, 40, 255]);
        }
        let mut out = vec![0u8; 256 * 144 * 4];
        composite_upscale_cpu_2d(&scene, [tw, th], &layout, frac, &mut out);
        // At physical `dy = 1`: `(dy + shift.y) / texel_upscale + 1 = (1 + 2) / 2 + 1 = 2` (green),
        // whereas buggy `shift.y = 3` sampled `(1 + 3) / 2 + 1 = 3` (red)!
        let src_tx = composite_source_texel_2d(&layout, u.shift, [0, 1]).unwrap();
        assert_eq!(src_tx[1], 2);
        let row1_px0 = &out[(256 * 4)..(256 * 4 + 4)];
        assert_eq!(
            row1_px0,
            &[20, 220, 60, 255],
            "composite_upscale_cpu_2d must sample ty=2 at dy=1 under scene_density=2"
        );
    }

    #[test]
    fn composite_sample_helpers_never_overflow_extreme_i32_coordinates() {
        let cfg = ViewportConfig2d {
            internal_size_px: [64, 36],
            ..ViewportConfig2d::default()
        };
        let mut layout = ViewportLayout2d::compute(&cfg, [256, 144]);
        layout.dst_origin_px = [100, 100];
        assert_eq!(
            composite_source_texel_2d(&layout, [0, 0], [i32::MIN, 0]),
            None
        );
        assert!(composite_source_texel_2d(&layout, [i32::MAX, i32::MAX], [110, 110]).is_some());
        assert_eq!(
            composite_sharp_bilinear_sample_2d(&layout, [0.5, 0.5], [i32::MIN, i32::MIN]),
            None
        );
        #[allow(clippy::cast_sign_loss)]
        let huge_logical = [i32::MAX as u32, 1];
        assert!(
            composite_sharp_bilinear_for_logical_2d(
                huge_logical,
                [0, 0],
                [100, 100],
                [0.5, 0.0],
                [0, 0],
            )
            .is_some()
        );
    }
}
