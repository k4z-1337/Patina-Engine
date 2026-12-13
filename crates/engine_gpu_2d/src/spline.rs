//! Deterministic 2D centripetal Catmull-Rom spline terrain, textured ribbons, ground height/normal
//! queries, and 2D shadow-occluder extraction for `engine_gpu_2d`.
//!
//! Emits batched [`Sprite2d`] instances directly into [`crate::Renderer2d`] (single draw call on
//! `NativeBindingArray`) and extracts [`ShadowSegment2d`] edges for [`crate::DynamicLighting2dFeature`].

use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::lighting::ShadowSegment2d;
use crate::renderer::Sprite2d;
use crate::sort_key::Layer2d;

/// One sampled point along a evaluated [`Spline2d`] polyline (Y-down pixel coordinates).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SplineSample2d {
    /// World-space pixel position `[x, y]`.
    pub pos_px: [f32; 2],
    /// Unit tangent pointing forward along the curve.
    pub tangent: [f32; 2],
    /// Unit outward/upward normal (`[tangent.y, -tangent.x]` — points `-Y` up on left-to-right ground).
    pub normal: [f32; 2],
    /// Cumulative arc length from sample `0` in pixels.
    pub arc_length_px: f32,
}

/// Centripetal Catmull-Rom 2D spline (`alpha = 0.5`, cusp- and loop-free on uneven control points).
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
pub struct Spline2d {
    /// Ordered control points in world pixels `[x, y]` (Y-down).
    pub points: Vec<[f32; 2]>,
    /// Whether the spline wraps smoothly from the last control point back to the first.
    pub closed: bool,
}

#[inline]
fn clean_pt_f64(p: [f32; 2]) -> [f64; 2] {
    [
        if p[0].is_finite() {
            f64::from(p[0])
        } else {
            0.0
        },
        if p[1].is_finite() {
            f64::from(p[1])
        } else {
            0.0
        },
    ]
}

#[inline]
fn f64_to_finite_f32(v: f64) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    #[allow(clippy::cast_possible_truncation)]
    let out = v.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
    out
}

#[inline]
fn dist_2d_f64(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
fn lerp_2d_f64(a: [f64; 2], b: [f64; 2], t: f64) -> [f64; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// Evaluates one centripetal (`alpha = 0.5`) Catmull-Rom segment between `p1` and `p2` at `u in [0, 1]`.
fn eval_centripetal_catmull_rom_f64(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    u: f64,
) -> [f64; 2] {
    let dt0 = dist_2d_f64(p0, p1).sqrt().max(1e-6);
    let dt1 = dist_2d_f64(p1, p2).sqrt().max(1e-6);
    let dt2 = dist_2d_f64(p2, p3).sqrt().max(1e-6);

    let t0 = 0.0_f64;
    let t1 = t0 + dt0;
    let t2 = t1 + dt1;
    let t3 = t2 + dt2;
    let t = t1 + (t2 - t1) * u.clamp(0.0, 1.0);

    let a1 = lerp_2d_f64(p0, p1, (t - t0) / (t1 - t0));
    let a2 = lerp_2d_f64(p1, p2, (t - t1) / (t2 - t1));
    let a3 = lerp_2d_f64(p2, p3, (t - t2) / (t3 - t2));

    let b1 = lerp_2d_f64(a1, a2, (t - t0) / (t2 - t0));
    let b2 = lerp_2d_f64(a2, a3, (t - t1) / (t3 - t1));

    lerp_2d_f64(b1, b2, (t - t1) / (t2 - t1))
}

#[inline]
fn normalize_or_f64(v: [f64; 2], fallback: [f32; 2]) -> [f32; 2] {
    let len = v[0].hypot(v[1]);
    if len > 1e-12 && len.is_finite() {
        #[allow(clippy::cast_possible_truncation)]
        [(v[0] / len) as f32, (v[1] / len) as f32]
    } else {
        fallback
    }
}

impl Spline2d {
    /// Creates an open 2D spline from control points.
    #[must_use]
    pub fn open(points: Vec<[f32; 2]>) -> Self {
        Self {
            points,
            closed: false,
        }
    }

    /// Creates a closed-loop 2D spline from control points.
    #[must_use]
    pub fn closed(points: Vec<[f32; 2]>) -> Self {
        Self {
            points,
            closed: true,
        }
    }

    /// Evaluates a deterministic polyline with tangents, outward normals, and cumulative arc length.
    #[must_use]
    pub fn sample_polyline(&self, subdivisions_per_segment: u32) -> Vec<SplineSample2d> {
        let n = self.points.len();
        if n < 2 {
            return Vec::new();
        }
        let subs = subdivisions_per_segment.clamp(1, 64);
        let seg_count = if self.closed { n } else { n - 1 };

        let get_pt = |idx: isize| -> [f64; 2] {
            if self.closed {
                let n_i = isize::try_from(n).unwrap_or(1);
                let wrapped = usize::try_from(idx.rem_euclid(n_i)).unwrap_or(0);
                clean_pt_f64(self.points[wrapped])
            } else if idx < 0 {
                // Mirror ghost endpoint in `f64` so extreme `f32` control points never overflow!
                let p0 = clean_pt_f64(self.points[0]);
                let p1 = clean_pt_f64(self.points[1]);
                [p0[0] + (p0[0] - p1[0]), p0[1] + (p0[1] - p1[1])]
            } else if usize::try_from(idx).unwrap_or(n) >= n {
                let last = clean_pt_f64(self.points[n - 1]);
                let prev = clean_pt_f64(self.points[n - 2]);
                [last[0] + (last[0] - prev[0]), last[1] + (last[1] - prev[1])]
            } else {
                clean_pt_f64(self.points[usize::try_from(idx).unwrap_or(0)])
            }
        };

        let mut raw_pts = Vec::with_capacity(
            seg_count
                .saturating_mul(usize::try_from(subs).unwrap_or(1))
                .saturating_add(1),
        );
        let subs_f = f64::from(subs);
        for seg in 0..seg_count {
            let s_i = isize::try_from(seg).unwrap_or(0);
            let p0 = get_pt(s_i - 1);
            let p1 = get_pt(s_i);
            let p2 = get_pt(s_i + 1);
            let p3 = get_pt(s_i + 2);
            for step in 0..subs {
                let u = f64::from(step) / subs_f;
                raw_pts.push(eval_centripetal_catmull_rom_f64(p0, p1, p2, p3, u));
            }
        }
        if self.closed {
            raw_pts.push(clean_pt_f64(self.points[0]));
        } else {
            raw_pts.push(clean_pt_f64(self.points[n - 1]));
        }

        let mut out = Vec::with_capacity(raw_pts.len());
        let mut arc_len = 0.0_f64;
        for i in 0..raw_pts.len() {
            let p = raw_pts[i];
            if i > 0 {
                let d = dist_2d_f64(raw_pts[i - 1], p);
                if d.is_finite() {
                    arc_len += d;
                }
            }
            let prev = if i > 0 {
                raw_pts[i - 1]
            } else if self.closed && raw_pts.len() >= 2 {
                raw_pts[raw_pts.len() - 2]
            } else {
                p
            };
            let next = if i + 1 < raw_pts.len() {
                raw_pts[i + 1]
            } else if self.closed && raw_pts.len() >= 2 {
                raw_pts[1]
            } else {
                p
            };
            let tangent = normalize_or_f64([next[0] - prev[0], next[1] - prev[1]], [1.0, 0.0]);
            // Y-down left-to-right (+X) -> upward normal is [0, -1] = [tangent.y, -tangent.x].
            let normal = [tangent[1], -tangent[0]];
            out.push(SplineSample2d {
                pos_px: [f64_to_finite_f32(p[0]), f64_to_finite_f32(p[1])],
                tangent,
                normal,
                arc_length_px: f64_to_finite_f32(arc_len),
            });
        }
        out
    }

    /// Interpolates exact position, tangent, and outward normal at arc length `dist_px`.
    #[must_use]
    pub fn sample_at_distance(samples: &[SplineSample2d], dist_px: f32) -> Option<SplineSample2d> {
        let clean_sample = |mut s: SplineSample2d| -> SplineSample2d {
            s.pos_px = s.pos_px.map(|v| if v.is_finite() { v } else { 0.0 });
            s.tangent = normalize_or_f64(clean_pt_f64(s.tangent), [1.0, 0.0]);
            s.normal = [s.tangent[1], -s.tangent[0]];
            if !s.arc_length_px.is_finite() || s.arc_length_px < 0.0 {
                s.arc_length_px = 0.0;
            }
            s
        };
        let first = clean_sample(samples.first().copied()?);
        let last = clean_sample(samples.last().copied()?);
        if samples.len() == 1 || !dist_px.is_finite() || dist_px <= first.arc_length_px {
            return Some(first);
        }
        if dist_px >= last.arc_length_px {
            return Some(last);
        }
        let dist_f64 = f64::from(dist_px);
        for pair in samples.windows(2) {
            let a = clean_sample(pair[0]);
            let b = clean_sample(pair[1]);
            if dist_px <= b.arc_length_px {
                let span = (f64::from(b.arc_length_px) - f64::from(a.arc_length_px)).max(1e-6);
                let t = ((dist_f64 - f64::from(a.arc_length_px)) / span).clamp(0.0, 1.0);
                let p = lerp_2d_f64(clean_pt_f64(a.pos_px), clean_pt_f64(b.pos_px), t);
                let tan_lerp = lerp_2d_f64(clean_pt_f64(a.tangent), clean_pt_f64(b.tangent), t);
                let tangent = normalize_or_f64(tan_lerp, a.tangent);
                let normal = [tangent[1], -tangent[0]];
                return Some(SplineSample2d {
                    pos_px: [f64_to_finite_f32(p[0]), f64_to_finite_f32(p[1])],
                    tangent,
                    normal,
                    arc_length_px: dist_px,
                });
            }
        }
        Some(last)
    }

    /// Queries the ground surface `(y_px, normal)` at horizontal coordinate `x_px` along an open
    /// terrain polyline (useful for snapping 2D characters and 2-bone IK feet onto hills).
    #[must_use]
    pub fn height_at_x(samples: &[SplineSample2d], x_px: f32) -> Option<(f32, [f32; 2])> {
        if samples.len() < 2 || !x_px.is_finite() {
            return None;
        }
        let x_f64 = f64::from(x_px);
        let mut best: Option<(f64, [f32; 2])> = None;
        for pair in samples.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if !a.pos_px[0].is_finite()
                || !a.pos_px[1].is_finite()
                || !b.pos_px[0].is_finite()
                || !b.pos_px[1].is_finite()
            {
                continue;
            }
            let min_x = f64::from(a.pos_px[0].min(b.pos_px[0]));
            let max_x = f64::from(a.pos_px[0].max(b.pos_px[0]));
            if x_f64 >= min_x && x_f64 <= max_x {
                let dx = f64::from(b.pos_px[0]) - f64::from(a.pos_px[0]);
                let t = if dx.abs() > 1e-6 {
                    ((x_f64 - f64::from(a.pos_px[0])) / dx).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let y =
                    f64::from(a.pos_px[1]) + (f64::from(b.pos_px[1]) - f64::from(a.pos_px[1])) * t;
                let mut n = normalize_or_f64(
                    lerp_2d_f64(clean_pt_f64(a.normal), clean_pt_f64(b.normal), t),
                    [0.0, -1.0],
                );
                // Orient ground normal upward (-Y in Y-down 2D coordinates) even on right-to-left splines.
                if n[1] > 0.0 {
                    n = [-n[0], -n[1]];
                }
                if best.is_none_or(|(best_y, _)| y < best_y) {
                    best = Some((y, n));
                }
            }
        }
        best.map(|(y, n)| (f64_to_finite_f32(y), n))
    }

    /// Extracts up to `max_segments` 2D raycast shadow occluders along the sampled spline polyline.
    #[must_use]
    pub fn extract_shadow_segments(
        samples: &[SplineSample2d],
        max_segments: u32,
    ) -> Vec<ShadowSegment2d> {
        if samples.len() < 2 || max_segments == 0 {
            return Vec::new();
        }
        let edge_count = samples.len() - 1;
        let max_u = usize::try_from(max_segments).unwrap_or(32).max(1);
        let stride = edge_count.div_ceil(max_u).max(1);
        let mut out = Vec::with_capacity(edge_count.min(max_u));
        let mut i = 0usize;
        while i < edge_count && out.len() < max_u {
            let next = (i + stride).min(edge_count);
            let a = samples[i].pos_px;
            let b = samples[next].pos_px;
            if a[0].is_finite()
                && a[1].is_finite()
                && b[0].is_finite()
                && b[1].is_finite()
                && dist_2d_f64(clean_pt_f64(a), clean_pt_f64(b)) > 1e-3
            {
                out.push(ShadowSegment2d::new(a, b));
            }
            i = next;
        }
        out
    }

    /// Deterministic fixed-width 64-bit FNV-1a digest of the evaluated polyline geometry.
    #[must_use]
    pub fn geometry_digest_u64(&self, subdivisions_per_segment: u32) -> u64 {
        let samples = self.sample_polyline(subdivisions_per_segment);
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        let count_u32 = u32::try_from(samples.len()).unwrap_or(u32::MAX);
        mix(&count_u32.to_le_bytes());
        for s in &samples {
            for v in [
                s.pos_px[0],
                s.pos_px[1],
                s.tangent[0],
                s.tangent[1],
                s.arc_length_px,
            ] {
                // Quantize to 1/256 px in i64 across [-3.5e16, 3.5e16] px (strictly within i64) to
                // eliminate platform libm ULP noise without colliding coordinates beyond +-7,812.5 px;
                // finite magnitudes above 9.0e18 / 256 have integer ULPs >> 1 px and hash exact f32 bits.
                let scaled = (f64::from(v) * 256.0).round();
                if (-9.0e18_f64..=9.0e18_f64).contains(&scaled) {
                    // Bound proven: |scaled| <= 9.0e18 < i64::MAX (9.223e18).
                    #[allow(clippy::cast_possible_truncation)]
                    let q = scaled as i64;
                    mix(&[1]);
                    mix(&q.to_le_bytes());
                } else if v.is_finite() {
                    let bits = if v == 0.0 { 0_u32 } else { v.to_bits() };
                    mix(&[2]);
                    mix(&bits.to_le_bytes());
                } else {
                    let bits = if v.is_nan() {
                        0x7fc0_0000_u32
                    } else {
                        v.to_bits()
                    };
                    mix(&[0]);
                    mix(&bits.to_le_bytes());
                }
            }
        }
        h
    }
}

/// Visual styling for emitting a textured 2D ribbon along a [`Spline2d`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplineRibbonStyle2d {
    /// Ribbon texture slot handle.
    pub texture: TextureSlotHandle,
    /// Ribbon thickness perpendicular to the curve in logical pixels.
    pub thickness_px: f32,
    /// Extra longitudinal overlap in pixels at segment joins (eliminates bend cracks, default `1.5`).
    pub join_overlap_px: f32,
    /// Linear RGBA tint multiplier.
    pub tint: [f32; 4],
    /// Render layer.
    pub layer: Layer2d,
    /// Blend mode.
    pub blend: BlendMode,
    /// Deterministic Y-sort key.
    pub sort_y: f32,
}

/// Emits rotated textured ribbon [`Sprite2d`] quads along `samples` directly into `out`.
pub fn emit_spline_ribbon_sprites(
    samples: &[SplineSample2d],
    style: &SplineRibbonStyle2d,
    stable_id_base: u64,
    out: &mut Vec<Sprite2d>,
) -> u32 {
    if samples.len() < 2 {
        return 0;
    }
    let thickness = if style.thickness_px.is_finite() {
        f64::from(style.thickness_px).clamp(0.5, 1.0e9)
    } else {
        4.0
    };
    let overlap = if style.join_overlap_px.is_finite() {
        f64::from(style.join_overlap_px).clamp(0.0, 1.0e6)
    } else {
        0.0
    };
    let clean_tint = style.tint.map(|c| if c.is_finite() { c } else { 1.0 });
    let clean_sort_y = if style.sort_y.is_finite() {
        style.sort_y
    } else {
        0.0
    };
    let mut emitted = 0u32;

    for (idx, pair) in samples.windows(2).enumerate() {
        let raw_a = pair[0].pos_px;
        let raw_b = pair[1].pos_px;
        if !raw_a[0].is_finite()
            || !raw_a[1].is_finite()
            || !raw_b[0].is_finite()
            || !raw_b[1].is_finite()
        {
            continue;
        }
        let a = [f64::from(raw_a[0]), f64::from(raw_a[1])];
        let b = [f64::from(raw_b[0]), f64::from(raw_b[1])];
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let seg_len = dx.hypot(dy);
        if !seg_len.is_finite() || seg_len < 1e-3 {
            continue;
        }
        let eff_len = seg_len + overlap;
        let mid_x = a[0] * 0.5 + b[0] * 0.5;
        let mid_y = a[1] * 0.5 + b[1] * 0.5;
        #[allow(clippy::cast_possible_truncation)]
        let angle = dy.atan2(dx) as f32;
        if !angle.is_finite() {
            continue;
        }
        let idx_u64 = u64::try_from(idx).unwrap_or(0);
        out.push(Sprite2d {
            texture: style.texture,
            normal_texture: None,
            pos_px: [
                f64_to_finite_f32(mid_x - eff_len * 0.5),
                f64_to_finite_f32(mid_y - thickness * 0.5),
            ],
            size_px: [f64_to_finite_f32(eff_len), f64_to_finite_f32(thickness)],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: clean_tint,
            layer: style.layer,
            blend: style.blend,
            sort_y: clean_sort_y,
            rotation_rad: angle,
            sway_shear_x: 0.0,
            pivot_uv: [0.5, 0.5],
            flip_x: false,
            flip_y: false,
            fx: crate::renderer::SpriteFx2d::default(),
            mask_interaction: crate::renderer::SpriteMaskInteraction::NONE,
            clip_rect_px: None,
            render_layer: None,
            ysort: None,
            sorting_group: None,
            stable_id: stable_id_base.saturating_add(idx_u64),
        });
        emitted = emitted.saturating_add(1);
    }
    emitted
}

/// Visual styling for emitting filled curved 2D spline terrain (subsurface fill + sloped top cap).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SplineTerrainStyle2d {
    /// Subsurface fill texture (dirt / rock / cliff).
    pub fill_texture: TextureSlotHandle,
    /// Curved top-edge cap ribbon texture (grass / snow / stone trim).
    pub cap_texture: TextureSlotHandle,
    /// Horizontal spacing of subsurface fill columns in pixels (default `2.0`).
    pub fill_column_width_px: f32,
    /// World Y coordinate (Y-down) to extend subsurface terrain fill down to (e.g. viewport bottom `90.0`).
    pub fill_bottom_y_px: f32,
    /// Thickness of the curved top-cap turf ribbon in pixels.
    pub cap_thickness_px: f32,
    /// Subsurface fill tint.
    pub fill_tint: [f32; 4],
    /// Top-cap ribbon tint.
    pub cap_tint: [f32; 4],
    /// Render layer for terrain fill & cap.
    pub layer: Layer2d,
    /// Deterministic Y-sort key.
    pub sort_y: f32,
}

/// Emits solid subsurface terrain fill columns plus a smooth rotated top-cap ribbon along `samples`.
pub fn emit_spline_terrain_sprites(
    samples: &[SplineSample2d],
    style: &SplineTerrainStyle2d,
    stable_id_base: u64,
    out: &mut Vec<Sprite2d>,
) -> u32 {
    if samples.len() < 2 {
        return 0;
    }
    let finite_samples: Vec<SplineSample2d> = samples
        .iter()
        .copied()
        .filter(|s| s.pos_px[0].is_finite() && s.pos_px[1].is_finite())
        .collect();
    let min_x = finite_samples
        .iter()
        .map(|s| f64::from(s.pos_px[0]))
        .fold(f64::INFINITY, f64::min);
    let max_x = finite_samples
        .iter()
        .map(|s| f64::from(s.pos_px[0]))
        .fold(f64::NEG_INFINITY, f64::max);
    let col_w = if style.fill_column_width_px.is_finite() {
        style.fill_column_width_px.clamp(1.0, 1.0e6)
    } else {
        2.0
    };
    let clean_fill_tint = style.fill_tint.map(|c| if c.is_finite() { c } else { 1.0 });
    let clean_sort_y = if style.sort_y.is_finite() {
        style.sort_y
    } else {
        0.0
    };
    let mut emitted = 0u32;

    if finite_samples.len() >= 2
        && min_x.is_finite()
        && max_x.is_finite()
        && max_x > min_x
        && style.fill_bottom_y_px.is_finite()
    {
        let span = max_x - min_x;
        // Account for the `f32` ULP spacing at `max(|min_x|, |max_x|)` so `+100 km` terrain columns
        // never snap onto an 8-px `f32` grid with narrower 2.5-px widths (leaving 5.5-px holes)!
        let max_abs_x = f64_to_finite_f32(min_x.abs().max(max_x.abs()));
        let x_ulp =
            f64::from(f32::from_bits(max_abs_x.to_bits().saturating_add(1)) - max_abs_x).max(0.0);
        let col_w_f64 = f64::from(col_w).max(span / 4096.0);
        let col_w_eff = f64_to_finite_f32(col_w_f64).max(1.0);
        let col_render_w = (f64::from(col_w_eff) + 0.5).max(x_ulp + 0.5);
        let mut col_idx = 0u64;
        while col_idx < 4096 {
            #[allow(clippy::cast_precision_loss)]
            let x_f64 = min_x + (col_idx as f64) * col_w_f64;
            if x_f64 >= max_x {
                break;
            }
            let sample_x_f64 = (x_f64 + col_w_f64 * 0.5).min(max_x);
            let x = f64_to_finite_f32(x_f64);
            let sample_x = f64_to_finite_f32(sample_x_f64);
            if let Some((surf_y, _)) = Spline2d::height_at_x(&finite_samples, sample_x) {
                let h = f64::from(style.fill_bottom_y_px) - f64::from(surf_y);
                if h.is_finite() && h > 0.5 {
                    out.push(Sprite2d {
                        texture: style.fill_texture,
                        normal_texture: None,
                        pos_px: [x, surf_y],
                        size_px: [f64_to_finite_f32(col_render_w), f64_to_finite_f32(h)],
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        tint: clean_fill_tint,
                        layer: style.layer,
                        blend: BlendMode::Opaque,
                        sort_y: clean_sort_y,
                        rotation_rad: 0.0,
                        sway_shear_x: 0.0,
                        pivot_uv: [0.5, 0.5],
                        flip_x: false,
                        flip_y: false,
                        fx: crate::renderer::SpriteFx2d::default(),
                        mask_interaction: crate::renderer::SpriteMaskInteraction::NONE,
                        clip_rect_px: None,
                        render_layer: None,
                        ysort: None,
                        sorting_group: None,
                        stable_id: stable_id_base.saturating_add(col_idx),
                    });
                    emitted = emitted.saturating_add(1);
                }
            }
            col_idx = col_idx.saturating_add(1);
        }
    }

    let cap_sort_y = {
        let cand = clean_sort_y + 0.01;
        if cand > clean_sort_y {
            cand
        } else if (0.0..f32::MAX).contains(&clean_sort_y) {
            f32::from_bits(clean_sort_y.to_bits().saturating_add(1))
        } else if clean_sort_y < 0.0 {
            f32::from_bits(clean_sort_y.to_bits().saturating_sub(1))
        } else {
            clean_sort_y
        }
    };
    let cap_emitted = emit_spline_ribbon_sprites(
        samples,
        &SplineRibbonStyle2d {
            texture: style.cap_texture,
            thickness_px: style.cap_thickness_px,
            join_overlap_px: 1.5,
            tint: style.cap_tint,
            layer: style.layer,
            blend: BlendMode::AlphaBlend,
            sort_y: cap_sort_y,
        },
        stable_id_base.saturating_add(10_000),
        out,
    );
    emitted.saturating_add(cap_emitted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn centripetal_catmull_rom_interpolates_control_points_monotonically_and_queries_height() {
        let hill = Spline2d::open(vec![
            [0.0, 70.0],
            [40.0, 62.0],
            [80.0, 38.0],
            [120.0, 60.0],
            [160.0, 72.0],
        ]);
        let samples = hill.sample_polyline(8);
        assert_eq!(samples.len(), 4 * 8 + 1);
        assert!((samples[0].pos_px[0] - 0.0).abs() < 1e-4);
        assert!((samples[0].pos_px[1] - 70.0).abs() < 1e-4);
        assert!((samples[16].pos_px[0] - 80.0).abs() < 1e-4);
        assert!((samples[16].pos_px[1] - 38.0).abs() < 1e-4);

        // Arc length must increase strictly monotonically and height_at_x hits exact crest at x=80!
        for w in samples.windows(2) {
            assert!(w[1].arc_length_px > w[0].arc_length_px);
        }
        let (crest_y, crest_n) = Spline2d::height_at_x(&samples, 80.0).expect("crest query");
        assert!((crest_y - 38.0).abs() < 0.05);
        assert!(
            crest_n[1] < -0.95,
            "hill crest normal must point upward (-Y), got {crest_n:?}"
        );

        let mid_dist = samples.last().unwrap().arc_length_px * 0.5;
        let mid = Spline2d::sample_at_distance(&samples, mid_dist).expect("mid arc sample");
        assert!((mid.arc_length_px - mid_dist).abs() < 1e-4);

        // Shadow-segment decimation respects budget cap cleanly.
        let segs = Spline2d::extract_shadow_segments(&samples, 10);
        assert!(!segs.is_empty() && segs.len() <= 10);
        assert_ne!(hill.geometry_digest_u64(8), 0);
    }

    #[test]
    fn closed_spline_wraps_smoothly_back_to_origin() {
        let island = Spline2d::closed(vec![
            [40.0, 30.0],
            [90.0, 26.0],
            [110.0, 55.0],
            [60.0, 68.0],
            [25.0, 52.0],
        ]);
        let samples = island.sample_polyline(6);
        assert_eq!(samples.len(), 5 * 6 + 1);
        let first = samples.first().unwrap().pos_px;
        let last = samples.last().unwrap().pos_px;
        assert!((first[0] - last[0]).abs() < 1e-4 && (first[1] - last[1]).abs() < 1e-4);
    }
}
