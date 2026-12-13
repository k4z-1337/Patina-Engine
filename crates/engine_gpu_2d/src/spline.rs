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
fn dist_2d(a: [f32; 2], b: [f32; 2]) -> f32 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

#[inline]
fn lerp_2d(a: [f32; 2], b: [f32; 2], t: f32) -> [f32; 2] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// Evaluates one centripetal (`alpha = 0.5`) Catmull-Rom segment between `p1` and `p2` at `u in [0, 1]`.
fn eval_centripetal_catmull_rom(
    p0: [f32; 2],
    p1: [f32; 2],
    p2: [f32; 2],
    p3: [f32; 2],
    u: f32,
) -> [f32; 2] {
    let dt0 = dist_2d(p0, p1).sqrt().max(1e-4);
    let dt1 = dist_2d(p1, p2).sqrt().max(1e-4);
    let dt2 = dist_2d(p2, p3).sqrt().max(1e-4);

    let t0 = 0.0f32;
    let t1 = t0 + dt0;
    let t2 = t1 + dt1;
    let t3 = t2 + dt2;
    let t = t1 + (t2 - t1) * u.clamp(0.0, 1.0);

    let a1 = lerp_2d(p0, p1, (t - t0) / (t1 - t0));
    let a2 = lerp_2d(p1, p2, (t - t1) / (t2 - t1));
    let a3 = lerp_2d(p2, p3, (t - t2) / (t3 - t2));

    let b1 = lerp_2d(a1, a2, (t - t0) / (t2 - t0));
    let b2 = lerp_2d(a2, a3, (t - t1) / (t3 - t1));

    lerp_2d(b1, b2, (t - t1) / (t2 - t1))
}

#[inline]
fn normalize_or(v: [f32; 2], fallback: [f32; 2]) -> [f32; 2] {
    let len = v[0].hypot(v[1]);
    if len > 1e-6 {
        [v[0] / len, v[1] / len]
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

        let get_pt = |idx: isize| -> [f32; 2] {
            if self.closed {
                let n_i = isize::try_from(n).unwrap_or(1);
                let wrapped = usize::try_from(idx.rem_euclid(n_i)).unwrap_or(0);
                self.points[wrapped]
            } else if idx < 0 {
                // Mirror ghost endpoint for smooth C1 boundary tangent
                let p0 = self.points[0];
                let p1 = self.points[1];
                [p0[0] + (p0[0] - p1[0]), p0[1] + (p0[1] - p1[1])]
            } else if usize::try_from(idx).unwrap_or(n) >= n {
                let last = self.points[n - 1];
                let prev = self.points[n - 2];
                [last[0] + (last[0] - prev[0]), last[1] + (last[1] - prev[1])]
            } else {
                self.points[usize::try_from(idx).unwrap_or(0)]
            }
        };

        let mut raw_pts = Vec::with_capacity(
            seg_count
                .saturating_mul(usize::try_from(subs).unwrap_or(1))
                .saturating_add(1),
        );
        let subs_f = f32::from(u16::try_from(subs).unwrap_or(1));
        for seg in 0..seg_count {
            let s_i = isize::try_from(seg).unwrap_or(0);
            let p0 = get_pt(s_i - 1);
            let p1 = get_pt(s_i);
            let p2 = get_pt(s_i + 1);
            let p3 = get_pt(s_i + 2);
            for step in 0..subs {
                let u = f32::from(u16::try_from(step).unwrap_or(0)) / subs_f;
                raw_pts.push(eval_centripetal_catmull_rom(p0, p1, p2, p3, u));
            }
        }
        if self.closed {
            raw_pts.push(self.points[0]);
        } else {
            raw_pts.push(self.points[n - 1]);
        }

        let mut out = Vec::with_capacity(raw_pts.len());
        let mut arc_len = 0.0f32;
        for i in 0..raw_pts.len() {
            let p = raw_pts[i];
            if i > 0 {
                arc_len += dist_2d(raw_pts[i - 1], p);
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
            let tangent = normalize_or([next[0] - prev[0], next[1] - prev[1]], [1.0, 0.0]);
            // Y-down left-to-right (+X) -> upward normal is [0, -1] = [tangent.y, -tangent.x].
            let normal = [tangent[1], -tangent[0]];
            out.push(SplineSample2d {
                pos_px: p,
                tangent,
                normal,
                arc_length_px: arc_len,
            });
        }
        out
    }

    /// Interpolates exact position, tangent, and outward normal at arc length `dist_px`.
    #[must_use]
    pub fn sample_at_distance(samples: &[SplineSample2d], dist_px: f32) -> Option<SplineSample2d> {
        let first = samples.first().copied()?;
        let last = samples.last().copied()?;
        if samples.len() == 1 || !dist_px.is_finite() || dist_px <= first.arc_length_px {
            return Some(first);
        }
        if dist_px >= last.arc_length_px {
            return Some(last);
        }
        for pair in samples.windows(2) {
            let a = pair[0];
            let b = pair[1];
            if dist_px <= b.arc_length_px {
                let span = (b.arc_length_px - a.arc_length_px).max(1e-6);
                let t = ((dist_px - a.arc_length_px) / span).clamp(0.0, 1.0);
                let pos_px = lerp_2d(a.pos_px, b.pos_px, t);
                let tangent = normalize_or(lerp_2d(a.tangent, b.tangent, t), a.tangent);
                let normal = [tangent[1], -tangent[0]];
                return Some(SplineSample2d {
                    pos_px,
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
        for pair in samples.windows(2) {
            let a = pair[0];
            let b = pair[1];
            let min_x = a.pos_px[0].min(b.pos_px[0]);
            let max_x = a.pos_px[0].max(b.pos_px[0]);
            if x_px >= min_x && x_px <= max_x {
                let dx = b.pos_px[0] - a.pos_px[0];
                let t = if dx.abs() > 1e-6 {
                    ((x_px - a.pos_px[0]) / dx).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let y = a.pos_px[1] + (b.pos_px[1] - a.pos_px[1]) * t;
                let n = normalize_or(lerp_2d(a.normal, b.normal, t), [0.0, -1.0]);
                return Some((y, n));
            }
        }
        None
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
            if dist_2d(a, b) > 1e-3 {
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
                // Quantize to 1/256 px to eliminate platform libm ULP noise while proving geometry identity.
                #[allow(clippy::cast_possible_truncation)]
                let q = (v * 256.0).round().clamp(-2_000_000.0, 2_000_000.0) as i32;
                mix(&q.to_le_bytes());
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
    let thickness = style.thickness_px.max(0.5);
    let overlap = style.join_overlap_px.max(0.0);
    let mut emitted = 0u32;

    for (idx, pair) in samples.windows(2).enumerate() {
        let a = pair[0].pos_px;
        let b = pair[1].pos_px;
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let seg_len = dx.hypot(dy);
        if seg_len < 1e-3 {
            continue;
        }
        let eff_len = seg_len + overlap;
        let mid_x = (a[0] + b[0]) * 0.5;
        let mid_y = (a[1] + b[1]) * 0.5;
        let angle = dy.atan2(dx);
        let idx_u64 = u64::try_from(idx).unwrap_or(0);
        out.push(Sprite2d {
            texture: style.texture,
            normal_texture: None,
            pos_px: [mid_x - eff_len * 0.5, mid_y - thickness * 0.5],
            size_px: [eff_len, thickness],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: style.tint,
            layer: style.layer,
            blend: style.blend,
            sort_y: style.sort_y,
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
    let min_x = samples
        .iter()
        .map(|s| s.pos_px[0])
        .fold(f32::INFINITY, f32::min);
    let max_x = samples
        .iter()
        .map(|s| s.pos_px[0])
        .fold(f32::NEG_INFINITY, f32::max);
    let col_w = style.fill_column_width_px.max(1.0);
    let mut emitted = 0u32;

    if min_x.is_finite() && max_x.is_finite() && max_x > min_x {
        let mut x = min_x;
        let mut col_idx = 0u64;
        while x < max_x && col_idx < 4096 {
            let sample_x = (x + col_w * 0.5).min(max_x);
            if let Some((surf_y, _)) = Spline2d::height_at_x(samples, sample_x) {
                let h = style.fill_bottom_y_px - surf_y;
                if h > 0.5 {
                    out.push(Sprite2d {
                        texture: style.fill_texture,
                        normal_texture: None,
                        pos_px: [x, surf_y],
                        size_px: [col_w + 0.5, h],
                        uv_rect: [0.0, 0.0, 1.0, 1.0],
                        tint: style.fill_tint,
                        layer: style.layer,
                        blend: BlendMode::Opaque,
                        sort_y: style.sort_y,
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
            x += col_w;
            col_idx = col_idx.saturating_add(1);
        }
    }

    let cap_emitted = emit_spline_ribbon_sprites(
        samples,
        &SplineRibbonStyle2d {
            texture: style.cap_texture,
            thickness_px: style.cap_thickness_px,
            join_overlap_px: 1.5,
            tint: style.cap_tint,
            layer: style.layer,
            blend: BlendMode::AlphaBlend,
            sort_y: style.sort_y + 0.01,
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
