//! Deterministic 2D Wall-Occluded Visibility Polygons, Persistent Fog-of-War Exploration Grid,
//! and Lazy GPU Fog-of-War / Iris-Wipe Masking Pass for [`crate::Renderer2d`].
//!
//! - **Exact Wall-Occluded Line-of-Sight (`compute_visibility_polygon_2d`):** casts deterministic
//!   `f64` rays against [`crate::ShadowSegment2d`] wall occluders (such as walls extracted by
//!   [`crate::TilemapChunk2d::extract_wall_occluders`] or [`crate::Spline2d::extract_shadow_segments`])
//!   for both 360° vision radii and directional flashlight/stealth sight cones, with matching CPU
//!   [`VisibilityPolygon2d::contains_point_world`] queries for gameplay/AI parity.
//! - **Persistent Exploration Memory (`FogOfWarGrid2d`):** tracks explored vs unexplored world
//!   cells (`MAX_FOW_GRID_DIM = 256`) updated deterministically from visibility polygons or circles
//!   and uploaded with smooth bilinear filtering.
//! - **Lazy Zero-Overhead GPU Shroud & Iris-Wipe (`VISIBILITY_MASK_2D_WGSL`, `FOG_OF_WAR_2D_WGSL`):**
//!   zero GPU allocations or passes when unused; composites cleanly before `Layer2d::UI` so HUD,
//!   minimap, and dialogue stay crisp and un-fogged on top across Vulkan, WebGPU, GL, and WebGL2.

use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::lighting::ShadowSegment2d;

/// Maximum width or height (in cells) of a [`FogOfWarGrid2d`] exploration map (`256×256`).
pub const MAX_FOW_GRID_DIM: u32 = 256;
/// Maximum vertex count uploaded per frame to the lazy 2D visibility-mask pass (`8,192`).
pub const MAX_VISIBILITY_VERTICES_2D: u32 = 8_192;
/// Maximum index count uploaded per frame to the lazy 2D visibility-mask pass (`16,384`).
pub const MAX_VISIBILITY_INDICES_2D: u32 = 16_384;

/// Per-vertex record for [`VISIBILITY_MASK_2D_WGSL`] (`16` bytes, `Pod`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct VisibilityVertex2d {
    /// World-space 2D position in logical pixels. The renderer uploads it relative to the
    /// camera origin, subtracted in `f64`.
    pub pos_world: [f32; 2],
    /// Normalized radial distance from observer (`0.0` at center, `1.0` at outer sight perimeter).
    pub radial_t: f32,
    /// Edge feather width fraction (`0.01..=1.0`; small values yield crisp iris-wipe borders).
    pub feather: f32,
}

/// Uniform block for [`FOG_OF_WAR_2D_WGSL`] (`64` bytes, `Pod`).
#[repr(C)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Pod, Zeroable)]
pub struct GpuFogOfWar2dUniform {
    /// Unexplored shroud RGB + shroud opacity (`0.0..=1.0`).
    pub unexplored_rgba: [f32; 4],
    /// Explored-but-not-currently-visible tint RGB + brightness multiplier (`0.0..=1.0`).
    pub explored_tint_strength: [f32; 4],
    /// `[camera_origin_x - grid_origin_x, camera_origin_y - grid_origin_y, inv_grid_world_w,
    /// inv_grid_world_h]`. The offset is computed in `f64`, so the shader adds only small values.
    pub grid_offset_inv_size: [f32; 4],
    /// `[has_explored_grid (0/1), explored_desaturation (0..1), 0.0, 0.0]`.
    pub flags_pad: [f32; 4],
}

const _: () = {
    assert!(std::mem::size_of::<VisibilityVertex2d>() == 16);
    assert!(std::mem::size_of::<GpuFogOfWar2dUniform>() == 64);
};

/// Result of [`compute_visibility_polygon_2d`] or [`VisibilityPolygon2d::circle`]: a triangle-fan
/// sight polygon centered at `origin_world` that respects wall occluders and radial reach.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VisibilityPolygon2d {
    /// Observer origin in 2D world pixels.
    pub origin_world: [f32; 2],
    /// Maximum sight radius in world pixels.
    pub radius_px: f32,
    /// Outer radial softness fraction (`0.02` = crisp iris edge, `0.25` = soft torch falloff).
    pub feather: f32,
    /// Perimeter vertices in counter-clockwise / ascending angular order around `origin_world`.
    pub perimeter_world: Vec<[f32; 2]>,
    /// Whether the fan wraps seamlessly from the last perimeter vertex back to vertex `0`
    /// (`true` for 360° vision, `false` for a bounded directional cone).
    pub closed_ring: bool,
}

impl VisibilityPolygon2d {
    /// Builds an unobstructed circular reveal / iris-wipe polygon centered at `origin_world`.
    #[must_use]
    pub fn circle(origin_world: [f32; 2], radius_px: f32, segments: u32, feather: f32) -> Self {
        let clean_orig = [
            if origin_world[0].is_finite() {
                origin_world[0]
            } else {
                0.0
            },
            if origin_world[1].is_finite() {
                origin_world[1]
            } else {
                0.0
            },
        ];
        let r = if radius_px.is_finite() {
            radius_px.clamp(0.0, 1.0e7)
        } else {
            0.0
        };
        let clean_feather = if feather.is_finite() {
            feather.clamp(0.01, 1.0)
        } else {
            0.15
        };
        let segs = segments.clamp(12, 128);
        let mut perimeter_world = Vec::with_capacity(usize::try_from(segs).unwrap_or(32));
        if r > 0.0 {
            for i in 0..segs {
                let angle = (f64::from(i) / f64::from(segs)) * std::f64::consts::TAU;
                #[allow(clippy::cast_possible_truncation)]
                let x = clean_orig[0] + (f64::from(r) * angle.cos()) as f32;
                #[allow(clippy::cast_possible_truncation)]
                let y = clean_orig[1] + (f64::from(r) * angle.sin()) as f32;
                perimeter_world.push([x, y]);
            }
        }
        Self {
            origin_world: clean_orig,
            radius_px: r,
            feather: clean_feather,
            perimeter_world,
            closed_ring: true,
        }
    }

    /// Tests whether `point_world` lies inside this visibility polygon (CPU gameplay/stealth sync).
    #[must_use]
    pub fn contains_point_world(&self, point_world: [f32; 2]) -> bool {
        let n = self.perimeter_world.len();
        if n < 2
            || !self.radius_px.is_finite()
            || self.radius_px <= 0.0
            || !point_world[0].is_finite()
            || !point_world[1].is_finite()
            || !self.origin_world[0].is_finite()
            || !self.origin_world[1].is_finite()
        {
            return false;
        }
        let tri_count = if self.closed_ring { n } else { n - 1 };
        let o = [
            f64::from(self.origin_world[0]),
            f64::from(self.origin_world[1]),
        ];
        let p = [f64::from(point_world[0]), f64::from(point_world[1])];
        for i in 0..tri_count {
            let a_f = self.perimeter_world[i];
            let b_f = self.perimeter_world[(i + 1) % n];
            if !a_f[0].is_finite()
                || !a_f[1].is_finite()
                || !b_f[0].is_finite()
                || !b_f[1].is_finite()
            {
                continue;
            }
            let a = [f64::from(a_f[0]), f64::from(a_f[1])];
            let b = [f64::from(b_f[0]), f64::from(b_f[1])];
            if point_in_triangle_f64(p, o, a, b) {
                return true;
            }
        }
        false
    }

    /// Appends triangle-fan vertices & indices for GPU rendering into `VISIBILITY_MASK_2D_WGSL`.
    pub fn append_mask_geometry(
        &self,
        out_verts: &mut Vec<VisibilityVertex2d>,
        out_indices: &mut Vec<u32>,
    ) {
        let n = self.perimeter_world.len();
        if n < 2
            || !self.radius_px.is_finite()
            || self.radius_px <= 0.0
            || !self.origin_world[0].is_finite()
            || !self.origin_world[1].is_finite()
            || !self
                .perimeter_world
                .iter()
                .all(|pt| pt[0].is_finite() && pt[1].is_finite())
        {
            return;
        }
        let max_v = usize::try_from(MAX_VISIBILITY_VERTICES_2D).unwrap_or(8_192);
        let max_i = usize::try_from(MAX_VISIBILITY_INDICES_2D).unwrap_or(16_384);
        let tri_count = if self.closed_ring { n } else { n - 1 };
        if out_verts.len().saturating_add(n + 1) > max_v
            || out_indices
                .len()
                .saturating_add(tri_count.saturating_mul(3))
                > max_i
        {
            return;
        }
        let Ok(center_idx) = u32::try_from(out_verts.len()) else {
            return;
        };
        let feather = if self.feather.is_finite() {
            self.feather.clamp(0.01, 1.0)
        } else {
            0.15
        };
        out_verts.push(VisibilityVertex2d {
            pos_world: self.origin_world,
            radial_t: 0.0,
            feather,
        });
        let inv_r = 1.0 / f64::from(self.radius_px.max(1e-4));
        for &pt in &self.perimeter_world {
            let dx = f64::from(pt[0]) - f64::from(self.origin_world[0]);
            let dy = f64::from(pt[1]) - f64::from(self.origin_world[1]);
            let dist = dx.hypot(dy);
            #[allow(clippy::cast_possible_truncation)]
            let radial_t = (dist * inv_r).clamp(0.0, 1.0) as f32;
            out_verts.push(VisibilityVertex2d {
                pos_world: pt,
                radial_t,
                feather,
            });
        }
        for i in 0..tri_count {
            let Ok(i0) = u32::try_from(i) else {
                break;
            };
            let Ok(i1) = u32::try_from((i + 1) % n) else {
                break;
            };
            out_indices.push(center_idx);
            out_indices.push(center_idx + 1 + i0);
            out_indices.push(center_idx + 1 + i1);
        }
    }

    /// Deterministic cross-width `u64` FNV-1a digest over canonical `f32` perimeter vertices.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let len_u64 = u64::try_from(self.perimeter_world.len()).unwrap_or(0);
        mix(&mut h, &len_u64.to_le_bytes());
        mix(&mut h, &[u8::from(self.closed_ring)]);
        for v in [
            self.origin_world[0],
            self.origin_world[1],
            self.radius_px,
            self.feather,
        ] {
            mix(&mut h, &canon_f32_bits_vis(v).to_le_bytes());
        }
        for pt in &self.perimeter_world {
            mix(&mut h, &canon_f32_bits_vis(pt[0]).to_le_bytes());
            mix(&mut h, &canon_f32_bits_vis(pt[1]).to_le_bytes());
        }
        h
    }
}

/// Computes a deterministic wall-occluded 2D visibility polygon from `origin_world` with maximum
/// range `radius_px` against `occluders` (`ShadowSegment2d`).
///
/// Pass `cone = None` for full 360° line-of-sight, or `cone = Some((center_angle_rad, half_angle_rad))`
/// for a directional flashlight / guard vision cone.
#[must_use]
pub fn compute_visibility_polygon_2d(
    origin_world: [f32; 2],
    radius_px: f32,
    occluders: &[ShadowSegment2d],
    cone: Option<(f32, f32)>,
    feather: f32,
) -> VisibilityPolygon2d {
    let clean_orig = [
        if origin_world[0].is_finite() {
            origin_world[0]
        } else {
            0.0
        },
        if origin_world[1].is_finite() {
            origin_world[1]
        } else {
            0.0
        },
    ];
    let clean_feather = if feather.is_finite() {
        feather.clamp(0.01, 1.0)
    } else {
        0.15
    };
    let clean_cone = cone.and_then(|(dir_rad, half_rad)| {
        let d = if dir_rad.is_finite() { dir_rad } else { 0.0 };
        let h = if half_rad.is_finite() {
            half_rad.clamp(0.02, std::f32::consts::PI)
        } else {
            0.5
        };
        if h >= std::f32::consts::PI - 1.0e-5 {
            None
        } else {
            Some((d, h))
        }
    });
    let r = if radius_px.is_finite() {
        radius_px.clamp(0.0, 1.0e7)
    } else {
        0.0
    };
    if r <= 1e-4 {
        return VisibilityPolygon2d {
            origin_world: clean_orig,
            radius_px: 0.0,
            feather: clean_feather,
            perimeter_world: Vec::new(),
            closed_ring: clean_cone.is_none(),
        };
    }

    let ox = f64::from(clean_orig[0]);
    let oy = f64::from(clean_orig[1]);
    let r64 = f64::from(r);

    // Collect ray angles: uniform arc samples + ±eps jittered rays toward every wall endpoint.
    let mut angles: Vec<f64> = Vec::with_capacity(64 + occluders.len().saturating_mul(6));
    let closed_ring = match clean_cone {
        None => {
            const RING_RAYS: u32 = 48;
            for i in 0..RING_RAYS {
                let a = (f64::from(i) / f64::from(RING_RAYS)) * std::f64::consts::TAU
                    - std::f64::consts::PI;
                angles.push(a);
            }
            for seg in occluders {
                if !seg.a_px[0].is_finite()
                    || !seg.a_px[1].is_finite()
                    || !seg.b_px[0].is_finite()
                    || !seg.b_px[1].is_finite()
                {
                    continue;
                }
                for ep in [seg.a_px, seg.b_px] {
                    let dx = f64::from(ep[0]) - ox;
                    let dy = f64::from(ep[1]) - oy;
                    if !dx.is_finite() || !dy.is_finite() || dx.hypot(dy) <= 1e-4 {
                        continue;
                    }
                    let base = dy.atan2(dx);
                    angles.push(wrap_angle_pi(base - 1.5e-4));
                    angles.push(wrap_angle_pi(base));
                    angles.push(wrap_angle_pi(base + 1.5e-4));
                }
            }
            angles.sort_by(f64::total_cmp);
            true
        }
        Some((dir_rad, half_rad)) => {
            let half = f64::from(half_rad);
            let center = f64::from(dir_rad);
            const CONE_RAYS: u32 = 24;
            // Store relative offsets in `[-half, +half]` so sorting never wraps across ±PI!
            for i in 0..=CONE_RAYS {
                let t = f64::from(i) / f64::from(CONE_RAYS);
                angles.push(-half + t * (2.0 * half));
            }
            for seg in occluders {
                if !seg.a_px[0].is_finite()
                    || !seg.a_px[1].is_finite()
                    || !seg.b_px[0].is_finite()
                    || !seg.b_px[1].is_finite()
                {
                    continue;
                }
                for ep in [seg.a_px, seg.b_px] {
                    let dx = f64::from(ep[0]) - ox;
                    let dy = f64::from(ep[1]) - oy;
                    if !dx.is_finite() || !dy.is_finite() || dx.hypot(dy) <= 1e-4 {
                        continue;
                    }
                    let rel = wrap_angle_pi(dy.atan2(dx) - center);
                    for delta in [-1.5e-4, 0.0, 1.5e-4] {
                        let a_rel = rel + delta;
                        if a_rel >= -half && a_rel <= half {
                            angles.push(a_rel);
                        }
                    }
                }
            }
            angles.sort_by(f64::total_cmp);
            for a in &mut angles {
                *a += center;
            }
            false
        }
    };

    // Deduplicate near-identical ray angles to keep triangle fan compact and deterministic.
    let mut dedup: Vec<f64> = Vec::with_capacity(angles.len());
    for a in angles {
        if a.is_finite() && dedup.last().is_none_or(|prev| (a - *prev).abs() > 1e-5) {
            dedup.push(a);
        }
    }
    if closed_ring {
        while dedup.len() >= 2
            && ((dedup[dedup.len() - 1] - dedup[0]) - std::f64::consts::TAU).abs() <= 1e-5
        {
            dedup.pop();
        }
    }

    let mut perimeter_world = Vec::with_capacity(dedup.len());
    for a in dedup {
        let dir_x = a.cos();
        let dir_y = a.sin();
        let mut best_t = r64;
        for seg in occluders {
            if !seg.a_px[0].is_finite()
                || !seg.a_px[1].is_finite()
                || !seg.b_px[0].is_finite()
                || !seg.b_px[1].is_finite()
            {
                continue;
            }
            if let Some(t) = ray_segment_hit_distance_f64(
                ox,
                oy,
                dir_x,
                dir_y,
                f64::from(seg.a_px[0]),
                f64::from(seg.a_px[1]),
                f64::from(seg.b_px[0]),
                f64::from(seg.b_px[1]),
            ) && t < best_t
            {
                best_t = t;
            }
        }
        #[allow(clippy::cast_possible_truncation)]
        let hx = (ox + dir_x * best_t) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let hy = (oy + dir_y * best_t) as f32;
        if hx.is_finite() && hy.is_finite() {
            perimeter_world.push([hx, hy]);
        }
    }

    VisibilityPolygon2d {
        origin_world: clean_orig,
        radius_px: r,
        feather: clean_feather,
        perimeter_world,
        closed_ring,
    }
}

#[derive(Deserialize)]
struct FogOfWarGrid2dRaw {
    width: u32,
    height: u32,
    origin_world: [f32; 2],
    cell_size_px: f32,
    cells: Vec<u8>,
}

impl TryFrom<FogOfWarGrid2dRaw> for FogOfWarGrid2d {
    type Error = &'static str;

    fn try_from(raw: FogOfWarGrid2dRaw) -> Result<Self, Self::Error> {
        if raw.width == 0
            || raw.height == 0
            || raw.width > MAX_FOW_GRID_DIM
            || raw.height > MAX_FOW_GRID_DIM
        {
            return Err("FogOfWarGrid2d width/height must be within 1..=MAX_FOW_GRID_DIM");
        }
        if !raw.origin_world[0].is_finite()
            || !raw.origin_world[1].is_finite()
            || !raw.cell_size_px.is_finite()
            || raw.cell_size_px <= 0.0
        {
            return Err("FogOfWarGrid2d origin_world must be finite and cell_size_px > 0");
        }
        let expected = u64::from(raw.width) * u64::from(raw.height);
        if u64::try_from(raw.cells.len()).ok() != Some(expected) {
            return Err("FogOfWarGrid2d cells length must equal width * height");
        }
        Ok(Self {
            width: raw.width,
            height: raw.height,
            origin_world: raw.origin_world,
            cell_size_px: raw.cell_size_px,
            cells: raw.cells,
        })
    }
}

/// Persistent 2D Fog-of-War exploration memory grid (`0` = unexplored, `255` = explored).
///
/// Bounded by [`MAX_FOW_GRID_DIM`] (`256×256`) and uploaded as a bilinearly filtered `Rgba8Unorm`
/// mask texture so explored frontiers render smoothly without blocky grid stairs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "FogOfWarGrid2dRaw")]
pub struct FogOfWarGrid2d {
    /// Grid width in cells (`1..=MAX_FOW_GRID_DIM`).
    width: u32,
    /// Grid height in cells (`1..=MAX_FOW_GRID_DIM`).
    height: u32,
    /// World-space top-left origin `(x, y)` of cell `(0, 0)`.
    origin_world: [f32; 2],
    /// Size of one exploration cell in world pixels (`> 0.0`).
    cell_size_px: f32,
    /// Exploration values (`0` = unexplored, `255` = explored), length `width * height`.
    cells: Vec<u8>,
}

impl FogOfWarGrid2d {
    /// Creates an empty (fully unexplored) exploration grid covering `[origin_world .. origin + dim * cell_size]`.
    #[must_use]
    pub fn new(width: u32, height: u32, origin_world: [f32; 2], cell_size_px: f32) -> Self {
        let w = width.clamp(1, MAX_FOW_GRID_DIM);
        let h = height.clamp(1, MAX_FOW_GRID_DIM);
        let len = usize::try_from(w)
            .unwrap_or(1)
            .saturating_mul(usize::try_from(h).unwrap_or(1));
        let clean_origin = [
            if origin_world[0].is_finite() {
                origin_world[0]
            } else {
                0.0
            },
            if origin_world[1].is_finite() {
                origin_world[1]
            } else {
                0.0
            },
        ];
        let clean_cs = if cell_size_px.is_finite() && cell_size_px > 0.0 {
            cell_size_px.max(1.0e-4)
        } else {
            1.0
        };
        Self {
            width: w,
            height: h,
            origin_world: clean_origin,
            cell_size_px: clean_cs,
            cells: vec![0u8; len],
        }
    }

    /// Grid dimensions `[width, height]` in cells.
    #[must_use]
    pub const fn dimensions(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Top-left world origin of cell `(0, 0)`.
    #[must_use]
    pub const fn origin_world(&self) -> [f32; 2] {
        self.origin_world
    }

    /// World size `[width_px, height_px]` covered by this grid.
    #[must_use]
    pub fn world_size_px(&self) -> [f32; 2] {
        let cs = if self.cell_size_px.is_finite() && self.cell_size_px > 0.0 {
            f64::from(self.cell_size_px)
        } else {
            0.0
        };
        #[allow(clippy::cast_possible_truncation)]
        [
            (f64::from(self.width) * cs).clamp(0.0, f64::from(f32::MAX)) as f32,
            (f64::from(self.height) * cs).clamp(0.0, f64::from(f32::MAX)) as f32,
        ]
    }

    /// Resets every cell back to `0` (unexplored).
    pub fn clear(&mut self) {
        self.cells.fill(0);
    }

    /// Marks every cell whose center lies inside `polygon` as persistently explored (`255`).
    pub fn reveal_polygon(&mut self, polygon: &VisibilityPolygon2d) {
        if !polygon.radius_px.is_finite()
            || polygon.radius_px <= 0.0
            || !polygon.origin_world[0].is_finite()
            || !polygon.origin_world[1].is_finite()
            || polygon.perimeter_world.len() < 2
            || !self.cell_size_px.is_finite()
            || self.cell_size_px <= 0.0
            || !self.origin_world[0].is_finite()
            || !self.origin_world[1].is_finite()
        {
            return;
        }
        let rad = f64::from(polygon.radius_px);
        let ox_poly = f64::from(polygon.origin_world[0]);
        let oy_poly = f64::from(polygon.origin_world[1]);
        let gx0 = self.world_x_to_cell_clamped_f64(ox_poly - rad);
        let gx1 = self.world_x_to_cell_clamped_f64(ox_poly + rad);
        let gy0 = self.world_y_to_cell_clamped_f64(oy_poly - rad);
        let gy1 = self.world_y_to_cell_clamped_f64(oy_poly + rad);

        let cs = f64::from(self.cell_size_px);
        let ox = f64::from(self.origin_world[0]);
        let oy = f64::from(self.origin_world[1]);
        let w_usize = usize::try_from(self.width).unwrap_or(1);
        for cy in gy0..=gy1 {
            let wy_f64 = oy + (f64::from(cy) + 0.5) * cs;
            #[allow(clippy::cast_possible_truncation)]
            let wy = wy_f64.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
            let row_off = usize::try_from(cy).unwrap_or(0).saturating_mul(w_usize);
            for cx in gx0..=gx1 {
                let idx = row_off.saturating_add(usize::try_from(cx).unwrap_or(0));
                if self.cells.get(idx).copied().unwrap_or(255) == 255 {
                    continue;
                }
                let wx_f64 = ox + (f64::from(cx) + 0.5) * cs;
                #[allow(clippy::cast_possible_truncation)]
                let wx = wx_f64.clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
                if polygon.contains_point_world([wx, wy])
                    && let Some(cell) = self.cells.get_mut(idx)
                {
                    *cell = 255;
                }
            }
        }
    }

    /// Marks every cell within `radius_px` of `center_world` as explored (`255`).
    pub fn reveal_circle(&mut self, center_world: [f32; 2], radius_px: f32) {
        if !radius_px.is_finite()
            || !center_world[0].is_finite()
            || !center_world[1].is_finite()
            || !self.cell_size_px.is_finite()
            || self.cell_size_px <= 0.0
            || !self.origin_world[0].is_finite()
            || !self.origin_world[1].is_finite()
        {
            return;
        }
        let r = f64::from(radius_px.max(0.0));
        if r <= 0.0 {
            return;
        }
        let cwx = f64::from(center_world[0]);
        let cwy = f64::from(center_world[1]);
        let gx0 = self.world_x_to_cell_clamped_f64(cwx - r);
        let gx1 = self.world_x_to_cell_clamped_f64(cwx + r);
        let gy0 = self.world_y_to_cell_clamped_f64(cwy - r);
        let gy1 = self.world_y_to_cell_clamped_f64(cwy + r);
        let cs = f64::from(self.cell_size_px);
        let ox = f64::from(self.origin_world[0]);
        let oy = f64::from(self.origin_world[1]);
        let w_usize = usize::try_from(self.width).unwrap_or(1);
        for cy in gy0..=gy1 {
            let wy = oy + (f64::from(cy) + 0.5) * cs;
            let dy = wy - cwy;
            let row_off = usize::try_from(cy).unwrap_or(0).saturating_mul(w_usize);
            for cx in gx0..=gx1 {
                let wx = ox + (f64::from(cx) + 0.5) * cs;
                let dx = wx - cwx;
                let dist = dx.hypot(dy);
                if dist.is_finite()
                    && dist <= r
                    && let Some(cell) = self
                        .cells
                        .get_mut(row_off.saturating_add(usize::try_from(cx).unwrap_or(0)))
                {
                    *cell = 255;
                }
            }
        }
    }

    /// Queries whether `world_pt` falls inside an explored cell (`true` when value >= 128).
    #[must_use]
    pub fn is_explored_world(&self, world_pt: [f32; 2]) -> bool {
        if !world_pt[0].is_finite()
            || !world_pt[1].is_finite()
            || !self.cell_size_px.is_finite()
            || self.cell_size_px <= 0.0
            || !self.origin_world[0].is_finite()
            || !self.origin_world[1].is_finite()
        {
            return false;
        }
        let cs = f64::from(self.cell_size_px);
        let fx = (f64::from(world_pt[0]) - f64::from(self.origin_world[0])) / cs;
        let fy = (f64::from(world_pt[1]) - f64::from(self.origin_world[1])) / cs;
        if !fx.is_finite() || !fy.is_finite() || fx < 0.0 || fy < 0.0 {
            return false;
        }
        let fx_floor = fx.floor();
        let fy_floor = fy.floor();
        if fx_floor >= f64::from(self.width) || fy_floor >= f64::from(self.height) {
            return false;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let cx = fx_floor as u32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let cy = fy_floor as u32;
        let idx = usize::try_from(cy)
            .unwrap_or(0)
            .saturating_mul(usize::try_from(self.width).unwrap_or(1))
            .saturating_add(usize::try_from(cx).unwrap_or(0));
        self.cells.get(idx).copied().unwrap_or(0) >= 128
    }

    /// Packs the exploration grid into an `Rgba8Unorm` byte buffer (`width * height * 4`).
    #[must_use]
    pub fn to_rgba8(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.cells.len().saturating_mul(4));
        for &v in &self.cells {
            out.extend_from_slice(&[v, v, v, 255]);
        }
        out
    }

    /// Deterministic cross-width `u64` FNV-1a digest of the grid state.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |state: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *state ^= u64::from(b);
                *state = state.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &self.width.to_le_bytes());
        mix(&mut h, &self.height.to_le_bytes());
        mix(
            &mut h,
            &canon_f32_bits_vis(self.origin_world[0]).to_le_bytes(),
        );
        mix(
            &mut h,
            &canon_f32_bits_vis(self.origin_world[1]).to_le_bytes(),
        );
        mix(&mut h, &canon_f32_bits_vis(self.cell_size_px).to_le_bytes());
        mix(&mut h, &self.cells);
        h
    }

    fn world_x_to_cell_clamped_f64(&self, wx: f64) -> u32 {
        let cs = f64::from(self.cell_size_px);
        let fx = ((wx - f64::from(self.origin_world[0])) / cs).floor();
        let max_c = f64::from(self.width.saturating_sub(1));
        if !fx.is_finite() {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let clamped = fx.clamp(0.0, max_c) as u32;
        clamped
    }

    fn world_y_to_cell_clamped_f64(&self, wy: f64) -> u32 {
        let cs = f64::from(self.cell_size_px);
        let fy = ((wy - f64::from(self.origin_world[1])) / cs).floor();
        let max_c = f64::from(self.height.saturating_sub(1));
        if !fy.is_finite() {
            return 0;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let clamped = fy.clamp(0.0, max_c) as u32;
        clamped
    }
}

/// Authoring parameters for the lazy 2D Fog-of-War & Visibility Mask pass.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FogOfWar2dSettings {
    /// Master enable switch (`false` by default -> zero GPU allocations or passes).
    pub enabled: bool,
    /// Shroud color for unexplored regions (default deep midnight `[0.03, 0.04, 0.08]`).
    pub unexplored_color: [f32; 3],
    /// Opacity of the unexplored shroud (`1.0` = opaque darkness, `0.85` = translucent veil).
    pub unexplored_opacity: f32,
    /// Cool tint applied to explored-but-currently-unseen regions (default `[0.55, 0.65, 0.85]`).
    pub explored_tint: [f32; 3],
    /// Brightness multiplier for explored memory (`0.0..=1.0`, default `0.34`).
    pub explored_brightness: f32,
    /// Desaturation applied to explored memory (`0.0` = full color, `1.0` = monochrome, default `0.60`).
    pub explored_desaturation: f32,
}

impl Default for FogOfWar2dSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            unexplored_color: [0.03, 0.04, 0.08],
            unexplored_opacity: 1.0,
            explored_tint: [0.55, 0.65, 0.85],
            explored_brightness: 0.34,
            explored_desaturation: 0.60,
        }
    }
}

impl FogOfWar2dSettings {
    /// Preset for classic tactical RPG / RTS fog-of-war (dark unexplored shroud, cool dimmed memory).
    #[must_use]
    pub fn tactical_rpg() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    /// Preset for crisp cinematic iris-wipe / spotlight reveal transitions to pure black.
    #[must_use]
    pub fn iris_wipe() -> Self {
        Self {
            enabled: true,
            unexplored_color: [0.0, 0.0, 0.0],
            unexplored_opacity: 1.0,
            explored_tint: [0.0, 0.0, 0.0],
            explored_brightness: 0.0,
            explored_desaturation: 1.0,
        }
    }

    /// Packs uniform parameters for [`FOG_OF_WAR_2D_WGSL`] for a camera whose origin is the world
    /// origin. The renderer uses [`Self::to_uniform_at_camera`].
    #[must_use]
    pub fn to_uniform(&self, grid: Option<&FogOfWarGrid2d>) -> GpuFogOfWar2dUniform {
        self.to_uniform_at_camera(grid, [0.0, 0.0])
    }

    /// Packs uniform parameters for [`FOG_OF_WAR_2D_WGSL`] with the camera's top-left world origin.
    /// The camera-to-grid offset is subtracted in `f64`, so the shader never cancels two large
    /// world coordinates.
    #[must_use]
    pub fn to_uniform_at_camera(
        &self,
        grid: Option<&FogOfWarGrid2d>,
        camera_origin_world: [f64; 2],
    ) -> GpuFogOfWar2dUniform {
        let unit = |v: f32, default: f32| {
            let c = if v.is_finite() {
                v.clamp(0.0, 1.0)
            } else {
                default
            };
            if c == 0.0 { 0.0 } else { c }
        };
        let (grid_offset_inv_size, has_grid) = if let Some(g) = grid {
            let ws = g.world_size_px();
            let offset = |camera: f64, grid_origin: f32| {
                let camera = if camera.is_finite() { camera } else { 0.0 };
                let grid_origin = if grid_origin.is_finite() {
                    f64::from(grid_origin)
                } else {
                    0.0
                };
                // A camera-to-grid distance in world pixels, rounded to the f32 the shader reads.
                #[allow(clippy::cast_possible_truncation)]
                let d = (camera - grid_origin) as f32;
                if d == 0.0 || !d.is_finite() { 0.0 } else { d }
            };
            let ox = offset(camera_origin_world[0], g.origin_world[0]);
            let oy = offset(camera_origin_world[1], g.origin_world[1]);
            let inv_w = if ws[0].is_finite() && ws[0] > 1e-4 {
                1.0 / ws[0]
            } else {
                1.0
            };
            let inv_h = if ws[1].is_finite() && ws[1] > 1e-4 {
                1.0 / ws[1]
            } else {
                1.0
            };
            ([ox, oy, inv_w, inv_h], 1.0)
        } else {
            ([0.0, 0.0, 1.0, 1.0], 0.0)
        };
        GpuFogOfWar2dUniform {
            unexplored_rgba: [
                unit(self.unexplored_color[0], 0.03),
                unit(self.unexplored_color[1], 0.04),
                unit(self.unexplored_color[2], 0.08),
                unit(self.unexplored_opacity, 1.0),
            ],
            explored_tint_strength: [
                unit(self.explored_tint[0], 0.55),
                unit(self.explored_tint[1], 0.65),
                unit(self.explored_tint[2], 0.85),
                unit(self.explored_brightness, 0.34),
            ],
            grid_offset_inv_size,
            flags_pad: [has_grid, unit(self.explored_desaturation, 0.60), 0.0, 0.0],
        }
    }
}

/// Borrowed inputs for one frame's 2D Fog-of-War & Visibility Mask pass passed to
/// [`crate::Renderer2d::render_scene_2d_with_fog_of_war`].
#[derive(Debug, Clone, Copy)]
pub struct FogOfWar2dPass<'a> {
    /// Visual shroud & explored-memory settings (`enabled: false` skips the pass cleanly).
    pub settings: FogOfWar2dSettings,
    /// Zero or more active real-time visibility polygons (wall-occluded observers, cones, or iris circles).
    pub polygons: &'a [VisibilityPolygon2d],
    /// Optional persistent exploration memory grid (`None` = pure real-time visibility / iris wipe).
    pub explored_grid: Option<&'a FogOfWarGrid2d>,
}

/// Triangle-fan visibility polygon rasterizer shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const VISIBILITY_MASK_2D_WGSL: &str = r#"
struct Camera2d {
    origin_inv_size: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera2d;

struct VisVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) radial_feather: vec2<f32>,
};

@vertex
fn vs_visibility_mask(
    @location(0) pos_radial_feather: vec4<f32>,
) -> VisVsOut {
    // Positions arrive camera-relative (subtracted in f64 on the CPU), so no large world
    // coordinates cancel here under Metal's fast math.
    let nx = pos_radial_feather.x * cam.origin_inv_size.z * 2.0 - 1.0;
    let ny = 1.0 - pos_radial_feather.y * cam.origin_inv_size.w * 2.0;
    var out: VisVsOut;
    out.pos = vec4<f32>(nx, ny, 0.0, 1.0);
    out.radial_feather = pos_radial_feather.zw;
    return out;
}

@fragment
fn fs_visibility_mask(in: VisVsOut) -> @location(0) vec4<f32> {
    let edge = clamp(in.radial_feather.y, 0.01, 1.0);
    let r = clamp(in.radial_feather.x, 0.0, 1.0);
    let vis = 1.0 - smoothstep(max(1.0 - edge, 0.0), 1.0, r);
    return vec4<f32>(vis, vis, vis, vis);
}
"#;

/// Fullscreen 2D Fog-of-War & Iris-Wipe composite shader (`ShaderTier::WebGl2Compat`, GLSL ES 3.00 clean).
pub const FOG_OF_WAR_2D_WGSL: &str = r#"
struct Camera2d {
    origin_inv_size: vec4<f32>,
};

struct GpuFogOfWar2dUniform {
    unexplored_rgba: vec4<f32>,
    explored_tint_strength: vec4<f32>,
    grid_offset_inv_size: vec4<f32>,
    flags_pad: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Camera2d;
@group(1) @binding(0) var scene_tex: texture_2d<f32>;
@group(1) @binding(1) var vis_mask_tex: texture_2d<f32>;
@group(1) @binding(2) var explored_tex: texture_2d<f32>;
@group(1) @binding(3) var linear_samp: sampler;
@group(1) @binding(4) var<uniform> fog_u: GpuFogOfWar2dUniform;

struct FogVsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) rel_px: vec2<f32>,
};

@vertex
fn vs_fog_of_war(@builtin(vertex_index) vid: u32) -> FogVsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    let uv = uvs[vid];
    var out: FogVsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uv;
    out.rel_px = vec2<f32>(
        uv.x / max(cam.origin_inv_size.z, 1e-6),
        uv.y / max(cam.origin_inv_size.w, 1e-6),
    );
    return out;
}

@fragment
fn fs_fog_of_war(in: FogVsOut) -> @location(0) vec4<f32> {
    let scene_px = textureSampleLevel(scene_tex, linear_samp, in.uv, 0.0);
    let vis = clamp(textureSampleLevel(vis_mask_tex, linear_samp, in.uv, 0.0).r, 0.0, 1.0);

    var explored: f32 = 0.0;
    if (fog_u.flags_pad.x > 0.5) {
        // The camera-to-grid offset is subtracted in f64 on the CPU; Metal's fast math could
        // reassociate `(camera - grid) + rel` and lose everything below the f32 spacing.
        let grid_uv = (fog_u.grid_offset_inv_size.xy + in.rel_px) * fog_u.grid_offset_inv_size.zw;
        let in_bounds = grid_uv.x >= 0.0 && grid_uv.x <= 1.0 && grid_uv.y >= 0.0 && grid_uv.y <= 1.0;
        let sampled = textureSampleLevel(
            explored_tex,
            linear_samp,
            clamp(grid_uv, vec2<f32>(0.0), vec2<f32>(1.0)),
            0.0,
        ).r;
        explored = select(0.0, sampled, in_bounds);
    }

    // Unexplored shroud base
    let shroud_rgb = mix(scene_px.rgb, fog_u.unexplored_rgba.rgb, fog_u.unexplored_rgba.a);

    // Explored-but-unseen cool desaturated memory color
    let luma = dot(scene_px.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let desat_rgb = mix(scene_px.rgb, vec3<f32>(luma, luma, luma), fog_u.flags_pad.y);
    let explored_rgb = desat_rgb * fog_u.explored_tint_strength.rgb * fog_u.explored_tint_strength.w;

    // Layer order: unexplored shroud -> explored memory -> full-color real-time visibility!
    let base_fog = mix(shroud_rgb, explored_rgb, explored);
    let final_rgb = mix(base_fog, scene_px.rgb, vis);
    return vec4<f32>(final_rgb, scene_px.a);
}
"#;

fn wrap_angle_pi(a: f64) -> f64 {
    let mut x = (a + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU) - std::f64::consts::PI;
    if x < -std::f64::consts::PI {
        x += std::f64::consts::TAU;
    }
    x
}

#[allow(clippy::too_many_arguments)]
fn ray_segment_hit_distance_f64(
    ox: f64,
    oy: f64,
    dx: f64,
    dy: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
) -> Option<f64> {
    let sx = bx - ax;
    let sy = by - ay;
    let denom = dx * sy - dy * sx;
    if denom.abs() < 1e-12 {
        return None;
    }
    let qx = ax - ox;
    let qy = ay - oy;
    let t = (qx * sy - qy * sx) / denom;
    let u = (qx * dy - qy * dx) / denom;
    if t >= 0.0 && (-1e-7..=1.0 + 1e-7).contains(&u) {
        Some(t)
    } else {
        None
    }
}

fn point_in_triangle_f64(p: [f64; 2], a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> bool {
    if !p[0].is_finite()
        || !p[1].is_finite()
        || !a[0].is_finite()
        || !a[1].is_finite()
        || !b[0].is_finite()
        || !b[1].is_finite()
        || !c[0].is_finite()
        || !c[1].is_finite()
    {
        return false;
    }
    let cross = |u: [f64; 2], v: [f64; 2], w: [f64; 2]| -> f64 {
        (v[0] - u[0]) * (w[1] - u[1]) - (v[1] - u[1]) * (w[0] - u[0])
    };
    let area2 = cross(a, b, c);
    if !area2.is_finite() || area2.abs() <= 1e-12 {
        return false;
    }
    let inv_area2 = 1.0 / area2;
    let w0 = cross(p, b, c) * inv_area2;
    let w1 = cross(p, c, a) * inv_area2;
    let w2 = cross(p, a, b) * inv_area2;
    w0.is_finite() && w1.is_finite() && w2.is_finite() && w0 >= -1e-6 && w1 >= -1e-6 && w2 >= -1e-6
}

#[inline]
fn canon_f32_bits_vis(v: f32) -> u32 {
    if v.is_nan() {
        0x7fc0_0000
    } else if v == 0.0 {
        0
    } else {
        v.to_bits()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn visibility_polygon_blocks_behind_wall_and_updates_fog_grid_deterministically() {
        // Vertical wall at x = 60 spanning y in [10, 90]
        let wall = ShadowSegment2d::new([60.0, 10.0], [60.0, 90.0]);
        let poly = compute_visibility_polygon_2d([30.0, 50.0], 80.0, &[wall], None, 0.15);

        assert!(
            poly.contains_point_world([45.0, 50.0]),
            "in front of wall must be visible"
        );
        assert!(
            !poly.contains_point_world([80.0, 50.0]),
            "directly behind wall must be occluded"
        );
        assert!(
            poly.contains_point_world([30.0, 10.0]),
            "unobstructed upward path within radius must be visible"
        );
        assert!(
            !poly.contains_point_world([30.0, 145.0]),
            "beyond sight radius must be outside polygon"
        );

        let mut grid = FogOfWarGrid2d::new(32, 32, [0.0, 0.0], 4.0);
        assert!(!grid.is_explored_world([45.0, 50.0]));
        grid.reveal_polygon(&poly);
        assert!(grid.is_explored_world([45.0, 50.0]));
        assert!(
            !grid.is_explored_world([80.0, 50.0]),
            "occluded area behind wall must remain unexplored"
        );
        assert_eq!(grid.to_rgba8().len(), 32 * 32 * 4);
        assert_ne!(grid.state_digest_u64(), 0);
        assert_ne!(poly.state_digest_u64(), 0);

        // Directional sight cone facing +X (angle 0, half-angle 30 deg)
        let cone = compute_visibility_polygon_2d(
            [30.0, 50.0],
            80.0,
            &[],
            Some((0.0, 30.0_f32.to_radians())),
            0.1,
        );
        assert!(!cone.closed_ring);
        assert!(
            cone.contains_point_world([70.0, 50.0]),
            "ahead inside cone must be visible"
        );
        assert!(
            !cone.contains_point_world([10.0, 50.0]),
            "behind observer must be outside directional cone"
        );
    }

    /// Metal compiles with fast math, which may reassociate `(camera - grid) + rel` into
    /// `(camera + rel) - grid`. At 100 km that loses everything below the 8 px f32 spacing, so the
    /// uniform must carry the small camera-to-grid offset, not either world origin.
    #[test]
    fn the_fog_uniform_carries_a_small_camera_to_grid_offset_at_100_km() {
        let settings = FogOfWar2dSettings::default();
        let grid = FogOfWarGrid2d::new(16, 16, [100_000_000.0, 100_000_000.0], 4.0);
        let u = settings.to_uniform_at_camera(Some(&grid), [100_000_000.0, 100_000_000.0]);
        assert_eq!(&u.grid_offset_inv_size[..2], &[0.0, 0.0]);
        let u = settings.to_uniform_at_camera(Some(&grid), [100_000_024.0, 99_999_992.0]);
        assert_eq!(&u.grid_offset_inv_size[..2], &[24.0, -8.0]);
        assert_eq!(&u.grid_offset_inv_size[2..], &[1.0 / 64.0, 1.0 / 64.0]);
        // The camera-less form is the camera at the world origin.
        assert_eq!(
            settings.to_uniform(Some(&grid)),
            settings.to_uniform_at_camera(Some(&grid), [0.0, 0.0])
        );
        assert_eq!(
            settings.to_uniform(Some(&grid)).grid_offset_inv_size[0],
            -100_000_000.0
        );
    }

    /// The fog, visibility-mask, water and distortion shaders read camera-relative positions and
    /// must not subtract the camera origin again (see the test above for why).
    #[test]
    fn camera_relative_shaders_never_subtract_the_camera_origin() {
        for (name, src) in [
            ("fog of war", FOG_OF_WAR_2D_WGSL),
            ("visibility mask", VISIBILITY_MASK_2D_WGSL),
            ("water", crate::water::WATER_2D_WGSL),
            ("distortion", crate::distortion::DISTORTION_2D_WGSL),
        ] {
            let code: String = src
                .lines()
                .filter(|l| !l.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n");
            for pattern in [
                "- camera.origin_inv_size.x",
                "- cam.origin_inv_size.x",
                "- camera.origin_inv_size.y",
                "- cam.origin_inv_size.y",
                "cam_origin",
            ] {
                assert!(
                    !code.contains(pattern),
                    "{name} shader contains `{pattern}`"
                );
            }
        }
    }
}
