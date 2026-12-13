//! Procedural & authored heightfield 3D terrain with LOD skirts, exact `f64` height/normal
//! queries, and multi-biome height/slope PBR texture synthesis.
//!
//! - **Triangle-consistent `f64` queries:** [`Heightfield3d::sample_height_world`] evaluates the
//!   exact same diagonal triangle split emitted by [`Heightfield3d::build_mesh`], so raycast
//!   picking ([`crate::pick_scene_3d`]) and character grounding agree to sub-millimeter precision
//!   even at `+100_000.0` m world coordinates.
//! - **Crack-free LOD skirts:** [`TerrainChunkConfig3d::stride`] downsamples grid resolution by
//!   integer powers (`1`, `2`, `4`, ...) while [`TerrainChunkConfig3d::skirt_depth`] extrudes
//!   downward perimeter skirts hiding T-junction seams between neighboring LOD chunks.
//! - **Multi-biome PBR textures:** [`Heightfield3d::generate_biome_pbr_textures`] synthesizes
//!   matched Albedo, Sobel Tangent-Space Normal, and ORM maps (valley sand -> meadow grass ->
//!   steep cliff rock -> alpine snow) ready for [`crate::Renderer3d::upload_pbr_texture_set`].

use std::fmt;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::geometry::{MeshData3d, Vertex3d};
use crate::textures::{PbrTextureSet, heightfield_to_normal_rgba8};

/// Hardened policy cap on heightfield grid width or depth (`513` samples -> `512×512` cells).
pub const MAX_TERRAIN_DIM: u32 = 513;

/// Structured error returned by [`Heightfield3d::new`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerrainError {
    /// Grid dimensions were `< 2` or exceeded [`MAX_TERRAIN_DIM`].
    InvalidDimensions {
        /// Requested width.
        width: u32,
        /// Requested depth.
        depth: u32,
    },
    /// Height sample count did not match `width * depth`.
    SampleCountMismatch {
        /// Expected sample count (`width * depth`).
        expected: u64,
        /// Actual provided length.
        actual: u64,
    },
    /// Cell spacing was non-finite or `<= 0.0`.
    InvalidCellSize,
}

impl fmt::Display for TerrainError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, depth } => write!(
                f,
                "terrain dimensions {width}x{depth} must be within 2..={MAX_TERRAIN_DIM}"
            ),
            Self::SampleCountMismatch { expected, actual } => {
                write!(
                    f,
                    "terrain height sample count {actual} != expected {expected}"
                )
            }
            Self::InvalidCellSize => write!(f, "terrain cell_size must be finite and > 0"),
        }
    }
}

impl std::error::Error for TerrainError {}

/// Mesh generation & LOD configuration for [`Heightfield3d::build_mesh`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TerrainChunkConfig3d {
    /// Grid sampling stride (`1` = full detail, `2` = half LOD1, `4` = quarter LOD2).
    pub stride: u32,
    /// Downward perimeter skirt drop in world meters (`0.0` disables skirts).
    pub skirt_depth: f32,
    /// Texture UV tiling repeat across the chunk footprint (`1.0` = full-chunk biome map).
    pub uv_repeat: f32,
}

impl Default for TerrainChunkConfig3d {
    fn default() -> Self {
        Self {
            stride: 1,
            skirt_depth: 0.5,
            uv_repeat: 1.0,
        }
    }
}

#[derive(Deserialize)]
struct Heightfield3dRaw {
    width: u32,
    depth: u32,
    cell_size: f32,
    origin_world: [f64; 3],
    heights: Vec<f32>,
}

impl TryFrom<Heightfield3dRaw> for Heightfield3d {
    type Error = TerrainError;

    fn try_from(raw: Heightfield3dRaw) -> Result<Self, Self::Error> {
        Self::new(
            raw.width,
            raw.depth,
            raw.cell_size,
            raw.origin_world,
            raw.heights,
        )
    }
}

/// Authored or procedural heightfield terrain anchored at an `f64` world-space minimum corner.
///
/// Sample `(ix, iz)` sits at local offset `(ix * cell_size, heights[iz * width + ix], iz * cell_size)`
/// relative to `origin_world`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "Heightfield3dRaw")]
pub struct Heightfield3d {
    width: u32,
    depth: u32,
    cell_size: f32,
    origin_world: [f64; 3],
    heights: Vec<f32>,
}

fn hash_grid_u64(ix: i64, iz: i64, seed: u64) -> f32 {
    let mut x = ix.cast_unsigned().wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ iz.cast_unsigned().wrapping_mul(0xbf58_476d_1ce4_e5b9)
        ^ seed;
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    let top24 = u32::try_from(x >> 40).unwrap_or(0);
    #[allow(clippy::cast_precision_loss)]
    let val = (top24 as f32) * (1.0 / 16_777_216.0);
    val
}

fn value_noise_2d(x: f32, z: f32, seed: u64) -> f32 {
    #[allow(clippy::cast_possible_truncation)]
    let ix = x.floor() as i64;
    #[allow(clippy::cast_possible_truncation)]
    let iz = z.floor() as i64;
    #[allow(clippy::cast_precision_loss)]
    let fx = x - (ix as f32);
    #[allow(clippy::cast_precision_loss)]
    let fz = z - (iz as f32);
    let sx = fx * fx * (3.0 - 2.0 * fx);
    let sz = fz * fz * (3.0 - 2.0 * fz);

    let v00 = hash_grid_u64(ix, iz, seed);
    let v10 = hash_grid_u64(ix + 1, iz, seed);
    let v01 = hash_grid_u64(ix, iz + 1, seed);
    let v11 = hash_grid_u64(ix + 1, iz + 1, seed);
    let a = v00 + (v10 - v00) * sx;
    let b = v01 + (v11 - v01) * sx;
    a + (b - a) * sz
}

impl Heightfield3d {
    /// Validates and constructs a [`Heightfield3d`] from row-major height samples (`z * width + x`).
    pub fn new(
        width: u32,
        depth: u32,
        cell_size: f32,
        origin_world: [f64; 3],
        heights: Vec<f32>,
    ) -> Result<Self, TerrainError> {
        if width < 2 || depth < 2 || width > MAX_TERRAIN_DIM || depth > MAX_TERRAIN_DIM {
            return Err(TerrainError::InvalidDimensions { width, depth });
        }
        if !cell_size.is_finite()
            || cell_size <= 0.0
            || !origin_world.iter().all(|c| c.is_finite())
            || !heights.iter().all(|h| h.is_finite())
        {
            return Err(TerrainError::InvalidCellSize);
        }
        let expected = u64::from(width) * u64::from(depth);
        let actual = u64::try_from(heights.len()).unwrap_or(u64::MAX);
        if actual != expected {
            return Err(TerrainError::SampleCountMismatch { expected, actual });
        }
        Ok(Self {
            width,
            depth,
            cell_size,
            origin_world,
            heights,
        })
    }

    /// Deterministically generates rolling 4-octave FBM hills and ridges (bit-identical across
    /// 32-bit Wasm and 64-bit native).
    #[must_use]
    pub fn generate_procedural_hills(
        width: u32,
        depth: u32,
        cell_size: f32,
        origin_world: [f64; 3],
        amplitude: f32,
        seed: u64,
    ) -> Self {
        let w = width.clamp(2, MAX_TERRAIN_DIM);
        let d = depth.clamp(2, MAX_TERRAIN_DIM);
        let cs = if cell_size.is_finite() && cell_size > 0.0 {
            cell_size
        } else {
            1.0
        };
        let amp = if amplitude.is_finite() {
            amplitude.max(0.0)
        } else {
            0.0
        };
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
            if origin_world[2].is_finite() {
                origin_world[2]
            } else {
                0.0
            },
        ];
        let total = usize::try_from(w).unwrap_or(2) * usize::try_from(d).unwrap_or(2);
        let mut heights = Vec::with_capacity(total);
        let freq_base = 1.0 / (f32::from(u16::try_from(w.max(d) - 1).unwrap_or(16)) * 0.42);

        for iz in 0..d {
            let fz = f32::from(u16::try_from(iz).unwrap_or(0));
            for ix in 0..w {
                let fx = f32::from(u16::try_from(ix).unwrap_or(0));
                let mut sum = 0.0_f32;
                let mut norm = 0.0_f32;
                let mut freq = freq_base;
                let mut weight = 1.0_f32;
                for oct in 0..4u64 {
                    let n = value_noise_2d(fx * freq, fz * freq, seed.wrapping_add(oct * 7919));
                    // Blend smooth hills + crisp ridge character on higher octaves.
                    let shaped = if oct == 1 {
                        1.0 - (n * 2.0 - 1.0).abs()
                    } else {
                        n
                    };
                    sum += shaped * weight;
                    norm += weight;
                    freq *= 2.05;
                    weight *= 0.48;
                }
                let h_val = (sum / norm.max(1e-5)) * amp;
                heights.push(if h_val.is_finite() { h_val } else { 0.0 });
            }
        }
        Self {
            width: w,
            depth: d,
            cell_size: cs,
            origin_world: clean_origin,
            heights,
        }
    }

    /// Grid width in height samples (`>= 2`).
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Grid depth in height samples (`>= 2`).
    #[must_use]
    pub const fn depth(&self) -> u32 {
        self.depth
    }

    /// World-space cell spacing in meters.
    #[must_use]
    pub const fn cell_size(&self) -> f32 {
        self.cell_size
    }

    /// World-space `f64` minimum `(x, y, z)` corner where sample `(0, 0)` sits.
    #[must_use]
    pub const fn origin_world(&self) -> [f64; 3] {
        self.origin_world
    }

    /// World-space `[extent_x, extent_z]` footprint in meters.
    #[must_use]
    pub fn world_extents(&self) -> [f64; 2] {
        [
            f64::from(self.width - 1) * f64::from(self.cell_size),
            f64::from(self.depth - 1) * f64::from(self.cell_size),
        ]
    }

    /// Returns the height sample at clamped grid coordinates `(ix, iz)`.
    #[must_use]
    pub fn height_at_grid(&self, ix: u32, iz: u32) -> f32 {
        let cx = ix.min(self.width - 1);
        let cz = iz.min(self.depth - 1);
        let idx = usize::try_from(cz)
            .unwrap_or(0)
            .saturating_mul(usize::try_from(self.width).unwrap_or(1))
            .saturating_add(usize::try_from(cx).unwrap_or(0));
        self.heights.get(idx).copied().unwrap_or(0.0)
    }

    fn normal_from_neighbors(
        &self,
        ix: u32,
        iz: u32,
        x0: u32,
        x1: u32,
        z0: u32,
        z1: u32,
    ) -> [f32; 3] {
        let cs = if self.cell_size.is_finite() && self.cell_size > 0.0 {
            f64::from(self.cell_size)
        } else {
            return [0.0, 1.0, 0.0];
        };
        let dx = f64::from(x1.saturating_sub(x0)) * cs;
        let dz = f64::from(z1.saturating_sub(z0)) * cs;
        let dh_dx = if dx > 0.0 {
            (f64::from(self.height_at_grid(x1, iz)) - f64::from(self.height_at_grid(x0, iz))) / dx
        } else {
            0.0
        };
        let dh_dz = if dz > 0.0 {
            (f64::from(self.height_at_grid(ix, z1)) - f64::from(self.height_at_grid(ix, z0))) / dz
        } else {
            0.0
        };
        if !dh_dx.is_finite() || !dh_dz.is_finite() {
            return [0.0, 1.0, 0.0];
        }
        let max_comp = dh_dx.abs().max(1.0).max(dh_dz.abs());
        let (sx, sy, sz) = (-dh_dx / max_comp, 1.0 / max_comp, -dh_dz / max_comp);
        let len = (sx * sx + sy * sy + sz * sz).sqrt();
        if len.is_finite() && len > 0.0 {
            #[allow(clippy::cast_possible_truncation)]
            [(sx / len) as f32, (sy / len) as f32, (sz / len) as f32]
        } else {
            [0.0, 1.0, 0.0]
        }
    }

    /// Computes the smooth central-difference surface normal at grid sample `(ix, iz)`.
    #[must_use]
    pub fn normal_at_grid(&self, ix: u32, iz: u32) -> [f32; 3] {
        let x0 = ix.saturating_sub(1);
        let x1 = (ix + 1).min(self.width - 1);
        let z0 = iz.saturating_sub(1);
        let z1 = (iz + 1).min(self.depth - 1);
        self.normal_from_neighbors(ix, iz, x0, x1, z0, z1)
    }

    fn sample_local_height_at_grid_coords(&self, gx: f64, gz: f64) -> Option<f64> {
        let max_x = f64::from(self.width - 1);
        let max_z = f64::from(self.depth - 1);
        if gx < 0.0 || gz < 0.0 || gx > max_x || gz > max_z || !gx.is_finite() || !gz.is_finite() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ix = (gx.floor() as u32).min(self.width - 2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let iz = (gz.floor() as u32).min(self.depth - 2);
        let fx = (gx - f64::from(ix)).clamp(0.0, 1.0);
        let fz = (gz - f64::from(iz)).clamp(0.0, 1.0);

        let h00 = f64::from(self.height_at_grid(ix, iz));
        let h10 = f64::from(self.height_at_grid(ix + 1, iz));
        let h01 = f64::from(self.height_at_grid(ix, iz + 1));
        let h11 = f64::from(self.height_at_grid(ix + 1, iz + 1));

        // Matches build_mesh triangles: (v00, v01, v11) for fz >= fx, and (v00, v11, v10) for fx > fz.
        Some(if fz >= fx {
            h00 + (h01 - h00) * fz + (h11 - h01) * fx
        } else {
            h00 + (h10 - h00) * fx + (h11 - h10) * fz
        })
    }

    fn sample_normal_at_grid_coords(&self, gx: f64, gz: f64) -> Option<[f32; 3]> {
        let max_x = f64::from(self.width - 1);
        let max_z = f64::from(self.depth - 1);
        if gx < 0.0 || gz < 0.0 || gx > max_x || gz > max_z || !gx.is_finite() || !gz.is_finite() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ix = (gx.floor() as u32).min(self.width - 2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let iz = (gz.floor() as u32).min(self.depth - 2);
        #[allow(clippy::cast_possible_truncation)]
        let fx = (gx - f64::from(ix)).clamp(0.0, 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let fz = (gz - f64::from(iz)).clamp(0.0, 1.0) as f32;

        let n00 = Vec3::from_array(self.normal_at_grid(ix, iz));
        let n10 = Vec3::from_array(self.normal_at_grid(ix + 1, iz));
        let n01 = Vec3::from_array(self.normal_at_grid(ix, iz + 1));
        let n11 = Vec3::from_array(self.normal_at_grid(ix + 1, iz + 1));
        let nx0 = n00.lerp(n10, fx);
        let nx1 = n01.lerp(n11, fx);
        Some(nx0.lerp(nx1, fz).normalize_or(Vec3::Y).to_array())
    }

    /// Exact triangle-consistent world-space `f64` terrain elevation query at `(world_x, world_z)`.
    ///
    /// Returns `None` if `(world_x, world_z)` lies outside the heightfield footprint. Uses the
    /// identical cell diagonal split as [`Self::build_mesh`] (`stride = 1`), matching raycast hits.
    #[must_use]
    pub fn sample_height_world(&self, world_x: f64, world_z: f64) -> Option<f64> {
        let cs = f64::from(self.cell_size);
        let gx = (world_x - self.origin_world[0]) / cs;
        let gz = (world_z - self.origin_world[2]) / cs;
        let max_x = f64::from(self.width - 1);
        let max_z = f64::from(self.depth - 1);
        if gx < 0.0 || gz < 0.0 || gx > max_x || gz > max_z || !gx.is_finite() || !gz.is_finite() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ix = (gx.floor() as u32).min(self.width - 2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let iz = (gz.floor() as u32).min(self.depth - 2);
        let fx = (gx - f64::from(ix)).clamp(0.0, 1.0);
        let fz = (gz - f64::from(iz)).clamp(0.0, 1.0);

        let h00 = f64::from(self.height_at_grid(ix, iz));
        let h10 = f64::from(self.height_at_grid(ix + 1, iz));
        let h01 = f64::from(self.height_at_grid(ix, iz + 1));
        let h11 = f64::from(self.height_at_grid(ix + 1, iz + 1));

        // Matches build_mesh triangles: (v00, v01, v11) for fz >= fx, and (v00, v11, v10) for fx > fz.
        let h_local = if fz >= fx {
            h00 + (h01 - h00) * fz + (h11 - h01) * fx
        } else {
            h00 + (h10 - h00) * fx + (h11 - h10) * fz
        };
        Some(self.origin_world[1] + h_local)
    }

    /// Interpolated world-space unit surface normal at `(world_x, world_z)`, or `None` outside bounds.
    #[must_use]
    pub fn sample_normal_world(&self, world_x: f64, world_z: f64) -> Option<[f32; 3]> {
        let cs = f64::from(self.cell_size);
        let gx = (world_x - self.origin_world[0]) / cs;
        let gz = (world_z - self.origin_world[2]) / cs;
        let max_x = f64::from(self.width - 1);
        let max_z = f64::from(self.depth - 1);
        if gx < 0.0 || gz < 0.0 || gx > max_x || gz > max_z || !gx.is_finite() || !gz.is_finite() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let ix = (gx.floor() as u32).min(self.width - 2);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let iz = (gz.floor() as u32).min(self.depth - 2);
        #[allow(clippy::cast_possible_truncation)]
        let fx = (gx - f64::from(ix)).clamp(0.0, 1.0) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let fz = (gz - f64::from(iz)).clamp(0.0, 1.0) as f32;

        let n00 = Vec3::from_array(self.normal_at_grid(ix, iz));
        let n10 = Vec3::from_array(self.normal_at_grid(ix + 1, iz));
        let n01 = Vec3::from_array(self.normal_at_grid(ix, iz + 1));
        let n11 = Vec3::from_array(self.normal_at_grid(ix + 1, iz + 1));
        let nx0 = n00.lerp(n10, fx);
        let nx1 = n01.lerp(n11, fx);
        Some(nx0.lerp(nx1, fz).normalize_or(Vec3::Y).to_array())
    }

    /// Returns normalized terrain steepness `1.0 - normal.y` (`0.0` = flat, `1.0` = vertical cliff).
    #[must_use]
    pub fn slope_at_world(&self, world_x: f64, world_z: f64) -> Option<f32> {
        let n = self.sample_normal_world(world_x, world_z)?;
        Some((1.0 - n[1].clamp(0.0, 1.0)).clamp(0.0, 1.0))
    }

    pub(crate) fn sample_height_local(&self, local_x: f64, local_z: f64) -> Option<f64> {
        let cs = f64::from(self.cell_size);
        if !cs.is_finite() || cs <= 0.0 {
            return None;
        }
        let h_local = self.sample_local_height_at_grid_coords(local_x / cs, local_z / cs)?;
        Some(self.origin_world[1] + h_local)
    }

    pub(crate) fn slope_at_local(&self, local_x: f64, local_z: f64) -> Option<f32> {
        let cs = f64::from(self.cell_size);
        if !cs.is_finite() || cs <= 0.0 {
            return None;
        }
        let n = self.sample_normal_at_grid_coords(local_x / cs, local_z / cs)?;
        Some((1.0 - n[1].clamp(0.0, 1.0)).clamp(0.0, 1.0))
    }

    /// Builds a GPU-ready [`MeshData3d`] in local coordinates relative to [`Self::origin_world`],
    /// with outward CCW winding, central-difference normals, orthonormal tangents, and optional
    /// crack-hiding LOD skirts.
    ///
    /// Place the uploaded mesh in [`crate::DrawItem3d`] at `position_world: heightfield.origin_world()`.
    #[must_use]
    pub fn build_mesh(&self, config: TerrainChunkConfig3d) -> MeshData3d {
        let stride = config
            .stride
            .clamp(1, (self.width - 1).min(self.depth - 1).max(1));
        let mut xs: Vec<u32> = (0..self.width)
            .step_by(usize::try_from(stride).unwrap_or(1))
            .collect();
        if *xs.last().unwrap_or(&0) != self.width - 1 {
            xs.push(self.width - 1);
        }
        let mut zs: Vec<u32> = (0..self.depth)
            .step_by(usize::try_from(stride).unwrap_or(1))
            .collect();
        if *zs.last().unwrap_or(&0) != self.depth - 1 {
            zs.push(self.depth - 1);
        }
        let cols = u32::try_from(xs.len()).unwrap_or(2);
        let rows = u32::try_from(zs.len()).unwrap_or(2);
        let uv_rep = if config.uv_repeat.is_finite() {
            config.uv_repeat.clamp(0.01, 1.0e5)
        } else {
            1.0
        };
        #[allow(clippy::cast_possible_truncation)]
        let inv_max_x = (1.0 / f64::from((self.width - 1).max(1))) as f32;
        #[allow(clippy::cast_possible_truncation)]
        let inv_max_z = (1.0 / f64::from((self.depth - 1).max(1))) as f32;

        let make_vertex = |ci: usize, ri: usize, y_drop: f32| -> Vertex3d {
            let ix = xs[ci];
            let iz = zs[ri];
            let x0 = xs[ci.saturating_sub(1)];
            let x1 = xs[(ci + 1).min(xs.len() - 1)];
            let z0 = zs[ri.saturating_sub(1)];
            let z1 = zs[(ri + 1).min(zs.len() - 1)];
            #[allow(clippy::cast_possible_truncation)]
            let fx = f64::from(ix) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let fz = f64::from(iz) as f32;
            let cs_f64 = f64::from(self.cell_size);
            #[allow(clippy::cast_possible_truncation)]
            let px =
                (f64::from(ix) * cs_f64).clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let pz =
                (f64::from(iz) * cs_f64).clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
            #[allow(clippy::cast_possible_truncation)]
            let y = (f64::from(self.height_at_grid(ix, iz)) - f64::from(y_drop))
                .clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32;
            let n_arr = self.normal_from_neighbors(ix, iz, x0, x1, z0, z1);
            let nd = glam::DVec3::new(
                f64::from(n_arr[0]),
                f64::from(n_arr[1]),
                f64::from(n_arr[2]),
            );
            let proj_u = glam::DVec3::X - nd * nd.x;
            let td = proj_u.try_normalize().unwrap_or_else(|| {
                glam::DVec3::new(0.0, if nd.x <= 0.0 { 1.0 } else { -1.0 }, 0.0)
            });
            #[allow(clippy::cast_possible_truncation)]
            let t = Vec3::new(td.x as f32, td.y as f32, td.z as f32);
            Vertex3d {
                position: [px, y, pz],
                normal: n_arr,
                uv: [fx * inv_max_x * uv_rep, fz * inv_max_z * uv_rep],
                tangent: [t.x, t.y, t.z, -1.0],
                joints_packed: 0,
                weights: [255, 0, 0, 0],
            }
        };

        let mut vertices = Vec::with_capacity(
            usize::try_from(cols * rows).unwrap_or(4)
                + usize::try_from(2 * (cols + rows)).unwrap_or(8),
        );
        for ri in 0..zs.len() {
            for ci in 0..xs.len() {
                vertices.push(make_vertex(ci, ri, 0.0));
            }
        }

        let mut indices =
            Vec::with_capacity(usize::try_from((cols - 1) * (rows - 1) * 6).unwrap_or(6));
        for r in 0..(rows - 1) {
            for c in 0..(cols - 1) {
                let i00 = r * cols + c;
                let i10 = i00 + 1;
                let i01 = (r + 1) * cols + c;
                let i11 = i01 + 1;
                // Outward (+Y) CCW winding: (i00, i01, i11) and (i00, i11, i10)
                indices.extend_from_slice(&[i00, i01, i11, i00, i11, i10]);
            }
        }

        // Optional perimeter downward skirts along all 4 edges to hide LOD boundary cracks.
        let drop = if config.skirt_depth.is_finite() {
            config.skirt_depth.clamp(0.0, 1.0e5)
        } else {
            0.0
        };
        if drop > 1e-4 {
            let mut add_skirt_edge = |edge_indices: &[(usize, usize, u32)]| {
                let base_v = u32::try_from(vertices.len()).unwrap_or(0);
                for &(ci, ri, _) in edge_indices {
                    vertices.push(make_vertex(ci, ri, drop));
                }
                for k in 0..edge_indices.len().saturating_sub(1) {
                    let k_u = u32::try_from(k).unwrap_or(0);
                    let top0 = edge_indices[k].2;
                    let top1 = edge_indices[k + 1].2;
                    let bot0 = base_v + k_u;
                    let bot1 = base_v + k_u + 1;
                    indices.extend_from_slice(&[top0, top1, bot1, top0, bot1, bot0]);
                }
            };

            // North edge (z = 0, x increasing): outward normal points -Z.
            let north: Vec<(usize, usize, u32)> = (0..cols)
                .map(|c| (usize::try_from(c).unwrap_or(0), 0, c))
                .collect();
            add_skirt_edge(&north);

            // East edge (x = max, z increasing): outward normal points +X.
            let east_ci = usize::try_from(cols - 1).unwrap_or(0);
            let east: Vec<(usize, usize, u32)> = (0..rows)
                .map(|r| {
                    (
                        east_ci,
                        usize::try_from(r).unwrap_or(0),
                        r * cols + (cols - 1),
                    )
                })
                .collect();
            add_skirt_edge(&east);

            // South edge (z = max, x decreasing): outward normal points +Z.
            let south_ri = usize::try_from(rows - 1).unwrap_or(0);
            let south: Vec<(usize, usize, u32)> = (0..cols)
                .rev()
                .map(|c| {
                    (
                        usize::try_from(c).unwrap_or(0),
                        south_ri,
                        (rows - 1) * cols + c,
                    )
                })
                .collect();
            add_skirt_edge(&south);

            // West edge (x = 0, z decreasing): outward normal points -X.
            let west: Vec<(usize, usize, u32)> = (0..rows)
                .rev()
                .map(|r| (0, usize::try_from(r).unwrap_or(0), r * cols))
                .collect();
            add_skirt_edge(&west);
        }

        MeshData3d { vertices, indices }
    }

    /// Synthesizes a matched multi-biome PBR texture set (Albedo + Sobel Tangent-Space Normal + ORM)
    /// driven by terrain elevation and slope (valley sand -> lush grass -> cliff stone -> alpine snow).
    #[must_use]
    pub fn generate_biome_pbr_textures(&self, tex_dim: u32) -> PbrTextureSet {
        let dim = tex_dim.clamp(16, 512);
        let dim_u = usize::try_from(dim).unwrap_or(64);
        let total_px = dim_u * dim_u;
        let mut min_h = f64::INFINITY;
        let mut max_h = f64::NEG_INFINITY;
        for &h in &self.heights {
            let hf = f64::from(h);
            min_h = min_h.min(hf);
            max_h = max_h.max(hf);
        }
        let h_span = (max_h - min_h).max(1e-4);
        let max_gx = f64::from(self.width - 1);
        let max_gz = f64::from(self.depth - 1);

        let mut albedo = Vec::with_capacity(total_px * 4);
        let mut orm = Vec::with_capacity(total_px * 4);
        let mut micro_heights = Vec::with_capacity(total_px);

        let lerp3 = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            let k = t.clamp(0.0, 1.0);
            [
                a[0] + (b[0] - a[0]) * k,
                a[1] + (b[1] - a[1]) * k,
                a[2] + (b[2] - a[2]) * k,
            ]
        };
        let to_u8 = |v: f32| -> u8 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let q = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            q
        };

        let sand = [0.76_f32, 0.67, 0.46];
        let grass = [0.22_f32, 0.52, 0.19];
        let rock = [0.42_f32, 0.40, 0.39];
        let snow = [0.92_f32, 0.94, 0.97];

        let inv_dim = 1.0 / f64::from(dim.saturating_sub(1).max(1));
        for py in 0..dim {
            let vz = f64::from(py) * inv_dim;
            let gz = vz * max_gz;
            for px in 0..dim {
                let ux = f64::from(px) * inv_dim;
                let gx = ux * max_gx;
                let h_local = self
                    .sample_local_height_at_grid_coords(gx, gz)
                    .unwrap_or(0.0);
                #[allow(clippy::cast_possible_truncation)]
                let h_norm = (((h_local - min_h) / h_span).clamp(0.0, 1.0)) as f32;
                let slope = self
                    .sample_normal_at_grid_coords(gx, gz)
                    .map_or(0.0, |n| (1.0 - n[1].clamp(0.0, 1.0)).clamp(0.0, 1.0));

                // Micro detail variation for believable normal-map bump & roughness texture.
                let detail = value_noise_2d(
                    f32::from(u16::try_from(px).unwrap_or(0)) * 0.22,
                    f32::from(u16::try_from(py).unwrap_or(0)) * 0.22,
                    0x7E22_A1B0,
                );
                micro_heights.push(h_norm * 0.7 + detail * 0.3);

                // Biome stratification by normalized elevation + slope rock exposure.
                let mut col = if h_norm < 0.22 {
                    lerp3(sand, grass, (h_norm - 0.10) / 0.12)
                } else if h_norm < 0.74 {
                    grass
                } else {
                    lerp3(grass, snow, (h_norm - 0.74) / 0.16)
                };
                let rock_blend = ((slope - 0.12) / 0.18).clamp(0.0, 1.0);
                col = lerp3(col, rock, rock_blend);
                let shade = 0.88 + detail * 0.24;

                albedo.extend_from_slice(&[
                    to_u8(col[0] * shade),
                    to_u8(col[1] * shade),
                    to_u8(col[2] * shade),
                    255,
                ]);
                let ao = (0.78 + h_norm * 0.22).clamp(0.0, 1.0);
                let rough = (0.72 + rock_blend * 0.18 - if h_norm > 0.80 { 0.20 } else { 0.0 })
                    .clamp(0.35, 0.96);
                orm.extend_from_slice(&[to_u8(ao), to_u8(rough), 0, 255]);
            }
        }

        let normal_rgba8 = heightfield_to_normal_rgba8(dim, dim, &micro_heights, 3.2);
        PbrTextureSet {
            width: dim,
            height: dim,
            albedo_rgba8: albedo,
            normal_rgba8,
            orm_rgba8: orm,
        }
    }

    /// Pointer-width-independent 64-bit FNV-1a digest over terrain dimensions, world origin, and height samples.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        let canon_f32 = |v: f32| -> u32 {
            if v == 0.0 {
                0u32
            } else if v.is_nan() {
                0x7fc0_0000
            } else {
                v.to_bits()
            }
        };
        let canon_f64 = |v: f64| -> u64 {
            if v == 0.0 {
                0u64
            } else if v.is_nan() {
                0x7ff8_0000_0000_0000
            } else {
                v.to_bits()
            }
        };
        mix(&mut h, &self.width.to_le_bytes());
        mix(&mut h, &self.depth.to_le_bytes());
        mix(&mut h, &canon_f32(self.cell_size).to_le_bytes());
        for &coord in &self.origin_world {
            mix(&mut h, &canon_f64(coord).to_le_bytes());
        }
        mix(
            &mut h,
            &u64::try_from(self.heights.len()).unwrap_or(0).to_le_bytes(),
        );
        for &val in &self.heights {
            mix(&mut h, &canon_f32(val).to_le_bytes());
        }
        h
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::picking::{MeshCollider3d, Ray3d, ray_intersect_mesh};

    #[test]
    fn heightfield_validation_procedural_determinism_lod_and_exact_raycast_height_agreement() {
        // Hardened dimension & sample-count validation.
        assert!(matches!(
            Heightfield3d::new(1, 4, 1.0, [0.0; 3], vec![0.0; 4]),
            Err(TerrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            Heightfield3d::new(MAX_TERRAIN_DIM + 1, 4, 1.0, [0.0; 3], vec![]),
            Err(TerrainError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            Heightfield3d::new(4, 4, 1.0, [0.0; 3], vec![0.0; 10]),
            Err(TerrainError::SampleCountMismatch {
                expected: 16,
                actual: 10
            })
        ));
        assert!(matches!(
            Heightfield3d::new(4, 4, 0.0, [0.0; 3], vec![0.0; 16]),
            Err(TerrainError::InvalidCellSize)
        ));

        let origin = [100_000.0, -50.0, 100_000.0];
        let hf_a = Heightfield3d::generate_procedural_hills(17, 17, 1.0, origin, 4.5, 42);
        let hf_b = Heightfield3d::generate_procedural_hills(17, 17, 1.0, origin, 4.5, 42);
        assert_eq!(hf_a.state_digest_u64(), hf_b.state_digest_u64());

        // Full-res mesh vs LOD1 mesh (stride=2) with skirts: fewer vertices & outward unit normals/tangents.
        let mesh_lod0 = hf_a.build_mesh(TerrainChunkConfig3d {
            stride: 1,
            skirt_depth: 0.0,
            uv_repeat: 1.0,
        });
        let mesh_lod1 = hf_a.build_mesh(TerrainChunkConfig3d {
            stride: 2,
            skirt_depth: 0.6,
            uv_repeat: 1.0,
        });
        assert!(mesh_lod1.vertices.len() < mesh_lod0.vertices.len());
        assert_eq!(mesh_lod0.indices.len() % 3, 0);
        assert_eq!(mesh_lod1.indices.len() % 3, 0);
        for v in &mesh_lod0.vertices {
            let n = Vec3::from_array(v.normal);
            let t = Vec3::new(v.tangent[0], v.tangent[1], v.tangent[2]);
            assert!((n.length() - 1.0).abs() < 1e-4);
            assert!((t.length() - 1.0).abs() < 1e-4);
            assert!(n.dot(t).abs() < 1e-4);
        }

        // Triangle-consistent f64 sample_height_world must agree with ray_intersect_mesh even at +100 km!
        let col = MeshCollider3d::from_mesh(&mesh_lod0);
        for &(lx, lz) in &[(2.3, 4.7), (8.8, 3.2), (12.15, 11.85), (5.5, 5.5)] {
            let wx = origin[0] + lx;
            let wz = origin[2] + lz;
            let expected_y = hf_a
                .sample_height_world(wx, wz)
                .expect("point inside terrain");
            let down_ray = Ray3d::new([wx, origin[1] + 25.0, wz], [0.0, -1.0, 0.0]);
            let hit = ray_intersect_mesh(&down_ray, &col, origin, 0.0, [1.0; 3], false, 60.0)
                .expect("downward ray must hit terrain mesh");
            assert!(
                (hit.point_world[1] - expected_y).abs() < 1e-4,
                "sample_height_world ({expected_y}) != raycast hit ({}) at ({lx},{lz})",
                hit.point_world[1]
            );
        }
        assert!(
            hf_a.sample_height_world(origin[0] - 1.0, origin[2])
                .is_none()
        );

        // Biome PBR textures produce non-uniform multi-biome albedo + perturbed normals.
        let pbr = hf_a.generate_biome_pbr_textures(32);
        assert_eq!(pbr.width, 32);
        assert_eq!(pbr.albedo_rgba8.len(), 32 * 32 * 4);
        assert_eq!(pbr.normal_rgba8.len(), 32 * 32 * 4);
        assert_eq!(pbr.orm_rgba8.len(), 32 * 32 * 4);
    }
}
