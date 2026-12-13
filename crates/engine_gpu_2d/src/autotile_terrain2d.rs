//! Deterministic dual-grid `WangCorners` (15-case) and 8-neighbor `Blob47` (47-tile) autotiler
//! and incremental [`TilemapChunk2d`] delta applier (`origin/main:crates/engine_terrain` +
//! `crates/engine_tilemap/src/render_terrain.rs` bit-exact parity).
//!
//! Terrain IDs (`u16`, `0` = empty) describe logical gameplay ground (solid collision, navigation
//! cost, surface tag, footstep sound, flammability). Each rendered atlas cell (`i32`, `0` = empty,
//! `>= 1` = one-based atlas tile ID) is derived deterministically from nearby terrain IDs, an
//! authored mask table, and a fixed `u64` SplitMix64 seed — with zero `usize` in serialized or
//! hashed state and checked `i32` lattice bounds at `i32::MIN..=i32::MAX`.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU16;

use serde::{Deserialize, Serialize};

use crate::tilemap::{TILE_ID_MASK, TilemapChunk2d};

/// Signed 2D integer terrain lattice coordinate `[x, y]`.
pub type TerrainCell2d = [i32; 2];

const RING_2D: [TerrainCell2d; 8] = [
    [0, -1],
    [1, -1],
    [1, 0],
    [1, 1],
    [0, 1],
    [-1, 1],
    [-1, 0],
    [-1, -1],
];

const CORNERS_2D: [TerrainCell2d; 4] = [[0, 0], [1, 0], [1, 1], [0, 1]];

#[inline]
fn offset_cell_2d([x, y]: TerrainCell2d, [dx, dy]: TerrainCell2d) -> Option<TerrainCell2d> {
    Some([x.checked_add(dx)?, y.checked_add(dy)?])
}

/// Autotiling mask layout (`engine_terrain::Layout` wire & algorithmic parity).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TerrainLayout2d {
    /// Clockwise `N, NE, E, SE, S, SW, W, NW` 8-bit neighborhood (`47` canonical masks).
    /// Diagonal bits require both adjoining cardinal sides.
    Blob47,
    /// Dual-grid four-corner samples at `[0, 0]`, `[1, 0]`, `[1, 1]`, `[0, 1]` (`15` non-empty cases).
    WangCorners,
}

impl TerrainLayout2d {
    /// Normalizes a raw 8-bit neighborhood mask into its canonical lookup key.
    #[must_use]
    pub fn normalize(self, raw: u8) -> u8 {
        if self == Self::WangCorners {
            return raw & 15;
        }
        let mut normalized = raw;
        for bit in [1_u8, 3, 5, 7] {
            let sides = (1_u8 << (bit - 1)) | (1_u8 << ((bit + 1) % 8));
            if raw & sides != sides {
                normalized &= !(1_u8 << bit);
            }
        }
        normalized
    }
}

/// Positively weighted one-based atlas tile variant for one normalized mask.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TerrainVariant2d {
    /// One-based atlas tile ID (`>= 1`), shared with [`TilemapChunk2d`].
    pub tile: i32,
    /// Relative selection weight (`>= 1`).
    pub weight: u16,
}

/// Logical gameplay ground properties attached to a [`TerrainEntry2d`].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(default, deny_unknown_fields)]
pub struct TerrainGround2d {
    /// Whether cells painted with this terrain block movement / cast wall shadows.
    pub solid: bool,
    /// Pathfinding traversal cost (`0` for impassable walls, `>= 1` for walkable ground).
    pub nav_cost: u16,
    /// Material/shader surface identifier (e.g. `"stone"`, `"gravel"`).
    pub surface: String,
    /// Optional audio footstep cue identifier.
    pub footstep: Option<String>,
    /// Whether fire/sparks can ignite this ground surface.
    pub flammable: bool,
}

impl Default for TerrainGround2d {
    fn default() -> Self {
        Self {
            solid: false,
            nav_cost: 1,
            surface: String::new(),
            footstep: None,
            flammable: false,
        }
    }
}

/// Authored definition for one terrain type inside a [`TerrainDef2d`].
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TerrainEntry2d {
    /// Human-readable terrain name (must be non-empty).
    pub name: String,
    /// Higher priority wins mixed dual-grid corners; equal priority breaks ties by larger terrain ID.
    #[serde(default)]
    pub priority: i16,
    /// Mask layout (`Blob47` or `WangCorners`).
    pub layout: TerrainLayout2d,
    /// Gameplay ground metadata.
    #[serde(default)]
    pub ground: TerrainGround2d,
    /// Canonical mask -> weighted tile variants (`47` entries for `Blob47`, `15` for `WangCorners`).
    pub masks: BTreeMap<u8, Vec<TerrainVariant2d>>,
}

/// Serializable terrain set schema (`engine_terrain::TerrainDef` JSON wire parity).
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct TerrainDef2d {
    /// Non-zero terrain ID -> authored terrain definition.
    pub terrains: BTreeMap<u16, TerrainEntry2d>,
}

/// Validated, compiled terrain set ready for deterministic [`TerrainSet2d::resolve`] queries.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TerrainSet2d(TerrainDef2d);

impl TerrainDef2d {
    /// Validates all terrain IDs, mask completeness, and positive variant weights.
    pub fn compile(self) -> Result<TerrainSet2d, String> {
        if self.terrains.is_empty() {
            return Err("a terrain set needs at least one terrain".into());
        }
        for (&id, terrain) in &self.terrains {
            if id == 0 || terrain.name.trim().is_empty() {
                return Err(format!("terrain {id} needs a nonzero ID and a name"));
            }
            let expected_masks: BTreeSet<u8> = (0..=255_u8)
                .map(|m| terrain.layout.normalize(m))
                .filter(|&m| m != 0 || terrain.layout == TerrainLayout2d::Blob47)
                .collect();
            if terrain.masks.keys().copied().collect::<BTreeSet<_>>() != expected_masks {
                return Err(format!(
                    "terrain {id} has missing or unexpected masks for {:?}",
                    terrain.layout
                ));
            }
            for (mask_key, variants) in &terrain.masks {
                if variants.is_empty()
                    || variants.len() > 256
                    || variants.iter().any(|v| v.tile <= 0 || v.weight == 0)
                {
                    return Err(format!(
                        "terrain {id} mask {mask_key} requires 1–256 positively weighted atlas tiles"
                    ));
                }
            }
        }
        Ok(TerrainSet2d(self))
    }
}

impl TerrainSet2d {
    /// Underlying validated [`TerrainDef2d`].
    #[must_use]
    pub const fn definition(&self) -> &TerrainDef2d {
        &self.0
    }

    /// Looks up a terrain entry by its non-zero `u16` ID.
    #[must_use]
    pub fn terrain(&self, id: u16) -> Option<&TerrainEntry2d> {
        self.0.terrains.get(&id)
    }

    /// Resolves the deterministic one-based atlas tile ID (`0` = empty) at `cell` from `seed` and
    /// logical terrain sampler `at`.
    ///
    /// An absent corner never paints a Wang tile; `Blob47` centers must themselves be painted.
    pub fn resolve(
        &self,
        seed: u64,
        cell: TerrainCell2d,
        at: impl Fn(TerrainCell2d) -> u16,
    ) -> i32 {
        let sample = |d| offset_cell_2d(cell, d).map_or(0, &at);
        let corners = CORNERS_2D.map(sample);
        let centre = corners[0];
        let winner = corners
            .into_iter()
            .filter_map(|id| {
                let t = self.terrain(id)?;
                (t.layout == TerrainLayout2d::WangCorners || id == centre)
                    .then_some((t.priority, id))
            })
            .max();
        let Some((_, id)) = winner else {
            return 0;
        };
        let terrain = &self.0.terrains[&id];
        let raw = match terrain.layout {
            TerrainLayout2d::WangCorners => sample_mask_2d(corners, id),
            TerrainLayout2d::Blob47 => sample_mask_2d(RING_2D.map(sample), id),
        };
        let variants = &terrain.masks[&terrain.layout.normalize(raw)];
        let total_weight: u32 = variants.iter().map(|v| u32::from(v.weight)).sum();
        let mut draw = terrain_variant_hash_2d(seed, cell, id) % u64::from(total_weight);
        for v in variants {
            if draw < u64::from(v.weight) {
                return v.tile;
            }
            draw -= u64::from(v.weight);
        }
        variants[0].tile
    }
}

#[inline]
fn sample_mask_2d<const N: usize>(samples: [u16; N], id: u16) -> u8 {
    samples.into_iter().enumerate().fold(0_u8, |acc, (i, n)| {
        let shift = u32::try_from(i).unwrap_or(0);
        acc | (u8::from(n == id) << shift)
    })
}

/// Bit-exact SplitMix64 terrain variant selector (`origin/main:engine_terrain::variant_hash`).
#[inline]
#[must_use]
pub fn terrain_variant_hash_2d(seed: u64, [x, y]: TerrainCell2d, id: u16) -> u64 {
    let coords = (u64::from(x.cast_unsigned()) << 32) | u64::from(y.cast_unsigned());
    let mut v = (seed ^ coords).wrapping_add(u64::from(id).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    v ^ (v >> 31)
}

/// Atomic delta returned by [`AutotileLayer2d::paint`]: changed logical terrain cells and changed
/// derived one-based atlas tile cells.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TerrainChanges2d {
    /// Changed logical terrain IDs (`0` = erased).
    pub terrain: BTreeMap<TerrainCell2d, u16>,
    /// Changed resolved one-based atlas tile IDs (`0` = erased).
    pub tiles: BTreeMap<TerrainCell2d, i32>,
}

impl TerrainChanges2d {
    /// Returns the sorted set of chunk coordinates `[chunk_x, chunk_y]` touched by this edit for
    /// square chunks of `side × side` cells (`div_euclid`).
    #[must_use]
    pub fn dirty_chunks(&self, side: NonZeroU16) -> BTreeSet<TerrainCell2d> {
        let side_i32 = i32::from(side.get());
        self.terrain
            .keys()
            .chain(self.tiles.keys())
            .map(|&[x, y]| [x.div_euclid(side_i32), y.div_euclid(side_i32)])
            .collect()
    }
}

/// Returns the sorted `3×3` Moore neighborhood of `cells` within the signed `i32` lattice.
///
/// Both `Blob47` and `WangCorners` depend on at most the eight adjacent samples; coordinates
/// outside `i32::MIN..=i32::MAX` are safely omitted without overflow.
#[must_use]
pub fn affected_terrain_cells_2d(
    cells: impl IntoIterator<Item = TerrainCell2d>,
) -> BTreeSet<TerrainCell2d> {
    let mut affected = BTreeSet::new();
    for p in cells {
        for dy in -1..=1 {
            for dx in -1..=1 {
                if let Some(q) = offset_cell_2d(p, [dx, dy]) {
                    affected.insert(q);
                }
            }
        }
    }
    affected
}

/// Sparse, undo-friendly 2D autotile terrain layer storing logical `u16` terrain cells and derived
/// one-based `i32` atlas tiles (`origin/main:engine_terrain::AutotileLayer` parity).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AutotileLayer2d {
    set: TerrainSet2d,
    seed: u64,
    source: BTreeMap<TerrainCell2d, u16>,
    tiles: BTreeMap<TerrainCell2d, i32>,
}

impl AutotileLayer2d {
    /// Creates an empty [`AutotileLayer2d`] governed by `set` and deterministic `seed`.
    #[must_use]
    pub const fn new(set: TerrainSet2d, seed: u64) -> Self {
        Self {
            set,
            seed,
            source: BTreeMap::new(),
            tiles: BTreeMap::new(),
        }
    }

    /// Deterministic variant-selection seed.
    #[must_use]
    pub const fn seed(&self) -> u64 {
        self.seed
    }

    /// Compiled [`TerrainSet2d`] governing this layer.
    #[must_use]
    pub const fn terrain_set(&self) -> &TerrainSet2d {
        &self.set
    }

    /// Logical terrain ID at `p` (`0` when empty).
    #[must_use]
    pub fn terrain_at(&self, p: TerrainCell2d) -> u16 {
        self.source.get(&p).copied().unwrap_or(0)
    }

    /// Resolved one-based atlas tile ID at `p` (`0` when empty).
    #[must_use]
    pub fn tile_at(&self, p: TerrainCell2d) -> i32 {
        self.tiles.get(&p).copied().unwrap_or(0)
    }

    /// Gameplay [`TerrainGround2d`] metadata at `p` (`None` when `terrain_at(p) == 0`).
    #[must_use]
    pub fn ground_at(&self, p: TerrainCell2d) -> Option<&TerrainGround2d> {
        let id = self.terrain_at(p);
        self.set.terrain(id).map(|t| &t.ground)
    }

    /// Returns `true` when `p` holds a terrain marked `ground.solid == true`.
    #[must_use]
    pub fn is_solid_at(&self, p: TerrainCell2d) -> bool {
        self.ground_at(p).is_some_and(|g| g.solid)
    }

    /// Sparse logical `(cell, terrain_id)` pairs sufficient (with `seed` and `set`) to snapshot or
    /// restore the entire layer.
    pub fn cells(&self) -> impl Iterator<Item = (TerrainCell2d, u16)> + '_ {
        self.source.iter().map(|(&p, &id)| (p, id))
    }

    /// Sparse resolved `(cell, one_based_tile_id)` pairs currently non-empty in the layer.
    pub fn resolved_tiles(&self) -> impl Iterator<Item = (TerrainCell2d, i32)> + '_ {
        self.tiles.iter().map(|(&p, &tile)| (p, tile))
    }

    /// Applies a paint stroke atomically (`id == 0` erases; repeated cells take the final value;
    /// any unknown terrain ID aborts before mutating `self`).
    pub fn paint(
        &mut self,
        edits: impl IntoIterator<Item = (TerrainCell2d, u16)>,
    ) -> Result<TerrainChanges2d, String> {
        let mut changes = TerrainChanges2d::default();
        for (p, id) in edits {
            if id != 0 && self.set.terrain(id).is_none() {
                return Err(format!("unknown terrain {id}"));
            }
            changes.terrain.insert(p, id);
        }
        changes.terrain.retain(|p, id| self.terrain_at(*p) != *id);
        for (&p, &id) in &changes.terrain {
            if id == 0 {
                self.source.remove(&p);
            } else {
                self.source.insert(p, id);
            }
        }
        for p in affected_terrain_cells_2d(changes.terrain.keys().copied()) {
            let tile = self.set.resolve(self.seed, p, |q| self.terrain_at(q));
            if self.tile_at(p) == tile {
                continue;
            }
            if tile == 0 {
                self.tiles.remove(&p);
            } else {
                self.tiles.insert(p, tile);
            }
            changes.tiles.insert(p, tile);
        }
        Ok(changes)
    }

    /// Populates every cell of `chunk` (anchored at lattice `chunk_cell_origin`) from `self`,
    /// validating all resolved tile IDs against `chunk`'s atlas capacity before writing.
    ///
    /// Preserves any existing `TILE_FLIP_X` / `TILE_FLIP_Y` bits cleared to `0` for newly synced
    /// autotiled ground, returning the number of non-empty tiles written.
    pub fn populate_tilemap_chunk(
        &self,
        chunk: &mut TilemapChunk2d,
        chunk_cell_origin: TerrainCell2d,
    ) -> Result<u32, String> {
        let max_tile = u64::from(chunk.tileset_cols.max(1))
            .saturating_mul(u64::from(chunk.tileset_rows.max(1)))
            .min(u64::from(TILE_ID_MASK));
        let mut staged = Vec::with_capacity(
            usize::try_from(u64::from(chunk.cols) * u64::from(chunk.rows)).unwrap_or(0),
        );
        for row in 0..chunk.rows {
            let Ok(row_i32) = i32::try_from(row) else {
                return Err("tilemap chunk row exceeds i32".into());
            };
            let cy = chunk_cell_origin[1].checked_add(row_i32);
            for col in 0..chunk.cols {
                let Ok(col_i32) = i32::try_from(col) else {
                    return Err("tilemap chunk col exceeds i32".into());
                };
                let cx = chunk_cell_origin[0].checked_add(col_i32);
                let tile_i32 = match (cx, cy) {
                    (Some(x), Some(y)) => self.tile_at([x, y]),
                    _ => 0,
                };
                let tile_u16 = validate_chunk_atlas_tile_2d(tile_i32, max_tile)?;
                staged.push((col, row, tile_u16));
            }
        }
        let mut non_empty = 0_u32;
        for (col, row, tile_u16) in staged {
            chunk.set_tile(col, row, tile_u16);
            if tile_u16 != 0 {
                non_empty = non_empty.saturating_add(1);
            }
        }
        Ok(non_empty)
    }

    /// Pointer-width-clean 64-bit FNV-1a digest over `seed`, compiled `TerrainSet2d` rules and
    /// gameplay ground metadata, sparse logical `source` cells, and sparse resolved `tiles`.
    #[must_use]
    pub fn state_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mix = |h: &mut u64, bytes: &[u8]| {
            for &b in bytes {
                *h ^= u64::from(b);
                *h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&mut h, &self.seed.to_le_bytes());
        let terrains = &self.set.definition().terrains;
        let t_count = u64::try_from(terrains.len()).unwrap_or(u64::MAX);
        mix(&mut h, &t_count.to_le_bytes());
        for (&tid, entry) in terrains {
            mix(&mut h, &tid.to_le_bytes());
            let name_b = entry.name.as_bytes();
            let name_len = u64::try_from(name_b.len()).unwrap_or(u64::MAX);
            mix(&mut h, &name_len.to_le_bytes());
            mix(&mut h, name_b);
            mix(&mut h, &entry.priority.to_le_bytes());
            let layout_tag: u8 = match entry.layout {
                TerrainLayout2d::Blob47 => 0,
                TerrainLayout2d::WangCorners => 1,
            };
            mix(
                &mut h,
                &[
                    layout_tag,
                    u8::from(entry.ground.solid),
                    u8::from(entry.ground.flammable),
                ],
            );
            mix(&mut h, &entry.ground.nav_cost.to_le_bytes());
            let surf_b = entry.ground.surface.as_bytes();
            let surf_len = u64::try_from(surf_b.len()).unwrap_or(u64::MAX);
            mix(&mut h, &surf_len.to_le_bytes());
            mix(&mut h, surf_b);
            match &entry.ground.footstep {
                None => mix(&mut h, &[0]),
                Some(fs) => {
                    mix(&mut h, &[1]);
                    let fs_b = fs.as_bytes();
                    let fs_len = u64::try_from(fs_b.len()).unwrap_or(u64::MAX);
                    mix(&mut h, &fs_len.to_le_bytes());
                    mix(&mut h, fs_b);
                }
            }
            let mask_count = u64::try_from(entry.masks.len()).unwrap_or(u64::MAX);
            mix(&mut h, &mask_count.to_le_bytes());
            for (&mask_key, variants) in &entry.masks {
                mix(&mut h, &[mask_key]);
                let v_count = u64::try_from(variants.len()).unwrap_or(u64::MAX);
                mix(&mut h, &v_count.to_le_bytes());
                for v in variants {
                    mix(&mut h, &v.tile.to_le_bytes());
                    mix(&mut h, &v.weight.to_le_bytes());
                }
            }
        }
        let src_len = u64::try_from(self.source.len()).unwrap_or(u64::MAX);
        mix(&mut h, &src_len.to_le_bytes());
        for (&[x, y], &id) in &self.source {
            mix(&mut h, &x.to_le_bytes());
            mix(&mut h, &y.to_le_bytes());
            mix(&mut h, &id.to_le_bytes());
        }
        let tile_len = u64::try_from(self.tiles.len()).unwrap_or(u64::MAX);
        mix(&mut h, &tile_len.to_le_bytes());
        for (&[x, y], &tile) in &self.tiles {
            mix(&mut h, &x.to_le_bytes());
            mix(&mut h, &y.to_le_bytes());
            mix(&mut h, &tile.to_le_bytes());
        }
        h
    }
}

/// Applies incremental [`TerrainChanges2d`] atlas deltas onto a [`TilemapChunk2d`] anchored at
/// `chunk_cell_origin` (`origin/main:engine_tilemap::Tilemap::apply_terrain_changes` parity).
///
/// Pre-validates every changed tile ID against `chunk`'s atlas capacity (`tileset_cols * tileset_rows`)
/// and `TILE_ID_MASK` before mutating `chunk`, leaving unchanged cells untouched and returning the
/// count of updated cells inside `chunk`.
pub fn apply_terrain_changes_to_chunk_2d(
    chunk: &mut TilemapChunk2d,
    chunk_cell_origin: TerrainCell2d,
    changes: &TerrainChanges2d,
) -> Result<u32, String> {
    if changes.tiles.is_empty() || chunk.cols == 0 || chunk.rows == 0 {
        return Ok(0);
    }
    let max_tile = u64::from(chunk.tileset_cols.max(1))
        .saturating_mul(u64::from(chunk.tileset_rows.max(1)))
        .min(u64::from(TILE_ID_MASK));
    let mut staged = Vec::new();
    for (&[x, y], &tile_i32) in &changes.tiles {
        let Some(dx) = i64::from(x).checked_sub(i64::from(chunk_cell_origin[0])) else {
            continue;
        };
        let Some(dy) = i64::from(y).checked_sub(i64::from(chunk_cell_origin[1])) else {
            continue;
        };
        if let (Ok(col), Ok(row)) = (u32::try_from(dx), u32::try_from(dy))
            && col < chunk.cols
            && row < chunk.rows
        {
            let tile_u16 = validate_chunk_atlas_tile_2d(tile_i32, max_tile)?;
            staged.push((col, row, tile_u16));
        }
    }
    let updated = u32::try_from(staged.len()).unwrap_or(u32::MAX);
    for (col, row, tile_u16) in staged {
        chunk.set_tile(col, row, tile_u16);
    }
    Ok(updated)
}

fn validate_chunk_atlas_tile_2d(tile_i32: i32, max_tile: u64) -> Result<u16, String> {
    if tile_i32 == 0 {
        return Ok(0);
    }
    if tile_i32 < 0 {
        return Err(format!("negative atlas tile {tile_i32}"));
    }
    let tile_u64 = u64::try_from(tile_i32).unwrap_or(u64::MAX);
    if tile_u64 > max_tile {
        return Err(format!(
            "tile {tile_i32} outside terrain atlas capacity (max {max_tile})"
        ));
    }
    u16::try_from(tile_u64).map_err(|_| format!("tile {tile_i32} exceeds 14-bit TilemapChunk2d ID"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_gpu::TextureSlotHandle;

    const YARD_TERRAIN_JSON: &str = r#"{
  "terrains": {
    "1": {
      "name": "Dry stone wall",
      "layout": "blob47",
      "priority": 20,
      "ground": {
        "solid": true,
        "nav_cost": 0,
        "surface": "stone",
        "footstep": "stone"
      },
      "masks": {
        "0": [{"tile": 1, "weight": 3}, {"tile": 101, "weight": 1}],
        "1": [{"tile": 2, "weight": 3}, {"tile": 102, "weight": 1}],
        "4": [{"tile": 3, "weight": 3}, {"tile": 103, "weight": 1}],
        "5": [{"tile": 4, "weight": 3}, {"tile": 104, "weight": 1}],
        "7": [{"tile": 5, "weight": 3}, {"tile": 105, "weight": 1}],
        "16": [{"tile": 6, "weight": 3}, {"tile": 106, "weight": 1}],
        "17": [{"tile": 7, "weight": 3}, {"tile": 107, "weight": 1}],
        "20": [{"tile": 8, "weight": 3}, {"tile": 108, "weight": 1}],
        "21": [{"tile": 9, "weight": 3}, {"tile": 109, "weight": 1}],
        "23": [{"tile": 10, "weight": 3}, {"tile": 110, "weight": 1}],
        "28": [{"tile": 11, "weight": 3}, {"tile": 111, "weight": 1}],
        "29": [{"tile": 12, "weight": 3}, {"tile": 112, "weight": 1}],
        "31": [{"tile": 13, "weight": 3}, {"tile": 113, "weight": 1}],
        "64": [{"tile": 14, "weight": 3}, {"tile": 114, "weight": 1}],
        "65": [{"tile": 15, "weight": 3}, {"tile": 115, "weight": 1}],
        "68": [{"tile": 16, "weight": 3}, {"tile": 116, "weight": 1}],
        "69": [{"tile": 17, "weight": 3}, {"tile": 117, "weight": 1}],
        "71": [{"tile": 18, "weight": 3}, {"tile": 118, "weight": 1}],
        "80": [{"tile": 19, "weight": 3}, {"tile": 119, "weight": 1}],
        "81": [{"tile": 20, "weight": 3}, {"tile": 120, "weight": 1}],
        "84": [{"tile": 21, "weight": 3}, {"tile": 121, "weight": 1}],
        "85": [{"tile": 22, "weight": 3}, {"tile": 122, "weight": 1}],
        "87": [{"tile": 23, "weight": 3}, {"tile": 123, "weight": 1}],
        "92": [{"tile": 24, "weight": 3}, {"tile": 124, "weight": 1}],
        "93": [{"tile": 25, "weight": 3}, {"tile": 125, "weight": 1}],
        "95": [{"tile": 26, "weight": 3}, {"tile": 126, "weight": 1}],
        "112": [{"tile": 27, "weight": 3}, {"tile": 127, "weight": 1}],
        "113": [{"tile": 28, "weight": 3}, {"tile": 128, "weight": 1}],
        "116": [{"tile": 29, "weight": 3}, {"tile": 129, "weight": 1}],
        "117": [{"tile": 30, "weight": 3}, {"tile": 130, "weight": 1}],
        "119": [{"tile": 31, "weight": 3}, {"tile": 131, "weight": 1}],
        "124": [{"tile": 32, "weight": 3}, {"tile": 132, "weight": 1}],
        "125": [{"tile": 33, "weight": 3}, {"tile": 133, "weight": 1}],
        "127": [{"tile": 34, "weight": 3}, {"tile": 134, "weight": 1}],
        "193": [{"tile": 35, "weight": 3}, {"tile": 135, "weight": 1}],
        "197": [{"tile": 36, "weight": 3}, {"tile": 136, "weight": 1}],
        "199": [{"tile": 37, "weight": 3}, {"tile": 137, "weight": 1}],
        "209": [{"tile": 38, "weight": 3}, {"tile": 138, "weight": 1}],
        "213": [{"tile": 39, "weight": 3}, {"tile": 139, "weight": 1}],
        "215": [{"tile": 40, "weight": 3}, {"tile": 140, "weight": 1}],
        "221": [{"tile": 41, "weight": 3}, {"tile": 141, "weight": 1}],
        "223": [{"tile": 42, "weight": 3}, {"tile": 142, "weight": 1}],
        "241": [{"tile": 43, "weight": 3}, {"tile": 143, "weight": 1}],
        "245": [{"tile": 44, "weight": 3}, {"tile": 144, "weight": 1}],
        "247": [{"tile": 45, "weight": 3}, {"tile": 145, "weight": 1}],
        "253": [{"tile": 46, "weight": 3}, {"tile": 146, "weight": 1}],
        "255": [{"tile": 47, "weight": 3}, {"tile": 147, "weight": 1}]
      }
    },
    "2": {
      "name": "Gravel path",
      "layout": "wang_corners",
      "priority": 5,
      "ground": {
        "nav_cost": 1,
        "surface": "gravel",
        "footstep": "gravel"
      },
      "masks": {
        "1": [{"tile": 51, "weight": 3}, {"tile": 151, "weight": 1}],
        "2": [{"tile": 52, "weight": 3}, {"tile": 152, "weight": 1}],
        "3": [{"tile": 53, "weight": 3}, {"tile": 153, "weight": 1}],
        "4": [{"tile": 54, "weight": 3}, {"tile": 154, "weight": 1}],
        "5": [{"tile": 55, "weight": 3}, {"tile": 155, "weight": 1}],
        "6": [{"tile": 56, "weight": 3}, {"tile": 156, "weight": 1}],
        "7": [{"tile": 57, "weight": 3}, {"tile": 157, "weight": 1}],
        "8": [{"tile": 58, "weight": 3}, {"tile": 158, "weight": 1}],
        "9": [{"tile": 59, "weight": 3}, {"tile": 159, "weight": 1}],
        "10": [{"tile": 60, "weight": 3}, {"tile": 160, "weight": 1}],
        "11": [{"tile": 61, "weight": 3}, {"tile": 161, "weight": 1}],
        "12": [{"tile": 62, "weight": 3}, {"tile": 162, "weight": 1}],
        "13": [{"tile": 63, "weight": 3}, {"tile": 163, "weight": 1}],
        "14": [{"tile": 64, "weight": 3}, {"tile": 164, "weight": 1}],
        "15": [{"tile": 65, "weight": 3}, {"tile": 165, "weight": 1}]
      }
    }
  }
}"#;

    fn yard_def() -> TerrainDef2d {
        serde_json::from_str(YARD_TERRAIN_JSON).unwrap()
    }

    fn yard_set() -> TerrainSet2d {
        yard_def().compile().unwrap()
    }

    #[test]
    fn all_raw_masks_cover_the_47_blob_tiles_and_16_wang_cases() {
        let terrain = yard_set();
        let mut blobs = BTreeSet::new();
        for raw in 0..=255_u8 {
            let neighbours: BTreeSet<_> = RING_2D
                .into_iter()
                .enumerate()
                .filter(|(i, _)| raw & (1_u8 << u32::try_from(*i).unwrap_or(0)) != 0)
                .map(|(_, p)| p)
                .collect();
            let side = |b: u8| raw & (1_u8 << b) != 0;
            let mut expected = raw & 0b0101_0101;
            for (diagonal, left, right) in [(1, 0, 2), (3, 2, 4), (5, 4, 6), (7, 6, 0)] {
                if side(diagonal) && side(left) && side(right) {
                    expected |= 1_u8 << diagonal;
                }
            }
            assert_eq!(TerrainLayout2d::Blob47.normalize(raw), expected);
            blobs.insert(expected);
            let tile = terrain.resolve(19, [0, 0], |p| {
                u16::from(p == [0, 0] || neighbours.contains(&p))
            });
            assert!(
                terrain.terrain(1).unwrap().masks[&expected]
                    .iter()
                    .any(|v| v.tile == tile)
            );
            let wang = raw & 15;
            let tile = terrain.resolve(19, [0, 0], |p| {
                CORNERS_2D
                    .iter()
                    .position(|&q| p == q)
                    .filter(|&i| wang & (1_u8 << u32::try_from(i).unwrap_or(0)) != 0)
                    .map_or(0, |_| 2)
            });
            if wang == 0 {
                assert_eq!(tile, 0);
            } else {
                assert!(
                    terrain.terrain(2).unwrap().masks[&wang]
                        .iter()
                        .any(|v| v.tile == tile)
                );
            }
        }
        assert_eq!(blobs.len(), 47);
    }

    #[test]
    fn editing_a_seam_rebuilds_only_changed_chunks_and_undo_restores_variants() {
        let mut layer = AutotileLayer2d::new(yard_set(), 818);
        let initial = layer
            .paint([([-20, 3], 1), ([14, 2], 2), ([15, 2], 2), ([16, 2], 2)])
            .unwrap();
        let snapshot: Vec<_> = layer.cells().collect();
        let old_digest = layer.state_digest_u64();
        let old_tile = layer.tile_at([15, 2]);
        let edit = layer.paint([([16, 2], 1)]).unwrap();
        assert_eq!(edit.terrain.len(), 1);
        assert_eq!(
            edit.dirty_chunks(NonZeroU16::new(16).unwrap()),
            [[0, 0], [1, 0]].into_iter().collect()
        );
        assert!(layer.is_solid_at([16, 2]));
        assert_eq!(layer.ground_at([16, 2]).unwrap().nav_cost, 0);
        // Atomic rollback on unknown terrain ID `99`:
        assert!(layer.paint([([16, 2], 2), ([17, 2], 99)]).is_err());
        assert_eq!(layer.terrain_at([16, 2]), 1);
        layer.paint([([16, 2], 2)]).unwrap();
        assert_eq!(layer.tile_at([15, 2]), old_tile);
        assert_eq!(layer.state_digest_u64(), old_digest);
        assert_eq!(layer.cells().collect::<Vec<_>>(), snapshot);
        let bytes = serde_json::to_vec(&snapshot).unwrap();
        let mut restored = AutotileLayer2d::new(yard_set(), 818);
        let cells: Vec<(TerrainCell2d, u16)> = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(restored.paint(cells).unwrap(), initial);
        assert_eq!(restored.state_digest_u64(), old_digest);
        assert!(layer.paint([([16, 2], 2)]).unwrap().tiles.is_empty());
    }

    #[test]
    fn bounds_erase_invalid_sets_and_chunk_atlas_overflow_are_rejected_before_mutation() {
        let mut bad = yard_def();
        bad.terrains.get_mut(&1).unwrap().masks.remove(&0);
        assert!(bad.compile().is_err());
        let mut bad = yard_def();
        bad.terrains
            .get_mut(&2)
            .unwrap()
            .masks
            .get_mut(&15)
            .unwrap()[0]
            .weight = 0;
        assert!(bad.compile().is_err());

        let mut layer = AutotileLayer2d::new(yard_set(), 1);
        let p = [i32::MIN, i32::MAX];
        layer.paint([(p, 2)]).unwrap();
        assert_ne!(layer.tile_at(p), 0);
        assert!(!layer.paint([(p, 0)]).unwrap().tiles.is_empty());
        assert_eq!(layer.tile_at(p), 0);
        assert_eq!(layer.cells().count(), 0);

        // `apply_terrain_changes_to_chunk_2d` rejects out-of-atlas tiles atomically before mutating `chunk`:
        let changes = layer.paint([([1, 1], 2)]).unwrap();
        let mut tiny_chunk = TilemapChunk2d::new(
            [0.0, 0.0],
            [16.0, 16.0],
            4,
            4,
            4,
            4,
            TextureSlotHandle::invalid(),
        );
        tiny_chunk.set_tile(0, 0, 7);
        assert!(apply_terrain_changes_to_chunk_2d(&mut tiny_chunk, [0, 0], &changes).is_err());
        assert_eq!(tiny_chunk.get_tile(0, 0), 7);
        assert_eq!(tiny_chunk.get_tile(1, 1), 0);
    }

    #[test]
    fn authored_variant_selection_matches_origin_main_golden_digest_bit_exactly() {
        let mut layer = AutotileLayer2d::new(yard_set(), 0x0012_3456_789a_bcde);
        let stroke = (-16..17)
            .flat_map(|x| (-2..6).map(move |y| ([x, y], if (x + y) % 3 == 0 { 2 } else { 1 })));
        let changes = layer.paint(stroke).unwrap();
        let mut hash = 14_695_981_039_346_656_037_u64;
        for ([x, y], tile) in changes.tiles {
            for byte in [x, y, tile].into_iter().flat_map(i32::to_le_bytes) {
                hash = (hash ^ u64::from(byte)).wrapping_mul(1_099_511_628_211);
            }
        }
        assert_eq!(hash, 3_199_195_868_078_144_061);
    }
}
