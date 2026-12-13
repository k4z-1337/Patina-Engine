//! Frustum-culled 2D tilemap chunks, 16-edge & 47-blob auto-tiling, fixed-tick animated tiles,
//! orthogonal/isometric/hexagonal projection & picking, and exposed-edge wall shadow occluders.

use engine_gpu::{BlendMode, TextureSlotHandle};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::camera::Camera2d;
use crate::lighting::ShadowSegment2d;
use crate::renderer::{IndexTextureHandle2d, IndexedSprite2d, PaletteTextureHandle2d, Sprite2d};
use crate::sort_key::Layer2d;

/// Hardened policy cap on tilemap chunk width or height (`1024` cells per axis).
pub const MAX_TILEMAP_CHUNK_DIM_2D: u32 = 1024;

/// High-bit tile flag flipping a tile horizontally (`u0 <-> u1`).
pub const TILE_FLIP_X: u16 = 0x8000;
/// High-bit tile flag flipping a tile vertically (`v0 <-> v1`).
pub const TILE_FLIP_Y: u16 = 0x4000;
/// Mask extracting the 1-based tileset index (`0` = empty cell).
pub const TILE_ID_MASK: u16 = 0x3FFF;

/// North neighbor bit for auto-tiling masks (`1 << 0`).
pub const BIT_N: u8 = 1 << 0;
/// North-East diagonal neighbor bit (`1 << 1`, active only when `BIT_N` and `BIT_E` are set).
pub const BIT_NE: u8 = 1 << 1;
/// East neighbor bit (`1 << 2`).
pub const BIT_E: u8 = 1 << 2;
/// South-East diagonal neighbor bit (`1 << 3`, active only when `BIT_S` and `BIT_E` are set).
pub const BIT_SE: u8 = 1 << 3;
/// South neighbor bit (`1 << 4`).
pub const BIT_S: u8 = 1 << 4;
/// South-West diagonal neighbor bit (`1 << 5`, active only when `BIT_S` and `BIT_W` are set).
pub const BIT_SW: u8 = 1 << 5;
/// West neighbor bit (`1 << 6`).
pub const BIT_W: u8 = 1 << 6;
/// North-West diagonal neighbor bit (`1 << 7`, active only when `BIT_N` and `BIT_W` are set).
pub const BIT_NW: u8 = 1 << 7;

/// Masks an 8-neighbor bitmask so diagonal corners are retained only when both adjacent cardinal
/// neighbors are also set (producing exactly 47 canonical states).
#[must_use]
pub const fn canonicalize_blob47_mask(raw_8bit: u8) -> u8 {
    let mut m = raw_8bit & (BIT_N | BIT_E | BIT_S | BIT_W);
    if (raw_8bit & BIT_NE) != 0 && (m & (BIT_N | BIT_E)) == (BIT_N | BIT_E) {
        m |= BIT_NE;
    }
    if (raw_8bit & BIT_SE) != 0 && (m & (BIT_S | BIT_E)) == (BIT_S | BIT_E) {
        m |= BIT_SE;
    }
    if (raw_8bit & BIT_SW) != 0 && (m & (BIT_S | BIT_W)) == (BIT_S | BIT_W) {
        m |= BIT_SW;
    }
    if (raw_8bit & BIT_NW) != 0 && (m & (BIT_N | BIT_W)) == (BIT_N | BIT_W) {
        m |= BIT_NW;
    }
    m
}

/// Compile-time table of all 47 canonical corner-gated 8-neighbor bitmasks in ascending order.
pub const BLOB47_CANONICAL_MASKS: [u8; 47] = {
    let mut masks = [0u8; 47];
    let mut count = 0usize;
    let mut raw = 0u16;
    while raw < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let b = raw as u8;
        if canonicalize_blob47_mask(b) == b {
            masks[count] = b;
            count += 1;
        }
        raw += 1;
    }
    assert!(count == 47);
    masks
};

const BLOB47_LUT: [u8; 256] = {
    let mut lut = [0u8; 256];
    let mut raw = 0u16;
    while raw < 256 {
        #[allow(clippy::cast_possible_truncation)]
        let c = canonicalize_blob47_mask(raw as u8);
        let mut idx = 0usize;
        while idx < 47 {
            if BLOB47_CANONICAL_MASKS[idx] == c {
                #[allow(clippy::cast_possible_truncation)]
                let idx_u8 = idx as u8;
                lut[raw as usize] = idx_u8;
                break;
            }
            idx += 1;
        }
        raw += 1;
    }
    lut
};

/// Maps any 8-bit neighbor bitmask (`BIT_N | BIT_NE | ... | BIT_NW`) to its canonical `0..47`
/// 47-blob auto-tile index in `O(1)`.
#[must_use]
pub const fn blob47_index_from_neighbors(raw_8bit: u8) -> u8 {
    BLOB47_LUT[raw_8bit as usize]
}

/// Packs 4 cardinal neighbor booleans `(north, east, south, west)` into a `0..16` Wang edge index.
#[must_use]
pub const fn cardinal16_index_from_neighbors(
    north: bool,
    east: bool,
    south: bool,
    west: bool,
) -> u8 {
    (north as u8) | ((east as u8) << 1) | ((south as u8) << 2) | ((west as u8) << 3)
}

/// Auto-tiling rule resolution mode for [`AutoTileRuleSet2d`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AutoTileMode2d {
    /// 4-neighbor cardinal bitmask (`16` variants: `N=1, E=2, S=4, W=8`).
    Cardinal16,
    /// 8-neighbor corner-aware blob bitmask (`47` canonical variants via [`blob47_index_from_neighbors`]).
    Blob47,
}

/// Maps a logical terrain ID (`terrain_id > 0`) to resolved 1-based tileset IDs via 16-edge or
/// 47-blob auto-tiling rules.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AutoTileRuleSet2d {
    /// Logical terrain ID in the authored terrain grid (`1..`).
    pub terrain_id: u16,
    /// Resolution mode (`Cardinal16` or `Blob47`).
    pub mode: AutoTileMode2d,
    /// Base 1-based tileset ID added to the canonical variant index (`0..16` or `0..47`) when
    /// `variant_tiles` is empty or shorter than the variant index.
    pub base_tile_id: u16,
    /// Optional explicit lookup table mapping canonical variant index -> 1-based packed tile ID
    /// (may include `TILE_FLIP_X` / `TILE_FLIP_Y`).
    pub variant_tiles: Vec<u16>,
    /// Whether cells outside chunk boundaries are treated as matching neighbors (seamless chunk borders).
    pub out_of_bounds_connects: bool,
}

impl AutoTileRuleSet2d {
    /// Creates a sequential 16-tile cardinal rule set starting at 1-based `base_tile_id`.
    #[must_use]
    pub fn cardinal16_sequential(terrain_id: u16, base_tile_id: u16) -> Self {
        Self {
            terrain_id,
            mode: AutoTileMode2d::Cardinal16,
            base_tile_id: base_tile_id.max(1),
            variant_tiles: Vec::new(),
            out_of_bounds_connects: false,
        }
    }

    /// Creates a sequential 47-tile blob rule set starting at 1-based `base_tile_id`.
    #[must_use]
    pub fn blob47_sequential(terrain_id: u16, base_tile_id: u16) -> Self {
        Self {
            terrain_id,
            mode: AutoTileMode2d::Blob47,
            base_tile_id: base_tile_id.max(1),
            variant_tiles: Vec::new(),
            out_of_bounds_connects: false,
        }
    }

    /// Resolves the packed tile ID for an 8-bit neighbor bitmask.
    #[must_use]
    pub fn resolve_mask(&self, raw_8bit: u8) -> u16 {
        let variant = match self.mode {
            AutoTileMode2d::Cardinal16 => cardinal16_index_from_neighbors(
                (raw_8bit & BIT_N) != 0,
                (raw_8bit & BIT_E) != 0,
                (raw_8bit & BIT_S) != 0,
                (raw_8bit & BIT_W) != 0,
            ),
            AutoTileMode2d::Blob47 => blob47_index_from_neighbors(raw_8bit),
        };
        let idx = usize::from(variant);
        if let Some(&mapped) = self.variant_tiles.get(idx) {
            mapped
        } else {
            self.base_tile_id.saturating_add(u16::from(variant)) & TILE_ID_MASK
        }
    }
}

/// Deterministic `u64` fixed-tick tile animation rule mapping a base 1-based tile ID to cycling frames.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnimatedTileRule2d {
    /// Base 1-based tile ID stored in [`TilemapChunk2d::tiles`] that triggers this animation.
    pub base_tile_id: u16,
    /// Ordered sequence of `(tile_id, duration_ticks)` frames (`duration_ticks` clamped `>= 1`).
    pub frames: Vec<(u16, u64)>,
}

impl AnimatedTileRule2d {
    /// Creates a uniform-duration animated tile rule cycling `frame_tile_ids` every `ticks_per_frame`.
    #[must_use]
    pub fn uniform(base_tile_id: u16, frame_tile_ids: &[u16], ticks_per_frame: u64) -> Self {
        let dur = ticks_per_frame.max(1);
        Self {
            base_tile_id: base_tile_id & TILE_ID_MASK,
            frames: frame_tile_ids
                .iter()
                .map(|&id| (id & TILE_ID_MASK, dur))
                .collect(),
        }
    }

    /// Resolves the active 1-based tile ID at deterministic simulation tick `tick` (pointer-width clean).
    #[must_use]
    pub fn resolve_tile_id(&self, tick: u64) -> u16 {
        if self.frames.is_empty() {
            return self.base_tile_id;
        }
        let mut total = 0u64;
        for &(_, dur) in &self.frames {
            total = total.saturating_add(dur.max(1));
        }
        if total == 0 {
            return self.base_tile_id;
        }
        let mut phase = tick % total;
        for &(tile_id, dur) in &self.frames {
            let d = dur.max(1);
            if phase < d {
                return tile_id;
            }
            phase -= d;
        }
        self.frames[0].0
    }
}

/// Whole fixed simulation ticks per animation/palette step for `fps` at `fixed_hz`
/// (`engine_tilemap::anim::whole_ticks_per_frame` parity, hardened against non-finite / `<= 0` inputs).
#[must_use]
pub fn whole_ticks_per_frame_2d(fps: f32, fixed_hz: f32) -> u32 {
    let hz = if fixed_hz.is_finite() && fixed_hz > 0.0 {
        f64::from(fixed_hz)
    } else {
        60.0
    };
    if !(fps.is_finite() && fps > 0.0) {
        return 1;
    }
    let raw = (hz / f64::from(fps) + 1e-4).round();
    if !raw.is_finite() || raw <= 1.0 {
        1
    } else if raw >= f64::from(u32::MAX) {
        u32::MAX
    } else {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            raw as u32
        }
    }
}

/// Deterministic `u64` fixed-tick palette-strip row cycler for indexed tile layers and sprites
/// (`engine_tilemap::TilePaletteCycle` parity).
///
/// Cycles rows `first_row .. first_row + row_count` of a [`crate::PaletteStrip2d`] on whole fixed
/// ticks. Because `palette_row` is an instanced per-quad attribute on [`IndexedSprite2d`], cycling
/// requires **zero texture re-uploads** and coalesces into a single instanced draw call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TilePaletteCycle2d {
    /// First row shown (and the row held when `animate_palettes == false` / `reduced_motion`).
    pub first_row: u32,
    /// Number of consecutive palette rows in the cycle.
    pub row_count: u32,
    /// Palette rows advanced per second (`<= 0.0` or non-finite freezes at `first_row`).
    pub fps: f32,
}

impl TilePaletteCycle2d {
    /// Creates a deterministic fixed-tick palette row cycle.
    #[must_use]
    pub const fn new(first_row: u32, row_count: u32, fps: f32) -> Self {
        Self {
            first_row,
            row_count,
            fps,
        }
    }

    /// Active palette row at deterministic `u64` simulation `tick` (`first_row` when `fps <= 0`,
    /// non-finite `fps`, or `row_count < 2`).
    #[must_use]
    pub fn row_at(&self, tick: u64, fixed_hz: f32) -> u32 {
        if !(self.fps.is_finite() && self.fps > 0.0) || self.row_count < 2 {
            return self.first_row;
        }
        let per_row = u64::from(whole_ticks_per_frame_2d(self.fps, fixed_hz));
        let offset = u32::try_from((tick / per_row) % u64::from(self.row_count)).unwrap_or(0);
        self.first_row.saturating_add(offset)
    }

    /// Resolves the active palette row honoring global motion freeze (`animate_palettes == false`
    /// holds [`Self::first_row`], matching `ActiveLook::palette_cycle` / `reduced_motion`).
    #[must_use]
    pub fn resolve_row(&self, tick: u64, fixed_hz: f32, animate_palettes: bool) -> u32 {
        if animate_palettes {
            self.row_at(tick, fixed_hz)
        } else {
            self.first_row
        }
    }
}

/// Deterministic hash of a world tile cell `(cell_x, cell_y)` and per-layer `salt` for desyncing
/// animated tiles across large water/lava/foliage areas (`engine_tilemap::anim::tile_phase_hash` parity).
#[must_use]
pub fn tile_phase_hash_2d(cell_x: i32, cell_y: i32, salt: u32) -> u32 {
    #[allow(clippy::cast_sign_loss)]
    let cx = cell_x as u32;
    #[allow(clippy::cast_sign_loss)]
    let cy = cell_y as u32;
    let mut h = cx.wrapping_mul(0x9E37_79B1)
        ^ cy.wrapping_mul(0x85EB_CA77)
        ^ salt.wrapping_mul(0xC2B2_AE3D);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2C1B_3C6D);
    h ^= h >> 12;
    h = h.wrapping_mul(0x297A_2D39);
    h ^= h >> 15;
    h
}

/// Configurable JSON key names for parsing LDtk / tileset `customData` animated-tile definitions
/// (`engine_tilemap::anim::TileAnimationSchema` parity).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TileAnimationSchema2d {
    /// Root JSON object key holding the animation (default `"anim"`).
    pub root_key: String,
    /// Array key holding frame tile IDs (default `"frames"`).
    pub frames_key: String,
    /// Number key holding frames per second `> 0` (default `"fps"`).
    pub fps_key: String,
    /// Optional boolean key disabling per-cell [`tile_phase_hash_2d`] desync (default `"sync"`).
    pub sync_key: String,
}

impl Default for TileAnimationSchema2d {
    fn default() -> Self {
        Self {
            root_key: "anim".to_owned(),
            frames_key: "frames".to_owned(),
            fps_key: "fps".to_owned(),
            sync_key: "sync".to_owned(),
        }
    }
}

/// Policy cap on animated tile sequence length parsed from untrusted JSON (`AGENTS.md` Rule #10).
pub const MAX_TILE_ANIM_FRAMES_2D: usize = 4096;

impl TileAnimationSchema2d {
    /// Parses a [`TileAnimation2d`] from a tileset `customData` JSON object string (ignoring
    /// unrelated sibling keys; returns `None` when missing, empty, over [`MAX_TILE_ANIM_FRAMES_2D`], or `fps <= 0`).
    #[must_use]
    pub fn parse(&self, custom_data: &str) -> Option<TileAnimation2d> {
        let value: Value = serde_json::from_str(custom_data).ok()?;
        let anim = value.get(&self.root_key)?;
        let raw_arr = anim.get(&self.frames_key)?.as_array()?;
        if raw_arr.is_empty() || raw_arr.len() > MAX_TILE_ANIM_FRAMES_2D {
            return None;
        }
        let frames: Vec<i32> = raw_arr
            .iter()
            .map(|v| v.as_i64().and_then(|i| i32::try_from(i).ok()))
            .collect::<Option<_>>()?;
        #[allow(clippy::cast_possible_truncation)]
        let fps = anim.get(&self.fps_key)?.as_f64()? as f32;
        if !(fps.is_finite() && fps > 0.0) {
            return None;
        }
        let sync = anim
            .get(&self.sync_key)
            .and_then(Value::as_bool)
            .unwrap_or(false);
        Some(TileAnimation2d { frames, fps, sync })
    }
}

/// Fixed-tick animated tile sequence with optional per-cell [`tile_phase_hash_2d`] phase desync
/// (`engine_tilemap::anim::TileAnimation` parity).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TileAnimation2d {
    /// Ordered frame tile IDs.
    pub frames: Vec<i32>,
    /// Playback rate in frames per second (`> 0`).
    pub fps: f32,
    /// When `true`, all placed copies step in lockstep; when `false`, each cell offsets by [`tile_phase_hash_2d`].
    pub sync: bool,
}

impl TileAnimation2d {
    /// Whole fixed ticks per frame at `fixed_hz`.
    #[must_use]
    pub fn ticks_per_frame(&self, fixed_hz: f32) -> u32 {
        whole_ticks_per_frame_2d(self.fps, fixed_hz)
    }

    /// Frame index (`0..self.frames.len()`) at fixed `tick`, offset by `phase_hash` unless `self.sync`.
    #[must_use]
    pub fn frame_at(&self, tick: u64, fixed_hz: f32, phase_hash: u32) -> usize {
        let n = u128::try_from(self.frames.len().max(1)).unwrap_or(1);
        let per_frame = u128::from(self.ticks_per_frame(fixed_hz).max(1));
        let cycle_ticks = (n * per_frame).max(1);
        let phase = if self.sync {
            0_u128
        } else {
            u128::from(phase_hash) % cycle_ticks
        };
        let pos = (u128::from(tick) + phase) % cycle_ticks;
        let idx = (pos / per_frame) % n;
        usize::try_from(idx).unwrap_or(0)
    }

    pub(crate) fn resolve_raw_tile_at_cell(
        &self,
        tick: u64,
        fixed_hz: f32,
        cell_x: i32,
        cell_y: i32,
        salt: u32,
    ) -> Option<u16> {
        if self.frames.is_empty() {
            return None;
        }
        let h = tile_phase_hash_2d(cell_x, cell_y, salt);
        let idx = self.frame_at(tick, fixed_hz, h);
        let raw = *self.frames.get(idx)?;
        let id = u16::try_from(raw).ok()?;
        ((id & TILE_ID_MASK) != 0).then_some(id)
    }

    /// Resolves the 1-based masked `u16` tile ID at `(cell_x, cell_y)` for `tick` (`None` if empty or `<= 0`).
    #[must_use]
    pub fn resolve_tile_id_at_cell(
        &self,
        tick: u64,
        fixed_hz: f32,
        cell_x: i32,
        cell_y: i32,
        salt: u32,
    ) -> Option<u16> {
        self.resolve_raw_tile_at_cell(tick, fixed_hz, cell_x, cell_y, salt)
            .map(|id| id & TILE_ID_MASK)
    }
}

/// Grid coordinate projection supported by [`TilemapChunk2d`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TileProjection2d {
    /// Standard top-down / side-scrolling rectangular tile grid.
    #[default]
    Orthogonal,
    /// Classic 2:1 isometric diamond projection (`x = (col - row) * w/2`, `y = (col + row) * h/2`).
    IsometricDiamond,
    /// Pointy-top odd-row offset hexagonal grid (`row_step = 0.75 * h`, odd rows shifted `+0.5 * w`).
    HexPointyTop,
    /// Flat-top odd-column offset hexagonal grid (`col_step = 0.75 * w`, odd cols shifted `+0.5 * h`).
    HexFlatTop,
}

/// Generates an `8×6` (48-slot) procedural RGBA8 tileset atlas visualizing all 47 canonical
/// [`AutoTileMode2d::Blob47`] masks (slots `0..47`) with crisp exterior borders, inner corner
/// notches, and interior fill for instant prototyping and live GPU verification.
#[must_use]
pub fn generate_blob47_tileset_rgba8(
    tile_px: u32,
    fill_rgba: [u8; 4],
    border_rgba: [u8; 4],
) -> (u32, u32, Vec<u8>) {
    let tp = tile_px.clamp(8, 64);
    let cols = 8u32;
    let rows = 6u32;
    let w = cols * tp;
    let h = rows * tp;
    let mut buf = vec![0u8; usize::try_from(u64::from(w) * u64::from(h) * 4).unwrap_or(0)];
    let bw = (tp / 5).max(2);

    for (variant, &mask) in BLOB47_CANONICAL_MASKS.iter().enumerate() {
        let v_u32 = u32::try_from(variant).unwrap_or(0);
        let ac = v_u32 % cols;
        let ar = v_u32 / cols;
        let has_n = (mask & BIT_N) != 0;
        let has_e = (mask & BIT_E) != 0;
        let has_s = (mask & BIT_S) != 0;
        let has_w = (mask & BIT_W) != 0;
        let has_ne = (mask & BIT_NE) != 0;
        let has_se = (mask & BIT_SE) != 0;
        let has_sw = (mask & BIT_SW) != 0;
        let has_nw = (mask & BIT_NW) != 0;

        for ly in 0..tp {
            for lx in 0..tp {
                let near_n = ly < bw;
                let near_s = ly >= tp - bw;
                let near_w = lx < bw;
                let near_e = lx >= tp - bw;
                let is_outer_edge = (!has_n && near_n)
                    || (!has_s && near_s)
                    || (!has_w && near_w)
                    || (!has_e && near_e);
                let is_inner_corner = (has_n && has_e && !has_ne && near_n && near_e)
                    || (has_s && has_e && !has_se && near_s && near_e)
                    || (has_s && has_w && !has_sw && near_s && near_w)
                    || (has_n && has_w && !has_nw && near_n && near_w);
                let px = if is_outer_edge || is_inner_corner {
                    border_rgba
                } else {
                    fill_rgba
                };
                let gx = ac * tp + lx;
                let gy = ar * tp + ly;
                if let Ok(off) = usize::try_from((u64::from(gy) * u64::from(w) + u64::from(gx)) * 4)
                    && off + 4 <= buf.len()
                {
                    buf[off..off + 4].copy_from_slice(&px);
                }
            }
        }
    }
    (w, h, buf)
}

/// A rectangular 2D tilemap chunk referencing a uniform grid tileset texture atlas.
#[derive(Debug, Clone, PartialEq)]
pub struct TilemapChunk2d {
    /// World-space top-left origin `(x, y)` in pixels (anchor of cell `(0, 0)`).
    pub origin_px: [f32; 2],
    /// Rendered tile width and height in world pixels.
    pub tile_size_px: [f32; 2],
    /// Number of tile columns in this chunk.
    pub cols: u32,
    /// Number of tile rows in this chunk.
    pub rows: u32,
    /// Number of tile columns in the bound tileset texture atlas (`>= 1`).
    pub tileset_cols: u32,
    /// Number of tile rows in the bound tileset texture atlas (`>= 1`).
    pub tileset_rows: u32,
    /// Logical texture slot for the tileset atlas.
    pub texture: TextureSlotHandle,
    /// Optional tangent-space normal map atlas matching `texture` for 2D bumped dynamic lighting.
    pub normal_texture: Option<TextureSlotHandle>,
    /// Render layer (default [`Layer2d::GROUND`]).
    pub layer: Layer2d,
    /// Blend pipeline (default [`BlendMode::Opaque`]).
    pub blend: BlendMode,
    /// Row-major packed tiles (`0` = empty; `1..` = 1-based atlas index | optional `TILE_FLIP_*`).
    pub tiles: Vec<u16>,
}

impl TilemapChunk2d {
    /// Creates an empty tilemap chunk of `cols x rows` cells initialized to `0`.
    #[must_use]
    pub fn new(
        origin_px: [f32; 2],
        tile_size_px: [f32; 2],
        cols: u32,
        rows: u32,
        tileset_cols: u32,
        tileset_rows: u32,
        texture: TextureSlotHandle,
    ) -> Self {
        let clamped_cols = cols.min(MAX_TILEMAP_CHUNK_DIM_2D);
        let clamped_rows = rows.min(MAX_TILEMAP_CHUNK_DIM_2D);
        let total = usize::try_from(u64::from(clamped_cols) * u64::from(clamped_rows)).unwrap_or(0);
        Self {
            origin_px,
            tile_size_px: [tile_size_px[0].max(1.0), tile_size_px[1].max(1.0)],
            cols: clamped_cols,
            rows: clamped_rows,
            tileset_cols: tileset_cols.max(1),
            tileset_rows: tileset_rows.max(1),
            texture,
            normal_texture: None,
            layer: Layer2d::GROUND,
            blend: BlendMode::Opaque,
            tiles: vec![0; total],
        }
    }

    /// Sets the raw tile cell at `(col, row)` (`0` = empty, `1..` = 1-based ID | optional flip bits).
    pub fn set_tile(&mut self, col: u32, row: u32, raw_tile: u16) {
        if col < self.cols
            && row < self.rows
            && let Ok(idx) = usize::try_from(u64::from(row) * u64::from(self.cols) + u64::from(col))
            && let Some(cell) = self.tiles.get_mut(idx)
        {
            *cell = raw_tile;
        }
    }

    /// Reads the raw tile cell at `(col, row)`, returning `0` when out of bounds.
    #[must_use]
    pub fn get_tile(&self, col: u32, row: u32) -> u16 {
        if col >= self.cols || row >= self.rows {
            return 0;
        }
        usize::try_from(u64::from(row) * u64::from(self.cols) + u64::from(col))
            .ok()
            .and_then(|idx| self.tiles.get(idx).copied())
            .unwrap_or(0)
    }

    /// Resolves a logical row-major `terrain_grid` (`cols * rows`, `0` = empty) into auto-tiled
    /// atlas indices using `rules` ([`AutoTileMode2d::Cardinal16`] and/or [`AutoTileMode2d::Blob47`]).
    ///
    /// Returns the number of non-empty tiles written.
    pub fn apply_auto_tile_rules(
        &mut self,
        terrain_grid: &[u16],
        rules: &[AutoTileRuleSet2d],
    ) -> u32 {
        let cols_u64 = u64::from(self.cols);
        let rows_u64 = u64::from(self.rows);
        let read_terrain = |c: i64, r: i64, default_oob: bool, target: u16| -> bool {
            if c < 0 || r < 0 {
                return default_oob;
            }
            let (Ok(cu), Ok(ru)) = (u64::try_from(c), u64::try_from(r)) else {
                return default_oob;
            };
            if cu >= cols_u64 || ru >= rows_u64 {
                return default_oob;
            }
            usize::try_from(ru * cols_u64 + cu)
                .ok()
                .and_then(|i| terrain_grid.get(i).copied())
                == Some(target)
        };

        let mut written = 0u32;
        for row in 0..self.rows {
            for col in 0..self.cols {
                let idx = usize::try_from(u64::from(row) * cols_u64 + u64::from(col)).unwrap_or(0);
                let tid = terrain_grid.get(idx).copied().unwrap_or(0);
                if tid == 0 {
                    self.set_tile(col, row, 0);
                    continue;
                }
                if let Some(rule) = rules.iter().find(|r| r.terrain_id == tid) {
                    let ci = i64::from(col);
                    let ri = i64::from(row);
                    let oob = rule.out_of_bounds_connects;
                    let mut mask = 0u8;
                    if read_terrain(ci, ri - 1, oob, tid) {
                        mask |= BIT_N;
                    }
                    if read_terrain(ci + 1, ri - 1, oob, tid) {
                        mask |= BIT_NE;
                    }
                    if read_terrain(ci + 1, ri, oob, tid) {
                        mask |= BIT_E;
                    }
                    if read_terrain(ci + 1, ri + 1, oob, tid) {
                        mask |= BIT_SE;
                    }
                    if read_terrain(ci, ri + 1, oob, tid) {
                        mask |= BIT_S;
                    }
                    if read_terrain(ci - 1, ri + 1, oob, tid) {
                        mask |= BIT_SW;
                    }
                    if read_terrain(ci - 1, ri, oob, tid) {
                        mask |= BIT_W;
                    }
                    if read_terrain(ci - 1, ri - 1, oob, tid) {
                        mask |= BIT_NW;
                    }
                    self.set_tile(col, row, rule.resolve_mask(mask));
                } else {
                    self.set_tile(col, row, tid & TILE_ID_MASK);
                }
                written = written.saturating_add(1);
            }
        }
        written
    }

    fn cell_to_world_px_f64(&self, col: u32, row: u32, projection: TileProjection2d) -> [f64; 2] {
        let ox = f64::from(self.origin_px[0]);
        let oy = f64::from(self.origin_px[1]);
        let tw = f64::from(self.tile_size_px[0]);
        let th = f64::from(self.tile_size_px[1]);
        let cf = f64::from(col);
        let rf = f64::from(row);
        match projection {
            TileProjection2d::Orthogonal => [ox + cf * tw, oy + rf * th],
            TileProjection2d::IsometricDiamond => {
                [ox + (cf - rf) * (tw * 0.5), oy + (cf + rf) * (th * 0.5)]
            }
            TileProjection2d::HexPointyTop => {
                let row_shift = if (row & 1) != 0 { tw * 0.5 } else { 0.0 };
                [ox + cf * tw + row_shift, oy + rf * (th * 0.75)]
            }
            TileProjection2d::HexFlatTop => {
                let col_shift = if (col & 1) != 0 { th * 0.5 } else { 0.0 };
                [ox + cf * (tw * 0.75), oy + rf * th + col_shift]
            }
        }
    }

    /// Computes the world-space top-left sprite position `[x, y]` of cell `(col, row)` under `projection`.
    #[must_use]
    pub fn cell_to_world_px(&self, col: u32, row: u32, projection: TileProjection2d) -> [f32; 2] {
        let [x, y] = self.cell_to_world_px_f64(col, row, projection);
        #[allow(clippy::cast_possible_truncation)]
        [
            x.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
            y.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
        ]
    }

    /// Computes the world-space center `[cx, cy]` of cell `(col, row)` under `projection`.
    #[must_use]
    pub fn cell_center_world_px(
        &self,
        col: u32,
        row: u32,
        projection: TileProjection2d,
    ) -> [f32; 2] {
        let tl = self.cell_to_world_px_f64(col, row, projection);
        #[allow(clippy::cast_possible_truncation)]
        [
            (tl[0] + f64::from(self.tile_size_px[0]) * 0.5)
                .clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
            (tl[1] + f64::from(self.tile_size_px[1]) * 0.5)
                .clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32,
        ]
    }

    /// Exact inverse pick from world pixel `world_px` to cell `(col, row)` under `projection`
    /// (`None` if outside chunk bounds).
    #[must_use]
    pub fn world_to_cell(
        &self,
        world_px: [f32; 2],
        projection: TileProjection2d,
    ) -> Option<(u32, u32)> {
        if self.cols == 0 || self.rows == 0 {
            return None;
        }
        let tw = f64::from(self.tile_size_px[0].max(1.0));
        let th = f64::from(self.tile_size_px[1].max(1.0));
        let dx = f64::from(world_px[0]) - f64::from(self.origin_px[0]);
        let dy = f64::from(world_px[1]) - f64::from(self.origin_px[1]);
        if !tw.is_finite() || !th.is_finite() || !dx.is_finite() || !dy.is_finite() {
            return None;
        }
        let max_coord = f64::from(u32::MAX) + 4.0;
        if (dx / tw).abs() > max_coord || (dy / th).abs() > max_coord {
            return None;
        }

        let (ci, ri): (i64, i64) = match projection {
            TileProjection2d::Orthogonal => {
                // Bounded to +/- (u32::MAX + 4.0) before cast.
                #[allow(clippy::cast_possible_truncation)]
                let c = (dx / tw).floor() as i64;
                #[allow(clippy::cast_possible_truncation)]
                let r = (dy / th).floor() as i64;
                (c, r)
            }
            TileProjection2d::IsometricDiamond => {
                // Cell (c, r) center is at ((c - r) * tw/2 + tw/2, (c + r) * th/2 + th/2).
                let cx = (dx - tw * 0.5) / (tw * 0.5);
                let cy = (dy - th * 0.5) / (th * 0.5);
                let cf = 0.5 * (cx + cy);
                let rf = 0.5 * (cy - cx);
                // Bounded to +/- 2*(u32::MAX + 4.0) before cast.
                #[allow(clippy::cast_possible_truncation)]
                let c = cf.round() as i64;
                #[allow(clippy::cast_possible_truncation)]
                let r = rf.round() as i64;
                (c, r)
            }
            TileProjection2d::HexPointyTop => {
                // Nearest cell center search around approximate offset row/col (exact Voronoi hex!).
                #[allow(clippy::cast_possible_truncation)]
                let approx_r = ((dy - th * 0.5) / (th * 0.75)).round() as i64;
                let mut best: Option<(i64, i64, f64)> = None;
                for r in approx_r.saturating_sub(1)..=approx_r.saturating_add(1) {
                    let shift = if (r & 1) != 0 { tw * 0.5 } else { 0.0 };
                    #[allow(clippy::cast_possible_truncation)]
                    let approx_c = ((dx - tw * 0.5 - shift) / tw).round() as i64;
                    for c in approx_c.saturating_sub(1)..=approx_c.saturating_add(1) {
                        #[allow(clippy::cast_precision_loss)]
                        let ccx = (c as f64) * tw + shift + tw * 0.5;
                        #[allow(clippy::cast_precision_loss)]
                        let ccy = (r as f64) * (th * 0.75) + th * 0.5;
                        let ex = (dx - ccx) / tw;
                        let ey = (dy - ccy) / th;
                        let d2 = ex * ex + (4.0 / 3.0) * ey * ey;
                        if best.is_none_or(|(_, _, bd)| d2 < bd) {
                            best = Some((c, r, d2));
                        }
                    }
                }
                let (c, r, _) = best?;
                (c, r)
            }
            TileProjection2d::HexFlatTop => {
                #[allow(clippy::cast_possible_truncation)]
                let approx_c = ((dx - tw * 0.5) / (tw * 0.75)).round() as i64;
                let mut best: Option<(i64, i64, f64)> = None;
                for c in approx_c.saturating_sub(1)..=approx_c.saturating_add(1) {
                    let shift = if (c & 1) != 0 { th * 0.5 } else { 0.0 };
                    #[allow(clippy::cast_possible_truncation)]
                    let approx_r = ((dy - th * 0.5 - shift) / th).round() as i64;
                    for r in approx_r.saturating_sub(1)..=approx_r.saturating_add(1) {
                        #[allow(clippy::cast_precision_loss)]
                        let ccx = (c as f64) * (tw * 0.75) + tw * 0.5;
                        #[allow(clippy::cast_precision_loss)]
                        let ccy = (r as f64) * th + shift + th * 0.5;
                        let ex = (dx - ccx) / tw;
                        let ey = (dy - ccy) / th;
                        let d2 = (4.0 / 3.0) * ex * ex + ey * ey;
                        if best.is_none_or(|(_, _, bd)| d2 < bd) {
                            best = Some((c, r, d2));
                        }
                    }
                }
                let (c, r, _) = best?;
                (c, r)
            }
        };

        if ci < 0 || ri < 0 {
            return None;
        }
        let cu = u32::try_from(ci).ok()?;
        let ru = u32::try_from(ri).ok()?;
        (cu < self.cols && ru < self.rows).then_some((cu, ru))
    }

    fn camera_view_bounds_f64(camera: &Camera2d) -> (f64, f64, f64, f64) {
        let w = f64::from(camera.viewport_px[0].max(1));
        let h = f64::from(camera.viewport_px[1].max(1));
        let cx = if camera.center[0].is_finite() {
            f64::from(camera.center[0]).clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        let cy = if camera.center[1].is_finite() {
            f64::from(camera.center[1]).clamp(-1.0e30, 1.0e30)
        } else {
            0.0
        };
        let raw_x = cx - w * 0.5;
        let raw_y = cy - h * 0.5;
        let (min_x, min_y) = if camera.snap_to_texels {
            (raw_x.floor(), raw_y.floor())
        } else {
            (raw_x, raw_y)
        };
        (min_x, min_y, min_x + w, min_y + h)
    }

    fn visible_cell_bounds(&self, camera: &Camera2d) -> Option<(u32, u32, u32, u32)> {
        if self.cols == 0
            || self.rows == 0
            || !self.origin_px[0].is_finite()
            || !self.origin_px[1].is_finite()
            || !self.tile_size_px[0].is_finite()
            || !self.tile_size_px[1].is_finite()
            || self.tile_size_px[0] <= 0.0
            || self.tile_size_px[1] <= 0.0
        {
            return None;
        }
        let (view_min_x, view_min_y, view_max_x, view_max_y) = Self::camera_view_bounds_f64(camera);

        let ox = f64::from(self.origin_px[0]);
        let oy = f64::from(self.origin_px[1]);
        let tw = f64::from(self.tile_size_px[0]).max(1e-6);
        let th = f64::from(self.tile_size_px[1]).max(1e-6);
        let c_start_i = ((view_min_x - ox) / tw).floor();
        let c_end_i = ((view_max_x - ox) / tw).ceil();
        let r_start_i = ((view_min_y - oy) / th).floor();
        let r_end_i = ((view_max_y - oy) / th).ceil();

        let max_cols_f = f64::from(self.cols);
        let max_rows_f = f64::from(self.rows);

        if c_end_i <= 0.0 || r_end_i <= 0.0 || c_start_i >= max_cols_f || r_start_i >= max_rows_f {
            return None;
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let c0 = (c_start_i.clamp(0.0, max_cols_f) as u32).min(self.cols);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let c1 = (c_end_i.clamp(0.0, max_cols_f) as u32).min(self.cols);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let r0 = (r_start_i.clamp(0.0, max_rows_f) as u32).min(self.rows);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let r1 = (r_end_i.clamp(0.0, max_rows_f) as u32).min(self.rows);
        if c0 >= c1 || r0 >= r1 {
            return None;
        }
        Some((c0, c1, r0, r1))
    }

    /// Emits frustum-culled [`Sprite2d`] instances for every non-empty orthogonal tile intersecting `camera`.
    ///
    /// Returns the number of sprites appended to `out`.
    pub fn emit_visible_sprites(&self, camera: &Camera2d, out: &mut Vec<Sprite2d>) -> u32 {
        self.emit_visible_sprites_projected(TileProjection2d::Orthogonal, camera, &[], 0, out)
    }

    /// Emits frustum-culled orthogonal [`Sprite2d`] instances with deterministic `u64` fixed-tick
    /// tile animations (`anim_rules`, evaluated at `tick`).
    pub fn emit_visible_sprites_animated(
        &self,
        camera: &Camera2d,
        anim_rules: &[AnimatedTileRule2d],
        tick: u64,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        self.emit_visible_sprites_projected(
            TileProjection2d::Orthogonal,
            camera,
            anim_rules,
            tick,
            out,
        )
    }

    /// Emits frustum-culled [`Sprite2d`] instances under `projection` (`Orthogonal`,
    /// `IsometricDiamond`, `HexPointyTop`, or `HexFlatTop`) with optional deterministic `u64`
    /// animated tiles (`anim_rules` evaluated at `tick`).
    pub fn emit_visible_sprites_projected(
        &self,
        projection: TileProjection2d,
        camera: &Camera2d,
        anim_rules: &[AnimatedTileRule2d],
        tick: u64,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        if self.cols == 0
            || self.rows == 0
            || !self.origin_px[0].is_finite()
            || !self.origin_px[1].is_finite()
            || !self.tile_size_px[0].is_finite()
            || !self.tile_size_px[1].is_finite()
            || self.tile_size_px[0] <= 0.0
            || self.tile_size_px[1] <= 0.0
        {
            return 0;
        }
        let (view_min_x, view_min_y, view_max_x, view_max_y) = Self::camera_view_bounds_f64(camera);

        let (c0, c1, r0, r1) = if matches!(projection, TileProjection2d::Orthogonal) {
            let Some(bounds) = self.visible_cell_bounds(camera) else {
                return 0;
            };
            bounds
        } else {
            (0, self.cols, 0, self.rows)
        };

        let tw = self.tile_size_px[0];
        let th = self.tile_size_px[1];
        let tw_f64 = f64::from(tw);
        let th_f64 = f64::from(th);
        let ts_cols = self.tileset_cols.max(1);
        let ts_rows = self.tileset_rows.max(1);
        #[allow(clippy::cast_precision_loss)]
        let inv_atlas_w = 1.0 / (ts_cols as f32);
        #[allow(clippy::cast_precision_loss)]
        let inv_atlas_h = 1.0 / (ts_rows as f32);
        let mut emitted = 0u32;

        for row in r0..r1 {
            for col in c0..c1 {
                let raw = self.get_tile(col, row);
                let base_id = raw & TILE_ID_MASK;
                if base_id == 0 {
                    continue;
                }
                let [px_f64, py_f64] = self.cell_to_world_px_f64(col, row, projection);
                if !px_f64.is_finite()
                    || !py_f64.is_finite()
                    || px_f64 + tw_f64 <= view_min_x
                    || px_f64 >= view_max_x
                    || py_f64 + th_f64 <= view_min_y
                    || py_f64 >= view_max_y
                {
                    continue;
                }
                let [px, py] = self.cell_to_world_px(col, row, projection);
                let resolved_raw = anim_rules
                    .iter()
                    .find(|r| (r.base_tile_id & TILE_ID_MASK) == base_id)
                    .map_or(base_id, |r| r.resolve_tile_id(tick));
                let resolved_id = resolved_raw & TILE_ID_MASK;
                if resolved_id == 0 {
                    continue;
                }
                let zero_idx = u32::from(resolved_id - 1);
                let atlas_col = zero_idx % ts_cols;
                let atlas_row = (zero_idx / ts_cols) % ts_rows;
                #[allow(clippy::cast_precision_loss)]
                let u0 = (atlas_col as f32) * inv_atlas_w;
                #[allow(clippy::cast_precision_loss)]
                let v0 = (atlas_row as f32) * inv_atlas_h;
                let u1 = u0 + inv_atlas_w;
                let v1 = v0 + inv_atlas_h;

                let mut sp = Sprite2d::new(self.texture, [px, py], [tw, th]);
                sp.uv_rect = [u0, v0, u1, v1];
                sp.flip_x = ((raw ^ resolved_raw) & TILE_FLIP_X) != 0;
                sp.flip_y = ((raw ^ resolved_raw) & TILE_FLIP_Y) != 0;
                sp.normal_texture = self.normal_texture;
                sp.layer = self.layer;
                sp.blend = self.blend;
                sp.sort_y = py + th;
                sp.stable_id = (u64::from(row) << 32) | u64::from(col);
                out.push(sp);
                emitted = emitted.saturating_add(1);
            }
        }
        emitted
    }

    /// Emits frustum-culled orthogonal GPU-indexed [`IndexedSprite2d`] tiles with optional
    /// deterministic `u64` [`TilePaletteCycle2d`] palette-row stepping (`zero` texture uploads,
    /// single instanced draw batch across multiple cycled chunks sharing `(index_texture, palette)`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_visible_indexed_sprites_cycled(
        &self,
        camera: &Camera2d,
        index_texture: IndexTextureHandle2d,
        palette: PaletteTextureHandle2d,
        cycle: Option<TilePaletteCycle2d>,
        default_palette_row: u16,
        anim_rules: &[AnimatedTileRule2d],
        tick: u64,
        fixed_hz: f32,
        animate_palettes: bool,
        out: &mut Vec<IndexedSprite2d>,
    ) -> u32 {
        self.emit_visible_indexed_sprites_projected(
            TileProjection2d::Orthogonal,
            camera,
            index_texture,
            palette,
            cycle,
            default_palette_row,
            anim_rules,
            tick,
            fixed_hz,
            animate_palettes,
            out,
        )
    }

    /// Emits frustum-culled GPU-indexed [`IndexedSprite2d`] tiles under `projection` with optional
    /// deterministic `u64` [`TilePaletteCycle2d`] and [`AnimatedTileRule2d`] evaluation.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_visible_indexed_sprites_projected(
        &self,
        projection: TileProjection2d,
        camera: &Camera2d,
        index_texture: IndexTextureHandle2d,
        palette: PaletteTextureHandle2d,
        cycle: Option<TilePaletteCycle2d>,
        default_palette_row: u16,
        anim_rules: &[AnimatedTileRule2d],
        tick: u64,
        fixed_hz: f32,
        animate_palettes: bool,
        out: &mut Vec<IndexedSprite2d>,
    ) -> u32 {
        if self.cols == 0
            || self.rows == 0
            || !self.origin_px[0].is_finite()
            || !self.origin_px[1].is_finite()
            || !self.tile_size_px[0].is_finite()
            || !self.tile_size_px[1].is_finite()
            || self.tile_size_px[0] <= 0.0
            || self.tile_size_px[1] <= 0.0
        {
            return 0;
        }
        let (view_min_x, view_min_y, view_max_x, view_max_y) = Self::camera_view_bounds_f64(camera);

        let (c0, c1, r0, r1) = if matches!(projection, TileProjection2d::Orthogonal) {
            let Some(bounds) = self.visible_cell_bounds(camera) else {
                return 0;
            };
            bounds
        } else {
            (0, self.cols, 0, self.rows)
        };

        let resolved_row = cycle.map_or(default_palette_row, |c| {
            let r = c.resolve_row(tick, fixed_hz, animate_palettes);
            u16::try_from(r.min(u32::from(u16::MAX))).unwrap_or(u16::MAX)
        });

        let tw = self.tile_size_px[0];
        let th = self.tile_size_px[1];
        let tw_f64 = f64::from(tw);
        let th_f64 = f64::from(th);
        let ts_cols = self.tileset_cols.max(1);
        let ts_rows = self.tileset_rows.max(1);
        #[allow(clippy::cast_precision_loss)]
        let inv_atlas_w = 1.0 / (ts_cols as f32);
        #[allow(clippy::cast_precision_loss)]
        let inv_atlas_h = 1.0 / (ts_rows as f32);
        let mut emitted = 0u32;

        for row in r0..r1 {
            for col in c0..c1 {
                let raw = self.get_tile(col, row);
                let base_id = raw & TILE_ID_MASK;
                if base_id == 0 {
                    continue;
                }
                let [px_f64, py_f64] = self.cell_to_world_px_f64(col, row, projection);
                if !px_f64.is_finite()
                    || !py_f64.is_finite()
                    || px_f64 + tw_f64 <= view_min_x
                    || px_f64 >= view_max_x
                    || py_f64 + th_f64 <= view_min_y
                    || py_f64 >= view_max_y
                {
                    continue;
                }
                let [px, py] = self.cell_to_world_px(col, row, projection);
                let resolved_raw = anim_rules
                    .iter()
                    .find(|r| (r.base_tile_id & TILE_ID_MASK) == base_id)
                    .map_or(base_id, |r| r.resolve_tile_id(tick));
                let resolved_id = resolved_raw & TILE_ID_MASK;
                if resolved_id == 0 {
                    continue;
                }
                let zero_idx = u32::from(resolved_id - 1);
                let atlas_col = zero_idx % ts_cols;
                let atlas_row = (zero_idx / ts_cols) % ts_rows;
                #[allow(clippy::cast_precision_loss)]
                let u0 = (atlas_col as f32) * inv_atlas_w;
                #[allow(clippy::cast_precision_loss)]
                let v0 = (atlas_row as f32) * inv_atlas_h;
                let u1 = u0 + inv_atlas_w;
                let v1 = v0 + inv_atlas_h;

                let mut sp =
                    IndexedSprite2d::new(index_texture, palette, resolved_row, [px, py], [tw, th]);
                sp.uv_rect = [u0, v0, u1, v1];
                sp.flip_x = ((raw ^ resolved_raw) & TILE_FLIP_X) != 0;
                sp.flip_y = ((raw ^ resolved_raw) & TILE_FLIP_Y) != 0;
                sp.layer = self.layer;
                sp.blend = self.blend;
                sp.sort_y = py + th;
                sp.stable_id = (u64::from(row) << 32) | u64::from(col);
                out.push(sp);
                emitted = emitted.saturating_add(1);
            }
        }
        emitted
    }

    /// Emits frustum-culled orthogonal [`Sprite2d`] tiles evaluating `(base_tile_id, TileAnimation2d)`
    /// rules with deterministic per-cell [`tile_phase_hash_2d`] phase desync (`cell_origin + (col, row)`, `salt`).
    #[allow(clippy::too_many_arguments)]
    pub fn emit_visible_sprites_hashed(
        &self,
        camera: &Camera2d,
        cell_origin: [i32; 2],
        salt: u32,
        hashed_anims: &[(u16, TileAnimation2d)],
        tick: u64,
        fixed_hz: f32,
        out: &mut Vec<Sprite2d>,
    ) -> u32 {
        let Some((c0, c1, r0, r1)) = self.visible_cell_bounds(camera) else {
            return 0;
        };
        let (view_min_x, view_min_y, view_max_x, view_max_y) = Self::camera_view_bounds_f64(camera);

        let tw = self.tile_size_px[0];
        let th = self.tile_size_px[1];
        let tw_f64 = f64::from(tw);
        let th_f64 = f64::from(th);
        let ts_cols = self.tileset_cols.max(1);
        let ts_rows = self.tileset_rows.max(1);
        #[allow(clippy::cast_precision_loss)]
        let inv_atlas_w = 1.0 / (ts_cols as f32);
        #[allow(clippy::cast_precision_loss)]
        let inv_atlas_h = 1.0 / (ts_rows as f32);
        let mut emitted = 0u32;

        for row in r0..r1 {
            let row_i = i32::try_from(row).unwrap_or(i32::MAX);
            let cy = cell_origin[1].saturating_add(row_i);
            for col in c0..c1 {
                let raw = self.get_tile(col, row);
                let base_id = raw & TILE_ID_MASK;
                if base_id == 0 {
                    continue;
                }
                let [px_f64, py_f64] =
                    self.cell_to_world_px_f64(col, row, TileProjection2d::Orthogonal);
                if !px_f64.is_finite()
                    || !py_f64.is_finite()
                    || px_f64 + tw_f64 <= view_min_x
                    || px_f64 >= view_max_x
                    || py_f64 + th_f64 <= view_min_y
                    || py_f64 >= view_max_y
                {
                    continue;
                }
                let [px, py] = self.cell_to_world_px(col, row, TileProjection2d::Orthogonal);
                let col_i = i32::try_from(col).unwrap_or(i32::MAX);
                let cx = cell_origin[0].saturating_add(col_i);
                let resolved_raw = hashed_anims
                    .iter()
                    .find(|(bid, _)| (*bid & TILE_ID_MASK) == base_id)
                    .and_then(|(_, anim)| {
                        anim.resolve_raw_tile_at_cell(tick, fixed_hz, cx, cy, salt)
                    })
                    .unwrap_or(base_id);
                let resolved_id = resolved_raw & TILE_ID_MASK;
                if resolved_id == 0 {
                    continue;
                }
                let zero_idx = u32::from(resolved_id - 1);
                let atlas_col = zero_idx % ts_cols;
                let atlas_row = (zero_idx / ts_cols) % ts_rows;
                #[allow(clippy::cast_precision_loss)]
                let u0 = (atlas_col as f32) * inv_atlas_w;
                #[allow(clippy::cast_precision_loss)]
                let v0 = (atlas_row as f32) * inv_atlas_h;

                let mut sp = Sprite2d::new(self.texture, [px, py], [tw, th]);
                sp.uv_rect = [u0, v0, u0 + inv_atlas_w, v0 + inv_atlas_h];
                sp.flip_x = ((raw ^ resolved_raw) & TILE_FLIP_X) != 0;
                sp.flip_y = ((raw ^ resolved_raw) & TILE_FLIP_Y) != 0;
                sp.normal_texture = self.normal_texture;
                sp.layer = self.layer;
                sp.blend = self.blend;
                sp.sort_y = py + th;
                sp.stable_id = (u64::from(row) << 32) | u64::from(col);
                out.push(sp);
                emitted = emitted.saturating_add(1);
            }
        }
        emitted
    }

    /// Extracts exposed exterior wall [`ShadowSegment2d`]s in camera-local scene pixels for solid
    /// tiles (skipping shared interior edges between adjacent solid tiles).
    #[must_use]
    pub fn extract_wall_occluders<F>(&self, camera: &Camera2d, is_solid: F) -> Vec<ShadowSegment2d>
    where
        F: Fn(u16) -> bool,
    {
        let Some((c0, c1, r0, r1)) = self.visible_cell_bounds(camera) else {
            return Vec::new();
        };
        let vw_half = f64::from(camera.viewport_px[0].max(1)) * 0.5;
        let vh_half = f64::from(camera.viewport_px[1].max(1)) * 0.5;
        let cx = if camera.center[0].is_finite() {
            f64::from(camera.center[0])
        } else {
            0.0
        };
        let cy = if camera.center[1].is_finite() {
            f64::from(camera.center[1])
        } else {
            0.0
        };
        let raw_cam_x0 = cx - vw_half;
        let raw_cam_y0 = cy - vh_half;
        let (cam_x0, cam_y0) = if camera.snap_to_texels {
            (raw_cam_x0.floor(), raw_cam_y0.floor())
        } else {
            (raw_cam_x0, raw_cam_y0)
        };
        let orig_x = f64::from(self.origin_px[0]);
        let orig_y = f64::from(self.origin_px[1]);
        let tw_d = f64::from(self.tile_size_px[0]);
        let th_d = f64::from(self.tile_size_px[1]);

        let cell_solid = |col: i64, row: i64| -> bool {
            if col < 0 || row < 0 {
                return false;
            }
            let (Ok(cu), Ok(ru)) = (u32::try_from(col), u32::try_from(row)) else {
                return false;
            };
            let id = self.get_tile(cu, ru) & TILE_ID_MASK;
            id != 0 && is_solid(id)
        };

        let clamp_f32 = |v: f64| -> f32 {
            #[allow(clippy::cast_possible_truncation)]
            {
                v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
            }
        };

        let mut segs = Vec::new();
        for row in r0..r1 {
            for col in c0..c1 {
                let ci = i64::from(col);
                let ri = i64::from(row);
                if !cell_solid(ci, ri) {
                    continue;
                }
                let x0_d = (orig_x + f64::from(col) * tw_d) - cam_x0;
                let y0_d = (orig_y + f64::from(row) * th_d) - cam_y0;
                let x0 = clamp_f32(x0_d);
                let y0 = clamp_f32(y0_d);
                let x1 = clamp_f32(x0_d + tw_d);
                let y1 = clamp_f32(y0_d + th_d);
                if !cell_solid(ci, ri - 1) {
                    segs.push(ShadowSegment2d::new([x0, y0], [x1, y0]));
                }
                if !cell_solid(ci + 1, ri) {
                    segs.push(ShadowSegment2d::new([x1, y0], [x1, y1]));
                }
                if !cell_solid(ci, ri + 1) {
                    segs.push(ShadowSegment2d::new([x1, y1], [x0, y1]));
                }
                if !cell_solid(ci - 1, ri) {
                    segs.push(ShadowSegment2d::new([x0, y1], [x0, y0]));
                }
            }
        }
        segs
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tilemap_chunk_culls_offscreen_tiles_computes_atlas_uvs_and_extracts_exposed_occluders() {
        let mut chunk = TilemapChunk2d::new(
            [0.0, 0.0],
            [16.0, 16.0],
            20,
            10,
            2,
            2,
            TextureSlotHandle::invalid(),
        );
        chunk.set_tile(1, 1, 2 | TILE_FLIP_X);
        chunk.set_tile(3, 2, 4);
        chunk.set_tile(4, 2, 4);
        chunk.set_tile(18, 8, 1);

        let cam = Camera2d {
            center: [80.0, 45.0],
            viewport_px: [160, 90],
            snap_to_texels: true,
        };
        let mut sprites = Vec::new();
        let count = chunk.emit_visible_sprites(&cam, &mut sprites);
        assert_eq!(count, 3, "offscreen tile (18, 8) must be frustum-culled");
        assert_eq!(sprites[0].pos_px, [16.0, 16.0]);
        assert_eq!(sprites[0].uv_rect, [0.5, 0.0, 1.0, 0.5]);
        assert!(sprites[0].flip_x);
        assert!(!sprites[0].flip_y);

        let occluders = chunk.extract_wall_occluders(&cam, |id| id == 4);
        assert_eq!(
            occluders.len(),
            6,
            "two adjacent solid wall tiles share 1 internal edge -> exactly 6 exposed shadow segments"
        );
    }

    #[test]
    fn blob47_cardinal16_animated_tiles_and_isometric_hex_roundtrip_picking() {
        // 1. All 47 canonical blob indices are distinct and roundtrip bijectively.
        let mut seen = [false; 47];
        for (i, &m) in BLOB47_CANONICAL_MASKS.iter().enumerate() {
            assert_eq!(canonicalize_blob47_mask(m), m);
            let idx = usize::from(blob47_index_from_neighbors(m));
            assert_eq!(idx, i);
            seen[idx] = true;
        }
        assert!(seen.iter().all(|&s| s));
        // Diagonal bit without both adjacent cardinals collapses to cardinal-only mask!
        assert_eq!(
            blob47_index_from_neighbors(BIT_N | BIT_NE),
            blob47_index_from_neighbors(BIT_N)
        );
        assert_ne!(
            blob47_index_from_neighbors(BIT_N | BIT_E | BIT_NE),
            blob47_index_from_neighbors(BIT_N | BIT_E)
        );
        // Full 8-neighbor interior is index 46 (mask 255); isolated island is index 0 (mask 0).
        assert_eq!(blob47_index_from_neighbors(0), 0);
        assert_eq!(blob47_index_from_neighbors(255), 46);

        // 2. Apply Blob47 auto-tiling onto a 3x3 L-shape with an inner corner notch!
        let mut chunk = TilemapChunk2d::new(
            [0.0, 0.0],
            [16.0, 16.0],
            3,
            3,
            8,
            6,
            TextureSlotHandle::invalid(),
        );
        #[rustfmt::skip]
        let terrain = [
            1, 1, 1,
            1, 1, 0,
            1, 1, 1,
        ];
        let rule = AutoTileRuleSet2d::blob47_sequential(1, 1);
        assert_eq!(chunk.apply_auto_tile_rules(&terrain, &[rule]), 8);
        // Center (1,1) has N, S, W, NW, SW (no E) -> distinct from full interior!
        assert_ne!(chunk.get_tile(1, 1), 47);
        // (1,0) has E, S, W, SW (no SE because (2,1)==0!) -> inner notch distinct from full SE!
        assert_eq!(
            chunk.get_tile(1, 0),
            u16::from(blob47_index_from_neighbors(BIT_E | BIT_S | BIT_W | BIT_SW)) + 1
        );

        // 3. Fixed-tick animated tiles cycle deterministically with u64 ticks.
        let anim = AnimatedTileRule2d {
            base_tile_id: 10,
            frames: vec![(10, 4), (11, 6), (12, 2)],
        };
        assert_eq!(anim.resolve_tile_id(0), 10);
        assert_eq!(anim.resolve_tile_id(3), 10);
        assert_eq!(anim.resolve_tile_id(4), 11);
        assert_eq!(anim.resolve_tile_id(9), 11);
        assert_eq!(anim.resolve_tile_id(10), 12);
        assert_eq!(anim.resolve_tile_id(12), 10);

        // 4. Exact inverse world_to_cell roundtrips across Orthogonal, IsometricDiamond, HexPointyTop & HexFlatTop!
        let proj_chunk = TilemapChunk2d::new(
            [64.0, 16.0],
            [24.0, 12.0],
            6,
            6,
            4,
            4,
            TextureSlotHandle::invalid(),
        );
        for proj in [
            TileProjection2d::Orthogonal,
            TileProjection2d::IsometricDiamond,
            TileProjection2d::HexPointyTop,
            TileProjection2d::HexFlatTop,
        ] {
            for r in 0..6u32 {
                for c in 0..6u32 {
                    let center = proj_chunk.cell_center_world_px(c, r, proj);
                    assert_eq!(
                        proj_chunk.world_to_cell(center, proj),
                        Some((c, r)),
                        "failed exact center roundtrip for {proj:?} at ({c}, {r})"
                    );
                }
            }
        }
    }
}
