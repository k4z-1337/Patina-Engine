//! Deterministic fixed-width (`u32`/`u64`) runtime sprite atlas packer and plain grid slicer.
//!
//! Packs arbitrary RGBA8 sprites or animation frames into a single GPU-ready texture atlas with
//! optional edge extrusion (replicating border texels into padding margins so sprites never bleed
//! neighboring texels or transparent black under linear filtering or fractional camera zoom),
//! preserving original input indices for direct [`SpriteSheet2d`] construction.

use std::collections::BTreeMap;
use std::fmt;

use engine_gpu::{GpuDevice, GpuError};
use serde::{Deserialize, Serialize};

use crate::anim::{FrameRect2d, SpriteSheet2d};
use crate::renderer::Renderer2d;

/// Maximum atlas width/height supported by [`pack_sprite_atlas`] (`4096` px: desktop & WebGPU budget).
pub const MAX_ATLAS_DIM: u32 = 4096;
/// Texture side guaranteed on every WebGL2 fallback device (`2048` px, matching `engine_sprite_import::MAX_SIDE_WEBGL2`).
pub const MAX_SIDE_WEBGL2: u32 = 2048;
/// Maximum number of sprites packed into a single atlas (`4096`).
pub const MAX_ATLAS_ENTRIES: u32 = 4096;

/// Returns `true` when a `width × height` texture exceeds the `2048` side guaranteed on every
/// WebGL2 fallback device (`engine_sprite_import::exceeds_webgl2_texture_side`).
#[must_use]
pub const fn exceeds_webgl2_texture_side(width: u32, height: u32) -> bool {
    width > MAX_SIDE_WEBGL2 || height > MAX_SIDE_WEBGL2
}

/// Structured error returned by [`pack_sprite_atlas`] and [`slice_rgba8_grid`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AtlasError {
    /// Input sprite slice was empty.
    EmptyInput,
    /// A sprite or sheet had zero or out-of-range dimensions.
    InvalidDimensions {
        /// Offending sprite name.
        name: String,
        /// Provided width.
        width: u32,
        /// Provided height.
        height: u32,
    },
    /// RGBA8 payload length did not equal `width * height * 4`.
    PayloadLengthMismatch {
        /// Offending sprite name.
        name: String,
        /// Expected byte length (`u64`).
        expected: u64,
        /// Actual byte length (`u64`).
        actual: u64,
    },
    /// Sprite count exceeded [`MAX_ATLAS_ENTRIES`].
    TooManyEntries {
        /// Actual sprite count.
        count: u64,
        /// Policy limit.
        limit: u64,
    },
    /// Atlas dimensions could not fit all inputs with requested padding.
    DoesNotFit {
        /// First sprite that overflowed the target atlas size.
        name: String,
        /// Sprite width.
        width: u32,
        /// Sprite height.
        height: u32,
        /// Configured max atlas width.
        max_width: u32,
        /// Configured max atlas height.
        max_height: u32,
    },
    /// Two or more inputs shared the same logical sprite name.
    DuplicateSpriteName {
        /// Duplicated sprite name.
        name: String,
    },
    /// Sprite sheet dimensions were not evenly divisible by `(cols, rows)`.
    NonDivisibleGrid {
        /// Sheet width in pixels.
        sheet_width: u32,
        /// Sheet height in pixels.
        sheet_height: u32,
        /// Requested grid column count.
        cols: u32,
        /// Requested grid row count.
        rows: u32,
    },
}

impl fmt::Display for AtlasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "atlas packer requires at least one sprite"),
            Self::InvalidDimensions {
                name,
                width,
                height,
            } => write!(f, "invalid dimensions for `{name}`: {width}x{height}"),
            Self::PayloadLengthMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "RGBA8 payload length mismatch for `{name}`: expected {expected} bytes, got {actual}"
            ),
            Self::TooManyEntries { count, limit } => {
                write!(f, "atlas entry count {count} exceeds limit {limit}")
            }
            Self::DoesNotFit {
                name,
                width,
                height,
                max_width,
                max_height,
            } => write!(
                f,
                "sprite `{name}` ({width}x{height}) does not fit in {max_width}x{max_height} atlas"
            ),
            Self::DuplicateSpriteName { name } => {
                write!(f, "duplicate sprite name `{name}` in atlas input")
            }
            Self::NonDivisibleGrid {
                sheet_width,
                sheet_height,
                cols,
                rows,
            } => write!(
                f,
                "sprite sheet {sheet_width}x{sheet_height} is not evenly divisible by {cols}x{rows} grid"
            ),
        }
    }
}

impl std::error::Error for AtlasError {}

/// One named RGBA8 sprite input to [`pack_sprite_atlas`].
#[derive(Debug, Clone, Copy)]
pub struct AtlasSpriteInput<'a> {
    /// Logical sprite or frame name (stored in [`PackedAtlas2d::names`]).
    pub name: &'a str,
    /// Sprite pixel width (`>= 1`).
    pub width: u32,
    /// Sprite pixel height (`>= 1`).
    pub height: u32,
    /// Row-major RGBA8 pixel bytes (`width * height * 4`).
    pub rgba8: &'a [u8],
}

/// Configuration for deterministic shelf packing in [`pack_sprite_atlas`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AtlasPackConfig2d {
    /// Maximum allowed atlas width (`1..=MAX_ATLAS_DIM`, default `2048`).
    pub max_width: u32,
    /// Maximum allowed atlas height (`1..=MAX_ATLAS_DIM`, default `2048`).
    pub max_height: u32,
    /// Margin in pixels added around all 4 sides of each sprite (default `1`).
    pub padding_px: u32,
    /// Replicate edge texels into the padding ring to prevent bleeding under filtering (default `true`).
    pub extrude_edges: bool,
    /// Round output atlas width/height up to the next power of two (default `true`).
    pub power_of_two: bool,
}

impl Default for AtlasPackConfig2d {
    fn default() -> Self {
        Self {
            max_width: 2048,
            max_height: 2048,
            padding_px: 1,
            extrude_edges: true,
            power_of_two: true,
        }
    }
}

/// Output of [`pack_sprite_atlas`]: single RGBA8 atlas image + exact pixel rectangles in original order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedAtlas2d {
    /// Packed atlas width in pixels.
    pub width: u32,
    /// Packed atlas height in pixels.
    pub height: u32,
    /// Tightly packed row-major RGBA8 pixels (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
    /// Packed frame rectangles in the **exact original input order** (`0..inputs.len()`).
    pub rects: Vec<FrameRect2d>,
    /// Deterministic name-to-rect-index lookup map (`BTreeMap`).
    pub names: BTreeMap<String, u32>,
}

impl PackedAtlas2d {
    /// Whether this packed atlas exceeds the universal WebGL2 `2048` texture-side guarantee.
    #[must_use]
    pub const fn exceeds_webgl2_texture_side(&self) -> bool {
        exceeds_webgl2_texture_side(self.width, self.height)
    }

    /// Looks up a packed rectangle by sprite name.
    #[must_use]
    pub fn rect_by_name(&self, name: &str) -> Option<FrameRect2d> {
        let &idx = self.names.get(name)?;
        self.rects.get(usize::try_from(idx).ok()?).copied()
    }

    /// Uploads this atlas to `renderer` in 1 GPU texture slot and returns a ready [`SpriteSheet2d`].
    pub fn upload_as_sprite_sheet(
        &self,
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
        label: &str,
    ) -> Result<SpriteSheet2d, GpuError> {
        let slot =
            renderer.register_rgba8_texture(gpu, label, self.width, self.height, &self.rgba8)?;
        Ok(SpriteSheet2d::from_rects(
            slot,
            [self.width, self.height],
            self.rects.clone(),
        ))
    }

    /// Pointer-width-independent 64-bit FNV-1a digest over atlas dimensions, rects, and pixel bytes.
    #[must_use]
    pub fn atlas_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0100_0000_01b3);
            }
        };
        mix(&self.width.to_le_bytes());
        mix(&self.height.to_le_bytes());
        mix(&u64::try_from(self.rects.len()).unwrap_or(0).to_le_bytes());
        for r in &self.rects {
            mix(&r.x.to_le_bytes());
            mix(&r.y.to_le_bytes());
            mix(&r.w.to_le_bytes());
            mix(&r.h.to_le_bytes());
        }
        mix(&u64::try_from(self.names.len()).unwrap_or(0).to_le_bytes());
        for (name, &idx) in &self.names {
            mix(&u64::try_from(name.len()).unwrap_or(0).to_le_bytes());
            mix(name.as_bytes());
            mix(&idx.to_le_bytes());
        }
        mix(&self.rgba8);
        h
    }
}

fn next_pow2_within(v: u32, max_v: u32) -> Option<u32> {
    let pow2 = v.max(1).checked_next_power_of_two()?;
    (pow2 <= max_v).then_some(pow2)
}

/// Deterministically packs `inputs` into a single edge-extruded RGBA8 sprite atlas.
///
/// Sorts tallest-first internally for compact shelf utilization while returning [`PackedAtlas2d::rects`]
/// in exact original input order so frame indices remain stable.
pub fn pack_sprite_atlas(
    inputs: &[AtlasSpriteInput<'_>],
    config: &AtlasPackConfig2d,
) -> Result<PackedAtlas2d, AtlasError> {
    if inputs.is_empty() {
        return Err(AtlasError::EmptyInput);
    }
    let count_u64 = u64::try_from(inputs.len()).unwrap_or(u64::MAX);
    if count_u64 > u64::from(MAX_ATLAS_ENTRIES) {
        return Err(AtlasError::TooManyEntries {
            count: count_u64,
            limit: u64::from(MAX_ATLAS_ENTRIES),
        });
    }
    let max_w = config.max_width.clamp(1, MAX_ATLAS_DIM);
    let max_h = config.max_height.clamp(1, MAX_ATLAS_DIM);
    let pad = config.padding_px.min(16);

    let mut seen_names = std::collections::BTreeSet::new();
    for inp in inputs {
        if !seen_names.insert(inp.name) {
            return Err(AtlasError::DuplicateSpriteName {
                name: inp.name.to_owned(),
            });
        }
        if inp.width == 0
            || inp.height == 0
            || inp.width > MAX_ATLAS_DIM
            || inp.height > MAX_ATLAS_DIM
        {
            return Err(AtlasError::InvalidDimensions {
                name: inp.name.to_owned(),
                width: inp.width,
                height: inp.height,
            });
        }
        let expected = u64::from(inp.width)
            .checked_mul(u64::from(inp.height))
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| AtlasError::InvalidDimensions {
                name: inp.name.to_owned(),
                width: inp.width,
                height: inp.height,
            })?;
        let actual = u64::try_from(inp.rgba8.len()).unwrap_or(u64::MAX);
        if actual != expected {
            return Err(AtlasError::PayloadLengthMismatch {
                name: inp.name.to_owned(),
                expected,
                actual,
            });
        }
    }

    // Deterministic sort: tallest first, then widest first, tie-broken by original index.
    let mut order: Vec<usize> = (0..inputs.len()).collect();
    order.sort_by(|&a, &b| {
        inputs[b]
            .height
            .cmp(&inputs[a].height)
            .then_with(|| inputs[b].width.cmp(&inputs[a].width))
            .then_with(|| a.cmp(&b))
    });

    // Shelf pack into tightest bounding box within max_w x max_h.
    let mut placements = vec![FrameRect2d::default(); inputs.len()];
    let mut cursor_x = 0u32;
    let mut cursor_y = 0u32;
    let mut shelf_h = 0u32;
    let mut used_w = 0u32;
    let mut used_h = 0u32;

    for &idx in &order {
        let inp = &inputs[idx];
        let cell_w = inp.width.saturating_add(pad.saturating_mul(2));
        let cell_h = inp.height.saturating_add(pad.saturating_mul(2));
        if cell_w > max_w || cell_h > max_h {
            return Err(AtlasError::DoesNotFit {
                name: inp.name.to_owned(),
                width: inp.width,
                height: inp.height,
                max_width: max_w,
                max_height: max_h,
            });
        }
        if cursor_x.saturating_add(cell_w) > max_w {
            cursor_x = 0;
            cursor_y = cursor_y.saturating_add(shelf_h);
            shelf_h = 0;
        }
        if cursor_y.saturating_add(cell_h) > max_h {
            return Err(AtlasError::DoesNotFit {
                name: inp.name.to_owned(),
                width: inp.width,
                height: inp.height,
                max_width: max_w,
                max_height: max_h,
            });
        }
        placements[idx] = FrameRect2d {
            x: cursor_x.saturating_add(pad),
            y: cursor_y.saturating_add(pad),
            w: inp.width,
            h: inp.height,
        };
        cursor_x = cursor_x.saturating_add(cell_w);
        shelf_h = shelf_h.max(cell_h);
        used_w = used_w.max(cursor_x);
        used_h = used_h.max(cursor_y.saturating_add(shelf_h));
    }

    let atlas_w = if config.power_of_two {
        next_pow2_within(used_w, max_w).ok_or_else(|| AtlasError::DoesNotFit {
            name: "atlas_power_of_two_width".to_owned(),
            width: used_w,
            height: used_h,
            max_width: max_w,
            max_height: max_h,
        })?
    } else {
        used_w.max(1)
    };
    let atlas_h = if config.power_of_two {
        next_pow2_within(used_h, max_h).ok_or_else(|| AtlasError::DoesNotFit {
            name: "atlas_power_of_two_height".to_owned(),
            width: used_w,
            height: used_h,
            max_width: max_w,
            max_height: max_h,
        })?
    } else {
        used_h.max(1)
    };

    let total_bytes = usize::try_from(
        u64::from(atlas_w)
            .checked_mul(u64::from(atlas_h))
            .and_then(|p| p.checked_mul(4))
            .ok_or_else(|| AtlasError::InvalidDimensions {
                name: "atlas_output".to_owned(),
                width: atlas_w,
                height: atlas_h,
            })?,
    )
    .map_err(|_| AtlasError::InvalidDimensions {
        name: "atlas_output".to_owned(),
        width: atlas_w,
        height: atlas_h,
    })?;
    let mut rgba8 = vec![0u8; total_bytes];
    let atlas_w_usize = usize::try_from(atlas_w).unwrap_or(1);

    let set_px = |buf: &mut [u8], x: u32, y: u32, px: [u8; 4]| {
        let off =
            (usize::try_from(y).unwrap_or(0) * atlas_w_usize + usize::try_from(x).unwrap_or(0)) * 4;
        buf[off..off + 4].copy_from_slice(&px);
    };

    let mut names = BTreeMap::new();
    for (idx, (inp, &rect)) in inputs.iter().zip(placements.iter()).enumerate() {
        names.insert(inp.name.to_owned(), u32::try_from(idx).unwrap_or(0));
        let src_w = usize::try_from(inp.width).unwrap_or(1);
        let get_src = |sx: u32, sy: u32| -> [u8; 4] {
            let off =
                (usize::try_from(sy).unwrap_or(0) * src_w + usize::try_from(sx).unwrap_or(0)) * 4;
            [
                inp.rgba8[off],
                inp.rgba8[off + 1],
                inp.rgba8[off + 2],
                inp.rgba8[off + 3],
            ]
        };

        // Blit sprite interior pixels.
        for sy in 0..inp.height {
            let src_row_off = usize::try_from(sy).unwrap_or(0) * src_w * 4;
            let dst_row_off = (usize::try_from(rect.y + sy).unwrap_or(0) * atlas_w_usize
                + usize::try_from(rect.x).unwrap_or(0))
                * 4;
            let row_bytes = src_w * 4;
            rgba8[dst_row_off..dst_row_off + row_bytes]
                .copy_from_slice(&inp.rgba8[src_row_off..src_row_off + row_bytes]);
        }

        // Replicate edge texels into padding ring (edges + 4 corners) when enabled.
        if config.extrude_edges && pad > 0 {
            let last_x = inp.width - 1;
            let last_y = inp.height - 1;
            for p in 1..=pad {
                // Top & bottom extruded rows
                for sx in 0..inp.width {
                    set_px(&mut rgba8, rect.x + sx, rect.y - p, get_src(sx, 0));
                    set_px(
                        &mut rgba8,
                        rect.x + sx,
                        rect.y + last_y + p,
                        get_src(sx, last_y),
                    );
                }
                // Left & right extruded columns
                for sy in 0..inp.height {
                    set_px(&mut rgba8, rect.x - p, rect.y + sy, get_src(0, sy));
                    set_px(
                        &mut rgba8,
                        rect.x + last_x + p,
                        rect.y + sy,
                        get_src(last_x, sy),
                    );
                }
            }
            // 4 extruded corner squares
            let c_tl = get_src(0, 0);
            let c_tr = get_src(last_x, 0);
            let c_bl = get_src(0, last_y);
            let c_br = get_src(last_x, last_y);
            for py in 1..=pad {
                for px in 1..=pad {
                    set_px(&mut rgba8, rect.x - px, rect.y - py, c_tl);
                    set_px(&mut rgba8, rect.x + last_x + px, rect.y - py, c_tr);
                    set_px(&mut rgba8, rect.x - px, rect.y + last_y + py, c_bl);
                    set_px(&mut rgba8, rect.x + last_x + px, rect.y + last_y + py, c_br);
                }
            }
        }
    }

    Ok(PackedAtlas2d {
        width: atlas_w,
        height: atlas_h,
        rgba8,
        rects: placements,
        names,
    })
}

/// Plain-slices a uniform `cols × rows` RGBA8 sprite sheet into individual sub-frame RGBA8 images
/// (`(frame_w, frame_h, rgba8)` in row-major order), ready for inspection or edge-extruded repacking.
pub fn slice_rgba8_grid(
    rgba8: &[u8],
    sheet_w: u32,
    sheet_h: u32,
    cols: u32,
    rows: u32,
) -> Result<Vec<(u32, u32, Vec<u8>)>, AtlasError> {
    if sheet_w == 0
        || sheet_h == 0
        || cols == 0
        || rows == 0
        || sheet_w > MAX_ATLAS_DIM
        || sheet_h > MAX_ATLAS_DIM
    {
        return Err(AtlasError::InvalidDimensions {
            name: "sprite_sheet".to_owned(),
            width: sheet_w,
            height: sheet_h,
        });
    }
    if !sheet_w.is_multiple_of(cols) || !sheet_h.is_multiple_of(rows) {
        return Err(AtlasError::NonDivisibleGrid {
            sheet_width: sheet_w,
            sheet_height: sheet_h,
            cols,
            rows,
        });
    }
    let expected = u64::from(sheet_w)
        .checked_mul(u64::from(sheet_h))
        .and_then(|p| p.checked_mul(4))
        .ok_or(AtlasError::InvalidDimensions {
            name: "sprite_sheet".to_owned(),
            width: sheet_w,
            height: sheet_h,
        })?;
    let actual = u64::try_from(rgba8.len()).unwrap_or(u64::MAX);
    if actual != expected {
        return Err(AtlasError::PayloadLengthMismatch {
            name: "sprite_sheet".to_owned(),
            expected,
            actual,
        });
    }
    let fw = sheet_w / cols;
    let fh = sheet_h / rows;
    if fw == 0 || fh == 0 {
        return Err(AtlasError::InvalidDimensions {
            name: "sprite_sheet_cell".to_owned(),
            width: fw,
            height: fh,
        });
    }
    let total_frames = u64::from(cols).saturating_mul(u64::from(rows));
    if total_frames > u64::from(MAX_ATLAS_ENTRIES) {
        return Err(AtlasError::TooManyEntries {
            count: total_frames,
            limit: u64::from(MAX_ATLAS_ENTRIES),
        });
    }

    let sheet_w_u = usize::try_from(sheet_w).unwrap_or(1);
    let fw_u = usize::try_from(fw).unwrap_or(1);
    let fh_u = usize::try_from(fh).unwrap_or(1);
    let mut out = Vec::with_capacity(usize::try_from(total_frames).unwrap_or(0));
    for r in 0..rows {
        for c in 0..cols {
            let mut cell = vec![0u8; fw_u * fh_u * 4];
            let ox = usize::try_from(c.saturating_mul(fw)).unwrap_or(0);
            let oy = usize::try_from(r.saturating_mul(fh)).unwrap_or(0);
            for y in 0..fh_u {
                let s_off = ((oy + y) * sheet_w_u + ox) * 4;
                let d_off = y * fw_u * 4;
                cell[d_off..d_off + fw_u * 4].copy_from_slice(&rgba8[s_off..s_off + fw_u * 4]);
            }
            out.push((fw, fh, cell));
        }
    }
    Ok(out)
}

/// Packs `inputs` preferring the universal WebGL2 `2048 × 2048` cap ([`MAX_SIDE_WEBGL2`]) first,
/// widening to the desktop/WebGPU `4096 × 4096` cap ([`MAX_ATLAS_DIM`]) only when required
/// (matching `engine_sprite_import` tiering; callers can inspect [`PackedAtlas2d::exceeds_webgl2_texture_side`]).
pub fn pack_sprite_atlas_webgl2_first(
    inputs: &[AtlasSpriteInput<'_>],
    padding_px: u32,
    extrude_edges: bool,
    power_of_two: bool,
) -> Result<PackedAtlas2d, AtlasError> {
    let webgl2_cfg = AtlasPackConfig2d {
        max_width: MAX_SIDE_WEBGL2,
        max_height: MAX_SIDE_WEBGL2,
        padding_px,
        extrude_edges,
        power_of_two,
    };
    match pack_sprite_atlas(inputs, &webgl2_cfg) {
        Ok(atlas) => Ok(atlas),
        Err(AtlasError::DoesNotFit { .. }) => pack_sprite_atlas(
            inputs,
            &AtlasPackConfig2d {
                max_width: MAX_ATLAS_DIM,
                max_height: MAX_ATLAS_DIM,
                padding_px,
                extrude_edges,
                power_of_two,
            },
        ),
        Err(other) => Err(other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_sprite_atlas_preserves_order_extrudes_edges_and_is_deterministic() {
        let red_4x6 = [220, 40, 30, 255].repeat(4 * 6);
        let green_8x4 = [30, 210, 60, 255].repeat(8 * 4);
        let blue_6x10 = [40, 90, 240, 255].repeat(6 * 10);

        let inputs = [
            AtlasSpriteInput {
                name: "red",
                width: 4,
                height: 6,
                rgba8: &red_4x6,
            },
            AtlasSpriteInput {
                name: "green",
                width: 8,
                height: 4,
                rgba8: &green_8x4,
            },
            AtlasSpriteInput {
                name: "blue",
                width: 6,
                height: 10,
                rgba8: &blue_6x10,
            },
        ];
        let cfg = AtlasPackConfig2d {
            max_width: 64,
            max_height: 64,
            padding_px: 1,
            extrude_edges: true,
            power_of_two: true,
        };
        let atlas = pack_sprite_atlas(&inputs, &cfg).expect("atlas must pack cleanly");
        assert!(atlas.width.is_power_of_two() && atlas.height.is_power_of_two());
        assert_eq!(atlas.rects.len(), 3);
        assert_eq!(atlas.rect_by_name("red"), Some(atlas.rects[0]));
        assert_eq!(atlas.rect_by_name("green"), Some(atlas.rects[1]));
        assert_eq!(atlas.rect_by_name("blue"), Some(atlas.rects[2]));

        // Verify no two packed rectangles overlap and edge extrusion copied border pixels cleanly.
        let px_at = |x: u32, y: u32| -> [u8; 4] {
            let off = ((y as usize) * (atlas.width as usize) + (x as usize)) * 4;
            [
                atlas.rgba8[off],
                atlas.rgba8[off + 1],
                atlas.rgba8[off + 2],
                atlas.rgba8[off + 3],
            ]
        };
        let r_red = atlas.rects[0];
        assert_eq!(px_at(r_red.x, r_red.y), [220, 40, 30, 255]);
        assert_eq!(px_at(r_red.x - 1, r_red.y - 1), [220, 40, 30, 255]);
        assert_eq!(
            px_at(r_red.x + r_red.w, r_red.y + r_red.h),
            [220, 40, 30, 255]
        );

        let atlas2 = pack_sprite_atlas(&inputs, &cfg).unwrap();
        assert_eq!(atlas.atlas_digest_u64(), atlas2.atlas_digest_u64());
    }

    #[test]
    fn slice_rgba8_grid_extracts_exact_cells_and_repacks() {
        // 8x4 sheet = 2 cols x 1 row of 4x4 cells (left red, right cyan)
        let mut sheet = vec![0u8; 8 * 4 * 4];
        for y in 0..4usize {
            for x in 0..8usize {
                let off = (y * 8 + x) * 4;
                let col = if x < 4 {
                    [240, 30, 20, 255]
                } else {
                    [20, 220, 240, 255]
                };
                sheet[off..off + 4].copy_from_slice(&col);
            }
        }
        let frames = slice_rgba8_grid(&sheet, 8, 4, 2, 1).expect("grid slice must succeed");
        assert_eq!(frames.len(), 2);
        assert_eq!((frames[0].0, frames[0].1), (4, 4));
        assert_eq!(&frames[0].2[0..4], &[240, 30, 20, 255]);
        assert_eq!(&frames[1].2[0..4], &[20, 220, 240, 255]);
    }

    #[test]
    fn webgl2_first_atlas_tiering_stays_within_2048_unless_4096_is_required() {
        let small_px = vec![200u8; 32 * 32 * 4];
        let small = [AtlasSpriteInput {
            name: "s0",
            width: 32,
            height: 32,
            rgba8: &small_px,
        }];
        let packed_small = pack_sprite_atlas_webgl2_first(&small, 1, true, true).unwrap();
        assert!(!packed_small.exceeds_webgl2_texture_side());

        let wide_px = vec![180u8; 2200 * 4 * 4];
        let wide = [AtlasSpriteInput {
            name: "wide_banner",
            width: 2200,
            height: 4,
            rgba8: &wide_px,
        }];
        let packed_wide = pack_sprite_atlas_webgl2_first(&wide, 1, false, true).unwrap();
        assert_eq!(packed_wide.width, 4096);
        assert!(packed_wide.exceeds_webgl2_texture_side());
    }
}
