//! CPU reference-row matching for ordinary RGBA sprites (ADR-0003 §2).

use engine_assets::{ImageAsset, PaletteAsset};
use std::{collections::BTreeMap, fmt};

const MAX_COLUMNS: u32 = 256; // An R8 slot ranges from 0 through 255.

/// Why [index_from_reference_row] could not index the entire sprite.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReferenceRowError {
    /// Empty dimensions or an incorrect RGBA8 byte count.
    InvalidLayout {
        asset: &'static str,
        width: u32,
        height: u32,
        bytes: u64,
    },
    /// A column index would exceed the red channel's range.
    TooWide { columns: u32 },
    /// First unmatched pixel in scanline order, with zero-based coordinates.
    Unmatched { x: u32, y: u32, rgba: [u8; 4] },
    /// The buffers are too large to address or allocate.
    Capacity,
}

impl fmt::Display for ReferenceRowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLayout {
                asset,
                width,
                height,
                bytes,
            } => write!(
                f,
                "{asset} is {width}x{height} with {bytes} bytes. Supply nonzero dimensions and exactly four RGBA bytes per pixel."
            ),
            Self::TooWide { columns } => write!(
                f,
                "Palette has {columns} columns. Use at most {MAX_COLUMNS} for 8-bit slots."
            ),
            Self::Unmatched { x, y, rgba } => write!(
                f,
                "Image pixel ({x}, {y}) has RGBA {rgba:?}. Add this exact color to palette row 0."
            ),
            Self::Capacity => {
                f.write_str("Cannot fit the index image in memory. Reduce the sprite size.")
            }
        }
    }
}

impl std::error::Error for ReferenceRowError {}

fn check_layout(
    asset: &'static str,
    width: u32,
    height: u32,
    len: usize,
) -> Result<(), ReferenceRowError> {
    let pixels = u64::from(width) * u64::from(height);
    let bytes = u64::try_from(len).map_err(|_| ReferenceRowError::Capacity)?;
    if pixels == 0 || pixels.checked_mul(4) != Some(bytes) {
        return Err(ReferenceRowError::InvalidLayout {
            asset,
            width,
            height,
            bytes,
        });
    }
    Ok(())
}

/// Convert a sprite to the index image used by [crate::IndexedPng] and [crate::index_texels].
///
/// Match all four RGBA bytes against row zero only, including RGB under zero alpha.
/// The first matching column wins. If identical base colors need distinct alternate
/// colors, use [crate::decode_indexed_png] to preserve the artist's original indices.
/// Each output texel is `[slot, slot, slot, 255]`. The palette supplies the original
/// alpha when looking up that slot in row zero.
///
/// Returns an error without partial output for empty or malformed inputs, more than
/// 256 columns, or any pixel without an exact match.
pub fn index_from_reference_row(
    image: &ImageAsset,
    palette: &PaletteAsset,
) -> Result<ImageAsset, ReferenceRowError> {
    let columns = palette.colors_per_row;
    if columns > MAX_COLUMNS {
        return Err(ReferenceRowError::TooWide { columns });
    }
    check_layout("Palette", columns, palette.row_count, palette.rgba8.len())?;
    check_layout("Image", image.width, image.height, image.rgba8.len())?;

    let columns = usize::try_from(columns).map_err(|_| ReferenceRowError::Capacity)?;
    let base = &palette.rgba8.as_chunks::<4>().0[..columns];
    let mut slots = BTreeMap::new();
    for (slot, &color) in (0..=u8::MAX).zip(base) {
        slots.entry(color).or_insert(slot);
    }

    let mut rgba8 = Vec::new();
    rgba8
        .try_reserve_exact(image.rgba8.len())
        .map_err(|_| ReferenceRowError::Capacity)?;
    let width = usize::try_from(image.width).map_err(|_| ReferenceRowError::Capacity)?;
    let pixels = image.rgba8.as_chunks::<4>().0;
    for (y, row) in (0..image.height).zip(pixels.chunks_exact(width)) {
        for (x, &rgba) in (0..image.width).zip(row) {
            let Some(&slot) = slots.get(&rgba) else {
                return Err(ReferenceRowError::Unmatched { x, y, rgba });
            };
            rgba8.extend_from_slice(&[slot, slot, slot, 255]);
        }
    }
    Ok(ImageAsset {
        width: image.width,
        height: image.height,
        rgba8,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_the_first_missing_pixel_and_its_exact_color() {
        let base = [10, 20, 30, 255];
        let clear = [10, 20, 30, 0];
        let palette = PaletteAsset {
            colors_per_row: 1,
            row_count: 1,
            rgba8: base.to_vec(),
        };
        let image = ImageAsset {
            width: 3,
            height: 2,
            rgba8: [base, base, base, base, clear, [0; 4]].concat(),
        };
        let err = index_from_reference_row(&image, &palette).unwrap_err();
        assert_eq!(
            err,
            ReferenceRowError::Unmatched {
                x: 1,
                y: 1,
                rgba: clear
            }
        );
        assert!(err.to_string().contains("row 0"));
    }

    #[test]
    fn rejects_bad_layouts_before_matching_pixels() {
        let image = ImageAsset::solid(1, 1, [255; 4]);
        let mut palette = PaletteAsset {
            colors_per_row: 1,
            row_count: 2,
            rgba8: vec![0; 4],
        };
        assert_eq!(
            index_from_reference_row(&image, &palette).unwrap_err(),
            ReferenceRowError::InvalidLayout {
                asset: "Palette",
                width: 1,
                height: 2,
                bytes: 4
            }
        );
        palette.colors_per_row = 257;
        assert_eq!(
            index_from_reference_row(&image, &palette).unwrap_err(),
            ReferenceRowError::TooWide { columns: 257 }
        );
    }
}
