//! CPU effects for a single row of a straight-alpha RGBA8 palette.

use engine_assets::PaletteAsset;
use std::fmt;

/// An in-place effect on raw sRGB bytes. All three effects preserve each slot's alpha,
/// including zero, and update RGB even under transparent pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PaletteRowEffect {
    /// Blend toward the rounded Rec. 601 luma used by [crate::meadow_day_rgb],
    /// `(19595 R + 38470 G + 7471 B) / 65536`.
    Desaturate { amount: f32 },
    /// Blend toward an RGB color. Zero keeps the original RGB and one replaces it.
    Flash { color: [u8; 3], amount: f32 },
    /// Replace RGB with a single color, equivalent to a full-strength flash.
    Silhouette { color: [u8; 3] },
}

/// Why [PaletteRowEffect::apply] left the palette untouched.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PaletteRowEffectError {
    InvalidAmount(f32),
    InvalidStrip { colors_per_row: u32, row_count: u32 },
    MissingRow { row: u32, row_count: u32 },
}

impl fmt::Display for PaletteRowEffectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidAmount(amount) => write!(
                f,
                "Palette effect amount {amount} must be finite and in 0..=1."
            ),
            Self::InvalidStrip {
                colors_per_row,
                row_count,
            } => write!(
                f,
                "Invalid {colors_per_row}x{row_count} palette. Supply a nonempty strip with four RGBA bytes per slot."
            ),
            Self::MissingRow { row, row_count } => write!(
                f,
                "Palette row {row} is missing. Choose a row in 0..{row_count}."
            ),
        }
    }
}

impl std::error::Error for PaletteRowEffectError {}

const ONE: u64 = 1 << 32;

impl PaletteRowEffect {
    /// Rewrite the current colors of one zero-based row, returning whether any bytes
    /// changed. To animate from a fixed starting point, start each frame from the
    /// original colors. Luma and channel blends round to nearest, with ties up.
    ///
    /// Amounts must be finite and in `0..=1`. Invalid amounts, missing rows and
    /// empty or malformed strips return errors before any write. Even at zero
    /// strength the row and strip must be valid.
    pub fn apply(self, strip: &mut PaletteAsset, row: u32) -> Result<bool, PaletteRowEffectError> {
        use PaletteRowEffectError::{InvalidAmount, InvalidStrip, MissingRow};

        let (amount, color) = match self {
            Self::Desaturate { amount } => (amount, None),
            Self::Flash { color, amount } => (amount, Some(color)),
            Self::Silhouette { color } => (1.0, Some(color)),
        };
        if !(0.0..=1.0).contains(&amount) {
            return Err(InvalidAmount(amount));
        }
        let colors_per_row = strip.colors_per_row;
        let row_count = strip.row_count;
        let invalid = InvalidStrip {
            colors_per_row,
            row_count,
        };
        let slots = u64::from(colors_per_row) * u64::from(row_count);
        if slots == 0
            || slots.checked_mul(4).and_then(|n| usize::try_from(n).ok()) != Some(strip.rgba8.len())
        {
            return Err(invalid);
        }
        let width = usize::try_from(colors_per_row).map_err(|_| invalid)?;
        let index = usize::try_from(row).map_err(|_| MissingRow { row, row_count })?;
        let pixels = strip.rgba8.as_chunks_mut::<4>().0;
        let selected = pixels
            .chunks_exact_mut(width)
            .nth(index)
            .ok_or(MissingRow { row, row_count })?;

        // Even a change from 0 to 255 moves by less than half a step below 1/512.
        if amount < 1.0 / 512.0 {
            return Ok(false);
        }
        // 2^32 is exact in f32 and maps every f32 in [1/512, 1] to an integer
        // in [2^23, 2^32]. All subsequent rounding is integer-only.
        let weight = (amount * ONE as f32) as u64;
        let mut changed = false;
        for [r, g, b, _] in selected {
            let target = color.unwrap_or_else(|| {
                let sum = 19595 * u32::from(*r) + 38470 * u32::from(*g) + 7471 * u32::from(*b);
                // The coefficients sum to 65536, so rounded luma fits in one byte.
                [((sum + 32768) >> 16) as u8; 3]
            });
            for (channel, to) in [r, g, b].into_iter().zip(target) {
                let sum = u64::from(*channel) * (ONE - weight) + u64::from(to) * weight;
                // The weighted sum is at most 255 * ONE, so the rounded byte is in range.
                let value = ((sum + ONE / 2) >> 32) as u8;
                changed |= *channel != value;
                *channel = value;
            }
        }
        Ok(changed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip() -> PaletteAsset {
        PaletteAsset {
            colors_per_row: 1,
            row_count: 1,
            rgba8: vec![255, 0, 1, 37],
        }
    }

    #[test]
    fn flash_distinguishes_adjacent_amounts_around_ties() {
        for (amount, expected) in [
            (f32::MIN_POSITIVE, [255, 0, 1, 37]),
            (1.0 / 512.0, [255, 0, 1, 37]),
            (0.002, [254, 1, 1, 37]),
            (0.5_f32.next_down(), [128, 127, 1, 37]),
            (0.5, [128, 128, 2, 37]),
            (0.5_f32.next_up(), [127, 128, 2, 37]),
        ] {
            let mut palette = strip();
            let effect = PaletteRowEffect::Flash {
                amount,
                color: [0, 255, 2],
            };
            let changed = expected != palette.rgba8.as_slice();
            assert_eq!(effect.apply(&mut palette, 0), Ok(changed));
            assert_eq!(palette.rgba8, expected);
        }
    }

    #[test]
    fn zero_strength_still_validates_row_and_strip() {
        let mut palette = strip();
        let effect = PaletteRowEffect::Desaturate { amount: 0.0 };
        assert_eq!(
            effect.apply(&mut palette, 1),
            Err(PaletteRowEffectError::MissingRow {
                row: 1,
                row_count: 1
            })
        );
        palette.row_count = 2;
        assert!(matches!(
            effect.apply(&mut palette, 0),
            Err(PaletteRowEffectError::InvalidStrip { .. })
        ));
        assert_eq!(palette.rgba8, strip().rgba8);
    }
}
