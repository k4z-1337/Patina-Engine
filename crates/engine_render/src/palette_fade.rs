//! Fixed-tick CPU cross-fades for indexed palette strips.

use engine_assets::{AssetServer, PaletteAsset, PaletteHandle};
use std::ops::Range;

/// Fade a palette row to the colors of another row over a fixed number of ticks.
///
/// Keep the original strip unchanged throughout the fade. Each call reads both rows
/// from that strip and writes only the live source row, so ticks can repeat or rewind.
/// Each RGBA byte is interpolated independently, rounding to nearest with ties up.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PaletteRowFade {
    /// Zero-based row to update.
    pub source_row: u32,
    /// Zero-based row supplying the final colors.
    pub destination_row: u32,
    /// Duration in fixed ticks. Zero cuts immediately to the destination.
    pub duration_ticks: u64,
}

impl PaletteRowFade {
    pub const fn new(source_row: u32, destination_row: u32, duration_ticks: u64) -> Self {
        Self {
            source_row,
            destination_row,
            duration_ticks,
        }
    }

    /// Return true only if bytes changed. For a positive duration, tick zero restores
    /// the source. At or after the duration the result is exactly the destination.
    /// Equal or missing rows and malformed or differently sized strips do nothing.
    pub fn apply(
        &self,
        original: &PaletteAsset,
        live: &mut PaletteAsset,
        elapsed_ticks: u64,
    ) -> bool {
        let Some(change) = self.change(original, live, elapsed_ticks) else {
            return false;
        };
        change.write(live);
        true
    }

    /// Like [Self::apply] for a loaded palette. Only changed bytes advance the asset
    /// revision and emit an `AssetEvent::Modified`. An unloaded handle returns false.
    pub fn apply_to_asset(
        &self,
        original: &PaletteAsset,
        assets: &mut AssetServer,
        handle: &PaletteHandle,
        elapsed_ticks: u64,
    ) -> bool {
        // Even an unused mutable borrow publishes a new revision.
        let Some(change) = assets
            .get(handle)
            .and_then(|live| self.change(original, live, elapsed_ticks))
        else {
            return false;
        };
        let Some(live) = assets.get_mut(handle) else {
            return false;
        };
        change.write(live);
        true
    }

    fn change<'a>(
        &self,
        original: &'a PaletteAsset,
        live: &PaletteAsset,
        elapsed: u64,
    ) -> Option<RowBlend<'a>> {
        let stride = u64::from(original.colors_per_row) * 4;
        let len = stride.checked_mul(u64::from(original.row_count))?;
        if stride == 0
            || self.source_row == self.destination_row
            || self.source_row >= original.row_count
            || self.destination_row >= original.row_count
            || original.colors_per_row != live.colors_per_row
            || original.row_count != live.row_count
            || usize::try_from(len).ok()? != original.rgba8.len()
            || original.rgba8.len() != live.rgba8.len()
        {
            return None;
        }
        // Both rows are bounded by the complete, addressable strip above.
        let stride = usize::try_from(stride).ok()?;
        let row = |index: u32| {
            let start = usize::try_from(index).ok()?.checked_mul(stride)?;
            Some(start..start.checked_add(stride)?)
        };
        let range = row(self.source_row)?;
        let blend = RowBlend {
            from: &original.rgba8[range.clone()],
            to: &original.rgba8[row(self.destination_row)?],
            range,
            elapsed: u128::from(elapsed),
            duration: u128::from(self.duration_ticks),
        };
        let current = &live.rgba8[blend.range.clone()];
        (!blend.bytes().eq(current.iter().copied())).then_some(blend)
    }
}

struct RowBlend<'a> {
    range: Range<usize>,
    from: &'a [u8],
    to: &'a [u8],
    elapsed: u128,
    duration: u128,
}

impl RowBlend<'_> {
    fn bytes(&self) -> impl Iterator<Item = u8> {
        let (t, d) = (self.elapsed, self.duration);
        self.from.iter().zip(self.to).map(move |(&a, &b)| {
            if t >= d {
                return b;
            }
            if t == 0 {
                return a;
            }
            // Weights sum to d, so even with rounding the numerator is below
            // 256 * d (at most 72 bits) and the quotient always fits in one byte.
            ((u128::from(a) * (d - t) + u128::from(b) * t + d / 2) / d) as u8
        })
    }

    fn write(self, live: &mut PaletteAsset) {
        for (out, byte) in live.rgba8[self.range.clone()].iter_mut().zip(self.bytes()) {
            *out = byte;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use engine_assets::AssetEvent;
    use engine_core::{EventReader, Resources};

    #[test]
    fn zero_duration_cuts_at_tick_zero() {
        let original = PaletteAsset {
            colors_per_row: 1,
            row_count: 2,
            rgba8: vec![1, 2, 3, 4, 5, 6, 7, 8],
        };
        let mut live = original.clone();
        let fade = PaletteRowFade::new(0, 1, 0);
        assert!(fade.apply(&original, &mut live, 0));
        assert_eq!(live.rgba8, [5, 6, 7, 8, 5, 6, 7, 8]);
        assert!(!fade.apply(&original, &mut live, u64::MAX));
    }

    #[test]
    fn only_changes_to_rounded_bytes_publish_a_revision() {
        let original = PaletteAsset {
            colors_per_row: 1,
            row_count: 2,
            rgba8: vec![10, 20, 30, 0, 10, 20, 30, 2],
        };
        let mut assets = AssetServer::default();
        let mut res = Resources::new();
        let mut reader = EventReader::<AssetEvent<PaletteAsset>>::default();
        let handle = assets.insert(original.clone());
        assets.pump(&mut res);
        assert_eq!(reader.read(res.events().unwrap()).count(), 1);
        let before = assets.revision(&handle).unwrap();
        let fade = PaletteRowFade::new(0, 1, 8);
        for (tick, changed) in [(0, false), (1, false), (2, true), (2, false), (5, false)] {
            assert_eq!(
                fade.apply_to_asset(&original, &mut assets, &handle, tick),
                changed
            );
        }
        let invalid = PaletteRowFade::new(0, 2, 8);
        assert!(!invalid.apply_to_asset(&original, &mut assets, &handle, 8));
        let mut truncated = original.clone();
        truncated.rgba8.pop();
        assert!(!fade.apply_to_asset(&truncated, &mut assets, &handle, 8));
        assert_eq!(
            assets.get(&handle).unwrap().rgba8,
            [10, 20, 30, 1, 10, 20, 30, 2]
        );
        assert_eq!(assets.revision(&handle), Some(before + 1));
        assets.pump(&mut res);
        let mut events = reader.read(res.events().unwrap());
        assert!(matches!(events.next(), Some(AssetEvent::Modified(h)) if h == &handle));
        assert!(events.next().is_none());
        assert!(assets.unload(handle.id()));
        assert!(!fade.apply_to_asset(&original, &mut assets, &handle, 8));
    }
}
