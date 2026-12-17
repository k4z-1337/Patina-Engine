//! Indexed palette remap (ADR-0003 §2).
//!
//! # Contract
//!
//! - An **index image** is an [`ImageAsset`] whose red channel holds a palette slot per texel
//!   (ADR-0003 "Indexed Red-Channel Mode"). The sprite batcher uploads only that channel, as an
//!   `R8Unorm` texture (one byte per texel on the GPU).
//! - PNG-8 files are read with [`decode_indexed_png`] / [`load_indexed_image`], which keep the
//!   **raw palette indices** (slot = index; no RGB matching at load, so slots that share a
//!   colour stay distinct). The PNG's own `PLTE`/`tRNS` comes back as an optional one-row
//!   [`PaletteAsset`].
//! - A **palette strip** is a [`PaletteAsset`]: `colors_per_row` slots wide, one palette per
//!   row, uploaded as an `Rgba8Unorm` texture. Its alpha channel is the per-slot alpha.
//! - A sprite opts in with [`SpritePalette`](crate::SpritePalette) (palette handle + row). The
//!   row travels in the per-instance vertex data, so different rows never split a batch.
//! - Shaders use uniforms, textures and `textureLoad` only (WebGL2-safe).
//!
//! [`PaletteSlotCycle`] rotates a range in one row on the CPU. Games supply the original
//! strip and a fixed tick. To respect [`ActiveLook::palette_cycle`](crate::ActiveLook::palette_cycle),
//! supply tick zero when cycling is disabled. Tile layers can instead cycle whole rows
//! per instance with `engine_tilemap::TilePaletteCycle`, without changing the strip.
//! [`PaletteRowFade`](crate::PaletteRowFade) cross-fades one row to another over fixed ticks,
//! also from the original strip.
//! [`index_from_reference_row`](crate::index_from_reference_row) converts an ordinary RGBA
//! sprite to an index image by exact RGBA matches against row 0 (ADR-0003 "Reference-Row
//! Match Mode"), as an explicit CPU step.
//! [`PaletteRowEffect`](crate::PaletteRowEffect) desaturates, flashes or silhouettes one row
//! on the CPU, keeping each slot's alpha.
//!
//! # Not implemented yet (rest of #11)
//!
//! Automatic slot cycling, per-slot sidecar flags (emissive, cycle) and per-instance flash /
//! silhouette / fade / desaturate shader parameters are still outside this subset.

use engine_assets::{AssetServer, Handle, ImageAsset, PaletteAsset};
use std::ops::Range;

/// Whole fixed ticks per frame for animated tiles and both kinds of palette cycle.
/// An unknown fixed rate defaults to 60 Hz. Callers check for stopped playback first.
pub fn whole_ticks_per_frame(fps: f32, fixed_hz: f32) -> u32 {
    let hz = if fixed_hz.is_finite() && fixed_hz > 0.0 {
        f64::from(fixed_hz)
    } else {
        60.0
    };
    // Keep half ticks rounding up despite noise in a rate derived from the fixed delta.
    let ticks = (hz / f64::from(fps) + 1e-4).round().max(1.0);
    // Integral and bounded to the existing 1..=u32::MAX tick interval.
    ticks.min(f64::from(u32::MAX)) as u32
}

/// A fixed-tick rotation of consecutive RGBA swatches in a single palette row.
/// Each step moves colors toward higher slots, wrapping the last color to the first.
/// Keep an unchanged copy of the strip as `original` so seeking or repeating a tick
/// always gives the same colors. Other slots in the live strip are left alone.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PaletteSlotCycle {
    /// Zero-based row of the strip.
    pub row: u32,
    /// First slot to rotate, starting at zero.
    pub first_slot: u32,
    /// Number of consecutive slots, including the first.
    pub slot_count: u32,
    /// Steps per second, snapped to [whole fixed ticks](whole_ticks_per_frame).
    pub fps: f32,
}

impl PaletteSlotCycle {
    pub const fn new(row: u32, first_slot: u32, slot_count: u32, fps: f32) -> Self {
        Self {
            row,
            first_slot,
            slot_count,
            fps,
        }
    }

    /// Return true only when the selected colors changed. Tick zero restores them.
    /// A nonpositive or non-finite `fps`, fewer than two slots, an out-of-bounds
    /// range, malformed data or mismatched strip dimensions leave `live` untouched.
    pub fn apply(
        &self,
        original: &PaletteAsset,
        live: &mut PaletteAsset,
        tick: u64,
        fixed_hz: f32,
    ) -> bool {
        let Some(change) = self.change(original, live, tick, fixed_hz) else {
            return false;
        };
        change.write(live);
        true
    }

    /// Like [Self::apply], but only borrow the asset mutably when its colors change.
    /// This emits one `AssetEvent::Modified` for the renderer to refresh the strip.
    /// An unloaded handle returns false.
    pub fn apply_to_asset(
        &self,
        original: &PaletteAsset,
        assets: &mut AssetServer,
        handle: &Handle<PaletteAsset>,
        tick: u64,
        fixed_hz: f32,
    ) -> bool {
        let Some(change) = assets
            .get(handle)
            .and_then(|live| self.change(original, live, tick, fixed_hz))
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
        tick: u64,
        fixed_hz: f32,
    ) -> Option<SlotChange<'a>> {
        if self.slot_count < 2
            || !self.fps.is_finite()
            || self.fps <= 0.0
            || original.colors_per_row != live.colors_per_row
            || original.row_count != live.row_count
            || original.rgba8.len() != live.rgba8.len()
        {
            return None;
        }
        let range = slot_bytes(original, self.row, self.first_slot, self.slot_count)?;
        let step = tick / u64::from(whole_ticks_per_frame(self.fps, fixed_hz));
        let shift = (step % u64::from(self.slot_count)) * 4;
        let source = &original.rgba8[range.clone()];
        let (head, tail) = source.split_at(source.len() - usize::try_from(shift).ok()?);
        let (front, back) = live.rgba8[range.clone()].split_at(tail.len());
        (front != tail || back != head).then_some(SlotChange { range, tail, head })
    }
}

// Two slices of the original strip, already checked against the destination.
struct SlotChange<'a> {
    range: Range<usize>,
    tail: &'a [u8],
    head: &'a [u8],
}

impl SlotChange<'_> {
    fn write(self, live: &mut PaletteAsset) {
        let (front, back) = live.rgba8[self.range].split_at_mut(self.tail.len());
        front.copy_from_slice(self.tail);
        back.copy_from_slice(self.head);
    }
}

fn rgba_len(width: u32, height: u32) -> Option<usize> {
    usize::try_from((u64::from(width) * u64::from(height)).checked_mul(4)?).ok()
}

fn slot_bytes(strip: &PaletteAsset, row: u32, first: u32, count: u32) -> Option<Range<usize>> {
    let end = first.checked_add(count)?;
    if row >= strip.row_count
        || end > strip.colors_per_row
        || rgba_len(strip.colors_per_row, strip.row_count)? != strip.rgba8.len()
    {
        return None;
    }
    // The complete strip fits in memory and the range is contained in this row.
    let offset = u64::from(strip.colors_per_row) * u64::from(row);
    let byte = |slot| usize::try_from(offset.checked_add(u64::from(slot))?.checked_mul(4)?).ok();
    Some(byte(first)?..byte(end)?)
}

/// A PNG-8 decoded with its raw indices.
#[derive(Debug, Clone)]
pub struct IndexedPng {
    /// Index image: `R = G = B = slot`, `A = 255` for every texel.
    pub image: ImageAsset,
    /// The file's embedded palette (`PLTE` + `tRNS` alpha) as a one-row strip, when present.
    pub embedded_palette: Option<PaletteAsset>,
}

const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
const COLOR_TYPE_GRAYSCALE: u8 = 0;
const COLOR_TYPE_INDEXED: u8 = 3;

/// Decodes a PNG-8 file keeping its raw palette indices.
///
/// Accepted inputs: indexed-colour PNGs of any bit depth (1, 2, 4 or 8), and 8-bit greyscale
/// PNGs whose grey value is taken as the slot. The file's `PLTE` is rewritten to the identity
/// ramp (entry `i` = `(i, i, i)`) and `tRNS` is dropped before the regular PNG decoder runs,
/// so the decoded red channel equals the stored index exactly.
pub fn decode_indexed_png(bytes: &[u8]) -> Result<IndexedPng, String> {
    let chunks = parse_chunks(bytes)?;
    let ihdr = chunks
        .iter()
        .find(|c| &c.kind == b"IHDR")
        .ok_or("PNG has no IHDR chunk")?;
    if ihdr.data.len() < 13 {
        return Err("PNG IHDR chunk is truncated".into());
    }
    let bit_depth = ihdr.data[8];
    let color_type = ihdr.data[9];
    match (color_type, bit_depth) {
        (COLOR_TYPE_INDEXED, 1 | 2 | 4 | 8) | (COLOR_TYPE_GRAYSCALE, 8) => {}
        _ => {
            return Err(format!(
                "not a PNG-8 index image (colour type {color_type}, bit depth {bit_depth}); \
                 RGBA art can use the red channel as the slot instead"
            ));
        }
    }

    let mut embedded_palette = None;
    let mut out = Vec::with_capacity(bytes.len() + 768);
    out.extend_from_slice(&PNG_SIGNATURE);
    if color_type == COLOR_TYPE_INDEXED {
        let plte = chunks
            .iter()
            .find(|c| &c.kind == b"PLTE")
            .ok_or("indexed PNG has no PLTE chunk")?;
        let trns = chunks.iter().find(|c| &c.kind == b"tRNS");
        let count = plte.data.len() / 3;
        let mut rgba8 = Vec::with_capacity(count * 4);
        for i in 0..count {
            let alpha = trns.and_then(|t| t.data.get(i).copied()).unwrap_or(255);
            rgba8.extend_from_slice(&[
                plte.data[i * 3],
                plte.data[i * 3 + 1],
                plte.data[i * 3 + 2],
                alpha,
            ]);
        }
        embedded_palette = Some(PaletteAsset {
            colors_per_row: count as u32,
            row_count: 1,
            rgba8,
        });
    }
    for chunk in &chunks {
        match &chunk.kind {
            b"tRNS" => {}
            b"PLTE" => {
                let count = chunk.data.len() / 3;
                let identity: Vec<u8> = (0..count).flat_map(|i| [i as u8; 3]).collect();
                write_chunk(&mut out, b"PLTE", &identity);
            }
            kind => write_chunk(&mut out, kind, chunk.data),
        }
    }

    let image = ImageAsset::from_png_bytes(&out).map_err(|e| e.to_string())?;
    Ok(IndexedPng {
        image,
        embedded_palette,
    })
}

/// Loads a PNG-8 index image through `server` (asynchronously on the web), keeping raw
/// indices. The embedded palette is discarded; load the palette strip separately.
pub fn load_indexed_image(server: &mut AssetServer, logical_path: &str) -> Handle<ImageAsset> {
    server.load_with_decoder(logical_path, None, |bytes, _sidecar, _path| {
        decode_indexed_png(&bytes).map(|png| png.image)
    })
}

/// The red channel of `image` (one slot per texel), as uploaded for index images. `None` when
/// the byte count does not match the size.
pub fn index_texels(image: &ImageAsset) -> Option<Vec<u8>> {
    (image.rgba8.len() == rgba_len(image.width, image.height)?).then(|| {
        image
            .rgba8
            .as_chunks::<4>()
            .0
            .iter()
            .map(|t| t[0])
            .collect()
    })
}

/// CPU reference of the palette shader: the colour of `slot` in `row` (both clamped to the
/// strip, like the GPU), before the sprite tint. `None` for an empty or malformed strip.
pub fn palette_lookup(palette: &PaletteAsset, row: u32, slot: u8) -> Option<[u8; 4]> {
    if palette.colors_per_row == 0 || palette.row_count == 0 {
        return None;
    }
    let x = u32::from(slot).min(palette.colors_per_row - 1);
    let y = row.min(palette.row_count - 1);
    palette.rgba8[slot_bytes(palette, y, x, 1)?].try_into().ok()
}

struct Chunk<'a> {
    kind: [u8; 4],
    data: &'a [u8],
}

fn parse_chunks(bytes: &[u8]) -> Result<Vec<Chunk<'_>>, String> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIGNATURE {
        return Err("not a PNG file".into());
    }
    let mut chunks = Vec::new();
    let mut pos = 8;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let kind = [
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ];
        let start = pos + 8;
        let end = start
            .checked_add(len)
            .filter(|end| end + 4 <= bytes.len())
            .ok_or("PNG chunk runs past the end of the file")?;
        chunks.push(Chunk {
            kind,
            data: &bytes[start..end],
        });
        pos = end + 4;
        if &kind == b"IEND" {
            break;
        }
    }
    Ok(chunks)
}

fn write_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let mut crc = Crc32::new();
    crc.update(kind);
    crc.update(data);
    out.extend_from_slice(&crc.finish().to_be_bytes());
}

/// CRC-32 (ISO-HDLC, the PNG chunk checksum), bitwise; chunks are small.
struct Crc32(u32);

impl Crc32 {
    fn new() -> Self {
        Self(0xFFFF_FFFF)
    }

    fn update(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u32::from(b);
            for _ in 0..8 {
                let mask = (self.0 & 1).wrapping_neg();
                self.0 = (self.0 >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
    }

    fn finish(&self) -> u32 {
        !self.0
    }
}

/// Test helper (also used by the GPU tests): encodes an uncompressed PNG (zlib "stored"
/// blocks). `color_type` 3 writes `palette` / `trns`; `bit_depth` packs `samples` per row.
#[doc(hidden)]
pub fn encode_test_png(
    width: u32,
    height: u32,
    color_type: u8,
    bit_depth: u8,
    samples: &[u8],
    palette: Option<&[[u8; 3]]>,
    trns: Option<&[u8]>,
) -> Vec<u8> {
    let channels = match color_type {
        2 => 3,
        6 => 4,
        4 => 2,
        _ => 1,
    };
    let bits_per_row = width as usize * channels * bit_depth as usize;
    let row_bytes = bits_per_row.div_ceil(8);
    let mut raw = Vec::new();
    for y in 0..height as usize {
        raw.push(0); // filter: none
        let mut row = vec![0u8; row_bytes];
        for x in 0..width as usize * channels {
            let v = samples[y * width as usize * channels + x];
            let bit = x * bit_depth as usize;
            let shift = 8 - bit_depth as usize - (bit % 8);
            row[bit / 8] |= v << shift;
        }
        raw.extend_from_slice(&row);
    }
    let mut zlib = vec![0x78, 0x01];
    let blocks: Vec<&[u8]> = raw.chunks(65_535).collect();
    for (i, block) in blocks.iter().enumerate() {
        zlib.push(u8::from(i + 1 == blocks.len()));
        let len = block.len() as u16;
        zlib.extend_from_slice(&len.to_le_bytes());
        zlib.extend_from_slice(&(!len).to_le_bytes());
        zlib.extend_from_slice(block);
    }
    let (mut a, mut b) = (1u32, 0u32);
    for &byte in &raw {
        a = (a + u32::from(byte)) % 65_521;
        b = (b + a) % 65_521;
    }
    zlib.extend_from_slice(&((b << 16) | a).to_be_bytes());

    let mut png = PNG_SIGNATURE.to_vec();
    let mut ihdr = Vec::new();
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, 0]);
    write_chunk(&mut png, b"IHDR", &ihdr);
    if let Some(palette) = palette {
        let data: Vec<u8> = palette.iter().flatten().copied().collect();
        write_chunk(&mut png, b"PLTE", &data);
    }
    if let Some(trns) = trns {
        write_chunk(&mut png, b"tRNS", trns);
    }
    write_chunk(&mut png, b"IDAT", &zlib);
    write_chunk(&mut png, b"IEND", &[]);
    png
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crc32_matches_the_png_reference_value() {
        let mut crc = Crc32::new();
        crc.update(b"IEND");
        assert_eq!(crc.finish(), 0xAE42_6082);
    }

    #[test]
    fn png8_keeps_raw_indices_even_when_slots_share_a_colour() {
        // Slots 1 and 2 have the SAME colour: RGB matching could never tell them apart.
        let palette = [[0, 0, 0], [200, 40, 40], [200, 40, 40], [10, 220, 90]];
        let indices = [0, 1, 2, 3, 3, 2, 1, 0, 2, 2, 1, 3];
        let png = encode_test_png(
            4,
            3,
            COLOR_TYPE_INDEXED,
            8,
            &indices,
            Some(&palette),
            Some(&[0, 255, 128]),
        );
        let decoded = decode_indexed_png(&png).unwrap();
        assert_eq!((decoded.image.width, decoded.image.height), (4, 3));
        assert_eq!(index_texels(&decoded.image).unwrap(), indices);
        let embedded = decoded.embedded_palette.unwrap();
        assert_eq!((embedded.colors_per_row, embedded.row_count), (4, 1));
        assert_eq!(palette_lookup(&embedded, 0, 0), Some([0, 0, 0, 0]));
        assert_eq!(palette_lookup(&embedded, 0, 2), Some([200, 40, 40, 128]));
        // Missing tRNS entries are opaque.
        assert_eq!(palette_lookup(&embedded, 0, 3), Some([10, 220, 90, 255]));
    }

    #[test]
    fn low_bit_depth_and_greyscale_index_pngs_decode_to_slots() {
        let palette: Vec<[u8; 3]> = (0..16).map(|i| [i * 16, 0, 0]).collect();
        let indices = [15, 0, 7, 1, 2, 3, 14, 9, 5];
        let png = encode_test_png(3, 3, COLOR_TYPE_INDEXED, 4, &indices, Some(&palette), None);
        let decoded = decode_indexed_png(&png).unwrap();
        assert_eq!(index_texels(&decoded.image).unwrap(), indices);

        let grey = [0, 1, 254, 255];
        let png = encode_test_png(2, 2, COLOR_TYPE_GRAYSCALE, 8, &grey, None, None);
        let decoded = decode_indexed_png(&png).unwrap();
        assert_eq!(index_texels(&decoded.image).unwrap(), grey);
        assert!(decoded.embedded_palette.is_none());
    }

    #[test]
    fn rejects_truecolour_and_garbage() {
        let png = encode_test_png(1, 1, 6, 8, &[1, 2, 3, 4], None, None);
        assert!(
            decode_indexed_png(&png)
                .unwrap_err()
                .contains("not a PNG-8")
        );
        assert!(decode_indexed_png(b"nope").is_err());
    }

    #[test]
    fn changed_slots_emit_one_modified_event_and_no_op_ticks_emit_none() {
        use engine_assets::AssetEvent;
        use engine_core::{EventReader, Resources};
        let mut server = AssetServer::default();
        let mut res = Resources::new();
        let mut reader = EventReader::<AssetEvent<PaletteAsset>>::default();
        let original = PaletteAsset {
            colors_per_row: 3,
            row_count: 1,
            rgba8: (0..12).collect(),
        };
        let handle = server.insert(original.clone());
        server.pump(&mut res);
        assert_eq!(reader.read(res.events().unwrap()).count(), 1);
        let before = server.revision(&handle).unwrap();
        let cycle = PaletteSlotCycle::new(0, 1, 2, 8.0);
        for (tick, changed) in [(0, false), (7, false), (8, true), (8, false), (9, false)] {
            assert_eq!(
                cycle.apply_to_asset(&original, &mut server, &handle, tick, 59.999_996),
                changed
            );
        }
        let bad = PaletteSlotCycle::new(0, 1, u32::MAX, 8.0);
        assert!(!bad.apply_to_asset(&original, &mut server, &handle, 0, 60.0));
        server.pump(&mut res);
        let mut events = reader.read(res.events().unwrap());
        assert!(matches!(events.next(), Some(AssetEvent::Modified(h)) if h == &handle));
        assert!(events.next().is_none());
        assert_eq!(server.revision(&handle), Some(before + 1));
        assert_eq!(
            palette_lookup(server.get(&handle).unwrap(), 0, 1),
            Some([8, 9, 10, 11])
        );
        assert!(cycle.apply_to_asset(&original, &mut server, &handle, 16, 60.0));
        assert_eq!(server.get(&handle).unwrap().rgba8, original.rgba8);
        assert!(server.unload(handle.id()));
        assert!(!cycle.apply_to_asset(&original, &mut server, &handle, 8, 60.0));
    }

    #[test]
    fn whole_ticks_bound_extreme_rates() {
        assert_eq!(whole_ticks_per_frame(f32::MAX, 60.0), 1);
        assert_eq!(whole_ticks_per_frame(f32::MIN_POSITIVE, 60.0), u32::MAX);
        assert_eq!(whole_ticks_per_frame(7.5, 30.0), 4);
    }

    #[test]
    fn malformed_strip_lengths_do_not_wrap() {
        let strip = PaletteAsset {
            colors_per_row: 1 << 31,
            row_count: 3,
            rgba8: vec![1; 4],
        };
        assert_eq!(palette_lookup(&strip, 2, 0), None);
        let image = ImageAsset {
            width: u32::MAX,
            height: u32::MAX,
            rgba8: Vec::new(),
        };
        assert_eq!(index_texels(&image), None);
    }

    #[test]
    fn palette_lookup_clamps_slot_and_row_like_the_shader() {
        let strip = PaletteAsset {
            colors_per_row: 2,
            row_count: 2,
            rgba8: vec![1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4],
        };
        assert_eq!(palette_lookup(&strip, 0, 1), Some([2; 4]));
        assert_eq!(palette_lookup(&strip, 1, 0), Some([3; 4]));
        assert_eq!(palette_lookup(&strip, 9, 200), Some([4; 4]));
    }
}
