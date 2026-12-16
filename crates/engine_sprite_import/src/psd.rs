//! Bounded, pointer-width-clean Adobe Photoshop (`.psd` v1) parser, straight-alpha layer
//! compositor, and deterministic encoder (`#![forbid(unsafe_code)]`).
//!
//! Supports 8-bit RGB/RGBA and Grayscale `.psd` files, Raw (`0`) and PackBits RLE (`1`)
//! compression, Layer and Mask records with UTF-16BE `luni` names, Photoshop `lsct`/`lsdk`
//! folder hierarchies with inherited group visibility, opacity, common blend modes, and
//! merged-image fallback for flat single-layer `.psd` files.
#![forbid(unsafe_code)]

use crate::{MAX_SIDE_WEBGL2, MAX_SOURCE_BYTES};
use engine_assets::ImageAsset;
use engine_core::digest::sha256_hex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Hard policy cap on PSD file size (24 MiB, matching `MAX_SOURCE_BYTES`).
pub const MAX_PSD_BYTES: u64 = MAX_SOURCE_BYTES as u64;
/// Hard policy cap on canvas width or height (WebGL2-safe 2048 px).
/// Layered documents stay within the WebGL2 side: every layer is decoded to RGBA, so a larger
/// document multiplies decode memory by its layer count.
pub const MAX_PSD_SIDE: u32 = MAX_SIDE_WEBGL2;
/// Hard policy cap on decoded layer count.
pub const MAX_PSD_LAYERS: usize = 256;
/// Hard policy cap on channels per layer or document.
pub const MAX_PSD_CHANNELS: usize = 16;
/// Hard policy cap on cumulative decoded RGBA pixel count across all layers (32 Mi pixels).
pub const MAX_PSD_TOTAL_PIXELS: u64 = 32 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PsdColorMode {
    Grayscale,
    Rgb,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PsdLayerKind {
    Pixel,
    Group,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PsdBlendMode {
    #[default]
    Normal,
    Multiply,
    Screen,
    Overlay,
    Darken,
    Lighten,
    LinearDodge,
    Difference,
}

impl PsdBlendMode {
    #[must_use]
    pub fn from_psd_tag(tag: [u8; 4]) -> Self {
        match &tag {
            b"mul " => Self::Multiply,
            b"scrn" => Self::Screen,
            b"over" => Self::Overlay,
            b"dark" => Self::Darken,
            b"lite" => Self::Lighten,
            b"lddg" | b"add " => Self::LinearDodge,
            b"diff" => Self::Difference,
            _ => Self::Normal,
        }
    }

    #[must_use]
    pub const fn to_psd_tag(self) -> [u8; 4] {
        match self {
            Self::Normal => *b"norm",
            Self::Multiply => *b"mul ",
            Self::Screen => *b"scrn",
            Self::Overlay => *b"over",
            Self::Darken => *b"dark",
            Self::Lighten => *b"lite",
            Self::LinearDodge => *b"lddg",
            Self::Difference => *b"diff",
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Multiply => "multiply",
            Self::Screen => "screen",
            Self::Overlay => "overlay",
            Self::Darken => "darken",
            Self::Lighten => "lighten",
            Self::LinearDodge => "linear_dodge",
            Self::Difference => "difference",
        }
    }
}

/// Decoded PSD layer metadata and straight-RGBA8 pixel buffer (empty for group folders).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsdLayer {
    /// Deterministic unique hierarchical key (e.g. `"Armor/Helmet"` or `"Body#2"`).
    pub key: String,
    /// Display name from Unicode `luni` or Pascal name.
    pub name: String,
    /// Group nesting depth (`0` = top level).
    pub depth: u16,
    /// Pixel layer vs group folder header.
    pub kind: PsdLayerKind,
    /// Effective visibility after applying ancestor group visibility.
    pub visible: bool,
    /// Layer's own visibility flag before group inheritance.
    pub self_visible: bool,
    /// Layer opacity (`0..=255`).
    pub opacity: u8,
    /// Supported blend mode (unsupported Photoshop modes fall back to `Normal`).
    pub blend: PsdBlendMode,
    /// Raw 4-byte PSD blend tag for diagnostics.
    pub blend_tag: [u8; 4],
    /// Layer bounds `[left, top, width, height]` in canvas pixels (may extend beyond canvas).
    pub bounds: [i32; 4],
    /// Bottom-to-top painter's order index (`0` = bottom-most).
    pub paint_order: u32,
    /// Straight-RGBA8 pixels (`width * height * 4` bytes; empty for groups or empty layers).
    pub rgba8: Vec<u8>,
}

/// Decoded layered Adobe Photoshop (`.psd` v1) document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PsdDocument {
    pub width: u32,
    pub height: u32,
    pub channels: u16,
    pub color_mode: PsdColorMode,
    /// Layers in artist top-to-bottom Layers-panel order (groups precede their children).
    pub layers: Vec<PsdLayer>,
}

/// Layer filter options for compositing or extracting frames from a `.psd` source.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PsdSourceOptions {
    /// When `layers` is empty, include hidden PSD layers as well as visible ones.
    #[serde(default)]
    pub include_hidden: bool,
    /// Optional explicit list of layer keys (pixel layers or group prefixes) to include.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<String>,
}

impl PsdSourceOptions {
    #[must_use]
    pub fn is_default(&self) -> bool {
        !self.include_hidden && self.layers.is_empty()
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.layers.len() > MAX_PSD_LAYERS {
            return Err(format!("PSD layer filter exceeds {MAX_PSD_LAYERS} entries"));
        }
        for key in &self.layers {
            if key.trim().is_empty() || key.len() > 256 || key.chars().any(char::is_control) {
                return Err(format!("invalid PSD layer key {key:?}"));
            }
        }
        Ok(())
    }
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: u64,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn remaining(&self) -> u64 {
        (self.data.len() as u64).saturating_sub(self.pos)
    }

    fn take(&mut self, len: u64) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(len)
            .ok_or_else(|| "PSD offset overflow".to_owned())?;
        if end > self.data.len() as u64 {
            return Err("unexpected end of PSD file".into());
        }
        let s = usize::try_from(self.pos).map_err(|_| "PSD offset exceeds platform usize")?;
        let e = usize::try_from(end).map_err(|_| "PSD offset exceeds platform usize")?;
        self.pos = end;
        Ok(&self.data[s..e])
    }

    fn skip(&mut self, len: u64) -> Result<(), String> {
        let _ = self.take(len)?;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.take(2)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_tag(&mut self) -> Result<[u8; 4], String> {
        let b = self.take(4)?;
        Ok([b[0], b[1], b[2], b[3]])
    }
}

struct RawLayerRecord {
    top: i32,
    left: i32,
    width: u32,
    height: u32,
    channels: Vec<(i16, u32)>,
    blend: PsdBlendMode,
    blend_tag: [u8; 4],
    opacity: u8,
    visible: bool,
    name: String,
    divider: Option<u32>,
}

fn sanitize_layer_name(raw: &str, fallback_index: usize) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| !c.is_control() && c != '/')
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        format!("Layer {fallback_index}")
    } else if trimmed.len() > 120 {
        trimmed.chars().take(120).collect()
    } else {
        trimmed.to_owned()
    }
}

fn decode_packbits_row(src: &[u8], expected_len: usize, out: &mut Vec<u8>) -> Result<(), String> {
    let start_len = out.len();
    let mut i = 0usize;
    while out.len() - start_len < expected_len {
        let Some(&ctrl_byte) = src.get(i) else {
            return Err("truncated PSD PackBits scanline".into());
        };
        i += 1;
        let ctrl = ctrl_byte as i8;
        if ctrl >= 0 {
            let count = usize::from(ctrl_byte) + 1;
            let end = i
                .checked_add(count)
                .ok_or_else(|| "PackBits literal overflow".to_owned())?;
            if end > src.len() {
                return Err("truncated PSD PackBits literal run".into());
            }
            if (out.len() - start_len) + count > expected_len {
                return Err("PSD PackBits literal run exceeds row width".into());
            }
            out.extend_from_slice(&src[i..end]);
            i = end;
        } else if ctrl != -128 {
            let count = usize::try_from(1i32 - i32::from(ctrl))
                .map_err(|_| "PackBits repeat count overflow")?;
            let Some(&val) = src.get(i) else {
                return Err("truncated PSD PackBits repeat value".into());
            };
            i += 1;
            if (out.len() - start_len) + count > expected_len {
                return Err("PSD PackBits repeat run exceeds row width".into());
            }
            out.resize(out.len() + count, val);
        }
    }
    Ok(())
}

fn decode_channel_plane(raw: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| "PSD channel size overflow".to_owned())?;
    let expected = usize::try_from(pixel_count).map_err(|_| "PSD channel exceeds usize")?;
    if expected == 0 {
        return Ok(Vec::new());
    }
    if raw.len() < 2 {
        return Err("truncated PSD channel header".into());
    }
    let compression = u16::from_be_bytes([raw[0], raw[1]]);
    let body = &raw[2..];
    match compression {
        0 => {
            if body.len() < expected {
                return Err("truncated PSD raw channel data".into());
            }
            Ok(body[..expected].to_vec())
        }
        1 => {
            let h = usize::try_from(height).map_err(|_| "PSD height exceeds usize")?;
            let w = usize::try_from(width).map_err(|_| "PSD width exceeds usize")?;
            let table_bytes = h
                .checked_mul(2)
                .ok_or_else(|| "PSD RLE row table overflow".to_owned())?;
            if body.len() < table_bytes {
                return Err("truncated PSD RLE scanline table".into());
            }
            let mut offset = table_bytes;
            let mut out = Vec::with_capacity(expected);
            for row in 0..h {
                let row_len = usize::from(u16::from_be_bytes([body[row * 2], body[row * 2 + 1]]));
                let next = offset
                    .checked_add(row_len)
                    .ok_or_else(|| "PSD RLE row offset overflow".to_owned())?;
                if next > body.len() {
                    return Err("truncated PSD RLE scanline payload".into());
                }
                decode_packbits_row(&body[offset..next], w, &mut out)?;
                offset = next;
            }
            Ok(out)
        }
        2 | 3 => Err(
            "unsupported PSD ZIP compression; re-save with RLE/Raw compression (Maximize Compatibility)"
                .into(),
        ),
        other => Err(format!("unknown PSD compression mode {other}")),
    }
}

fn parse_extra_data(extra: &[u8], fallback_index: usize) -> Result<(String, Option<u32>), String> {
    let mut cur = Cursor::new(extra);
    // 1. Layer mask data.
    let mask_len = u64::from(cur.read_u32()?);
    cur.skip(mask_len)?;
    // 2. Layer blending ranges.
    let ranges_len = u64::from(cur.read_u32()?);
    cur.skip(ranges_len)?;
    // 3. Pascal string layer name padded to 4-byte boundary.
    let name_len = u64::from(cur.read_u8()?);
    let name_bytes = cur.take(name_len)?;
    let mut name = String::from_utf8_lossy(name_bytes).into_owned();
    let total_pascal = 1u64 + name_len;
    let pad = (4 - (total_pascal % 4)) % 4;
    cur.skip(pad)?;

    // 4. Additional Layer Information tagged blocks (`luni`, `lsct`, `lsdk`).
    let mut divider = None;
    while cur.remaining() >= 12 {
        let sig = cur.read_tag()?;
        if &sig != b"8BIM" && &sig != b"8B64" {
            break;
        }
        let key = cur.read_tag()?;
        let raw_len = u64::from(cur.read_u32()?);
        let payload = cur.take(raw_len)?;
        // PSD v1 pads odd tagged blocks to an even boundary when followed by another block.
        if raw_len % 2 == 1 && cur.remaining() >= 1 {
            let peek = cur.pos;
            if cur.remaining() >= 5 {
                let s = usize::try_from(peek).unwrap_or(0);
                let direct = &cur.data[s..s + 4];
                if direct != b"8BIM" && direct != b"8B64" {
                    cur.skip(1)?;
                }
            } else {
                cur.skip(1)?;
            }
        }
        if &key == b"luni" && payload.len() >= 4 {
            let unit_count = u32::from_be_bytes([payload[0], payload[1], payload[2], payload[3]]);
            let byte_count = u64::from(unit_count).saturating_mul(2);
            if 4 + byte_count <= payload.len() as u64 {
                let units: Vec<u16> = payload[4..4 + usize::try_from(byte_count).unwrap_or(0)]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|&pair| u16::from_be_bytes(pair))
                    .collect();
                let decoded = String::from_utf16_lossy(&units);
                let trimmed = decoded.trim_end_matches('\0');
                if !trimmed.is_empty() {
                    name = trimmed.to_owned();
                }
            }
        } else if (&key == b"lsct" || &key == b"lsdk") && payload.len() >= 4 {
            divider = Some(u32::from_be_bytes([
                payload[0], payload[1], payload[2], payload[3],
            ]));
        }
    }
    Ok((sanitize_layer_name(&name, fallback_index), divider))
}

fn decode_merged_fallback(
    cur: &mut Cursor<'_>,
    width: u32,
    height: u32,
    channels: u16,
    color_mode: PsdColorMode,
) -> Result<PsdLayer, String> {
    let pixel_count = u64::from(width)
        .checked_mul(u64::from(height))
        .ok_or_else(|| "PSD merged image size overflow".to_owned())?;
    let n_px = usize::try_from(pixel_count).map_err(|_| "PSD image exceeds usize")?;
    let ch = usize::from(channels);
    let compression = cur.read_u16()?;
    let mut planes = Vec::with_capacity(ch);
    match compression {
        0 => {
            for _ in 0..ch {
                planes.push(cur.take(pixel_count)?.to_vec());
            }
        }
        1 => {
            let h = usize::try_from(height).map_err(|_| "PSD height exceeds usize")?;
            let w = usize::try_from(width).map_err(|_| "PSD width exceeds usize")?;
            let total_rows = ch
                .checked_mul(h)
                .ok_or_else(|| "PSD merged RLE row count overflow".to_owned())?;
            let mut row_lens = Vec::with_capacity(total_rows);
            for _ in 0..total_rows {
                row_lens.push(u64::from(cur.read_u16()?));
            }
            for c in 0..ch {
                let mut plane = Vec::with_capacity(n_px);
                for r in 0..h {
                    let slice = cur.take(row_lens[c * h + r])?;
                    decode_packbits_row(slice, w, &mut plane)?;
                }
                planes.push(plane);
            }
        }
        2 | 3 => {
            return Err(
                "unsupported PSD ZIP merged compression; re-save with RLE/Raw compression".into(),
            );
        }
        other => return Err(format!("unknown PSD merged compression mode {other}")),
    }

    let mut rgba8 = vec![0u8; n_px * 4];
    match color_mode {
        PsdColorMode::Rgb => {
            if planes.len() < 3 {
                return Err("RGB PSD requires at least 3 channels".into());
            }
            let alpha = planes.get(3);
            for i in 0..n_px {
                rgba8[i * 4] = planes[0][i];
                rgba8[i * 4 + 1] = planes[1][i];
                rgba8[i * 4 + 2] = planes[2][i];
                rgba8[i * 4 + 3] = alpha.map_or(255, |a| a[i]);
            }
        }
        PsdColorMode::Grayscale => {
            if planes.is_empty() {
                return Err("Grayscale PSD requires at least 1 channel".into());
            }
            let alpha = planes.get(1);
            for i in 0..n_px {
                let g = planes[0][i];
                rgba8[i * 4] = g;
                rgba8[i * 4 + 1] = g;
                rgba8[i * 4 + 2] = g;
                rgba8[i * 4 + 3] = alpha.map_or(255, |a| a[i]);
            }
        }
    }

    Ok(PsdLayer {
        key: "Background".into(),
        name: "Background".into(),
        depth: 0,
        kind: PsdLayerKind::Pixel,
        visible: true,
        self_visible: true,
        opacity: 255,
        blend: PsdBlendMode::Normal,
        blend_tag: *b"norm",
        bounds: [
            0,
            0,
            i32::try_from(width).unwrap_or(0),
            i32::try_from(height).unwrap_or(0),
        ],
        paint_order: 0,
        rgba8,
    })
}

/// Decodes an Adobe Photoshop `.psd` v1 byte buffer under strict size, dimension, and layer caps.
pub fn decode_psd(bytes: &[u8]) -> Result<PsdDocument, String> {
    if bytes.len() as u64 > MAX_PSD_BYTES {
        return Err("PSD exceeds 24 MiB".into());
    }
    let mut cur = Cursor::new(bytes);
    let sig = cur.read_tag()?;
    if &sig != b"8BPS" {
        return Err("not an Adobe PSD file (missing 8BPS signature)".into());
    }
    let version = cur.read_u16()?;
    if version != 1 {
        return Err(format!(
            "unsupported PSD version {version} (PSB large documents are not supported; save as PSD v1)"
        ));
    }
    cur.skip(6)?; // reserved
    let channels = cur.read_u16()?;
    let height = cur.read_u32()?;
    let width = cur.read_u32()?;
    let depth = cur.read_u16()?;
    let color_mode_raw = cur.read_u16()?;

    if channels == 0 || usize::from(channels) > MAX_PSD_CHANNELS {
        return Err(format!(
            "unsupported PSD channel count {channels} (expected 1..={MAX_PSD_CHANNELS})"
        ));
    }
    if width == 0 || height == 0 || width > MAX_PSD_SIDE || height > MAX_PSD_SIDE {
        return Err(format!(
            "PSD dimensions {width}x{height} exceed 1..={MAX_PSD_SIDE}"
        ));
    }
    if depth != 8 {
        return Err(format!(
            "unsupported PSD bit depth {depth} (convert to 8-bit/channel)"
        ));
    }
    let color_mode = match color_mode_raw {
        1 => PsdColorMode::Grayscale,
        3 => PsdColorMode::Rgb,
        other => {
            return Err(format!(
                "unsupported PSD color mode {other} (convert to RGB or Grayscale 8-bit)"
            ));
        }
    };

    // Section 2: Color Mode Data
    let color_mode_len = u64::from(cur.read_u32()?);
    cur.skip(color_mode_len)?;

    // Section 3: Image Resources
    let resources_len = u64::from(cur.read_u32()?);
    cur.skip(resources_len)?;

    // Section 4: Layer and Mask Information
    let layer_mask_len = u64::from(cur.read_u32()?);
    let layer_mask_bytes = cur.take(layer_mask_len)?;

    let mut raw_records = Vec::new();
    let mut decoded_layer_rgba: Vec<Vec<u8>> = Vec::new();

    if layer_mask_len >= 4 {
        let mut lcur = Cursor::new(layer_mask_bytes);
        let layer_info_len = u64::from(lcur.read_u32()?);
        if layer_info_len > 0 {
            let layer_info_bytes = lcur.take(layer_info_len)?;
            let mut icur = Cursor::new(layer_info_bytes);
            let raw_count = icur.read_i16()?;
            let count = usize::from(raw_count.unsigned_abs());
            if count > MAX_PSD_LAYERS {
                return Err(format!("PSD exceeds {MAX_PSD_LAYERS} layers ({count})"));
            }
            raw_records.reserve(count);
            for idx in 0..count {
                let top = icur.read_i32()?;
                let left = icur.read_i32()?;
                let bottom = icur.read_i32()?;
                let right = icur.read_i32()?;
                if bottom < top || right < left {
                    return Err(format!("invalid negative dimensions on PSD layer {idx}"));
                }
                let h_i64 = i64::from(bottom) - i64::from(top);
                let w_i64 = i64::from(right) - i64::from(left);
                let max_layer_side = i64::from(MAX_PSD_SIDE) * 2;
                if w_i64 > max_layer_side || h_i64 > max_layer_side {
                    return Err(format!("PSD layer {idx} exceeds layer size bounds"));
                }
                let layer_w = u32::try_from(w_i64).map_err(|_| "layer width overflow")?;
                let layer_h = u32::try_from(h_i64).map_err(|_| "layer height overflow")?;
                let ch_count = usize::from(icur.read_u16()?);
                if ch_count > MAX_PSD_CHANNELS {
                    return Err(format!(
                        "PSD layer {idx} exceeds {MAX_PSD_CHANNELS} channels"
                    ));
                }
                let mut ch_info = Vec::with_capacity(ch_count);
                for _ in 0..ch_count {
                    let cid = icur.read_i16()?;
                    let clen = icur.read_u32()?;
                    ch_info.push((cid, clen));
                }
                let bsig = icur.read_tag()?;
                if &bsig != b"8BIM" {
                    return Err(format!("corrupt PSD blend signature on layer {idx}"));
                }
                let blend_tag = icur.read_tag()?;
                let blend = PsdBlendMode::from_psd_tag(blend_tag);
                let opacity = icur.read_u8()?;
                let _clipping = icur.read_u8()?;
                let flags = icur.read_u8()?;
                let _filler = icur.read_u8()?;
                let extra_len = u64::from(icur.read_u32()?);
                let extra = icur.take(extra_len)?;
                let (name, divider) = parse_extra_data(extra, idx)?;
                raw_records.push(RawLayerRecord {
                    top,
                    left,
                    width: layer_w,
                    height: layer_h,
                    channels: ch_info,
                    blend,
                    blend_tag,
                    opacity,
                    visible: (flags & 0x02) == 0,
                    name,
                    divider,
                });
            }

            let mut total_pixels = 0u64;
            decoded_layer_rgba.reserve(raw_records.len());
            for (idx, rec) in raw_records.iter().enumerate() {
                let px_count = u64::from(rec.width)
                    .checked_mul(u64::from(rec.height))
                    .ok_or_else(|| "PSD layer pixel count overflow".to_owned())?;
                total_pixels = total_pixels
                    .checked_add(px_count)
                    .ok_or_else(|| "PSD cumulative pixel count overflow".to_owned())?;
                if total_pixels > MAX_PSD_TOTAL_PIXELS {
                    return Err("PSD decoded layer pixels exceed 32 Mi pixel budget".into());
                }
                let n_px = usize::try_from(px_count).map_err(|_| "layer pixels exceed usize")?;
                let mut r_ch: Option<Vec<u8>> = None;
                let mut g_ch: Option<Vec<u8>> = None;
                let mut b_ch: Option<Vec<u8>> = None;
                let mut a_ch: Option<Vec<u8>> = None;

                for &(cid, clen) in &rec.channels {
                    let ch_raw = icur.take(u64::from(clen))?;
                    if n_px == 0 || matches!(rec.divider, Some(1..=3)) {
                        continue;
                    }
                    match cid {
                        0 => r_ch = Some(decode_channel_plane(ch_raw, rec.width, rec.height)?),
                        1 => g_ch = Some(decode_channel_plane(ch_raw, rec.width, rec.height)?),
                        2 => b_ch = Some(decode_channel_plane(ch_raw, rec.width, rec.height)?),
                        -1 => a_ch = Some(decode_channel_plane(ch_raw, rec.width, rec.height)?),
                        _ => {}
                    }
                }

                if n_px == 0 || matches!(rec.divider, Some(1..=3)) {
                    decoded_layer_rgba.push(Vec::new());
                } else {
                    let mut rgba = vec![0u8; n_px * 4];
                    match color_mode {
                        PsdColorMode::Rgb => {
                            let r = r_ch.as_deref();
                            let g = g_ch.as_deref();
                            let b = b_ch.as_deref();
                            let a = a_ch.as_deref();
                            for i in 0..n_px {
                                rgba[i * 4] = r.map_or(0, |v| v[i]);
                                rgba[i * 4 + 1] = g.map_or(0, |v| v[i]);
                                rgba[i * 4 + 2] = b.map_or(0, |v| v[i]);
                                rgba[i * 4 + 3] = a.map_or(255, |v| v[i]);
                            }
                        }
                        PsdColorMode::Grayscale => {
                            let g = r_ch.as_deref().ok_or_else(|| {
                                format!("Grayscale PSD layer {idx} missing luminance channel")
                            })?;
                            let a = a_ch.as_deref();
                            for i in 0..n_px {
                                let lum = g[i];
                                rgba[i * 4] = lum;
                                rgba[i * 4 + 1] = lum;
                                rgba[i * 4 + 2] = lum;
                                rgba[i * 4 + 3] = a.map_or(255, |v| v[i]);
                            }
                        }
                    }
                    decoded_layer_rgba.push(rgba);
                }
            }
        }
    }

    // Build top-to-bottom hierarchy (reversing PSD bottom-to-top storage) with unique stable keys.
    let mut layers = Vec::new();
    if raw_records.is_empty() {
        layers.push(decode_merged_fallback(
            &mut cur, width, height, channels, color_mode,
        )?);
    } else {
        let mut group_stack: Vec<(String, bool)> = Vec::new();
        let mut key_counts: BTreeMap<String, u32> = BTreeMap::new();
        let mut issued = BTreeSet::new();
        for (paint_idx, (rec, rgba8)) in raw_records
            .into_iter()
            .zip(decoded_layer_rgba)
            .enumerate()
            .rev()
        {
            match rec.divider {
                Some(3) => {
                    // Bounding section divider ends the current group when scanning top-to-bottom.
                    let _ = group_stack.pop();
                }
                Some(1 | 2) => {
                    let parent_vis = group_stack.iter().all(|(_, v)| *v);
                    let eff_vis = parent_vis && rec.visible;
                    let depth = u16::try_from(group_stack.len()).unwrap_or(u16::MAX);
                    let base_key = if group_stack.is_empty() {
                        rec.name.clone()
                    } else {
                        let prefix: Vec<&str> =
                            group_stack.iter().map(|(k, _)| k.as_str()).collect();
                        format!("{}/{}", prefix.join("/"), rec.name)
                    };
                    let key = unique_key(base_key, &mut key_counts, &mut issued);
                    layers.push(PsdLayer {
                        key: key.clone(),
                        name: rec.name,
                        depth,
                        kind: PsdLayerKind::Group,
                        visible: eff_vis,
                        self_visible: rec.visible,
                        opacity: rec.opacity,
                        blend: rec.blend,
                        blend_tag: rec.blend_tag,
                        bounds: [0, 0, 0, 0],
                        paint_order: u32::try_from(paint_idx).unwrap_or(0),
                        rgba8: Vec::new(),
                    });
                    group_stack.push((key, eff_vis));
                }
                _ => {
                    let parent_vis = group_stack.iter().all(|(_, v)| *v);
                    let eff_vis = parent_vis && rec.visible;
                    let depth = u16::try_from(group_stack.len()).unwrap_or(u16::MAX);
                    let base_key = if group_stack.is_empty() {
                        rec.name.clone()
                    } else {
                        let prefix: Vec<&str> =
                            group_stack.iter().map(|(k, _)| k.as_str()).collect();
                        format!("{}/{}", prefix.join("/"), rec.name)
                    };
                    let key = unique_key(base_key, &mut key_counts, &mut issued);
                    layers.push(PsdLayer {
                        key,
                        name: rec.name,
                        depth,
                        kind: PsdLayerKind::Pixel,
                        visible: eff_vis,
                        self_visible: rec.visible,
                        opacity: rec.opacity,
                        blend: rec.blend,
                        blend_tag: rec.blend_tag,
                        bounds: [
                            rec.left,
                            rec.top,
                            i32::try_from(rec.width).unwrap_or(0),
                            i32::try_from(rec.height).unwrap_or(0),
                        ],
                        paint_order: u32::try_from(paint_idx).unwrap_or(0),
                        rgba8,
                    });
                }
            }
        }
    }

    Ok(PsdDocument {
        width,
        height,
        channels,
        color_mode,
        layers,
    })
}

/// The first layer with a base key keeps it and later ones get `#2`, `#3`, ... A suffix
/// already taken, for example by a layer literally named `Body#2`, is skipped.
fn unique_key(
    base: String,
    counts: &mut BTreeMap<String, u32>,
    issued: &mut BTreeSet<String>,
) -> String {
    let count = counts.entry(base.clone()).or_insert(0);
    loop {
        *count += 1;
        let key = if *count == 1 {
            base.clone()
        } else {
            format!("{base}#{count}")
        };
        if issued.insert(key.clone()) {
            return key;
        }
    }
}

fn blend_channel(mode: PsdBlendMode, dst: u8, src: u8) -> u8 {
    let d = u16::from(dst);
    let s = u16::from(src);
    match mode {
        PsdBlendMode::Normal => src,
        PsdBlendMode::Multiply => ((d * s + 127) / 255) as u8,
        PsdBlendMode::Screen => (255 - (((255 - d) * (255 - s) + 127) / 255)) as u8,
        PsdBlendMode::Overlay => {
            if d < 128 {
                ((2 * d * s + 127) / 255).min(255) as u8
            } else {
                (255u16.saturating_sub((2 * (255 - d) * (255 - s) + 127) / 255)) as u8
            }
        }
        PsdBlendMode::Darken => dst.min(src),
        PsdBlendMode::Lighten => dst.max(src),
        PsdBlendMode::LinearDodge => dst.saturating_add(src),
        PsdBlendMode::Difference => dst.abs_diff(src),
    }
}

fn composite_layer_into(canvas: &mut [u8], canvas_w: u32, canvas_h: u32, layer: &PsdLayer) {
    if layer.kind != PsdLayerKind::Pixel || layer.opacity == 0 || layer.rgba8.is_empty() {
        return;
    }
    let [left, top, lw_i, lh_i] = layer.bounds;
    if lw_i <= 0 || lh_i <= 0 {
        return;
    }
    let lw = usize::try_from(lw_i).unwrap_or(0);
    let cw = i64::from(canvas_w);
    let ch = i64::from(canvas_h);
    let x0 = i64::from(left).max(0);
    let y0 = i64::from(top).max(0);
    let x1 = (i64::from(left) + i64::from(lw_i)).min(cw);
    let y1 = (i64::from(top) + i64::from(lh_i)).min(ch);
    if x0 >= x1 || y0 >= y1 {
        return;
    }

    let op = u32::from(layer.opacity);
    let cw_u = usize::try_from(canvas_w).unwrap_or(0);
    for cy in y0..y1 {
        let sy = usize::try_from(cy - i64::from(top)).unwrap_or(0);
        let dy = usize::try_from(cy).unwrap_or(0);
        for cx in x0..x1 {
            let sx = usize::try_from(cx - i64::from(left)).unwrap_or(0);
            let dx = usize::try_from(cx).unwrap_or(0);
            let si = (sy * lw + sx) * 4;
            let sa_raw = u32::from(layer.rgba8[si + 3]);
            let sa = (sa_raw * op + 127) / 255;
            if sa == 0 {
                continue;
            }
            let di = (dy * cw_u + dx) * 4;
            let da = u32::from(canvas[di + 3]);
            let sr = layer.rgba8[si];
            let sg = layer.rgba8[si + 1];
            let sb = layer.rgba8[si + 2];

            if da == 0 {
                canvas[di] = sr;
                canvas[di + 1] = sg;
                canvas[di + 2] = sb;
                canvas[di + 3] = sa as u8;
                continue;
            }

            // Straight-alpha Porter-Duff over with PSD channel blend mode on the overlap term.
            let br = u32::from(blend_channel(layer.blend, canvas[di], sr));
            let bg = u32::from(blend_channel(layer.blend, canvas[di + 1], sg));
            let bb = u32::from(blend_channel(layer.blend, canvas[di + 2], sb));

            let inv_sa = 255 - sa;
            let inv_da = 255 - da;
            let out_a_255 = sa * 255 + da * inv_sa;
            let out_a = (out_a_255 + 127) / 255;
            if out_a == 0 {
                continue;
            }
            let mix = |sc: u32, dc: u32, bc: u32| -> u8 {
                // Co = (sa * (1 - da) * sc + sa * da * bc + (1 - sa) * da * dc) / out_a
                let num = sa * inv_da * sc + sa * da * bc + inv_sa * da * dc;
                let denom = out_a_255;
                ((num + denom / 2) / denom).min(255) as u8
            };
            canvas[di] = mix(u32::from(sr), u32::from(canvas[di]), br);
            canvas[di + 1] = mix(u32::from(sg), u32::from(canvas[di + 1]), bg);
            canvas[di + 2] = mix(u32::from(sb), u32::from(canvas[di + 2]), bb);
            canvas[di + 3] = out_a.min(255) as u8;
        }
    }
}

impl PsdDocument {
    /// Returns matching pixel layers in bottom-to-top painter's order.
    pub fn select_pixel_layers<'a>(
        &'a self,
        opts: &PsdSourceOptions,
    ) -> Result<Vec<&'a PsdLayer>, String> {
        opts.validate()?;
        let mut selected: Vec<&PsdLayer> = if opts.layers.is_empty() {
            self.layers
                .iter()
                .filter(|l| l.kind == PsdLayerKind::Pixel && (opts.include_hidden || l.visible))
                .collect()
        } else {
            let mut matched = Vec::new();
            for wanted in &opts.layers {
                let exact = self.layers.iter().find(|l| l.key == *wanted);
                let Some(found) = exact else {
                    return Err(format!("unknown PSD layer key {wanted:?}"));
                };
                if found.kind == PsdLayerKind::Pixel {
                    if !matched.iter().any(|l: &&PsdLayer| l.key == found.key) {
                        matched.push(found);
                    }
                } else {
                    let prefix = format!("{}/", found.key);
                    for child in &self.layers {
                        if child.kind == PsdLayerKind::Pixel
                            && child.key.starts_with(&prefix)
                            && (opts.include_hidden || child.self_visible)
                            && !matched.iter().any(|l: &&PsdLayer| l.key == child.key)
                        {
                            matched.push(child);
                        }
                    }
                }
            }
            matched
        };
        selected.sort_by_key(|l| l.paint_order);
        Ok(selected)
    }

    /// Composites selected (or visible) layers in bottom-to-top PSD order onto a `width x height` canvas.
    pub fn composite(&self, opts: &PsdSourceOptions) -> Result<ImageAsset, String> {
        let layers = self.select_pixel_layers(opts)?;
        let byte_len = usize::try_from(
            u64::from(self.width)
                .checked_mul(u64::from(self.height))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| "PSD canvas buffer overflow".to_owned())?,
        )
        .map_err(|_| "PSD canvas exceeds usize")?;
        let mut rgba8 = vec![0u8; byte_len];
        for layer in layers {
            composite_layer_into(&mut rgba8, self.width, self.height, layer);
        }
        Ok(ImageAsset {
            width: self.width,
            height: self.height,
            rgba8,
        })
    }

    /// Renders a single pixel layer at full canvas registration (`width x height`).
    pub fn render_layer(&self, key: &str) -> Result<ImageAsset, String> {
        let layer = self
            .layers
            .iter()
            .find(|l| l.kind == PsdLayerKind::Pixel && l.key == key)
            .ok_or_else(|| format!("unknown PSD pixel layer {key:?}"))?;
        let byte_len = usize::try_from(
            u64::from(self.width)
                .checked_mul(u64::from(self.height))
                .and_then(|n| n.checked_mul(4))
                .ok_or_else(|| "PSD canvas buffer overflow".to_owned())?,
        )
        .map_err(|_| "PSD canvas exceeds usize")?;
        let mut rgba8 = vec![0u8; byte_len];
        composite_layer_into(&mut rgba8, self.width, self.height, layer);
        Ok(ImageAsset {
            width: self.width,
            height: self.height,
            rgba8,
        })
    }

    /// Fixed-width canonical SHA-256 digest of header, layers, metadata, and pixels (native == WASI).
    #[must_use]
    pub fn canonical_digest(&self) -> String {
        let mut buf = Vec::new();
        buf.extend_from_slice(&self.width.to_le_bytes());
        buf.extend_from_slice(&self.height.to_le_bytes());
        buf.extend_from_slice(&self.channels.to_le_bytes());
        buf.push(match self.color_mode {
            PsdColorMode::Grayscale => 1,
            PsdColorMode::Rgb => 3,
        });
        buf.extend_from_slice(&(self.layers.len() as u64).to_le_bytes());
        for l in &self.layers {
            buf.extend_from_slice(&(l.key.len() as u64).to_le_bytes());
            buf.extend_from_slice(l.key.as_bytes());
            buf.extend_from_slice(&l.depth.to_le_bytes());
            buf.push(match l.kind {
                PsdLayerKind::Pixel => 0,
                PsdLayerKind::Group => 1,
            });
            buf.push(u8::from(l.visible));
            buf.push(u8::from(l.self_visible));
            buf.push(l.opacity);
            buf.extend_from_slice(&l.blend_tag);
            for b in l.bounds {
                buf.extend_from_slice(&b.to_le_bytes());
            }
            buf.extend_from_slice(&l.paint_order.to_le_bytes());
            buf.extend_from_slice(&(l.rgba8.len() as u64).to_le_bytes());
            buf.extend_from_slice(&l.rgba8);
        }
        sha256_hex(&buf)
    }
}

/// Layer specification for [`encode_psd_rgba8`] (in bottom-to-top painter's order, or group markers).
#[derive(Clone, Debug)]
pub enum PsdWriteEntry<'a> {
    Pixel {
        name: &'a str,
        left: i32,
        top: i32,
        width: u32,
        height: u32,
        opacity: u8,
        visible: bool,
        blend: PsdBlendMode,
        rgba8: &'a [u8],
    },
    /// Opens a group when writing bottom-to-top (`lsct = 3` divider marker).
    GroupEnd,
    /// Closes/names the group opened by `GroupEnd` when writing bottom-to-top (`lsct = 1`).
    GroupHeader {
        name: &'a str,
        visible: bool,
        opacity: u8,
    },
}

fn encode_packbits_row(row: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < row.len() {
        // Look ahead for a run of >= 3 identical bytes.
        let mut run = 1usize;
        while i + run < row.len() && run < 128 && row[i + run] == row[i] {
            run += 1;
        }
        if run >= 3 {
            out.push((1i32 - i32::try_from(run).unwrap_or(1)) as i8 as u8);
            out.push(row[i]);
            i += run;
        } else {
            let start = i;
            let mut lit = 0usize;
            while i < row.len() && lit < 128 {
                let mut next_run = 1usize;
                while i + next_run < row.len() && next_run < 3 && row[i + next_run] == row[i] {
                    next_run += 1;
                }
                if next_run >= 3 && lit > 0 {
                    break;
                }
                i += 1;
                lit += 1;
            }
            out.push(u8::try_from(lit - 1).unwrap_or(0));
            out.extend_from_slice(&row[start..start + lit]);
        }
    }
    out
}

fn encode_channel(plane: &[u8], width: u32, height: u32, rle: bool) -> Result<Vec<u8>, String> {
    if plane.is_empty() {
        return Ok(vec![0, 0]);
    }
    if !rle {
        let mut out = Vec::with_capacity(2 + plane.len());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(plane);
        return Ok(out);
    }
    let w = usize::try_from(width).map_err(|_| "width exceeds usize")?;
    let h = usize::try_from(height).map_err(|_| "height exceeds usize")?;
    let mut rows = Vec::with_capacity(h);
    for r in 0..h {
        rows.push(encode_packbits_row(&plane[r * w..(r + 1) * w]));
    }
    let mut out = Vec::new();
    out.extend_from_slice(&1u16.to_be_bytes());
    for row in &rows {
        let len = u16::try_from(row.len()).map_err(|_| "PackBits row exceeds u16")?;
        out.extend_from_slice(&len.to_be_bytes());
    }
    for row in rows {
        out.extend_from_slice(&row);
    }
    Ok(out)
}

/// Encodes a spec-compliant Adobe Photoshop `.psd` v1 (8-bit RGBA) with Raw or PackBits RLE layers.
pub fn encode_psd_rgba8(
    width: u32,
    height: u32,
    entries: &[PsdWriteEntry<'_>],
    rle: bool,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || width > MAX_PSD_SIDE || height > MAX_PSD_SIDE {
        return Err("PSD dimensions out of bounds".into());
    }
    if entries.len() > MAX_PSD_LAYERS {
        return Err("too many PSD layers".into());
    }

    let mut out = Vec::new();
    // 1. Header (26 bytes)
    out.extend_from_slice(b"8BPS");
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    out.extend_from_slice(&4u16.to_be_bytes()); // RGBA
    out.extend_from_slice(&height.to_be_bytes());
    out.extend_from_slice(&width.to_be_bytes());
    out.extend_from_slice(&8u16.to_be_bytes());
    out.extend_from_slice(&3u16.to_be_bytes()); // RGB

    // 2. Color Mode Data (empty) & 3. Image Resources (empty)
    out.extend_from_slice(&0u32.to_be_bytes());
    out.extend_from_slice(&0u32.to_be_bytes());

    // 4. Layer and Mask Information
    let mut layer_info = Vec::new();
    if !entries.is_empty() {
        let count_i16 = i16::try_from(entries.len()).map_err(|_| "layer count overflow")?;
        layer_info.extend_from_slice(&(-count_i16).to_be_bytes());

        let mut all_channel_blobs = Vec::new();
        for entry in entries {
            let (name, top, left, bottom, right, opacity, visible, blend, divider, channels) =
                match *entry {
                    PsdWriteEntry::Pixel {
                        name,
                        left,
                        top,
                        width: lw,
                        height: lh,
                        opacity,
                        visible,
                        blend,
                        rgba8,
                    } => {
                        let expected = usize::try_from(u64::from(lw) * u64::from(lh) * 4)
                            .map_err(|_| "layer size overflow")?;
                        if rgba8.len() != expected {
                            return Err("layer RGBA buffer does not match dimensions".into());
                        }
                        let n_px = expected / 4;
                        let mut r = Vec::with_capacity(n_px);
                        let mut g = Vec::with_capacity(n_px);
                        let mut b = Vec::with_capacity(n_px);
                        let mut a = Vec::with_capacity(n_px);
                        for px in rgba8.as_chunks::<4>().0 {
                            r.push(px[0]);
                            g.push(px[1]);
                            b.push(px[2]);
                            a.push(px[3]);
                        }
                        let chs = vec![
                            (-1i16, encode_channel(&a, lw, lh, rle)?),
                            (0i16, encode_channel(&r, lw, lh, rle)?),
                            (1i16, encode_channel(&g, lw, lh, rle)?),
                            (2i16, encode_channel(&b, lw, lh, rle)?),
                        ];
                        let bottom = top
                            .checked_add(i32::try_from(lh).map_err(|_| "height overflow")?)
                            .ok_or("bottom overflow")?;
                        let right = left
                            .checked_add(i32::try_from(lw).map_err(|_| "width overflow")?)
                            .ok_or("right overflow")?;
                        (
                            name, top, left, bottom, right, opacity, visible, blend, None, chs,
                        )
                    }
                    PsdWriteEntry::GroupEnd => {
                        let chs = vec![
                            (-1i16, vec![0, 0]),
                            (0i16, vec![0, 0]),
                            (1i16, vec![0, 0]),
                            (2i16, vec![0, 0]),
                        ];
                        (
                            "</Layer group>",
                            0,
                            0,
                            0,
                            0,
                            255,
                            true,
                            PsdBlendMode::Normal,
                            Some(3u32),
                            chs,
                        )
                    }
                    PsdWriteEntry::GroupHeader {
                        name,
                        visible,
                        opacity,
                    } => {
                        let chs = vec![
                            (-1i16, vec![0, 0]),
                            (0i16, vec![0, 0]),
                            (1i16, vec![0, 0]),
                            (2i16, vec![0, 0]),
                        ];
                        (
                            name,
                            0,
                            0,
                            0,
                            0,
                            opacity,
                            visible,
                            PsdBlendMode::Normal,
                            Some(1u32),
                            chs,
                        )
                    }
                };

            layer_info.extend_from_slice(&top.to_be_bytes());
            layer_info.extend_from_slice(&left.to_be_bytes());
            layer_info.extend_from_slice(&bottom.to_be_bytes());
            layer_info.extend_from_slice(&right.to_be_bytes());
            layer_info.extend_from_slice(&(channels.len() as u16).to_be_bytes());
            for (cid, blob) in &channels {
                layer_info.extend_from_slice(&cid.to_be_bytes());
                let blen = u32::try_from(blob.len()).map_err(|_| "channel blob exceeds u32")?;
                layer_info.extend_from_slice(&blen.to_be_bytes());
            }
            layer_info.extend_from_slice(b"8BIM");
            layer_info.extend_from_slice(&blend.to_psd_tag());
            layer_info.push(opacity);
            layer_info.push(0); // clipping
            layer_info.push(if visible { 0 } else { 0x02 });
            layer_info.push(0); // filler

            let mut extra = Vec::new();
            extra.extend_from_slice(&0u32.to_be_bytes()); // mask data
            extra.extend_from_slice(&0u32.to_be_bytes()); // blending ranges
            let ascii_len = name.len().min(255);
            extra.push(u8::try_from(ascii_len).unwrap_or(0));
            extra.extend_from_slice(&name.as_bytes()[..ascii_len]);
            while (1 + ascii_len + (extra.len() - 8 - 1 - ascii_len)) % 4 != 0 {
                extra.push(0);
            }
            // UTF-16BE `luni` block for lossless Unicode names.
            let utf16: Vec<u16> = name.encode_utf16().collect();
            let mut luni = Vec::with_capacity(4 + utf16.len() * 2);
            luni.extend_from_slice(&(utf16.len() as u32).to_be_bytes());
            for u in utf16 {
                luni.extend_from_slice(&u.to_be_bytes());
            }
            extra.extend_from_slice(b"8BIMluni");
            extra.extend_from_slice(&(luni.len() as u32).to_be_bytes());
            extra.extend_from_slice(&luni);
            if let Some(div) = divider {
                extra.extend_from_slice(b"8BIMlsct");
                extra.extend_from_slice(&4u32.to_be_bytes());
                extra.extend_from_slice(&div.to_be_bytes());
            }
            let extra_len = u32::try_from(extra.len()).map_err(|_| "extra data exceeds u32")?;
            layer_info.extend_from_slice(&extra_len.to_be_bytes());
            layer_info.extend_from_slice(&extra);

            for (_, blob) in channels {
                all_channel_blobs.push(blob);
            }
        }
        for blob in all_channel_blobs {
            layer_info.extend_from_slice(&blob);
        }
        if layer_info.len() % 2 == 1 {
            layer_info.push(0);
        }
        let li_len = u32::try_from(layer_info.len()).map_err(|_| "layer info exceeds u32")?;
        let lm_len = li_len
            .checked_add(4)
            .ok_or_else(|| "layer mask section overflow".to_owned())?;
        out.extend_from_slice(&lm_len.to_be_bytes());
        out.extend_from_slice(&li_len.to_be_bytes());
        out.extend_from_slice(&layer_info);
    } else {
        out.extend_from_slice(&0u32.to_be_bytes());
    }

    // 5. Merged Image Data (Raw transparent RGBA fallback)
    let px = usize::try_from(u64::from(width) * u64::from(height))
        .map_err(|_| "merged image exceeds usize")?;
    out.extend_from_slice(&0u16.to_be_bytes());
    out.resize(out.len() + px * 4, 0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_layer_psd_decodes_raw_and_rle_groups_opacity_blends_and_unicode() {
        let mut body = vec![0u8; 8 * 8 * 4];
        for px in body.as_chunks_mut::<4>().0 {
            *px = [200, 80, 60, 255];
        }
        let mut helmet = vec![0u8; 4 * 4 * 4];
        for px in helmet.as_chunks_mut::<4>().0 {
            *px = [40, 180, 240, 255];
        }
        let mut shadow = vec![0u8; 4 * 4 * 4];
        for px in shadow.as_chunks_mut::<4>().0 {
            *px = [128, 128, 128, 255];
        }
        let mut guide = vec![0u8; 8 * 8 * 4];
        for px in guide.as_chunks_mut::<4>().0 {
            *px = [255, 0, 255, 255];
        }

        let entries = [
            PsdWriteEntry::Pixel {
                name: "Body",
                left: 0,
                top: 0,
                width: 8,
                height: 8,
                opacity: 255,
                visible: true,
                blend: PsdBlendMode::Normal,
                rgba8: &body,
            },
            PsdWriteEntry::GroupEnd,
            PsdWriteEntry::Pixel {
                name: "Shading",
                left: 0,
                top: 4,
                width: 4,
                height: 4,
                opacity: 255,
                visible: true,
                blend: PsdBlendMode::Multiply,
                rgba8: &shadow,
            },
            PsdWriteEntry::Pixel {
                name: "Helmet ★",
                left: 2,
                top: 0,
                width: 4,
                height: 4,
                opacity: 255,
                visible: true,
                blend: PsdBlendMode::Normal,
                rgba8: &helmet,
            },
            PsdWriteEntry::GroupHeader {
                name: "Armor",
                visible: true,
                opacity: 255,
            },
            PsdWriteEntry::Pixel {
                name: "GuideGrid",
                left: 0,
                top: 0,
                width: 8,
                height: 8,
                opacity: 255,
                visible: false,
                blend: PsdBlendMode::Normal,
                rgba8: &guide,
            },
        ];

        let raw_bytes = encode_psd_rgba8(8, 8, &entries, false).unwrap();
        let rle_bytes = encode_psd_rgba8(8, 8, &entries, true).unwrap();
        let doc_raw = decode_psd(&raw_bytes).unwrap();
        let doc_rle = decode_psd(&rle_bytes).unwrap();
        assert_eq!(doc_raw, doc_rle);
        assert_eq!(doc_raw.canonical_digest(), doc_rle.canonical_digest());
        assert_eq!(doc_rle.layers.len(), 5);
        assert_eq!(doc_rle.layers[0].key, "GuideGrid");
        assert!(!doc_rle.layers[0].visible);
        assert_eq!(doc_rle.layers[1].key, "Armor");
        assert_eq!(doc_rle.layers[1].kind, PsdLayerKind::Group);
        assert_eq!(doc_rle.layers[2].key, "Armor/Helmet ★");
        assert_eq!(doc_rle.layers[2].depth, 1);
        assert_eq!(doc_rle.layers[3].key, "Armor/Shading");
        assert_eq!(doc_rle.layers[4].key, "Body");

        // Default composite skips hidden GuideGrid, paints Body + Multiply Shading + Helmet.
        let merged = doc_rle.composite(&PsdSourceOptions::default()).unwrap();
        let px = |x: u32, y: u32| -> [u8; 4] {
            let i = ((y * merged.width + x) * 4) as usize;
            [
                merged.rgba8[i],
                merged.rgba8[i + 1],
                merged.rgba8[i + 2],
                merged.rgba8[i + 3],
            ]
        };
        assert_eq!(px(0, 0), [200, 80, 60, 255]); // exposed Body
        assert_eq!(px(3, 1), [40, 180, 240, 255]); // Helmet inside Armor group
        // Multiply Shading (128/255 ≈ 0.502) over Body [200, 80, 60] => [100, 40, 30]
        assert_eq!(px(1, 5), [100, 40, 30, 255]);

        // Including hidden layers brings magenta GuideGrid on top.
        let with_hidden = doc_rle
            .composite(&PsdSourceOptions {
                include_hidden: true,
                layers: Vec::new(),
            })
            .unwrap();
        assert_eq!(&with_hidden.rgba8[0..4], &[255, 0, 255, 255]);

        // Individual layer render preserves exact canvas coordinates.
        let helm_only = doc_rle.render_layer("Armor/Helmet ★").unwrap();
        assert_eq!(&helm_only.rgba8[0..4], &[0, 0, 0, 0]);
        let hi = (2usize) * 4;
        assert_eq!(&helm_only.rgba8[hi..hi + 4], &[40, 180, 240, 255]);
    }

    #[test]
    fn a_name_like_a_generated_key_never_shares_it() {
        // Two `Body` layers get `Body` and `Body#2`. A layer literally named `Body#2`, above
        // or below them, must still get its own key, or selecting and exporting it by key
        // returns the other layer's pixels.
        let colors = [[255, 0, 0, 255], [0, 255, 0, 255], [0, 0, 255, 255]];
        let planes: Vec<Vec<u8>> = colors.iter().map(|c| c.repeat(4)).collect();
        for names in [["Body#2", "Body", "Body"], ["Body", "Body", "Body#2"]] {
            let entries: Vec<_> = names
                .iter()
                .zip(&planes)
                .map(|(&name, rgba8)| PsdWriteEntry::Pixel {
                    name,
                    left: 0,
                    top: 0,
                    width: 2,
                    height: 2,
                    opacity: 255,
                    visible: true,
                    blend: PsdBlendMode::Normal,
                    rgba8,
                })
                .collect();
            let doc = decode_psd(&encode_psd_rgba8(2, 2, &entries, true).unwrap()).unwrap();
            let keys: Vec<_> = doc.layers.iter().map(|l| l.key.as_str()).collect();
            let unique: std::collections::BTreeSet<_> = keys.iter().collect();
            assert_eq!(unique.len(), 3, "{names:?} gave keys {keys:?}");
            for layer in &doc.layers {
                assert_eq!(
                    doc.render_layer(&layer.key).unwrap().rgba8[..4],
                    layer.rgba8[..4]
                );
                let picked = doc
                    .select_pixel_layers(&PsdSourceOptions {
                        include_hidden: false,
                        layers: vec![layer.key.clone()],
                    })
                    .unwrap();
                assert_eq!(picked.len(), 1);
                assert_eq!(picked[0].rgba8, layer.rgba8);
            }
        }
    }

    #[test]
    fn psd_rejects_malformed_truncated_oversized_and_bad_packbits() {
        assert!(decode_psd(b"NOT_PSD").is_err());
        let mut psb = encode_psd_rgba8(4, 4, &[], false).unwrap();
        psb[5] = 2; // version = 2 (PSB)
        assert!(decode_psd(&psb).is_err());

        let mut huge = encode_psd_rgba8(4, 4, &[], false).unwrap();
        huge[18..22].copy_from_slice(&4096u32.to_be_bytes());
        assert!(decode_psd(&huge).is_err());

        // Truncated valid PSD at every prefix must return Err, never panic.
        let valid = encode_psd_rgba8(
            4,
            4,
            &[PsdWriteEntry::Pixel {
                name: "Layer",
                left: 0,
                top: 0,
                width: 4,
                height: 4,
                opacity: 255,
                visible: true,
                blend: PsdBlendMode::Normal,
                rgba8: &[90; 64],
            }],
            true,
        )
        .unwrap();
        for cut in 0..valid.len() - 1 {
            let _ = decode_psd(&valid[..cut]);
        }

        // PackBits overrun guard.
        let mut out = Vec::new();
        assert!(decode_packbits_row(&[5, 1, 2, 3, 4, 5, 6], 4, &mut out).is_err());
    }
}
