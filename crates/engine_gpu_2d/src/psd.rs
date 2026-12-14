//! Hardened zero-dependency layered Adobe Photoshop `.psd` (v1 `8BPS`) importer & encoder
//! for `engine_gpu_2d`.
//!
//! Supports 8-bit RGB/RGBA layered `.psd` documents with both **Raw** (`compression = 0`) and
//! **PackBits RLE** (`compression = 1`) channel compression, preserving per-layer canvas bounds
//! (`left`, `top`, `width`, `height`), layer names (Pascal + `luni` Unicode), opacity, visibility,
//! and blend mode. Enforces explicit `u64` / `u32` policy caps (`AGENTS.md` Rule #10) and checked
//! arithmetic so malformed or malicious `.psd` inputs fail cleanly without panicking.

use std::fmt;

use engine_gpu::{BlendMode, GpuDevice, GpuError, TextureSlotHandle};
use serde::{Deserialize, Serialize};

use crate::renderer::{Renderer2d, Sprite2d};
use crate::sort_key::Layer2d;

/// Explicit policy cap on total `.psd` input byte length (`64 MiB`).
pub const MAX_PSD_BYTES: u64 = 64 * 1024 * 1024;
/// Explicit policy cap on canvas or layer width/height (`4096` px).
pub const MAX_PSD_DIM: u32 = 4096;
/// Explicit policy cap on layer count per `.psd` document.
pub const MAX_PSD_LAYERS: u32 = 256;
/// Explicit policy cap on cumulative decoded pixels across all layers (`64M` pixels = `256 MiB` RGBA8).
pub const MAX_PSD_TOTAL_PIXELS: u64 = 64_000_000;

const PSD_MAGIC: &[u8; 4] = b"8BPS";
const BLEND_SIG: &[u8; 4] = b"8BIM";

/// Structured error returned by [`parse_psd`].
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PsdError {
    /// Input exceeded an explicit `u64` / `u32` policy limit.
    TooLarge {
        /// Policy context label.
        context: &'static str,
        /// Actual value encountered.
        actual: u64,
        /// Enforced cap.
        limit: u64,
    },
    /// File header signature, version, or structure was invalid.
    InvalidHeader {
        /// Diagnostic detail.
        detail: String,
    },
    /// Unexpected end of file or out-of-bounds section span (`u64` checked).
    Truncated {
        /// Failing section/field context.
        context: &'static str,
        /// Requested end offset.
        requested: u64,
        /// Available bytes.
        available: u64,
    },
    /// Valid PSD construct not supported by this lean 8-bit RGB/RGBA importer (e.g. CMYK, 16-bit, PSB).
    UnsupportedFormat {
        /// Diagnostic detail.
        detail: String,
    },
    /// Corrupt or truncated Raw/PackBits RLE channel payload.
    InvalidChannelData {
        /// Diagnostic detail.
        detail: String,
    },
}

impl fmt::Display for PsdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooLarge {
                context,
                actual,
                limit,
            } => write!(f, "psd `{context}` size {actual} exceeds cap {limit}"),
            Self::InvalidHeader { detail } => write!(f, "invalid psd header: {detail}"),
            Self::Truncated {
                context,
                requested,
                available,
            } => write!(
                f,
                "psd `{context}` truncated: requested {requested} > available {available}"
            ),
            Self::UnsupportedFormat { detail } => write!(f, "unsupported psd format: {detail}"),
            Self::InvalidChannelData { detail } => {
                write!(f, "invalid psd channel data: {detail}")
            }
        }
    }
}

impl std::error::Error for PsdError {}

/// Channel compression scheme used by PSD v1 files.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PsdCompression {
    /// Uncompressed planar channel bytes (`compression = 0`).
    Raw,
    /// PackBits RLE per scanline (`compression = 1`).
    #[default]
    PackBitsRle,
}

/// Photoshop layer blend mode parsed from the 4-byte `8BIM` blend key.
#[non_exhaustive]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PsdBlendMode {
    /// Standard alpha compositing (`norm`).
    #[default]
    Normal,
    /// Linear Dodge / Additive glow (`lddg` or `add `).
    LinearDodgeAdd,
    /// Multiply (`mul `).
    Multiply,
    /// Screen (`scrn`).
    Screen,
    /// Overlay (`over`).
    Overlay,
    /// Any other valid 4-byte PSD blend mode key preserved losslessly.
    Other([u8; 4]),
}

impl PsdBlendMode {
    /// Parses a 4-byte PSD blend mode key.
    #[must_use]
    pub const fn from_key(key: [u8; 4]) -> Self {
        match &key {
            b"norm" => Self::Normal,
            b"lddg" | b"add " => Self::LinearDodgeAdd,
            b"mul " => Self::Multiply,
            b"scrn" => Self::Screen,
            b"over" => Self::Overlay,
            _ => Self::Other(key),
        }
    }

    /// Returns the 4-byte PSD blend mode key for encoding.
    #[must_use]
    pub const fn to_key(self) -> [u8; 4] {
        match self {
            Self::Normal => *b"norm",
            Self::LinearDodgeAdd => *b"lddg",
            Self::Multiply => *b"mul ",
            Self::Screen => *b"scrn",
            Self::Overlay => *b"over",
            Self::Other(k) => k,
        }
    }

    /// Maps the PSD layer blend mode to the closest real-time [`BlendMode`] for [`Renderer2d`].
    #[must_use]
    pub const fn to_gpu_blend_mode(self) -> BlendMode {
        match self {
            Self::LinearDodgeAdd => BlendMode::Additive,
            _ => BlendMode::AlphaBlend,
        }
    }
}

/// One decoded RGBA8 layer extracted from a `.psd` document (bottom-to-top PSD stacking order).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsdLayer2d {
    /// Layer name (Unicode `luni` when present, else Pascal string).
    pub name: String,
    /// Left offset in canvas pixels (may be negative if layer extends past left canvas border).
    pub left: i32,
    /// Top offset in canvas pixels (may be negative if layer extends past top canvas border).
    pub top: i32,
    /// Layer pixel width (`0` for empty/group marker layers).
    pub width: u32,
    /// Layer pixel height (`0` for empty/group marker layers).
    pub height: u32,
    /// Layer opacity (`0..=255`).
    pub opacity: u8,
    /// Whether the layer is visible in Photoshop (`(flags & 0x02) == 0`).
    pub visible: bool,
    /// Photoshop blend mode.
    pub blend_mode: PsdBlendMode,
    /// Tightly packed row-major RGBA8 pixel payload (`width * height * 4` bytes).
    pub rgba8: Vec<u8>,
}

/// Decoded layered `.psd` v1 document.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PsdDocument2d {
    /// Document canvas width in pixels.
    pub width: u32,
    /// Document canvas height in pixels.
    pub height: u32,
    /// Decoded layers in standard bottom-to-top Photoshop stacking order.
    pub layers: Vec<PsdLayer2d>,
}

/// One uploaded visible PSD layer paired with its registered [`TextureSlotHandle`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadedPsdLayer2d {
    /// Original layer name.
    pub name: String,
    /// Registered texture slot inside [`Renderer2d`].
    pub texture: TextureSlotHandle,
    /// Canvas-relative left offset in pixels.
    pub left: i32,
    /// Canvas-relative top offset in pixels.
    pub top: i32,
    /// Layer width in pixels.
    pub width: u32,
    /// Layer height in pixels.
    pub height: u32,
    /// Layer opacity (`0..=255`).
    pub opacity: u8,
    /// Blend mode.
    pub blend_mode: PsdBlendMode,
}

impl PsdLayer2d {
    /// Whether this layer's dimensions exceed the universal WebGL2 `2048` texture-side guarantee.
    #[must_use]
    pub const fn exceeds_webgl2_texture_side(&self) -> bool {
        crate::atlas::exceeds_webgl2_texture_side(self.width, self.height)
    }
}

impl PsdDocument2d {
    /// Whether the PSD canvas or any visible non-empty layer exceeds the universal WebGL2 `2048`
    /// texture-side guarantee.
    #[must_use]
    pub fn exceeds_webgl2_texture_side(&self) -> bool {
        crate::atlas::exceeds_webgl2_texture_side(self.width, self.height)
            || self
                .layers
                .iter()
                .any(|l| l.visible && l.exceeds_webgl2_texture_side())
    }

    /// Uploads all visible non-empty layers into `renderer` and returns ready-to-draw layer handles.
    ///
    /// Pre-validates slot capacity and layer dimensions/byte sizes before allocating, and rolls
    /// back any registered textures if a mid-batch upload fails.
    pub fn upload_visible_layers(
        &self,
        renderer: &mut Renderer2d,
        gpu: &mut GpuDevice,
        label_prefix: &str,
    ) -> Result<Vec<UploadedPsdLayer2d>, GpuError> {
        let mut visible_count = 0_u32;
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.visible || layer.width == 0 || layer.height == 0 || layer.rgba8.is_empty() {
                continue;
            }
            let (_, expected_bytes) = engine_gpu::checked_texture_byte_size(
                &format!("{label_prefix}_{i}_{}", layer.name),
                layer.width,
                layer.height,
                4,
            )?;
            let actual_bytes = u64::try_from(layer.rgba8.len()).unwrap_or(u64::MAX);
            if actual_bytes != expected_bytes {
                return Err(GpuError::InvalidDescriptor {
                    field: "PsdLayer2d.rgba8",
                    detail: format!(
                        "layer `{}` expected {expected_bytes} RGBA8 bytes for {}x{}, got {actual_bytes}",
                        layer.name, layer.width, layer.height
                    ),
                });
            }
            visible_count = visible_count.saturating_add(1);
        }
        let avail = renderer.available_sprite_texture_slots();
        if visible_count > avail {
            return Err(GpuError::PoolExhausted {
                kind: "texture_table",
                capacity: avail,
            });
        }

        let mut out: Vec<UploadedPsdLayer2d> =
            Vec::with_capacity(usize::try_from(visible_count).unwrap_or(0));
        for (i, layer) in self.layers.iter().enumerate() {
            if !layer.visible || layer.width == 0 || layer.height == 0 || layer.rgba8.is_empty() {
                continue;
            }
            let slot = match renderer.register_rgba8_texture(
                gpu,
                &format!("{label_prefix}_{i}_{}", layer.name),
                layer.width,
                layer.height,
                &layer.rgba8,
            ) {
                Ok(s) => s,
                Err(err) => {
                    for uploaded in out.into_iter().rev() {
                        let _ = renderer.unregister_rgba8_texture(gpu, uploaded.texture);
                    }
                    return Err(err);
                }
            };
            out.push(UploadedPsdLayer2d {
                name: layer.name.clone(),
                texture: slot,
                left: layer.left,
                top: layer.top,
                width: layer.width,
                height: layer.height,
                opacity: layer.opacity,
                blend_mode: layer.blend_mode,
            });
        }
        Ok(out)
    }

    /// Deterministic fixed-width 64-bit FNV-1a digest over canvas size and all layer metadata + pixels.
    #[must_use]
    pub fn content_digest_u64(&self) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        let mut mix = |bytes: &[u8]| {
            for &b in bytes {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        };
        mix(&self.width.to_le_bytes());
        mix(&self.height.to_le_bytes());
        mix(&u32::try_from(self.layers.len())
            .unwrap_or(u32::MAX)
            .to_le_bytes());
        for layer in &self.layers {
            mix(&u32::try_from(layer.name.len())
                .unwrap_or(u32::MAX)
                .to_le_bytes());
            mix(layer.name.as_bytes());
            mix(&layer.left.to_le_bytes());
            mix(&layer.top.to_le_bytes());
            mix(&layer.width.to_le_bytes());
            mix(&layer.height.to_le_bytes());
            mix(&[layer.opacity, u8::from(layer.visible)]);
            mix(&layer.blend_mode.to_key());
            mix(&u64::try_from(layer.rgba8.len())
                .unwrap_or(u64::MAX)
                .to_le_bytes());
            mix(&layer.rgba8);
        }
        h
    }
}

/// Emits uploaded PSD layers as positioned [`Sprite2d`] instances preserving bottom-to-top stacking,
/// layer opacity, and blend mode.
pub fn emit_psd_layer_sprites(
    layers: &[UploadedPsdLayer2d],
    origin_px: [f32; 2],
    layer_slot: Layer2d,
    base_sort_y: f32,
    stable_id_base: u64,
    out: &mut Vec<Sprite2d>,
) {
    let ox = if origin_px[0].is_finite() {
        f64::from(origin_px[0])
    } else {
        0.0
    };
    let oy = if origin_px[1].is_finite() {
        f64::from(origin_px[1])
    } else {
        0.0
    };
    let clean_sort_y = if base_sort_y.is_finite() {
        base_sort_y
    } else {
        0.0
    };
    let outer_layer = crate::sort_key::RenderLayer2d::from(layer_slot);
    let clamp_f32 = |v: f64| -> f32 {
        #[allow(clippy::cast_possible_truncation)]
        {
            v.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32
        }
    };
    for (idx, l) in layers.iter().enumerate() {
        let alpha = f32::from(l.opacity) / 255.0;
        let idx_u64 = u64::try_from(idx).unwrap_or(0);
        let order_i16 = i16::try_from(idx).unwrap_or(i16::MAX);
        let pos_x = clamp_f32(ox + f64::from(l.left));
        let pos_y = clamp_f32(oy + f64::from(l.top));
        #[allow(clippy::cast_precision_loss)]
        let size_w = l.width as f32;
        #[allow(clippy::cast_precision_loss)]
        let size_h = l.height as f32;
        out.push(Sprite2d {
            texture: l.texture,
            normal_texture: None,
            pos_px: [pos_x, pos_y],
            size_px: [size_w, size_h],
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: [1.0, 1.0, 1.0, alpha],
            layer: layer_slot,
            blend: l.blend_mode.to_gpu_blend_mode(),
            sort_y: clean_sort_y,
            rotation_rad: 0.0,
            sway_shear_x: 0.0,
            pivot_uv: [0.5, 0.5],
            flip_x: false,
            flip_y: false,
            fx: crate::renderer::SpriteFx2d::default(),
            mask_interaction: crate::renderer::SpriteMaskInteraction::NONE,
            clip_rect_px: None,
            render_layer: Some(outer_layer),
            ysort: Some(crate::sort_key::YSort2d::new(0.0, 0.0, order_i16)),
            sorting_group: Some(crate::sort_key::SortingGroup2d::new(outer_layer, order_i16)),
            stable_id: stable_id_base.saturating_add(idx_u64),
        });
    }
}

struct Reader<'a> {
    data: &'a [u8],
    pos: u64,
}

impl<'a> Reader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn total_len(&self) -> u64 {
        u64::try_from(self.data.len()).unwrap_or(u64::MAX)
    }

    fn read_slice(&mut self, len: u64, context: &'static str) -> Result<&'a [u8], PsdError> {
        let end = self.pos.checked_add(len).ok_or(PsdError::Truncated {
            context,
            requested: u64::MAX,
            available: self.total_len(),
        })?;
        if end > self.total_len() {
            return Err(PsdError::Truncated {
                context,
                requested: end,
                available: self.total_len(),
            });
        }
        let s_u = usize::try_from(self.pos).map_err(|_| PsdError::TooLarge {
            context,
            actual: self.pos,
            limit: MAX_PSD_BYTES,
        })?;
        let e_u = usize::try_from(end).map_err(|_| PsdError::TooLarge {
            context,
            actual: end,
            limit: MAX_PSD_BYTES,
        })?;
        self.pos = end;
        Ok(&self.data[s_u..e_u])
    }

    fn read_u8(&mut self, context: &'static str) -> Result<u8, PsdError> {
        Ok(self.read_slice(1, context)?[0])
    }

    fn read_u16_be(&mut self, context: &'static str) -> Result<u16, PsdError> {
        let b = self.read_slice(2, context)?;
        Ok(u16::from_be_bytes([b[0], b[1]]))
    }

    fn read_i16_be(&mut self, context: &'static str) -> Result<i16, PsdError> {
        let b = self.read_slice(2, context)?;
        Ok(i16::from_be_bytes([b[0], b[1]]))
    }

    fn read_u32_be(&mut self, context: &'static str) -> Result<u32, PsdError> {
        let b = self.read_slice(4, context)?;
        Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32_be(&mut self, context: &'static str) -> Result<i32, PsdError> {
        let b = self.read_slice(4, context)?;
        Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64_be(&mut self, context: &'static str) -> Result<u64, PsdError> {
        let b = self.read_slice(8, context)?;
        Ok(u64::from_be_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }
}

/// Decodes one PackBits RLE scanline into exact `expected_width` bytes safely.
fn decode_packbits_row(
    src: &[u8],
    expected_width: usize,
    out: &mut Vec<u8>,
) -> Result<(), PsdError> {
    let start_len = out.len();
    let mut i = 0usize;
    while i < src.len() && (out.len() - start_len) < expected_width {
        let header = i8::from_be_bytes([src[i]]);
        i += 1;
        if header >= 0 {
            let count = usize::from(header.unsigned_abs()) + 1;
            if i.checked_add(count).is_none_or(|e| e > src.len()) {
                return Err(PsdError::InvalidChannelData {
                    detail: "PackBits literal run truncated".to_owned(),
                });
            }
            if (out.len() - start_len) + count > expected_width {
                return Err(PsdError::InvalidChannelData {
                    detail: "PackBits literal run exceeded row width".to_owned(),
                });
            }
            out.extend_from_slice(&src[i..i + count]);
            i += count;
        } else if header != -128 {
            let count = usize::from(header.unsigned_abs()) + 1;
            if i >= src.len() {
                return Err(PsdError::InvalidChannelData {
                    detail: "PackBits repeat byte truncated".to_owned(),
                });
            }
            let val = src[i];
            i += 1;
            if (out.len() - start_len) + count > expected_width {
                return Err(PsdError::InvalidChannelData {
                    detail: "PackBits repeat run exceeded row width".to_owned(),
                });
            }
            out.resize(out.len() + count, val);
        }
    }
    if out.len() - start_len != expected_width {
        return Err(PsdError::InvalidChannelData {
            detail: format!(
                "PackBits decoded {} bytes, expected row width {expected_width}",
                out.len() - start_len
            ),
        });
    }
    Ok(())
}

/// Encodes one raw scanline using standard PackBits RLE.
fn encode_packbits_row(row: &[u8], out: &mut Vec<u8>) {
    let mut i = 0usize;
    while i < row.len() {
        // Check for run of >= 3 identical bytes
        let mut run = 1usize;
        while i + run < row.len() && run < 128 && row[i + run] == row[i] {
            run += 1;
        }
        if run >= 3 {
            let ctrl = i8::try_from(1 - i32::try_from(run).unwrap_or(128)).unwrap_or(-127);
            out.push(ctrl.to_be_bytes()[0]);
            out.push(row[i]);
            i += run;
        } else {
            let lit_start = i;
            let mut lit_len = 0usize;
            while i < row.len() && lit_len < 128 {
                let mut next_run = 1usize;
                while i + next_run < row.len() && next_run < 3 && row[i + next_run] == row[i] {
                    next_run += 1;
                }
                if next_run >= 3 && lit_len > 0 {
                    break;
                }
                i += 1;
                lit_len += 1;
            }
            let ctrl = u8::try_from(lit_len - 1).unwrap_or(127);
            out.push(ctrl);
            out.extend_from_slice(&row[lit_start..lit_start + lit_len]);
        }
    }
}

fn decode_channel_plane(payload: &[u8], width: u32, height: u32) -> Result<Vec<u8>, PsdError> {
    let pixel_count_u64 =
        u64::from(width)
            .checked_mul(u64::from(height))
            .ok_or(PsdError::TooLarge {
                context: "channel_pixels",
                actual: u64::MAX,
                limit: MAX_PSD_TOTAL_PIXELS,
            })?;
    if pixel_count_u64 == 0 {
        return Ok(Vec::new());
    }
    if payload.len() < 2 {
        return Err(PsdError::InvalidChannelData {
            detail: "channel payload smaller than 2-byte compression header".to_owned(),
        });
    }
    let compression = u16::from_be_bytes([payload[0], payload[1]]);
    let body = &payload[2..];
    let pixel_count = usize::try_from(pixel_count_u64).map_err(|_| PsdError::TooLarge {
        context: "channel_pixels",
        actual: pixel_count_u64,
        limit: MAX_PSD_TOTAL_PIXELS,
    })?;
    let w_usize = usize::try_from(width).unwrap_or(0);
    let h_usize = usize::try_from(height).unwrap_or(0);

    match compression {
        0 => {
            if body.len() < pixel_count {
                return Err(PsdError::InvalidChannelData {
                    detail: format!(
                        "raw channel expected {pixel_count} bytes, got {}",
                        body.len()
                    ),
                });
            }
            Ok(body[..pixel_count].to_vec())
        }
        1 => {
            let table_bytes = h_usize.checked_mul(2).ok_or(PsdError::InvalidChannelData {
                detail: "RLE scanline count table overflow".to_owned(),
            })?;
            if body.len() < table_bytes {
                return Err(PsdError::InvalidChannelData {
                    detail: "RLE scanline byte-count table truncated".to_owned(),
                });
            }
            let mut out = Vec::with_capacity(pixel_count);
            let mut cursor = table_bytes;
            for row in 0..h_usize {
                let row_len = usize::from(u16::from_be_bytes([body[row * 2], body[row * 2 + 1]]));
                let row_end = cursor
                    .checked_add(row_len)
                    .ok_or(PsdError::InvalidChannelData {
                        detail: "RLE row offset overflow".to_owned(),
                    })?;
                if row_end > body.len() {
                    return Err(PsdError::InvalidChannelData {
                        detail: "RLE row bytes truncated".to_owned(),
                    });
                }
                decode_packbits_row(&body[cursor..row_end], w_usize, &mut out)?;
                cursor = row_end;
            }
            Ok(out)
        }
        other => Err(PsdError::UnsupportedFormat {
            detail: format!(
                "unsupported PSD channel compression {other} (only Raw=0 and PackBits=1 supported)"
            ),
        }),
    }
}

fn parse_layer_name_from_extra(extra: &[u8]) -> Result<String, PsdError> {
    let mut r = Reader::new(extra);
    // 1. Layer mask data
    let mask_len = u64::from(r.read_u32_be("layer_mask_len")?);
    let _ = r.read_slice(mask_len, "layer_mask_data")?;
    // 2. Layer blending ranges
    let ranges_len = u64::from(r.read_u32_be("layer_ranges_len")?);
    let _ = r.read_slice(ranges_len, "layer_ranges_data")?;
    // 3. Pascal string padded to 4-byte boundary
    let name_len = u64::from(r.read_u8("layer_pascal_len")?);
    let name_bytes = r.read_slice(name_len, "layer_pascal_name")?;
    let mut name = String::from_utf8_lossy(name_bytes).into_owned();
    let total_pascal = 1 + name_len;
    let pad = (4 - (total_pascal % 4)) % 4;
    if pad > 0 && r.pos.saturating_add(pad) <= r.total_len() {
        let _ = r.read_slice(pad, "layer_pascal_pad")?;
    }
    // 4. Optional additional layer info tagged blocks (`8BIM` / `8B64` + `luni` Unicode name)
    while r.pos.saturating_add(12) <= r.total_len() {
        let sig = r.read_slice(4, "extra_tag_sig")?;
        if sig != BLEND_SIG && sig != b"8B64" {
            break;
        }
        let key = r.read_slice(4, "extra_tag_key")?;
        let block_len = if sig == b"8B64" {
            if r.pos.saturating_add(8) > r.total_len() {
                break;
            }
            r.read_u64_be("extra_tag_len64")?
        } else {
            u64::from(r.read_u32_be("extra_tag_len")?)
        };
        let padded_len = block_len.checked_add(block_len & 1).unwrap_or(block_len);
        if r.pos.saturating_add(padded_len) > r.total_len() {
            break;
        }
        let block = r.read_slice(padded_len, "extra_tag_body")?;
        if key == b"luni" && block.len() >= 4 {
            let char_count =
                usize::try_from(u32::from_be_bytes([block[0], block[1], block[2], block[3]]))
                    .unwrap_or(0);
            let needed = 4usize.saturating_add(char_count.saturating_mul(2));
            if needed <= block.len() && char_count > 0 {
                let mut utf16 = Vec::with_capacity(char_count);
                for ch in block[4..needed].as_chunks::<2>().0 {
                    let code = u16::from_be_bytes(*ch);
                    if code != 0 {
                        utf16.push(code);
                    }
                }
                if let Ok(decoded) = String::from_utf16(&utf16) {
                    name = decoded;
                }
            }
        }
    }
    Ok(name)
}

/// Parses an Adobe Photoshop `.psd` v1 (`8BPS`) 8-bit RGB/RGBA file into individual RGBA8 layers.
pub fn parse_psd(bytes: &[u8]) -> Result<PsdDocument2d, PsdError> {
    let total_bytes = u64::try_from(bytes.len()).unwrap_or(u64::MAX);
    if total_bytes > MAX_PSD_BYTES {
        return Err(PsdError::TooLarge {
            context: "psd_file",
            actual: total_bytes,
            limit: MAX_PSD_BYTES,
        });
    }

    let mut r = Reader::new(bytes);
    let sig = r.read_slice(4, "psd_signature")?;
    if sig != PSD_MAGIC {
        return Err(PsdError::InvalidHeader {
            detail: format!("bad PSD magic {sig:?} (expected b\"8BPS\")"),
        });
    }
    let version = r.read_u16_be("psd_version")?;
    if version != 1 {
        return Err(PsdError::UnsupportedFormat {
            detail: format!("unsupported PSD version {version} (only PSD v1 is supported)"),
        });
    }
    let _reserved = r.read_slice(6, "psd_reserved")?;
    let channels = r.read_u16_be("psd_channels")?;
    let height = r.read_u32_be("psd_height")?;
    let width = r.read_u32_be("psd_width")?;
    let depth = r.read_u16_be("psd_depth")?;
    let color_mode = r.read_u16_be("psd_color_mode")?;

    if width == 0 || height == 0 || width > MAX_PSD_DIM || height > MAX_PSD_DIM {
        return Err(PsdError::TooLarge {
            context: "psd_canvas_dimensions",
            actual: u64::from(width.max(height)),
            limit: u64::from(MAX_PSD_DIM),
        });
    }
    if depth != 8 {
        return Err(PsdError::UnsupportedFormat {
            detail: format!("unsupported PSD bit depth {depth} (expected 8-bit)"),
        });
    }
    if color_mode != 3 {
        return Err(PsdError::UnsupportedFormat {
            detail: format!("unsupported PSD color mode {color_mode} (expected 3 = RGB)"),
        });
    }
    if !(3..=56).contains(&channels) {
        return Err(PsdError::UnsupportedFormat {
            detail: format!("unsupported PSD channel count {channels} (expected 3..=56)"),
        });
    }

    // Section 2: Color Mode Data
    let color_len = u64::from(r.read_u32_be("color_mode_len")?);
    let _ = r.read_slice(color_len, "color_mode_data")?;

    // Section 3: Image Resources
    let res_len = u64::from(r.read_u32_be("image_resources_len")?);
    let _ = r.read_slice(res_len, "image_resources_data")?;

    // Section 4: Layer and Mask Information
    let lm_len = u64::from(r.read_u32_be("layer_mask_section_len")?);
    let lm_bytes = r.read_slice(lm_len, "layer_mask_section")?;

    struct LayerMeta {
        name: String,
        left: i32,
        top: i32,
        width: u32,
        height: u32,
        opacity: u8,
        visible: bool,
        blend_mode: PsdBlendMode,
        channels: Vec<(i16, u32)>,
    }

    let mut layers = Vec::new();
    let mut total_pixels: u64 = 0;
    let mut has_layer_section = false;

    if lm_len >= 4 {
        let mut lr = Reader::new(lm_bytes);
        let layer_info_len = u64::from(lr.read_u32_be("layer_info_len")?);
        if layer_info_len > 0 {
            has_layer_section = true;
            let layer_info_bytes = lr.read_slice(layer_info_len, "layer_info_body")?;
            let mut ir = Reader::new(layer_info_bytes);
            let raw_count = ir.read_i16_be("layer_count")?;
            let layer_count = u32::from(raw_count.unsigned_abs());
            if layer_count > MAX_PSD_LAYERS {
                return Err(PsdError::TooLarge {
                    context: "psd_layer_count",
                    actual: u64::from(layer_count),
                    limit: u64::from(MAX_PSD_LAYERS),
                });
            }

            let mut metas = Vec::with_capacity(usize::try_from(layer_count).unwrap_or(0));
            for _ in 0..layer_count {
                let top = ir.read_i32_be("layer_top")?;
                let left = ir.read_i32_be("layer_left")?;
                let bottom = ir.read_i32_be("layer_bottom")?;
                let right = ir.read_i32_be("layer_right")?;

                let w_i64 = i64::from(right) - i64::from(left);
                let h_i64 = i64::from(bottom) - i64::from(top);
                if w_i64 < 0 || h_i64 < 0 {
                    return Err(PsdError::InvalidHeader {
                        detail: format!("inverted layer bounds ({left},{top})..({right},{bottom})"),
                    });
                }
                let l_width = u32::try_from(w_i64).map_err(|_| PsdError::TooLarge {
                    context: "layer_width",
                    actual: w_i64.unsigned_abs(),
                    limit: u64::from(MAX_PSD_DIM),
                })?;
                let l_height = u32::try_from(h_i64).map_err(|_| PsdError::TooLarge {
                    context: "layer_height",
                    actual: h_i64.unsigned_abs(),
                    limit: u64::from(MAX_PSD_DIM),
                })?;
                if l_width > MAX_PSD_DIM || l_height > MAX_PSD_DIM {
                    return Err(PsdError::TooLarge {
                        context: "layer_dimensions",
                        actual: u64::from(l_width.max(l_height)),
                        limit: u64::from(MAX_PSD_DIM),
                    });
                }

                let ch_count = ir.read_u16_be("layer_channel_count")?;
                if ch_count > 56 {
                    return Err(PsdError::TooLarge {
                        context: "layer_channel_count",
                        actual: u64::from(ch_count),
                        limit: 56,
                    });
                }
                let mut ch_list = Vec::with_capacity(usize::from(ch_count));
                for _ in 0..ch_count {
                    let ch_id = ir.read_i16_be("channel_id")?;
                    let ch_len = ir.read_u32_be("channel_len")?;
                    ch_list.push((ch_id, ch_len));
                }

                let sig_b = ir.read_slice(4, "blend_sig")?;
                if sig_b != BLEND_SIG {
                    return Err(PsdError::InvalidHeader {
                        detail: format!("bad layer blend signature {sig_b:?}"),
                    });
                }
                let key_b = ir.read_slice(4, "blend_key")?;
                let blend_mode = PsdBlendMode::from_key([key_b[0], key_b[1], key_b[2], key_b[3]]);
                let opacity = ir.read_u8("layer_opacity")?;
                let _clipping = ir.read_u8("layer_clipping")?;
                let flags = ir.read_u8("layer_flags")?;
                let _filler = ir.read_u8("layer_filler")?;
                let visible = (flags & 0x02) == 0;

                let extra_len = u64::from(ir.read_u32_be("layer_extra_len")?);
                let extra_bytes = ir.read_slice(extra_len, "layer_extra_data")?;
                let name = parse_layer_name_from_extra(extra_bytes)?;

                metas.push(LayerMeta {
                    name,
                    left,
                    top,
                    width: l_width,
                    height: l_height,
                    opacity,
                    visible,
                    blend_mode,
                    channels: ch_list,
                });
            }

            // Decode planar channel payloads for every layer in order
            for meta in metas {
                let layer_px = u64::from(meta.width)
                    .checked_mul(u64::from(meta.height))
                    .ok_or(PsdError::TooLarge {
                        context: "layer_pixels",
                        actual: u64::MAX,
                        limit: MAX_PSD_TOTAL_PIXELS,
                    })?;
                total_pixels = total_pixels
                    .checked_add(layer_px)
                    .ok_or(PsdError::TooLarge {
                        context: "psd_total_pixels",
                        actual: u64::MAX,
                        limit: MAX_PSD_TOTAL_PIXELS,
                    })?;
                if total_pixels > MAX_PSD_TOTAL_PIXELS {
                    return Err(PsdError::TooLarge {
                        context: "psd_total_pixels",
                        actual: total_pixels,
                        limit: MAX_PSD_TOTAL_PIXELS,
                    });
                }

                let mut ch_r: Option<Vec<u8>> = None;
                let mut ch_g: Option<Vec<u8>> = None;
                let mut ch_b: Option<Vec<u8>> = None;
                let mut ch_a: Option<Vec<u8>> = None;

                for (ch_id, ch_len) in &meta.channels {
                    let payload = ir.read_slice(u64::from(*ch_len), "layer_channel_payload")?;
                    match *ch_id {
                        0 => {
                            if ch_r.is_some() {
                                return Err(PsdError::InvalidChannelData {
                                    detail: format!(
                                        "layer `{}` declares duplicate Red channel (id 0)",
                                        meta.name
                                    ),
                                });
                            }
                            ch_r = Some(decode_channel_plane(payload, meta.width, meta.height)?);
                        }
                        1 => {
                            if ch_g.is_some() {
                                return Err(PsdError::InvalidChannelData {
                                    detail: format!(
                                        "layer `{}` declares duplicate Green channel (id 1)",
                                        meta.name
                                    ),
                                });
                            }
                            ch_g = Some(decode_channel_plane(payload, meta.width, meta.height)?);
                        }
                        2 => {
                            if ch_b.is_some() {
                                return Err(PsdError::InvalidChannelData {
                                    detail: format!(
                                        "layer `{}` declares duplicate Blue channel (id 2)",
                                        meta.name
                                    ),
                                });
                            }
                            ch_b = Some(decode_channel_plane(payload, meta.width, meta.height)?);
                        }
                        -1 => {
                            if ch_a.is_some() {
                                return Err(PsdError::InvalidChannelData {
                                    detail: format!(
                                        "layer `{}` declares duplicate Alpha channel (id -1)",
                                        meta.name
                                    ),
                                });
                            }
                            ch_a = Some(decode_channel_plane(payload, meta.width, meta.height)?);
                        }
                        _ => {}
                    }
                }

                if layer_px > 0 && (ch_r.is_none() || ch_g.is_none() || ch_b.is_none()) {
                    return Err(PsdError::InvalidChannelData {
                        detail: format!(
                            "non-empty RGB layer `{}` is missing one or more required R/G/B channels",
                            meta.name
                        ),
                    });
                }

                let px_usize = usize::try_from(layer_px).unwrap_or(0);
                let mut rgba8 = Vec::with_capacity(px_usize.saturating_mul(4));
                for p in 0..px_usize {
                    rgba8.push(ch_r.as_deref().and_then(|c| c.get(p).copied()).unwrap_or(0));
                    rgba8.push(ch_g.as_deref().and_then(|c| c.get(p).copied()).unwrap_or(0));
                    rgba8.push(ch_b.as_deref().and_then(|c| c.get(p).copied()).unwrap_or(0));
                    rgba8.push(
                        ch_a.as_deref()
                            .and_then(|c| c.get(p).copied())
                            .unwrap_or(255),
                    );
                }

                layers.push(PsdLayer2d {
                    name: meta.name,
                    left: meta.left,
                    top: meta.top,
                    width: meta.width,
                    height: meta.height,
                    opacity: meta.opacity,
                    visible: meta.visible,
                    blend_mode: meta.blend_mode,
                    rgba8,
                });
            }
        }
    }

    // Section 5: Flattened Image Data fallback when no Layer Info block was stored.
    if !has_layer_section && r.pos < r.total_len() {
        let canvas_px =
            u64::from(width)
                .checked_mul(u64::from(height))
                .ok_or(PsdError::TooLarge {
                    context: "section5_pixels",
                    actual: u64::MAX,
                    limit: MAX_PSD_TOTAL_PIXELS,
                })?;
        if canvas_px > MAX_PSD_TOTAL_PIXELS {
            return Err(PsdError::TooLarge {
                context: "section5_pixels",
                actual: canvas_px,
                limit: MAX_PSD_TOTAL_PIXELS,
            });
        }
        let px_usize = usize::try_from(canvas_px).map_err(|_| PsdError::TooLarge {
            context: "section5_pixels",
            actual: canvas_px,
            limit: MAX_PSD_TOTAL_PIXELS,
        })?;
        let ch_usize = usize::from(channels);
        let w_usize = usize::try_from(width).unwrap_or(0);
        let h_usize = usize::try_from(height).unwrap_or(0);
        let comp = r.read_u16_be("section5_compression")?;
        let mut planes: Vec<Vec<u8>> = Vec::with_capacity(ch_usize.min(4));
        match comp {
            0 => {
                for ch_idx in 0..ch_usize {
                    let slice = r.read_slice(canvas_px, "section5_raw_plane")?;
                    if ch_idx < 4 {
                        planes.push(slice.to_vec());
                    }
                }
            }
            1 => {
                let total_rows =
                    ch_usize
                        .checked_mul(h_usize)
                        .ok_or_else(|| PsdError::InvalidChannelData {
                            detail: "Section 5 RLE row count overflow".to_owned(),
                        })?;
                let mut row_lens = Vec::with_capacity(total_rows);
                for _ in 0..total_rows {
                    row_lens.push(u64::from(r.read_u16_be("section5_rle_row_len")?));
                }
                for ch_idx in 0..ch_usize {
                    let mut plane = if ch_idx < 4 {
                        Vec::with_capacity(px_usize)
                    } else {
                        Vec::new()
                    };
                    let mut scratch_row = Vec::new();
                    for row in 0..h_usize {
                        let rlen = row_lens[ch_idx * h_usize + row];
                        let row_bytes = r.read_slice(rlen, "section5_rle_row_data")?;
                        if ch_idx < 4 {
                            decode_packbits_row(row_bytes, w_usize, &mut plane)?;
                        } else {
                            scratch_row.clear();
                            decode_packbits_row(row_bytes, w_usize, &mut scratch_row)?;
                        }
                    }
                    if ch_idx < 4 {
                        planes.push(plane);
                    }
                }
            }
            other => {
                return Err(PsdError::UnsupportedFormat {
                    detail: format!(
                        "unsupported PSD Section 5 compression {other} (only Raw=0 and PackBits=1 supported)"
                    ),
                });
            }
        }

        let mut rgba8 = Vec::with_capacity(px_usize.saturating_mul(4));
        for p in 0..px_usize {
            rgba8.push(planes[0][p]);
            rgba8.push(planes[1][p]);
            rgba8.push(planes[2][p]);
            rgba8.push(if planes.len() >= 4 { planes[3][p] } else { 255 });
        }
        layers.push(PsdLayer2d {
            name: "Background".to_owned(),
            left: 0,
            top: 0,
            width,
            height,
            opacity: 255,
            visible: true,
            blend_mode: PsdBlendMode::Normal,
            rgba8,
        });
    }

    Ok(PsdDocument2d {
        width,
        height,
        layers,
    })
}

/// Encodes a layered [`PsdDocument2d`] into a spec-compliant Adobe Photoshop `.psd` v1 (`8BPS`)
/// binary buffer with either [`PsdCompression::Raw`] or [`PsdCompression::PackBitsRle`].
#[must_use]
pub fn encode_psd(doc: &PsdDocument2d, compression: PsdCompression) -> Vec<u8> {
    let mut out = Vec::new();
    let doc_w = doc.width.clamp(1, MAX_PSD_DIM);
    let doc_h = doc.height.clamp(1, MAX_PSD_DIM);
    // 1. Header (26 bytes)
    out.extend_from_slice(PSD_MAGIC);
    out.extend_from_slice(&1u16.to_be_bytes());
    out.extend_from_slice(&[0u8; 6]);
    out.extend_from_slice(&4u16.to_be_bytes()); // RGBA
    out.extend_from_slice(&doc_h.to_be_bytes());
    out.extend_from_slice(&doc_w.to_be_bytes());
    out.extend_from_slice(&8u16.to_be_bytes()); // 8-bit
    out.extend_from_slice(&3u16.to_be_bytes()); // RGB

    // 2. Color Mode Data (empty)
    out.extend_from_slice(&0u32.to_be_bytes());
    // 3. Image Resources (empty)
    out.extend_from_slice(&0u32.to_be_bytes());

    // 4. Layer and Mask Information
    let mut layer_info = Vec::new();
    let max_layers = usize::try_from(MAX_PSD_LAYERS).unwrap_or(256);
    let active_layers = &doc.layers[..doc.layers.len().min(max_layers)];
    let layer_count_i16 = i16::try_from(active_layers.len()).unwrap_or(i16::MAX);
    layer_info.extend_from_slice(&layer_count_i16.to_be_bytes());

    let mut all_channel_blobs: Vec<Vec<u8>> = Vec::new();
    let mut cumulative_px: u64 = 0;
    for layer in active_layers {
        let mut lw = layer.width.min(MAX_PSD_DIM);
        let mut lh = layer.height.min(MAX_PSD_DIM);
        let req_px = u64::from(lw) * u64::from(lh);
        if cumulative_px.saturating_add(req_px) > MAX_PSD_TOTAL_PIXELS {
            lw = 0;
            lh = 0;
        } else {
            cumulative_px = cumulative_px.saturating_add(req_px);
        }
        let px_count = usize::try_from(u64::from(lw) * u64::from(lh)).unwrap_or(0);
        let w_u = usize::try_from(lw).unwrap_or(0);
        let h_u = usize::try_from(lh).unwrap_or(0);

        let mut planes = [
            Vec::with_capacity(px_count),
            Vec::with_capacity(px_count),
            Vec::with_capacity(px_count),
            Vec::with_capacity(px_count),
        ];
        for px in layer.rgba8.as_chunks::<4>().0.iter().take(px_count) {
            planes[0].push(px[0]);
            planes[1].push(px[1]);
            planes[2].push(px[2]);
            planes[3].push(px[3]);
        }
        for plane in &mut planes {
            plane.resize(px_count, 0);
        }

        let ch_ids: [i16; 4] = [-1, 0, 1, 2];
        let plane_order: [usize; 4] = [3, 0, 1, 2];
        let mut layer_blobs: Vec<(i16, Vec<u8>)> = Vec::with_capacity(4);
        for (&ch_id, &p_idx) in ch_ids.iter().zip(plane_order.iter()) {
            let mut blob = Vec::new();
            match compression {
                PsdCompression::Raw => {
                    blob.extend_from_slice(&0u16.to_be_bytes());
                    blob.extend_from_slice(&planes[p_idx]);
                }
                PsdCompression::PackBitsRle => {
                    blob.extend_from_slice(&1u16.to_be_bytes());
                    let mut encoded_rows = Vec::new();
                    let mut row_lens = Vec::with_capacity(h_u);
                    for row_i in 0..h_u {
                        let start = encoded_rows.len();
                        let row_slice = &planes[p_idx][row_i * w_u..(row_i + 1) * w_u];
                        encode_packbits_row(row_slice, &mut encoded_rows);
                        let row_len = u16::try_from(encoded_rows.len() - start).unwrap_or(u16::MAX);
                        row_lens.push(row_len);
                    }
                    for rl in row_lens {
                        blob.extend_from_slice(&rl.to_be_bytes());
                    }
                    blob.extend_from_slice(&encoded_rows);
                }
            }
            layer_blobs.push((ch_id, blob));
        }

        let lh_i32 = i32::try_from(lh).unwrap_or(0);
        let lw_i32 = i32::try_from(lw).unwrap_or(0);
        let top = layer.top.min(i32::MAX - lh_i32);
        let left = layer.left.min(i32::MAX - lw_i32);
        let bottom = top + lh_i32;
        let right = left + lw_i32;
        layer_info.extend_from_slice(&top.to_be_bytes());
        layer_info.extend_from_slice(&left.to_be_bytes());
        layer_info.extend_from_slice(&bottom.to_be_bytes());
        layer_info.extend_from_slice(&right.to_be_bytes());
        layer_info.extend_from_slice(&4u16.to_be_bytes());
        for (ch_id, blob) in &layer_blobs {
            layer_info.extend_from_slice(&ch_id.to_be_bytes());
            let blen = u32::try_from(blob.len()).unwrap_or(u32::MAX);
            layer_info.extend_from_slice(&blen.to_be_bytes());
        }
        layer_info.extend_from_slice(BLEND_SIG);
        layer_info.extend_from_slice(&layer.blend_mode.to_key());
        layer_info.push(layer.opacity);
        layer_info.push(0); // clipping
        layer_info.push(if layer.visible { 0x00 } else { 0x02 });
        layer_info.push(0); // filler

        // Extra data: empty mask (4B) + empty blending ranges (4B) + 4B-padded UTF-8-safe Pascal name
        // + `8BIM` / `luni` UTF-16BE Unicode layer name block for lossless non-ASCII / >255B round-trip.
        let mut extra = Vec::new();
        extra.extend_from_slice(&0u32.to_be_bytes());
        extra.extend_from_slice(&0u32.to_be_bytes());
        let name_bytes = layer.name.as_bytes();
        let mut clipped_len = name_bytes.len().min(255);
        while clipped_len > 0 && !layer.name.is_char_boundary(clipped_len) {
            clipped_len -= 1;
        }
        extra.push(u8::try_from(clipped_len).unwrap_or(255));
        extra.extend_from_slice(&name_bytes[..clipped_len]);
        while !(extra.len() - 8).is_multiple_of(4) {
            extra.push(0);
        }
        if !layer.name.is_empty() && (clipped_len < name_bytes.len() || !layer.name.is_ascii()) {
            let utf16: Vec<u16> = layer.name.encode_utf16().collect();
            if let Ok(char_count_u32) = u32::try_from(utf16.len()) {
                let mut luni_body = Vec::with_capacity(4 + utf16.len() * 2 + 2);
                luni_body.extend_from_slice(&char_count_u32.to_be_bytes());
                for code in utf16 {
                    luni_body.extend_from_slice(&code.to_be_bytes());
                }
                if !luni_body.len().is_multiple_of(4) {
                    while !luni_body.len().is_multiple_of(4) {
                        luni_body.push(0);
                    }
                }
                if let Ok(luni_len_u32) = u32::try_from(luni_body.len()) {
                    extra.extend_from_slice(BLEND_SIG);
                    extra.extend_from_slice(b"luni");
                    extra.extend_from_slice(&luni_len_u32.to_be_bytes());
                    extra.extend_from_slice(&luni_body);
                }
            }
        }
        layer_info.extend_from_slice(&u32::try_from(extra.len()).unwrap_or(0).to_be_bytes());
        layer_info.extend_from_slice(&extra);

        for (_, blob) in layer_blobs {
            all_channel_blobs.push(blob);
        }
    }

    for blob in all_channel_blobs {
        layer_info.extend_from_slice(&blob);
    }
    if !layer_info.len().is_multiple_of(2) {
        layer_info.push(0);
    }

    let lm_total_len = 4u32.saturating_add(u32::try_from(layer_info.len()).unwrap_or(0));
    out.extend_from_slice(&lm_total_len.to_be_bytes());
    out.extend_from_slice(&u32::try_from(layer_info.len()).unwrap_or(0).to_be_bytes());
    out.extend_from_slice(&layer_info);

    // 5. Minimal valid flattened Image Data section (4 RGBA planes)
    match compression {
        PsdCompression::Raw => {
            out.extend_from_slice(&0u16.to_be_bytes());
            let flat_bytes = usize::try_from(
                u64::from(doc_w)
                    .saturating_mul(u64::from(doc_h))
                    .saturating_mul(4),
            )
            .unwrap_or(0);
            out.resize(out.len().saturating_add(flat_bytes), 0);
        }
        PsdCompression::PackBitsRle => {
            out.extend_from_slice(&1u16.to_be_bytes());
            let zero_row = vec![0u8; usize::try_from(doc_w).unwrap_or(0)];
            let mut packed_row = Vec::new();
            encode_packbits_row(&zero_row, &mut packed_row);
            let row_len_be = u16::try_from(packed_row.len())
                .unwrap_or(u16::MAX)
                .to_be_bytes();
            let total_rows = usize::try_from(u64::from(doc_h) * 4).unwrap_or(0);
            out.reserve(
                total_rows
                    .saturating_mul(2)
                    .saturating_add(total_rows.saturating_mul(packed_row.len())),
            );
            for _ in 0..total_rows {
                out.extend_from_slice(&row_len_be);
            }
            for _ in 0..total_rows {
                out.extend_from_slice(&packed_row);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_doc() -> PsdDocument2d {
        let mut bg = Vec::with_capacity(8 * 6 * 4);
        for y in 0u8..6 {
            for x in 0u8..8 {
                bg.extend_from_slice(&[x * 20, y * 30, 120, 255]);
            }
        }
        let sprite = [240u8, 60, 80, 200].repeat(4 * 3);
        let glow = [255u8, 220, 90, 160].repeat(2 * 2);
        PsdDocument2d {
            width: 8,
            height: 6,
            layers: vec![
                PsdLayer2d {
                    name: "sky_bg".to_owned(),
                    left: 0,
                    top: 0,
                    width: 8,
                    height: 6,
                    opacity: 255,
                    visible: true,
                    blend_mode: PsdBlendMode::Normal,
                    rgba8: bg,
                },
                PsdLayer2d {
                    name: "hero_body".to_owned(),
                    left: 2,
                    top: 1,
                    width: 4,
                    height: 3,
                    opacity: 220,
                    visible: true,
                    blend_mode: PsdBlendMode::Normal,
                    rgba8: sprite,
                },
                PsdLayer2d {
                    name: "lantern_glow".to_owned(),
                    left: 5,
                    top: 2,
                    width: 2,
                    height: 2,
                    opacity: 180,
                    visible: true,
                    blend_mode: PsdBlendMode::LinearDodgeAdd,
                    rgba8: glow,
                },
                PsdLayer2d {
                    name: "guide_hidden".to_owned(),
                    left: 0,
                    top: 0,
                    width: 2,
                    height: 2,
                    opacity: 255,
                    visible: false,
                    blend_mode: PsdBlendMode::Normal,
                    rgba8: [255u8, 0, 255, 255].repeat(4),
                },
            ],
        }
    }

    #[test]
    fn psd_roundtrip_preserves_layers_bounds_modes_and_pixels_for_both_raw_and_rle() {
        let doc = sample_doc();
        for comp in [PsdCompression::Raw, PsdCompression::PackBitsRle] {
            let bytes = encode_psd(&doc, comp);
            let parsed = parse_psd(&bytes).expect("encoded PSD must parse cleanly");
            assert_eq!(parsed, doc, "PSD roundtrip mismatch for {comp:?}");
            assert_eq!(parsed.content_digest_u64(), doc.content_digest_u64());
        }
    }

    #[test]
    fn malformed_and_overflowing_psd_inputs_fail_safely_without_panicking() {
        assert!(matches!(
            parse_psd(b"NOT_PSD"),
            Err(PsdError::InvalidHeader { .. })
        ));

        // Version 2 (PSB) rejected cleanly
        let mut psb = vec![0u8; 26];
        psb[0..4].copy_from_slice(PSD_MAGIC);
        psb[4..6].copy_from_slice(&2u16.to_be_bytes());
        assert!(matches!(
            parse_psd(&psb),
            Err(PsdError::UnsupportedFormat { .. })
        ));

        // Huge canvas dimension (> MAX_PSD_DIM) rejected cleanly before allocation
        let mut huge = vec![0u8; 38];
        huge[0..4].copy_from_slice(PSD_MAGIC);
        huge[4..6].copy_from_slice(&1u16.to_be_bytes());
        huge[12..14].copy_from_slice(&4u16.to_be_bytes());
        huge[14..18].copy_from_slice(&100_000u32.to_be_bytes());
        huge[18..22].copy_from_slice(&100_000u32.to_be_bytes());
        huge[22..24].copy_from_slice(&8u16.to_be_bytes());
        huge[24..26].copy_from_slice(&3u16.to_be_bytes());
        assert!(matches!(parse_psd(&huge), Err(PsdError::TooLarge { .. })));

        // Truncated RLE stream fails cleanly
        let mut rle = encode_psd(&sample_doc(), PsdCompression::PackBitsRle);
        rle.truncate(rle.len() / 2);
        assert!(parse_psd(&rle).is_err());
    }
}
